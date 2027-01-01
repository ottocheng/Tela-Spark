"""Motion-context chains: carry the tail of the previous clip into the next generation, then trim it off.

MiniMax's Motion Context pins a run of frames from the previous clip as never-denoised rows at the
head of the new clip, so the new clip continues from poses that already exist, and takes them off
the delivered result. Tela has no such node; its canvas + mask path does the job when the canvas is
the previous clip's own frames, brought back to the grid each pass samples:

    MC: Build Canvas       copies the previous clip's latents into the pin window: `latent_path`,
                           the first-pass latent pass 1 pins, and `upscaling_latent_path`, the
                           second-pass one pass 2 pins. With only a video, its last carried frames
                           are resized to the pass-1 size and re-encoded with the FP16 VAE instead.
    MC: Build mask         a 0->1 ramp over the carried span
    MC: Trim pinned head   takes the carried span off the saved video, and the tail the next clip
                           re-covers

On a two-pass render the sampler writes both latents (`Pass 1 Latent Out`, `Pass 2 Latent Out`) and
hands their paths on as outputs, so a chain can be wired inside one graph and each clip waits for
the one before it. Carrying the delivered video instead costs a VAE round trip per link, and pass 2
then pins an enlargement of the 768P rows rather than the frames the viewer saw.

The canvas node decides and the other two follow it through `canvas_latent_path`: when it found
nothing to carry — no previous clip, a blank path, a missing file, carried frames 0 (a cut) —
nothing is pinned, only the tail is trimmed, and the render starts from the empty latent.
"""

import json
import logging
from pathlib import Path

import comfy.utils
import folder_paths
import subprocess
import tempfile
import torch
from comfy_api.latest import io
from comfy_extras.nodes_video import SaveVideo

from .backend import H3_FPS
from .sampler_node import CONDITION_VIDEO_VAE, LATENT_FILE_FORMAT as _FORMAT, load_vae, save_latent

logger = logging.getLogger(__name__)

# The tail length MiniMax's Motion Context opens on: 22 frames is the longest window that is a
# whole number of latent steps without spending seconds of the render on frames you discard.
DEFAULT_TAIL_FRAMES = 22


def _check_h3_frames(frames: int, what: str) -> int:
    """H3 only renders 17 * n + 5 frames."""
    count = int(frames)
    if count < 5 or (count - 5) % 17:
        raise ValueError(f"{what} must be 17 * n + 5 frames (e.g. 22, 39, 56, 73); got {count}.")
    return count


def _latent_starts(frames: int):
    starts, at = [], 0
    while at < frames:
        starts.append(at)
        for f in range(at + 1, min(at + 17, frames), 4):
            starts.append(f)
        at += 17
    return starts


def _write_mp4(path: Path, frames) -> None:
    """Encode an NHWC uint8 array to an mp4 the engine's read_clip can open."""

    count, height, width, _ = frames.shape
    path.parent.mkdir(parents=True, exist_ok=True)
    result = subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{width}x{height}", "-r", str(H3_FPS), "-i", "-",
         "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p", str(path)],
        input=frames.tobytes(), capture_output=True)
    if result.returncode:
        raise RuntimeError(f"motion context: ffmpeg failed: {result.stderr.decode()[:300]}")


def _pass_1_size(height: int, width: int) -> tuple[int, int]:
    """The pass-1 size for a delivered clip's shape: the 2K presets' landscape, portrait and square bases."""
    ratio = width / height
    if ratio > 1.25:
        return 1344, 768
    if ratio < 0.8:
        return 768, 1344
    return 768, 768


def _round_up_to_h3(frames: int) -> int:
    """The shortest clip length H3 encodes that is at least `frames`: 5, 22, 39 ..."""
    return max(5, 5 + 17 * -(-(frames - 5) // 17))


def _read_tail_frames(path: Path, count: int) -> torch.Tensor:
    """The last `count` delivered frames of a clip as NHWC floats in 0..1, at the clip's own size."""
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=width,height,nb_frames,avg_frame_rate", "-of", "json", str(path)], capture_output=True, text=True)
    if probe.returncode:
        raise RuntimeError(f"motion context: ffprobe failed: {probe.stderr[:300]}")
    stream = json.loads(probe.stdout)["streams"][0]
    width, height = int(stream["width"]), int(stream["height"])
    frame_bytes = width * height * 3
    seeks = []
    try:
        num, den = (float(value) for value in stream["avg_frame_rate"].split("/")[:2])
        first = max(0, int(stream["nb_frames"]) - count - 4)
        seeks.append(["-ss", f"{first * den / num:.6f}"])
    except (KeyError, ValueError, ZeroDivisionError):
        pass  # no frame count or rate in the container: start near the end by time instead
    # ffmpeg seeks to the keyframe before a time itself, so only the tail reaches memory however long
    # the clip's group of pictures is. A few frames early on purpose; the tail is kept below.
    seeks += [["-sseof", f"-{(count + 3 * H3_FPS) / H3_FPS:.3f}"], []]
    failure, raw, read = "", b"", False
    for seek in seeks:
        result = subprocess.run(
            ["ffmpeg", "-v", "error", *seek, "-i", str(path), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
            capture_output=True)
        if result.returncode:
            failure = f"motion context: ffmpeg failed: {result.stderr.decode()[:300]}"  # a later way in may still read it
            continue
        failure, raw, read = "", result.stdout, True
        if len(raw) // frame_bytes >= count:
            break
    frames = len(raw) // frame_bytes
    if frames < count:
        if not read:
            raise RuntimeError(failure)
        raise ValueError(f"Motion context: {path.name} has only {frames} frames; the carried window needs {count}.")
    tail = torch.frombuffer(bytearray(raw[-count * frame_bytes:]), dtype=torch.uint8)
    return tail.reshape(count, height, width, 3).to(torch.float32).div_(255.0)


def _load_vae():
    """ComfyUI's copy of the fp16 VAE: the one build it can load, and the one that encodes reproducibly."""
    return load_vae(CONDITION_VIDEO_VAE, CONDITION_VIDEO_VAE)


def _reencoded_tail(path: Path, count: int) -> torch.Tensor:
    """A delivered clip's last `count` frames back on the pass-1 grid: the carried window as the viewer saw it."""
    frames = _read_tail_frames(path, count)
    width, height = _pass_1_size(frames.shape[1], frames.shape[2])
    if (frames.shape[1], frames.shape[2]) != (height, width):
        # ComfyUI's upscalers take and return an NCHW batch, as its own ImageScale node uses them.
        frames = comfy.utils.common_upscale(frames.movedim(-1, 1), width, height, "lanczos", "disabled").movedim(1, -1)
    return _load_vae().encode(frames)[0].to(torch.float32).cpu()


def _inside_comfy(raw_path: str, what: str) -> Path | None:
    """Resolve a typed path against ComfyUI's output, input and temp folders; None when nothing is there yet."""
    raw_path = str(raw_path or "").strip()
    given = Path(raw_path)
    roots = (Path(folder_paths.get_output_directory()),
             Path(folder_paths.get_input_directory()),
             Path(folder_paths.get_temp_directory()))
    candidates = (given,) if given.is_absolute() else tuple(root / given for root in roots)
    contained = False
    for candidate in candidates:
        if not any(folder_paths.is_within_directory(str(root), str(candidate)) for root in roots):
            continue
        contained = True
        if candidate.is_file():
            return candidate.resolve()
    if not contained:
        raise ValueError(
            f"Motion context: {what}_path {raw_path!r} must be inside ComfyUI's output, "
            f"input or temp directory."
        )
    # Nothing to carry: the first clip of a chain, or a run that has not happened yet. The sampler
    # starts from the empty latent, exactly as it does with the node switched off.
    logger.info("[Tela-Spark] Motion context: %s; this clip starts from the empty latent",
                "no previous clip given" if not raw_path else f"no {what} at {raw_path!r}")
    return None


def _write_canvas(tail: torch.Tensor, frames: int, tail_frames: int, geiru_drop: bool) -> str:
    """The canvas file for one render: the carried rows of a re-encoded tail in front, the empty latent after."""
    if tail.dim() != 4:
        raise ValueError(f"Expected a [c, t, h, w] latent, got {tuple(tail.shape)}.")
    if tail.shape[0] != 24:
        raise ValueError(f"Expected a 24-channel H3 latent, got {tail.shape[0]} channels.")
    rows = tail.shape[1]
    if rows < 2 or (rows - 2) % 5:
        raise ValueError(f"Expected an H3 latent with 5 * n + 2 temporal rows, got {rows}.")
    tail_frames_encoded = (rows - 2) // 5 * 17 + 5
    # Same grouping the engine uses: a 17-frame clip advances 5 latent rows, plus the
    # leading row for frame 0. Rows whose start frame is below the pin window are pinned.
    starts = _latent_starts(frames)
    pinned = [i for i, start in enumerate(starts) if start < tail_frames]
    if not pinned:
        raise ValueError(f"tail_frames ({tail_frames}) pins no latent rows of {frames} frames.")
    count = len(pinned)
    if rows < count:
        raise ValueError(f"The re-encoded tail has {rows} rows, fewer than the {count} the pin window needs.")

    # The non-carried rows are the EMPTY latent — zeros — not the previous clip's average.
    # The reference implementation "writes them straight into this clip's latent", leaving
    # the rest as the empty latent the sampler would have started from. Filling with a mean
    # instead puts real content in rows the model is meant to generate from scratch, which
    # is why the carried head came out matching neither the tail nor the head.
    latent_rows = 2 if frames <= 5 else (frames - 5) // 17 * 5 + 2
    height, width = tail.shape[2], tail.shape[3]
    canvas_latent = torch.zeros((24, latent_rows, height, width), dtype=tail.dtype, device=tail.device)
    # Geiru drop: H3's last frames come out degraded and the motion winds down the way the
    # model was trained to finish a clip, which stiffens the motion after the join. Dropping
    # the previous clip's last 17 frames (one whole latent cycle, so the arithmetic stays
    # exact) and carrying the frames just before them makes those frames again.
    offset = 0
    if geiru_drop:
        offset = sum(1 for start in _latent_starts(tail_frames_encoded) if start >= tail_frames_encoded - 17)
    source_end = rows - offset
    if source_end - count < 0:
        raise ValueError(f"The re-encoded tail has {rows} rows; {count} carried + {offset} dropped does not fit.")
    carried = tail[:, source_end - count: source_end]
    for slot, row in enumerate(pinned):
        canvas_latent[:, row] = carried[:, slot]

    from safetensors.torch import save_file  # here, not at module scope: the tests patch this one

    root = Path(folder_paths.get_temp_directory()) / "tela-spark-mc"
    root.mkdir(parents=True, exist_ok=True)
    path = Path(tempfile.mkdtemp(dir=root)) / "canvas_latent.safetensors"
    save_file({"latent": canvas_latent.contiguous().to(torch.float32)}, str(path), metadata={"format": _FORMAT})
    return str(path)


class TelaMotionContextCanvasLatent(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="TelaSparkMotionContextCanvasLatent",
            display_name="Tela-Spark MC: Build Canvas",
            category="Tela-Spark",
            description="Carry the previous clip into this render's pin window, from its latents or "
                        "from its delivered video.",
            inputs=[
                io.Int.Input("frames", default=39, min=5, max=14400, display_name="frames",
                             tooltip="The full length of the clip being generated. Must be 17 * n + 5 "
                                     "(22, 39, 56, 73 ...). Set it to the same value as the sampler's "
                                     "latent length, or the pinned rows land in the wrong place."),
                io.Int.Input("tail_frames", default=DEFAULT_TAIL_FRAMES, min=0, max=14400,
                             display_name="tail_frames",
                             tooltip="How many frames to carry over from the end of the previous clip. "
                                     "The mask must pin the same number. 0 carries nothing: this shot "
                                     "starts on a cut and renders on its own timeline. Any number works "
                                     "(22 is one latent step and the usual value)."),
                io.Boolean.Input("enabled", default=True, display_name="enabled",
                                 tooltip="Off makes this node output an empty path, which the sampler "
                                         "treats as no canvas at all — the workflow then renders a "
                                         "standalone clip."),
                io.Boolean.Input("geiru_drop", default=False, display_name="geiru_drop",
                                 tooltip="Carry the frames just before the previous clip's last 17 "
                                         "instead of its very end. H3's last frames are degraded "
                                         "and its motion winds down, which stiffens the motion after "
                                         "the join; 17 frames is one whole latent cycle, so the "
                                         "arithmetic stays exact."),
                io.String.Input("video_path", display_name="video_path", multiline=False, optional=True,
                                tooltip="The previous clip's delivered video: a path inside ComfyUI's output, "
                                        "input or temp folder. Its last carried frames are resized to the "
                                        "pass-1 size for its shape (1344x768, 768x1344 or 768x768) and "
                                        "re-encoded with the FP16 video VAE. A field you type the path "
                                        "into: the previous clip's video exists only once that clip "
                                        "has rendered, so a chain that carries video is queued one "
                                        "clip at a time. Blank, or not rendered yet, carries nothing."),
                io.String.Input("latent_path", display_name="latent_path", multiline=False, optional=True,
                                tooltip="The previous clip's FIRST-PASS latent: the file the sampler's Pass 1 "
                                        "Latent Out writes (wire pass1_latent_path here). The same carry "
                                        "without the VAE round trip or the resize, which is why it pins "
                                        "byte-identically. Preferred over video_path when both are set. It "
                                        "has to be on the grid this render's pass 1 samples; the engine "
                                        "refuses one on another grid by name."),
                io.String.Input("upscaling_latent_path", display_name="upscaling_latent_path", multiline=False,
                                optional=True,
                                tooltip="The previous clip's SECOND-PASS latent: the file the sampler's Pass 2 "
                                        "Latent Out writes (wire pass2_latent_path here), the frames the "
                                        "viewer actually saw. This node relocates its tail rows onto the "
                                        "upscaling grid and writes them as the pass-2 canvas, so pass 2 pins "
                                        "the clip that is on screen rather than an enlargement of its own "
                                        "pass 1. Wire the output into the sampler's Upscaling Canvas Latent."),
            ],
            outputs=[
                io.String.Output("canvas_latent_path", display_name="canvas_latent_path",
                                 tooltip="Wire this into the sampler's Canvas Latent input."),
                io.String.Output("upscaling_canvas_latent_path", display_name="upscaling_canvas_latent_path",
                                 tooltip="Wire this into the sampler's Upscaling Canvas Latent input. Empty "
                                         "when upscaling_latent_path is blank."),
            ],
        )

    @classmethod
    def execute(cls, frames, tail_frames, enabled=True, geiru_drop=False, video_path="", latent_path="",
                upscaling_latent_path=""):
        if not enabled or int(tail_frames) == 0:
            return io.NodeOutput("", "")
        full = _check_h3_frames(frames, "The canvas length")
        keep = int(tail_frames)
        if keep >= full:
            raise ValueError(
                f"tail_frames ({keep}) must be below frames ({full}); nothing would be sampled."
            )
        from safetensors.torch import load_file  # here, not at module scope: the tests patch this one

        # The pass-2 canvas: the previous clip's OWN pass-2 latent, relocated onto the upscaling grid.
        # Same relocation as the pass-1 canvas below, only the grid it arrives on differs. Without it
        # pass 2 upsamples its own pass 1, which is not what the viewer saw.
        upscaling = _inside_comfy(upscaling_latent_path, "upscaling_latent") if upscaling_latent_path.strip() else None
        upscaling_canvas = ""
        if upscaling is not None:
            upscaling_canvas = _write_canvas(load_file(str(upscaling))["latent"], full, keep, geiru_drop)
        # A saved latent wins: it is already on the grid pass 1 samples, so the carry costs no VAE
        # round trip and no resize; the pin is then byte-identical to the previous render's row.
        previous = _inside_comfy(latent_path, "latent")
        if previous is not None:
            return io.NodeOutput(
                _write_canvas(load_file(str(previous))["latent"], full, keep, geiru_drop), upscaling_canvas)
        source = _inside_comfy(video_path, "video")
        if source is None:
            return io.NodeOutput("", upscaling_canvas)
        # The 17 extra frames end the re-encoded window the way the clip itself ends, so the canvas
        # builder's Geiru drop takes the same rows it always did. Any carried count works: the window
        # is encoded as a whole number of latent steps, and the builder pins the rows that start
        # below the count.
        tail = _reencoded_tail(source, _round_up_to_h3(keep + (17 if geiru_drop else 0)))
        return io.NodeOutput(_write_canvas(tail, full, keep, geiru_drop), upscaling_canvas)


class TelaMotionContextMask(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="TelaSparkMotionContextMask",
            display_name="Tela-Spark MC: Build mask",
            category="Tela-Spark",
            description="Black on the frames to pin, white on the frames to sample.",
            inputs=[
                io.Int.Input("frames", default=39, min=5, max=14400, display_name="frames",
                             tooltip="The full length of the clip being generated, the same value as "
                                     "the Canvas node. Must be 17 * n + 5."),
                io.Int.Input("pin_frames", default=DEFAULT_TAIL_FRAMES, min=0, max=14400,
                             display_name="pin_frames",
                             tooltip="How many leading frames to pin. Must match the tail length the "
                                     "Canvas node received, or the pinned run and the canvas "
                                     "disagree and the seam tears. 0 pins nothing: a cut."),
                io.Boolean.Input("enabled", default=True, display_name="enabled",
                                 tooltip="Off makes this node output an empty path, so the sampler "
                                         "samples every frame instead of pinning the head."),
                io.String.Input("canvas_latent_path", optional=True, force_input=True, display_name="canvas_latent_path",
                                tooltip="The Canvas node's canvas_latent_path output. When it is empty "
                                        "there is nothing to continue from, so no frame is pinned."),
                io.Boolean.Input("ramp", default=False, optional=True, display_name="ramp",
                                 tooltip="On grades the pin from 0 to 1 across the carried window, so "
                                         "the model takes the head over gradually. Each released row "
                                         "is re-noised, so the head is redrawn rather than copied: on "
                                         "a near-static shot every join stepped 5.1-5.8 luma against "
                                         "2.7-2.9 with the pin held. Off holds the whole "
                                         "window at 0, a byte-exact copy of the previous clip's rows."),
            ],
            outputs=[
                io.String.Output("mask_path", display_name="mask_path",
                                 tooltip="Wire this into the sampler's Mask input."),
            ],
        )

    @classmethod
    def execute(cls, frames, pin_frames, enabled=True, canvas_latent_path=None, ramp=False):
        import numpy as np

        if not enabled or int(pin_frames) == 0 or canvas_latent_path == "":
            return io.NodeOutput("")
        full = _check_h3_frames(frames, "The mask length")
        pin = int(pin_frames)
        if pin >= full:
            raise ValueError(
                f"pin_frames ({pin}) must be below frames ({full}); otherwise nothing is sampled."
            )
        # The engine turns luma into the mask: 0 pins a row, 1 lets the sampler noise it, and a value
        # between them is a partial release — the row is denoised at a timestep of its own and its
        # velocity is scaled so it keeps following the previous clip while the model works on it.
        # `ramp` grades the window from 0 to 1 so the model takes the head over gradually; each
        # released row is re-noised, so the head is a redraw. Off, the default, holds it all at 0:
        # a byte-exact copy of the previous clip's rows.
        mask = np.zeros((full, 8, 8, 3), np.uint8)
        mask[pin:] = 255
        if ramp and pin > 1:
            mask[:pin] = (np.linspace(0.0, 1.0, pin) * 255).astype(np.uint8)[:, None, None, None]
        root = Path(folder_paths.get_temp_directory()) / "tela-spark-mc"
        root.mkdir(parents=True, exist_ok=True)
        path = Path(tempfile.mkdtemp(dir=root)) / "mask.mp4"
        _write_mp4(path, mask)
        return io.NodeOutput(str(path))


class TelaMotionContextTrim(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="TelaSparkMotionContextTrim",
            display_name="Tela-Spark MC: Trim pinned head",
            category="Tela-Spark",
            description="Cut the pinned head frames off the delivered clip, leaving the continuation.",
            inputs=[
                io.Image.Input("images", display_name="images",
                               tooltip="The sampler's decoded IMAGE output, the same one wired into "
                                       "Create Video."),
                io.Int.Input("trim_frames", default=DEFAULT_TAIL_FRAMES, min=0, max=14400,
                             display_name="trim_frames",
                             tooltip="How many leading frames to drop. Use the same value as the "
                                     "mask's pin_frames."),
                io.Audio.Input("audio", optional=True, display_name="audio",
                               tooltip="The sampler's audio, if you want the matching head cut from "
                                       "it too."),
                io.Boolean.Input("enabled", default=True, display_name="enabled",
                                 tooltip="Off passes the clip through untouched. Wire the same switch "
                                         "as the Canvas and Mask nodes so the whole chain turns off "
                                         "together."),
                io.String.Input("canvas_latent_path", optional=True, force_input=True, display_name="canvas_latent_path",
                                tooltip="The Canvas node's canvas_latent_path output. When it is empty "
                                        "there was no carried head, so nothing is trimmed."),
                io.Int.Input("tail_frames", default=0, min=0, max=14400, display_name="tail_frames",
                             tooltip="Frames to drop from the END of the clip; the audio is cut to match. "
                                     "At a join the next clip's first delivered frame re-covers about the "
                                     "last 16 frames of this one (measured with 22 carried on 243-frame "
                                     "clips), so the earlier clip of each seam drops them. 0 on the last "
                                     "clip, and 0 when the clips are not assembled into one film."),
            ],
            outputs=[
                io.Image.Output("images", display_name="images",
                                tooltip="The continuation, with the pinned head removed."),
                io.Audio.Output("audio", display_name="audio",
                                tooltip="The audio with the same leading span removed. Silent when no "
                                        "audio was wired in."),
            ],
        )

    @classmethod
    def execute(cls, images, trim_frames, audio=None, enabled=True, canvas_latent_path=None, tail_frames=0):
        cut = int(trim_frames) if enabled and canvas_latent_path != "" else 0
        end = int(images.shape[0])
        drop = int(tail_frames) if enabled else 0
        if cut == 0 and drop == 0:
            return io.NodeOutput(images.detach().cpu().contiguous(), audio)
        if cut + drop >= end:
            raise ValueError(
                f"trim_frames ({cut}) + tail_frames ({drop}) must be below the clip length ({end}); "
                f"nothing would be left."
            )
        kept = images[cut: end - drop].detach().cpu().contiguous()
        if audio is None:
            return io.NodeOutput(kept, None)
        samples = int(audio["waveform"].shape[-1])
        head = int(round(samples * cut / end))
        tail = int(round(samples * drop / end))
        trimmed = dict(audio)
        trimmed["waveform"] = audio["waveform"][..., head: samples - tail].contiguous()
        return io.NodeOutput(kept, trimmed)


class TelaMotionContextSaveLatent(io.ComfyNode):
    """Write this clip's latent so the next clip can pin it directly.

    It is the sampler's final latent: pass 2 on a two-pass render, which only `upscaling_latent_path`
    accepts, and the only latent on a one-pass render, which `latent_path` accepts. Wherever the path
    can be linked, the sampler's `Pass 1 Latent Out` (and `Pass 2 Latent Out` on a two-pass render)
    is the better route: it is written during the render and handed on as an output, so nothing has
    to be typed.
    Measured on a 1088x1920 chain: pinning a saved latent is byte-identical (mean abs 0.00000000
    across every pinned row), while the pixel round trip (decode, resize, re-encode) cost about 8
    luma per link, uniform across R/G/B.
    """

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="TelaSparkMotionContextSaveLatent",
            display_name="Tela-Spark MC: Save clip latent",
            category="Tela-Spark",
            description="Save this clip's final latent so the next clip can pin it with no "
                        "decode/re-encode round trip and no resampling.",
            is_output_node=True,
            inputs=[
                io.Latent.Input("latent", display_name="latent",
                                tooltip="The sampler's video_latent output: pass 2 on a two-pass render "
                                        "(feed the file to the next clip's upscaling_latent_path), the only "
                                        "latent on a one-pass render (feed it to latent_path)."),
                io.String.Input("filename_prefix", default="tela_mc/latent_p1",
                                display_name="filename_prefix",
                                tooltip="Saved under ComfyUI's output folder, so a manual clean-up "
                                        "of output/ finds every latent in one place. Keep the `_p1` "
                                        "at the end: scripts/prune_latents.py tells a chain's newest "
                                        "link from a leftover by it. On a two-pass render this is the "
                                        "second-pass latent: name it `_p2`."),
                io.Boolean.Input("enabled", default=True, display_name="enabled",
                                 tooltip="Off writes nothing."),
            ],
            outputs=[],
        )

    @classmethod
    def execute(cls, latent, filename_prefix, enabled=True):
        if not enabled:
            return io.NodeOutput()
        samples = latent["samples"]
        if samples.dim() != 5:
            raise ValueError(f"Expected an H3 video latent [c, t, h, w] batched, got shape {tuple(samples.shape)}.")
        if samples.shape[0] != 1:
            raise ValueError(f"MC: Save clip latent saves one clip; got a batch of {samples.shape[0]}. "
                             "Split the batch first: a canvas is one clip's latent.")
        folder, filename, counter, _, _ = folder_paths.get_save_image_path(
            filename_prefix, folder_paths.get_output_directory())
        path = Path(folder) / f"{filename}_{counter:05d}_.safetensors"
        save_latent(path, latent)
        logger.info("[Tela-Spark] Motion context: saved clip latent %s", path)
        return io.NodeOutput()


class TelaMotionContextSaveSegment(SaveVideo):
    """Save Video that hands a clip's latent paths on, so the next clip waits for this segment.

    The server takes its output nodes in no particular order, so in a chain whose segments are saved
    with Save Video a clip's segment could appear only after a later clip's whole render. With the
    next clip's MC Build Canvas fed from this node's outputs, the server has to save this clip
    before it renders the next.
    """

    # ComfyUI caches schema fields on a class and fills each only while it is None. Inherited filled
    # from the base they would hide this node's own, so they start over here whatever the base holds.
    _DESCRIPTION = _CATEGORY = _EXPERIMENTAL = _DEPRECATED = _DEV_ONLY = _API_NODE = None
    _OUTPUT_NODE = _HAS_INTERMEDIATE_OUTPUT = _INPUT_IS_LIST = _OUTPUT_IS_LIST = None
    _NOT_IDEMPOTENT = _ACCEPT_ALL_INPUTS = _RETURN_TYPES = _RETURN_NAMES = _OUTPUT_TOOLTIPS = None

    @classmethod
    def define_schema(cls):
        schema = super().define_schema()
        schema.node_id = "TelaSparkMotionContextSaveSegment"
        schema.display_name = "Tela-Spark MC: Save segment"
        schema.category = "Tela-Spark"
        schema.description = ("Save Video that hands the clip's latent paths on, so the next clip of a "
                              "chain waits for this segment to be saved.")
        schema.search_aliases = []
        # Saved in Save Video's Auto format, MP4 and H.264. The format and codec widgets stay off: a
        # path is wired, not typed, and the pack's resync reads a plain widget list.
        schema.inputs = [*schema.inputs[:2],
                         io.String.Input("pass1_latent_path", display_name="pass1_latent_path", optional=True,
                                         force_input=True,
                                         tooltip="This clip's pass1_latent_path. The output of the same name "
                                                 "goes into the next clip's MC Build Canvas . latent_path."),
                         io.String.Input("pass2_latent_path", display_name="pass2_latent_path", optional=True,
                                         force_input=True,
                                         tooltip="This clip's pass2_latent_path. The output of the same name "
                                                 "goes into the next clip's MC Build Canvas . upscaling_latent_path.")]
        schema.outputs = [*schema.outputs,
                          io.String.Output("pass1_latent_path", display_name="pass1_latent_path",
                                           tooltip="The path wired in, available once this segment is saved. "
                                                   "Wire it into the next clip's MC Build Canvas . latent_path."),
                          io.String.Output("pass2_latent_path", display_name="pass2_latent_path",
                                           tooltip="The path wired in, available once this segment is saved. "
                                                   "Wire it into the next clip's MC Build Canvas . "
                                                   "upscaling_latent_path.")]
        return schema

    @classmethod
    def execute(cls, video, filename_prefix, pass1_latent_path="", pass2_latent_path=""):
        saved = super().execute(video=video, filename_prefix=filename_prefix, format="auto")
        return io.NodeOutput(saved.args[0], pass1_latent_path, pass2_latent_path, ui=saved.ui)
