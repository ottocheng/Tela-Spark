"""Motion-context chains: carry the tail of the previous clip into the next generation, then trim it off.

MiniMax's Motion Context pins a run of frames from the previous clip as never-denoised rows at the
head of the new clip, so the new clip continues from poses that already exist, and takes them off
the delivered result. Tela has no such node; its canvas + mask path does the job when the canvas is
the previous clip's own frames, brought back to the grid the next clip's first pass samples:

    MC: Build Canvas   takes the previous clip's delivered video, resizes its last carried frames to
                       the pass-1 size for the clip's shape and re-encodes them with the FP16 VAE
    MC: Build mask     black over exactly the carried span
    MC: Trim pinned head  takes the carried span off the saved video

The carried frames are the ones the viewer saw, not the first pass's latent: a 2K two-pass render
delivers refined frames, and a continuation that starts from the unrefined latent re-draws them.

ComfyUI has no memory between queue items, so `video_path` is a field you type the previous run's
path into. The canvas node decides and the other two follow it through `canvas_latent_path`: when
it found nothing to carry — no previous clip, a blank path, a missing file, carried frames 0 (a
cut) — nothing is pinned and nothing trimmed, and the render starts from the empty latent.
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

from .backend import H3_FPS
from .sampler_node import CONDITION_VIDEO_VAE, load_vae

logger = logging.getLogger(__name__)

# The tail length MiniMax's Motion Context opens on: 22 frames is the longest window that is a
# whole number of latent steps without spending seconds of the render on frames you discard.
DEFAULT_TAIL_FRAMES = 22

_FORMAT = "tela_spark_motion_context_frames_v1"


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
            description="Carry the previous clip's delivered video into this render's pin window: its last "
                        "carried frames, resized to the pass-1 size and re-encoded.",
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
                io.String.Input("video_path", display_name="video_path", multiline=False,
                                tooltip="The previous clip's delivered video: a path inside ComfyUI's output, "
                                        "input or temp folder. Its last carried frames are resized to the "
                                        "pass-1 size for its shape (1344x768, 768x1344 or 768x768) and "
                                        "re-encoded with the FP16 video VAE. A field you type the path "
                                        "into, not a socket: carrying the previous run is a dependency "
                                        "cycle inside one graph. Blank, or not rendered yet, carries nothing."),
            ],
            outputs=[
                io.String.Output("canvas_latent_path", display_name="canvas_latent_path",
                                 tooltip="Wire this into the sampler's Canvas Latent input."),
            ],
        )

    @classmethod
    def execute(cls, frames, tail_frames, enabled=True, geiru_drop=False, video_path=""):
        if not enabled or int(tail_frames) == 0:
            return io.NodeOutput("")
        full = _check_h3_frames(frames, "The canvas length")
        keep = int(tail_frames)
        if keep >= full:
            raise ValueError(
                f"tail_frames ({keep}) must be below frames ({full}); nothing would be sampled."
            )
        source = _inside_comfy(video_path, "video")
        if source is None:
            return io.NodeOutput("")
        # The 17 extra frames end the re-encoded window the way the clip itself ends, so the canvas
        # builder's Geiru drop takes the same rows it always did. Any carried count works: the window
        # is encoded as a whole number of latent steps, and the builder pins the rows that start
        # below the count.
        tail = _reencoded_tail(source, _round_up_to_h3(keep + (17 if geiru_drop else 0)))
        return io.NodeOutput(_write_canvas(tail, full, keep, geiru_drop))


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
            ],
            outputs=[
                io.String.Output("mask_path", display_name="mask_path",
                                 tooltip="Wire this into the sampler's Mask input."),
            ],
        )

    @classmethod
    def execute(cls, frames, pin_frames, enabled=True, canvas_latent_path=None):
        import numpy as np

        if not enabled or int(pin_frames) == 0 or canvas_latent_path == "":
            return io.NodeOutput("")
        full = _check_h3_frames(frames, "The mask length")
        pin = int(pin_frames)
        if pin >= full:
            raise ValueError(
                f"pin_frames ({pin}) must be below frames ({full}); otherwise nothing is sampled."
            )
        # The engine turns luma into the mask: 0 pins a row, 1 lets the sampler noise it.
        mask = np.zeros((full, 8, 8, 3), np.uint8)
        mask[pin:] = 255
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
    def execute(cls, images, trim_frames, audio=None, enabled=True, canvas_latent_path=None):
        cut = int(trim_frames) if enabled and canvas_latent_path != "" else 0
        count = int(images.shape[0])
        if cut == 0:
            return io.NodeOutput(images.detach().cpu().contiguous(), audio)
        if cut >= count:
            raise ValueError(
                f"trim_frames ({cut}) must be below the clip length ({count}); "
                f"nothing would be left."
            )
        kept = images[cut:].detach().cpu().contiguous()
        if audio is None:
            return io.NodeOutput(kept, None)
        samples = int(audio["waveform"].shape[-1])
        span = int(round(samples * cut / count))
        trimmed = dict(audio)
        trimmed["waveform"] = audio["waveform"][..., span:].contiguous()
        return io.NodeOutput(kept, trimmed)
