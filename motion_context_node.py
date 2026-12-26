"""Motion-context chains: carry the tail of the previous clip into the next generation, then trim it off.

MiniMax's Motion Context pins a run of frames from the previous clip as never-denoised rows at the
head of the new clip, so the new clip continues from poses that already exist, and takes them off
the delivered result. Tela has no such node; its canvas + mask path does the job when the canvas is
the previous clip's own latent:

    MC: Save clip latent    writes the latent the sampler's FIRST pass sampled, as safetensors
    MC: Build canvas latent  cuts the carried rows out of that file into a canvas on the grid the
                             next clip's pass 1 samples (a latent cannot be resized)
    MC: Build mask           black over exactly the carried span
    MC: Trim pinned head     takes the carried span off the saved video

ComfyUI has no memory between queue items, so `latent_path` is a field you type the previous run's
path into. The canvas node decides and the other two follow it through `canvas_latent_path`: when
it found nothing to carry — no previous clip, a blank path, a missing file, carried frames 0 (a
cut) — nothing is pinned and nothing trimmed, and the render starts from the empty latent.
"""

import logging
from pathlib import Path

import folder_paths
import subprocess
import tempfile
import torch
from comfy_api.latest import io
from safetensors.torch import save_file

from .backend import H3_FPS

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


class TelaMotionContextCanvasLatent(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="TelaSparkMotionContextCanvasLatent",
            display_name="Tela-Spark MC: Build canvas latent",
            category="Tela-Spark",
            description="Carry the previous clip's latent into this render's pin window, so the engine "
                        "pins real latent rows instead of a re-encode of the previous clip's pixels.",
            inputs=[
                io.String.Input("latent_path", display_name="latent_path", multiline=False,
                                tooltip="The file MC: Save clip latent wrote on the previous run. This is "
                                        "a field you type the path into, not a socket: latent carry is a "
                                        "dependency cycle if it is wired inside one graph."),
                io.Int.Input("frames", default=39, min=5, max=14400, display_name="frames",
                             tooltip="The full length of the clip being generated. Must be 17 * n + 5 "
                                     "(22, 39, 56, 73 ...). Set it to the same value as the sampler's "
                                     "latent length, or the pinned rows land in the wrong place."),
                io.Int.Input("tail_frames", default=DEFAULT_TAIL_FRAMES, min=0, max=14400,
                             display_name="tail_frames",
                             tooltip="How many frames to carry over from the end of the previous clip. "
                                     "The mask must pin the same number. 0 carries nothing: this shot "
                                     "starts on a cut and renders on its own timeline."),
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
            ],
            outputs=[
                io.String.Output("canvas_latent_path", display_name="canvas_latent_path",
                                 tooltip="Wire this into the sampler's Canvas Latent input."),
            ],
        )

    @classmethod
    def execute(cls, latent_path, frames, tail_frames, enabled=True, geiru_drop=False):
        if not enabled or int(tail_frames) == 0:
            return io.NodeOutput("")
        full = _check_h3_frames(frames, "The canvas length")
        keep = int(tail_frames)
        if keep >= full:
            raise ValueError(
                f"tail_frames ({keep}) must be below frames ({full}); nothing would be sampled."
            )
        raw_path = str(latent_path or "").strip()
        given = Path(raw_path)
        roots = (Path(folder_paths.get_output_directory()),
                 Path(folder_paths.get_input_directory()),
                 Path(folder_paths.get_temp_directory()))
        candidates = (given,) if given.is_absolute() else tuple(root / given for root in roots)
        source = None
        contained = False
        for candidate in candidates:
            if not any(folder_paths.is_within_directory(str(root), str(candidate)) for root in roots):
                continue
            contained = True
            if candidate.is_file():
                source = candidate.resolve()
                break
        if source is None:
            if not contained:
                raise ValueError(
                    f"Motion context: latent_path {raw_path!r} must be inside ComfyUI's output, "
                    f"input or temp directory."
                )
            # Nothing to carry: the first clip of a chain, or a run that has not happened yet. The sampler
            # starts from the empty latent, exactly as it does with the node switched off.
            logger.info("[Tela-Spark] Motion context: %s; this clip starts from the empty latent",
                        "no previous clip given" if not raw_path.strip() else f"no latent at {raw_path!r}")
            return io.NodeOutput("")

        from safetensors.torch import load_file as _load, save_file as _save

        prev = _load(str(source))["latent"]
        if prev.dim() != 4:
            raise ValueError(f"Expected a [c, t, h, w] latent, got {tuple(prev.shape)}.")
        if prev.shape[0] != 24:
            raise ValueError(f"Expected a 24-channel H3 latent, got {prev.shape[0]} channels.")
        prev_rows = prev.shape[1]
        if prev_rows < 2 or (prev_rows - 2) % 5:
            raise ValueError(f"Expected an H3 latent with 5 * n + 2 temporal rows, got {prev_rows}.")
        prev_frames = (prev_rows - 2) // 5 * 17 + 5
        # Same grouping the engine uses: a 17-frame clip advances 5 latent rows, plus the
        # leading row for frame 0. Rows whose start frame is below the pin window are pinned.
        starts = _latent_starts(full)
        pinned = [i for i, start in enumerate(starts) if start < keep]
        if not pinned:
            raise ValueError(f"tail_frames ({keep}) pins no latent rows of {full} frames.")
        count = len(pinned)
        if prev_rows < count:
            raise ValueError(f"The previous latent has {prev_rows} rows, "
                             f"fewer than the {count} the pin window needs.")

        # The non-carried rows are the EMPTY latent — zeros — not the previous clip's average.
        # The reference implementation "writes them straight into this clip's latent", leaving
        # the rest as the empty latent the sampler would have started from. Filling with a mean
        # instead puts real content in rows the model is meant to generate from scratch, which
        # is why the carried head came out matching neither the tail nor the head.
        latent_rows = 2 if full <= 5 else (full - 5) // 17 * 5 + 2
        height, width = prev.shape[2], prev.shape[3]
        canvas_latent = torch.zeros((24, latent_rows, height, width),
                                    dtype=prev.dtype, device=prev.device)
        # Geiru drop: H3's last frames come out degraded and the motion winds down the way the
        # model was trained to finish a clip, which stiffens the motion after the join. Dropping
        # the previous clip's last 17 frames (one whole latent cycle, so the arithmetic stays
        # exact) and carrying the frames just before them makes those frames again.
        offset = 0
        if geiru_drop:
            prev_starts = _latent_starts(prev_frames)
            offset = sum(1 for start in prev_starts if start >= prev_frames - 17)
        source_end = prev_rows - offset
        if source_end - count < 0:
            raise ValueError(f"The previous latent has {prev_rows} rows; "
                             f"{count} carried + {offset} dropped does not fit.")
        tail_rows = prev[:, source_end - count: source_end]
        for slot, row in enumerate(pinned):
            canvas_latent[:, row] = tail_rows[:, slot]

        root = Path(folder_paths.get_temp_directory()) / "tela-spark-mc"
        root.mkdir(parents=True, exist_ok=True)
        path = Path(tempfile.mkdtemp(dir=root)) / "canvas_latent.safetensors"
        _save({"latent": canvas_latent.contiguous().to(torch.float32)}, str(path),
              metadata={"format": _FORMAT})
        return io.NodeOutput(str(path))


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

class TelaMotionContextSaveLatent(io.ComfyNode):
    """Write the latent the FIRST pass sampled, so the next run can pin it with --canvas-latent.

    That latent sits on the grid pass 1 samples again on the next clip, and a latent cannot be resized.
    It is also the fix for chain drift: the next run pins THIS latent instead of decoding the clip
    to pixels and re-encoding it. Measured on a 1088x1920 chain, the pixel round trip cost about
    8 luma per link, uniform across R/G/B, while the source stayed flat.
    """

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="TelaSparkMotionContextSaveLatent",
            display_name="Tela-Spark MC: Save clip latent",
            category="Tela-Spark",
            description="Save this clip's first-pass H3 latent so the next run can pin it directly, with "
                        "no decode/re-encode round trip and no resampling.",
            is_output_node=True,
            inputs=[
                io.Latent.Input("latent", display_name="latent",
                                tooltip="The sampler's video_latent output."),
                io.String.Input("filename_prefix", default="tela_mc/latent",
                                display_name="filename_prefix",
                                tooltip="Saved under the ComfyUI output folder."),
            ],
            outputs=[
                io.String.Output("latent_path", display_name="latent_path",
                                 tooltip="Wire this into the Canvas node's latent_path input."),
            ],
        )

    @classmethod
    def execute(cls, latent, filename_prefix):
        from safetensors.torch import save_file

        # A two-pass render sampled its first pass on the grid the next clip's pass 1 samples; a single-pass
        # render's own samples already sit there.
        samples = latent["pass1_samples"] if "pass1_samples" in latent else latent["samples"]
        if samples.dim() != 5:
            raise ValueError(f"Expected an H3 video latent [c, t, h, w] batched, got shape {tuple(samples.shape)}.")
        # The engine reads a single clip as [24, t, h, w]; a batch of 1 is unwrapped here.
        tensor = samples[0] if samples.shape[0] == 1 else samples
        folder, filename, counter, _, _ = folder_paths.get_save_image_path(
            filename_prefix, folder_paths.get_output_directory())
        path = Path(folder) / f"{filename}_{counter:05d}_.safetensors"
        path.parent.mkdir(parents=True, exist_ok=True)
        save_file({"latent": tensor.detach().cpu().contiguous().to(torch.float32)},
                  str(path), metadata={"format": _FORMAT})
        return io.NodeOutput(str(path))


