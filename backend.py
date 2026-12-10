"""Build and execute an isolated Tela CLI render."""
from dataclasses import dataclass
from pathlib import Path
import gc
import json
import logging
import math
import os
import shutil
import signal
import subprocess

from .install import load_runtime_release, runtime_directory


logger = logging.getLogger(__name__)

H3_FPS = 24
# Socket counts follow ComfyUI's MiniMaxH3ReferenceToVideo, whose Autogrow templates are
# ref_image_ (max 9), ref_video_ (max 3), ref_video_audio_ (max 3) and ref_audio_ (max 3).
# Otto asked for 6 / 4 / 4 / 4. The Autogrow max is a FRONTEND cap: that node's execute loops walk
# the dict with no cap, so passing a fourth entry works.
MAX_REFERENCE_IMAGES = 6
MAX_REFERENCE_VIDEOS = 4
# ref_video_audio_N is the soundtrack of ref_video_N — index-paired, exactly as in ComfyUI's node.
MAX_REFERENCE_VIDEO_AUDIOS = 4
# The patched engine's ABI 5 allows 16 standalone audios; this is the number of sockets offered.
MAX_REFERENCE_AUDIOS = 4

# Engine options that reach Tela but are not part of the main sampler controls. Each entry is
# (socket, engine key, kind, default, accepted values or None, display name, tooltip).
#
# `kind` drives both the widget and how the value is forwarded:
#   combo  -> emitted as-is unless it equals `default`
#   float  -> emitted unless it equals `default`
#   int    -> emitted unless it equals `default`
#   bool   -> emitted as on/off unless it equals `default`
#   text   -> emitted unless empty
#
# `crf` and `pix-fmt` are deliberately absent: they belong to write_clip() in engine/media.cpp,
# the CLI's mp4 writer. The node path returns an npz and lets ComfyUI's SaveVideo encode, so
# passing them as engine options would land in Options::extra and throw "unknown option" at the
# H3 layer. `shots` is a CLI storyboard file with no node equivalent.
ENGINE_PASSTHROUGH = (
    ("gpu_limit", "gpu-limit", "combo", "auto",
     ["auto", "off", "50%", "60%", "70%", "80%", "90%", "100%"], "GPU Limit",
     "Cap the share of GPU memory Tela may use. 'auto' leaves Tela's own choice."),
    ("preload_codecs", "preload-codecs", "combo", "auto", ["auto", "on", "off"], "Preload Codecs",
     "Load the VAE codecs up front instead of on first use. Costs memory, saves a reload."),
    ("cfg", "cfg", "float", 0.0, None, "CFG Scale",
     "Classifier-free guidance scale. 0 or 1 disables CFG."),
    ("prompt_neg", "prompt-neg", "text", "", None, "Negative Prompt",
     "Negative prompt used when CFG Scale is above 1."),
    ("facefix", "facefix", "bool", False, None, "Face Fix",
     "Run Tela's face-fix pass on the decoded frames."),
    ("diff_diffusion", "diff-diffusion", "combo", "auto", ["auto", "on", "off"], "Diff Diffusion",
     "Tela's diff-diffusion mode."),
    ("remake", "remake", "bool", False, None, "Remake",
     "Tela's remake mode."),
    ("keyframe_until", "keyframe-until", "float", 0.0, None, "Keyframe Until",
     "Fraction of the schedule before keyframe conditioning takes over (0..1)."),
    ("cuda_graph", "cuda-graph", "combo", "auto", ["auto", "on", "off"], "CUDA Graph",
     "Capture the sampling loop in a CUDA graph. Faster per step, more memory."),
    ("pins", "pins", "text", "", None, "Pins",
     "Frame indices to pin, comma or space separated. Empty or 'off' pins nothing."),
    ("canvas", "canvas", "text", "", None, "Canvas",
     "Path to a canvas image."),
    ("canvas_latent", "canvas-latent", "text", "", None, "Canvas Latent",
     "Path to a latent from a previous render (MC: Save clip latent). Pins it directly and "
     "skips the VAE encode, which removes the per-link round trip that darkens a long chain."),
    ("canvas_strength", "canvas-strength", "float", 1.0, None, "Canvas Strength",
     "How hard the pinned canvas rows are enforced. 1.0 duplicates them exactly; below 1.0 the "
     "model regenerates the region guided by the previous clip, so accumulated artifacts stop "
     "compounding. 0.92 is a measured-good default for long chains."),
    ("mask", "mask", "text", "", None, "Mask",
     "Path to a mask, optionally path[:invert][:grow=<px>][:feather=<px>]."),
    ("ref_mask", "ref-mask", "text", "", None, "Ref Mask",
     "Path to a reference mask, or 'off'."),
    ("dwd_adapter", "dwd-adapter", "text", "", None, "DWD Adapter",
     "Path to a DiT adapter overlay folded in at load."),
    ("window_frames", "window-frames", "int", 0, None, "Window Frames",
     "Sample in windows of this many frames. 0 samples the whole clip."),
    ("window_overlap", "window-overlap", "int", 0, None, "Window Overlap",
     "Frames of overlap between windows. 0 disables overlap."),
    ("window_rope", "window-rope", "combo", "local", ["local", "global"], "Window Rope",
     "RoPE mode across sampling windows."),
)


def engine_passthrough_values(values: dict) -> dict:
    """Drop the passthrough options the user left at their default, keeping everything else.

    The node legitimately offers values the engine will not take. `--preload-codecs` accepts only
    `on` or `off` while the node's default is `auto`, so forwarding an untouched default fails the
    whole render with `preload-codecs=auto: on or off`. Dropping defaults before the worker sees
    them is what makes "leave it alone" mean "use Tela's own default".

    Keys that are not passthrough options pass through untouched: the explicit `ref_image_N` and
    `ref_video_N` sockets arrive in the same dict and must survive.
    """
    known = {entry[0] for entry in ENGINE_PASSTHROUGH}
    kept = {key: value for key, value in values.items() if key not in known}
    for socket, _key, kind, default, _choices, _display, _tip in ENGINE_PASSTHROUGH:
        if socket not in values:
            continue
        value = values[socket]
        if kind == "text":
            if not str(value or "").strip():
                continue
            kept[socket] = str(value).strip()
        elif kind == "bool":
            if bool(value) == bool(default):
                continue
            kept[socket] = value
        else:
            if value == default:
                continue
            kept[socket] = value
    return kept


def engine_passthrough_pairs(values: dict, *, cli: bool = False):
    """Turn widget values into engine option pairs, skipping anything left at its default.

    Returns a list of strings for the worker's option array, or (flag, value) tuples when
    `cli=True` for the refine path's command line.
    """
    out = []
    for socket, key, kind, default, _choices, _display, _tip in ENGINE_PASSTHROUGH:
        if socket not in values:
            continue
        value = values[socket]
        if kind == "text":
            if not str(value or "").strip():
                continue
            emitted = str(value).strip()
        elif kind == "bool":
            if bool(value) == bool(default):
                continue
            emitted = "on" if value else "off"
        else:
            if value == default:
                continue
            emitted = value
        out.append((f"--{key}", str(emitted)) if cli else f"{key}={emitted}")
    return out
MIN_GUIDE_FRAMES = 5
TELA_SUMMARY_PREFIXES = (
    "render_settings ", "context_window ", "context_window_prompts ",
    "dit_load ", "dit_stream ", "stages ", "decode video_vae:", "render ·", "[tela:perf]",
)


def validate_guide_frames(frame_count: int) -> None:
    if frame_count < MIN_GUIDE_FRAMES:
        raise ValueError(f"The Tela reference video needs at least {MIN_GUIDE_FRAMES} frames at {H3_FPS} fps.")


def reference_frame_indices(frame_count: int, source_fps: float) -> list[int]:
    if frame_count < 1 or not math.isfinite(source_fps) or source_fps <= 0:
        raise ValueError("The Tela reference video needs frames and a positive frame rate.")
    output_count = max(1, round(frame_count * H3_FPS / source_fps))
    return [min(int(index * source_fps / H3_FPS), frame_count - 1) for index in range(output_count)]


def ensure_temp_root(directory: str | Path) -> Path:
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    return root


def prepare_vram_for_subprocess(model_management) -> None:
    model_management.throw_exception_if_processing_interrupted()
    gc.collect()
    model_management.unload_all_models()
    gc.collect()
    model_management.soft_empty_cache()


def make_comfy_progress_callback():
    try:
        from comfy_api.latest import ComfyAPISync
        api = ComfyAPISync()
    except Exception:
        return None

    def report(value: int, total: int) -> None:
        try:
            api.execution.set_progress(value, total)
        except Exception:
            pass

    return report


@dataclass(frozen=True)
class Weights:
    checkpoint: Path
    text_encoder: Path
    video_vae: Path
    audio_vae: Path
    lora: Path | None = None


@dataclass(frozen=True)
class LoRA:
    path: Path
    strength: float
    mode: str = "branch"

    def argument(self) -> str:
        return f"{self.path}:{self.strength:g}:{self.mode}"


def find_executable() -> Path:
    configured = os.environ.get("TELA_EXECUTABLE")
    if configured:
        executable = Path(configured).expanduser().resolve()
        if not executable.is_file():
            raise FileNotFoundError(f"TELA_EXECUTABLE points to a missing file: {executable}")
        return executable

    name = "tela"
    root = Path(__file__).resolve().parent
    release = load_runtime_release(root)
    if release is not None:
        managed = runtime_directory(root / ".runtime", release) / "bin" / name
        if managed.is_file():
            return managed

    local = root / ".runtime" / "tela" / "bin" / name
    if local.is_file():
        return local

    on_path = shutil.which(name)
    if on_path:
        return Path(on_path).resolve()
    raise FileNotFoundError(
        "Tela was not found. On Linux aarch64 run `python install.py` from the plugin folder to "
        "build it, or set TELA_EXECUTABLE to an installed runtime. Tela ships no aarch64 release "
        "archive, so there is nothing to place next to install.py on this platform."
    )


def runtime_root(executable: Path) -> Path:
    adjacent = executable.parent
    if (adjacent / "assets").is_dir():
        return adjacent
    if adjacent.name.lower() != "bin" and executable.with_name("libh3.so").is_file():
        return adjacent
    return adjacent.parent


def find_h3_library(executable: Path) -> Path:
    candidates = (
        runtime_root(executable) / "lib" / "libh3.so",
        executable.with_name("libh3.so"),
    )
    for path in candidates:
        if path.is_file():
            return path
    locations = ", ".join(map(str, candidates))
    raise FileNotFoundError(f"Tela's H3 library was not found. Checked: {locations}")


def tela_subprocess_env(executable: Path, *, library: Path | None = None):
    if library is None:
        try:
            library = find_h3_library(executable)
        except FileNotFoundError:
            return None
    directory = str(library.parent)
    inherited = os.environ.get("LD_LIBRARY_PATH", "")
    paths = [item for item in inherited.split(":") if item and item != directory]
    return {**os.environ, "LD_LIBRARY_PATH": ":".join([directory, *paths])}


def probe_tela_runtime(executable: Path):
    try:
        result = subprocess.run(
            [str(executable), "doctor", "--json"],
            capture_output=True, encoding="utf-8", errors="replace", timeout=20,
            env=tela_subprocess_env(executable),
        )
    except subprocess.TimeoutExpired as error:
        raise RuntimeError("Tela did not respond to the CUDA check within 20 seconds.") from error
    except OSError as error:
        raise RuntimeError(f"Could not start Tela: {error}") from error

    try:
        report = json.loads(result.stdout)
    except json.JSONDecodeError as error:
        detail = result.stderr.strip() or f"exit code {result.returncode}"
        raise RuntimeError(f"Tela did not return a diagnostic report: {detail[:500]}") from error
    # ABI 2 (Tela v0.4.8), 4 (stock v0.5.1) and 5 (v0.5.1 with this pack's engine patch) are all
    # supported; latent_worker.bind() picks the matching ctypes layout and still verifies every
    # struct size against the engine. Keep this set in step with `layouts` there — when it was
    # narrower than the worker's, the Check Runtime node reported a perfectly usable ABI 5 runtime
    # as incompatible while every render through the sampler worked.
    if not isinstance(report, dict) or report.get("abi_version") not in (2, 4, 5):
        found = report.get("abi_version") if isinstance(report, dict) else "no report"
        raise RuntimeError(
            f"This Tela runtime is incompatible. The plugin supports H3 ABI 2, 4 or 5; "
            f"this runtime reports {found}."
        )
    # The CLI's top-level status also requires its own model folder and FFmpeg.
    # ComfyUI locates weights and handles sampler input/output separately.
    gpu = report.get("gpu") or {}
    if not isinstance(gpu, dict) or gpu.get("ok") is not True:
        raise RuntimeError("Tela started, but it could not initialize an NVIDIA CUDA device.")
    # Carry the ABI version through so nodes can report which layout bind() will use.
    gpu["abi_version"] = report.get("abi_version")
    return gpu


def validate_reference_inputs(mode, *, primary_picture, extra_picture_count, guide, audio,
                              guide_count=1):
    if mode != "Ref2VA" and (extra_picture_count or guide or audio):
        raise ValueError("Extra reference pictures, a guide video and reference audio require Ref2VA.")
    picture_count = int(primary_picture) + extra_picture_count
    if picture_count > MAX_REFERENCE_IMAGES:
        raise ValueError(f"Ref2VA takes at most {MAX_REFERENCE_IMAGES} reference pictures "
                         "across all image inputs.")
    if guide and guide_count > MAX_REFERENCE_VIDEOS:
        raise ValueError(f"Ref2VA takes at most {MAX_REFERENCE_VIDEOS} reference videos.")
    if audio and not (picture_count or guide):
        raise ValueError("Reference audio needs at least one picture or guide video.")


def sampler_generation_audio(keep_audio, reference_audio):
    if keep_audio is not None:
        return "forced", keep_audio
    return "generate", reference_audio


def render_command(
    *, executable, weights, prompt_file, output, mode, width, height, frames,
    steps, seed, sampler, shift, lora_strength, audio, vram_budget,
    reference_image=None, last_frame=None, reference_images=(),
    reference_video=None, reference_audio=None, extra_loras=(),
) -> list[str]:
    if width <= 0 or height <= 0 or width % 32 or height % 32:
        raise ValueError("Width and height must be positive multiples of 32.")
    if frames < 5 or (frames - 5) % 17:
        raise ValueError("H3 video frames must be 17 × n + 5, for example 73 or 124.")
    if mode == "Ref2VA" and last_frame is not None:
        raise ValueError("The last frame input is available only with FL2VA.")
    validate_reference_inputs(
        mode, primary_picture=reference_image is not None, extra_picture_count=len(reference_images),
        guide=reference_video is not None, audio=reference_audio is not None,
    )
    if audio == "forced" and reference_video is None and reference_audio is None:
        raise ValueError("Forced audio requires a reference audio clip or a guide video with sound.")

    command = [
        str(executable), "render",
        "--checkpoint", str(weights.checkpoint),
        "--text-encoder", str(weights.text_encoder),
        "--video-vae", str(weights.video_vae),
        "--video-vae-decode", str(weights.video_vae),
        "--audio-vae", str(weights.audio_vae),
        "--prompt", f"@{prompt_file}",
        "--width", str(width), "--height", str(height), "--frames", str(frames),
        "--steps", str(steps), "--seed", str(seed), "--sampler", sampler,
        "--shift", shift, "--cfg", "1.0", "--audio", audio,
        "--vram-budget", vram_budget, "--preview", "off", "--lora", "none",
        "-o", str(output),
    ]
    loras = (LoRA(weights.lora, lora_strength), *extra_loras) if weights.lora is not None else extra_loras
    for lora in loras:
        command.extend(["--lora", lora.argument()])
    if reference_image is not None:
        flag = "--first-frame" if mode == "FL2VA" else "--ref"
        command.extend([flag, str(reference_image)])
    for picture in reference_images:
        command.extend(["--ref", str(picture)])
    if reference_video is not None:
        command.extend(["--guide", str(reference_video)])
    if reference_audio is not None:
        command.extend(["--ref", str(reference_audio)])
    if last_frame is not None:
        command.extend(["--last-frame", str(last_frame)])
    return command


def run_render(command, output: Path, check_interrupted) -> None:
    for executable in ("ffmpeg", "ffprobe"):
        if shutil.which(executable) is None:
            raise FileNotFoundError(f"{executable} is missing from the ComfyUI process PATH.")
    run_output_process(command, output, check_interrupted, "an MP4",
                       env=tela_subprocess_env(Path(command[0])))


def _terminate_process_tree(process: subprocess.Popen) -> None:
    if hasattr(os, "killpg"):
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except OSError:
            pass
    if process.poll() is None:
        process.kill()
    process.wait()


# Engine stage ids from `h3_stage` in native/include/h3/engine.h. The worker forwards the raw
# numbers, so name them here for the log.
_STAGE_NAMES = {
    0: "encode start", 1: "encode done", 2: "sample start", 3: "block",
    4: "sampling step", 5: "decode start", 6: "decode done", 7: "done", 8: "calibrate",
}


def _log_stage(stage, step, steps, block, blocks) -> None:
    """Write one [INFO] line per stage/step change.

    The engine prints nothing between `codecs evicted text_encoder after encode` and the closing
    `render · …` line, so a long render is silent for minutes. It does emit progress events through
    h3_set_progress, and those already drive ComfyUI's progress bar — this surfaces the same events
    in the log so a run can be followed without watching the UI.

    `step` is a 0-based index (see h3_progress_event), so it is shown 1-based. Stages that are not
    step-based (encode, decode) print no step numbers: "decode done 0/4" would say nothing.
    """
    if stage is None:
        return
    name = _STAGE_NAMES.get(stage, f"stage {stage}")
    if stage in (3, 4) and steps:
        # BLOCK and STEP_X0 both carry the sampling step; BLOCK adds a block counter for windowed
        # renders, where the step is spread across blocks.
        shown = (step or 0) + 1
        if stage == 3 and blocks:
            logger.info("[Tela-Spark] sampling step %s/%s · block %s/%s",
                        shown, steps, block, blocks)
        else:
            logger.info("[Tela-Spark] sampling step %s/%s", shown, steps)
    else:
        logger.info("[Tela-Spark] %s", name)


def _read_progress(progress_file: Path | None, last_reported, on_progress, last_stage=None):
    if progress_file is None or not progress_file.is_file():
        return last_reported, last_stage
    try:
        payload = json.loads(progress_file.read_text(encoding="utf-8"))
        current = (int(payload["value"]), int(payload["max"]))
    except (OSError, ValueError, KeyError, TypeError):
        return last_reported, last_stage

    stage = payload.get("stage")
    key = (stage, payload.get("step"), payload.get("block"))
    if key != last_stage:
        _log_stage(stage, payload.get("step"), payload.get("steps"),
                   payload.get("block"), payload.get("blocks"))
        last_stage = key

    if on_progress is not None and current != last_reported and current[1] > 0:
        on_progress(*current)
        return current, last_stage
    return last_reported, last_stage


def run_output_process(
    command, output: Path, check_interrupted, description: str,
    *, progress_file: Path | None = None, on_progress=None, env=None,
) -> None:
    log_path = output.with_suffix(".log")
    check_interrupted()
    last_reported = None
    last_stage = None
    popen_kwargs = {"start_new_session": True}
    with log_path.open("wb") as log:
        process = subprocess.Popen(
            command, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
            env=env, **popen_kwargs,
        )
        try:
            while process.poll() is None:
                check_interrupted()
                last_reported, last_stage = _read_progress(
                    progress_file, last_reported, on_progress, last_stage)
                try:
                    process.wait(timeout=0.25)
                except subprocess.TimeoutExpired:
                    continue
            last_reported, last_stage = _read_progress(
                progress_file, last_reported, on_progress, last_stage)
        finally:
            if process.poll() is None:
                _terminate_process_tree(process)

    _emit_tela_summary(log_path)
    if process.returncode or not output.is_file() or not output.stat().st_size:
        with log_path.open("rb") as log:
            log.seek(max(0, log_path.stat().st_size - 8192))
            tail = log.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Tela did not produce {description} (exit {process.returncode}). Log: {log_path}\n{tail}")


def _emit_tela_summary(log_path: Path) -> None:
    try:
        with log_path.open(encoding="utf-8", errors="replace") as log:
            for raw_line in log:
                line = raw_line.strip()
                # Evicting the text encoder after encode_prompt is the intended low-memory path
                # (the log line is tagged perf:warn by the engine because it costs a reload if the
                # prompt changes). It is not a fault, so it must not surface as a WARNING and trip
                # "fix the warnings" sweeps. Other perf:warn lines stay at WARNING.
                if line.startswith("[tela:perf:warn]") and "text_evictions=" in line:
                    logger.info("[Tela-Spark] %s", line)
                elif line.startswith(("[tela:perf:warn]", "tela: context windowing enabled")):
                    logger.warning("[Tela-Spark] %s", line)
                elif line.startswith(TELA_SUMMARY_PREFIXES):
                    logger.info("[Tela-Spark] %s", line)
                elif line.startswith("window_step "):
                    logger.debug("[Tela-Spark] %s", line)
    except OSError:
        return
    logger.debug("[Tela-Spark] Process log retained at %s", log_path)
