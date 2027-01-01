"""Run Tela's H3 ABI in a separate process and transfer its native video latent."""

import ctypes as c
import json
from pathlib import Path
import re
import struct
import sys


RGB = c.POINTER(c.c_uint8)
PCM = c.POINTER(c.c_float)


class Picture(c.Structure):
    _fields_ = [
        ("rgb", RGB), ("width", c.c_int), ("height", c.c_int),
        ("megapixels", c.c_double),
    ]


class Inputs(c.Structure):
    """h3_inputs as laid out by H3 ABI 2 (Tela v0.4.8)."""
    _fields_ = [
        ("guide", RGB), ("guide_frames", c.c_int), ("guide_width", c.c_int),
        ("guide_height", c.c_int), ("guide_fps", c.c_float),
        ("sheet", RGB), ("sheet_width", c.c_int), ("sheet_height", c.c_int),
        ("prompt", c.c_char_p), ("audio", PCM), ("audio_samples", c.c_int),
        ("audio_rate", c.c_int), ("audio_channels", c.c_int),
        ("width", c.c_int), ("height", c.c_int), ("frames", c.c_int),
        ("seed", c.c_uint64), ("request", c.c_char_p),
        ("sheets", c.POINTER(Picture)), ("sheet_count", c.c_int),
        ("prompt_neg", c.c_char_p), ("cfg_scale", c.c_float),
    ]


class InputsAbi4(Inputs):
    """h3_inputs as laid out by H3 ABI 4 (Tela v0.5.1+), which appends two guide-video fields
    after cfg_scale. Everything before them is byte-identical to ABI 2, so this is a plain
    subclass that adds the tail. Without these two fields every read past cfg_scale lands in
    the wrong place, which is what the h3_inputs_bytes() size check below exists to catch."""
    _fields_ = [
        ("guides", c.c_void_p),      # const h3_video*  (NULL = no guide videos)
        ("guide_count", c.c_int),
    ]


class InputsAbi5(InputsAbi4):
    """h3_inputs as laid out by H3 ABI 5, which appends the standalone reference-audio list after
    the ABI-4 guide fields. audio_count == 0 makes the engine fall back to the single legacy
    `audio` field, so an ABI-5 caller that only has one audio can leave both new fields zeroed."""
    _fields_ = [
        ("audios", c.c_void_p),      # const h3_audio*  (NULL = use the legacy `audio` field)
        ("audio_count", c.c_int),
    ]


class Audio(c.Structure):
    """h3_audio — one standalone reference audio, mirroring runtime/include/h3/engine.h."""
    _fields_ = [
        ("audio", PCM),
        ("audio_samples", c.c_int), ("audio_rate", c.c_int), ("audio_channels", c.c_int),
    ]


class Video(c.Structure):
    """h3_video — a guide video that can carry its own soundtrack. Mirrors the struct in
    runtime/include/h3/engine.h; the ABI-2 `guide` field has no audio, which is why
    Ref_Video_Audio needs this path."""
    _fields_ = [
        ("rgb", RGB),
        ("frames", c.c_int), ("width", c.c_int), ("height", c.c_int),
        ("fps", c.c_float),
        ("megapixels", c.c_double),
        ("audio", PCM),
        ("audio_samples", c.c_int), ("audio_rate", c.c_int), ("audio_channels", c.c_int),
    ]


# Set by bind() once the loaded runtime reports its ABI version. Everything that builds an
# h3_inputs must use this rather than Inputs directly, so the layout matches the engine.
INPUTS_CLASS = Inputs



class Outputs(c.Structure):
    _fields_ = [
        ("frames", RGB), ("frame_count", c.c_int), ("width", c.c_int),
        ("height", c.c_int), ("audio", PCM), ("audio_samples", c.c_int),
        ("audio_rate", c.c_int), ("latent", PCM), ("latent_floats", c.c_size_t),
        ("is_cache_hit", c.c_int), ("encode_ms", c.c_double), ("pack_ms", c.c_double),
        ("sample_ms", c.c_double), ("decode_ms", c.c_double), ("restore_ms", c.c_double),
        ("step_ms", c.POINTER(c.c_double)), ("steps", c.c_int), ("peak_bytes", c.c_size_t),
    ]


class ProgressPrefix(c.Structure):
    _fields_ = [
        ("stage", c.c_int), ("step", c.c_int), ("steps", c.c_int),
        ("block", c.c_int), ("blocks", c.c_int),
    ]


PROGRESS_FN = c.CFUNCTYPE(None, c.c_void_p, c.POINTER(ProgressPrefix))


def progress_units(stage: int, step: int, steps: int, block: int, blocks: int, fallback_steps: int) -> tuple[int, int]:
    total_steps = max(1, steps or fallback_steps)
    total = total_steps * 10 + 2
    if stage <= 0:
        return 0, total
    if stage in (1, 2):
        return 1, total
    if stage == 3:
        frac = min(1.0, max(0.0, block / max(1, blocks)))
        return min(total - 1, 1 + int((max(0, step) + frac) * 10)), total
    if stage == 4:
        return min(total - 1, 1 + (max(0, step) + 1) * 10), total
    if stage == 5:
        return total - 1, total
    if stage in (6, 7):
        return total, total
    return 0, total


class RenderProgress:
    def __init__(self, steps: int, log_path: Path):
        self.steps = steps
        self.log_path = log_path
        self.windowed = False
        self.sample_starts = 0
        # 1 for a one-pass render; 2 once an upscaling job's second SAMPLE_START arrives.
        self.pass_no = 1

    def update(self, stage: int, step: int, steps: int, block: int, blocks: int) -> tuple[int, int] | None:
        if stage == 2:  # Tela logs the plan before emitting SAMPLE_START.
            self.sample_starts += 1
            self.pass_no = min(2, self.sample_starts)
            self.steps = steps or self.steps
            try:
                with self.log_path.open(encoding="utf-8", errors="replace") as log:
                    for line in log:
                        if not line.startswith("context_window "):
                            continue
                        plan = re.search(r"\bwindows=(\d+)\b.*\bblend=(pin|average)\b", line)
                        if plan:
                            self.windowed = int(plan[1]) > 1
                            if plan[2] == "pin":
                                self.steps *= int(plan[1])
                        break
            except OSError:
                pass
        elif stage == 3 and self.windowed:
            return None
        elif stage == 4 and steps > self.steps:
            self.windowed = True
            self.steps = steps

        # Before SAMPLE_START the total is tentative. Keep its progress at zero.
        return progress_units(stage if stage >= 2 else 0, step, self.steps, block, blocks, self.steps)


def video_shape(width, height, frames, latent_floats):
    if width < 32 or height < 32 or width % 32 or height % 32 or frames < 5 or (frames - 5) % 17:
        raise RuntimeError(f"Tela returned invalid video latent dimensions: {width}x{height}, {frames} frames")
    shape = (24, ((frames - 5) // 17) * 5 + 2, height // 16, width // 16)
    if shape[0] * shape[1] * shape[2] * shape[3] != latent_floats:
        raise RuntimeError(f"Tela returned {latent_floats} floats for video latent {shape}")
    return shape


def weight_codes(path):
    """How a safetensors file stores its weights: "i8" for int8 codes, "u8" for NVFP4 (packed uint8 codes
    with fp8 block scales), "packed" for other packed codes (W4A4 keeps them in `.q_weight`), "" for none, None
    when the header cannot be read. A packed file gets no override: the engine tells those formats apart
    itself. The header alone is read, so this costs no load."""
    try:
        with open(path, "rb") as handle:
            (header_bytes,) = struct.unpack("<Q", handle.read(8))
            header = json.loads(handle.read(header_bytes))
    except (OSError, ValueError, struct.error):
        return None
    dtype_of = lambda suffix: {tensor.get("dtype") for name, tensor in header.items() if name.endswith(suffix)}
    weights, scales = dtype_of(".weight"), dtype_of(".weight_scale")
    if "U8" in dtype_of(".q_weight"):  # W4A4: packed int4 codes beside bf16 weights
        return "packed"
    if "U8" in weights:
        return "u8" if "F8_E4M3" in scales else "packed"
    return "i8" if "I8" in weights else ""


def int8_build(path):
    """Whether a checkpoint or VAE is an int8 build, by its tensors; by its name when unreadable."""
    codes = weight_codes(path)
    return "int8" in Path(path).name.lower() if codes is None else codes == "i8"


def model_quant_options(checkpoint, text_encoder, video_vae):
    """Explicit `quant=` options matching what each file actually is.

    Tela can infer these from filenames, but relying on inference is risky: the default text path
    stages a large encoder through "pinned bounce staging", which is killed during load on a
    machine with less free memory than the encoder needs. Forcing `text=w4a8` takes the host=mmap
    path instead, which completes. See the pack README's memory note.

    Tela recognises NVFP4 and INT4 checkpoints by content and nothing else, so a bf16 file has to
    be asked for or it is quantized to the int8 default on load. Its reference encoder is int8
    whatever the VAE file, and that path also drifts between runs; an unquantized VAE encodes in
    fp16 and reproduces bit for bit. What a file is, is read from its tensors, not its name."""
    options = []
    dit = weight_codes(checkpoint)
    if dit is None:
        name = Path(checkpoint).name.lower()
        dit = "u8" if "nvfp4" in name else "" if "bf16" in name else "i8"
    if dit == "u8":
        options.append("quant=dit=nvfp4")
    elif dit == "":
        options.append("quant=dit=bf16")
    if "int4" in text_encoder.lower() or "w4a8" in text_encoder.lower():
        options.append("quant=text=w4a8")
    if not int8_build(video_vae):
        options.append("quant=vae-video-enc=fp16")
    return options


# Mirrors backend.ENGINE_PASSTHROUGH. Kept as a literal because the worker runs as a standalone
# script and must not import the plugin package.
PASSTHROUGH_KEYS = {
    "gpu_limit": "gpu-limit", "preload_codecs": "preload-codecs", "cfg": "cfg",
    "prompt_neg": "prompt-neg", "facefix": "facefix", "diff_diffusion": "diff-diffusion",
    "remake": "remake", "keyframe_until": "keyframe-until", "cuda_graph": "cuda-graph",
    "pins": "pins", "canvas": "canvas", "canvas_latent": "canvas-latent",
    "pass1_latent_out": "pass1-latent-out", "pass2_latent_out": "pass2-latent-out",
    "upscaling_canvas_latent": "upscaling-canvas-latent",
    "canvas_strength": "canvas-strength", "mask": "mask", "ref_mask": "ref-mask",
    "dwd_adapter": "dwd-adapter", "window_frames": "window-frames",
    "window_overlap": "window-overlap", "window_rope": "window-rope",
}


def generation_options(job):
    knots = job["knots"]
    options = [
        f"checkpoint={job['checkpoint']}", f"text-encoder={job['text_encoder']}",
        f"video-vae={job['video_vae']}", f"video-vae-decode={job.get('video_vae_decode') or job['video_vae']}",
        f"audio-vae={job['audio_vae']}", f"tokenizer={job['tokenizer']}",
        f"vram-budget={job['vram_budget']}", f"sampler={job['sampler']}",
        # knots= alone. Do NOT add steps= alongside it: h3's parse() copies common.steps, then
        # apply_h3_extra zeroes opts.steps when it reads knots=, then a final
        # `if (common.steps > 0) opts.pack.knots.clear()` wipes the knots we just set. Both end
        # up empty and build_default_knots falls back to its 6-step default — which is exactly
        # the "schedule source=default steps=6" a 4-step request logged.
        f"knots={knots}", f"shift={job.get('shift', '12/3')}", f"audio={job.get('audio_mode', 'generate')}",
        "preview=off",
    ]
    options.extend(model_quant_options(job["checkpoint"], job["text_encoder"], job["video_vae"]))
    # Attention, mapped from the ComfyUI-native workflow's PathchSageAttentionKJ ("auto") and
    # BlockSparseAttention ("spark-attn", min_tokens=12288). Tela expresses these as attention
    # precision and QKV chunking rather than the same knobs, so "auto"/"off" leave its defaults.
    if job.get("attention") and job["attention"] != "auto":
        options.append(f"quant=attn={job['attention']}")
    if job.get("sparse_attention") and job["sparse_attention"] != "off":
        options.append(f"quant=attn-sparse={job['sparse_attention']}")
    if job.get("qkv_chunk") and job["qkv_chunk"] != "auto":
        options.append(f"qkv-chunk={job['qkv_chunk']}")
    # Tela's Spark sparse-attention plan — the counterpart of the ComfyUI-native workflow's
    # BlockSparseAttention ("spark-attn"). Its defaults already match that node
    # (warmup 0.2, min_rows 12288), so only non-default values are emitted.
    if job.get("spark", "on") == "on":
        options.append("spark=on")
        options.append(f"spark-warmup={job.get('spark_warmup', 0.2):g}")
        options.append(f"spark-min-rows={int(job.get('spark_min_rows', 12288))}")
        options.append(f"spark-topk={job.get('spark_topk', 0.2):g}")
    if job.get("vae_tileshare"):
        options.append("quant=vae-video-dec=int8:tile")
    if job.get("force_single_pass"):
        options.append(f"window-frames={job['frames']}")
    # Advanced engine options the node forwards. The node already dropped anything left at its
    # default, so every entry here is a deliberate user choice.
    for socket, key in PASSTHROUGH_KEYS.items():
        value = (job.get("engine_options") or {}).get(socket)
        if value is None or (isinstance(value, str) and not value.strip()):
            continue
        if isinstance(value, bool):
            value = "on" if value else "off"
        options.append(f"{key}={value}")
    # refmod= is repeatable and the engine accumulates occurrences, so each non-empty line
    # becomes its own option. Order is preserved.
    for line in (job.get("refmod") or "").splitlines():
        line = line.strip()
        if line:
            options.append(f"refmod={line}")
    for key in ("first_frame", "last_frame"):
        if job.get(key):
            options.append(f"{key.replace('_', '-')}={job[key]}")
    # `lora=none` clears any inherited stack, so it must sit immediately before the real entries.
    options.append("lora=none")
    options.extend(f"lora={spec}" for spec in job["loras"])
    # A two-pass job: the engine upscales pass 1's latent itself and samples it again in the same
    # session. An unconnected upscaling stack sends nothing, which the engine reads as "pass 1's LoRAs".
    upscaling = job.get("upscaling")
    if upscaling:
        options.append(f"upscaling-size={upscaling['width']}x{upscaling['height']}")
        options.append(f"upscaling-knots={upscaling['knots']}")
        options.append(f"upscaling-cfg={upscaling['cfg']:g}")
        if upscaling.get("loras") is not None:
            options.append("upscaling-lora=none")
            options.extend(f"upscaling-lora={spec}" for spec in upscaling["loras"])
    return options


def bind(library):
    """Bind the H3 C API and pin the ctypes layout to the runtime's ABI version.

    Supports ABI 2 (Tela v0.4.8), ABI 4 and ABI 5 (Tela v0.5.1+). v0.5.1 or newer is required:
    only it has `--quant text=w4a8`, whose mmap text-weight path avoids the OOM kill that v0.4.8
    hits during the pinned bounce staging."""
    global INPUTS_CLASS
    library.h3_abi_version.restype = c.c_uint32
    abi = library.h3_abi_version()
    layouts = {2: Inputs, 4: InputsAbi4, 5: InputsAbi5}
    if abi not in layouts:
        raise RuntimeError(
            f"Tela latent rendering requires H3 ABI v2, v4 or v5; this runtime reports v{abi}."
        )
    INPUTS_CLASS = layouts[abi]
    for name, structure in (
        ("h3_picture_bytes", Picture), ("h3_inputs_bytes", INPUTS_CLASS),
        ("h3_outputs_bytes", Outputs),
    ):
        measure = getattr(library, name)
        measure.restype = c.c_size_t
        if measure() != c.sizeof(structure):
            raise RuntimeError(f"Tela ABI size mismatch for {structure.__name__}.")
    library.h3_open.argtypes = [c.POINTER(c.c_char_p), c.c_int]
    library.h3_open.restype = c.c_void_p
    library.h3_error.argtypes = [c.c_void_p]
    library.h3_error.restype = c.c_char_p
    library.h3_render.argtypes = [c.c_void_p, c.POINTER(INPUTS_CLASS), c.POINTER(Outputs)]
    library.h3_render.restype = c.c_int
    library.h3_set_progress.argtypes = [c.c_void_p, c.c_void_p, c.c_void_p]
    library.h3_set_progress.restype = None
    library.h3_close.argtypes = [c.c_void_p]
    library.h3_close.restype = None


def host_memory():
    """Return (total, available) bytes, reading MemAvailable — never MemFree.

    On a unified-memory box the mmap'd safetensors weights sit in reclaimable page cache, so
    MemFree stays small while most of that memory is genuinely available, and reading it as
    headroom makes every budget decision wrong.
    """
    total = available = 0
    try:
        with open("/proc/meminfo", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                if line.startswith("MemTotal:"):
                    total = int(line.split()[1]) * 1024
                elif line.startswith("MemAvailable:"):
                    available = int(line.split()[1]) * 1024
    except OSError:
        pass
    return total, available


def render(job, output):
    import numpy as np
    from PIL import Image

    sampling = "single-pass" if job.get("force_single_pass") else "auto"
    total, available = host_memory()
    print(f"render_settings sampling={sampling} frames={job['frames']} "
          f"size={job['width']}x{job['height']} budget={job['vram_budget']} "
          f"mem_available={available / 2**30:.1f}gb/{total / 2**30:.1f}gb", file=sys.stderr, flush=True)
    path = Path(job["library"])
    library = c.CDLL(str(path))
    bind(library)
    options = generation_options(job)
    # Log the exact option list handed to h3_open. Without this, a silently-ignored option
    # (the engine only accepts its own key set; unknown keys go to the family) is invisible —
    # a 4-step request showed up in tela.log as "schedule source=default steps=6".
    print("[Tela-Spark] h3_open options:", flush=True)
    for opt in options:
        print(f"[Tela-Spark]   {opt}", flush=True)
    options = [s.encode("utf-8") for s in options]
    native_options = (c.c_char_p * len(options))(*options)
    references = []
    for image_path in job["references"]:
        with Image.open(image_path) as image:
            references.append(np.array(image.convert("RGB")))
    pictures = (Picture * len(references))(*(
        Picture(img.ctypes.data_as(RGB), img.shape[1], img.shape[0], 0.0)
        for img in references
    ))
    inputs = INPUTS_CLASS(
        prompt=job["prompt"].encode("utf-8"), width=job["width"], height=job["height"],
        frames=job["frames"], seed=job["seed"], sheets=pictures, sheet_count=len(pictures),
        cfg_scale=1.0,
    )
    # Every ref_video_N arrives as its own guide_N.npy. ABI 4 carries the whole list through
    # guides/guide_count; the ABI 2 fields are filled from the first one so an older runtime
    # still renders a single-video graph.
    keepalive = []
    entries = list(job.get("guides") or [])
    if not entries and job.get("guide"):
        # A saved graph from before ref_video_N existed sends the single legacy socket.
        legacy = {"guide": job["guide"], "guide_fps": job["guide_fps"]}
        if job.get("guide_sound"):
            legacy["guide_sound"] = job["guide_sound"]
            legacy["guide_sound_rate"] = job["guide_sound_rate"]
        entries = [legacy]
    if entries:
        first = np.load(entries[0]["guide"], mmap_mode="r", allow_pickle=False)
        keepalive.append(first)
        inputs.guide = first.ctypes.data_as(RGB)
        inputs.guide_frames, inputs.guide_height, inputs.guide_width = first.shape[:3]
        inputs.guide_fps = entries[0]["guide_fps"]
        if hasattr(inputs, "guides"):
            videos = (Video * len(entries))()
            for index, entry in enumerate(entries):
                rgb = first if index == 0 else np.load(entry["guide"], mmap_mode="r",
                                                       allow_pickle=False)
                if index:
                    keepalive.append(rgb)
                video = videos[index]
                video.rgb = rgb.ctypes.data_as(RGB)
                video.frames, video.height, video.width = rgb.shape[:3]
                video.fps = entry["guide_fps"]
                video.megapixels = 0.0
                if entry.get("guide_sound"):
                    sound = np.load(entry["guide_sound"], mmap_mode="r", allow_pickle=False)
                    keepalive.append(sound)
                    video.audio = sound.ctypes.data_as(PCM)
                    video.audio_samples, video.audio_channels = sound.shape
                    video.audio_rate = entry["guide_sound_rate"]
            inputs.guides = c.cast(videos, c.c_void_p)
            inputs.guide_count = len(entries)
            keepalive.append(videos)
            paired = [index for index, entry in enumerate(entries) if entry.get("guide_sound")]
            print(f"[Tela-Spark]   guides={len(entries)} "
                  f"(guide_sound on {paired})", flush=True)
    if job.get("sound"):
        sound = np.load(job["sound"], mmap_mode="r", allow_pickle=False)
        inputs.audio = sound.ctypes.data_as(PCM)
        inputs.audio_samples, inputs.audio_channels = sound.shape
        inputs.audio_rate = job["sound_rate"]
    # ABI 5 carries the whole standalone-audio list through audios/audio_count. The legacy
    # `audio` field above stays filled from the first clip so an ABI 2 or 4 runtime still
    # renders; `hasattr` is what keeps this off the older layouts, whose struct has no tail.
    sound_entries = list(job.get("sounds") or [])
    if len(sound_entries) > 1 and not hasattr(inputs, "audios"):
        print(f"[Tela-Spark]   WARNING: {len(sound_entries)} standalone audios supplied but "
              f"this runtime's ABI has no audios array; only the first is used", flush=True)
    if sound_entries and hasattr(inputs, "audios"):
        clips = (Audio * len(sound_entries))()
        for index, entry in enumerate(sound_entries):
            pcm = np.load(entry["sound"], mmap_mode="r", allow_pickle=False)
            keepalive.append(pcm)
            clip = clips[index]
            clip.audio = pcm.ctypes.data_as(PCM)
            clip.audio_samples, clip.audio_channels = pcm.shape
            clip.audio_rate = entry["sound_rate"]
        inputs.audios = c.cast(clips, c.c_void_p)
        inputs.audio_count = len(sound_entries)
        keepalive.append(clips)
        print(f"[Tela-Spark]   standalone-audios={len(sound_entries)} "
              f"(ABI 5 audios array)", flush=True)
    engine = library.h3_open(native_options, len(options))
    if not engine:
        raise RuntimeError(library.h3_error(None).decode("utf-8", errors="replace"))
    callback_ref = None
    progress_path = Path(job["progress_file"]) if job.get("progress_file") else None
    if progress_path is not None:
        fallback_steps = max(1, len(job.get("knots", "1,0").split(",")) - 1)
        progress = RenderProgress(fallback_steps, Path(output).with_suffix(".log"))
        last_pair = None

        def _on_progress(_ctx, event_ptr):
            nonlocal last_pair
            if not event_ptr:
                return
            ev = event_ptr.contents
            pair = progress.update(ev.stage, ev.step, ev.steps, ev.block, ev.blocks)
            if pair is None or pair == last_pair:
                return
            last_pair = pair
            value, total = pair
            try:
                # The raw stage fields travel alongside value/max so the ComfyUI side can write
                # a per-step [INFO] line; value/max alone cannot say which step is running.
                progress_path.write_text(json.dumps({
                    "value": value, "max": total,
                    "stage": int(ev.stage), "step": int(ev.step), "steps": int(ev.steps),
                    "block": int(ev.block), "blocks": int(ev.blocks),
                    "pass": progress.pass_no,
                }), encoding="utf-8")
            except OSError:
                pass

        callback_ref = PROGRESS_FN(_on_progress)
        library.h3_set_progress(engine, c.cast(callback_ref, c.c_void_p), None)
    try:
        result = Outputs()
        if library.h3_render(engine, c.byref(inputs), c.byref(result)):
            raise RuntimeError(library.h3_error(engine).decode("utf-8", errors="replace"))
        shape = video_shape(result.width, result.height, result.frame_count, result.latent_floats)
        silent_mode = job.get("audio_mode") == "none"
        if not result.latent or not result.frames or (not silent_mode and (not result.audio or result.audio_samples < 1)):
            raise RuntimeError("Tela produced an incomplete video latent, preview or audio.")
        latent = np.ctypeslib.as_array(result.latent, shape=(result.latent_floats,)).reshape(shape)
        if result.audio and result.audio_samples > 0:
            audio = np.ctypeslib.as_array(result.audio, shape=(result.audio_samples * 2,)).reshape(-1, 2)
            audio_rate = result.audio_rate
        else:
            steps = max(1, round(result.frame_count / 24 * 40))
            audio = np.zeros((steps * 800, 2), dtype=np.float32)
            audio_rate = 32000
        data = dict(latent=latent, audio=audio, audio_rate=audio_rate)
        if job.get("preview", True):
            frames_shape = (result.frame_count, result.height, result.width, 3)
            data["frames"] = np.ctypeslib.as_array(result.frames, shape=(int(np.prod(frames_shape)),)).reshape(frames_shape)
        np.savez(output, **data)
    finally:
        if callback_ref is not None:
            library.h3_set_progress(engine, None, None)
        library.h3_close(engine)


if __name__ == "__main__":
    config = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    render(config, sys.argv[2])
