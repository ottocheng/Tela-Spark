"""A Ref2VA render whose latent can feed the native H3 latent upscaler."""

import json
from pathlib import Path
import sys
import tempfile

import folder_paths
import numpy as np
import torch
from comfy import model_management

from .backend import (
    H3_FPS, ensure_temp_root, find_executable, find_h3_library, make_comfy_progress_callback,
    prepare_vram_for_subprocess, reference_frame_indices, run_output_process, runtime_root, tela_subprocess_env,
    validate_guide_frames,
)
from .nodes import (
    AUDIO_VAE, ENCODER, VIDEO_VAE, reference_audio_samples, resolve_weight, save_reference,
)


def video_at_h3_fps(components):
    frames = components.images
    fps = float(components.frame_rate)
    resampled = frames if (fps == H3_FPS and len(frames)) else frames[reference_frame_indices(len(frames), fps)]
    validate_guide_frames(len(resampled))
    return resampled


def generate_latent(checkpoint, prompt, geometry, seed, vram_budget, sampler, knots, loras,
                    images, reference_video, reference_audio, first=None, last=None, *, preview=False,
                    guide_sounds=None, reference_videos=(), reference_audios=(), engine_options=None,
                    refmod=None,
                    video_shift=12.0, audio_mode="generate", text_encoder="auto", video_vae="auto", audio_vae="auto",
                    vae_tileshare=False, force_single_pass=False,
                    attention="auto", sparse_attention="off", qkv_chunk="auto",
                    spark="on", spark_warmup=0.2, spark_min_rows=12288, spark_topk=0.2, upscaling=None):
    executable = find_executable()
    library = find_h3_library(executable)
    tokenizer = runtime_root(executable) / "assets" / "qwen2-tokenizer"
    if not (tokenizer / "vocab.json").is_file():
        raise FileNotFoundError("Tela latent generation requires the bundled tokenizer.")

    width, height, frames = geometry
    temp_root = ensure_temp_root(folder_paths.get_temp_directory())
    with tempfile.TemporaryDirectory(prefix="tela-spark-input-", dir=temp_root) as directory:
        work = Path(directory)
        references = [
            save_reference(image, work / f"reference-{index}.png")
            for index, image in enumerate(images, start=1)
        ]
        media = {}
        # Every ref_video_N is written out as its own guide_N.npy, plus its own soundtrack.
        # reference_videos is the explicit ref_video_N list; reference_video is the legacy single
        # socket, kept so saved graphs still resolve.
        videos = [v for v in (*reference_videos, reference_video) if v is not None]
        guides = []
        first_guide_sound = None
        for index, video in enumerate(videos):
            components = video.get_components()
            guide = work / f"guide_{index}.npy"
            rgb = (video_at_h3_fps(components)[..., :3].detach().cpu().clamp(0, 1) * 255).byte()
            np.save(guide, rgb.numpy(), allow_pickle=False)
            entry = {"guide": str(guide), "guide_fps": H3_FPS}
            sound = components.audio
            # Ref_Video_Audio, when wired, overrides the track ref_video_0 carries itself.
            # index-paired, as in ComfyUI's node: ref_video_audio_N overrides ref_video_N's track
            if guide_sounds and guide_sounds.get(index) is not None:
                sound = guide_sounds[index]
            if index == 0:
                first_guide_sound = sound
            if sound is not None:
                guide_audio = work / f"guide_audio_{index}.npy"
                np.save(guide_audio, reference_audio_samples(sound).numpy(), allow_pickle=False)
                entry.update(guide_sound=str(guide_audio), guide_sound_rate=sound["sample_rate"])
            guides.append(entry)
        if guides:
            media["guides"] = guides
            # The ABI 2 fields describe the first guide; ABI 4 carries the full list.
            media.update(guide=guides[0]["guide"], guide_fps=H3_FPS)
            if "guide_sound" in guides[0]:
                media.update(guide_sound=guides[0]["guide_sound"],
                             guide_sound_rate=guides[0]["guide_sound_rate"])
            if reference_audio is None:
                reference_audio = first_guide_sound
        if reference_audio is not None:
            sound = work / "audio.npy"
            np.save(sound, reference_audio_samples(reference_audio).numpy(), allow_pickle=False)
            media.update(sound=str(sound), sound_rate=reference_audio["sample_rate"])
        # Every standalone reference audio, slot 0 included. The legacy `sound` field above stays
        # filled from the first one so an ABI 2 or 4 runtime still renders; ABI 5 reads the whole
        # list from `sounds` and fills the engine's audios/audio_count array.
        # `reference_audio` is slot 0 when the soundtrack is generated, and `source_audio` when it
        # is forced, so the identity check is what keeps slot 0 from being written twice.
        clips = [reference_audio] if reference_audio is not None else []
        clips += [clip for clip in (reference_audios or ())
                  if clip is not None and clip is not reference_audio]
        if clips:
            sounds = []
            for index, clip in enumerate(clips):
                path = work / ("audio.npy" if index == 0 else f"audio_{index}.npy")
                if index:
                    np.save(path, reference_audio_samples(clip).numpy(), allow_pickle=False)
                sounds.append({"sound": str(path), "sound_rate": clip["sample_rate"]})
            media["sounds"] = sounds
        if audio_mode == "forced" and reference_audio is None:
            raise ValueError("Forced audio needs a reference audio clip or a guide video with an audio track.")
        # Keep tela.log in ComfyUI's temp folder for post-run inspection and failed renders.
        output_dir = Path(tempfile.mkdtemp(prefix="tela-spark-latent-", dir=temp_root))
        output = output_dir / "tela.npz"
        progress_file = output_dir / "progress.json"
        # A two-pass render's first-pass latent: what the next clip in a chain pins.
        pass1 = output_dir / "pass1.safetensors"
        config = work / "render.json"
        config.write_text(json.dumps({
            "library": str(library),
            "tokenizer": str(tokenizer),
            "checkpoint": str(Path(folder_paths.get_full_path_or_raise("diffusion_models", checkpoint)).resolve()),
            "text_encoder": str(resolve_weight("text_encoders", text_encoder, ENCODER)),
            "video_vae": str(resolve_weight("vae", video_vae, VIDEO_VAE)),
            "audio_vae": str(resolve_weight("vae", audio_vae, AUDIO_VAE)),
            "sampler": sampler, "knots": knots, "loras": [lora.argument() for lora in loras],
            "shift": f"{video_shift:g}/3", "audio_mode": audio_mode,
            "first_frame": str(save_reference(first, work / "first.png")) if first is not None else None,
            "last_frame": str(save_reference(last, work / "last.png")) if last is not None else None,
            "references": [str(path) for path in references],
            "prompt": prompt, "width": width, "height": height, "frames": frames,
            "seed": seed, "vram_budget": vram_budget, "preview": preview,
            "vae_tileshare": vae_tileshare,
            "force_single_pass": force_single_pass,
            "attention": attention, "sparse_attention": sparse_attention,
            "qkv_chunk": qkv_chunk,
            "spark": spark, "spark_warmup": spark_warmup,
            "spark_min_rows": spark_min_rows, "spark_topk": spark_topk,
            "progress_file": str(progress_file),
            **media,
            "engine_options": engine_options or {},
            "refmod": refmod or "",
            "upscaling": upscaling,
            "pass1_latent_out": str(pass1) if upscaling else None,
        }), encoding="utf-8")
        worker = Path(__file__).resolve().with_name("latent_worker.py")
        prepare_vram_for_subprocess(model_management)
        try:
            description = "a native H3 latent with Force Single Pass enabled" if force_single_pass else "a native H3 latent"
            run_output_process(
                [sys.executable, str(worker), str(config), str(output)],
                output, model_management.throw_exception_if_processing_interrupted, description,
                progress_file=progress_file, on_progress=make_comfy_progress_callback(),
                env=tela_subprocess_env(executable, library=library),
                # Tag the lines so a two-pass render's log says which pass they came from. A job that
                # upscales runs both passes in this one process, so it names a label per pass and the
                # backend picks the one the worker reports.
                pass_label=("[Pass 1]", "[Pass 2]") if upscaling else "[Pass 1]",
            )
            with np.load(output, allow_pickle=False) as data:
                latent = {"samples": torch.from_numpy(data["latent"]).unsqueeze(0)}
                if "latent_pass1" in data.files:
                    latent["pass1_samples"] = torch.from_numpy(data["latent_pass1"]).unsqueeze(0)
                audio = {
                    "waveform": torch.from_numpy(data["audio"]).transpose(0, 1).unsqueeze(0).contiguous(),
                    "sample_rate": int(data["audio_rate"]),
                }
                preview_frames = torch.from_numpy(data["frames"]).float().div_(255) if preview else None
            return latent, audio, preview_frames
        finally:
            output.unlink(missing_ok=True)
            progress_file.unlink(missing_ok=True)
            pass1.unlink(missing_ok=True)
