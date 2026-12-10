"""Run a separate Tela refinement pass from an upscaled H3 latent."""
from pathlib import Path
import tempfile

import folder_paths
from comfy import model_management
from comfy_api.latest import io
from safetensors.torch import load_file, save_file

from .backend import (
    LoRA, engine_passthrough_pairs, ensure_temp_root, find_executable, prepare_vram_for_subprocess,
    run_output_process, tela_subprocess_env,
)
from .nodes import MISSING_CHECKPOINT, checkpoint_names, lora_names
from .refine_request import VIDEO_SHIFT, build_request, simple_refine_sigmas, split_latents


def refine_latent(video, audio, positive, checkpoint, loras, sampler, sigmas, seed, vram_budget,
                   video_shift=VIDEO_SHIFT, engine_options=None, refmod=None):
    executable = find_executable()
    checkpoint_path = folder_paths.get_full_path_or_raise("diffusion_models", checkpoint)
    temp_root = ensure_temp_root(folder_paths.get_temp_directory())
    work = Path(tempfile.mkdtemp(prefix="tela-spark-refine-", dir=temp_root))
    request_path = work / "request.safetensors"
    output = work / "refined.safetensors"
    command = [
        str(executable), "render", "--request", str(request_path), "-o", str(output),
        "--checkpoint", str(checkpoint_path), "--audio", "none", "--preview", "off",
        "--vram-budget", vram_budget, "--lora", "none",
    ]
    for lora in loras:
        command.extend(("--lora", lora.argument()))
    for flag, value in engine_passthrough_pairs(engine_options or {}, cli=True):
        command.extend((flag, value))
    for line in str(refmod or "").splitlines():
        line = line.strip()
        if line:
            command.extend(("--refmod", line))

    try:
        save_file(build_request(video, audio, positive, sigmas, seed, sampler, video_shift), request_path)
        prepare_vram_for_subprocess(model_management)
        run_output_process(command, output, model_management.throw_exception_if_processing_interrupted,
                           "a refined H3 latent", env=tela_subprocess_env(executable))
        refined = load_file(output)["video"].unsqueeze(0)
        if refined.shape != video.shape:
            raise RuntimeError(f"Tela returned latent shape {tuple(refined.shape)}, expected {tuple(video.shape)}.")
        return {"samples": refined}
    finally:
        # Retain refined.log in ComfyUI's temp folder while deleting large intermediate tensors.
        request_path.unlink(missing_ok=True)
        output.unlink(missing_ok=True)
