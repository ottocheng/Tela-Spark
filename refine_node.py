"""Run a separate Tela refinement pass from an upscaled H3 latent."""
from pathlib import Path
import tempfile

import folder_paths
from comfy import model_management
from safetensors.torch import load_file, save_file

from .backend import (
    engine_passthrough_pairs, ensure_temp_root, find_executable, make_comfy_progress_callback,
    prepare_vram_for_subprocess,
    run_output_process, tela_subprocess_env,
)
from .refine_request import VIDEO_SHIFT, build_request


def refine_latent(video, audio, positive, checkpoint, loras, sampler, sigmas, seed, vram_budget,
                   video_shift=VIDEO_SHIFT, engine_options=None, refmod=None,
                   attention="auto", sparse_attention="off", qkv_chunk="auto",
                   spark="on", spark_warmup=0.2, spark_min_rows=12288, spark_topk=0.2):
    """Run the second pass on Tela with the SAME attention/spark settings as the first.

    The attention and Spark sparse-attention choices are named parameters of `sample_h3` and NOT
    members of `ENGINE_PASSTHROUGH`, so they never reached this function and never reached the
    engine: pass 2 silently ran dense attention whatever pass 1 had been given, which is far
    slower where Spark applies. They are forwarded here with the identical option spellings the
    worker uses in `latent_worker.generation_options`:
        quant=attn=<attention>, quant=attn-sparse=<sparse>, qkv-chunk=<qkv>,
        spark=on, spark-warmup=, spark-min-rows=, spark-topk=
    `auto`/`off` stay silent exactly as they do on the pass-1 path.
    """
    executable = find_executable()
    checkpoint_path = folder_paths.get_full_path_or_raise("diffusion_models", checkpoint)
    temp_root = ensure_temp_root(folder_paths.get_temp_directory())
    work = Path(tempfile.mkdtemp(prefix="tela-spark-refine-", dir=temp_root))
    request_path = work / "request.safetensors"
    output = work / "refined.safetensors"
    progress_path = work / "progress.json"
    command = [
        str(executable), "render", "--request", str(request_path), "-o", str(output),
        "--progress-file", str(progress_path),
        "--checkpoint", str(checkpoint_path), "--audio", "none", "--preview", "off",
        "--vram-budget", vram_budget, "--lora", "none",
    ]
    for lora in loras:
        command.extend(("--lora", lora.argument()))
    for flag, value in engine_passthrough_pairs(engine_options or {}, cli=True):
        command.extend((flag, value))
    # Attention precision + Spark sparse attention, mirroring latent_worker.generation_options.
    # Without these the refine pass silently ran dense.
    if attention and attention != "auto":
        command.extend(("--quant", f"attn={attention}"))
    if sparse_attention and sparse_attention != "off":
        command.extend(("--quant", f"attn-sparse={sparse_attention}"))
    if qkv_chunk and qkv_chunk != "auto":
        command.extend(("--qkv-chunk", str(qkv_chunk)))
    if spark == "on":
        command.extend(("--spark", "on"))
        command.extend(("--spark-warmup", f"{float(spark_warmup):g}"))
        command.extend(("--spark-min-rows", str(int(spark_min_rows))))
        command.extend(("--spark-topk", f"{float(spark_topk):g}"))
    for line in str(refmod or "").splitlines():
        line = line.strip()
        if line:
            command.extend(("--refmod", line))

    try:
        save_file(build_request(video, audio, positive, sigmas, seed, sampler, video_shift), request_path)
        prepare_vram_for_subprocess(model_management)
        run_output_process(command, output, model_management.throw_exception_if_processing_interrupted,
                           "a refined H3 latent", env=tela_subprocess_env(executable),
                           progress_file=progress_path, on_progress=make_comfy_progress_callback(),
                           pass_label="[Pass 2]")
        refined = load_file(output)["video"].unsqueeze(0)
        if refined.shape != video.shape:
            raise RuntimeError(f"Tela returned latent shape {tuple(refined.shape)}, expected {tuple(video.shape)}.")
        return {"samples": refined}
    finally:
        # Retain refined.log in ComfyUI's temp folder while deleting large intermediate tensors.
        request_path.unlink(missing_ok=True)
        output.unlink(missing_ok=True)
