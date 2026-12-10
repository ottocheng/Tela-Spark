"""ComfyUI inputs and VIDEO output for the independent Tela runtime."""
from pathlib import Path
import tempfile
import wave

import folder_paths
from comfy import model_management
from comfy_api.latest import InputImpl, Types, io
from PIL import Image

from .backend import (
    MAX_REFERENCE_AUDIOS, MAX_REFERENCE_IMAGES, MAX_REFERENCE_VIDEO_AUDIOS,
    MAX_REFERENCE_VIDEOS, LoRA, Weights, ensure_temp_root,
    find_executable,
    prepare_vram_for_subprocess, render_command, run_render, validate_reference_inputs,
)


MISSING_CHECKPOINT = "(add a MiniMax H3 video checkpoint)"
ENCODER = "qwen3vl_32b_minimax_h3_int8_convrot.safetensors"
VIDEO_VAE = "minimax_h3_video_vae_int8_convrot.safetensors"
AUDIO_VAE = "minimax_h3_audio_vae_fp32.safetensors"
TelaLoRAStack = io.Custom("TELA_SPARK_LORA_STACK")

SAMPLER_MODEL_FIELDS = {
    "checkpoint": "diffusion_models", "text_encoder": "text_encoders",
    "video_vae": "vae", "audio_vae": "vae",
}
TELA_MODEL_FIELDS = {
    "TelaSparkFL2VASampler": SAMPLER_MODEL_FIELDS,
    "TelaSparkRef2VASampler": SAMPLER_MODEL_FIELDS,
    "TelaSparkH3Sampler": SAMPLER_MODEL_FIELDS,
    "TelaSparkPikaLatent": SAMPLER_MODEL_FIELDS,
    "TelaSparkRefineLatent": {"checkpoint": "diffusion_models", "lora": "loras"},
    "TelaSparkRender": {**SAMPLER_MODEL_FIELDS, "lora": "loras"},
    "TelaSparkAddLoRA": {"lora": "loras"},
}


def normalize_prompt_model_paths(data):
    prompt = data.get("prompt")
    if not isinstance(prompt, dict):
        return data
    nodes = [node for node in prompt.values() if isinstance(node, dict)]
    if not any(node.get("class_type") in TELA_MODEL_FIELDS for node in nodes):
        return data

    names = {}
    for node in nodes:
        node_type = node.get("class_type")
        fields = ({"model_name": "latent_upscale_models"} if node_type == "LatentUpscaleModelLoader"
                  else TELA_MODEL_FIELDS.get(node_type, {}))
        inputs = node.get("inputs")
        if not isinstance(inputs, dict):
            continue
        for name, category in fields.items():
            value = inputs.get(name)
            if not isinstance(value, str) or not ("/" in value or chr(92) in value):
                continue
            if category not in names:
                names[category] = folder_paths.get_filename_list(category)
            options = names[category]
            if value not in options:
                canonical = value.replace(chr(92), "/")
                matches = [option for option in options if option.replace(chr(92), "/") == canonical]
                if len(matches) == 1:
                    inputs[name] = matches[0]
    return data


def find_weight(category: str, filename: str) -> Path:
    for candidate in folder_paths.get_filename_list(category):
        if Path(candidate).name.casefold() == filename.casefold():
            return Path(folder_paths.get_full_path_or_raise(category, candidate)).resolve()
    raise FileNotFoundError(f"Add {filename} to ComfyUI's {category} model paths.")


def resolve_weight(category: str, selection: str, default_filename: str) -> Path:
    if selection in ("auto", None):
        return find_weight(category, default_filename)
    return Path(folder_paths.get_full_path_or_raise(category, selection)).resolve()


def checkpoint_names() -> list[str]:
    return folder_paths.get_filename_list("diffusion_models") or [MISSING_CHECKPOINT]


def save_reference(tensor, path: Path) -> Path | None:
    if tensor is None:
        return None
    if len(tensor) != 1:
        raise ValueError("Tela reference inputs accept one image each.")
    frame = tensor[0].detach().cpu()
    if frame.ndim == 3 and frame.shape[-1] == 1:
        frame = frame.repeat(1, 1, 3)
    elif frame.ndim == 3 and frame.shape[-1] >= 3:
        frame = frame[..., :3]
    pixels = (frame.clamp(0, 1) * 255).byte().numpy()
    Image.fromarray(pixels).save(path)
    return path


def reference_audio_samples(audio):
    waveform = audio["waveform"]
    if waveform.shape[0] != 1 or waveform.shape[1] not in (1, 2) or waveform.shape[2] == 0:
        raise ValueError("Tela takes one non-empty mono or stereo reference audio clip.")
    return waveform[0].detach().cpu().transpose(0, 1).float().clamp(-1, 1).contiguous()


def save_audio_reference(audio, path: Path) -> Path:
    samples = reference_audio_samples(audio)
    pcm = (samples * 32767).round().numpy().astype("<i2").tobytes()
    with wave.open(str(path), "wb") as output:
        output.setnchannels(samples.shape[1])
        output.setsampwidth(2)
        output.setframerate(audio["sample_rate"])
        output.writeframes(pcm)
    return path


# Every reference picture is its own socket, so all nine are visible on the node instead of
# appearing only as the Autogrow group is expanded.
REF_IMAGE_SOCKETS = tuple(f"ref_image_{i}" for i in range(MAX_REFERENCE_IMAGES))
# Every reference video is its own socket too. The engine takes up to k_max_guides of them.
REF_VIDEO_SOCKETS = tuple(f"ref_video_{i}" for i in range(MAX_REFERENCE_VIDEOS))
# Standalone reference audio, numbered from 0 like ref_image_N and ref_video_N. This used to be a
# single socket called `ref_audio`; slot 0 keeps that role under the consistent name.
REF_AUDIO_SOCKETS = tuple(f"ref_audio_{i}" for i in range(MAX_REFERENCE_AUDIOS))
# ref_video_audio_N belongs to ref_video_N — index-paired, as in ComfyUI's node.
REF_VIDEO_AUDIO_SOCKETS = tuple(f"ref_video_audio_{i}" for i in range(MAX_REFERENCE_VIDEO_AUDIOS))


def ref2va_inputs(*, accept_image_batches=False):
    video_types = [io.Video, io.Image] if accept_image_batches else [io.Video]
    video_tip = ("Connect a VIDEO, or an IMAGE frame batch at 24 fps."
                 if accept_image_batches else "One reference video.")
    return [
        *[io.Image.Input(name, optional=True,
                         tooltip=f"Reference picture {index + 1} of {MAX_REFERENCE_IMAGES}. "
                                 "Pictures are numbered in socket order.")
          for index, name in enumerate(REF_IMAGE_SOCKETS)],
        # The standalone reference audios come BEFORE the reference videos, on Otto's instruction.
        # ComfyUI's own node orders them the other way round (images, videos, video audios,
        # audios); the pairing rule is unchanged, only where the sockets sit on the canvas.
        *[io.Audio.Input(name, optional=True,
                         tooltip=f"Reference audio {index + 1} of {MAX_REFERENCE_AUDIOS}. "
                                 "Leave empty to skip this slot. More audio references can also "
                                 "come from the reference videos or RefMod.")
          for index, name in enumerate(REF_AUDIO_SOCKETS)],
        *[io.MultiType.Input(name, types=video_types, optional=True,
                             tooltip=f"Reference video {index + 1} of {MAX_REFERENCE_VIDEOS}. "
                                     f"{video_tip} Each video carries its own soundtrack.")
          for index, name in enumerate(REF_VIDEO_SOCKETS)],
        *[io.Audio.Input(name, optional=True,
                         tooltip=f"Soundtrack of ref_video_{index} — index-paired, as in ComfyUI's "
                                 "node. Leave empty to use the audio track that video carries.")
          for index, name in enumerate(REF_VIDEO_AUDIO_SOCKETS)],
    ]


def collect_reference_video_audios(sockets):
    """The soundtrack overrides, keyed by index so ref_video_audio_N pairs with ref_video_N."""
    return {index: sockets[name] for index, name in enumerate(REF_VIDEO_AUDIO_SOCKETS)
            if sockets.get(name) is not None}


def collect_reference_audios(sockets):
    """Every connected standalone reference audio, in socket order."""
    return [sockets[name] for name in REF_AUDIO_SOCKETS if sockets.get(name) is not None]


def collect_reference_pictures(sockets):
    """Turn the explicit ref_image_N values into the ordered picture list."""
    return ordered_reference_pictures({name: sockets.get(name) for name in REF_IMAGE_SOCKETS})


def collect_reference_videos(sockets):
    """Every connected ref_video_N, in socket order."""
    return [sockets[name] for name in REF_VIDEO_SOCKETS if sockets.get(name) is not None]


def _reference_sort_key(item):
    name = item[0]
    suffix = name.rsplit("_", 1)[-1]
    return (0, int(suffix)) if suffix.isdigit() else (1, name)


def ordered_reference_pictures(reference_images):
    return [image for _, image in sorted((reference_images or {}).items(), key=_reference_sort_key) if image is not None]


def lora_names() -> list[str]:
    return ["none", *folder_paths.get_filename_list("loras")]


class TelaAddLoRA(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="TelaSparkAddLoRA",
            display_name="Tela-Spark Add LoRA",

            category="Tela-Spark",
            description="Append an H3 LoRA to an optional existing Tela LoRA stack.",
            inputs=[
                io.Combo.Input("lora", options=lora_names(),
                               tooltip="The LoRA file to append. 'none' passes the incoming stack through "
                                       "unchanged, which is how you leave a slot empty in a chain."),
                io.Float.Input("strength", default=1.0, min=-2.0, max=2.0, step=0.05,

                               tooltip="How strongly the LoRA applies. 1.0 is the trained strength; 0 "
                                       "disables it; negative values push the opposite way."),
                io.Combo.Input("apply_mode", options=["branch", "fold", "ref"],
                               tooltip="branch keeps the LoRA as a separate branch; fold merges it into the "
                                       "weights (needs an unquantized base); ref is the reference-only mode."),
                TelaLoRAStack.Input("stack", optional=True,
                                    tooltip="Connect the previous Tela-Spark Add LoRA node to chain several."),
            ],
            outputs=[TelaLoRAStack.Output("stack",
                                          tooltip="This LoRA appended to the incoming stack. Connect it to "
                                                  "the next Add LoRA node, or to a Sampler's Lora input.")],
        )

    @classmethod
    def execute(cls, lora, strength, apply_mode, stack=None):
        entries = tuple(stack or ())
        if lora != "none" and strength:
            path = Path(folder_paths.get_full_path_or_raise("loras", lora)).resolve()
            entries += (LoRA(path, strength, apply_mode),)
        return io.NodeOutput(entries)


