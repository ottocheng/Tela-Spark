"""A shared ComfyUI interface for Tela H3 generation, upscaling, and input-latent refinement."""

from fractions import Fraction
from pathlib import Path

import comfy.sd
import comfy.utils
import folder_paths
import torch
from comfy_api.latest import InputImpl, Types, io

from .backend import (ENGINE_PASSTHROUGH, H3_FPS, engine_passthrough_values,
                      sampler_generation_audio, validate_reference_inputs)
from .latent_node import generate_latent, video_at_h3_fps
from .nodes import (
    AUDIO_VAE, ENCODER, MISSING_CHECKPOINT, REF_AUDIO_SOCKETS, REF_IMAGE_SOCKETS,
    REF_VIDEO_AUDIO_SOCKETS, REF_VIDEO_SOCKETS, TelaLoRAStack, checkpoint_names,
    collect_reference_pictures, ordered_reference_pictures, ref2va_inputs, resolve_weight,
)
from .refine_node import refine_latent
from .refine_request import (
    align_audio_latent, fit_audio_to_frames, sampling_profile, silent_audio,
    simple_refine_sigmas, split_latents, video_geometry,
)


CONDITION_VIDEO_VAE = "minimax_h3_video_vae_fp16.safetensors"

# The defaults the samplers open on.
DEFAULT_CHECKPOINT = "Minimax-h3_SingularityV3_x_10ErosMaxRaw_ref2va_pruned_int8_convrot.safetensors"
DEFAULT_TEXT_ENCODER = "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"
SELECT_ENCODER = "(select a text encoder file)"
SELECT_VAE = "(select a VAE file)"


def load_vae(selection, default_filename, cache=None):
    resolved = resolve_weight("vae", selection, default_filename)
    key = str(resolved)
    if cache is not None and key in cache:
        return cache[key]
    try:
        weights, metadata = comfy.utils.load_torch_file(key, return_metadata=True)
        vae = comfy.sd.VAE(sd=weights, metadata=metadata)
        vae.throw_exception_if_invalid()
    except Exception as error:
        if "int8" in resolved.name.lower() or "convrot" in resolved.name.lower():
            raise ValueError(
                f"ComfyUI cannot load quantized Tela Video VAE '{resolved.name}' directly. "
                f"Select an FP16 H3 Video VAE (such as {CONDITION_VIDEO_VAE}) when refining an input latent or decoding latents."
            ) from error
        raise
    if cache is not None:
        cache[key] = vae
    return vae


LATENT_FILE_FORMAT = "tela_spark_motion_context_frames_v1"


def save_latent(path, latent):
    """Write one clip's latent where MC Build Canvas reads it: a single float32 tensor `latent`, [c, t, h, w]."""
    from safetensors.torch import save_file  # here, not at module scope: the tests patch this one

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    save_file({"latent": latent["samples"][0].detach().cpu().contiguous().to(torch.float32)},
              str(path), metadata={"format": LATENT_FILE_FORMAT})
    return str(path)


def sampler_outputs(latent, audio, video_vae, *, images=None, vae_cache=None, latent_paths=("", "")):
    if images is None:
        vae = load_vae(video_vae, CONDITION_VIDEO_VAE, cache=vae_cache)
        images = vae.decode(latent["samples"])
        if images.ndim == 5:
            images = images.flatten(0, 1)
    return io.NodeOutput(latent, audio, images, *latent_paths)


def encode_conditions(mode, geometry, prompt, first, last, pictures, guides, sound, *,
                      text_encoder, video_vae, audio_vae, vae_cache=None, guide_sounds=None):
    """Build the reference conditioning through ComfyUI's MiniMaxH3ReferenceToVideo.

    `sound` is the LIST of standalone reference audios and `guides` the LIST of reference videos,
    both in socket order; `guide_sounds` maps an index to the soundtrack override for that video.
    Every one of them is handed to the encoder as a dict, which is what that node iterates — the
    Autogrow max on its own schema is a frontend cap, not a limit in execute.

    `ref_video_audio_N` pairs with `ref_video_N`, which is the node's own rule:

        soundtrack = ref_video_audios.get("ref_video_audio_" + name.rsplit("_", 1)[-1])
    """
    from comfy_extras.nodes_minimax_h3 import MiniMaxH3ImageToVideo, MiniMaxH3ReferenceToVideo

    clip = comfy.sd.load_clip(
        ckpt_paths=[str(resolve_weight("text_encoders", text_encoder, ENCODER))],
        embedding_directory=folder_paths.get_folder_paths("embeddings"),
        clip_type=comfy.sd.CLIPType.MINIMAX,
    )
    width, height, frames = geometry
    if mode == "FL2VA":
        vae = load_vae(video_vae, CONDITION_VIDEO_VAE, cache=vae_cache) if first is not None or last is not None else None
        conditions = MiniMaxH3ImageToVideo.execute(clip, vae, prompt, width, height, frames, first, last).args[0]
        return conditions, clip

    audios = [a for a in (sound or []) if a is not None]
    guide_sounds = guide_sounds or {}
    videos = [v for v in (guides or []) if v is not None]
    ref_videos, ref_video_audios, any_sound = {}, {}, False
    for index, video in enumerate(videos):
        components = video.get_components()
        ref_videos[f"ref_video_{index}"] = video_at_h3_fps(components)
        # An explicit ref_video_audio_N wins; otherwise the track the video carries itself.
        soundtrack = guide_sounds.get(index, components.audio)
        if soundtrack is not None:
            ref_video_audios[f"ref_video_audio_{index}"] = soundtrack
            any_sound = True
    vae = load_vae(video_vae, CONDITION_VIDEO_VAE, cache=vae_cache) if pictures or ref_videos else None
    reference_vae = load_vae(audio_vae, AUDIO_VAE, cache=vae_cache) if audios or any_sound else None
    conditions = MiniMaxH3ReferenceToVideo.execute(
        clip, prompt, width, height, frames, vae=vae, audio_vae=reference_vae,
        ref_images={f"ref_image_{i}": img for i, img in enumerate(pictures)},
        ref_videos=ref_videos or None,
        ref_video_audios=ref_video_audios or None,
        ref_audios={f"ref_audio_{i}": a for i, a in enumerate(audios)} or None,
    ).args[0]
    return conditions, clip


def passthrough_widgets():
    """Advanced widgets for the engine options in backend.ENGINE_PASSTHROUGH.

    Every one is socketless + advanced so the node keeps its default shape on the canvas; only
    the values the user actually changes are forwarded, so Tela's own defaults still apply.
    """
    out = []
    for socket, _key, kind, default, choices, display, tip in ENGINE_PASSTHROUGH:
        # Canvas, Canvas Latent, Mask and Upscaling Canvas Latent must be real sockets: the
        # motion-context nodes hand over file paths, and a socketless widget silently drops the
        # link — the workflow saves it, the node never shows it, and the engine gets nothing.
        connectable = socket in ("canvas", "canvas_latent", "mask", "upscaling_canvas_latent")
        common = dict(optional=True, socketless=not connectable,
                      advanced=not connectable, tooltip=tip)
        if connectable:
            common["force_input"] = True
        if kind == "combo":
            out.append(io.Combo.Input(socket, options=choices, default=default, **common))
        elif kind == "float":
            out.append(io.Float.Input(socket, default=default, min=0.0, max=100.0, step=0.01, **common))
        elif kind == "int":
            out.append(io.Int.Input(socket, default=default, min=0, max=1 << 20, **common))
        elif kind == "bool":
            out.append(io.Boolean.Input(socket, default=default, **common))
        else:
            out.append(io.String.Input(socket, default=default, multiline=False, **common))
    return out


def refmod_widget():
    """RefMod is a first-class input, not advanced: it changes what the model conditions on.

    A single reference modifier, entered as one line. The engine accepts `refmod=` more than
    once and accumulates the occurrences (Options::refmods), so the worker still splits on
    newlines, but the widget is a single-line field: one modifier per node.
    """
    return io.String.Input(
        "refmod", optional=True,
        tooltip="One reference modifier, as a bare name or a path, "
                "optionally :strength[:copies] — strength is 0..1, copies 1..10. "
                "A single 'none' or 'off' clears it.",
    )


def upscaling_inputs():
    """The second pass of a two-pass render. The engine upscales this pass's latent and samples it
    again in the same session, so no LatentUpscale bridge or second sampler is needed."""
    return [
        io.Boolean.Input("upscaling", default=False,
                         tooltip="Run a second pass: upscale this pass's latent to Upscaling_Width x Upscaling_Height "
                                 "and sample it with Upscaling_Steps, in the same engine session. Off renders one "
                                 "pass. Empty latent only."),
        io.Int.Input("upscaling_width", default=0, min=0, max=1 << 16, step=32,
                     tooltip="Pixel width of the second pass, a multiple of 32."),
        io.Int.Input("upscaling_height", default=0, min=0, max=1 << 16, step=32,
                     tooltip="Pixel height of the second pass, a multiple of 32."),
        io.Int.Input("upscaling_steps", default=2, min=1, max=100,
                     tooltip="Sampling steps of the second pass."),
        io.Float.Input("upscaling_denoise", default=0.5, min=0.01, max=1.0, step=0.01,
                       tooltip="Denoise the second pass's schedule is cut from, like a second sampler's Denoise."),
        io.Float.Input("upscaling_cfg", default=1.0, min=0.0, max=100.0, step=0.01,
                       tooltip="CFG of the second pass. Above 1 needs a negative prompt."),
        io.Float.Input("upscaling_shift", default=12.0, min=1.0, max=24.0, step=0.1,
                       tooltip="Video flow shift of the second pass. The audio shift is 3."),
        TelaLoRAStack.Input("upscaling_lora_stack", optional=True,
                            tooltip="The LoRA stack of the second pass. Leave it empty to reuse LoRA_Stack."),
    ]


def sampler_schema(node_id, display_name, model_type):
    model = io.Combo.Input("checkpoint", options=checkpoint_names(), display_name="model",
                           default=DEFAULT_CHECKPOINT,
                           tooltip="The H3 diffusion checkpoint Tela loads. Ref2VA and FL2VA "
                                   "are different checkpoints; an int8 or NVFP4 build uses less "
                                   "memory than bf16.")
    start = io.Combo.Input("start_from", options=["empty latent", "input latent"],
                         tooltip="Generate from an empty latent, or refine a populated H3 latent.")
    # The prompt is a socket fed by its own multiline text node, so an agent edits one obvious
    # `value` field instead of hunting for a position in the sampler's widgets_values array.
    prompt = io.String.Input("prompt", multiline=True, optional=True, force_input=True,
                             tooltip="What the video should show. Describe the subject, action, "
                                     "camera and lighting; put any spoken line in quotes. Tela "
                                     "has no negative prompt by default, so describe only what "
                                     "you want. Wire a PrimitiveStringMultiline node here.")
    sampling = [
          io.Combo.Input("sampler", options=["euler", "lcm"],
                         tooltip="Sampling schedule. 'lcm' pairs with the 4-step turbo fusion LoRA; "
                                 "'euler' is the plain schedule and honours Steps and Denoise."),
          io.Int.Input("steps", default=6, min=1, max=100,
                       tooltip="Euler or LCM steps. With the 4-step turbo fusion LoRA set this to 4."),
          io.Float.Input("denoise", default=1.0, min=0.0, max=1.0, step=0.01,
                         tooltip="How much of the latent to regenerate. 1.0 renders from scratch; below "
                                 "1.0 keeps the input latent's structure, which is how refinement works."),
        io.Int.Input("seed", default=66, min=0, max=0xFFFFFFFFFFFFFFFF, control_after_generate=True,

                         tooltip="Random seed. The same seed, prompt, references and settings "
                                 "reproduce the same render, which is what makes a controlled "
                                 "comparison valid."),
        io.Combo.Input("vram_budget", options=["auto", "6gb", "8gb", "12gb", "16gb"], default="auto",

                         tooltip="Cap Tela's allocation. On a unified-memory machine compare this with "
                                 "MemAvailable, NOT MemFree: MemFree stays small because the "
                                 "mmap'd weights sit in reclaimable page cache."),
    ]
    # Attention, carried over from the ComfyUI-native workflow's PathchSageAttentionKJ and
    # BlockSparseAttention nodes. Tela exposes attention precision and QKV chunking rather than
    # the same knobs, so these are the closest equivalents — see tela-spark-patch/ENGINE_PATCHES.md.
    attention = [
        io.Combo.Input("attention", options=["auto", "fp8", "int8", "fp4"], default="fp4",
                       tooltip="Attention precision. Default fp4 (NVFP4), which needs Blackwell "
                               "(sm_120/121); pick fp8 or int8 on older GPUs."),
        io.Combo.Input("sparse_attention", options=["off", "fp8", "int8", "fp4"], default="fp4",
                       tooltip="Precision for the sparse (Spark) attention path, default fp4. Only "
                               "used when Spark is on. Spark plans run on mma_int8, mma_fp8 or mma_fp4."),
        io.Combo.Input("spark", options=["off", "on"], default="on",
                       tooltip="Tela's Spark sparse attention, the method ComfyUI's "
                               "BlockSparseAttention calls 'spark-attn'. ON by default. Falls back "
                               "to dense by itself when the sparse row count is outside "
                               "[1088, 524288], during warmup, or below spark_min_rows."),
        io.Float.Input("spark_warmup", default=0.2, min=0.0, max=1.0, step=0.01,
                       tooltip="Fraction of steps that stay dense (BlockSparseAttention "
                               "start_percent)."),
        io.Int.Input("spark_min_rows", default=12288, min=0, max=1048576,
                     tooltip="Minimum rows before Spark engages (BlockSparseAttention min_tokens)."),
        io.Float.Input("spark_topk", default=0.2, min=0.01, max=0.99, step=0.01,
                     tooltip="Fraction of key blocks each query block keeps exactly "
                     "(BlockSparseAttention keep_percent, as a fraction)."),
        io.Combo.Input("qkv_chunk", options=["auto", "off", "4096", "8192", "12288", "16384"],
                       default="auto",
                       tooltip="QKV chunk size. 'auto' lets Tela pick; it turns on above ~32k rows."),
    ]
    vae_options = [SELECT_VAE, *folder_paths.get_filename_list("vae")]
    controls = [
        model,
        io.Combo.Input("text_encoder", options=[SELECT_ENCODER, *folder_paths.get_filename_list("text_encoders")],
                       default=DEFAULT_TEXT_ENCODER,
                       tooltip="Text encoder for the prompt. Leave it on the placeholder and Tela "
                               "uses the checkpoint's bundled encoder; pick a file only to "
                               "override it."),
        io.Combo.Input("video_vae", options=vae_options, default=SELECT_VAE,
                       tooltip="Select the video VAE for reference conditioning and decoding image frames."),
        io.Combo.Input("audio_vae", options=vae_options, default=SELECT_VAE,
                       tooltip="Select the H3 audio VAE for reference encoding and audio output."),
        start,
        *sampling,
        io.Float.Input("video_shift", default=12.0, min=1.0, max=24.0, step=0.1,
                       tooltip="Video flow shift. The audio shift is 3."),
        *attention,
        prompt,
    ]

    if model_type == "FL2VA":
        media = [io.Image.Input("first_frame", optional=True,
                                tooltip="The image the video must start on. Connect one to generate "
                                        "a first-last-frame video; leave both empty to fall back to "
                                        "a reference-driven render."),
                 io.Image.Input("last_frame", optional=True,
                                tooltip="The image the video must end on. Only meaningful together "
                                        "with First_Frame.")]
    elif model_type == "Ref2VA":
        media = ref2va_inputs(accept_image_batches=True)
    else:
        media = [io.Image.Input("reference_image", optional=True,

                                tooltip="The first reference picture. Acts as the opening frame when "
                                        "Last_Frame is also connected."),
                 io.Image.Input("last_frame", optional=True,
                                tooltip="The image the video must end on."),
                 *ref2va_inputs()]
    inputs = [
        io.Latent.Input("samples", display_name="h3_latent",
                       tooltip="The H3 latent to work on. With Start From set to 'empty latent' "
                               "this is the empty latent carrying the geometry; with 'input latent' "
                               "it is the latent being refined."),
        *controls,
        TelaLoRAStack.Input("lora_stack", optional=True,
                                      tooltip="Connect zero or more chained Tela Add LoRA nodes."),
        *media,
        io.Audio.Input("source_audio", optional=True,
                       tooltip="Use this soundtrack with empty latent. Ignored with input latent."),
    ]
    # Output sockets keep their ids so saved workflows still resolve; the display names are what
    # the canvas shows, and every one starts with a capital.
    outputs = [io.Latent.Output("video_latent",
                                tooltip="The H3 video latent. Connect it to a decode node, to Save Video, "
                                        "or feed it back in with Start From set to 'input latent'."),
               io.Audio.Output("audio",
                               tooltip="The audio that goes with the video, at the same length and "
                                       "frame rate. Mux it with the frames when saving.")]
    inputs.extend(upscaling_inputs())
    inputs.append(refmod_widget())
    inputs.extend(passthrough_widgets())
    inputs.append(io.Boolean.Input(
        "vae_tileshare", default=False,
        optional=True, socketless=True, advanced=True,
        tooltip="Use Tela's INT8 TileShare video decoder in empty latent mode. Tile boundaries may be visible.",
    ))
    inputs.append(io.Boolean.Input(
        "force_single_pass", default=False,
        optional=True, socketless=True, advanced=True,
        tooltip="Sample the full clip as one window in empty latent mode. If VRAM is insufficient, raise the budget or use a shorter or smaller clip.",
    ))
    outputs.append(io.Image.Output("images",
                                  tooltip="Decoded image frames at 24 fps. Audio is returned separately."))
    outputs.append(io.String.Output("pass1_latent_path",
                                    tooltip="Where this clip's pass 1 latent was written: by the engine on a "
                                            "two-pass render, by this node on a one-pass render. Wire it into "
                                            "the next clip's MC Build Canvas . latent_path. Empty when Pass 1 "
                                            "Latent Out is blank, on an input-latent refinement, or at Denoise 0."))
    outputs.append(io.String.Output("pass2_latent_path",
                                    tooltip="Where Pass 2 Latent Out wrote this clip's second-pass latent. "
                                            "Wire it into the next clip's MC Build Canvas . "
                                            "upscaling_latent_path. Empty on a one-pass render."))

    return io.Schema(
        node_id=node_id,
        display_name=display_name,
        category="Tela-Spark",
        description="Use an empty H3 latent to generate or a populated H3 latent to refine. Connect an optional stack of independently weighted Tela LoRAs.",
        inputs=inputs,
        outputs=outputs,
    )


class TelaFL2VASampler(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return sampler_schema("TelaSparkFL2VASampler", "Tela-Spark FL2VA Sampler", "FL2VA")

    @classmethod
    def execute(cls, first_frame=None, **inputs):
        return sample_h3(model_type="FL2VA", reference_image=first_frame, **inputs)


class TelaRef2VASampler(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return sampler_schema("TelaSparkRef2VASampler", "Tela-Spark Ref2VA Sampler", "Ref2VA")

    @classmethod
    def execute(cls, **inputs):
        inputs.pop("reference_video_fps", None)  # Ignore values sent by earlier API workflows.
        return sample_h3(model_type="Ref2VA", **inputs)


def sample_h3(samples, start_from, model_type, checkpoint, prompt, sampler, steps, denoise, seed,
              vram_budget, lora_stack=None, reference_image=None, last_frame=None, reference_images=None,
              reference_video=None, ref_audio_0=None, ref_video_audio_0=None, source_audio=None,
              video_shift=12.0,
              text_encoder=None, video_vae=None, audio_vae=None, *, vae_tileshare=False,
              force_single_pass=False, attention="auto", sparse_attention="off", qkv_chunk="auto",
              spark="on", spark_warmup=0.2, spark_min_rows=12288, spark_topk=0.2,
              upscaling=False, upscaling_width=0, upscaling_height=0, upscaling_steps=2, upscaling_denoise=0.5, upscaling_cfg=1.0,
              upscaling_shift=12.0, upscaling_lora_stack=None, **passthrough):
    # RefMod is a plain string; everything else comes from the ENGINE_PASSTHROUGH widgets.
    # Drop every passthrough left at its default before it reaches the engine. `--preload-codecs`
    # takes only on/off while the node's default is `auto`, so an untouched widget would otherwise
    # fail the render with "preload-codecs=auto: on or off".
    passthrough = engine_passthrough_values(passthrough)
    if passthrough.get("upscaling_canvas_latent") and "mask" not in passthrough:
        raise ValueError(
            "Upscaling Canvas Latent needs a Mask: pass 2 reads the canvas wherever the mask pins, "
            "and the file's rows past the pin window are zeros. Give MC Build Canvas a video or a "
            "pass-1 latent as well, and leave MC Build mask on.")
    # The engine takes a latent-out path as typed and resolves a relative one against its working
    # directory, while MC Build Canvas looks under ComfyUI's output folder. Resolved here, one
    # relative path serves both sides.
    output_folder = Path(folder_paths.get_output_directory()).resolve()
    for name in ("pass1_latent_out", "pass2_latent_out"):
        if passthrough.get(name):
            target = (output_folder / passthrough[name]).resolve()
            if not target.is_relative_to(output_folder):
                raise ValueError(f"{name} {passthrough[name]!r} must stay inside ComfyUI's output folder.")
            passthrough[name] = str(target)
    refmod = passthrough.pop("refmod", None)
    # The six reference pictures are explicit sockets, so they arrive in **passthrough. They
    # must be taken out before passthrough is handed to the engine as options.
    explicit_pictures = {name: passthrough.pop(name, None) for name in REF_IMAGE_SOCKETS}
    # The four ref_video_N sockets are explicit too, so they arrive in **passthrough.
    explicit_videos = {name: passthrough.pop(name, None) for name in REF_VIDEO_SOCKETS}
    # The standalone reference-audio sockets. Slot 0 is the named `ref_audio_0` parameter; slots 1
    # to 3 arrive in **passthrough and must leave it before it is handed to the engine as options,
    # or the engine rejects them as unknown flags.
    # ref_video_audio_1..N are explicit too, and pair with ref_video_1..N.
    extra_guide_sounds = {name: passthrough.pop(name, None) for name in REF_VIDEO_AUDIO_SOCKETS[1:]}
    guide_audios = {"ref_video_audio_0": ref_video_audio_0, **extra_guide_sounds}
    extra_audios = {name: passthrough.pop(name, None) for name in REF_AUDIO_SOCKETS[1:]}
    # Every standalone reference audio in socket order.
    ref_audios = [a for a in (ref_audio_0, *extra_audios.values()) if a is not None]
    for label, selection, directory, placeholder in (
        ("Text Encoder", text_encoder, "text_encoders", SELECT_ENCODER),
        ("Video VAE", video_vae, "vae", SELECT_VAE),
        ("Audio VAE", audio_vae, "vae", SELECT_VAE),
    ):
        if selection in (None, "", "auto", placeholder):
            raise ValueError(f"Select a {label} file from ComfyUI's {directory} model paths.")

    video, audio_latent = split_latents(samples)
    geometry = video_geometry(video)
    frames = geometry[2]
    vae_cache = {}
    if denoise == 0:
        if start_from == "empty latent" and source_audio is not None:
            out_audio = fit_audio_to_frames(source_audio, frames)
        elif audio_latent is not None and audio_latent.shape[-1] and torch.count_nonzero(audio_latent):
            from comfy_extras.nodes_audio import vae_decode_audio

            out_audio = vae_decode_audio(load_vae(audio_vae, AUDIO_VAE, cache=vae_cache), {"samples": audio_latent})
        else:
            out_audio = silent_audio(frames)
        return sampler_outputs({"samples": video}, out_audio, video_vae, vae_cache=vae_cache)

    if checkpoint == MISSING_CHECKPOINT:
        raise ValueError("Select a checkpoint for the Tela H3 sampler.")
    if not prompt.strip():
        raise ValueError("Enter a prompt for the Tela H3 sampler.")
    extra = collect_reference_pictures(explicit_pictures)
    extra.extend(ordered_reference_pictures(reference_images))
    videos, guide_sounds = [], {}
    for name in REF_VIDEO_SOCKETS:
        guide_video = explicit_videos.get(name)
        if guide_video is None:
            continue
        sound = guide_audios.get("ref_video_audio_" + name.rsplit("_", 1)[-1])
        if sound is not None:
            guide_sounds[len(videos)] = sound
        videos.append(guide_video)
    if reference_video is not None:
        videos.append(reference_video)  # the legacy single socket, still honoured
    videos = [InputImpl.VideoFromComponents(Types.VideoComponents(
        images=v, frame_rate=Fraction(H3_FPS))) if isinstance(v, torch.Tensor) else v
        for v in videos]
    validate_reference_inputs(model_type, primary_picture=reference_image is not None,
                              extra_picture_count=len(extra),
                              guide=bool(videos) or any(audio is not None for audio in guide_audios.values()),
                              audio=bool(ref_audios),
                              guide_count=len(videos))
    if last_frame is not None and model_type != "FL2VA":
        raise ValueError("The last frame socket is for FL2VA. Use Reference Pictures in Ref2VA.")

    first = reference_image if model_type == "FL2VA" else None
    pictures = [image for image in (reference_image, *extra) if image is not None] if model_type == "Ref2VA" else []
    sampler, sigmas = sampling_profile(sampler, steps, denoise, video_shift)
    loras = lora_stack or ()
    if start_from == "empty latent":
        if torch.count_nonzero(video) or (audio_latent is not None and torch.count_nonzero(audio_latent)):
            raise ValueError("This H3 latent contains samples. Set start_from to input latent.")
        knots = ",".join(format(sigma, ".8g") for sigma in sigmas.tolist())
        # The second pass takes the schedule a second sampler with Steps, Denoise and Video_Shift
        # would have used, and runs it in the engine's own session.
        upscaling_job = None
        if upscaling:
            if min(upscaling_width, upscaling_height) <= 0 or upscaling_width % 32 or upscaling_height % 32:
                raise ValueError("Upscaling needs Upscaling_Width and Upscaling_Height as positive multiples of 32.")
            upscaling_sigmas = simple_refine_sigmas(upscaling_steps, upscaling_denoise, upscaling_shift)
            upscaling_job = dict(
                width=upscaling_width, height=upscaling_height,
                knots=",".join(format(sigma, ".8g") for sigma in upscaling_sigmas.tolist()),
                cfg=upscaling_cfg, shift=upscaling_shift,
                # None keeps pass 1's LoRAs.
                loras=[lora.argument() for lora in upscaling_lora_stack] if upscaling_lora_stack else None,
            )
        # The generated soundtrack follows slot 1 only; the extra slots are reference material.
        audio_mode, audio_input = sampler_generation_audio(
            source_audio, ref_audios[0] if ref_audios else None)
        latent, audio, images = generate_latent(
            checkpoint, prompt, geometry, seed, vram_budget, sampler, knots, loras,
            # The legacy single `reference_video` slot must stay empty: `reference_videos` already
            # carries the whole list, and generate_latent concatenates the two, so passing
            # videos[0] here as well produced [v0, v1, v0] — three guides with the first doubled.
            pictures, None, audio_input, first, last_frame,
            video_shift=video_shift, audio_mode=audio_mode,
            # The engine's guide path pairs each video with its own soundtrack; an explicit
            # ref_video_audio_N overrides the track that video carries.
            guide_sounds=guide_sounds, reference_videos=videos,
            # Every standalone reference audio reaches the engine here. Before this only slot 0
            # did, on this branch: `audio_input` is the single positional reference_audio, and the
            # extras never left the node. The engine's ABI 5 audios/audio_count array is what
            # carries them, and the worker fills it from the job's `sounds` list.
            reference_audios=ref_audios,
            text_encoder=text_encoder, video_vae=video_vae, audio_vae=audio_vae, preview=True,
            vae_tileshare=vae_tileshare, force_single_pass=force_single_pass,
            attention=attention, sparse_attention=sparse_attention, qkv_chunk=qkv_chunk,
            spark=spark, spark_warmup=spark_warmup,
            spark_min_rows=spark_min_rows, spark_topk=spark_topk,
            engine_options=passthrough, refmod=refmod, upscaling=upscaling_job,
        )
        written = []
        for name in ("pass1_latent_out", "pass2_latent_out"):
            path = passthrough.get(name)
            if path and upscaling and not Path(path).is_file():
                raise FileNotFoundError(
                    f"The engine was asked to write {path} but did not; the next clip would carry nothing.")
            if not path:
                written.append("")
            elif upscaling:
                written.append(path)
            else:
                # The engine writes the two latents inside the refine, which a one-pass render never
                # runs. The clip's only latent is this node's, so it is written here: a 768P chain
                # then carries like a 2K one.
                written.append(save_latent(path, latent) if name == "pass1_latent_out" else "")
        return sampler_outputs(latent, audio, video_vae, images=images, latent_paths=written)

    positive, clip = encode_conditions(model_type, geometry, prompt, first, last_frame, pictures,
                                       videos, ref_audios,
                                       text_encoder=text_encoder, video_vae=video_vae, audio_vae=audio_vae,
                                       vae_cache=vae_cache, guide_sounds=guide_sounds)
    if audio_latent is not None and audio_latent.shape[-1]:
        from comfy_extras.nodes_audio import vae_decode_audio

        audio_latent = align_audio_latent(audio_latent, frames)
        out_audio = vae_decode_audio(load_vae(audio_vae, AUDIO_VAE, cache=vae_cache), {"samples": audio_latent})
    else:
        out_audio = silent_audio(frames)
    # ComfyUI tracks patchers by weak reference. Keep them alive through the VRAM handoff.
    refined = refine_latent(video, audio_latent, positive, checkpoint, loras, sampler, sigmas, seed,
                            vram_budget, video_shift, engine_options=passthrough, refmod=refmod,
                            # Forward the attention/Spark choices so the refine pass runs with the
                            # same plan as the first pass instead of silently falling back to dense.
                            attention=attention, sparse_attention=sparse_attention,
                            qkv_chunk=qkv_chunk, spark=spark, spark_warmup=spark_warmup,
                            spark_min_rows=spark_min_rows, spark_topk=spark_topk)
    del clip
    return sampler_outputs(refined, out_audio, video_vae, vae_cache=vae_cache)
