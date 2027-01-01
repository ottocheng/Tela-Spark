# Tela-Spark

Run [Sfumato Tela](https://github.com/sfumato-ai/tela) inside ComfyUI for MiniMax H3
reference-to-video and first/last-frame-to-video on DGX Spark (aarch64).

Tela is a separate CUDA engine, not a ComfyUI model loader. This pack starts a Tela process,
hands it decoded tensors, and returns the resulting latent, audio and frames into the graph.

Two things make it more than a thin wrapper:

- **It builds the engine for you.** As of this writing, Tela publishes no aarch64 release, so on DGX Spark there is no supported runtime
  to download. `install.py` clones the pinned tag, applies the engine patch, builds, and verifies
  the result.
- **It carries an engine patch.** Stock Tela v0.5.1 cannot load the turbo *fusion* LoRA, cannot
  take more than one reference audio, and caps Spark at 131,072 rows, so a 1080p remake runs dense.
  See [What the engine patch adds](#what-the-engine-patch-adds).

---

## Contents

- [Requirements](#requirements)
- [Install](#install)
- [Models](#models)
- [Nodes](#nodes)
- [Wiring a render](#wiring-a-render)
- [Reference inputs](#reference-inputs)
- [Attention and Spark](#attention-and-spark)
- [Motion context](#motion-context)
- [Example workflows](#example-workflows)
- [What the engine patch adds](#what-the-engine-patch-adds)
- [Development checks](#development-checks)
- [Troubleshooting](#troubleshooting)
- [Credit](#credit)
- [Licence](#licence)

---

## Requirements

| | |
|---|---|
| **Machine** | Linux **aarch64** with an NVIDIA GPU. On any other platform the installer does nothing and says so — use a runtime you already have. |
| **Build tools** | `git`, **CMake 3.28 or newer** (upstream's `native/CMakeLists.txt` requires it), the CUDA toolkit (`nvcc`), and Ninja or make. |
| **Runtime tools** | `ffmpeg` and `ffprobe` on the ComfyUI process's `PATH` — MC: Build Canvas reads the previous clip with them, and MC: Build mask writes its mask as an mp4. |
| **ComfyUI** | Recent enough to ship `comfy_extras/nodes_minimax_h3.py` and `comfy_extras/nodes_resolution.py`. The bundled examples use `Empty MiniMax H3 AV Latent`, and only the FL2VA one uses ComfyUI's `Resolution Selector`. Built and tested on ComfyUI 0.49.0 with frontend 1.62.3; the examples use subgraphs and the pack's `Set`/`Get` nodes, which the frontend resolves. |
| **Python** | 3.10 or newer. The pack adds no packages — `requirements.txt` lists no packages on purpose. Run the installer with the interpreter that runs ComfyUI. |
| **Disk** | About 2.1 GB for the source tree and its build directory (2.0 GB of that is `tela/build`), plus ~100 MB for the installed runtime. |

---

## Install

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/ottocheng/Tela-Spark.git
./Tela-Spark/install_tela_spark.sh          # or: cd Tela-Spark && python install.py
```

Either command runs `Tela-Spark/install.py`; the wrapper only picks ComfyUI's interpreter for you.

What it does, in order:

1. Clones `sfumato-ai/tela` at **v0.5.1** into `Tela-Spark/tela/` and checks the commit.
2. Applies `tela-spark-patch/engine-abi5-adaln-full.patch`, resetting the tracked files to the
   pinned commit first if an older revision of that patch left them half-applied.
3. Configures with Ninja (or Makefiles if Ninja is missing), builds, and installs into
   `Tela-Spark/.runtime/tela-v0.5.1-linux-aarch64`.
4. Copies the patched `engine.h` into the runtime and checks it declares ABI 5.
5. Writes the engine patch's hash and the pinned commit into the runtime (`tela-spark-engine.txt`).
6. Starts the runtime once (`bin/tela --version`) and requires it to report `abi v5`.
7. Prints an environment report: ffmpeg, the two ComfyUI core modules, which of the model files
   the bundled examples name are missing, and which of the examples' input files are not in
   ComfyUI's `input` folder yet.

An existing runtime is reused only while it was built from the engine patch in this checkout. A
runtime with no stamp or a different one is rebuilt, incrementally, because `tela/` and its build
folder are kept. That is what carries a pulled engine patch to the machine, and it happens once for
a runtime built before 25 Dec 2026, which has no stamp. Until then ComfyUI's log says
`The runtime was not built from the engine patch this pack ships now`.

The CUDA architecture comes from `TELA_CUDA_ARCH` if you set it, otherwise from the first visible
CUDA device. Set it explicitly when you build on a machine whose GPU torch cannot see:

```bash
TELA_CUDA_ARCH=89 python install.py     # example: Ada
```

Nothing of Tela's source or binaries is committed to this repository — `tela/` and `.runtime/` are
gitignored, and the patch is the only Tela-derived file that ships.

### Check without building

```bash
./Tela-Spark/install_tela_spark.sh --check      # or: python install.py --check
```

Reports the pack path, whether the runtime is built and which ABI it reports, and the same
environment report. It never builds.

### Use a runtime you already have

```bash
export TELA_EXECUTABLE=/path/to/tela/runtime/bin/tela
```

The pack accepts ABI 2, 4 and 5 — it picks the matching ctypes layout and still verifies every
struct size against the engine. v0.5.1 or newer is required: v0.4.8 has no `text=w4a8` path, so the
32B text encoder cannot load and the render stops before sampling. A stock runtime keeps upstream's
Spark cap of 131,072 rows, so a 1080p remake runs dense on it.

**x86 is not supported.** Tela's releases ship `tela-linux-x86_64-cu128.tar.gz` and
`-cu134.tar.gz`, but those are stock upstream builds that this pack's engine patch does not apply
to, so they lack the fusion-LoRA and multi-audio support the nodes depend on. `install.py` builds
only on Linux aarch64, so there is no supported route on x86: point `TELA_EXECUTABLE` at a runtime
you built from the patched source, or use an aarch64 machine.

### Verify in ComfyUI

Add **Tela-Spark Check Runtime** and run it. It reports the executable it resolved, the GPU, free
memory and the H3 ABI version:

```
Runtime ready: .../Tela-Spark/.runtime/tela-v0.5.1-linux-aarch64/bin/tela
H3 ABI 5 · CUDA initialized.
```

---

## Models

Weights are **not** shipped. Put these in ComfyUI's normal model folders. The two bundled examples
name eight of these files; the ninth, the int8 video VAE, is the decoder the sampler selects by
name whenever the video VAE is not an int8 build:

| Slot | Folder | File | Size | Source |
|---|---|---|---:|---|
| Model (Ref2VA) | `diffusion_models` | `Minimax-h3_SingularityV3_x_10ErosMaxRaw_ref2va_pruned_int8_convrot.safetensors` | 21.05 GB | [OliviaRossi/Minimax-H3-SingularityV3-x-10ErosMax-Ref2VA](https://huggingface.co/OliviaRossi/Minimax-H3-SingularityV3-x-10ErosMax-Ref2VA/resolve/main/Minimax-h3_SingularityV3_x_10ErosMaxRaw_ref2va_pruned_int8_convrot.safetensors) |
| Model (FL2VA) | `diffusion_models` | `minimax_h3_fl2va_pruned_int8_convrot.safetensors` | 20.97 GB | [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors) |
| Text encoder (Ref2VA example) | `text_encoders` | `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` | 15.69 GB | [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors) |
| Text encoder (FL2VA example) | `text_encoders` | `qwen3vl_32b_minimax_h3_int8_convrot.safetensors` | 27.14 GB | [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors) |
| Video VAE | `vae` | `minimax_h3_video_vae_fp16.safetensors` | 5.21 GB | [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/vae/minimax_h3_video_vae_fp16.safetensors) |
| Video VAE (int8 build — the decoder) | `vae` | `minimax_h3_video_vae_int8_convrot.safetensors` | 2.81 GB | [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/vae/minimax_h3_video_vae_int8_convrot.safetensors) |
| Audio VAE | `vae` | `minimax_h3_audio_vae_fp32.safetensors` | 0.61 GB | [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/vae/minimax_h3_audio_vae_fp32.safetensors) |
| LoRA (Ref2VA example) | `loras` | `minimax_h3_ref2v_turbo_fusion_4step_v1.0_pruned_comfyui.safetensors` | 5.22 GB | [lightx2v/Minimax-H3-Turbo-Fusion](https://huggingface.co/lightx2v/Minimax-H3-Turbo-Fusion/resolve/main/pruned/minimax_h3_ref2v_turbo_fusion_4step_v1.0_pruned_comfyui.safetensors) |
| LoRA (FL2VA example) | `loras` | `minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors` | 1.96 GB | [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/loras/minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors) |

`install.py --check` reads the two example workflows, adds that decoder, and names whichever of
these are missing from ComfyUI's default model folders. Input-latent refinement on the ComfyUI side and `MC: Build Canvas`
both encode with ComfyUI's copy of the VAE and need the FP16 video VAE: `sampler_node.load_vae`
raises if ComfyUI cannot load the selected VAE directly, which is the case for the int8 video VAE.

**Precision follows the file you pick.** Tela's own default for a checkpoint is int8 unless it
recognises the file as NVFP4 or INT4 by content, and its reference encoder is int8 whatever the VAE
file. The pack reads each file's tensors and says what it is: an unquantized checkpoint (bf16, fp16
or fp32 — all three run as bf16) gets `quant=dit=bf16`, at about twice the resident weights and 1.5×
the DiT time of its int8 build; NVFP4 and packed INT4 are left to Tela's own detection; an int8
build needs nothing. A VAE that is not an int8 build gets `quant=vae-video-enc=fp16`. The int8
ConvRot build is the one listed because the bf16 build of the same model needs 40.7 GB resident: on
a 128 GB machine a full-length 2K job on it was OOM-killed. Decoding is int8 only, so a non-int8
VAE decodes with the int8 build above, which is why both are listed. The int8 reference encoder is
not reproducible run to run — every reference latent differs by about 2 %, which the sampler
amplifies into a different clip — while fp16 encoding, the text encoder, the sampler and the int8
decoder are bit-for-bit reproducible.

lightx2v publishes **no FL2VA fusion LoRA** — their Turbo-Fusion repository is Ref2V-only. For FL2V
the few-step weights are the turbo LoRAs, and the 4-step v1.0 above is the one ComfyUI's own docs
name. Both are 768p distillations, so a 1088p render is slightly softer than a 768p one.

The fusion LoRA carries 51 `adaln_proj` modules whose `diff_b` tensors stock Tela refuses. Do not
strip them — a partial LoRA loads, renders, and is subtly wrong.

The fusion LoRA is good at 768P. Sampling straight at 2K in one pass with it leaves a *left bias* in
the output (the owner's observation from use), which is why a 2K preset renders in two passes: see
[Wiring a render](#wiring-a-render).

---

## Nodes

| Node | ID | Purpose |
|---|---|---|
| **Tela-Spark Ref2VA Sampler** | `TelaSparkRef2VASampler` | Reference-to-video: reference images, guide videos, the guide's soundtrack, up to four reference audio clips. |
| **Tela-Spark FL2VA Sampler** | `TelaSparkFL2VASampler` | First/last-frame-to-video, and refinement of a populated latent. |
| **Tela-Spark Add LoRA** | `TelaSparkAddLoRA` | Appends one LoRA to a stack. Chain several. |
| **Tela-Spark Resolution** | `TelaSparkResolution` | Picks one of five 768P or 2K presets, including `1:1 (768P) - 768 x 768`. Outputs `width`/`height` for pass 1 and `upscaling`, `upscaling_width`, `upscaling_height` for the sampler. |
| **Tela-Spark Check Runtime** | `TelaSparkCheckRuntime` | Confirms the runtime starts and CUDA initialises. Run this first. |
| **MC: Build Canvas** | `TelaSparkMotionContextCanvasLatent` | Copies the previous clip's latents into the pin window of the next render (`latent_path` for pass 1, `upscaling_latent_path` for pass 2), or re-encodes the carried frames of its delivered video (`video_path`) when it left none. Outputs a canvas for each pass. |
| **MC: Build mask** | `TelaSparkMotionContextMask` | The mask that says which frames are pinned; the carried window is held at 0, an exact copy (`ramp` grades it 0→1 instead). |
| **MC: Trim pinned head** | `TelaSparkMotionContextTrim` | Drops the pinned frames from the finished clip, and `tail_frames` from its end at a join. |
| **MC: Save clip latent** | `TelaSparkMotionContextSaveLatent` | Writes the sampler's final latent under `output/tela_mc/` for the next clip to pin, by a typed path. Where the path can be linked, the sampler's `Pass 1 Latent Out` (and `Pass 2 Latent Out` on a two-pass render) does the same with nothing to type. |
| **MC: Save segment** | `TelaSparkMotionContextSaveSegment` | Save Video, in its Auto format, that also hands the clip's `pass1_latent_path` and `pass2_latent_path` on. Feed the next clip's `MC Build Canvas` from its outputs and the server has to save this segment before it renders the next clip, whatever order it takes the output nodes in. |
| **Set** / **Get** | `TelaSparkSet` / `TelaSparkGet` | Pass a value by name instead of a wire: a `Get` takes the value of the `Set` of the same name, from its own graph first and then from the graphs that contain it, so a `Set` on the front page reaches every clip. Renaming a `Set` renames the `Get`s that read it. Pasting a `Set` together with its `Get`s keeps their names, and the pasted `Get`s then read the original `Set`: rename the pasted `Get`s, and the pasted `Set` to match. Both live in the browser only; the editor swaps each `Get` for the node behind its `Set` before a prompt is sent. |

Both samplers output `video_latent` (LATENT), `audio` (AUDIO) and `images` (IMAGE). A render from
the empty latent also outputs `pass1_latent_path`, and a two-pass render `pass2_latent_path` (STRING):
the files a chain pins (see [Motion context](#motion-context)). Their remaining inputs — `gpu_limit`, `preload_codecs`,
`prompt_neg`, `facefix`, `diff_diffusion`, `keyframe_until`, `cuda_graph`, `ref_mask`, `dwd_adapter`,
`window_frames`, `window_overlap`, `window_rope`, `vae_tileshare` and `force_single_pass` — are not
covered here; each carries its tooltip in the editor.

---

## Wiring a render

The sampler takes no width, height or frame count. Geometry comes from an
**Empty MiniMax H3 AV Latent** connected to `samples`:

- `start_from = empty latent` generates.
- `start_from = input latent` refines a latent that already holds samples.
- `upscaling` on (empty latent only) runs the second pass in the same engine session: the engine
  upscales this pass's latent to `upscaling_width` x `upscaling_height`, samples `upscaling_steps` with
  `upscaling_denoise` and `upscaling_cfg`, and decodes the video once at the end. Wire the
  **Tela-Spark Resolution** node's `width` and `height` into the Empty MiniMax H3 AV Latent (pass 1
  stays at 768P), and its `upscaling`, `upscaling_width` and `upscaling_height` into the sampler's
  `upscaling`, `upscaling_width` and `upscaling_height`; the LatentUpscale bridge and the second
  sampler are then no longer needed. A 768P preset gives `upscaling` off, so it still renders one pass; a chain carries all the same, because on a one-pass render the sampler writes the clip's one latent itself.

**A 2K preset always renders in two passes.** The Ref2VA turbo fusion LoRA is good at 768P; sampling
straight at 2K in one pass with it leaves a *left bias* in the output — the owner's observation from
use. So pass 1 samples at 768P with the LoRA, and the second pass upscales.

H3 wants dimensions that are a multiple of **32** and a frame count of **`17 × n + 5`** — 5, 22, 39,
56, 73, 90, 107, 124 … The engine refuses anything else. The bundled examples derive the frame count from a
duration in seconds:

```
Duration (s) ──▶ ComfyMathExpression ──▶ Empty MiniMax H3 AV Latent . length
ResolutionSelector ──▶ width / height                              (FL2VA example)
Tela-Spark Resolution ──▶ width / height                          (Ref2VA example, pass 1 at 768P)
                    └─────▶ upscaling, upscaling_width, upscaling_height   (2K preset: pass 2)
```

with `max(5, round(a*24)) + (5 - (max(5, round(a*24)) % 17)) % 17`, so 5 s becomes 124 frames.
**Both MC nodes take `frames` from the clip length in the shipped examples** — wired from the node
that feeds the empty latent's `length`, as `scripts/wire_motion_context.py` does. In a workflow saved
before 2026-12-27 they are separate widgets: set `MC Build Canvas.frames` and
`MC Mask.frames` to the frame count, or the engine refuses the canvas by row count.

An image-to-video workflow is the FL2VA sampler with `first_frame` wired and `last_frame` left
empty. There is no separate I2V model type.

`prompt` is an input socket, not a widget — feed it from a multiline string node so the text lives
in one obvious field. Tag spoken lines with their language: `<d>[English] …</d>`. A bare `<d>…</d>`
carries no language and produces the wrong delivery.

---

## Reference inputs

| Input | Meaning |
|---|---|
| `ref_image_0` … `ref_image_5` | Six reference pictures. |
| `ref_video_0` … `ref_video_3` | Four guide videos, or an image batch at 24 fps. |
| `ref_video_audio_0` … `ref_video_audio_3` | Soundtrack of the **same-numbered** reference video. Leave empty to use the track that video carries itself. |
| `ref_audio_0` … `ref_audio_3` | Four standalone reference audios — the voice to imitate. |
| `source_audio` | Force this soundtrack onto the output instead of generating one. Ignored with `input latent`. |
| `refmod` | One reference modifier, as a bare name or a path, optionally `:strength[:copies]` (`strength` 0..1, `copies` 1..10). A single `none` or `off` clears it. |

The socket layout and the label semantics follow ComfyUI's own `MiniMaxH3ReferenceToVideo`, which
pairs a soundtrack to a video by index:

```python
soundtrack = ref_video_audios.get("ref_video_audio_" + name.rsplit("_", 1)[-1])
```

Every one of them reaches the engine on both branches. The input-latent branch hands the reference
encoder a dict of each, and the empty-latent branch passes the videos through the job's `guides`
list and the standalone audios through `sounds` into the engine's ABI 5 `audios`/`audio_count`
array. A runtime on ABI 2 or 4 has no such array, so the worker logs a warning and uses the first
audio only.

The sockets are ordered `ref_image_`, then `ref_audio_`, then `ref_video_`, then
`ref_video_audio_`. ComfyUI's own node puts the standalone audios last; the pairing rule is the
same either way, only the canvas order differs. `scripts/resync_workflows.py` rebuilds every
Tela-Spark node's input list from the schema and carries links across by name, so reordering
never mis-wires a saved workflow. It also drops widgets a node no longer has (`spark_tau` from
the samplers, `latent_path` from the canvas node) from the saved values, and gives a widget the node
gained its default and a properly typed input. Run it with ComfyUI's Python and reload the workflow:

```bash
python scripts/resync_workflows.py path/to/workflow.json
```

Pictures are numbered from `<Picture 1>` in socket order, the guide is `<Video 1>`, and a reference
clip is `<Audio 1>`. With `source_audio` set, the output's sound *is* that file, byte for byte —
check every loader's filename before queueing, because a converted template inherits the previous
project's media.

---

## Attention and Spark

The attention controls mirror the ComfyUI-native H3 workflow's `PathchSageAttentionKJ` and
`BlockSparseAttention` nodes. Tela exposes precision and its own sparse plan rather than the same
knobs, so these are the closest equivalents.

| Input | Default | Counterpart |
|---|---|---|
| `attention` | `fp4` | Sage attention precision. `fp4` is NVFP4 and needs Blackwell (sm_120/121); `auto` and `fp8` are the same as each other on older GPUs. |
| `sparse_attention` | `fp4` | Precision of the sparse path; only used when Spark is on. |
| `spark` | `on` | ComfyUI's BlockSparseAttention `spark-attn` method. |
| `spark_warmup` | `0.2` | `start_percent` |
| `spark_min_rows` | `12288` | `min_tokens` |
| `spark_topk` | `0.2` | `keep_percent`, as a fraction. |
| `qkv_chunk` | `auto` | Chunk size; Tela turns it on above ~32k rows. |

`spark` and `sparse_attention` are different things: `spark` **enables** the sparse plan,
`sparse_attention` only sets the precision it runs at. Turning the precision off does not make a
render dense.

`fp4` attention is the default on Blackwell (sm_120/121; pick `fp8` or `int8` on older GPUs). It
was measured on a GB10 with the 4-step turbo fusion LoRA: 1.11× faster end to end than `fp8` and as sharp.
The `minimax-h3-ref2va-nvfp4` DiT was faster too but softened edges, so an int8 ConvRot checkpoint
stays the recommendation; a bf16 one runs as true bf16 at twice the memory (see [Models](#models)).
Workflows saved before this change carry an explicit `fp8`; set both widgets to
`fp4` to get it.

**Spark can silently fall back to dense.** The banner prints the *configured* mode, so
"Spark fidelity" appears even when every step ran dense. Only the plan line tells the truth — read
the run's log in ComfyUI's temp folder (`tela-spark-latent-*/tela.log`):

```bash
grep -E "spark_fallback|attention " <run>/tela.log
```

- `plan spark_fallback=dense` present → Spark did **not** run. The line also says why:
  `reason=row_range` (the layout is outside the row window) or `reason=shared_memory` (the device
  cannot launch the node size).
- No fallback line → Spark ran.

The row window is **1088 to 524288** rows. A remake doubles the rows, because the guide video is
encoded at the output's size and length: 209 frames at 1920×1088 is 126,480 rows of output and as many
of guide, so 252,960. If a layout is outside the window, shorten the clip or give the guide video
fewer pixels. To reach Spark within the first block while testing, set `spark_warmup` to 0.

`vram_budget` caps what Tela may allocate (`auto`, `6gb`, `8gb`, `12gb`, `16gb`). Tela reads total
device memory and can report more than the OS will actually hand out, so if a render is OOM-killed
during load, lower it. CUDA allocates from `MemFree` rather than `MemAvailable`, so compare the two
before concluding anything about memory.

---

## Motion context

Tela has no motion-context node, but its **canvas + mask** path does the same job as feeding the
previous clip in as a guide video — and better:

| | `ref_video_N` (guide) | canvas latent + mask |
|---|---|---|
| what it is | clean conditioning | the target latent itself |
| first N frames | not in the output at all | literal, within VAE round-trip error |
| seam | model re-synthesises, no guarantee | continuous |

A chain carries each clip's **latents** into the next clip, one per pass: pass 1 pins the previous
clip's first-pass latent, pass 2 pins its second-pass latent, the frames the viewer actually saw.
The sampler hands their paths on as outputs (both on a two-pass render from the empty latent, the
first-pass one on a one-pass render as well), so a chain is
wired inside one graph and each clip waits for the one before it. In the shipped example the paths
pass through each clip's **MC: Save segment**, so the next clip also waits for the previous segment
to be saved. That is the shipped Ref2VA
example: three 10-second clips and the merged film from one Run.

```
run N    Sampler ─▶ MC Trim pinned head ─▶ CreateVideo ─▶ MC: Save segment ─▶ writes clip N
         Sampler . pass1_latent_out ─▶ writes output/tela_mc/<clip>_p1.safetensors
         Sampler . pass2_latent_out ─▶ engine writes output/tela_mc/<clip>_p2.safetensors
run N+1  Sampler N . pass1_latent_path ─▶ MC: Save segment N ─▶ MC Build Canvas . latent_path
         Sampler N . pass2_latent_path ─▶ MC: Save segment N ─▶ MC Build Canvas . upscaling_latent_path
         MC Build Canvas ─▶ canvas_latent_path ──────────────┬─▶ Sampler . canvas_latent
                                                           ├─▶ MC Build mask . canvas_latent_path
                                                           └─▶ MC Trim pinned head . canvas_latent_path
         MC Build Canvas ─▶ upscaling_canvas_latent_path ─▶ Sampler . upscaling_canvas_latent
         MC Build mask ─▶ mask_path ─▶ Sampler . mask
         Sampler . images, audio ─▶ MC Trim pinned head ─▶ CreateVideo ─▶ MC: Save segment
         CreateVideo N ─▶ Concatenate Video ─▶ SaveVideo ─▶ the film
```

Across graphs there is nothing to link, so the same paths are typed: set the sampler's
`pass1_latent_out` / `pass2_latent_out` (a path relative to ComfyUI's output folder, or an absolute
one inside it) and type
the previous clip's files into `MC Build Canvas`.

`MC Build Canvas` relocates rows: the previous clip's last carried latent rows go into the pin
window of the new clip, and the rest of the canvas stays the empty latent. Its `frames` must equal
the sampler's latent length and its `tail_frames` the mask's `pin_frames`, or the pinned rows land
in the wrong place.

**The engine copies the pass-2 canvas rows by position, so it has to be the canvas `MC Build Canvas`
writes.** Fed the previous clip's raw `_p2` file, it pins that clip's *first* frames into the new
clip: measured 4.56x the natural frame step, worse than no pin. Wire the canvas node's
`upscaling_canvas_latent_path` output into the sampler's `Upscaling Canvas Latent`.

**A saved latent beats a video.** `latent_path` takes the previous clip's first-pass latent, the
file `pass1_latent_out` wrote, so the pin is byte-identical (measured mean abs `0.00000000` over
every pinned row; a VAE round trip costs about 8 luma per link), and the pass-2 canvas pins what the
viewer saw. `latent_path` wins when it and `video_path` are both set; `video_path` alone still
works, for a clip that saved nothing.

Rules that matter:

- **Polarity is black / 0 = pin, white / 255 = sample.** The mask is an mp4, so it may vary per frame,
  and a value between the two is a partial release: the engine denoises that row at a timestep of its
  own and scales its velocity, so it keeps following the previous clip while the model works on it.
  `MC Build mask` holds the carried window at 0 and can grade it 0→1 with `ramp`.
- **Canvas length is the render's own frame count** — `17 × n + 5` — and `pin_frames` must equal
  the canvas node's `tail_frames`. The engine refuses a canvas built for another frame count.

- **With only a video, the canvas is the delivered video, on the pass-1 grid.** `video_path` takes
  the previous clip's saved mp4 (the trimmed one is fine: its tail is the clip's real tail). The
  node reads the carried frames (plus 17 with the Geiru drop), rounded up to a whole number of
  latent steps, resizes them to the pass-1 size for the clip's shape (`1344×768`, `768×1344` or
  `768×768`) and re-encodes them with ComfyUI's copy of the FP16 video VAE. The engine refuses a
  canvas on any other grid: a latent cannot be resized. A missing file carries nothing.

- **Both passes pin.** Pass 1 pins the carried rows exactly on the 768P grid, and `MC Trim` takes
  that head off the delivered clip. Pass 2 keeps the same mask and reads its pinned rows from
  `upscaling_canvas_latent_path`, the previous clip's second-pass latent, so the head it holds is
  the one on screen rather than an enlargement of the 768P rows. Measured on a 5-link chain, the
  join fell from 2.14x / 2.34x / 4.59x the natural frame step (pass 1 pinned alone) to
  **0.24x / 0.72x / 0.93x**, below one ordinary frame step. Without a pass-2 canvas the engine
  still keeps the mask and pins the head to the upscaled 768P rows, a measured wash (join 1.92x
  against 2.11x, whole-clip background 111 against 123 with the mask cleared): one more reason to
  carry the `_p2`.
- **The pin is held; `ramp` grades it.** `MC Build mask` keeps the carried window at 0, an exact
  copy of the previous clip's rows. `ramp` grades it from 0 to 1 instead, so the model takes the
  head over gradually. On moving footage the two measured indistinguishable (1.78x against 1.81x
  the natural frame step). On an earlier cut of the example the graded head came back
  redrawn: each join stepped 5.1-5.8 luma, 2.6-3.0x that film's own frame step, against 2.7-2.9
  luma with the pin held. The pin does not make a join invisible: on the shipped example each
  continuation starts darker than the clip before it ended (3.2 and 3.6 luma) and stays there,
  where the graded head arrived 4-5 darker at once. The example holds the pin.
- **A link that carries from `video_path` is a soft-background risk.** The VAE round trip costs the
  detail in the carried rows, and the whole clip continues off that degraded head — measured on a
  2K chain, one clip made from the previous mp4 dropped to background sharpness 5-6 over its 2.5-3.5 s
  stretch (median 15 over the clip) while the three clips after it, made from `latent_path`, never
  dropped below 9 and sat at a median of 22. Same prompt and seed, canvas source the only change:
  the latent carry took that trough to 12-13. **Carry the latent end to end.** If the chain's first
  clip predates the latent outputs, re-render that anchor with `pass1_latent_out` set and carry from
  its `_p1` file, rather than carrying from its video.
- **A cut is carried frames 0.** The clip then renders standalone, on its own timeline. With frames
  carried, open the prompt on the carried frame's framing — pinned frames are not a suggestion, and
  the model merges them with whatever the prompt describes. The prompt's clock starts at the carried
  head, and the head is trimmed off: with 22 carried, an event written at 3.0 s appears at 2.08 s in
  the delivered clip, and anything written in the first 0.92 s never shows — so write each event
  0.92 s later than where you want it. A shot whose prompt opens on a new shot is therefore a cut:
  chained, the two shots merge and its first two seconds come out soft (measured, same prompt and
  seed: sharpness 25–50 chained against 53–92 as a cut).
- **Audio is not pinned.** Only the picture is a literal continuation. `source_audio` forces the
  *whole* soundtrack, which is not the same thing — do not present it as audio continuity.
- **`canvas_strength` below 1.0** blends the pinned rows toward noise so the model regenerates the
  region instead of duplicating it — leave it at 1.0 unless a chain drifts.
- **`geiru_drop`** carries the frames just before the previous clip's last 17 instead of its very
  end. H3's last frames are degraded and its motion winds down, which stiffens the motion after the
  join; 17 frames is one whole latent cycle, so the arithmetic stays exact.

- **A two-pass render writes two latents, and they are not interchangeable.** `pass1_latent_out`
  writes the latent **pass 1 sampled**, the 768P grid (`24, 72, 48, 84` at 16:9, 26.6 MB): feed it
  to the next clip's `latent_path`. `pass2_latent_out` writes, after the refine, the latent
  **pass 2 sampled**, on the upscaling grid (`24, 72, 68, 120`, 53.8 MB): feed it to the next clip's
  `upscaling_latent_path`. Both take a path relative to ComfyUI's output folder, or an absolute one
  inside it. The first is written by every render that samples from the empty latent: by the engine
  at the top of the refine, or by the node itself on a one-pass render, where it is the clip's only
  latent, so a 768P chain carries like a 2K one. An input-latent refinement, or Denoise 0, writes
  none. The second is written only on a two-pass render. A latent cannot be resized, so the
  engine refuses each one on the other's grid by name.

- **The saved head repeats the previous clip, so leave `trim_frames` equal to the canvas node's
  `tail_frames`, which is the mask's `pin_frames`.**
  With `trim_frames = 0` the delivered clip begins with a replay of the previous clip's last 22
  frames (measured MAE 16.6-18.9 against them with the 768P pin, 1.9-6.7 with the dual pin). The
  head is a continuation anchor, not content.
- **At a join, cut about 16 frames off the earlier clip's tail.** With 22 carried and the head
  trimmed, the next clip's first delivered frame re-covers roughly the last 16 frames of the clip
  before it: on two 5-clip chains 16 gave the lowest join step and 0 replayed them. So the earlier
  clip of each seam sets `MC Trim . tail_frames` to 16 and the last clip leaves it at 0; the Ref2VA
  example drives every trim from one Int node. Its film is 227 + 205 + 221 = 653 frames, 27.2 s.
  The number was measured on 243-frame clips. If a join repeats or skips, measure it: find where
  the next clip's first frame sits in the earlier one (`drop = len(A) - j0`) and cut there.
- **Write each clip's prompt for the whole clip.** Timestamp every beat to the last frame, lock the
  camera and the exposure, and time the dialogue to fill the clip. In the Ref2VA example the line
  starts at 0.6 s on the anchor and at 1.2 s on a continuation (the carry takes the first 0.92 s)
  and ends at 8.8 s.
  An earlier cut of the example left one untimed sentence in a 10-second clip — about six seconds
  for the model to fill, and the transcript came back as the scripted lines wrapped in gibberish
  from 4.2 s — and its prompt let the camera "drift very slightly", which carried the face from
  the centre to a sixth of the way in from the left edge by the end of the first clip. The
  example's prompts are the pattern.


Inside one graph the chain is ordinary wiring: sampler N's `pass1_latent_path` and
`pass2_latent_path` feed clip N's **MC: Save segment**, whose outputs feed clip N+1's
`MC Build Canvas`; those links are what make clip N+1 wait for clip N and for its segment to be
saved. The server takes a prompt's output nodes in no particular order, so wired straight from
sampler to canvas, a chain can render and save clip 2 before clip 1's segment is written. Across graphs the same paths are typed; each is resolved inside ComfyUI's `output/`,
`input/` or `temp/` folder. Submit the next clip only once the previous one's `_p1` and `_p2`
exist: a file that is not there yet carries nothing. The sampler does raise when it asked the
engine to write a latent and the file is missing afterwards.

The canvas node decides, and the other two follow it. Mask and Trim take its `canvas_latent_path`
output: when that is empty there is nothing to continue from, so no frame is pinned and none is
trimmed, and the render is a plain one from the empty latent. That happens with the switch off, and
with it on when there is no previous clip — a blank path, or one whose run has not happened yet. An
`_mc` workflow can therefore stay as it is for the first shot of a chain.

One number says how many frames the previous clip lends. The shipped examples feed `tail_frames`,
`pin_frames` and `trim_frames` from a single Int node, so the saved video always has exactly the
carried head taken off it, and both `frames` come from the clip length. `scripts/wire_motion_context.py`
puts that wiring on a saved MC workflow (run `scripts/resync_workflows.py` on it first if it was
saved against an older pack):

```
python scripts/wire_motion_context.py --dry-run my_workflow.json
```

---


### Latent storage

A latent is kept only until the clip it fed is accepted. Everything lives in **one folder**,
`output/tela_mc/`, so a manual clean-up of `output/` catches the whole pile:

```
output/tela_mc/<clip>_p1.safetensors   pass 1, the 768P grid   (26.6 MB at 16:9, 243 frames)
output/tela_mc/<clip>_p2.safetensors   pass 2, the 2K grid     (53.8 MB)
```

Set the sampler's `pass1_latent_out` / `pass2_latent_out` to those paths, relative to ComfyUI's
output folder. A 3-clip chain keeping both latents per clip is 241 MB (a 768P chain keeps only the
pass-1 files, 80 MB); accepted and pruned, 0.
When a clip is signed off, record it and prune:

```bash
python scripts/prune_latents.py                        # report: per-clip size, accepted or pending
python scripts/prune_latents.py --accept gsw9_sB_ext1  # mark a clip's latents accepted
python scripts/prune_latents.py --delete-accepted      # dry run of what would be removed
python scripts/prune_latents.py --delete-accepted --yes
python scripts/prune_latents.py --delete-older 7 --yes  # also anything older than 7 days
```

`--accept` writes `tela_mc/manifest.jsonl`, the only record of what was accepted. Nothing is
deleted without `--yes`. Whatever the flags, every latent of a project's newest clip stays, because
the next link of a chain needs both of them, unless `--force` is passed. A latent written before the
`_p1`/`_p2` naming carries no marker and is not a link of any chain, so `--delete-older` is what
cleans those up. The script cannot see ComfyUI's queue: run it while nothing is rendering.

---

## Example workflows


- [TooT-Tela-Spark-Ref2VA](example_workflow/TooT-Tela-Spark-Ref2VA.json) — **a three-clip chain past
  the 15 s limit, from one Run.** The reference picture and a voice reference, the 4-step turbo
  fusion LoRA at 0.4, and at 0.8 in the second pass of a 2K preset, `video_shift` 12, 16:9 at 768P
  (1344×768, one pass). The Resolution node's preset moves the whole chain: a 2K preset samples
  pass 1 at 1344×768 and upscales to 1920×1088 in the same session. The front page shows every
  input and
  output node — the reference picture and voice, the three clips' prompts, the base model (a
  `checkpoint` combo on each clip block, one model for the chain), the two LoRAs, the resolution,
  the clip length, the motion-context controls, the three segments' saves, the join and the film's
  save — each in a labelled group. Each segment is saved by **MC: Save segment**, which hands the
  clip's latent paths to the next clip: clip 2 starts only once clip 1 is saved, so the segments
  arrive in order whatever order the server picks for the output nodes. Every value a clip shares
  has a **Set** node beside the node that feeds it. It is saved at 50% zoom: the whole page on a
  1920×1080 screen. Three subgraphs, **Clip 1 - Anchor Clip**, **Clip 2 - Intermediate Clip** and **Clip 3 - Ending
  Clip**, fold away only what renders a clip: open one to see its sampler, trim and encoder (clips
  2 and 3 also carry the motion-context canvas and mask). The sampler's own settings are in there
  with it. Each clip takes its prompt into an input slot from its prompt node on the front page,
  and reads the shared values by name through **Get** nodes, so the wires on the front page are
  each prompt into its clip, the two latent paths each clip hands to the next, each segment to its
  save, and the three into the join. `Set` and `Get` are this pack's own (see Nodes); the editor
  swaps each `Get` for the node behind its `Set` before a prompt is sent. Each clip says one line
  of about twenty words to a locked-off camera. One Run writes three segments,
  `video/Tela_chain/clip_1..3`, and the joined film, `video/Tela_chain/film`: 653 frames, 27.2 s.
  Expect about a quarter of an hour at 768P on a GB10-class machine (15 minutes measured), just
  over half an hour at 2K (34 minutes measured); the chain carries the same at either, since on a
  one-pass render the sampler writes each clip's one latent itself. Measured on the 2K film: the
  face sits at the centre of the frame from the first frame to the last, and the film's own
  frame-to-frame step is 0.45 luma; each clip starts about three luma darker than the one before
  it, which is the one visible seam (see **The pin is held; `ramp` grades it** under Motion
  context).
- [TooT-Tela-Spark-FL2VA](example_workflow/TooT-Tela-Spark-FL2VA.json) — first/last-frame: a start
  frame and an end frame, the same spoken line, the 4-step turbo LoRA, and a motion-context column
  you can switch on to continue a clip.

FL2VA is 90 frames (3.75 s) at 16:9 2 MP; the Ref2VA chain uses three 10-second clips. Both run fp4
attention; on a GPU without Blackwell, set `attention` and `sparse_attention` to `fp8` or `int8`.
Red nodes are where you supply your own content or settings; the green node is the Tela sampler. In
the chain the reference, prompt and settings nodes are on the front page, and the green sampler is
inside its clip. There `Motion Context` is **on**: switch it off and clips
2 and 3 render as plain cuts. In FL2VA it is **off** until you turn it on and point the canvas at a
previous clip.

The inputs ship with the pack, all in `example_workflow/`, so the examples run on a fresh clone
with nothing of your own:

| File | Used by | What it is |
|---|---|---|
| `reference_image.png` | Ref2VA + FL2VA | the character, wardrobe and set — Ref2VA's reference **and** FL2VA's opening frame, 1280×720 — 16:9 |
| `reference_last_frame.png` | FL2VA | the closing frame — the same picture with one pose change |
| `example_voice.wav` | Ref2VA | a three-second synthetic voice reference |

The two pictures and the voice clip ship with this repository under its MIT licence. `python
install.py --check` names any of them that is not in ComfyUI's `input` folder yet.

ComfyUI's loaders read from its `input` folder, so copy them there first (from the pack's folder,
`ComfyUI/custom_nodes/Tela-Spark`):

```bash
cp example_workflow/*.png example_workflow/*.wav <ComfyUI>/input/
```

The last frame is an **edit of the first** — a first/last-frame clip whose end frame is a second
free generation drifts in identity and set. One picture serves both examples: the Ref2VA sampler
takes it as `ref_image_0` and the FL2VA sampler pins it as `first_frame`, so the two share a
character, a wardrobe and a set.

Keep your own references and frames at the canvas aspect: a 9:16 portrait fed as the first frame
of a 16:9 render is exactly what makes a start frame look wrong.


The line is short on purpose — **size the clip to the line.** A three-second sentence in a
five-second clip leaves two seconds of slack, and the model fills slack with invented speech. FL2VA
runs 3.75 s for a line that measures about three. The chain's clips run 10 s each so that three of
them pass 15 s, and each says one line of about twenty words timed to fill the clip; the carry takes
the first 0.92 s of clips 2 and 3.

The FL2VA sampler has no voice-reference socket, so its audio is generated from the prompt alone.
Swap the frames and the voice for your own when you render for real.

ComfyUI replays cached nodes for identical inputs, so a re-queue can return the previous render in
milliseconds. Change the seed when you want a real run.

---

## What the engine patch adds

`tela-spark-patch/engine-abi5-adaln-full.patch` against v0.5.1. Run
`git apply --numstat tela-spark-patch/engine-abi5-adaln-full.patch` for its current file and line
counts. [`tela-spark-patch/ENGINE_PATCHES.md`](tela-spark-patch/ENGINE_PATCHES.md) has the root
cause, the arithmetic and the dead ends for each.

| # | Change | What it buys you |
|---|---|---|
| 1 | `diff_b` tensors and `adaln_proj` registered as LoRA targets | The 4-step turbo **fusion** LoRA loads unmodified. |
| 2 | **ABI 5**: a list of standalone reference audios | `ref_audio_0..N` instead of one. ABI 2 and 4 callers are unaffected. |
| 3 | LoRA-aware staging-buffer sizing | Sizing accounts for the tensors a LoRA adds, so `unmapped block exceeds single-block staging buffer` cannot appear under memory pressure. |
| 4 | dtype conversion for the adaln weight | F16 adaln weights convert to the bf16 the loader wants; without it a LoRA-less FL2VA render is pure noise, silently, because both dtypes are two bytes per element. |
| 5 | `--canvas-latent`, `--canvas-strength` | Pin a canvas latent directly — the pack's `MC: Build Canvas` writes it by re-encoding the previous clip's video onto the pass-1 grid — and skip the engine's own canvas encode. |
| 5b | `--pass1-latent-out`, `--pass2-latent-out` (`write_latent()`) | Write each pass's sampled latent to a safetensors file, so the next clip in a chain pins it with `--canvas-latent` instead of a VAE round trip. The pin is then byte-identical. |
| 6 | Spark's row ceiling raised to 524,288 rows | The reblock runs at sizes it used to refuse; a 209-frame 1080p remake (252,960 rows) now renders with Spark, at 1711 s of DiT against about 3040 s dense on a GB10. |
| 7 | adaln width read from the checkpoint header | A LoRA trained against either adaln layout resolves. |
| 8 | Two-pass upscaling in one engine session: options `upscaling-size`, `upscaling-knots`, `upscaling-lora`, `upscaling-cfg`; the samplers' `upscaling*` inputs; `[Pass 1]`/`[Pass 2]` log labels | Pass 2 upscales pass 1's latent and samples it in the same session, decoding once. |
| 9 | `--pass1-latent-out`, `--pass2-latent-out`, `--upscaling-canvas-latent`; pass 2 keeps the canvas mask | A chain pins the previous clip's latents in both passes; the join drops below one frame step. |

To build the engine without ComfyUI, use [`tela-spark-patch/build.sh`](tela-spark-patch/build.sh).
It takes the same `TELA_CUDA_ARCH` variable as `install.py`.

---

## Development checks

Run the suite with the interpreter that runs ComfyUI — the pack imports `torch` and `comfy_api`,
so a bare system Python will fail at import:

```bash
cd ComfyUI/custom_nodes/Tela-Spark
<ComfyUI python> -m pytest -q          # or: -m unittest discover -s tests
<ComfyUI python> scripts/resync_workflows.py --dry-run    # the examples line up with the node schemas
<ComfyUI python> install.py --check                        # the runtime is built from the shipped patch
# after editing the engine: the tree must differ from pristine by exactly the shipped patch
git -C tela diff | cmp -s - tela-spark-patch/engine-abi5-adaln-full.patch && echo identical
```

`resync_workflows.py` and `wire_motion_context.py` read a workflow's top level only: nodes inside a
subgraph stay as the editor saved them. The suite still checks the inner nodes' widgets and input
sets against the schemas, so drift there fails `pytest` even though the resync does not repair it.

---

## Troubleshooting

| Symptom | Cause |
|---|---|
| `CMake 3.27 is installed, but Tela's native/CMakeLists.txt requires 3.28` | The floor is upstream's, not this pack's. Install a newer CMake. |
| `neither ninja nor make is available` | CMake has nothing to build with. `pipx install ninja`, or `apt install ninja-build`. |
| `the engine patch does not apply … even from a clean tree` | Upstream moved. The pinned commit no longer matches; rebase the patch onto the new tag. |
| `the built runtime reports … expected ABI 5` | `bin/tela` and `lib/libh3.so` are from different builds. Reinstall the whole runtime — never hand-copy one file. |
| Killed during load, no error | Out of memory. Lower `vram_budget`. |
| `model::load: unmapped block exceeds single-block staging buffer` | Rebuild the runtime from this pack's patch. |
| Render finishes, exit code 137 | The process is OOM-killed during teardown, after writing its output. The file is fine. |
| ComfyUI restarts by itself and the queue is empty | The Tela worker was OOM-killed and systemd brought the service back; `journalctl --user -u comfyui.service` shows `Failed with result 'oom-kill'`. Resubmit with a smaller checkpoint or a lower `vram_budget`. |
| Text encoder stops before sampling | v0.4.8 has no `text=w4a8`. Use v0.5.1+ via `TELA_EXECUTABLE`. |
| Spark banner shown but no speed-up | Spark fell back to dense. Check `spark_fallback` and its `reason=` in the log. |
| `schedule source=default` in the log | The step schedule never arrived, and the engine used its own 6-step default. |
| Extra words after the spoken line | The clip is longer than the line. Size the clip to the line on the `17 × n + 5` grid rather than asking for silence — a stated silence clause changes what fills the slack, not whether it gets filled. |
| `unknown option '…'` | An option reached Tela that its model layer does not accept. |
| `<option>=auto: on or off` | An untouched default reached the engine. |
| Node does nothing after a re-queue | ComfyUI cached the previous latent for identical inputs. Change the seed. |
| A later segment is saved before an earlier one, or one seems missing while the Run is going | The server takes the output nodes in no particular order, and in a chain wired straight from sampler to canvas a clip's save can wait for a later clip's whole render. Save the segments with **MC: Save segment** and feed the next clip's canvas from its outputs, as the shipped example does. |
| `text_evictions=1` in the log | Expected. The text encoder is released after encoding to save memory. |
| Motion-context node fails with an ffmpeg message | `ffmpeg`/`ffprobe` are not on the ComfyUI process's `PATH`. |
| `MC: Build Canvas` renders a plain clip | `latent_path`, `upscaling_latent_path` or `video_path` is blank, or names a file that is not there yet. Paths resolve inside ComfyUI's `output/`, then `input/`, then `temp/`; latent-out paths are relative to `output/`. |
| `… has only N frames; the carried window needs M` | The previous clip is shorter than the window the node reads: the carried frames plus 17 with the Geiru drop, rounded up to a whole number of latent steps. Carry fewer frames, or carry from a longer clip. |
| Out of memory with a bf16 checkpoint | bf16 weights are about twice the int8 build's (40.7 GB resident against 21.5 for a pruned H3). Use the int8 ConvRot build of the same model, or lower `vram_budget`. |
| `The runtime was not built from the engine patch this pack ships now` in ComfyUI's log | A pull brought a new engine patch, or the runtime predates build stamps. Run `./install_tela_spark.sh`; it rebuilds the runtime. |
| Render fails on `attn=fp4` or `mma_fp4` | fp4 attention needs Blackwell (sm_120/121). Set `attention` and `sparse_attention` to `fp8` or `int8`. |
| Sampler widgets load with shifted values, or the queue rejects them | The workflow was saved before `spark_tau` was removed (25 Dec 2026), or before the canvas node's `latent_path` became `video_path` (27 Dec 2026), or before `latent_path` was added back alongside it (28 Dec 2026). Run `python scripts/resync_workflows.py <workflow.json>` with ComfyUI's Python, then reload it. |
| `Required input is missing: video_path` when submitting a latent-only chain | Older workflow: `video_path` was required before 28 Dec 2026. Both `video_path` and `latent_path` are optional now, so run `scripts/resync_workflows.py` on the workflow. |
| No `_p1` file appears (`Pass 1 Latent Out` writes it), or the next clips carry nothing | Across graphs, submit clip N+1 only after clip N's `_p1` and `_p2` exist. Inside one graph, wire the sampler's `pass1_latent_path` / `pass2_latent_path` outputs into the next clip's canvas node. |
| `pass1-latent-out=…` missing from the engine log although the sampler was set | A pack developer changed `ENGINE_PASSTHROUGH` in `backend.py`; the worker keeps its own copy of the keys in `latent_worker.py` (`PASSTHROUGH_KEYS`), and a test holds the two equal. Restart ComfyUI after either changes. |
| `Upscaling Canvas Latent needs a Mask` | Pass 2 reads the canvas file wherever the mask pins, and the file's rows past the pin window are zeros: without a mask the whole 2K pass would sample from nothing. Give `MC Build Canvas` a previous clip and leave `MC Build mask` on. |
| `The engine was asked to write … but did not` | The latent-out path names a place the engine cannot write. The error is deliberate: a missing latent would have sent the next clip out unpinned, with no other sign. |
| A join repeats or skips about two thirds of a second | The seam cut is off for these clip lengths. Measure where the next clip's first frame sits in the earlier one and set `MC Trim . tail_frames` to drop that many. |

---

## Credit

This pack lives at **[github.com/ottocheng/Tela-Spark](https://github.com/ottocheng/Tela-Spark)**.

If you use its source code somewhere else — the nodes, the installer, the engine patch or the
bundled workflows — please acknowledge where it came from and link back to that repository.
The MIT licence below covers everything except the engine patch and permits any use, commercial
included, so this is a request for credit rather than a condition of use.

---

## Licence

This pack — the nodes, the installer, the tests, the bundled workflows and the sample pictures and
voice clip — is MIT
([`LICENSE`](LICENSE)). Free for any kind of use, commercial included.

The engine patch is the exception. It modifies Tela and quotes its source, so it is covered by
Tela's licence. At the pinned `v0.5.1` that licence is free for an individual's personal, hobbyist
or non-commercial use, for an accredited academic or non-profit research institution using it
strictly for non-commercial research or education, and for a legal entity whose annual gross revenue and total cumulative external funding
are each strictly under USD 1,000,000; a legal entity at or above that threshold may not use Tela
in production or commercial operations without a paid commercial licence from Sfumato AI. The
licence text is in [`tela-spark-patch/TELA-LICENSE-v0.5.1.txt`](tela-spark-patch/TELA-LICENSE-v0.5.1.txt),
and [`tela-spark-patch/NOTICE.md`](tela-spark-patch/NOTICE.md) says what it means for this pack.

**Tela itself is not.** Tela is © Sfumato AI and ships under its own licence, and applying the
patch produces a modified Tela that stays under Tela's licence. The licence has changed between
releases: read the `LICENSE` at the tag you build or download before you redistribute or deploy
anything. Model weights and LoRAs keep their own licences.
