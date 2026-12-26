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
| **ComfyUI** | Recent enough to ship `comfy_extras/nodes_minimax_h3.py` and `comfy_extras/nodes_resolution.py`. The bundled examples use `Empty MiniMax H3 AV Latent`, and only the FL2VA one uses ComfyUI's `Resolution Selector`; nothing else outside this pack. |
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
7. Prints an environment report: ffmpeg, the two ComfyUI core modules, and which of the model files
   the bundled examples name are missing.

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
name exactly these files:

| Slot | Folder | File | Size | Source |
|---|---|---|---:|---|
| Model (Ref2VA) | `diffusion_models` | `Minimax-h3_SingularityV3_x_10ErosMaxRaw_ref2va_pruned_int8_convrot.safetensors` | 21.05 GB | [OliviaRossi/Minimax-H3-SingularityV3-x-10ErosMax-Ref2VA](https://huggingface.co/OliviaRossi/Minimax-H3-SingularityV3-x-10ErosMax-Ref2VA/resolve/main/Minimax-h3_SingularityV3_x_10ErosMaxRaw_ref2va_pruned_int8_convrot.safetensors) |
| Model (FL2VA) | `diffusion_models` | `minimax_h3_fl2va_pruned_int8_convrot.safetensors` | 20.97 GB | [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors) |
| Text encoder (Ref2VA example) | `text_encoders` | `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` | 15.69 GB | [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors) |
| Text encoder (FL2VA example) | `text_encoders` | `qwen3vl_32b_minimax_h3_int8_convrot.safetensors` | 27.14 GB | [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors) |
| Video VAE | `vae` | `minimax_h3_video_vae_fp16.safetensors` | 5.21 GB | [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/vae/minimax_h3_video_vae_fp16.safetensors) |
| Video VAE (int8 build — the decoder) | `vae` | `minimax_h3_video_vae_int8_convrot.safetensors` | ~2.7 GB | [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/vae/minimax_h3_video_vae_int8_convrot.safetensors) |
| Audio VAE | `vae` | `minimax_h3_audio_vae_fp32.safetensors` | 0.58 GB | [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/vae/minimax_h3_audio_vae_fp32.safetensors) |
| LoRA (Ref2VA example) | `loras` | `minimax_h3_ref2v_turbo_fusion_4step_v1.0_pruned_comfyui.safetensors` | 5.22 GB | [lightx2v/Minimax-H3-Turbo-Fusion](https://huggingface.co/lightx2v/Minimax-H3-Turbo-Fusion/resolve/main/pruned/minimax_h3_ref2v_turbo_fusion_4step_v1.0_pruned_comfyui.safetensors) |
| LoRA (FL2VA example) | `loras` | `minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors` | 1.96 GB | [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/loras/minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors) |

`install.py --check` reads the two example workflows and names whichever of these are missing from
ComfyUI's default model folders. Input-latent refinement on the ComfyUI side and `MC: Build Canvas`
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

---

## Nodes

| Node | ID | Purpose |
|---|---|---|
| **Tela-Spark Ref2VA Sampler** | `TelaSparkRef2VASampler` | Reference-to-video: reference images, guide videos, the guide's soundtrack, up to four reference audio clips. |
| **Tela-Spark FL2VA Sampler** | `TelaSparkFL2VASampler` | First/last-frame-to-video, and refinement of a populated latent. |
| **Tela-Spark Add LoRA** | `TelaSparkAddLoRA` | Appends one LoRA to a stack. Chain several. |
| **Tela-Spark Resolution** | `TelaSparkResolution` | Picks one of five 768P or 2K presets, including `1:1 (768P) - 768 x 768`. Outputs `width`/`height` for pass 1 and `upscaling`, `upscaling_width`, `upscaling_height` for the sampler. |
| **Tela-Spark Check Runtime** | `TelaSparkCheckRuntime` | Confirms the runtime starts and CUDA initialises. Run this first. |
| **MC: Build Canvas** | `TelaSparkMotionContextCanvasLatent` | Re-encodes the carried frames of the previous clip's delivered video into the pin window of the next render. |
| **MC: Build mask** | `TelaSparkMotionContextMask` | The mask that says which frames are pinned. |
| **MC: Trim pinned head** | `TelaSparkMotionContextTrim` | Drops the pinned frames from the finished clip. |

Both samplers output `video_latent` (LATENT), `audio` (AUDIO) and `images` (IMAGE).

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
  sampler are then no longer needed. A 768P preset gives `upscaling` off, so it still renders one pass.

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

The chain carries the **delivered video**, brought back onto the pass-1 grid: a 2K two-pass render
delivers refined frames, and a continuation has to start from those, not from the unrefined first
pass.

```
run N    Sampler ─▶ MC Trim pinned head ─▶ CreateVideo ─▶ SaveVideo ─▶ writes <prefix>_00001_.mp4
run N+1  type that path into MC Build Canvas . video_path
         MC Build Canvas ─▶ canvas_latent_path ─┬─▶ Sampler . canvas_latent
                                                ├─▶ MC Build mask . canvas_latent_path
                                                └─▶ MC Trim pinned head . canvas_latent_path
         MC Build mask ─▶ mask_path ─▶ Sampler . mask
         Sampler . images, audio ─▶ MC Trim pinned head ─▶ CreateVideo ─▶ SaveVideo
```

`MC Build Canvas` takes the last carried frames of that video, resizes them to the pass-1 size and
re-encodes them with the FP16 video VAE, and relocates the rows into the pin window of the new clip,
writing a canvas-latent file the engine pins directly. Its `frames` must equal the sampler's latent
length and its `tail_frames` must equal the mask's `pin_frames`, or the pinned rows land in the
wrong place.

Rules that matter:

- **Polarity is black / 0 = pin, white / 255 = sample.** The mask is an mp4, so it may vary per frame.
- **Canvas length is the render's own frame count** — `17 × n + 5` — and `pin_frames` must equal
  the canvas node's `tail_frames`. The engine refuses a canvas built for another frame count.
- **The canvas is the delivered video, on the pass-1 grid.** `video_path` on `MC Build Canvas`
  takes the previous clip's saved mp4 (the trimmed one is fine: its tail is the clip's real tail).
  The node reads the carried frames (plus 17 with the Geiru drop), rounded up to a whole number of
  latent steps, resizes them to the pass-1 size for the clip's shape (`1344×768`, `768×1344` or
  `768×768`) and re-encodes them with ComfyUI's copy of the FP16 video VAE. The engine refuses a
  canvas on any other grid: a latent cannot be resized. A missing file carries nothing.
- **At 2K the carried head is there to continue from, not to show.** Pass 1 pins the carried rows
  exactly on the 768P grid and pass 2 pins them again, so the clip follows the previous one's exact
  frames. A pinned row is never refined, so at 2K the head is the raw enlargement of the 768P rows
  and decodes with faint contour lines; the frames generated after it are clean. That is why
  `MC Trim` takes the head off. Refining the head instead was measured worse: two steps from denoise
  0.5 re-draw the pose, and the generated frames follow the new one.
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

Carrying the previous run cannot be wired inside one graph (it would be a dependency cycle):
`video_path` is a field you type the last run's path into, not a socket.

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

## Example workflows

- [TooT-Tela-Spark-Ref2VA](example_workflow/TooT-Tela-Spark-Ref2VA.json) — reference-to-video: the
  reference picture and a voice reference, one spoken line, the 4-step turbo fusion LoRA, and a
  motion-context column wired for video carry. Its **Tela-Spark Resolution** node is set to the 2K
  preset: pass 1 samples at 1344×768 and the engine upscales to 1920×1088 in the same session.
- [TooT-Tela-Spark-FL2VA](example_workflow/TooT-Tela-Spark-FL2VA.json) — first/last-frame: a start
  frame and an end frame, the same spoken line, the 4-step turbo LoRA.

Both are 90 frames (3.75 s) at 16:9 2 MP and run fp4 attention; on a GPU without Blackwell, set
`attention` and `sparse_attention` to `fp8` or `int8`. Red nodes are where you supply your own
content or settings; the green node is the Tela sampler. `Motion Context` is **off** by default, so
they render as plain clips until you turn it on and point `video_path` at a previous run.

The inputs ship with the pack, so the examples run on a fresh clone with nothing of your own:

| File | Used by | What it is |
|---|---|---|
| `example_workflow/reference_image.png` | Ref2VA + FL2VA | the character, wardrobe and set — Ref2VA's reference **and** FL2VA's opening frame, 1280×720 — 16:9 |
| `example_workflow/reference_last_frame.png` | FL2VA | the closing frame — the same picture with one pose change |
| `assets/example_voice.wav` | Ref2VA | a three-second synthetic voice reference |

The two pictures and the voice clip ship with this repository under its MIT licence.

ComfyUI's loaders read from its `input` folder, so copy them there first:

```bash
cp example_workflow/reference_*.png assets/example_voice.wav <ComfyUI>/input/
```

The last frame is an **edit of the first** — a first/last-frame clip whose end frame is a second
free generation drifts in identity and set. One picture serves both examples: the Ref2VA sampler
takes it as `ref_image_0` and the FL2VA sampler pins it as `first_frame`, so the two share a
character, a wardrobe and a set.

Keep your own references and frames at the canvas aspect: a 9:16 portrait fed as the first frame
of a 16:9 render is exactly what makes a start frame look wrong.

The line is short on purpose — **size the clip to the line.** A three-second sentence in a
five-second clip leaves two seconds of slack, and the model fills slack with invented speech. These
examples run 3.75 s for a line that measures about three.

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
| 6 | Spark's row ceiling raised to 524,288 rows | The reblock runs at sizes it used to refuse; a 209-frame 1080p remake (252,960 rows) now renders with Spark, at 1711 s of DiT against about 3040 s dense on a GB10. |
| 7 | adaln width read from the checkpoint header | A LoRA trained against either adaln layout resolves. |
| 8 | Two-pass upscaling in one engine session: options `upscaling-size`, `upscaling-knots`, `upscaling-lora`, `upscaling-cfg`; the samplers' `upscaling*` inputs; `[Pass 1]`/`[Pass 2]` log labels | Pass 2 upscales pass 1's latent and samples it in the same session, decoding once. |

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
| `text_evictions=1` in the log | Expected. The text encoder is released after encoding to save memory. |
| Motion-context node fails with an ffmpeg message | `ffmpeg`/`ffprobe` are not on the ComfyUI process's `PATH`. |
| `MC: Build Canvas` renders a plain clip | `video_path` is blank, or names a video that is not there yet. Paths resolve inside ComfyUI's `output/`, then `input/`, then `temp/`. |
| `… has only N frames; the carried window needs M` | The previous clip is shorter than the window the node reads: the carried frames plus 17 with the Geiru drop, rounded up to a whole number of latent steps. Carry fewer frames, or carry from a longer clip. |
| Out of memory with a bf16 checkpoint | bf16 weights are about twice the int8 build's (40.7 GB resident against 21.5 for a pruned H3). Use the int8 ConvRot build of the same model, or lower `vram_budget`. |
| `The runtime was not built from the engine patch this pack ships now` in ComfyUI's log | A pull brought a new engine patch, or the runtime predates build stamps. Run `./install_tela_spark.sh`; it rebuilds the runtime. |
| Render fails on `attn=fp4` or `mma_fp4` | fp4 attention needs Blackwell (sm_120/121). Set `attention` and `sparse_attention` to `fp8` or `int8`. |
| Sampler widgets load with shifted values, or the queue rejects them | The workflow was saved before `spark_tau` was removed (25 Dec 2026), or before the canvas node's `latent_path` became `video_path` (27 Dec 2026). Run `python scripts/resync_workflows.py <workflow.json>` with ComfyUI's Python, then reload it. |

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
Tela's licence, which for `v0.5.1` allows non-commercial use only; see
[`tela-spark-patch/NOTICE.md`](tela-spark-patch/NOTICE.md).

**Tela itself is not.** Tela is © Sfumato AI and ships under its own licence, and applying the
patch produces a modified Tela that stays under Tela's licence. Read the upstream `LICENSE` at
the tag you build or download before you redistribute or deploy anything — the short version is
in [`tela-spark-patch/NOTICE.md`](tela-spark-patch/NOTICE.md). Model weights and LoRAs keep
their own licences.
