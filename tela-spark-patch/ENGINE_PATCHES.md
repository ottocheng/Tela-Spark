# Tela engine patches

`engine-abi5-adaln-full.patch` is applied to **sfumato-ai/tela v0.5.1**
(`63118a0963d7bd734fa6f07fce010bf032485e5b`).

Apply it, then build:

```bash
git clone --depth 1 --branch v0.5.1 https://github.com/sfumato-ai/tela.git
cd tela && git apply /path/to/tela-spark-patch/engine-abi5-adaln-full.patch
cmake -S native -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=121
cmake --build build --parallel 4
cmake --install build --prefix <prefix>
```

`build.sh` in this folder does all of that, including the two steps at the end of this file that a
hand build easily misses. `../install.py` does the same thing for the ComfyUI pack.

## Why: the fusion turbo LoRA could not be used at all

`minimax_h3_ref2v_turbo_fusion_4step_v1.0_pruned_comfyui.safetensors` is the best ref2v turbo
LoRA for this engine. Unpatched Tela refused it in **every** mode, on every checkpoint:

| mode | message |
|---|---|
| `fold` | `tensor 'diffusion_model.blocks.0.adaln_proj.linear.alpha' … names no linear of the model` |
| `branch` | `contains DiT adapter weight overrides (such as pi-H3) and requires ':fold' on an INT8/BF16 base checkpoint` |

Both messages are correct descriptions of the unpatched design, and together they are a dead end:
`adaln_proj` is not a registered Linear, and `diff_b` is not a recognised tensor kind.

### Root cause, from the source

`native/src/models/h3/dit.cpp` `linears()` registered only four Linears per block —
`attn.qkv_proj`, `attn.out_proj`, `mlp.fc1`, `mlp.fc2` — plus `condition_proj`.
**`adaln_proj.linear` was absent**, because Tela precomputes it into a timestep-modulation table
(`norm::project_adaln`) at runtime, so no Linear existed for a LoRA to fold onto.

`native/src/lora/stack.cpp` recognised only `.lora_A/.lora_B`, `.lora_down/.lora_up` and `.alpha`.
A `.diff_b` tensor therefore fell through to `is_overlay_tensor()` — which does not match it —
and hit the hard throw. Meanwhile `native/src/models/h3/lora_policy.cpp` classified `.diff_b`
as a **pi-H3 style DWD overlay**, which forced `:fold` for the whole file, which a pre-quantized
NVFP4 checkpoint then refuses.

### What the LoRA actually contains

| | tensors | distinct modules | adaln modules | `diff_b` |
|---|---:|---:|---:|---:|
| fusion LoRA | 828 | **259** | **51** | 51 |

The 51 `adaln_proj` modules carry every `diff_b` override — that is what "fusion" refers to.
Stripping them (the abandoned approach) left 208 of 259 modules and removed all adapter overrides.

## The patches

**1. `native/src/lora/lora.h` + `stack.cpp` — recognise `diff_b`**

New `DiffBEntry` and `Stack::diff_b`, plus `has_diff_b()` / `apply_diff_b()`. A `.diff_b` tensor is
recorded against its target key instead of aborting the load.

**2. `native/src/models/h3/lora_policy.cpp` — `diff_b` is not an overlay**

`is_lora_tensor_name()` now also matches `.diff_b`, so the file is no longer classified as a DWD
overlay and no longer forced to `:fold`.

**3. `native/src/models/h3/dit.cpp` + `dit.h` — register `adaln_proj`**

New `extra_linears()` and `all_lora_linears()`; the three `lora::open()` call sites in
`pipeline.cpp` now pass `all_lora_linears()`.

> `extra_linears()` is deliberately **separate** from `linears()`. `dit_weights.cpp` indexes
> `linears()` **positionally** (`linears[i*4 + j]`, `refiner_idx = block_count * 4`), so appending
> a fifth entry per block would shift every weight load. A first attempt did exactly that and had
> to be reverted. `native/tests/cpu/model_linears.cpp` still asserts `linears().size() == 209`.

Dimensions, verified against the checkpoint: `hidden = 5376`, `modalities = 3`, `curve_dim = 8`
→ block adaln is `[6*3*5376, 8] = [96768, 8]`, final_layer adaln is `[2*5376, 8] = [10752, 8]`.
`token_refiner` blocks have **no** adaln_proj in the checkpoint, so none is registered for them.

**4. `native/src/models/h3/dit_weights.cpp` — fold onto adaln**

New `upload_adaln_weight()`; `upload_adaln_bias()` now applies `diff_b`. Both are used by
`load_block_header()` and by the `head_adaln` / `head_adaln_bias` load.

They fold **regardless of the LoRA's apply mode**. That is the point: adaln_proj is stored
verbatim and unquantized (bf16, listed in `dit_quantize.cpp`'s `verbatim_non_block_rel_names`), so
folding it is as safe as on an unquantized checkpoint — while the quantized attention/MLP weights
still have to take the `branch` path, which a pre-quantized checkpoint forces. A single apply mode
cannot do both, so the adaln loader accepts either.

**5. `native/include/h3/engine.h` + `geometry.cpp` + `codecs.cpp` + `cache.cpp` + `stages.h` — ABI 5**

ABI 4's `h3_inputs` carried one standalone `audio` field, so `ref_audio_0..N` was impossible no
matter what the node exposed. ABI 5 appends an array and a count while keeping the old field, so an
ABI 2/4 caller is unaffected:

```c
typedef struct h3_audio {
  const float* audio;
  int audio_samples, audio_rate, audio_channels;
} h3_audio;

const struct h3_audio* audios;   /* ABI 5 */
int audio_count;                 /* 0 = fall back to the legacy single audio */
```

`Geometry` gains `std::vector<AudioGeometry> audios` and `all_standalone_audio()`; `pack.cpp` emits
one `Kind::ref_audio` segment per audio; `input_audios()` rejects a negative count, a count above
`k_max_audios = 16`, and a null array, then falls back to the legacy field when `audio_count == 0`.

`cache.cpp` needed a second look. It hashed only `standalone_audio`, so a run that differed from a
cached one *only* in a later audio would hit the cache and reuse the wrong sound. Every audio now
enters the sound digest and the audio count enters the prompt digest. `--audio none` now clears the
standalone list too, so a silent render neither requires nor encodes the audio VAE.

**6. `native/src/models/h3/dit_weights.cpp` + `dit_weights_internal.h` — staging-buffer sizing**

`block_header_bytes()` counted the adaln weight as one bf16 allocation. Under a LoRA that weight
takes **three** in-block allocations — a float32 staging copy for the fold, the factors themselves,
and the folded bf16 result:

```cpp
void* dev_w = l.alloc(count * sizeof(float));       // float32 staging
void* dev_f = l.alloc(fbytes ? fbytes : 1);         // the LoRA factors
void* to   = l.alloc(count * sizeof(__nv_bfloat16)); // the folded result
```

With `hidden = 5376`, `modalities = 3`, `curve_dim = 8` the adaln weight is 1.48 MiB as bf16 and
2.95 MiB as float32, so every staged block overflowed the single-block buffer by **4.43 MiB plus
the factors**:

```
model::load: unmapped block exceeds single-block staging buffer
```

The fix sizes the buffer against the largest header any block needs under the current LoRA stack:
`block_header_bytes(const lora::Stack&, int i)` takes the LoRA-aware path, and `load_dit_blocks()`
takes the max over blocks rather than using the no-LoRA header. A LoRA that carries adaln factors also
forces staged (device-side) blocks: on the host-direct path `upload_adaln_weight()` would hand its
device fold a host pointer.

> **This one only surfaces under memory pressure, and that is what made it look like an OOM.**
> `pick_resident_blocks()` decides how many blocks stay resident; whatever does not fit goes
> through the staging path, and only the staging path checks the buffer size. With plenty free,
> every block is resident and the bug is invisible. On a unified-memory machine the apparent
> pressure can be an illusion: most of the "used" memory is the mmap'd safetensors weights sitting
> in reclaimable page cache, and freeing unrelated GPU services only "fixes" it by nudging the
> resident count past the threshold. The bug was in the size estimate, never in the memory.

**7. `native/src/models/h3/dit_weights.cpp` — convert the adaln weight's dtype**

`upload_adaln_weight()`'s **no-LoRA-factor** branch uploaded the raw tensor slice unconditionally.
Both H3 checkpoints store `adaln_proj.linear.weight` as **F16** while the loader wants **bf16**,
and both are two bytes per element — so nothing errors, and every value is reinterpreted. The
pristine `upload<T>` template converts first; this branch did not:

```cpp
if (view.dtype == target_dtype) upload(l, to, res.file->slice(view));
else { std::vector<T> converted(count); read_into(*res.file, res.name, converted.data(), count);
       upload(l, to, converted.data(), bytes); }
```

It only bites when **no LoRA supplies adaln factors**, which is why Ref2VA was never affected: the
fusion turbo LoRA has them, so it takes the fold branch, which already reads through `read_into`.
FL2VA with the fl2v turbo LoRA — or with no LoRA at all — takes the broken branch, and every such
render came out as pure noise. "FL2VA is broken" and "the loader mishandles dtype when no LoRA
covers adaln" are the same statement, and the second is the useful one.

Verified on a fresh seed at 0.33 MP: FL2VA produces a clean clip whose first frame is the source
picture, and Ref2VA with the fusion turbo LoRA still attaches 208 factor pairs and renders
unchanged.

**8. `options.h` + `options.cpp` + `pack.h` + `pack.cpp` + `stages.h` + `pipeline.cpp` — `--canvas-latent`, `--canvas-strength`**

Fed the previous clip's *pixels*, the engine encodes the canvas itself: a VAE round trip per link,
measured as a uniform ~8 luma loss per join, so a chain darkens monotonically. With
`--canvas-latent` it pins a latent instead and skips `encode_canvas()` entirely. The pack's
MC: Build Canvas produces that latent by re-encoding the previous clip's delivered video onto the
pass-1 grid with ComfyUI's fp16 VAE, so what gets pinned is what the viewer saw.

- Geometry must be explicit (`width`, `height`, `frames`), because the canvas video is what normally
  supplies it; `--canvas-latent` and `--canvas` are mutually exclusive. A mask still applies.
- The canvas has to sit on the grid this render's first pass samples; a latent cannot be resized, so
  one on another grid is refused with both sizes named. The pack's MC: Build Canvas writes that file
  by re-encoding the previous clip's delivered video onto the grid.
- `--canvas-strength` (0, 1] says how hard the pinned rows are enforced. `1.0` reproduces them
  exactly, which also copies every artifact they carry. Below 1.0 the rows are blended toward noise
  (`z' = a·z + (1−a)·noise`) and their timestep relabelled to match, so the model regenerates the
  region guided by the previous clip instead of duplicating it.
- The latent path makes the same `ensure_vram()` reservation the encode path would have made.
  Skipping it left the decoder without headroom and it segfaulted.
- The composite step is skipped: with a latent canvas there are no canvas pixels, so pasting
  decoded frames back into them would both crash on the null pointer and be wrong.

**9. `options.{h,cpp}` + `pack.{h,cpp}` + `pipeline.cpp` — `--pass1-latent-out`, `--pass2-latent-out`, `--upscaling-canvas-latent`**

The mirror image of `--canvas-latent`: it reads a saved latent, so these write one. `write_latent()`
(restored from the pre-`c459fca` patch, back next to `canvas_shape_error()`) writes a
`[24, t, h, w]` float32 tensor as the `"latent"` key of a safetensors file, which is exactly the
shape `--canvas-latent` reads back.

| option | written | grid at 16:9 / 243 frames | size |
|---|---|---|---|
| `pass1-latent-out` | at the top of `run_refine`, before pass 2 is packed | `(24, 72, 48, 84)` = 1344×768 | 26.6 MB |
| `pass2-latent-out` | after `first = std::move(second)`, i.e. the refined result | `(24, 72, 68, 120)` = 1920×1088 | 53.8 MB |

They are **not interchangeable**: a latent cannot be resized, so `canvas_shape_error()` refuses a
first-pass canvas on any other grid by name, and only `pass1-latent-out`'s file can be a
`--canvas-latent`.

**`--upscaling-canvas-latent`** is what reads the other one. In `run_refine`, pass 2's canvas is
normally `upscale_bislerp(first.video, …)`, an enlargement of pass 1's own latent. Given the
option, the engine overlays on that base the rows of the file wherever the mask is below 0.98.
Those are the pinned rows, so a chain makes pass 2 continue from the previous clip's **refined**
rows instead of a 768P enlargement of its pass 1. Two rules the code depends on:

- **The caller relocates the rows.** The engine copies file row *r* onto canvas row *r* and never
  moves a tail row into the pin window. `MC: Build Canvas` does that (`upscaling_latent_path` in,
  `upscaling_canvas_latent_path` out). Fed the previous clip's raw `_p2`, the new clip's row 0 pins
  that clip's first frame: measured 4.56x the natural frame step, worse than no pin.
- **Only the pinned rows are taken.** The file's other rows are zeros, and sampling from zeros
  renders rubble, so a fully released row keeps the bislerp base. "Released" is 0.98, not 1.0: the
  mask is an h264 clip, so a written 255 reads back 253.

Pass 2 also **keeps the canvas mask** again: `run_refine` re-reduces it onto the 2K grid instead of
clearing it. With the mask cleared the canvas reaches pass 2 only as a weak noise blend, at a
weight of about 0.08 under the first sigma; the mask is what makes those rows held. The log line
`upscaling-canvas rows from the file=N of T` is the health check: 6 of 72 for a 243-frame clip with
22 carried and the ramp on.

Measured on a 5-link chain (2026-12-29) with both passes pinned to the previous clip's own latents:
the join fell to **0.24x / 0.72x / 0.93x** of the natural frame step on the three pinned seams,
from 2.14x / 2.34x / 4.59x with pass 1 pinned alone. Background detail across an earlier 5-clip
chain read 7.43 / 6.75 / 5.95 / 7.96 / 7.74: no per-link decay.

**10. `kernels/attn/spark/reblock.cu` + `reblock.h` + `plan/make.cpp` — Spark's row ceiling**

Upstream caps the planner at `16 × 8192 = 131072` rows (`fanout × max_node_rows_unsupervised` from
`reblock.cu`), so a 1920×1088 / 243-frame layout (`sparse_rows=146880`) fell back to dense while the
banner still read "Spark fidelity", which is the *configured* mode. An earlier revision of this patch
raised the cap to `18 × 8192 = 147456` and derived a per-node limit from the device. One real obstacle
remained: `level_layout()` kept a node's row ids (4 bytes) and tags (1 byte) in shared memory, so a
level-1 node needed ~constant + 5·rows — 98.9 KB at 12,416 rows, over GB10's 99 KB
`cudaDevAttrMaxSharedMemoryPerBlockOptin` beyond that. A level-1 node holds rows/16, so no layout
above about 198,600 rows could run Spark on such a device, and a 209-frame remake (252,960 rows,
15,808 per node) never did.

The ids now live in a global copy (`Carve::staged`, `heads × rows × 4` bytes) for every node without
a teacher, which is every node a render runs. A node's shared memory is ~constant + 1 byte per row,
the device allows about 62,000 rows, and the static bound is what binds:
`max_node_rows_unsupervised = 32768`, so the planner cap is `16 × 32768 = 524288`.
`reblock_fits_device()` and `max_rows_for_smem()` stay as the guard for devices with less shared
memory, and the fallback log line still says why: `reason=shared_memory` or `reason=row_range`.

> The ids cannot simply point at the permutation being written: `deal_to_children()` scatters into it
> while the ids are still being read. That shortcut runs without any CUDA error and produces a
> permutation that is not a bijection. The earlier "illegal memory access in `spark/route.cu`" came
> from a different shortcut — an experiment that dropped the ids' shared-memory reservation without
> giving them another home, so the level kernel wrote past its allocation.

Verified on GB10 at the kernel level, on synthetic activations: 146,880 rows at 56 heads (243 frames)
is bit-identical to the engine before this change; 252,960 rows at 28 heads (209-frame remake) and
436,560 rows at 14 heads (362-frame remake) run the whole chunked Spark path with a valid permutation,
and the full path at 436,560 rows is clean under `compute-sanitizer memcheck`. End to end, a
209-frame 1920×1088 remake (252,960 rows, bf16 DiT, fp8 attention, one dense warm-up step) renders
with no fallback line, at 1711 s of DiT against about 3040 s for the dense runs of the same shape.
Attention scratch at 56 heads grows from 5.9 GB at 146,880 rows to 10.8 GB at 252,960 and 20.8 GB at
436,560.

**11. `pipeline.cpp` — adaln width from the checkpoint header**

The adaln projection width is checkpoint-specific (8 for pruned/NVFP4 H3, 2688 for MiniMax-H3
Singularity v1.3). `adaln_in_of()` reads it from the safetensors header — mmap and JSON parse, no
tensor data touched — and every `lora::open()` call site passes
`all_lora_linears(adaln_in_of(checkpoint))`, so a LoRA trained against either layout resolves.

**12. `options.{h,cpp}` + `dit.h` + `dit_weights.cpp` + `pack.{h,cpp}` + `pipeline.cpp` — one session, two passes**

A 2K render used to be two engine processes: pass 1 through the ctypes worker, pass 2 through
`tela render --request`, each loading the 21.5 GB of weights, and pass 1 decoding 768P pixels that
were then thrown away. Five string options (ABI stays 5) make `h3_render` do both passes and decode
once:

| option | default | meaning |
|---|---|---|
| `upscaling-size=<W>x<H>` | unset | The second pass runs only when set. Positive multiples of 32. |
| `upscaling-knots=<csv>` | none | Pass-2 sigmas, same format as `knots`. Required with `upscaling-size`. |
| `upscaling-lora=<file[:strength[:mode]]>` | pass-1 LoRAs | Repeatable; `none` runs pass 2 without LoRAs. |
| `upscaling-cfg=<float>` | 1.0 | Pass-2 CFG. Above 1 also encodes the negative prompt. |

- **Pass 2 is the canvas path.** `pack()` gained an overload that takes the geometry; pass 2 passes
  pass 1's geometry with width, height and `audio_t` swapped, because `geometry()` would resize the
  reused sheets against the new output size. With `Encoded.canvas` set, `init_request_noise` builds
  `x = s0*noise + (1-s0)*clean` and takes the knots as sigmas. The canvas is pass 1's latent through
  `upscale_bislerp()`, a host port of `comfy.utils.bislerp`.
- **Conditioning is reused, never refreshed.** The cache digest includes width and height, so a
  refresh at 2K would reload the 32B text encoder. Pass 2 packs from the very `Encoded` pass 1
  packed from, so refmods and codec/PCRG token pruning carry over.
- **LoRA strength changes without a reload.** `attach_branches()` covers the 208 ordinary linears
  only; the 51 `adaln_proj` folds happened in `load()` alone, so a plain rebranch left adaln at the
  pass-1 strength. `fold_adaln()` re-reads the base weights and folds the stack's factors on the
  host with `lora::fold`'s rounding, before any weight changes; `write_adaln()` then overwrites each
  tensor in place — on the device while its block is resident, otherwise in the host shadow the
  stream ring uploads from — and marks the heap's host snapshot stale. A failed rebranch leaves the
  model reload-only instead of half-swapped. `active_loras_` records
  what is attached; the next `render()` rebranches back, which the CLI's batch mode relies on.
- **Decode once.** Pass 1 skips the codec prefetch and `decode_outputs`; pass 2's result is decoded
  with pass 1's audio latent spliced in. Pass 2 stays video-only, as the request path's refine was.
- **Refused, each with a clear error:** first/last frame or `pins` (encoded at the pass-1 grid),
  windowed sampling, `dwd-adapter`, remake, and a `:fold` LoRA that differs between passes.
  All but the windowed check run before anything is encoded.
- **Pass 2 keeps the pins.** Pass 1 pins the carried rows through `canvas-latent` + `mask`, and
  `run_refine` reduces the same mask onto the 2K grid instead of clearing it, so the refine holds the
  head too; with `--upscaling-canvas-latent` (item 9) it holds the previous clip's *refined* rows.
  Clearing the mask was tried and measured: a sharper pinned head (218 against 111) and background
  (123 against 117) at a slightly looser join (2.11x against 1.92x the natural frame step), and the
  join only fell below one frame step once both passes pinned the previous clip's own latents
  (0.24x-0.93x). The `canvas-latent` still has to be on the grid pass 1 samples; a latent on another
  grid is refused, never resampled.

The log line `lora_adaln refolded 51 adaln projections (lora strength 0.8)` is the evidence that
pass 2 runs the adaln folds at its own strength.

## Result — the unmodified LoRA, no stripping

```
lora_branch attached 208 factor pairs (4663.8 MiB VRAM)
    LoRAs      minimax_h3_ref2v_turbo_fusion_4step_v1.0_pruned_comfyui 1.0 branch
```

208 is correct and is not the whole story: `attach_branches()` walks the ordinary linears only
(51 blocks × 4 + 4). The 51 adaln pairs go through `upload_adaln_weight()` instead, so they never
appear in that count. Both paths are needed, and the file's 259 pairs are all applied.

Verified end to end at 1344×768 / 124 frames / 4 steps against the ComfyUI-native workflow on the
same seed:

```
                              laplacian_var    hf_ratio
ComfyUI MiniMax (bf16)              73.0      0.51587
Tela (int8 convrot)                 85.8      0.53120
```

The sigma schedules match to 1.7e-08, so the LoRA is driven at exactly the noise levels it was
trained for; the sharpness difference is quantisation, not sampling.

## Abandoned: stripping the LoRA

Stripping the 51 adaln modules was the workaround before the engine understood them. It is not
used and should not be: it left 208 of 259 modules, and at 243 frames the consequence was 4 steps
collapsing to noise and 6 steps leaving a flame-like glow around the head. The patch makes the full
LoRA load natively.

## Two things a hand build must also do

**Install the whole runtime.** `bin/tela` and `lib/libh3.so` carry the ABI version independently.
Copying only the library leaves `./tela --version` reporting *abi v4* while the library is ABI 5,
and the caller then rejects the runtime it just built.

**Copy the patched header.** `cmake --install` writes `include/`, but if the header is skipped or
taken from upstream, a caller reading `runtime/include/h3/engine.h` computes an ABI-4 struct layout
against an ABI-5 library and every read past `cfg_scale` lands in the wrong place. Both
`build.sh` and `install.py` copy it and then check that it really declares ABI 5.
