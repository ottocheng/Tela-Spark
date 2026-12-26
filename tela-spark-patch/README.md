# tela-spark-patch

The engine patch this pack cannot run without, plus everything needed to apply and build it by
hand.

| File | What it is |
|---|---|
| `engine-abi5-adaln-full.patch` | The patch, against **v0.5.1** (`63118a0963d7bd734fa6f07fce010bf032485e5b`). Run `git apply --numstat tela-spark-patch/engine-abi5-adaln-full.patch` for its current file and line counts. |
| `ENGINE_PATCHES.md` | Why each change exists, with the measurements behind it. |
| `build.sh` | Clone → patch → build → install → verify, for people who want the engine without ComfyUI. |
| `NOTICE.md` | Upstream copyright and licence. Read it before redistributing anything built from this. |

The pinned version and commit live in `../runtime_release.json`, which is what `../install.py`
reads. The patch applies cleanly to a pristine `v0.5.1` checkout and to nothing else — a moved
tag is a hard error in the installer, never a silent unpatched build.

## Apply it

```bash
git clone --depth 1 --branch v0.5.1 https://github.com/sfumato-ai/tela.git
cd tela && git apply /path/to/tela-spark-patch/engine-abi5-adaln-full.patch
```

Or let the pack do all of it — clone, patch, build, install, verify:

```bash
python install.py            # from the pack folder; see the pack README
```

## What the patch adds

1. **`diff_b` tensors and `adaln_proj` as LoRA targets** — the 4-step turbo *fusion* LoRA loads
   unmodified. Stock v0.5.1 refuses it in every apply mode.
2. **ABI 5: a list of standalone reference audios** — `ref_audio_0..N` instead of one. ABI 2 and 4
   callers are unaffected.
3. **LoRA-aware staging-buffer sizing** — sizes the buffer for the tensors a LoRA adds, so
   `unmapped block exceeds single-block staging buffer` cannot appear under memory pressure. It
   looks like an OOM and is not one.
4. **Correct dtype conversion for the adaln weight** — on v0.5.1 a LoRA-less FL2VA render came
   out as pure noise, silently, because the checkpoint stores the tensor as F16, the loader wants
   bf16, and both are two bytes per element so nothing errors.
5. **`--canvas-latent` and `--canvas-strength`** — pin a canvas latent and skip the engine's own
   canvas encode; the pack's MC: Build Canvas supplies the previous clip's frames re-encoded onto
   the pass-1 grid.
6. **Spark's row ceiling raised to 524,288 rows** — a 209-frame 1080p remake (252,960 rows) now runs
   Spark, at 1711 s of DiT against about 3040 s dense on a GB10; before, anything above about
   198,600 rows silently ran dense.
7. **adaln width read from the checkpoint header** — a LoRA trained against either adaln layout
   resolves.
8. **Two-pass upscaling in one engine session** — engine options `upscaling-size`, `upscaling-knots`,
   `upscaling-lora` and `upscaling-cfg`, the samplers' `upscaling*` inputs, and
   `[Pass 1]`/`[Pass 2]` log labels. Pass 2 upscales pass 1's latent and samples it in the same session,
   decoding once.

`ENGINE_PATCHES.md` has the root cause, the arithmetic and the dead ends for each.

## If you change the engine

The patch is the source of truth, and it must stay in step with the tree it was built from:

```bash
git -C <your tela checkout> diff > tela-spark-patch/engine-abi5-adaln-full.patch
git clone --depth 1 --branch v0.5.1 https://github.com/sfumato-ai/tela.git /tmp/pristine
git -C /tmp/pristine apply --check "$PWD/tela-spark-patch/engine-abi5-adaln-full.patch"   # must be clean
```

A patch that only reverse-applies to your already-patched tree proves nothing.
