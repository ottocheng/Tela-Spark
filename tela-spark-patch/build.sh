#!/usr/bin/env bash
# build.sh — build the patched Tela runtime without ComfyUI.
#
# `../install.py` does the same job for the node pack and is what you want if you are here for
# ComfyUI. This script exists for the other case: you want a patched Tela binary to drive from
# the CLI or your own code.
#
#   ./build.sh                 # clone (if needed) → patch → build → install → verify
#   TELA_SRC=... TELA_PREFIX=... ./build.sh
#
# Environment:
#   TELA_TAG       upstream tag to build           (default v0.5.1)
#   TELA_COMMIT    commit the patch was made for   (default 63118a0963d7bd734fa6f07fce010bf032485e5b)
#   TELA_UPSTREAM  git remote                      (default https://github.com/sfumato-ai/tela.git)
#   TELA_CUDA_ARCH CUDA architecture               (default: detected from the first CUDA device)
#   TELA_JOBS      parallel build jobs             (default 4; every core gets SIGTERMed on this tree)
#   TELA_SRC       source checkout                 (default ../tela)
#   TELA_PREFIX    install prefix                  (default ../.runtime/tela-$TELA_TAG-linux-aarch64)
#
# Requirements: git, CMake >= 3.28, the CUDA toolkit (nvcc), and Ninja or make.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PACK="$(dirname "$HERE")"

TAG="${TELA_TAG:-v0.5.1}"
COMMIT="${TELA_COMMIT:-63118a0963d7bd734fa6f07fce010bf032485e5b}"
UPSTREAM="${TELA_UPSTREAM:-https://github.com/sfumato-ai/tela.git}"
# Detect the CUDA architecture from the first visible device: nvidia-smi reports "12.1",
# which CMake wants as "121". TELA_CUDA_ARCH overrides it for a build you intend to move.
detect_arch() {
  command -v nvidia-smi >/dev/null 2>&1 || return 0
  nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d '. '
}
ARCH="${TELA_CUDA_ARCH:-$(detect_arch)}"
JOBS="${TELA_JOBS:-4}"
SRC="${TELA_SRC:-$PACK/tela}"
PREFIX="${TELA_PREFIX:-$PACK/.runtime/tela-$TAG-linux-aarch64}"
PATCH="$HERE/engine-abi5-adaln-full.patch"

say() { printf '  %s\n' "$*"; }
die() { printf 'error: %s\n' "$*" >&2; exit 1; }
need() { command -v "$1" >/dev/null 2>&1 || die "missing $1 — $2"; }

need git "install git"
need cmake "install CMake 3.28 or newer (upstream's native/CMakeLists.txt requires 3.28)"
need nvcc "install the CUDA toolkit; it is commonly at /usr/local/cuda"

# CMake's CUDA language check fails early when nvcc is not on PATH, and CUDA_HOME is not
# always exported.
if [ -z "${CUDA_HOME:-}" ] && [ -d /usr/local/cuda ]; then
  export CUDA_HOME=/usr/local/cuda
  export PATH="$CUDA_HOME/bin:$PATH"
fi

GENERATOR=()
if command -v ninja >/dev/null 2>&1; then
  GENERATOR=(-G Ninja)
elif command -v make >/dev/null 2>&1; then
  say "ninja not found — falling back to Unix Makefiles"
else
  die "neither ninja nor make is available; install one (pipx install ninja, or apt install ninja-build)"
fi

[ -f "$PATCH" ] || die "the engine patch is missing: $PATCH"

if [ -d "$SRC/.git" ]; then
  say "reusing the checkout at $SRC"
else
  say "cloning $TAG from $UPSTREAM"
  rm -rf "$SRC"
  git clone --depth 1 --branch "$TAG" "$UPSTREAM" "$SRC"
fi

head="$(git -C "$SRC" rev-parse HEAD)"
[ "$head" = "$COMMIT" ] || die "$SRC is at $head, but the patch was made against $COMMIT.
       Delete the folder to re-clone, or rebase $PATCH onto the tree you have."

say "applying $(basename "$PATCH")"
if git -C "$SRC" apply --check "$PATCH" 2>/dev/null; then
  git -C "$SRC" apply "$PATCH"
elif git -C "$SRC" apply --check --reverse "$PATCH" 2>/dev/null; then
  say "patch already present in the source"
else
  # A tree patched by an older revision of this file matches neither direction. Reset the tracked
  # files (keeping build/ so an incremental compile still works) and try once more.
  say "source does not match the patch — resetting tracked files to $COMMIT and retrying"
  git -C "$SRC" checkout -- .
  git -C "$SRC" clean -fdq -e build
  git -C "$SRC" apply --check "$PATCH" 2>/dev/null \
    || die "the patch does not apply to $TAG even from a clean tree. Rebase $PATCH onto the new tag."
  git -C "$SRC" apply "$PATCH"
fi

say "configuring (CUDA arch $ARCH)"
cmake -S "$SRC/native" -B "$SRC/build" "${GENERATOR[@]}" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES="$ARCH"

say "building with $JOBS jobs — this takes a while on a cold machine"
cmake --build "$SRC/build" --parallel "$JOBS"

say "installing into $PREFIX"
# Install the WHOLE runtime. bin/tela and lib/libh3.so carry the ABI version independently, so a
# hand-copied library beside an old binary reports the wrong ABI and the caller rejects it.
rm -rf "$PREFIX"
cmake --install "$SRC/build" --prefix "$PREFIX"

# The runtime header must ship the same ABI as the library, or a caller reading the header
# computes an ABI-4 struct layout against an ABI-5 library.
mkdir -p "$PREFIX/include/h3"
cp "$SRC/native/include/h3/engine.h" "$PREFIX/include/h3/engine.h"
grep -q 'H3_ABI_VERSION 5u' "$PREFIX/include/h3/engine.h" \
  || die "the installed header does not declare ABI 5 — the patch did not reach native/include/h3/engine.h"

for f in bin/tela lib/libh3.so assets/qwen2-tokenizer/vocab.json assets/h3-act-scales.safetensors presets/default.txt; do
  [ -f "$PREFIX/$f" ] || die "install incomplete: $PREFIX/$f is missing"
done

say "verifying"
"$PREFIX/bin/tela" --version | sed 's/^/  /'
say "done — runtime in $PREFIX"
say "point a caller at it with: export TELA_EXECUTABLE=$PREFIX/bin/tela"
