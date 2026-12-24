#!/usr/bin/env bash
# install_tela_spark.sh — build the Tela runtime that this pack drives, with ComfyUI's interpreter.
#
# Tela publishes no aarch64 release, so on a GB10 / DGX Spark the engine is built from source:
# clone the pinned tag, apply the engine patch, build, install into .runtime, verify. This wrapper
# only runs install.py with ComfyUI's own Python when there is one, so the pack is prepared for the
# interpreter that will import it.
#
#   ./install_tela_spark.sh            # clone → patch → build → install → verify
#   ./install_tela_spark.sh --check    # report what is present; build nothing
#
# Environment:
#   TELA_SPARK_PYTHON   interpreter to use (default: ComfyUI's venv, else python3)
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
INSTALLER="$HERE/install.py"

if [ ! -f "$INSTALLER" ]; then
  echo "error: $INSTALLER not found" >&2
  exit 1
fi

PY="${TELA_SPARK_PYTHON:-}"
if [ -z "$PY" ]; then
  for candidate in "$HERE/../../.venv/bin/python" "$HERE/../../venv/bin/python"; do
    if [ -x "$candidate" ]; then PY="$candidate"; break; fi
  done
fi
if [ -z "$PY" ]; then
  PY="$(command -v python3 || true)"
fi
if [ -z "$PY" ]; then
  echo "error: no python3 found. Set TELA_SPARK_PYTHON to the interpreter that runs ComfyUI." >&2
  exit 1
fi

case "${1:-}" in
  -h|--help)
    sed -n '2,14p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
    exit 0
    ;;
  --check)
    echo "Using $PY ($("$PY" -V 2>&1))"
    exec "$PY" "$INSTALLER" --check
    ;;
  "")
    echo "Using $PY ($("$PY" -V 2>&1))"
    exec "$PY" "$INSTALLER"
    ;;
  *)
    echo "error: unknown argument '$1' (expected --check or nothing)" >&2
    exit 2
    ;;
esac
