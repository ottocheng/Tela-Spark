"""Prepare a local Tela backup before ComfyUI loads the nodes."""

from pathlib import Path
import runpy


installer = Path(__file__).resolve().with_name("install.py")
runpy.run_path(str(installer))["main"](offline_only=True)
