"""Let the test suite run from a folder whose name is not a Python identifier.

pytest's `resolve_package_path` requires every directory on the way up to be a valid identifier, so
a folder named `Tela-Spark` cannot be resolved as a package. pytest then falls back to importing
this folder's `__init__.py` as a top-level module named `__init__`, and every relative import in it
fails with "attempted relative import with no known parent package" — all 75 tests error at setup.

Registering the folder as a synthetic package and pre-seeding `sys.modules["__init__"]` makes that
later import a cache hit, so the file is never executed a second time without a parent package.
ComfyUI itself always imports the plugin as a package, so nothing here changes runtime behaviour.
"""
import importlib.util
import pathlib
import sys
import types

_HERE = pathlib.Path(__file__).resolve().parent
_PKG = "_tela_spark_package"

# The plugin imports comfy_api at module level, and this conftest runs before any test module
# has installed the stubs, so install them here first.
sys.path.insert(0, str(_HERE / "tests"))
from _comfy_stubs import install_comfy_stubs  # noqa: E402

install_comfy_stubs()

if _PKG not in sys.modules:
    _pkg = types.ModuleType(_PKG)
    _pkg.__path__ = [str(_HERE)]
    sys.modules[_PKG] = _pkg

    _spec = importlib.util.spec_from_file_location(f"{_PKG}.__init__", _HERE / "__init__.py")
    _mod = importlib.util.module_from_spec(_spec)
    sys.modules[f"{_PKG}.__init__"] = _mod
    _spec.loader.exec_module(_mod)

    sys.modules.setdefault("__init__", _mod)
