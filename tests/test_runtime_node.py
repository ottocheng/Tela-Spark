import importlib.util
import ntpath
import os
import pathlib
import posixpath
import sys
import tempfile
import types
import unittest
from unittest.mock import Mock, patch

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT / "tests") not in sys.path:
    sys.path.insert(0, str(ROOT / "tests"))
from _comfy_stubs import PACKAGE_NAME, install_comfy_stubs, load_plugin_module

install_comfy_stubs()
if "aiohttp" not in sys.modules:
    aiohttp = types.ModuleType("aiohttp")
    aiohttp.web = types.SimpleNamespace(StreamResponse=Mock)
    sys.modules["aiohttp"] = aiohttp


class RuntimeNodeTest(unittest.TestCase):
    def test_imports_cleanly_when_prompt_server_instance_is_none(self):
        runtime_node = load_plugin_module("runtime_node")
        self.assertTrue(hasattr(runtime_node, "TelaCheckRuntime"))

        spec = importlib.util.spec_from_file_location(PACKAGE_NAME, ROOT / "__init__.py")
        init_mod = importlib.util.module_from_spec(spec)
        init_mod.__path__ = [str(ROOT)]
        sys.modules[PACKAGE_NAME] = init_mod
        spec.loader.exec_module(init_mod)
        coro = init_mod.comfy_entrypoint()
        try:
            coro.send(None)
        except StopIteration as done:
            ext = done.value
        coro2 = ext.get_node_list()
        try:
            coro2.send(None)
        except StopIteration as done2:
            nodes = done2.value
        self.assertEqual(len(nodes), 10)
        # The four deprecated nodes and the three unused MC helpers are gone for good; a regression
        # that re-registers one shows up here as an unexpected id. MC: Save clip latent is back: the
        # latent carry it writes is what pins a chain link byte-identically. MC: Save segment is Save
        # Video handing the clip's latent paths on, so the next clip waits for the segment.
        self.assertEqual(
            sorted(n.__name__ for n in nodes),
            ["TelaAddLoRA", "TelaCheckRuntime", "TelaFL2VASampler", "TelaMotionContextCanvasLatent",
             "TelaMotionContextMask", "TelaMotionContextSaveLatent", "TelaMotionContextSaveSegment",
             "TelaMotionContextTrim", "TelaRef2VASampler", "TelaResolution"])

    def test_register_routes_is_idempotent(self):
        runtime_node = load_plugin_module("runtime_node")
        post = Mock(side_effect=lambda _path: (lambda fn: fn))
        fake_server = types.SimpleNamespace(routes=types.SimpleNamespace(post=post), add_on_prompt_handler=Mock())
        runtime_node.register_routes(fake_server)
        runtime_node.register_routes(fake_server)
        post.assert_called_once_with("/tela-spark/check-runtime")
        fake_server.add_on_prompt_handler.assert_called_once_with(runtime_node.normalize_prompt_model_paths)

    def test_linux_runtime_check_requires_bundled_tokenizer(self):
        runtime_node = load_plugin_module("runtime_node")
        with tempfile.TemporaryDirectory() as folder:
            bin_dir = pathlib.Path(folder) / "bin"
            bin_dir.mkdir(parents=True)
            exe = bin_dir / "tela"
            exe.write_bytes(b"elf")
            lib_dir = bin_dir.parent / "lib"
            lib_dir.mkdir()
            (lib_dir / "libh3.so").write_bytes(b"so")
            with patch.object(runtime_node, "find_executable", return_value=exe), \
                 patch.object(sys, "platform", "linux"):
                result = runtime_node.check_runtime_status()
                self.assertFalse(result["runtime_ready"])
                self.assertIn("vocab.json", result["status"])

    def test_execute_returns_structured_tela_runtime_ui_payload(self):
        runtime_node = load_plugin_module("runtime_node")
        sample = {"runtime_ready": True, "summary": "RTX 5080", "status": "Runtime ready"}
        with patch.object(runtime_node, "check_runtime_status", return_value=sample):
            output = runtime_node.TelaCheckRuntime.execute()
            self.assertEqual(output.args, (True, "Runtime ready"))
            self.assertEqual(output.ui["tela_runtime"], (sample,))
            self.assertEqual(output.ui["text"], ("Runtime ready",))


    def test_flat_linux_runtime_uses_assets_beside_executable(self):
        runtime_node = load_plugin_module("runtime_node")
        with tempfile.TemporaryDirectory() as folder:
            root = pathlib.Path(folder) / "tela-runtime"
            for name in ("tela", "libh3.so", *runtime_node.COMMON_RUNTIME_ASSETS):
                target = root / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.touch()
            with patch.object(sys, "platform", "linux"):
                runtime_node._verify_runtime_files(root / "tela", managed_root=None)

    def test_prompt_names_match_installed_paths_in_both_directions(self):
        nodes = load_plugin_module("nodes")
        categories = {
            "diffusion_models": "MiniMax-H3/model.safetensors",
            "loras": "MiniMax-H3/adapter.safetensors",
            "latent_upscale_models": "H3/upscale.safetensors",
        }
        for host_path, saved_path in ((posixpath, ntpath), (ntpath, posixpath)):
            with self.subTest(host=host_path.__name__), patch.object(
                nodes.folder_paths, "get_filename_list",
                side_effect=lambda key: [host_path.normpath(categories[key])],
            ):
                graph = {
                    "1": {"class_type": "TelaSparkFL2VASampler", "inputs": {
                        "checkpoint": saved_path.normpath(categories["diffusion_models"]),
                    }},
                    "2": {"class_type": "TelaSparkAddLoRA", "inputs": {"lora": saved_path.normpath(categories["loras"])}},
                    "3": {"class_type": "LatentUpscaleModelLoader", "inputs": {
                        "model_name": saved_path.normpath(categories["latent_upscale_models"]),
                    }},
                    "4": {"class_type": "TelaSparkAddLoRA", "inputs": {"lora": "Different/adapter.safetensors"}},
                }
                data = {"prompt": graph}
                self.assertIs(nodes.normalize_prompt_model_paths(data), data)
                self.assertEqual(graph["1"]["inputs"]["checkpoint"], host_path.normpath(categories["diffusion_models"]))
                self.assertEqual(graph["2"]["inputs"]["lora"], host_path.normpath(categories["loras"]))
                self.assertEqual(graph["3"]["inputs"]["model_name"], host_path.normpath(categories["latent_upscale_models"]))
                self.assertEqual(graph["4"]["inputs"]["lora"], "Different/adapter.safetensors")

    def test_unrelated_prompt_does_not_rewrite_native_loader(self):
        nodes = load_plugin_module("nodes")
        model_name = ntpath.join("H3", "upscale.safetensors")
        loader = {"class_type": "LatentUpscaleModelLoader", "inputs": {"model_name": model_name}}
        with patch.object(nodes.folder_paths, "get_filename_list") as list_models:
            nodes.normalize_prompt_model_paths({"prompt": {"1": loader}})
        list_models.assert_not_called()
        self.assertEqual(loader["inputs"]["model_name"], model_name)


if __name__ == "__main__":
    unittest.main()
