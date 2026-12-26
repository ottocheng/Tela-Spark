"""The Resolution node's presets and its pass-1 / second-pass outputs.

Each preset is (width, height, upscaling, upscaling_width, upscaling_height): width/height is the
frame size pass 1 samples at, and the upscaling pair is the second pass's size (equal to the pass-1
size when upscaling is off).
"""
import importlib.util
import pathlib
import sys
import types
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT / "tests") not in sys.path:
    sys.path.insert(0, str(ROOT / "tests"))
from _comfy_stubs import PACKAGE_NAME, load_plugin_module

resolution_node = load_plugin_module("resolution_node")


class ResolutionTest(unittest.TestCase):
    def test_presets_are_the_expected_sizes_in_order(self):
        self.assertEqual(resolution_node.RESOLUTION_PRESETS, {
            # 16:9 768P: pass 1 1344x768, no second pass so the upscaling size repeats it.
            "16:9 (768P) - 1344 x 768": (1344, 768, False, 1344, 768),
            # 9:16 768P: pass 1 768x1344, no second pass.
            "9:16 (768P) - 768 x 1344": (768, 1344, False, 768, 1344),
            # 1:1 768P: pass 1 768x768, no second pass.
            "1:1 (768P) - 768 x 768": (768, 768, False, 768, 768),
            # 16:9 2K: pass 1 stays 1344x768, second pass 1920x1088.
            "16:9 (2K) - 1920 x 1088": (1344, 768, True, 1920, 1088),
            # 9:16 2K: pass 1 stays 768x1344, second pass 1088x1920.
            "9:16 (2K) - 1088 x 1920": (768, 1344, True, 1088, 1920),
        })
        self.assertEqual(list(resolution_node.RESOLUTION_PRESETS), [
            "16:9 (768P) - 1344 x 768",
            "9:16 (768P) - 768 x 1344",
            "1:1 (768P) - 768 x 768",
            "16:9 (2K) - 1920 x 1088",
            "9:16 (2K) - 1088 x 1920",
        ])
        self.assertEqual(resolution_node.DEFAULT_PRESET, "16:9 (768P) - 1344 x 768")

    def test_upscaling_is_true_exactly_for_the_two_2k_presets(self):
        enabled = []
        for preset, (_w, _h, upscaling, _uw, _uh) in resolution_node.RESOLUTION_PRESETS.items():
            self.assertEqual(upscaling, "2K" in preset, preset)
            if upscaling:
                enabled.append(preset)
        self.assertEqual(len(enabled), 2)

    def test_pass_one_stays_at_768p_and_keeps_the_preset_aspect(self):
        for preset, (w, h, _upscaling, uw, uh) in resolution_node.RESOLUTION_PRESETS.items():
            # Pass 1 never exceeds the 1344x768 pixel budget.
            self.assertLessEqual(w * h, 1344 * 768, preset)
            # Same aspect family, allowing for the 32-pixel grid rounding (1920/1088 vs 1344/768).
            self.assertAlmostEqual(w / h, uw / uh, delta=0.02, msg=preset)
        # 1:1 has no second-pass enlargement and samples at 768x768 (589,824 pixels <= 1,032,192).
        self.assertEqual(resolution_node.RESOLUTION_PRESETS["1:1 (768P) - 768 x 768"],
                         (768, 768, False, 768, 768))

    def test_execute_returns_the_five_values_in_order(self):
        cases = {
            # 16:9 768P: pass 1 and upscaling size are both 1344x768, upscaling off.
            "16:9 (768P) - 1344 x 768": [1344, 768, False, 1344, 768],
            # 1:1 768P: square 768x768, upscaling off.
            "1:1 (768P) - 768 x 768": [768, 768, False, 768, 768],
            # 16:9 2K: pass 1 1344x768, pass 2 1920x1088, upscaling on.
            "16:9 (2K) - 1920 x 1088": [1344, 768, True, 1920, 1088],
            # 9:16 2K: pass 1 768x1344, pass 2 1088x1920, upscaling on.
            "9:16 (2K) - 1088 x 1920": [768, 1344, True, 1088, 1920],
        }
        for preset, expected in cases.items():
            with self.subTest(preset=preset):
                out = resolution_node.TelaResolution.execute(preset)
                self.assertEqual(list(out.args), expected)

    def test_schema_has_five_outputs_with_the_new_names(self):
        schema = resolution_node.TelaResolution.define_schema()
        self.assertEqual(schema.node_id, "TelaSparkResolution")
        self.assertEqual(schema.display_name, "Tela-Spark Resolution")
        self.assertEqual([port["id"] for port in schema.outputs],
                         ["width", "height", "upscaling", "upscaling_width", "upscaling_height"])
        self.assertEqual(len(schema.outputs), 5)
        ports = {port["id"]: port for port in schema.inputs}
        self.assertEqual(ports["preset"]["default"], "16:9 (768P) - 1344 x 768")
        self.assertEqual(list(ports["preset"]["options"]), list(resolution_node.RESOLUTION_PRESETS))

    def test_extension_maps_the_new_class_and_node_id(self):
        if "aiohttp" not in sys.modules:
            aiohttp = types.ModuleType("aiohttp")
            aiohttp.web = types.SimpleNamespace(StreamResponse=types.SimpleNamespace)
            sys.modules["aiohttp"] = aiohttp
        spec = importlib.util.spec_from_file_location(PACKAGE_NAME, ROOT / "__init__.py")
        init_mod = importlib.util.module_from_spec(spec)
        init_mod.__path__ = [str(ROOT)]
        saved = sys.modules.get(PACKAGE_NAME)
        sys.modules[PACKAGE_NAME] = init_mod
        try:
            spec.loader.exec_module(init_mod)
            coro = init_mod.comfy_entrypoint()
            try:
                coro.send(None)
            except StopIteration as done:
                extension = done.value
            coro2 = extension.get_node_list()
            try:
                coro2.send(None)
            except StopIteration as done2:
                nodes = done2.value
        finally:
            if saved is not None:
                sys.modules[PACKAGE_NAME] = saved
        self.assertIn("TelaResolution", [node.__name__ for node in nodes])
        self.assertNotIn("TelaResolutionPreset", [node.__name__ for node in nodes])
        node_ids = [node.define_schema().node_id for node in nodes]
        self.assertIn("TelaSparkResolution", node_ids)
        self.assertNotIn("TelaSparkResolutionPreset", node_ids)


if __name__ == "__main__":
    unittest.main()
