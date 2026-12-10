import importlib
import pathlib
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT / "tests") not in sys.path:
    sys.path.insert(0, str(ROOT / "tests"))
from _comfy_stubs import load_plugin_module

nodes = load_plugin_module("nodes")


class NodesHelperTest(unittest.TestCase):
    def test_ordered_reference_pictures_sorts_double_digit_indices_numerically(self):
        refs = {
            "ref_image_2": "second",
            "ref_image_10": "tenth",
            "ref_image_1": "first",
            "ref_image_0": None,
        }
        self.assertEqual(nodes.ordered_reference_pictures(refs), ["first", "second", "tenth"])

    def test_save_reference_strips_alpha_and_expands_grayscale(self):
        with tempfile.TemporaryDirectory() as folder:
            root = pathlib.Path(folder)
            rgba = torch.ones((1, 4, 6, 4), dtype=torch.float32)
            rgba_path = nodes.save_reference(rgba, root / "rgba.png")
            with Image.open(rgba_path) as img:
                self.assertEqual(img.mode, "RGB")
                self.assertEqual(img.size, (6, 4))

            gray = torch.full((1, 4, 6, 1), 0.5, dtype=torch.float32)
            gray_path = nodes.save_reference(gray, root / "gray.png")
            with Image.open(gray_path) as img:
                self.assertEqual(img.mode, "RGB")
                self.assertEqual(img.size, (6, 4))

    def test_add_lora_supports_ref_mode_and_skips_zero_strength(self):
        schema = nodes.TelaAddLoRA.define_schema()
        mode_input = next(item for item in schema.inputs if item["id"] == "apply_mode")
        self.assertIn("ref", mode_input["options"])

        with tempfile.TemporaryDirectory() as folder:
            lora_file = pathlib.Path(folder) / "test.safetensors"
            lora_file.write_bytes(b"weights")
            with patch.object(nodes.folder_paths, "get_full_path_or_raise", return_value=str(lora_file)):
                skipped = nodes.TelaAddLoRA.execute("test.safetensors", 0.0, "branch").args[0]
                self.assertEqual(skipped, ())
                added = nodes.TelaAddLoRA.execute("test.safetensors", 0.6, "ref").args[0]
                self.assertEqual(len(added), 1)
                self.assertEqual(added[0].mode, "ref")


if __name__ == "__main__":
    unittest.main()
