"""Tests for the motion-context chain nodes (canvas latent, mask, trim, save latent)."""
import os
import pathlib
import sys
import tempfile
import unittest
from contextlib import contextmanager
from unittest.mock import patch

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT / "tests") not in sys.path:
    sys.path.insert(0, str(ROOT / "tests"))
from _comfy_stubs import load_plugin_module

motion_context_node = load_plugin_module("motion_context_node")
import folder_paths


def _is_within(directory, target):
    # Same contract as ComfyUI's folder_paths.is_within_directory: realpath both sides.
    try:
        directory = os.path.realpath(directory)
        target = os.path.realpath(target)
        return os.path.commonpath((directory, target)) == directory
    except ValueError:
        return False


@contextmanager
def _comfy_dirs(root):
    output = root / "output"
    input_dir = root / "input"
    temp = root / "temp"
    for folder in (output, input_dir, temp):
        folder.mkdir(parents=True, exist_ok=True)
    with (
        patch.object(folder_paths, "get_output_directory", return_value=str(output), create=True),
        patch.object(folder_paths, "get_input_directory", return_value=str(input_dir), create=True),
        patch.object(folder_paths, "get_temp_directory", return_value=str(temp), create=True),
        patch.object(folder_paths, "is_within_directory", side_effect=_is_within, create=True),
    ):
        yield output, input_dir, temp


@contextmanager
def _safetensors_store(store):
    import safetensors.torch as st

    def load_file(path):
        return store[str(pathlib.Path(path).resolve())]

    def save_file(data, path, metadata=None):
        key = str(pathlib.Path(path).resolve())
        store[key] = {name: tensor.clone() for name, tensor in data.items()}
        pathlib.Path(path).write_bytes(b"safetensors")

    with (
        patch.object(st, "load_file", side_effect=load_file),
        patch.object(st, "save_file", side_effect=save_file),
    ):
        yield store


def _run_canvas(root, prev, frames, tail_frames, geiru_drop=False):
    output, input_dir, _temp = root
    prev_path = (input_dir / "prev.safetensors").resolve()
    prev_path.write_bytes(b"safetensors")
    store = {str(prev_path): {"latent": prev}}
    with _safetensors_store(store):
        out = motion_context_node.TelaMotionContextCanvasLatent.execute(
            str(prev_path), frames, tail_frames, True, geiru_drop)
    saved_path = pathlib.Path(out.args[0]).resolve()
    return str(saved_path), store[str(saved_path)]["latent"]


class MotionContextArithmeticTest(unittest.TestCase):
    def test_check_h3_frames_accepts_only_17n_plus_5(self):
        # H3 renders only 17*n + 5 frames.
        self.assertEqual(motion_context_node._check_h3_frames(5, "clip"), 5)
        self.assertEqual(motion_context_node._check_h3_frames(39, "clip"), 39)
        for bad in (4, 18, 40, 123):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, r"17 \* n \+ 5"):
                motion_context_node._check_h3_frames(bad, "clip")

    def test_trim_audio_drops_the_matching_leading_samples(self):
        images = torch.arange(39 * 2 * 2 * 3, dtype=torch.float32).reshape(39, 2, 2, 3)
        waveform = torch.arange(52000, dtype=torch.float32).reshape(1, 1, 52000)
        audio = {"waveform": waveform, "sample_rate": 32000}
        out = motion_context_node.TelaMotionContextTrim.execute(images, 22, audio)
        kept, trimmed = out.args
        self.assertEqual(tuple(kept.shape), (17, 2, 2, 3))
        torch.testing.assert_close(kept, images[22:])
        # span = round(52000 * 22 / 39) = round(29333.333...) = 29333.
        self.assertEqual(trimmed["waveform"].shape[-1], 22667)
        self.assertEqual(trimmed["waveform"][0, 0, 0].item(), 29333)
        self.assertEqual(trimmed["sample_rate"], 32000)

    def test_pinned_rows_are_starts_below_tail_frames(self):
        with tempfile.TemporaryDirectory() as folder:
            root = pathlib.Path(folder)
            with _comfy_dirs(root) as dirs:
                prev = torch.zeros((24, 12, 2, 2), dtype=torch.float32)
                for row in range(12):
                    prev[:, row] = row + 1
                # 39-frame starts: 0,1,5,9,13,17,18,22,26,30,34,35; below 22 -> rows 0..6.
                _path, canvas = _run_canvas(dirs, prev, 39, 22)
                self.assertEqual(tuple(canvas.shape), (24, 12, 2, 2))
                for slot in range(12):
                    if slot < 7:
                        torch.testing.assert_close(canvas[:, slot], prev[:, 5 + slot])
                    else:
                        self.assertEqual(torch.count_nonzero(canvas[:, slot]).item(), 0)

    def test_geiru_drop_carries_rows_before_the_previous_clips_last_cycle(self):
        with tempfile.TemporaryDirectory() as folder:
            root = pathlib.Path(folder)
            with _comfy_dirs(root) as dirs:
                prev = torch.zeros((24, 12, 2, 2), dtype=torch.float32)
                for row in range(12):
                    prev[:, row] = row + 1
                # 39-frame previous clip: last 17 frames start at 22 -> drop rows 7..11 (5 rows),
                # leaving rows 0..6; the 7 pinned slots take them in order.
                _path, canvas = _run_canvas(dirs, prev, 39, 22, geiru_drop=True)
                for slot in range(7):
                    torch.testing.assert_close(canvas[:, slot], prev[:, slot])

    def test_canvas_latent_matches_the_current_clips_h3_length(self):
        # H3 latent rows: T = (frames - 5) // 17 * 5 + 2, so 73 frames -> 22 rows, 124 -> 37.
        with tempfile.TemporaryDirectory() as folder:
            root = pathlib.Path(folder)
            with _comfy_dirs(root) as dirs:
                for prev_frames, new_frames in ((124, 73), (73, 124)):
                    with self.subTest(prev=prev_frames, new=new_frames):
                        prev_rows = (prev_frames - 5) // 17 * 5 + 2
                        new_rows = (new_frames - 5) // 17 * 5 + 2
                        prev = torch.zeros((24, prev_rows, 2, 2), dtype=torch.float32)
                        for row in range(prev_rows):
                            prev[:, row] = row + 1
                        _path, canvas = _run_canvas(dirs, prev, new_frames, 22)
                        self.assertEqual(tuple(canvas.shape), (24, new_rows, 2, 2))
                        for slot in range(7):
                            torch.testing.assert_close(canvas[:, slot], prev[:, prev_rows - 7 + slot])
                        for row in range(7, new_rows):
                            self.assertEqual(torch.count_nonzero(canvas[:, row]).item(), 0)

    def test_canvas_keeps_a_saved_latent_on_its_own_grid(self):
        # A latent cannot be resized, so the canvas is written on the grid of the latent it was cut from and
        # the engine refuses it if that is not the grid pass 1 samples. It is never fitted.
        # H3 rows: T = (frames - 5) // 17 * 5 + 2, so 73 frames -> 22 rows and 39 frames -> 12 rows.
        with tempfile.TemporaryDirectory() as folder:
            root = pathlib.Path(folder)
            with _comfy_dirs(root) as dirs:
                prev = torch.zeros((24, 22, 68, 120), dtype=torch.float32)
                for row in range(22):
                    prev[:, row] = row + 1
                with patch("comfy.utils.bislerp", create=True) as bislerp:
                    _path, canvas = _run_canvas(dirs, prev, 39, 22)
                self.assertEqual(tuple(canvas.shape), (24, 12, 68, 120))
                bislerp.assert_not_called()
                for slot in range(7):
                    torch.testing.assert_close(canvas[:, slot], prev[:, 15 + slot])
                for row in range(7, 12):
                    self.assertEqual(torch.count_nonzero(canvas[:, row]).item(), 0)

    def test_canvas_latent_uses_a_matching_saved_latent_without_resampling(self):
        with tempfile.TemporaryDirectory() as folder:
            root = pathlib.Path(folder)
            with _comfy_dirs(root) as dirs:
                prev = torch.zeros((24, 12, 48, 84), dtype=torch.float32)
                for row in range(12):
                    prev[:, row] = row + 1
                with patch("comfy.utils.bislerp", create=True) as bislerp:
                    _path, canvas = _run_canvas(dirs, prev, 39, 22)
                self.assertEqual(tuple(canvas.shape), (24, 12, 48, 84))
                bislerp.assert_not_called()
                for slot in range(7):
                    torch.testing.assert_close(canvas[:, slot], prev[:, 5 + slot])

    def test_canvas_node_takes_no_target_and_lets_the_tail_be_zero(self):
        canvas = motion_context_node.TelaMotionContextCanvasLatent.define_schema()
        self.assertEqual([port["id"] for port in canvas.inputs],
                         ["latent_path", "frames", "tail_frames", "enabled", "geiru_drop"])
        self.assertEqual(next(port for port in canvas.inputs if port["id"] == "tail_frames")["min"], 0)
        mask = motion_context_node.TelaMotionContextMask.define_schema()
        self.assertEqual(next(port for port in mask.inputs if port["id"] == "pin_frames")["min"], 0)

    def test_zero_carried_frames_is_a_cut_and_writes_nothing(self):
        # Carried frames are not a suggestion: pinned in front of a prompt that opens on a new shot, the
        # model merges the two and the shot plays almost a second late. Zero carries nothing, so the shot
        # renders on its own timeline exactly as it does with the node switched off.
        with tempfile.TemporaryDirectory() as folder:
            root = pathlib.Path(folder)
            with _comfy_dirs(root) as dirs:
                _output, input_dir, _temp = dirs
                prev_path = (input_dir / "prev.safetensors").resolve()
                prev_path.write_bytes(b"safetensors")
                store = {str(prev_path): {"latent": torch.zeros((24, 12, 2, 2), dtype=torch.float32)}}
                with _safetensors_store(store), patch.object(motion_context_node, "_write_mp4") as mp4:
                    canvas = motion_context_node.TelaMotionContextCanvasLatent.execute(str(prev_path), 39, 0, True, False)
                    mask = motion_context_node.TelaMotionContextMask.execute(39, 0, True)
                self.assertEqual(canvas.args[0], "")
                self.assertEqual(mask.args[0], "")
                self.assertEqual(len(store), 1, "no canvas file was written")
                mp4.assert_not_called()

    def test_canvas_without_a_previous_clip_hands_back_no_canvas(self):
        # The first clip of a chain, or a path whose run has not happened yet: there is nothing to carry. The
        # node says so with an empty path, and the sampler starts from the empty latent as in the plain
        # workflow. A path outside ComfyUI's folders is still refused.
        with tempfile.TemporaryDirectory() as folder:
            root = pathlib.Path(folder)
            with _comfy_dirs(root) as dirs:
                _output, input_dir, temp = dirs
                for raw in ("", "   ", str(input_dir / "not-rendered-yet.safetensors")):
                    with self.subTest(latent_path=raw):
                        out = motion_context_node.TelaMotionContextCanvasLatent.execute(raw, 39, 22, True, False)
                        self.assertEqual(out.args[0], "")
                self.assertEqual(list(pathlib.Path(temp).rglob("*.safetensors")), [], "no canvas was written")
                with self.assertRaises(ValueError):
                    motion_context_node.TelaMotionContextCanvasLatent.execute("/etc/passwd", 39, 22, True, False)

    def test_mask_and_trim_follow_the_canvas_node(self):
        # Wired from the Canvas node's output, they do nothing when it found no canvas, so the first clip of
        # a chain, a missing latent and a switched-off node all fall back to a plain render: nothing pinned,
        # nothing trimmed.
        for node in (motion_context_node.TelaMotionContextMask, motion_context_node.TelaMotionContextTrim):
            follow = next(port for port in node.define_schema().inputs if port["id"] == "canvas_latent_path")
            self.assertTrue(follow["optional"], node.__name__)
            self.assertEqual(follow["type"], "String", node.__name__)
        with patch.object(motion_context_node, "_write_mp4") as mp4:
            self.assertEqual(motion_context_node.TelaMotionContextMask.execute(39, 22, True, "").args[0], "")
            mp4.assert_not_called()
            for wired in ("/temp/canvas.safetensors", None):
                self.assertTrue(motion_context_node.TelaMotionContextMask.execute(39, 22, True, wired).args[0])
            self.assertEqual(mp4.call_count, 2, "a canvas present, or the input not wired, pins as before")
        images = torch.arange(39 * 2 * 2 * 3, dtype=torch.float32).reshape(39, 2, 2, 3)
        audio = {"waveform": torch.zeros((1, 1, 52000)), "sample_rate": 32000}
        for wired in ("/temp/canvas.safetensors", None):
            kept, _trimmed = motion_context_node.TelaMotionContextTrim.execute(images, 22, audio, True, wired).args
            self.assertEqual(kept.shape[0], 17, wired)
        kept, trimmed = motion_context_node.TelaMotionContextTrim.execute(images, 22, audio, True, "").args
        torch.testing.assert_close(kept, images)
        self.assertIs(trimmed, audio)

    def test_canvas_latent_rejects_a_latent_that_is_not_24_channels(self):
        with tempfile.TemporaryDirectory() as folder:
            root = pathlib.Path(folder)
            with _comfy_dirs(root) as dirs:
                prev = torch.zeros((16, 12, 2, 2), dtype=torch.float32)
                with self.assertRaisesRegex(ValueError, "24"):
                    _run_canvas(dirs, prev, 39, 22)

    def test_canvas_latent_rejects_paths_outside_comfy_directories(self):
        with tempfile.TemporaryDirectory() as folder:
            root = pathlib.Path(folder)
            with _comfy_dirs(root) as dirs:
                output, input_dir, _temp = dirs
                outside = (root / "outside" / "secret.safetensors").resolve()
                outside.parent.mkdir(parents=True, exist_ok=True)
                outside.write_bytes(b"safetensors")
                link = input_dir / "linked.safetensors"
                link.symlink_to(outside)
                prev = torch.zeros((24, 12, 2, 2), dtype=torch.float32)
                store = {str(outside): {"latent": prev}}
                with _safetensors_store(store):
                    for raw in (
                        str(outside),
                        "../outside/secret.safetensors",
                        str(link),
                    ):
                        with self.subTest(raw=raw):
                            with self.assertRaisesRegex(ValueError, "must be inside ComfyUI"):
                                motion_context_node.TelaMotionContextCanvasLatent.execute(
                                    raw, 39, 22, True, False)

    def test_two_nodes_get_distinct_temp_paths(self):
        with tempfile.TemporaryDirectory() as folder:
            root = pathlib.Path(folder)
            with _comfy_dirs(root) as dirs:
                _output, input_dir, _temp = dirs
                prev_path = (input_dir / "prev.safetensors").resolve()
                prev_path.write_bytes(b"safetensors")
                prev = torch.zeros((24, 12, 2, 2), dtype=torch.float32)
                store = {str(prev_path): {"latent": prev}}
                with _safetensors_store(store):
                    first_canvas = motion_context_node.TelaMotionContextCanvasLatent.execute(
                        str(prev_path), 39, 22, True, False).args[0]
                    second_canvas = motion_context_node.TelaMotionContextCanvasLatent.execute(
                        str(prev_path), 39, 22, True, False).args[0]
                self.assertNotEqual(first_canvas, second_canvas)
                self.assertTrue(pathlib.Path(first_canvas).is_file())
                self.assertTrue(pathlib.Path(second_canvas).is_file())

                written = []

                def fake_mp4(path, frames):
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(b"mp4")
                    written.append((str(path), frames.copy()))

                with patch.object(motion_context_node, "_write_mp4", side_effect=fake_mp4):
                    first_mask = motion_context_node.TelaMotionContextMask.execute(39, 22).args[0]
                    second_mask = motion_context_node.TelaMotionContextMask.execute(39, 16).args[0]
                self.assertNotEqual(first_mask, second_mask)
                self.assertTrue(pathlib.Path(first_mask).is_file())
                self.assertTrue(pathlib.Path(second_mask).is_file())
                self.assertEqual([len(frames) for _p, frames in written], [39, 39])


class SaveClipLatentTest(unittest.TestCase):
    """The next clip pins what this node writes, so it has to be the latent the FIRST pass sampled: that
    one sits on the grid pass 1 samples again, and a latent cannot be resized."""

    def _save(self, latent):
        with tempfile.TemporaryDirectory() as folder:
            root = pathlib.Path(folder)
            store = {}
            with _comfy_dirs(root) as (output, _input, _temp), _safetensors_store(store), \
                 patch.object(folder_paths, "get_save_image_path", create=True,
                              return_value=(str(output), "latent", 1, "", "latent")):
                path = motion_context_node.TelaMotionContextSaveLatent.execute(latent, "mc/latent").args[0]
            return store[str(pathlib.Path(path).resolve())]["latent"]

    def test_writes_the_first_pass_latent_when_the_sampler_produced_one(self):
        first = torch.zeros((1, 24, 12, 48, 84))
        final = torch.ones((1, 24, 12, 68, 120))
        saved = self._save({"samples": final, "pass1_samples": first})
        self.assertEqual(tuple(saved.shape), (24, 12, 48, 84))
        self.assertEqual(torch.count_nonzero(saved).item(), 0)

    def test_writes_the_samples_of_a_single_pass_render(self):
        samples = torch.ones((1, 24, 12, 48, 84))
        saved = self._save({"samples": samples})
        torch.testing.assert_close(saved, samples[0])
        self.assertEqual(saved.dtype, torch.float32)


if __name__ == "__main__":
    unittest.main()
