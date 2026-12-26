"""Tests for the motion-context chain nodes (canvas, mask, trim)."""
import json
import os
import pathlib
import subprocess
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


def _rows(rows, height=2, width=2):
    """A re-encoded tail whose row r is uniformly r + 1."""
    tail = torch.zeros((24, rows, height, width), dtype=torch.float32)
    for row in range(rows):
        tail[:, row] = row + 1
    return tail


def _canvas_of(tail, frames, tail_frames, geiru_drop=False):
    """The canvas the builder writes for a re-encoded tail."""
    store = {}
    with tempfile.TemporaryDirectory() as folder, _comfy_dirs(pathlib.Path(folder)), _safetensors_store(store):
        path = motion_context_node._write_canvas(tail, frames, tail_frames, geiru_drop)
    return store[str(pathlib.Path(path).resolve())]["latent"]


def _write_gray_video(path, frames, size=(64, 96)):
    """A test clip whose frame i is uniformly i * 5 in every channel, written losslessly."""
    raw = b"".join(bytes([i * 5]) * (size[0] * size[1] * 3) for i in range(frames))
    result = subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{size[0]}x{size[1]}", "-r", "24", "-i", "-", "-c:v", "libx264", "-crf", "0",
         "-pix_fmt", "yuv444p", str(path)], input=raw, capture_output=True)
    if result.returncode:
        raise unittest.SkipTest(f"ffmpeg cannot write a lossless test clip: {result.stderr.decode()[:200]}")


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
        # 39-frame starts: 0,1,5,9,13,17,18,22,26,30,34,35; below 22 -> rows 0..6.
        canvas = _canvas_of(_rows(12), 39, 22)
        self.assertEqual(tuple(canvas.shape), (24, 12, 2, 2))
        for slot in range(12):
            if slot < 7:
                torch.testing.assert_close(canvas[:, slot], torch.full((24, 2, 2), float(5 + slot + 1)))
            else:
                self.assertEqual(torch.count_nonzero(canvas[:, slot]).item(), 0)

    def test_geiru_drop_carries_rows_before_the_previous_clips_last_cycle(self):
        # 39-frame previous clip: last 17 frames start at 22 -> drop rows 7..11 (5 rows),
        # leaving rows 0..6; the 7 pinned slots take them in order.
        canvas = _canvas_of(_rows(12), 39, 22, geiru_drop=True)
        for slot in range(7):
            torch.testing.assert_close(canvas[:, slot], torch.full((24, 2, 2), float(slot + 1)))

    def test_canvas_matches_the_current_clips_h3_length(self):
        # H3 latent rows: T = (frames - 5) // 17 * 5 + 2, so 73 frames -> 22 rows, 124 -> 37.
        for tail_frames, new_frames in ((124, 73), (73, 124)):
            with self.subTest(tail=tail_frames, new=new_frames):
                tail_rows = (tail_frames - 5) // 17 * 5 + 2
                new_rows = (new_frames - 5) // 17 * 5 + 2
                canvas = _canvas_of(_rows(tail_rows), new_frames, 22)
                self.assertEqual(tuple(canvas.shape), (24, new_rows, 2, 2))
                for slot in range(7):
                    torch.testing.assert_close(canvas[:, slot], torch.full((24, 2, 2), float(tail_rows - 7 + slot + 1)))
                for row in range(7, new_rows):
                    self.assertEqual(torch.count_nonzero(canvas[:, row]).item(), 0)

    def test_canvas_is_written_on_the_grid_the_tail_was_encoded_at(self):
        # The node has already brought the frames to the pass-1 size; the canvas takes that grid as is.
        with patch("comfy.utils.bislerp", create=True) as bislerp:
            canvas = _canvas_of(_rows(12, 68, 120), 39, 22)
        self.assertEqual(tuple(canvas.shape), (24, 12, 68, 120))
        bislerp.assert_not_called()

    def test_canvas_refuses_a_tail_that_is_not_24_channels(self):
        with self.assertRaisesRegex(ValueError, "24"):
            _canvas_of(torch.zeros((16, 12, 2, 2)), 39, 22)

    def test_canvas_node_lets_the_tail_be_zero(self):
        canvas = motion_context_node.TelaMotionContextCanvasLatent.define_schema()
        self.assertEqual(canvas.display_name, "Tela-Spark MC: Build Canvas")
        self.assertEqual([port["id"] for port in canvas.inputs],
                         ["frames", "tail_frames", "enabled", "geiru_drop", "video_path"])
        self.assertEqual(next(port for port in canvas.inputs if port["id"] == "tail_frames")["min"], 0)
        mask = motion_context_node.TelaMotionContextMask.define_schema()
        self.assertEqual(next(port for port in mask.inputs if port["id"] == "pin_frames")["min"], 0)

    def test_the_save_latent_node_is_gone(self):
        # The canvas comes from the previous clip's video; nothing saves or loads a latent any more.
        self.assertFalse(hasattr(motion_context_node, "TelaMotionContextSaveLatent"))

    def test_zero_carried_frames_is_a_cut_and_reads_nothing(self):
        # Carried frames are not a suggestion: pinned in front of a prompt that opens on a new shot, the
        # model merges the two and the shot plays almost a second late. Zero carries nothing, so the shot
        # renders on its own timeline exactly as it does with the node switched off.
        with patch.object(motion_context_node, "_reencoded_tail") as reencode, \
                patch.object(motion_context_node, "_write_mp4") as mp4:
            canvas = motion_context_node.TelaMotionContextCanvasLatent.execute(39, 0, True, False, "/output/prev.mp4")
            mask = motion_context_node.TelaMotionContextMask.execute(39, 0, True)
        self.assertEqual((canvas.args[0], mask.args[0]), ("", ""))
        reencode.assert_not_called()
        mp4.assert_not_called()

    def test_canvas_without_a_previous_clip_hands_back_no_canvas(self):
        # The first clip of a chain, or a video whose run has not happened yet: there is nothing to carry.
        # The node says so with an empty path, and the sampler starts from the empty latent as in the
        # plain workflow.
        with tempfile.TemporaryDirectory() as folder:
            root = pathlib.Path(folder)
            with _comfy_dirs(root) as dirs:
                _output, input_dir, temp = dirs
                for raw in ("", "   ", str(input_dir / "not-rendered-yet.mp4")):
                    with self.subTest(video_path=raw):
                        out = motion_context_node.TelaMotionContextCanvasLatent.execute(39, 22, True, False, raw)
                        self.assertEqual(out.args[0], "")
                self.assertEqual(list(pathlib.Path(temp).rglob("*.safetensors")), [], "no canvas was written")

    def test_mask_and_trim_follow_the_canvas_node(self):
        # Wired from the Canvas node's output, they do nothing when it found no canvas, so the first clip of
        # a chain, a missing video and a switched-off node all fall back to a plain render: nothing pinned,
        # nothing trimmed.
        for node in (motion_context_node.TelaMotionContextMask, motion_context_node.TelaMotionContextTrim):
            follow = next(port for port in node.define_schema().inputs if port["id"] == "canvas_latent_path")
            self.assertTrue(follow["optional"], node.__name__)
            self.assertEqual(follow["type"], "String", node.__name__)
        with tempfile.TemporaryDirectory() as folder, _comfy_dirs(pathlib.Path(folder)), \
                patch.object(motion_context_node, "_write_mp4") as mp4:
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

    def test_canvas_refuses_videos_outside_comfy_directories(self):
        with tempfile.TemporaryDirectory() as folder:
            root = pathlib.Path(folder)
            with _comfy_dirs(root) as dirs:
                output, input_dir, _temp = dirs
                outside = (root / "outside" / "secret.mp4").resolve()
                outside.parent.mkdir(parents=True, exist_ok=True)
                outside.write_bytes(b"mp4")
                link = input_dir / "linked.mp4"
                link.symlink_to(outside)
                for raw in (str(outside), "../outside/secret.mp4", str(link)):
                    with self.subTest(raw=raw), patch.object(motion_context_node, "_reencoded_tail") as reencode:
                        with self.assertRaisesRegex(ValueError, "must be inside ComfyUI"):
                            motion_context_node.TelaMotionContextCanvasLatent.execute(39, 22, True, False, raw)
                        reencode.assert_not_called()

    def test_two_runs_get_distinct_temp_paths(self):
        with tempfile.TemporaryDirectory() as folder:
            root = pathlib.Path(folder)
            with _comfy_dirs(root):
                video = root / "output" / "prev.mp4"
                video.write_bytes(b"mp4")
                with _safetensors_store({}), patch.object(motion_context_node, "_reencoded_tail", return_value=_rows(12)) as reencode:
                    first_canvas = motion_context_node.TelaMotionContextCanvasLatent.execute(39, 22, True, False, str(video)).args[0]
                    second_canvas = motion_context_node.TelaMotionContextCanvasLatent.execute(39, 22, True, False, str(video)).args[0]
                self.assertEqual(reencode.call_count, 2)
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


class CanvasFromDeliveredVideoTest(unittest.TestCase):
    """The canvas is the previous clip's delivered video: its carried window, resized and re-encoded."""

    def _canvas_from_video(self, dirs, reencoded, tail_frames=22, geiru_drop=True, video="video/prev.mp4", exists=True):
        output, _input_dir, _temp = dirs
        path = (output / video).resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        if exists:
            path.write_bytes(b"mp4")
        calls = []

        def reencoded_tail(path, count):
            calls.append((pathlib.Path(path).resolve(), count))
            return reencoded

        store = {}
        with _safetensors_store(store), patch.object(motion_context_node, "_reencoded_tail", side_effect=reencoded_tail):
            out = motion_context_node.TelaMotionContextCanvasLatent.execute(243, tail_frames, True, geiru_drop, str(path))
        return calls, out, store

    def test_carries_the_window_before_the_last_cycle(self):
        with tempfile.TemporaryDirectory() as folder, _comfy_dirs(pathlib.Path(folder)) as dirs:
            calls, out, store = self._canvas_from_video(dirs, _rows(12))
            # 39 delivered frames are re-encoded: the 22 carried plus the 17 the Geiru drop removes.
            output, _input_dir, _temp = dirs
            self.assertEqual(calls, [((output / "video" / "prev.mp4").resolve(), 39)])
            canvas = store[str(pathlib.Path(out.args[0]).resolve())]["latent"]
            for slot in range(7):
                torch.testing.assert_close(canvas[:, slot], torch.full((24, 2, 2), float(slot + 1)))
            self.assertEqual(torch.count_nonzero(canvas[:, 7:]).item(), 0)

    def test_without_geiru_drop_reencodes_exactly_the_carried_frames(self):
        with tempfile.TemporaryDirectory() as folder, _comfy_dirs(pathlib.Path(folder)) as dirs:
            output, _input_dir, _temp = dirs
            calls, out, store = self._canvas_from_video(dirs, torch.ones((24, 7, 2, 2)), geiru_drop=False)
            self.assertEqual(calls, [((output / "video" / "prev.mp4").resolve(), 22)])
            canvas = store[str(pathlib.Path(out.args[0]).resolve())]["latent"]
            for slot in range(7):
                torch.testing.assert_close(canvas[:, slot], torch.ones(24, 2, 2))

    def test_off_grid_tail_frames_round_the_window_up_to_the_latent_grid(self):
        # 16 carried frames are not a whole number of latent steps. The window is encoded as the next
        # valid length, and the canvas builder then pins the rows that start below 16, as it always did.
        for geiru_drop, encoded in ((False, 22), (True, 39)):
            with self.subTest(geiru_drop=geiru_drop), tempfile.TemporaryDirectory() as folder, \
                    _comfy_dirs(pathlib.Path(folder)) as dirs:
                calls, out, store = self._canvas_from_video(dirs, _rows(7 + 5 * geiru_drop), tail_frames=16, geiru_drop=geiru_drop)
                output, _input_dir, _temp = dirs
                self.assertEqual(calls, [((output / "video" / "prev.mp4").resolve(), encoded)])
                canvas = store[str(pathlib.Path(out.args[0]).resolve())]["latent"]
                # Starts below 16 in a 243-frame clip: 0, 1, 5, 9, 13 -> five rows, filled with the five
                # rows before the dropped cycle, exactly as the latent path filled them.
                for slot, value in enumerate((3, 4, 5, 6, 7)):
                    torch.testing.assert_close(canvas[:, slot], torch.full((24, 2, 2), float(value)))
                self.assertEqual(torch.count_nonzero(canvas[:, 5:]).item(), 0)

    def test_pass_1_size_follows_the_previous_clips_shape(self):
        for height, width, expected in ((1088, 1920, (1344, 768)), (1080, 1440, (1344, 768)),
                                        (1920, 1088, (768, 1344)), (1440, 1080, (768, 1344)),
                                        (1088, 1088, (768, 768))):
            with self.subTest(height=height, width=width):
                self.assertEqual(motion_context_node._pass_1_size(height, width), expected)

    def test_reencoded_tail_resizes_to_the_pass_1_size_and_encodes_the_window(self):
        upscaled = []

        def common_upscale(images, width, height, method, crop):
            # ComfyUI's contract: an NCHW batch in, an NCHW batch out.
            upscaled.append((tuple(images.shape), width, height, method, crop))
            return torch.zeros((images.shape[0], 3, height, width))

        class FakeVae:
            seen = None

            def encode(self, images):
                self.seen = images
                return torch.full((1, 24, 12, images.shape[1] // 16, images.shape[2] // 16), 0.25)

        vae = FakeVae()
        video = pathlib.Path("/out/prev.mp4")
        for height, width, size in ((1088, 1920, (1344, 768)), (1920, 1088, (768, 1344)), (1088, 1088, (768, 768))):
            with self.subTest(width=width, height=height), \
                    patch.object(motion_context_node, "_read_tail_frames",
                                 return_value=torch.zeros((39, height, width, 3))) as read, \
                    patch.object(motion_context_node.comfy.utils, "common_upscale", common_upscale, create=True), \
                    patch.object(motion_context_node, "_load_vae", return_value=vae):
                latent = motion_context_node._reencoded_tail(video, 39)
            read.assert_called_once_with(video, 39)
            self.assertEqual(upscaled[-1], ((39, 3, height, width), size[0], size[1], "lanczos", "disabled"))
            self.assertEqual(tuple(vae.seen.shape), (39, size[1], size[0], 3))
            self.assertEqual((tuple(latent.shape), latent.dtype), ((24, 12, size[1] // 16, size[0] // 16), torch.float32))

    def test_a_video_already_at_the_pass_1_size_is_not_resampled(self):
        with patch.object(motion_context_node, "_read_tail_frames", return_value=torch.zeros((39, 768, 1344, 3))), \
                patch.object(motion_context_node.comfy.utils, "common_upscale", create=True) as upscale, \
                patch.object(motion_context_node, "_load_vae") as load:
            load.return_value.encode.return_value = torch.zeros((1, 24, 12, 48, 84))
            motion_context_node._reencoded_tail(pathlib.Path("/out/prev.mp4"), 39)
        upscale.assert_not_called()

    def test_read_tail_frames_returns_the_last_frames(self):
        with tempfile.TemporaryDirectory() as folder:
            video = pathlib.Path(folder) / "prev.mp4"
            _write_gray_video(video, 50)
            frames = motion_context_node._read_tail_frames(video, 39)
            self.assertEqual(tuple(frames.shape), (39, 96, 64, 3))
            for k in range(39):  # delivered frames 11..49, each uniformly (i * 5) / 255
                self.assertAlmostEqual(frames[k].mean().item(), ((11 + k) * 5) / 255, delta=3 / 255)

    def test_a_failing_seek_falls_through_to_reading_the_whole_file(self):
        # A container that cannot be seeked is still readable from the start; only when every way of
        # reading it fails does the node give up.
        frames = bytes(64 * 96 * 3 * 39)
        attempts = []

        def fake_run(cmd, **_kwargs):
            if cmd[0] == "ffmpeg":
                attempts.append([a for a in cmd if a in ("-ss", "-sseof")])
            if cmd[0] == "ffprobe":
                return subprocess.CompletedProcess(cmd, 0, json.dumps(
                    {"streams": [{"width": 64, "height": 96, "nb_frames": 50, "avg_frame_rate": "24/1"}]}), "")
            if "-ss" not in cmd and "-sseof" not in cmd:
                return subprocess.CompletedProcess(cmd, 0, frames, b"")   # the whole-file read
            return subprocess.CompletedProcess(cmd, 1, b"", b"could not seek")

        with patch.object(motion_context_node.subprocess, "run", side_effect=fake_run):
            out = motion_context_node._read_tail_frames(pathlib.Path("/out/prev.mp4"), 39)
        self.assertEqual(tuple(out.shape), (39, 96, 64, 3))
        self.assertEqual(attempts, [["-ss"], ["-sseof"], []])

        def always_failing(cmd, **_kwargs):
            if cmd[0] == "ffprobe":
                return subprocess.CompletedProcess(cmd, 0, json.dumps({"streams": [{"width": 64, "height": 96}]}), "")
            return subprocess.CompletedProcess(cmd, 1, b"", b"broken container")

        with patch.object(motion_context_node.subprocess, "run", side_effect=always_failing), \
                self.assertRaisesRegex(RuntimeError, "broken container"):
            motion_context_node._read_tail_frames(pathlib.Path("/out/prev.mp4"), 39)

    def test_a_clip_read_short_stays_too_short_even_if_a_later_read_fails(self):
        def run(cmd, **_kwargs):
            if cmd[0] == "ffprobe":
                return subprocess.CompletedProcess(cmd, 0, json.dumps({"streams": [{"width": 64, "height": 96}]}), "")
            if "-sseof" in cmd:
                return subprocess.CompletedProcess(cmd, 0, bytes(64 * 96 * 3 * 5), b"")   # five frames, read fine
            return subprocess.CompletedProcess(cmd, 1, b"", b"broken container")

        with patch.object(motion_context_node.subprocess, "run", side_effect=run), \
                self.assertRaisesRegex(ValueError, "has only 5 frames"):
            motion_context_node._read_tail_frames(pathlib.Path("/out/prev.mp4"), 39)

    def test_read_tail_frames_needs_a_video_long_enough(self):
        with tempfile.TemporaryDirectory() as folder:
            video = pathlib.Path(folder) / "short.mp4"
            _write_gray_video(video, 20)
            with self.assertRaisesRegex(ValueError, "20 frames"):
                motion_context_node._read_tail_frames(video, 39)


if __name__ == "__main__":
    unittest.main()
