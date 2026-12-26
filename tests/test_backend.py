import os
import pathlib
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from _comfy_stubs import load_plugin_module

backend = load_plugin_module("backend")


class ReferenceFrameRateTest(unittest.TestCase):
    def test_30_fps_guide_becomes_24_fps_without_speed_change(self):
        indices = backend.reference_frame_indices(30, 30.0)
        self.assertEqual(len(indices), 24)
        self.assertEqual(indices[:6], [0, 1, 2, 3, 5, 6])
        self.assertEqual(indices[-1], 28)

    def test_low_fps_guide_repeats_frames(self):
        self.assertEqual(backend.reference_frame_indices(2, 12.0), [0, 0, 1, 1])

    def test_guide_requires_at_least_five_resampled_frames(self):
        with self.assertRaisesRegex(ValueError, "5"):
            backend.validate_guide_frames(1)
        backend.validate_guide_frames(5)


class TempDirectoryTest(unittest.TestCase):
    def test_missing_comfy_temp_directory_is_created(self):
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory) / "ComfyUI" / "temp"
            self.assertEqual(backend.ensure_temp_root(root), root)
            with tempfile.TemporaryDirectory(prefix="tela-spark-input-", dir=root) as work:
                self.assertEqual(pathlib.Path(work).parent, root)
            self.assertEqual(backend.ensure_temp_root(root), root)


class TelaSummaryTest(unittest.TestCase):
    def test_window_plan_prompt_and_warning_survive_long_worker_logs(self):
        with tempfile.TemporaryDirectory() as directory:
            log = pathlib.Path(directory) / "tela.log"
            log.write_text(
                "render_settings sampling=auto frames=243 budget=6gb\n"
                "context_window mode=auto W=22 (73f) windows=5 rope=local blend=pin\n"
                "tela: context windowing enabled (single-pass estimate exceeds budget)\n"
                "context_window_prompts windows=5 ms=130.0\n"
                + "unrelated diagnostic line\n" * 1000
                + "window_step window=5/5 step=6/6\nrender · render · 10.1 s\n",
                encoding="utf-8",
            )
            with self.assertLogs(backend.logger, level="DEBUG") as records:
                backend._emit_tela_summary(log)
            content = "\n".join(records.output)
            for line in ("render_settings", "context_window mode", "context_window_prompts", "window_step", "render ·"):
                self.assertIn(line, content)
            self.assertIn("WARNING", next(line for line in records.output if "context windowing enabled" in line))
            self.assertNotIn("unrelated diagnostic", content)


class TelaCalibrateSilenceTest(unittest.TestCase):
    """CALIBRATE (stage 8) fires per block while the weights load — no step, no new information.

    Pass 1 never shows it because its callback is registered after h3_open; the request path
    registers at open, so pass 2 logged nine identical "calibrate" lines.
    """

    def test_stage_8_logs_nothing(self):
        with self.assertNoLogs(backend.logger, level="DEBUG"):
            backend._log_stage(8, 0, 2, 5, 50, pass_label="[Pass 2 - for 2K]")


class TelaPassLabelTest(unittest.TestCase):
    """A two-pass render's log must say which pass a line belongs to.

    Before this, pass 1's progress lines and pass 2's summary were indistinguishable — and pass 2
    emits nothing at all until its subprocess exits, because the refine path runs the request-file
    CLI and never gets progress events.
    """

    def test_emit_tela_summary_tags_the_pass(self):
        with tempfile.TemporaryDirectory() as directory:
            log = pathlib.Path(directory) / "refined.log"
            log.write_text("render · render · 10.1 s at 1.99 MP\n[tela:perf] total=356.5s\n",
                           encoding="utf-8")
            with self.assertLogs(backend.logger, level="INFO") as records:
                backend._emit_tela_summary(log, pass_label="[Pass 2 - for 2K]")
            content = "\n".join(records.output)
            self.assertIn("[Pass 2 - for 2K] render ·", content)
            self.assertIn("[Pass 2 - for 2K] [tela:perf]", content)

    def test_stage_lines_carry_the_label(self):
        with self.assertLogs(backend.logger, level="INFO") as records:
            backend._log_stage(3, 0, 4, 50, 50, pass_label="[Pass 1]")
        self.assertIn("[Pass 1] sampling step 1/4 · block 50/50", "\n".join(records.output))

    def test_no_label_means_the_old_format(self):
        with self.assertLogs(backend.logger, level="INFO") as records:
            backend._log_stage(5, None, None, None, None)
        self.assertRegex("\n".join(records.output), r"\[Tela-Spark\] decode start")

    def test_a_label_pair_follows_the_pass_the_worker_reports(self):
        """Both passes of a refining job share one worker process, so one string cannot name the
        pass. The worker numbers the pass in the progress file and each line takes its label from
        that number."""
        import json

        with tempfile.TemporaryDirectory() as directory:
            progress = pathlib.Path(directory) / "progress.json"
            events = (
                {"stage": 0, "step": 0, "steps": 4, "block": 0, "blocks": 50, "pass": 1},
                {"stage": 4, "step": 3, "steps": 4, "block": 50, "blocks": 50, "pass": 1},
                {"stage": 2, "step": 0, "steps": 2, "block": 0, "blocks": 50, "pass": 2},
                {"stage": 4, "step": 1, "steps": 2, "block": 50, "blocks": 50, "pass": 2},
                {"stage": 5, "step": 0, "steps": 2, "block": 0, "blocks": 50, "pass": 2},
            )
            with self.assertLogs(backend.logger, level="INFO") as records:
                last_stage, last_reported = None, None
                for index, event in enumerate(events):
                    progress.write_text(json.dumps(dict(event, value=index + 1, max=42)), encoding="utf-8")
                    last_reported, last_stage = backend._read_progress(
                        progress, last_reported, None, last_stage, pass_label=("[Pass 1]", "[Pass 2]"))
            content = "\n".join(records.output)
            for line in ("[Pass 1] encode start", "[Pass 1] sampling step 4/4", "[Pass 2] sample start",
                         "[Pass 2] sampling step 2/2", "[Pass 2] decode start"):
                self.assertIn(f"[Tela-Spark] {line}", content)
            self.assertEqual(len(records.output), len(events))

    def test_a_progress_file_without_a_pass_number_is_pass_one(self):
        import json

        with tempfile.TemporaryDirectory() as directory:
            progress = pathlib.Path(directory) / "progress.json"
            progress.write_text(json.dumps({"value": 11, "max": 42, "stage": 3, "step": 0, "steps": 4, "block": 50, "blocks": 50}),
                                encoding="utf-8")
            with self.assertLogs(backend.logger, level="INFO") as records:
                backend._read_progress(progress, None, None, None, pass_label=("[Pass 1]", "[Pass 2]"))
        self.assertIn("[Tela-Spark] [Pass 1] sampling step 1/4", "\n".join(records.output))

    def test_summary_lines_carry_no_pass_flag_for_a_label_pair(self):
        # stages, render and perf each describe the whole render, both passes included.
        with tempfile.TemporaryDirectory() as directory:
            log = pathlib.Path(directory) / "tela.log"
            log.write_text("stages prompt_ms=10.0 sample_ms=50.0\nrender · 16:9\n", encoding="utf-8")
            with self.assertLogs(backend.logger, level="INFO") as records:
                backend._emit_tela_summary(log, pass_label=("[Pass 1]", "[Pass 2]"))
        self.assertEqual([line.split("[Tela-Spark] ", 1)[1] for line in records.output],
                         ["stages prompt_ms=10.0 sample_ms=50.0", "render · 16:9"])


class RuntimeProbeTest(unittest.TestCase):
    def test_linux_probe_prioritizes_tela_libraries_for_child_only(self):
        with tempfile.TemporaryDirectory() as folder:
            root = pathlib.Path(folder)
            library = root / "lib" / "libh3.so"
            library.parent.mkdir()
            library.touch()
            executable = root / "bin" / "tela"
            inherited = "/opt/conda/lib"
            with (
                patch.object(sys, "platform", "linux"),
                patch.dict(os.environ, {"LD_LIBRARY_PATH": inherited}),
                patch.object(backend.subprocess, "run", return_value=Mock(
                    stdout='{"abi_version":2,"gpu":{"ok":true}}'
                )) as run,
            ):
                backend.probe_tela_runtime(executable)
                loader_path = run.call_args.kwargs["env"]["LD_LIBRARY_PATH"]
                self.assertEqual(loader_path, f"{library.parent}:{inherited}")
                self.assertEqual(os.environ["LD_LIBRARY_PATH"], inherited)

    @patch.object(backend.subprocess, "run")
    def test_accepts_cuda_and_abi_when_cli_model_scan_fails(self, run):
        run.return_value = Mock(returncode=1, stdout='{"ok":false,"abi_version":2,"gpu":{"ok":true,"name":"Test GPU"}}')
        self.assertEqual(backend.probe_tela_runtime(pathlib.Path("tela"))["name"], "Test GPU")

    @patch.object(backend.subprocess, "run")
    def test_rejects_unavailable_cuda(self, run):
        run.return_value = Mock(returncode=1, stdout='{"ok":false,"abi_version":2,"gpu":{"ok":false}}')
        with self.assertRaisesRegex(RuntimeError, "CUDA"):
            backend.probe_tela_runtime(pathlib.Path("tela"))

    @patch.object(backend.subprocess, "run")
    def test_rejects_wrong_h3_abi(self, run):
        run.return_value = Mock(returncode=0, stdout='{"ok":true,"abi_version":1,"gpu":{"ok":true}}')
        with self.assertRaisesRegex(RuntimeError, "ABI"):
            backend.probe_tela_runtime(pathlib.Path("tela"))


class RuntimeLibraryLookupTest(unittest.TestCase):
    def test_windows_finds_h3_dll_next_to_executable_and_skips_loader_path(self):
        with tempfile.TemporaryDirectory() as folder:
            executable = pathlib.Path(folder) / "bin" / "tela.exe"
            executable.parent.mkdir(parents=True)
            library = executable.with_name("h3.dll")
            library.write_bytes(b"dll")
            with (
                patch.object(sys, "platform", "win32"),
                patch.dict(os.environ, {"LD_LIBRARY_PATH": "/opt/conda/lib"}),
            ):
                self.assertEqual(backend.find_h3_library(executable), library)
                self.assertIsNone(backend.tela_subprocess_env(executable, library=library))

    def test_macos_finds_libh3_dylib_in_the_runtime_lib_directory(self):
        with tempfile.TemporaryDirectory() as folder:
            root = pathlib.Path(folder)
            executable = root / "bin" / "tela"
            library = root / "lib" / "libh3.dylib"
            library.parent.mkdir(parents=True)
            library.write_bytes(b"dylib")
            with patch.object(sys, "platform", "darwin"):
                self.assertEqual(backend.find_h3_library(executable), library)


class SamplerAudioTest(unittest.TestCase):
    def test_keep_audio_selects_forced_and_takes_priority(self):
        keep_audio, reference_audio = object(), object()
        self.assertEqual(backend.sampler_generation_audio(keep_audio, reference_audio), ("forced", keep_audio))

    def test_reference_audio_alone_remains_a_generation_reference(self):
        reference_audio = object()
        self.assertEqual(backend.sampler_generation_audio(None, reference_audio), ("generate", reference_audio))
        self.assertEqual(backend.sampler_generation_audio(None, None), ("generate", None))


class ReferenceInputsTest(unittest.TestCase):
    def test_fl2va_rejects_ref2va_fields(self):
        with self.assertRaisesRegex(ValueError, "Ref2VA"):
            backend.validate_reference_inputs("FL2VA", primary_picture=False, extra_picture_count=0,
                                              guide=True, audio=False)
        with self.assertRaisesRegex(ValueError, "Ref2VA"):
            backend.validate_reference_inputs("FL2VA", primary_picture=False, extra_picture_count=1,
                                              guide=False, audio=False)

    def test_ref2va_allows_six_images_but_rejects_the_seventh(self):
        # Six sockets, matching this pack's layout. ComfyUI's own node offers up to nine.
        backend.validate_reference_inputs("Ref2VA", primary_picture=True, extra_picture_count=5,
                                          guide=False, audio=False)
        with self.assertRaisesRegex(ValueError, "at most 6 reference pictures"):
            backend.validate_reference_inputs("Ref2VA", primary_picture=True, extra_picture_count=6,
                                              guide=False, audio=False)

    def test_ref2va_rejects_audio_without_a_visual_reference(self):
        with self.assertRaisesRegex(ValueError, "picture or guide video"):
            backend.validate_reference_inputs("Ref2VA", primary_picture=False, extra_picture_count=0,
                                              guide=False, audio=True)


class OutputProcessTest(unittest.TestCase):
    def test_progress_file_reports_updates_during_process_execution(self):
        seen = []
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            output = root / "result.bin"
            progress = root / "progress.json"
            script = (
                "import json, pathlib, sys, time; "
                "pathlib.Path(sys.argv[1]).write_text(json.dumps({'value': 2, 'max': 6})); "
                "time.sleep(0.35); "
                "pathlib.Path(sys.argv[2]).write_bytes(b'ok')"
            )
            backend.run_output_process(
                [sys.executable, "-c", script, str(progress), str(output)],
                output,
                lambda: None,
                "a test output",
                progress_file=progress,
                on_progress=lambda value, total: seen.append((value, total)),
            )
            self.assertIn((2, 6), seen)
            self.assertTrue(output.with_suffix(".log").is_file())

    def test_successful_process_retains_log_and_forwards_tela_summary_lines(self):
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            output = root / "result.bin"
            script = (
                "import pathlib, sys; "
                "print('dit_stream resident=22/50 streamed=28'); "
                "print('stages prompt_ms=10.0 sample_ms=50.0'); "
                "print('[tela:perf:warn] text_evictions=1'); "
                "print('unrelated verbose line'); "
                "pathlib.Path(sys.argv[1]).write_bytes(b'ok')"
            )
            with self.assertLogs(backend.logger, level="INFO") as captured:
                backend.run_output_process(
                    [sys.executable, "-c", script, str(output)],
                    output,
                    lambda: None,
                    "a test output",
                )
            self.assertTrue(output.with_suffix(".log").is_file())
            joined = "\n".join(captured.output)
            self.assertIn("dit_stream resident=22/50", joined)
            # text_evictions is expected low-memory behaviour, so it is INFO, not WARNING.
            self.assertIn(f"INFO:{backend.logger.name}:[Tela-Spark] [tela:perf:warn] text_evictions=1", joined)
            self.assertNotIn(f"WARNING:{backend.logger.name}:[Tela-Spark] [tela:perf:warn] text_evictions=1", joined)
            self.assertNotIn("unrelated verbose line", joined)


if __name__ == "__main__":
    unittest.main()


class EnginePassthroughValuesTest(unittest.TestCase):
    """`preload-codecs=auto: on or off` — the node offers `auto` as a default, the engine takes
    only on/off, and nothing dropped an untouched default before it reached the worker."""

    def test_untouched_defaults_are_dropped(self):
        self.assertEqual(
            backend.engine_passthrough_values(
                {"preload_codecs": "auto", "gpu_limit": "auto", "cuda_graph": "auto"}),
            {})

    def test_a_deliberate_change_survives(self):
        self.assertEqual(backend.engine_passthrough_values({"preload_codecs": "on"}),
                         {"preload_codecs": "on"})

    def test_reference_sockets_survive_the_filter(self):
        # ref_image_N / ref_video_N arrive in the same dict but are not passthrough options.
        kept = backend.engine_passthrough_values(
            {"ref_image_0": "IM", "ref_video_3": "VID", "preload_codecs": "auto"})
        self.assertEqual(kept, {"ref_image_0": "IM", "ref_video_3": "VID"})

    def test_booleans_at_default_are_dropped(self):
        self.assertEqual(backend.engine_passthrough_values({"facefix": False, "remake": False}), {})

    def test_true_booleans_are_kept(self):
        self.assertEqual(backend.engine_passthrough_values({"facefix": True}), {"facefix": True})

    def test_empty_text_is_dropped_and_real_text_kept(self):
        self.assertEqual(backend.engine_passthrough_values({"pins": "", "prompt_neg": "   "}), {})
        self.assertEqual(backend.engine_passthrough_values({"pins": " 3,7 "}), {"pins": "3,7"})
