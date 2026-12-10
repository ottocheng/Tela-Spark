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


class SamplerAudioTest(unittest.TestCase):
    def test_keep_audio_selects_forced_and_takes_priority(self):
        keep_audio, reference_audio = object(), object()
        self.assertEqual(backend.sampler_generation_audio(keep_audio, reference_audio), ("forced", keep_audio))

    def test_reference_audio_alone_remains_a_generation_reference(self):
        reference_audio = object()
        self.assertEqual(backend.sampler_generation_audio(None, reference_audio), ("generate", reference_audio))
        self.assertEqual(backend.sampler_generation_audio(None, None), ("generate", None))


class RenderCommandTest(unittest.TestCase):
    def command(self, **changes):
        parameters = dict(
            executable=pathlib.Path("/opt/runtime with spaces/bin/tela"),
            weights=backend.Weights(
                checkpoint=pathlib.Path("E:/H3/fl2va.safetensors"),
                text_encoder=pathlib.Path("E:/H3/encoder.safetensors"),
                video_vae=pathlib.Path("F:/H3/video.safetensors"),
                audio_vae=pathlib.Path("F:/H3/audio.safetensors"),
                lora=pathlib.Path("F:/H3/turbo.safetensors"),
            ),
            prompt_file=pathlib.Path("F:/Some Job/prompt.txt"),
            output=pathlib.Path("F:/Some Job/take.mp4"),
            mode="FL2VA", width=512, height=320, frames=73, steps=8, seed=42,
            sampler="euler", shift="6/3", lora_strength=1.0, audio="generate",
            vram_budget="12gb", reference_image=pathlib.Path("F:/Some Job/first.png"),
            last_frame=pathlib.Path("F:/Some Job/last.png"),
        )
        parameters.update(changes)
        return backend.render_command(**parameters)

    def test_fl2va_preserves_absolute_paths_without_a_shell(self):
        command = self.command()
        self.assertEqual(command[:2], [str(pathlib.Path("/opt/runtime with spaces/bin/tela")), "render"])
        for flag, path in [("--checkpoint", "E:/H3/fl2va.safetensors"),
                           ("--text-encoder", "E:/H3/encoder.safetensors"),
                           ("--video-vae", "F:/H3/video.safetensors"),
                           ("--video-vae-decode", "F:/H3/video.safetensors"),
                           ("--audio-vae", "F:/H3/audio.safetensors"),
                           ("--first-frame", "F:/Some Job/first.png"),
                           ("--last-frame", "F:/Some Job/last.png")]:
            self.assertEqual(command[command.index(flag) + 1], str(pathlib.Path(path)))
        self.assertNotIn("--ref", command)
        self.assertIn("@" + str(pathlib.Path("F:/Some Job/prompt.txt")), command)
        self.assertIn(str(pathlib.Path("F:/H3/turbo.safetensors")) + ":1:branch", command)

    def test_ref2va_passes_reference_image_and_rejects_last_frame(self):
        command = self.command(mode="Ref2VA", last_frame=None)
        self.assertEqual(command[command.index("--ref") + 1], str(pathlib.Path("F:/Some Job/first.png")))
        self.assertNotIn("--first-frame", command)
        with self.assertRaisesRegex(ValueError, "last frame"):
            self.command(mode="Ref2VA")

    def test_ref2va_passes_ordered_images_one_video_and_one_audio(self):
        picture = pathlib.Path("F:/Some Job/second.png")
        video = pathlib.Path("F:/Some Job/guide.mp4")
        audio = pathlib.Path("F:/Some Job/voice.wav")
        command = self.command(mode="Ref2VA", last_frame=None, reference_images=(picture,),
                               reference_video=video, reference_audio=audio)
        refs = [command[index + 1] for index, flag in enumerate(command) if flag == "--ref"]
        self.assertEqual(refs, [str(pathlib.Path("F:/Some Job/first.png")), str(picture), str(audio)])
        self.assertEqual(command[command.index("--guide") + 1], str(video))
        self.assertEqual(command[command.index("--audio") + 1], "generate")

    def test_lora_stack_keeps_order_and_per_item_mode(self):
        second = pathlib.Path("F:/Some Job/style.safetensors")
        third = pathlib.Path("F:/Some Job/identity.safetensors")
        command = self.command(extra_loras=(backend.LoRA(second, 0.5, "fold"), backend.LoRA(third, 0.7)))
        loras = [command[index + 1] for index, flag in enumerate(command) if flag == "--lora"]
        self.assertEqual(loras, ["none", str(pathlib.Path("F:/H3/turbo.safetensors")) + ":1:branch",
                                 str(second) + ":0.5:fold", str(third) + ":0.7:branch"])

    def test_fl2va_rejects_ref2va_fields(self):
        with self.assertRaisesRegex(ValueError, "Ref2VA"):
            self.command(reference_video=pathlib.Path("F:/Some Job/guide.mp4"))

    def test_ref2va_allows_six_images_but_rejects_the_seventh(self):
        # Six sockets, following the layout Otto asked for. ComfyUI's own node offers up to nine.
        pictures = tuple(pathlib.Path(f"F:/ref-{index}.png") for index in range(6))
        command = self.command(mode="Ref2VA", last_frame=None, reference_image=None, reference_images=pictures)
        self.assertEqual(command.count("--ref"), 6)
        with self.assertRaisesRegex(ValueError, "at most 6 reference pictures"):
            self.command(mode="Ref2VA", last_frame=None, reference_images=pictures)

    def test_ref2va_rejects_audio_without_a_visual_reference(self):
        with self.assertRaisesRegex(ValueError, "picture or guide video"):
            self.command(mode="Ref2VA", last_frame=None, reference_image=None,
                         reference_audio=pathlib.Path("F:/voice.wav"))

    def test_invalid_frame_count_or_dimensions_fail_before_launch(self):
        with self.assertRaisesRegex(ValueError, "17"):
            self.command(frames=72)
        with self.assertRaisesRegex(ValueError, "32"):
            self.command(width=513)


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
