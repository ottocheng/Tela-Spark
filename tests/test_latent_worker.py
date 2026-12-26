import pathlib
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import latent_worker


class TelaLatentTest(unittest.TestCase):
    def test_73_frames_match_comfy_h3_video_latent(self):
        self.assertEqual(latent_worker.video_shape(480, 864, 73, 24 * 22 * 54 * 30), (24, 22, 54, 30))

    def test_inconsistent_dll_output_is_rejected(self):
        with self.assertRaisesRegex(RuntimeError, "latent"):
            latent_worker.video_shape(480, 864, 73, 24 * 17 * 54 * 30)

    def test_generation_options_sends_knots_without_steps(self):
        # Every job goes through generation_options(). knots= must be sent without steps=, or
        # h3 drops both and falls back to its 6-step default.
        job = dict(checkpoint="E:/ref.safetensors", text_encoder="E:/encoder.safetensors",
                   video_vae="F:/video.safetensors", audio_vae="F:/audio.safetensors",
                   tokenizer="F:/assets/tokenizer", vram_budget="12gb",
                   sampler="euler", knots="1,0.972973,0.923077,0.8,0", loras=[])
        options = latent_worker.generation_options(job)
        self.assertIn("sampler=euler", options)
        self.assertIn("knots=1,0.972973,0.923077,0.8,0", options)
        self.assertFalse([o for o in options if o.startswith("steps=")],
                         "steps= must not accompany knots=")

    def test_generation_accepts_zero_or_ordered_weighted_loras(self):
        job = dict(checkpoint="E:/h3.safetensors", text_encoder="E:/encoder.safetensors",
                   video_vae="F:/video.safetensors", audio_vae="F:/audio.safetensors",
                   tokenizer="F:/assets/tokenizer", vram_budget="12gb", sampler="euler", knots="1,0")
        self.assertEqual(latent_worker.generation_options(dict(job, loras=[]))[-1], "lora=none")
        specs = ["F:/identity.safetensors:0.4:branch", "F:/style.safetensors:0.7:fold"]
        options = latent_worker.generation_options(dict(job, loras=specs))
        self.assertEqual(options[-3:], ["lora=none", *(f"lora={spec}" for spec in specs)])

    def test_generation_preserves_forced_audio_and_video_shift(self):
        job = dict(checkpoint="E:/h3.safetensors", text_encoder="E:/encoder.safetensors",
                   video_vae="F:/video.safetensors", audio_vae="F:/audio.safetensors",
                   tokenizer="F:/assets/tokenizer", vram_budget="12gb", sampler="euler", knots="1,0",
                   loras=[], shift="6/3", audio_mode="forced")
        self.assertIn("shift=6/3", latent_worker.generation_options(job))
        self.assertIn("audio=forced", latent_worker.generation_options(job))

    def test_spark_options_carry_no_tau(self):
        # Tela parses spark-tau and never reads it, so the worker must not send it. A job written by
        # an older workflow may still carry the key.
        job = dict(checkpoint="E:/h3.safetensors", text_encoder="E:/encoder.safetensors",
                   video_vae="F:/video.safetensors", audio_vae="F:/audio.safetensors",
                   tokenizer="F:/assets/tokenizer", vram_budget="auto", sampler="euler",
                   knots="1,0", loras=[], spark_tau=1.3)
        options = latent_worker.generation_options(job)
        self.assertIn("spark=on", options)
        self.assertIn("spark-topk=0.2", options)
        self.assertFalse([option for option in options if option.startswith("spark-tau=")])

    def test_passthrough_table_matches_the_backend_engine_options(self):
        from _comfy_stubs import load_plugin_module

        backend = load_plugin_module("backend")
        expected = {socket: key for socket, key, *_ in backend.ENGINE_PASSTHROUGH}
        self.assertEqual(latent_worker.PASSTHROUGH_KEYS, expected)

    def test_upscaling_options_are_emitted_only_for_a_two_pass_job(self):
        job = dict(checkpoint="E:/h3.safetensors", text_encoder="E:/encoder.safetensors",
                   video_vae="F:/video.safetensors", audio_vae="F:/audio.safetensors",
                   tokenizer="F:/assets/tokenizer", vram_budget="12gb", sampler="euler", knots="1,0",
                   loras=["F:/p.safetensors:0.4:branch"])
        self.assertFalse([o for o in latent_worker.generation_options(job) if o.startswith("upscaling-")],
                         "a one-pass job sends no upscaling option")
        upscaling = dict(width=1920, height=1088, knots="0.92307692,0.8,0", cfg=1.0, shift=12.0,
                         loras=["F:/p.safetensors:0.8:branch"])
        options = latent_worker.generation_options(dict(job, upscaling=upscaling))
        for option in ("upscaling-size=1920x1088", "upscaling-knots=0.92307692,0.8,0", "upscaling-cfg=1",
                       "upscaling-lora=none", "upscaling-lora=F:/p.safetensors:0.8:branch"):
            self.assertIn(option, options)
        self.assertFalse([o for o in options if o.startswith("upscaling-shift=")],
                         "upscaling-knots already folds the second pass's shift into the sigmas")
        # The pass-1 LoRAs stay on the option list; upscaling-lora=none sits right before the pass-2 entries.
        self.assertEqual(options[options.index("lora=none"):],
                         ["lora=none", "lora=F:/p.safetensors:0.4:branch", "upscaling-size=1920x1088",
                          "upscaling-knots=0.92307692,0.8,0", "upscaling-cfg=1",
                          "upscaling-lora=none", "upscaling-lora=F:/p.safetensors:0.8:branch"])
        # No upscaling stack connected: pass 2 inherits pass 1's LoRAs and nothing is sent.
        inherited = latent_worker.generation_options(dict(job, upscaling=dict(upscaling, loras=None)))
        self.assertFalse([o for o in inherited if o.startswith("upscaling-lora")])
        self.assertEqual([o for o in options if not o.startswith("upscaling-lora")],
                         [o for o in inherited if not o.startswith("upscaling-lora")])

    def test_two_pass_job_asks_the_engine_for_the_first_pass_latent(self):
        # Pass 1's latent is the one the next clip in a chain pins: it sits on the grid pass 1 samples, and a
        # latent cannot be resized. The job names the file; the engine writes it there.
        job = dict(checkpoint="E:/h3.safetensors", text_encoder="E:/encoder.safetensors",
                   video_vae="F:/video.safetensors", audio_vae="F:/audio.safetensors",
                   tokenizer="F:/assets/tokenizer", vram_budget="12gb", sampler="euler", knots="1,0", loras=[],
                   upscaling=dict(width=1920, height=1088, knots="0.92307692,0.8,0", cfg=1.0, shift=12.0,
                                  loras=None),
                   pass1_latent_out="D:/tela/pass1.safetensors")
        self.assertIn("pass1-latent-out=D:/tela/pass1.safetensors", latent_worker.generation_options(job))
        self.assertFalse([o for o in latent_worker.generation_options(dict(job, upscaling=None))
                          if o.startswith("pass1-")], "a one-pass job has no first pass to save")
        self.assertFalse([o for o in latent_worker.generation_options(dict(job, pass1_latent_out=None))
                          if o.startswith("pass1-")], "no file named, nothing requested")

    def test_render_returns_the_first_pass_latent_the_engine_wrote(self):
        import ctypes as c
        import json
        import struct
        import types
        from unittest.mock import patch

        import numpy as np

        frames = 39
        rows = ((frames - 5) // 17) * 5 + 2
        final = np.zeros((24, rows, 16, 24), dtype=np.float32)
        first = np.full((24, rows, 8, 12), 5, dtype=np.float32)

        def write_latent(path, array):
            header = json.dumps({"latent": {"dtype": "F32", "shape": list(array.shape),
                                            "data_offsets": [0, 4 * array.size]}})
            header += " " * (-len(header) % 8)
            path.write_bytes(struct.pack("<Q", len(header)) + header.encode("utf-8") + array.tobytes())

        for engine_wrote_it in (True, False):
            with self.subTest(engine_wrote_it=engine_wrote_it), tempfile.TemporaryDirectory() as directory:
                library = types.SimpleNamespace()
                library.h3_abi_version = lambda: 5
                library.h3_picture_bytes = lambda: c.sizeof(latent_worker.Picture)
                library.h3_inputs_bytes = lambda: c.sizeof(latent_worker.InputsAbi5)
                library.h3_outputs_bytes = lambda: c.sizeof(latent_worker.Outputs)
                library.h3_open = lambda _options, _count: 1
                library.h3_error = lambda _engine: b""
                library.h3_close = lambda _engine: None
                library.h3_set_progress = lambda _engine, _callback, _context: None
                pass1_path = pathlib.Path(directory) / "pass1.safetensors"

                def h3_render(_engine, _inputs, outputs):
                    result = outputs._obj
                    result.width, result.height, result.frame_count = 384, 256, frames
                    result.latent = final.ctypes.data_as(latent_worker.PCM)
                    result.latent_floats = final.size
                    result.frames = c.cast(c.c_void_p(1), latent_worker.RGB)
                    result.audio = None
                    result.audio_samples = 0
                    if engine_wrote_it:
                        write_latent(pass1_path, first)
                    return 0

                library.h3_render = h3_render
                job = dict(
                    library=str(pathlib.Path(directory) / "libh3.so"), tokenizer="tokenizer",
                    checkpoint="ckpt", text_encoder="encoder", video_vae="video", audio_vae="audio",
                    vram_budget="auto", sampler="euler", knots="1,0", loras=[],
                    prompt="prompt", width=192, height=128, frames=frames, seed=1,
                    references=[], audio_mode="none", preview=False,
                    upscaling=dict(width=384, height=256, knots="0.9,0", cfg=1.0, shift=12.0, loras=None),
                    pass1_latent_out=str(pass1_path),
                )
                output = pathlib.Path(directory) / "result.npz"
                with patch.object(latent_worker.c, "CDLL", return_value=library):
                    if not engine_wrote_it:
                        with self.assertRaisesRegex(RuntimeError, "first-pass latent"):
                            latent_worker.render(job, str(output))
                        continue
                    latent_worker.render(job, str(output))
                with np.load(output, allow_pickle=False) as data:
                    self.assertEqual(tuple(data["latent_pass1"].shape), (24, rows, 8, 12))
                    self.assertEqual(int(data["latent_pass1"][0, 0, 0, 0]), 5)

    def test_progress_numbers_the_pass_for_the_comfy_log(self):
        # The engine emits SAMPLE_START once per pass; the second one begins the upscaling pass.
        progress = latent_worker.RenderProgress(4, pathlib.Path("no-such.log"))
        self.assertEqual(progress.update(2, 0, 4, 0, 50), (1, 42))
        self.assertEqual(progress.pass_no, 1)
        self.assertEqual(progress.update(4, 3, 4, 50, 50), (41, 42))
        self.assertEqual(progress.pass_no, 1)
        self.assertEqual(progress.update(2, 0, 2, 0, 50), (1, 22))
        self.assertEqual(progress.pass_no, 2)
        self.assertEqual(progress.update(4, 1, 2, 50, 50), (21, 22))
        self.assertEqual(progress.pass_no, 2)

    def test_progress_file_tells_comfyui_which_pass_is_running(self):
        import inspect

        # ComfyUI polls the progress file; a SAMPLE_START payload can be overwritten before it is
        # read, so the pass number travels with every payload rather than being inferred there.
        self.assertIn('"pass": progress.pass_no', inspect.getsource(latent_worker.render))

    def test_progress_units_monotonically_advance_across_stages(self):
        enc = latent_worker.progress_units(0, 0, 6, 0, 50, 6)
        mid = latent_worker.progress_units(3, 2, 6, 25, 50, 6)
        step_done = latent_worker.progress_units(4, 2, 6, 50, 50, 6)
        done = latent_worker.progress_units(7, 6, 6, 50, 50, 6)
        self.assertEqual(enc[1], done[1])
        self.assertLess(enc[0], mid[0])
        self.assertLess(mid[0], step_done[0])
        self.assertEqual(done[0], done[1])

    def test_tileshare_is_opt_in_for_native_video_decode(self):
        job = dict(checkpoint="E:/h3.safetensors", text_encoder="E:/encoder.safetensors",
                   video_vae="F:/video.safetensors", audio_vae="F:/audio.safetensors",
                   tokenizer="F:/assets/tokenizer", vram_budget="auto", sampler="euler",
                   knots="1,0", loras=[])
        option = "quant=vae-video-dec=int8:tile"
        default = latent_worker.generation_options(job)
        self.assertNotIn(option, default)
        self.assertEqual(latent_worker.generation_options(dict(job, vae_tileshare=False)), default)
        enabled = latent_worker.generation_options(dict(job, vae_tileshare=True))
        self.assertEqual(enabled.count(option), 1)
        self.assertEqual([argument for argument in enabled if argument != option], default)


    def test_force_single_pass_covers_the_entire_clip_at_the_same_budget(self):
        job = dict(checkpoint="h3", text_encoder="text", video_vae="video", audio_vae="audio",
                   tokenizer="tokenizer", frames=243, vram_budget="6gb", sampler="lcm", knots="1,0", loras=[])
        default = latent_worker.generation_options(job)
        enabled = latent_worker.generation_options(dict(job, force_single_pass=True))
        self.assertIn("vram-budget=6gb", enabled)
        self.assertIn("window-frames=243", enabled)
        self.assertEqual([item for item in enabled if item != "window-frames=243"], default)

    def test_silent_audio_fallback_matches_comfy_duration(self):
        import ctypes as c
        import types
        from unittest.mock import patch

        import numpy as np

        for frames, expected_steps in ((73, 122), (124, 207)):
            with self.subTest(frames=frames), tempfile.TemporaryDirectory() as directory:
                latent_floats = 24 * (((frames - 5) // 17) * 5 + 2) * 2 * 2
                samples = np.zeros(latent_floats, dtype=np.float32)
                library = types.SimpleNamespace()
                library.h3_abi_version = lambda: 5
                library.h3_picture_bytes = lambda: c.sizeof(latent_worker.Picture)
                library.h3_inputs_bytes = lambda: c.sizeof(latent_worker.InputsAbi5)
                library.h3_outputs_bytes = lambda: c.sizeof(latent_worker.Outputs)
                library.h3_open = lambda _options, _count: 1
                library.h3_error = lambda _engine: b""
                library.h3_close = lambda _engine: None
                library.h3_set_progress = lambda _engine, _callback, _context: None

                def h3_render(_engine, _inputs, outputs):
                    result = outputs._obj
                    result.width, result.height, result.frame_count = 32, 32, frames
                    result.latent = samples.ctypes.data_as(latent_worker.PCM)
                    result.latent_floats = samples.size
                    result.frames = c.cast(c.c_void_p(1), latent_worker.RGB)
                    result.audio = None
                    result.audio_samples = 0
                    return 0

                library.h3_render = h3_render
                job = dict(
                    library=str(pathlib.Path(directory) / "libh3.so"), tokenizer="tokenizer",
                    checkpoint="ckpt", text_encoder="encoder", video_vae="video", audio_vae="audio",
                    vram_budget="auto", sampler="euler", knots="1,0", loras=[],
                    prompt="prompt", width=32, height=32, frames=frames, seed=1,
                    references=[], audio_mode="none", preview=False,
                )
                output = pathlib.Path(directory) / "result.npz"
                with patch.object(latent_worker.c, "CDLL", return_value=library):
                    latent_worker.render(job, str(output))
                with np.load(output, allow_pickle=False) as data:
                    self.assertEqual(data["audio"].shape, (expected_steps * 800, 2))

    def test_pin_progress_ignores_local_blocks_and_keeps_global_total_until_end(self):
        with tempfile.TemporaryDirectory() as directory:
            log = pathlib.Path(directory) / "tela.log"
            log.write_text("context_window mode=auto windows=5 rope=local blend=pin\n", encoding="utf-8")
            progress = latent_worker.RenderProgress(6, log)
            self.assertEqual(progress.update(2, 0, 6, 0, 50), (1, 302))
            self.assertIsNone(progress.update(3, 0, 6, 25, 50))
            self.assertEqual(progress.update(4, 0, 30, 0, 50), (11, 302))
            self.assertEqual(progress.update(4, 5, 30, 0, 50), (61, 302))
            self.assertIsNone(progress.update(3, 0, 6, 5, 50))
            self.assertEqual(progress.update(4, 6, 30, 0, 50), (71, 302))
            self.assertEqual(progress.update(5, 0, 6, 0, 50), (301, 302))
            self.assertEqual(progress.update(7, 0, 6, 0, 50), (302, 302))

    def test_average_uses_global_step_completions_and_single_pass_keeps_block_progress(self):
        with tempfile.TemporaryDirectory() as directory:
            log = pathlib.Path(directory) / "tela.log"
            single = latent_worker.RenderProgress(6, log)
            single.update(2, 0, 6, 0, 50)
            self.assertEqual(single.update(3, 0, 6, 25, 50), (6, 62))
            log.write_text("context_window mode=auto windows=5 rope=local blend=average\n", encoding="utf-8")
            average = latent_worker.RenderProgress(6, log)
            self.assertEqual(average.update(2, 0, 6, 0, 50), (1, 62))
            self.assertIsNone(average.update(3, 0, 6, 25, 50))
            self.assertEqual(average.update(4, 0, 6, 0, 50), (11, 62))


if __name__ == "__main__":
    unittest.main()
