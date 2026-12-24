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
        # pika_6 is gone, so every job goes through generation_options(). knots= must be sent
        # without steps= or h3 drops both and falls back to its 6-step default.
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
