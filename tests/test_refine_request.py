import pathlib
import sys
import unittest

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from latent_worker import generation_options
from refine_request import (
    align_audio_latent, build_request, condition_rows, fit_audio_to_frames,
    h3_audio_steps, make_start, sampling_profile, silent_audio,
    simple_refine_sigmas, video_geometry,
)

class TelaRefineRequestTest(unittest.TestCase):
    def test_simple_3_step_schedule_uses_tail_and_ends_at_zero(self):
        sigmas = simple_refine_sigmas(3, 0.2)
        expected = torch.tensor([12*0.2/(1+11*0.2), 12*0.134/(1+11*0.134), 12*0.067/(1+11*0.067), 0])
        torch.testing.assert_close(sigmas, expected)

    def test_start_is_seeded_noise_blended_into_draft(self):
        draft = torch.ones(24, 2, 4, 6)
        other_draft = torch.zeros_like(draft)
        start, noise = make_start(draft, 0.4, 17)
        start_other, noise_other = make_start(other_draft, 0.4, 17)
        torch.testing.assert_close(start, 0.6 * draft + 0.4 * noise)
        torch.testing.assert_close(noise, noise_other)
        torch.testing.assert_close(start - start_other, 0.6 * draft)

    def test_canvas_and_duration_come_from_the_h3_latent(self):
        self.assertEqual(video_geometry(torch.empty(1, 24, 22, 54, 30)), (480, 864, 73))

    def test_sampling_profile_passes_the_sampler_through_and_honours_steps(self):
        # The schedule is whatever the sampler says, at the requested step count.
        sampler, sigmas = sampling_profile("euler", 4, 1.0)
        self.assertEqual(sampler, "euler")
        self.assertEqual(len(sigmas), 5)

        _, six = sampling_profile("lcm", 6, 1.0)
        self.assertEqual(len(six), 7)

        # A partial schedule keeps the tail strictly decreasing.
        _, partial = sampling_profile("euler", 3, 0.5)
        self.assertEqual(len(partial), 4)
        self.assertTrue(all(partial[i] > partial[i + 1] for i in range(len(partial) - 1)))

    def test_generation_options_sends_knots_without_steps(self):
        # h3's parse() zeroes opts.steps when it reads knots=, then a final
        # `if (common.steps > 0) opts.pack.knots.clear()` wipes the knots — so sending both
        # leaves the engine on its 6-step default. knots= must go alone.
        options = generation_options(dict(
            checkpoint="h3", text_encoder="text", video_vae="video", audio_vae="audio",
            tokenizer="tokenizer", vram_budget="auto", sampler="euler", loras=[],
            knots="1,0.972973,0.923077,0.8,0",
        ))
        self.assertIn("knots=1,0.972973,0.923077,0.8,0", options)
        self.assertFalse([o for o in options if o.startswith("steps=")],
                         "steps= must not accompany knots=")

    def test_condition_rows_uses_independent_noise_across_multiple_items(self):
        first = torch.zeros((2, 4))
        second = torch.zeros((2, 4))
        rows = condition_rows([first, second], lambda x: x, 4, 0.9, seed=42)
        self.assertEqual(tuple(rows.shape), (4, 4))
        self.assertFalse(torch.allclose(rows[:2], rows[2:]))

    def test_fit_audio_to_frames_trims_and_pads_to_video_duration(self):
        # ComfyUI's temporal_shape rounds frame_count / 24 * 40 (AUDIO_LATENT_FPS).
        self.assertEqual(h3_audio_steps(39), 65)
        self.assertEqual(h3_audio_steps(56), 93)
        self.assertEqual(h3_audio_steps(73), 122)
        self.assertEqual(h3_audio_steps(124), 207)

        long_clip = {"waveform": torch.ones((1, 2, 200000)), "sample_rate": 32000}
        trimmed_39 = fit_audio_to_frames(long_clip, frames=39)
        self.assertEqual(tuple(trimmed_39["waveform"].shape), (1, 2, 52000))

        # 56 frames corresponds to 93 H3 audio steps (74400 samples at 32 kHz, not 74667 -> 94 steps).
        trimmed_56 = fit_audio_to_frames(long_clip, frames=56)
        self.assertEqual(tuple(trimmed_56["waveform"].shape), (1, 2, 74400))
        self.assertEqual((trimmed_56["waveform"].shape[-1] + 799) // 800, 93)

        trimmed_73 = fit_audio_to_frames(long_clip, frames=73)
        self.assertEqual(tuple(trimmed_73["waveform"].shape), (1, 2, 97600))
        trimmed_124 = fit_audio_to_frames(long_clip, frames=124)
        self.assertEqual(tuple(trimmed_124["waveform"].shape), (1, 2, 165600))

        short_clip = {"waveform": torch.ones((1, 2, 1000)), "sample_rate": 32000}
        padded = fit_audio_to_frames(short_clip, frames=39)
        self.assertEqual(tuple(padded["waveform"].shape), (1, 2, 52000))
        self.assertEqual(float(padded["waveform"][0, 0, -1]), 0.0)
        self.assertEqual(tuple(fit_audio_to_frames(short_clip, frames=124)["waveform"].shape),
                         (1, 2, 165600))

        silence = silent_audio(frames=56)
        self.assertEqual(tuple(silence["waveform"].shape), (1, 2, 74400))
        self.assertEqual(silence["sample_rate"], 32000)
        self.assertEqual(tuple(silent_audio(frames=73)["waveform"].shape), (1, 2, 97600))

        padded_latent = torch.ones((1, 32, 2, 94))
        self.assertEqual(tuple(align_audio_latent(padded_latent, frames=56).shape), (1, 32, 2, 93))
        aligned_73 = torch.ones((1, 32, 2, 121))
        self.assertEqual(tuple(align_audio_latent(aligned_73, frames=73).shape), (1, 32, 2, 122))
        aligned_124 = torch.ones((1, 32, 2, 206))
        self.assertEqual(tuple(align_audio_latent(aligned_124, frames=124).shape), (1, 32, 2, 207))

    def test_build_request_follows_packed_layout_segment_order(self):
        import types
        from unittest.mock import patch

        class FakeLayout:
            def __init__(self, *_args, **_kwargs):
                # Emit ref_img BEFORE cond to verify segment-order collection.
                self.segments = [(0, 2, "text"), (2, 3, "ref_img"), (3, 4, "cond"), (4, 4, "audio"), (4, 5, "video")]
                self.position_ids = torch.zeros((5, 3), dtype=torch.int32)

        fake_minimax = types.ModuleType("comfy.ldm.minimax.model")
        fake_minimax.VISUAL_COND_TIMESTEP = 1.0
        fake_minimax.AUDIO_COND_TIMESTEP = 1.0
        fake_minimax.PackedLayout = FakeLayout
        fake_minimax.patchify_video = lambda x: x.reshape(-1, 96)
        fake_minimax.pack_audio = lambda x: x.reshape(-1, 32)

        with patch.dict(sys.modules, {
            "comfy": types.ModuleType("comfy"),
            "comfy.ldm": types.ModuleType("comfy.ldm"),
            "comfy.ldm.minimax": types.ModuleType("comfy.ldm.minimax"),
            "comfy.ldm.minimax.model": fake_minimax,
        }):
            video = torch.zeros((1, 24, 2, 4, 4))
            positive = [(
                torch.zeros((1, 2, 5120)),
                {
                    "minimax_keyframes": [{"latent": torch.full((1, 24, 1, 2, 2), 2.0)}],
                    "minimax_refs": [{"kind": "image", "latent": torch.full((1, 24, 1, 2, 2), 7.0), "latent_h": 2, "latent_w": 2}],
                },
            )]
            req = build_request(video, None, positive, torch.tensor([0.2, 0.0]), seed=9)
            self.assertEqual(req["segments"][:, :3].tolist(), [[0, 2, 0], [2, 3, 3], [3, 4, 1], [4, 5, 6]])
            self.assertEqual(float(req["cond_video"][0, 0]), 7.0)
            self.assertEqual(float(req["cond_video"][1, 0]), 2.0)

            fake_minimax.VISUAL_COND_TIMESTEP = 0.9
            zero_pos = [(
                torch.zeros((1, 2, 5120)),
                {
                    "minimax_keyframes": [{"latent": torch.zeros((1, 24, 1, 2, 2))}],
                    "minimax_refs": [{"kind": "image", "latent": torch.zeros((1, 24, 1, 2, 2)), "latent_h": 2, "latent_w": 2}],
                },
            )]
            req_aug = build_request(video, None, zero_pos, torch.tensor([0.1, 0.0]), seed=9)
            self.assertFalse(torch.allclose(req_aug["cond_video"][0], req_aug["cond_video"][1]))
            self.assertFalse(torch.allclose(req_aug["cond_video"][0], 0.1 * req_aug["noise_video"].reshape(-1)[:96]))

if __name__ == "__main__":
    unittest.main()
