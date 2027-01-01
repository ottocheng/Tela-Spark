import json
import pathlib
import sys
import tempfile
import types
import unittest
from unittest.mock import Mock, patch
import weakref

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT / "tests") not in sys.path:
    sys.path.insert(0, str(ROOT / "tests"))
from _comfy_stubs import load_plugin_module
import _workflow

sampler_node = load_plugin_module("sampler_node")
latent_node = load_plugin_module("latent_node")
refine_node = load_plugin_module("refine_node")


class SamplerNodeTest(unittest.TestCase):
    def test_latent_job_asks_for_a_label_per_pass_only_when_it_upscales(self):
        """An upscaling job runs both passes in one worker process, so one string cannot name the
        pass: it asks the backend for a label per pass. A one-pass job keeps its single label."""
        labels = []

        def fake_latent_process(_cmd, output, *_args, **kwargs):
            labels.append(kwargs["pass_label"])
            output.with_suffix(".log").write_text("stages sample_ms=12.3\n", encoding="utf-8")
            np.savez(
                output,
                latent=np.zeros((24, 12, 32, 20), dtype=np.float32),
                audio=np.zeros((52000, 2), dtype=np.float32),
                audio_rate=np.int64(32000),
                frames=np.zeros((39, 512, 320, 3), dtype=np.uint8),
            )

        with tempfile.TemporaryDirectory() as folder:
            root = pathlib.Path(folder)
            fake_exe = root / "runtime" / "bin" / "tela"
            fake_exe.parent.mkdir(parents=True)
            fake_exe.write_bytes(b"exe")
            (fake_exe.parent.parent / "lib").mkdir()
            (fake_exe.parent.parent / "lib" / "libh3.so").write_bytes(b"library")
            tok = root / "runtime" / "assets" / "qwen2-tokenizer"
            tok.mkdir(parents=True)
            (tok / "vocab.json").write_text("{}", encoding="utf-8")
            with patch.object(latent_node, "find_executable", return_value=fake_exe), \
                 patch.object(latent_node.folder_paths, "get_temp_directory", return_value=str(root / "temp")), \
                 patch.object(latent_node.folder_paths, "get_full_path_or_raise", return_value=str(fake_exe)), \
                 patch.object(latent_node, "resolve_weight", return_value=fake_exe), \
                 patch.object(latent_node, "run_output_process", side_effect=fake_latent_process):
                for upscaling in (None, dict(width=640, height=1024, knots="0.9,0", cfg=1.0, shift=12.0, loras=None)):
                    latent_node.generate_latent("ckpt.safetensors", "prompt", (320, 512, 39), 1, "auto", "euler", "1,0",
                                                (), [], None, None, upscaling=upscaling)
        self.assertEqual(labels, ["[Pass 1]", ("[Pass 1]", "[Pass 2]")])

    def test_an_upscaling_job_names_no_first_pass_latent(self):
        """A latent-out option reaches the engine only when it was set: an untouched job names none."""
        seen = []

        def fake_latent_process(_cmd, output, *_args, **kwargs):
            seen.append(json.loads(pathlib.Path(_cmd[2]).read_text(encoding="utf-8")))
            output.with_suffix(".log").write_text("stages sample_ms=12.3\n", encoding="utf-8")
            np.savez(output, latent=np.zeros((24, 12, 64, 40), dtype=np.float32),
                     audio=np.zeros((52000, 2), dtype=np.float32), audio_rate=np.int64(32000),
                     frames=np.zeros((39, 512, 320, 3), dtype=np.uint8))

        with tempfile.TemporaryDirectory() as folder:
            root = pathlib.Path(folder)
            fake_exe = root / "runtime" / "bin" / "tela"
            fake_exe.parent.mkdir(parents=True)
            fake_exe.write_bytes(b"exe")
            (fake_exe.parent.parent / "lib").mkdir()
            (fake_exe.parent.parent / "lib" / "libh3.so").write_bytes(b"library")
            tok = root / "runtime" / "assets" / "qwen2-tokenizer"
            tok.mkdir(parents=True)
            (tok / "vocab.json").write_text("{}", encoding="utf-8")
            with patch.object(latent_node, "find_executable", return_value=fake_exe), \
                 patch.object(latent_node.folder_paths, "get_temp_directory", return_value=str(root / "temp")), \
                 patch.object(latent_node.folder_paths, "get_full_path_or_raise", return_value=str(fake_exe)), \
                 patch.object(latent_node, "resolve_weight", return_value=fake_exe), \
                 patch.object(latent_node, "run_output_process", side_effect=fake_latent_process):
                latent_node.generate_latent(
                    "ckpt.safetensors", "prompt", (320, 512, 39), 1, "auto", "euler", "1,0",
                    (), [], None, None, upscaling=dict(width=640, height=1024, knots="0.9,0", cfg=1.0, shift=12.0, loras=None))
        self.assertNotIn("pass1_latent_out", seen[0])

    def test_the_built_in_defaults_are_the_int8_convrot_checkpoint_and_the_fp16_vae(self):
        # The standard this pack is tuned on; the README's Models table lists the same files. The merge's
        # bf16 build is the same weights at twice the memory, which OOM-killed a full-length 2K job.
        for node in (sampler_node.TelaFL2VASampler, sampler_node.TelaRef2VASampler):
            checkpoint = next(port for port in node.define_schema().inputs if port["id"] == "checkpoint")
            self.assertEqual(checkpoint["default"], "Minimax-h3_SingularityV3_x_10ErosMaxRaw_ref2va_pruned_int8_convrot.safetensors")
        self.assertEqual(latent_node.VIDEO_VAE, "minimax_h3_video_vae_fp16.safetensors")
        self.assertEqual(latent_node.INT8_VIDEO_VAE, "minimax_h3_video_vae_int8_convrot.safetensors")

    def test_an_unquantized_vae_encodes_while_the_int8_build_decodes(self):
        """The engine decodes in int8 only, so a VAE that is not an int8 build names the encoder and
        the int8 build is looked up for the decoder."""
        seen = []

        def fake_latent_process(_cmd, output, *_args, **kwargs):
            config = json.loads(pathlib.Path(_cmd[2]).read_text(encoding="utf-8"))
            seen.append((pathlib.Path(config["video_vae"]).name, config.get("video_vae_decode")))
            output.with_suffix(".log").write_text("stages sample_ms=12.3\n", encoding="utf-8")
            np.savez(output, latent=np.zeros((24, 12, 32, 20), dtype=np.float32),
                     audio=np.zeros((52000, 2), dtype=np.float32), audio_rate=np.int64(32000),
                     frames=np.zeros((39, 512, 320, 3), dtype=np.uint8))

        def resolve_weight(category, selection, default_filename=None):
            return pathlib.Path("F:/vae") / str(selection)

        with tempfile.TemporaryDirectory() as folder:
            root = pathlib.Path(folder)
            fake_exe = root / "runtime" / "bin" / "tela"
            fake_exe.parent.mkdir(parents=True)
            fake_exe.write_bytes(b"exe")
            (fake_exe.parent.parent / "lib").mkdir()
            (fake_exe.parent.parent / "lib" / "libh3.so").write_bytes(b"library")
            tok = root / "runtime" / "assets" / "qwen2-tokenizer"
            tok.mkdir(parents=True)
            (tok / "vocab.json").write_text("{}", encoding="utf-8")
            with patch.object(latent_node, "find_executable", return_value=fake_exe), \
                 patch.object(latent_node.folder_paths, "get_temp_directory", return_value=str(root / "temp")), \
                 patch.object(latent_node.folder_paths, "get_full_path_or_raise", return_value=str(fake_exe)), \
                 patch.object(latent_node, "resolve_weight", side_effect=resolve_weight), \
                 patch.object(latent_node, "run_output_process", side_effect=fake_latent_process):
                for vae in ("minimax_h3_video_vae_fp16.safetensors", "minimax_h3_video_vae_int8_convrot.safetensors"):
                    latent_node.generate_latent("ckpt.safetensors", "prompt", (320, 512, 39), 1, "auto", "euler", "1,0",
                                                (), [], None, None, video_vae=vae)
        self.assertEqual(seen, [("minimax_h3_video_vae_fp16.safetensors", "F:/vae/minimax_h3_video_vae_int8_convrot.safetensors"),
                                ("minimax_h3_video_vae_int8_convrot.safetensors", None)])

    def test_advanced_widgets_are_optional_and_keep_their_order(self):
        for node in (sampler_node.TelaFL2VASampler, sampler_node.TelaRef2VASampler):
            with self.subTest(node=node.__name__):
                schema = node.define_schema()
                ids = [port["id"] for port in schema.inputs]
                # RefMod is a first-class input and must not be hidden behind `advanced`.
                self.assertIn("refmod", ids)
                refmod = schema.inputs[ids.index("refmod")]
                self.assertFalse(refmod.get("advanced", False))
                # One modifier per node: a single-line field, not a multiline one.
                self.assertFalse(refmod.get("multiline", False))
                # The engine passthrough block sits ahead of the two boolean toggles, which stay
                # last so their widget positions do not shift when the block grows.
                self.assertEqual(ids[-2:], ["vae_tileshare", "force_single_pass"])
                self.assertEqual(ids[-3], "window_rope")
                for port in schema.inputs[-2:]:
                    self.assertTrue(port["optional"])
                    self.assertTrue(port["socketless"])
                    self.assertIs(port["default"], False)
                # The two latent paths come last, so workflows saved before them keep their links.
                self.assertEqual([port["id"] for port in schema.outputs],
                                 ["video_latent", "audio", "images", "pass1_latent_path", "pass2_latent_path"])

    def test_spark_controls_name_the_comfy_counterpart(self):
        for node in (sampler_node.TelaFL2VASampler, sampler_node.TelaRef2VASampler):
            with self.subTest(node=node.__name__):
                ports = {port["id"]: port for port in node.define_schema().inputs}
                # Tela's Spark is ComfyUI's BlockSparseAttention "spark-attn" method, not "sol-attn".
                self.assertIn("spark-attn", ports["spark"]["tooltip"])
                self.assertNotIn("sol-attn", ports["spark"]["tooltip"])
                # Tela parses spark-tau and never reads it, so the node must not offer it.
                self.assertNotIn("spark_tau", ports)

    def test_latent_job_carries_no_spark_tau(self):
        with tempfile.TemporaryDirectory() as folder:
            root = pathlib.Path(folder)
            fake_exe = root / "runtime" / "bin" / "tela"
            fake_exe.parent.mkdir(parents=True)
            fake_exe.write_bytes(b"exe")
            (fake_exe.parent.parent / "lib").mkdir()
            (fake_exe.parent.parent / "lib" / "libh3.so").write_bytes(b"library")
            tok = root / "runtime" / "assets" / "qwen2-tokenizer"
            tok.mkdir(parents=True)
            (tok / "vocab.json").write_text("{}", encoding="utf-8")
            jobs = []

            def fake_latent_process(cmd, output, *_args, **_kwargs):
                jobs.append(json.loads(pathlib.Path(cmd[2]).read_text(encoding="utf-8")))
                output.with_suffix(".log").write_text("stages sample_ms=12.3\n", encoding="utf-8")
                np.savez(
                    output,
                    latent=np.zeros((24, 12, 32, 20), dtype=np.float32),
                    audio=np.zeros((52000, 2), dtype=np.float32),
                    audio_rate=np.int64(32000),
                    frames=np.zeros((39, 512, 320, 3), dtype=np.uint8),
                )

            with patch.object(latent_node, "find_executable", return_value=fake_exe), \
                 patch.object(latent_node.folder_paths, "get_temp_directory", return_value=str(root / "temp")), \
                 patch.object(latent_node.folder_paths, "get_full_path_or_raise", return_value=str(fake_exe)), \
                 patch.object(latent_node, "resolve_weight", return_value=fake_exe), \
                 patch.object(latent_node, "run_output_process", side_effect=fake_latent_process):
                latent_node.generate_latent("ckpt.safetensors", "prompt", (320, 512, 39), 1, "auto", "euler", "1,0",
                                            (), [], None, None)
            self.assertEqual(len(jobs), 1)
            self.assertEqual(jobs[0]["spark"], "on")
            self.assertNotIn("spark_tau", jobs[0])

    def test_bundled_workflows_line_up_with_the_node_widgets(self):
        """ComfyUI restores a saved workflow's widget values by position unless named restore is
        switched on, so the examples must list the node's widgets in schema order, with the same
        values positionally and by name."""
        widget_types = {"Combo", "Float", "Int", "String", "Boolean"}
        for node_type, node_class, path in (
            ("TelaSparkRef2VASampler", sampler_node.TelaRef2VASampler, "TooT-Tela-Spark-Ref2VA.json"),
            ("TelaSparkFL2VASampler", sampler_node.TelaFL2VASampler, "TooT-Tela-Spark-FL2VA.json"),
        ):
            with self.subTest(workflow=path):
                names = []
                for port in node_class.define_schema().inputs:
                    if port["type"] in widget_types and not port.get("force_input"):
                        names.append(port["id"])
                        if port["id"] == "seed":
                            names.append("control_after_generate")
                workflow = json.loads((ROOT / "example_workflow" / path).read_text(encoding="utf-8"))
                node = next(n for n in _workflow.nodes(workflow) if n.get("type") == node_type)   # inside subgraphs too
                named, positional = node["widgets_values_named"], node["widgets_values"]
                self.assertEqual(list(named), names)
                self.assertEqual(len(positional), len(names))
                for index, name in enumerate(names):
                    self.assertEqual(positional[index], named[name], f"widget {index} ({name})")

    def test_attention_defaults_to_fp4(self):
        # A/B on a GB10 (4-step turbo fusion LoRA, 124 frames): fp4 attention was 1.11x faster end to end
        # than fp8 and as sharp; the NVFP4 DiT was faster too but softened edges, so the int8 ConvRot DiT
        # stays. fp4 needs Blackwell (sm_120/121).
        for node in (sampler_node.TelaFL2VASampler, sampler_node.TelaRef2VASampler):
            with self.subTest(node=node.__name__):
                ports = {port["id"]: port for port in node.define_schema().inputs}
                self.assertEqual(ports["attention"]["default"], "fp4")
                self.assertEqual(ports["sparse_attention"]["default"], "fp4")

    def test_extra_reference_audio_slots_are_appended_and_forwarded(self):
        """Slots 2 and 3 exist, sit last, and slot 1 keeps its original name."""
        # nodes.py needs ComfyUI's folder_paths, so it has to go through the stub loader rather
        # than a plain import.
        nodes = load_plugin_module("nodes")
        MAX_REFERENCE_AUDIOS = nodes.MAX_REFERENCE_AUDIOS
        REF_AUDIO_SOCKETS = nodes.REF_AUDIO_SOCKETS

        self.assertEqual(MAX_REFERENCE_AUDIOS, 4)
        # Numbered from 0, like ref_image_N and ref_video_N. This was a single socket called
        # `ref_audio` before multi-audio support.
        self.assertEqual(REF_AUDIO_SOCKETS,
                         ("ref_audio_0", "ref_audio_1", "ref_audio_2", "ref_audio_3"))

        schema = sampler_node.TelaRef2VASampler.define_schema()
        ids = [port["id"] for port in schema.inputs]
        self.assertIn("ref_audio_0", ids)
        self.assertNotIn("ref_audio", ids)
        # All four sit together, right after the reference-video soundtracks, so the canvas reads
        # in the same order as ComfyUI's own node.
        first = ids.index("ref_audio_0")
        self.assertEqual(ids[first:first + 4],
                         ["ref_audio_0", "ref_audio_1", "ref_audio_2", "ref_audio_3"])
        # ref_audio_ comes BEFORE ref_video_; ComfyUI's own node orders them the other way round.
        self.assertEqual(ids[first - 1], "ref_image_5")
        self.assertEqual(ids[first + 4], "ref_video_0")

    def test_worker_fills_the_abi5_audios_array_and_warns_on_an_older_abi(self):
        """The empty-latent path must reach the engine, not just the refine path.

        `encode_conditions` only runs on the input-latent branch, so wiring the extra sockets
        through it alone would have left them doing nothing for an empty-latent render. The engine
        gets them through the job's `sounds` list and the worker's ABI 5 audios/audio_count array.
        """
        import inspect
        import latent_worker

        source = inspect.getsource(latent_worker.render)
        # the array is built from the job's sounds list, and audio_count is actually assigned
        self.assertIn('job.get("sounds")', source)
        self.assertIn("inputs.audios = c.cast(clips, c.c_void_p)", source)
        self.assertIn("inputs.audio_count = len(sound_entries)", source)
        # an older runtime has no audios field, so the worker must say so rather than drop them
        self.assertIn('hasattr(inputs, "audios")', source)
        self.assertIn("WARNING", source)
        # the legacy single-audio field is still filled, so ABI 2 and 4 keep working
        self.assertIn('job.get("sound")', source)

        # InputsAbi5 really does append the two fields after the ABI 4 guide fields
        self.assertEqual([f[0] for f in latent_worker.InputsAbi5._fields_],
                         ["audios", "audio_count"])
        self.assertEqual([f[0] for f in latent_worker.InputsAbi4._fields_],
                         ["guides", "guide_count"])
        self.assertTrue(issubclass(latent_worker.InputsAbi5, latent_worker.InputsAbi4))

    def test_load_vae_caches_instances_and_explains_int8_convrot_failure(self):
        fake_vae = Mock()
        fake_vae.throw_exception_if_invalid = Mock()
        cache = {}
        with patch.object(sampler_node, "resolve_weight", return_value=pathlib.Path("F:/vae/minimax_h3_video_vae_fp16.safetensors")), \
             patch.object(sampler_node.comfy.utils, "load_torch_file", return_value=({}, {}), create=True) as load_fn, \
             patch.object(sampler_node.comfy.sd, "VAE", return_value=fake_vae, create=True):
            first = sampler_node.load_vae("fp16.safetensors", "default.safetensors", cache=cache)
            second = sampler_node.load_vae("fp16.safetensors", "default.safetensors", cache=cache)
            self.assertIs(first, second)
            load_fn.assert_called_once()

        with patch.object(sampler_node, "resolve_weight", return_value=pathlib.Path("F:/vae/minimax_h3_video_vae_int8_convrot.safetensors")), \
             patch.object(sampler_node.comfy.utils, "load_torch_file", side_effect=RuntimeError("unsupported quant"), create=True):
            with self.assertRaisesRegex(ValueError, "FP16 H3 Video VAE"):
                sampler_node.load_vae("int8.safetensors", "default.safetensors")

    def test_two_submissions_latent_only_then_images_connected_returns_real_frames(self):
        # Simulate ComfyUI's input-signature cache across two runs:
        # Run 1 only reads video_latent (slot 0); Run 2 wires images (slot 2) without changing sampler inputs.
        cache = {}
        empty_latent = {"samples": torch.zeros((1, 24, 12, 32, 20))}
        expected_frames = torch.full((39, 512, 320, 3), 0.5, dtype=torch.float32)
        expected_audio = {"waveform": torch.zeros((1, 2, 52000)), "sample_rate": 32000}

        def run_with_comfy_cache(cache_key, run_fn):
            if cache_key not in cache:
                cache[cache_key] = run_fn()
            return cache[cache_key]

        with patch.object(sampler_node, "generate_latent", return_value=(
            {"samples": torch.ones((1, 24, 12, 32, 20))}, expected_audio, expected_frames,
        )) as gen_mock:
            key = ("FL2VA", "empty latent", "ckpt.safetensors", "hello", "euler", 6, 1.0, 66)
            inputs = dict(
                samples=empty_latent, start_from="empty latent", checkpoint="ckpt.safetensors",
                prompt="hello", sampler="euler", steps=6, denoise=1.0, seed=66, vram_budget="auto",
                text_encoder="enc.safetensors", video_vae="minimax_h3_video_vae_int8_convrot.safetensors",
                audio_vae="aud.safetensors",
            )
            # Submission 1: user only consumes slot 0 (video_latent).
            first_out = run_with_comfy_cache(key, lambda: sampler_node.TelaFL2VASampler.execute(**inputs))
            _ = first_out.args[0]

            # Submission 2: user connects slot 2 (images) to SaveVideo / PreviewImage with identical inputs (cache hit).
            second_out = run_with_comfy_cache(key, lambda: self.fail("Expected ComfyUI cache hit on identical inputs"))
            gen_mock.assert_called_once()
            self.assertEqual(gen_mock.call_args.kwargs["preview"], True)
            self.assertIs(gen_mock.call_args.kwargs["vae_tileshare"], False)
            self.assertEqual(tuple(second_out.args[2].shape), (39, 512, 320, 3))
            sampler_node.TelaFL2VASampler.execute(**inputs, vae_tileshare=True)
            self.assertIs(gen_mock.call_args.kwargs["vae_tileshare"], True)
            sampler_node.TelaFL2VASampler.execute(**inputs, force_single_pass=True)
            self.assertIs(gen_mock.call_args.kwargs["force_single_pass"], True)

    def test_guide_soundtrack_override_is_the_standalone_audio_fallback(self):
        with tempfile.TemporaryDirectory() as folder:
            root = pathlib.Path(folder)
            fake_exe = root / "runtime" / "bin" / "tela"
            fake_exe.parent.mkdir(parents=True)
            fake_exe.write_bytes(b"exe")
            library = fake_exe.parent.parent / "lib" / "libh3.so"
            library.parent.mkdir()
            library.write_bytes(b"library")
            tok = root / "runtime" / "assets" / "qwen2-tokenizer"
            tok.mkdir(parents=True)
            (tok / "vocab.json").write_text("{}", encoding="utf-8")
            carried = {"waveform": torch.full((1, 1, 1600), 0.25), "sample_rate": 32000}
            override = {"waveform": torch.full((1, 1, 2400), 0.75), "sample_rate": 32000}
            components = types.SimpleNamespace(images=torch.zeros((6, 4, 4, 3)), frame_rate=24,
                                               audio=carried)
            video = types.SimpleNamespace(get_components=lambda: components)
            saved = []

            def fake_latent_process(cmd, output, *_args, **_kwargs):
                job = json.loads(pathlib.Path(cmd[2]).read_text(encoding="utf-8"))
                saved.append((np.load(job["sound"], allow_pickle=False),
                              np.load(job["sounds"][0]["sound"], allow_pickle=False)))
                output.with_suffix(".log").write_text("stages sample_ms=12.3\n", encoding="utf-8")
                np.savez(
                    output,
                    latent=np.zeros((24, 12, 32, 20), dtype=np.float32),
                    audio=np.zeros((52000, 2), dtype=np.float32),
                    audio_rate=np.int64(32000),
                    frames=np.zeros((39, 512, 320, 3), dtype=np.uint8),
                )

            with patch.object(latent_node, "find_executable", return_value=fake_exe), \
                 patch.object(latent_node.folder_paths, "get_temp_directory", return_value=str(root / "temp")), \
                 patch.object(latent_node.folder_paths, "get_full_path_or_raise", return_value=str(fake_exe)), \
                 patch.object(latent_node, "resolve_weight", return_value=fake_exe), \
                 patch.object(latent_node, "run_output_process", side_effect=fake_latent_process):
                latent_node.generate_latent("ckpt.safetensors", "prompt", (320, 512, 39), 1, "auto", "euler",
                                            "1,0", (), [], None, None, preview=False, guide_sounds={0: override},
                                            reference_videos=[video])
        for clip in saved[0]:
            self.assertEqual(clip.shape, (2400, 1))
            self.assertAlmostEqual(float(clip[0, 0]), 0.75)

    def test_guide_soundtracks_pair_with_their_video_sockets_across_gaps(self):
        empty = {"samples": torch.zeros((1, 24, 12, 32, 20))}
        latent = {"samples": torch.ones((1, 24, 12, 32, 20))}
        audio = {"waveform": torch.zeros((1, 2, 52000)), "sample_rate": 32000}
        base = dict(samples=empty, start_from="empty latent", model_type="Ref2VA",
                    checkpoint="ckpt.safetensors", prompt="hello", sampler="euler", steps=4,
                    denoise=1.0, seed=66, vram_budget="auto", text_encoder="enc.safetensors",
                    video_vae="video.safetensors", audio_vae="aud.safetensors")
        v0, v1, v2 = object(), object(), object()
        override = {"waveform": torch.ones((1, 2, 8000)), "sample_rate": 32000}

        with patch.object(sampler_node, "generate_latent",
                          return_value=(latent, audio, torch.zeros((39, 512, 320, 3)))) as gen:
            # Only ref_video_1 is wired: it is the first video, so its override must be index 0.
            sampler_node.sample_h3(**base, ref_video_1=v1, ref_video_audio_1=override)
            self.assertEqual(gen.call_args.kwargs["reference_videos"], [v1])
            self.assertEqual(gen.call_args.kwargs["guide_sounds"], {0: override})
            gen.reset_mock()
            # ref_video_2 is the second connected video, so its override must be index 1.
            sampler_node.sample_h3(**base, ref_video_0=v0, ref_video_2=v2, ref_video_audio_2=override)
            self.assertEqual(gen.call_args.kwargs["reference_videos"], [v0, v2])
            self.assertEqual(gen.call_args.kwargs["guide_sounds"], {1: override})

        with patch.object(sampler_node, "encode_conditions", return_value=([], Mock())) as encode, \
             patch.object(sampler_node, "refine_latent", return_value=latent), \
             patch.object(sampler_node, "sampler_outputs", return_value=latent):
            sampler_node.sample_h3(**(base | dict(start_from="input latent")),
                                   ref_video_1=v1, ref_video_audio_1=override)
        self.assertEqual(encode.call_args.kwargs["guide_sounds"], {0: override})

    def test_upscaling_inputs_forward_a_second_pass_to_the_engine(self):
        """`upscaling` on the empty-latent branch hands the worker an upscaling job; off leaves it out."""
        for node in (sampler_node.TelaFL2VASampler, sampler_node.TelaRef2VASampler):
            ports = {port["id"]: port for port in node.define_schema().inputs}
            self.assertEqual([ports[name]["default"] for name in (
                "upscaling", "upscaling_width", "upscaling_height", "upscaling_steps", "upscaling_denoise",
                "upscaling_cfg", "upscaling_shift")],
                [False, 0, 0, 2, 0.5, 1.0, 12.0])
            self.assertTrue(ports["upscaling_lora_stack"]["optional"])
            self.assertNotIn("refine", ports)
        empty_latent = {"samples": torch.zeros((1, 24, 12, 32, 20))}
        latent = {"samples": torch.ones((1, 24, 12, 32, 20))}
        audio = {"waveform": torch.zeros((1, 2, 52000)), "sample_rate": 32000}
        inputs = dict(samples=empty_latent, start_from="empty latent", model_type="FL2VA",
                      checkpoint="ckpt.safetensors", prompt="hello", sampler="euler", steps=4, denoise=1.0,
                      seed=66, vram_budget="auto", text_encoder="enc.safetensors", video_vae="video.safetensors",
                      audio_vae="aud.safetensors")
        with patch.object(sampler_node, "generate_latent",
                          return_value=(latent, audio, torch.zeros((39, 512, 320, 3)))) as gen_mock:
            sampler_node.sample_h3(**inputs)
            self.assertIsNone(gen_mock.call_args.kwargs["upscaling"], "upscaling off sends no second pass")
            gen_mock.reset_mock()
            sampler_node.sample_h3(**inputs, upscaling=True, upscaling_width=1920, upscaling_height=1088, upscaling_steps=2,
                                   upscaling_denoise=0.5, upscaling_cfg=1.0, upscaling_shift=12.0)
            job = gen_mock.call_args.kwargs["upscaling"]
            self.assertEqual((job["width"], job["height"], job["cfg"], job["shift"]), (1920, 1088, 1.0, 12.0))
            # The schedule is the second sampler's: 2 steps cut from the tail of a 2 / 0.5 schedule.
            self.assertEqual(job["knots"], ",".join(format(s, ".8g") for s in sampler_node.simple_refine_sigmas(2, 0.5, 12.0).tolist()))
            self.assertEqual(job["knots"].split(",")[-1], "0")
            self.assertIsNone(job["loras"], "an unconnected upscaling stack keeps pass 1's LoRAs")
            gen_mock.reset_mock()
            sampler_node.sample_h3(
                **inputs, upscaling=True, upscaling_width=1920, upscaling_height=1088,
                upscaling_lora_stack=(types.SimpleNamespace(argument=lambda: "F:/x.safetensors:0.8:branch"),))
            self.assertEqual(gen_mock.call_args.kwargs["upscaling"]["loras"], ["F:/x.safetensors:0.8:branch"])
            with self.assertRaisesRegex(ValueError, "Upscaling needs Upscaling_Width and Upscaling_Height as positive multiples of 32"):
                sampler_node.sample_h3(**inputs, upscaling=True, upscaling_width=1920, upscaling_height=1000)

    def test_input_latent_ignores_keep_audio_for_both_samplers(self):
        populated = {"samples": torch.ones((1, 24, 17, 20, 32))}
        keep_audio = {"waveform": torch.ones((1, 2, 90000)), "sample_rate": 32000}
        fake_vae = Mock()
        fake_vae.decode.return_value = torch.ones((56, 2, 2, 3))

        fake_audio_nodes = types.ModuleType("comfy_extras.nodes_audio")
        fake_audio_nodes.VAEEncodeAudio = types.SimpleNamespace(
            execute=Mock(return_value=types.SimpleNamespace(args=({"samples": torch.ones((1, 32, 2, 94))},)))
        )
        fake_audio_nodes.vae_decode_audio = Mock()

        for model_type in ("FL2VA", "Ref2VA"):
            for denoise in (0.0, 0.2):
                with (
                    self.subTest(model_type=model_type, denoise=denoise),
                    patch.dict(sys.modules, {"comfy_extras": types.ModuleType("comfy_extras"),
                                             "comfy_extras.nodes_audio": fake_audio_nodes}),
                    patch.object(sampler_node, "encode_conditions", return_value=([("cond", {})], Mock())),
                    patch.object(sampler_node, "load_vae", return_value=fake_vae),
                    patch.object(sampler_node, "refine_latent", return_value=populated) as refine_mock,
                ):
                    out = sampler_node.sample_h3(
                        samples=populated, start_from="input latent", model_type=model_type,
                        checkpoint="ckpt.safetensors", prompt="refine", sampler="euler",
                        steps=3, denoise=denoise, seed=77, vram_budget="auto",
                        source_audio=keep_audio, text_encoder="enc.safetensors",
                        video_vae="minimax_h3_video_vae_fp16.safetensors", audio_vae="aud.safetensors",
                    )
                    self.assertEqual(torch.count_nonzero(out.args[1]["waveform"]).item(), 0)
                    if denoise:
                        self.assertIsNone(refine_mock.call_args.args[1])
                    else:
                        refine_mock.assert_not_called()
        fake_audio_nodes.VAEEncodeAudio.execute.assert_not_called()

    def test_refinement_keeps_encoder_alive_for_subprocess_vram_cleanup(self):
        latent = {"samples": torch.ones((1, 24, 17, 20, 32))}
        encoder_refs = []

        def encode_conditions(*args, **kwargs):
            encoder = Mock()
            encoder_refs.append(weakref.ref(encoder))
            return [], encoder

        def refine_latent(*args, **kwargs):
            self.assertIsNotNone(encoder_refs[0]())
            return latent

        with (
            patch.object(sampler_node, "encode_conditions", side_effect=encode_conditions),
            patch.object(sampler_node, "refine_latent", side_effect=refine_latent),
            patch.object(sampler_node, "sampler_outputs", return_value=latent),
        ):
            sampler_node.sample_h3(
                samples=latent, start_from="input latent", model_type="FL2VA",
                checkpoint="ckpt.safetensors", prompt="refine", sampler="euler",
                steps=3, denoise=0.2, seed=77, vram_budget="auto",
                text_encoder="enc.safetensors", video_vae="video.safetensors", audio_vae="audio.safetensors",
            )
        self.assertIsNone(encoder_refs[0]())

    def test_input_latent_reuses_the_encoded_vae_for_decoding(self):
        latent = {"samples": torch.ones((1, 24, 17, 20, 32))}
        fake_vae = Mock()
        fake_vae.throw_exception_if_invalid = Mock()
        fake_vae.decode.return_value = torch.ones((56, 2, 2, 3))

        def encode_conditions(*args, **kwargs):
            sampler_node.load_vae("video.safetensors", "default", cache=kwargs["vae_cache"])
            return [], Mock()

        with (
            patch.object(sampler_node, "encode_conditions", side_effect=encode_conditions),
            patch.object(sampler_node, "refine_latent", return_value=latent),
            patch.object(sampler_node, "resolve_weight", return_value=pathlib.Path("video.safetensors")),
            patch.object(sampler_node.comfy.utils, "load_torch_file", return_value=({}, {}),
                         create=True) as load_file,
            patch.object(sampler_node.comfy.sd, "VAE", return_value=fake_vae, create=True),
        ):
            out = sampler_node.sample_h3(
                samples=latent, start_from="input latent", model_type="FL2VA",
                checkpoint="ckpt.safetensors", prompt="refine", sampler="euler",
                steps=3, denoise=0.2, seed=77, vram_budget="auto",
                text_encoder="enc.safetensors", video_vae="video.safetensors",
                audio_vae="audio.safetensors",
            )
        load_file.assert_called_once()
        fake_vae.decode.assert_called_once()
        self.assertEqual(tuple(out.args[2].shape), (56, 2, 2, 3))

    def test_latent_and_refine_nodes_retain_logs_while_deleting_large_tensors(self):
        with tempfile.TemporaryDirectory() as folder:
            root = pathlib.Path(folder)
            fake_exe = root / "runtime" / "bin" / "tela"
            fake_exe.parent.mkdir(parents=True)
            fake_exe.write_bytes(b"exe")
            library = fake_exe.parent.parent / "lib" / "libh3.so"
            library.parent.mkdir()
            library.write_bytes(b"library")
            tok = root / "runtime" / "assets" / "qwen2-tokenizer"
            tok.mkdir(parents=True)
            (tok / "vocab.json").write_text("{}", encoding="utf-8")
            temp_dir = root / "temp"

            def fake_latent_process(cmd, output, *_args, **_kwargs):
                job = json.loads(pathlib.Path(cmd[2]).read_text(encoding="utf-8"))
                self.assertIs(job["vae_tileshare"], True)
                self.assertIs(job["force_single_pass"], True)
                output.with_suffix(".log").write_text("stages sample_ms=12.3\n", encoding="utf-8")
                np.savez(
                    output,
                    latent=np.zeros((24, 12, 32, 20), dtype=np.float32),
                    audio=np.zeros((52000, 2), dtype=np.float32),
                    audio_rate=np.int64(32000),
                    frames=np.zeros((39, 512, 320, 3), dtype=np.uint8),
                )

            with patch.object(latent_node, "find_executable", return_value=fake_exe), \
                 patch.object(latent_node.folder_paths, "get_temp_directory", return_value=str(temp_dir)), \
                 patch.object(latent_node.folder_paths, "get_full_path_or_raise", return_value=str(fake_exe)), \
                 patch.object(latent_node, "resolve_weight", return_value=fake_exe), \
                 patch.object(latent_node, "run_output_process", side_effect=fake_latent_process):
                latent_node.generate_latent(
                    "ckpt.safetensors", "prompt", (320, 512, 39), 1, "auto", "euler", "1,0", (),
                    [], None, None, preview=True, vae_tileshare=True, force_single_pass=True,
                )
            logs = list(temp_dir.rglob("tela.log"))
            npz_files = list(temp_dir.rglob("*.npz"))
            self.assertEqual(len(logs), 1)
            self.assertEqual(npz_files, [])

            def fake_refine_process(_cmd, output, *_args, **_kwargs):
                output.with_suffix(".log").write_text("stages sample_ms=5.0\n", encoding="utf-8")
                output.write_bytes(b"safetensors")

            with patch.object(refine_node, "find_executable", return_value=fake_exe), \
                 patch.object(refine_node.folder_paths, "get_temp_directory", return_value=str(temp_dir)), \
                 patch.object(refine_node.folder_paths, "get_full_path_or_raise", return_value=str(fake_exe)), \
                 patch.object(refine_node, "build_request", return_value={}), \
                 patch.object(refine_node, "save_file", side_effect=lambda _d, p: pathlib.Path(p).write_bytes(b"req")), \
                 patch.object(refine_node, "run_output_process", side_effect=fake_refine_process), \
                 patch.object(refine_node, "load_file", return_value={"video": torch.zeros((24, 12, 32, 20))}):
                refine_node.refine_latent(
                    torch.zeros((1, 24, 12, 32, 20)), None, [], "ckpt.safetensors", (), "euler", torch.tensor([0.2, 0.0]), 1, "auto",
                )
            refine_logs = list(temp_dir.rglob("refined.log"))
            st_files = list(temp_dir.rglob("*.safetensors"))
            self.assertEqual(len(refine_logs), 1)
            self.assertEqual(st_files, [])


class TestRefineForwardsAttentionAndSpark(unittest.TestCase):
    """The refine (pass-2) command must carry the same attention/Spark plan as pass 1.

    Regression: `attention`/`sparse_attention`/`qkv_chunk`/`spark*` are named parameters of
    `sample_h3` and are NOT in ENGINE_PASSTHROUGH, so they never reached `refine_latent`, and
    pass 2 silently ran dense attention.
    """

    def _refine_command(self, **kwargs):
        captured = {}

        def fake_process(command, output, *_a, **k):
            captured["cmd"] = list(command)
            captured["pass_label"] = k.get("pass_label")
            output.write_bytes(b"safetensors")

        with tempfile.TemporaryDirectory() as td, \
             patch.object(refine_node, "find_executable", return_value=pathlib.Path("/fake/tela")), \
             patch.object(refine_node.folder_paths, "get_temp_directory", return_value=td), \
             patch.object(refine_node.folder_paths, "get_full_path_or_raise", return_value="/fake/ckpt.safetensors"), \
             patch.object(refine_node, "build_request", return_value={}), \
             patch.object(refine_node, "save_file", side_effect=lambda _d, p: pathlib.Path(p).write_bytes(b"req")), \
             patch.object(refine_node, "run_output_process", side_effect=fake_process), \
             patch.object(refine_node, "load_file", return_value={"video": torch.zeros((24, 12, 32, 20))}):
            refine_node.refine_latent(
                torch.zeros((1, 24, 12, 32, 20)), None, [], "ckpt.safetensors", (), "euler",
                torch.tensor([0.2, 0.0]), 1, "auto", **kwargs)
        self.last_pass_label = captured.get("pass_label")
        return captured["cmd"]

    def test_refine_pass_label_matches_the_two_pass_labels(self):
        self._refine_command()
        self.assertEqual(self.last_pass_label, "[Pass 2]")

    def test_spark_and_attention_reach_the_engine(self):
        cmd = self._refine_command(attention="fp4", sparse_attention="fp4")
        self.assertIn("--spark", cmd, "refine pass must request Spark sparse attention")
        self.assertEqual(cmd[cmd.index("--spark") + 1], "on")
        self.assertIn("attn=fp4", cmd, "attention precision must be forwarded")
        self.assertIn("attn-sparse=fp4", cmd)
        self.assertIn("--spark-topk", cmd)
        self.assertIn("--spark-warmup", cmd)
        self.assertIn("--spark-min-rows", cmd)

    def test_defaults_stay_silent_like_pass_one(self):
        cmd = self._refine_command()           # attention auto, sparse off, no explicit spark args
        self.assertNotIn("attn=auto", cmd)
        self.assertNotIn("attn-sparse=off", cmd)


class SamplerLatentPathsTest(unittest.TestCase):
    """The sampler hands the next clip of a chain the latents the engine wrote for this one."""

    def _base(self, **overrides):
        # A guide video is the one reference Ref2VA accepts without a picture.
        base = dict(samples={"samples": torch.zeros((1, 24, 12, 32, 20))}, start_from="empty latent",
                    model_type="Ref2VA", ref_video_1=object(),
                    checkpoint="ckpt.safetensors", prompt="hello", sampler="euler", steps=4,
                    denoise=1.0, seed=66, vram_budget="auto", text_encoder="enc.safetensors",
                    video_vae="video.safetensors", audio_vae="aud.safetensors",
                    upscaling=True, upscaling_width=1344, upscaling_height=768)
        return base | overrides

    @staticmethod
    def _rendered():
        return ({"samples": torch.ones((1, 24, 12, 32, 20))},
                {"waveform": torch.zeros((1, 2, 52000)), "sample_rate": 32000},
                torch.zeros((39, 512, 320, 3)))

    def test_upscaling_canvas_latent_is_a_socket(self):
        # The editor drops a link into a socketless widget, so the pass-2 canvas could only ever be
        # fed by a hand-built API payload.
        for node in (sampler_node.TelaFL2VASampler, sampler_node.TelaRef2VASampler):
            ports = {port["id"]: port for port in node.define_schema().inputs}
            self.assertTrue(ports["upscaling_canvas_latent"].get("force_input"), node.__name__)
            self.assertTrue(ports["upscaling_canvas_latent"]["optional"], node.__name__)

    def test_a_relative_latent_out_path_is_resolved_in_the_output_folder_and_handed_on(self):
        # The engine takes the path as typed and resolves a relative one against its working
        # directory, while MC Build Canvas searches ComfyUI's output folder: only a resolved path
        # works for both.
        with tempfile.TemporaryDirectory() as folder:
            root = pathlib.Path(folder)
            seen = {}

            def generate(*_args, **kwargs):
                seen.update(kwargs["engine_options"])
                for name in ("pass1_latent_out", "pass2_latent_out"):
                    written = pathlib.Path(kwargs["engine_options"][name])
                    if written.is_absolute():  # an unresolved relative one would land in the test's cwd
                        written.parent.mkdir(parents=True, exist_ok=True)
                        written.write_bytes(b"latent")
                return self._rendered()

            with patch.object(sampler_node, "generate_latent", side_effect=generate), \
                 patch.object(sampler_node.folder_paths, "get_output_directory",
                              return_value=str(root), create=True):
                out = sampler_node.sample_h3(**self._base(), pass1_latent_out="tela_mc/a_p1.safetensors",
                                             pass2_latent_out=str(root / "abs_p2.safetensors"))
            relative = str((root / "tela_mc" / "a_p1.safetensors").resolve())
            absolute = str((root / "abs_p2.safetensors").resolve())
        self.assertEqual((seen["pass1_latent_out"], seen["pass2_latent_out"]), (relative, absolute))
        self.assertEqual(out.args[3:], (relative, absolute))

    def test_a_latent_out_path_that_leaves_the_output_folder_is_refused(self):
        with patch.object(sampler_node, "generate_latent") as generate, \
             patch.object(sampler_node.folder_paths, "get_output_directory",
                          return_value="/comfy/output", create=True):
            with self.assertRaisesRegex(ValueError, "output"):
                sampler_node.sample_h3(**self._base(), pass1_latent_out="../outside.safetensors")
        generate.assert_not_called()

    def test_a_latent_the_engine_did_not_write_is_an_error(self):
        # A missing file used to mean "nothing to carry": the next clip rendered unpinned, with no
        # error anywhere.
        with tempfile.TemporaryDirectory() as folder, \
             patch.object(sampler_node, "generate_latent", return_value=self._rendered()), \
             patch.object(sampler_node.folder_paths, "get_output_directory",
                          return_value=folder, create=True):
            with self.assertRaisesRegex(FileNotFoundError, "did not"):
                sampler_node.sample_h3(**self._base(), pass1_latent_out="tela_mc/a_p1.safetensors")

    def test_a_one_pass_render_writes_its_only_latent_for_the_next_clip(self):
        # The engine writes the two latents inside the refine, which a one-pass render never runs. A
        # 768P chain then carried nothing and every join was a cut, so the sampler writes the clip's
        # only latent itself, in the form MC Build Canvas reads.
        saved = {}

        def save_file(data, path, metadata=None):
            saved[path] = data
            pathlib.Path(path).write_bytes(b"")

        with tempfile.TemporaryDirectory() as folder, \
                patch.object(sampler_node, "generate_latent", return_value=self._rendered()), \
                patch.object(sampler_node.folder_paths, "get_output_directory",
                             return_value=folder, create=True), \
                patch("safetensors.torch.save_file", side_effect=save_file):
            out = sampler_node.sample_h3(**self._base(upscaling=False, upscaling_width=0, upscaling_height=0),
                                         pass1_latent_out="tela_mc/a_p1.safetensors",
                                         pass2_latent_out="tela_mc/a_p2.safetensors")
            written = (pathlib.Path(folder) / "tela_mc" / "a_p1.safetensors").resolve()
        self.assertEqual(list(saved), [str(written)], "one file, the pass-1 latent, is written on a one-pass render")
        self.assertEqual(set(saved[str(written)]), {"latent"})
        self.assertEqual((tuple(saved[str(written)]["latent"].shape), saved[str(written)]["latent"].dtype),
                         ((24, 12, 32, 20), torch.float32), "one clip as [c, t, h, w]")
        self.assertTrue(torch.equal(saved[str(written)]["latent"], torch.ones((24, 12, 32, 20))))
        self.assertEqual((out.args[3], out.args[4]), (str(written.resolve()), ""),
                         "the pass-1 path is handed on; pass 2 has no latent on a one-pass render")

    def test_no_latent_is_written_when_nothing_asked_for_it(self):
        with tempfile.TemporaryDirectory() as folder, \
                patch.object(sampler_node, "generate_latent", return_value=self._rendered()), \
                patch.object(sampler_node.folder_paths, "get_output_directory",
                             return_value=folder, create=True):
            out = sampler_node.sample_h3(**self._base(upscaling=False, upscaling_width=0, upscaling_height=0))
            self.assertEqual(list(pathlib.Path(folder).iterdir()), [])
        self.assertEqual(out.args[3:], ("", ""))

    def test_an_upscaling_canvas_without_a_mask_is_refused(self):
        # Without a mask the engine takes every row from the canvas file, whose rows past the pin
        # window are zeros: the whole 2K pass samples from nothing.
        with patch.object(sampler_node, "generate_latent", return_value=self._rendered()) as generate:
            with self.assertRaisesRegex(ValueError, "Mask"):
                sampler_node.sample_h3(**self._base(), upscaling_canvas_latent="/tmp/canvas.safetensors")
            generate.assert_not_called()
            sampler_node.sample_h3(**self._base(), upscaling_canvas_latent="/tmp/canvas.safetensors",
                                   mask="/tmp/mask.mp4")
        self.assertEqual(generate.call_count, 1)


if __name__ == "__main__":
    unittest.main()
