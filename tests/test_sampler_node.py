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

sampler_node = load_plugin_module("sampler_node")
latent_node = load_plugin_module("latent_node")
refine_node = load_plugin_module("refine_node")


class SamplerNodeTest(unittest.TestCase):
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
                self.assertEqual([port["id"] for port in schema.outputs], ["video_latent", "audio", "images"])

    def test_spark_controls_name_the_comfy_counterpart(self):
        for node in (sampler_node.TelaFL2VASampler, sampler_node.TelaRef2VASampler):
            with self.subTest(node=node.__name__):
                ports = {port["id"]: port for port in node.define_schema().inputs}
                # Tela's Spark is ComfyUI's BlockSparseAttention "spark-attn" method, not "sol-attn".
                self.assertIn("spark-attn", ports["spark"]["tooltip"])
                self.assertNotIn("sol-attn", ports["spark"]["tooltip"])
                # spark_tau is dead in Tela but stays, advanced and labelled unused, so that saved
                # workflows keep their widget positions.
                self.assertTrue(ports["spark_tau"]["advanced"])
                self.assertIn("Not used", ports["spark_tau"]["tooltip"])

    def test_an_old_workflow_that_still_sends_spark_tau_runs_without_it(self):
        with patch.object(sampler_node, "generate_latent", return_value=(
            {"samples": torch.zeros((1, 24, 12, 32, 20))}, {"waveform": torch.zeros((1, 2, 52000)), "sample_rate": 32000},
            torch.zeros((39, 512, 320, 3), dtype=torch.float32),
        )) as gen_mock:
            sampler_node.TelaFL2VASampler.execute(
                samples={"samples": torch.zeros((1, 24, 12, 32, 20))}, start_from="empty latent",
                checkpoint="ckpt.safetensors", prompt="hello", sampler="euler", steps=6, denoise=1.0,
                seed=66, vram_budget="auto", text_encoder="enc.safetensors",
                video_vae="minimax_h3_video_vae_int8_convrot.safetensors", audio_vae="aud.safetensors",
                spark_tau=1.3)
        self.assertNotIn("spark_tau", gen_mock.call_args.kwargs)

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
                node = next(n for n in workflow["nodes"] if n.get("type") == node_type)
                named, positional = node["widgets_values_named"], node["widgets_values"]
                self.assertEqual(list(named), names)
                self.assertEqual(len(positional), len(names))
                for index, name in enumerate(names):
                    self.assertEqual(positional[index], named[name], f"widget {index} ({name})")

    def test_attention_defaults_to_fp4(self):
        # A/B on a GB10 (4-step CROWN LoRA, 124 frames): fp4 attention was 1.11x faster end to end
        # than fp8 and as sharp; the NVFP4 DiT was faster too but softened edges, so the bf16 DiT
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
        # ref_audio_ comes BEFORE ref_video_, on Otto's instruction; ComfyUI's own node orders
        # them the other way round.
        self.assertEqual(ids[first - 1], "ref_image_5")
        self.assertEqual(ids[first + 4], "ref_video_0")

        # collect_reference_audios keeps socket order and skips empty slots.
        a, b, c = object(), object(), object()
        self.assertEqual(nodes.collect_reference_audios(
            {"ref_audio_0": a, "ref_audio_1": None, "ref_audio_2": b}), [a, b])
        # ref_video_audio_N pairs with ref_video_N, as in ComfyUI's node
        self.assertEqual(nodes.collect_reference_video_audios(
            {"ref_video_audio_0": a, "ref_video_audio_2": b}), {0: a, 2: b})
        self.assertEqual(nodes.collect_reference_audios(
            {"ref_audio_2": c}), [c])
        self.assertEqual(nodes.collect_reference_audios({}), [])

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


if __name__ == "__main__":
    unittest.main()
