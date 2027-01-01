import io
import json
import pathlib
import runpy
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import install


def write_release(plugin, *, version="v0.5.1", url="https://example.test/tela",
                  directory="tela-v0.5.1-linux-aarch64"):
    (plugin / "runtime_release.json").write_text(json.dumps({
        "version": version,
        "source": {"url": url, "directory": directory},
    }), encoding="utf-8")


def fake_runtime(directory, release=None):
    """Lay down the files `cmake --install` would produce, and the build stamp when `release` is given."""
    for name in install.REQUIRED_LINUX_FILES:
        path = directory / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if name == "include/h3/engine.h":
            # The installer proves this header carries ABI 5, so a bare "fixture" byte string
            # would trip the check. Write what the patched header actually declares.
            path.write_text('#define H3_VERSION "0.5.1"\n#define H3_ABI_VERSION 5u\n',
                            encoding="utf-8")
        else:
            path.write_bytes(b"fixture")
    if release is not None:
        (directory / install.ENGINE_STAMP).write_text(install.engine_stamp(release), encoding="utf-8")
    return directory


class PlatformGateTest(unittest.TestCase):
    """Only Linux aarch64 is supported. Tela ships no aarch64 release archive, so there is
    nothing to download anywhere else and the pack must fall through to TELA_EXECUTABLE."""

    def test_aarch64_linux_is_supported(self):
        with tempfile.TemporaryDirectory() as folder:
            plugin = pathlib.Path(folder)
            write_release(plugin)
            for machine in ("aarch64", "arm64", "AArch64"):
                with self.subTest(machine=machine), \
                     patch.object(sys, "platform", "linux"), \
                     patch("platform.machine", return_value=machine):
                    release = install.load_runtime_release(plugin)
                    self.assertIsNotNone(release)
                    self.assertEqual(release["version"], "v0.5.1")
                    self.assertEqual(release["url"], "https://example.test/tela")

    def test_every_other_platform_is_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            plugin = pathlib.Path(folder)
            write_release(plugin)
            for platform_name, machine in (("linux", "x86_64"), ("linux", "AMD64"),
                                           ("linux", "armv7l"), ("win32", "AMD64"),
                                           ("darwin", "arm64")):
                with self.subTest(platform=platform_name, machine=machine), \
                     patch.object(sys, "platform", platform_name), \
                     patch("platform.machine", return_value=machine):
                    self.assertIsNone(install.load_runtime_release(plugin))

    def test_unsupported_platform_prints_the_escape_hatch_and_exits_cleanly(self):
        with tempfile.TemporaryDirectory() as folder:
            plugin = pathlib.Path(folder)
            write_release(plugin)
            out = io.StringIO()
            with patch.object(sys, "platform", "win32"), \
                 patch("platform.machine", return_value="AMD64"), redirect_stdout(out):
                self.assertEqual(install.main(), 0)
            self.assertIn("Linux aarch64 only", out.getvalue())
            self.assertIn("TELA_EXECUTABLE", out.getvalue())


class BuildTest(unittest.TestCase):
    RELEASE = {"version": "v0.5.1", "url": "https://example.test/tela",
               "directory": "tela-v0.5.1-linux-aarch64"}

    def build_with_fake_tools(self, root, release):
        """Run build_runtime against a mocked toolchain.

        Returns the runtime it settled on and whether it ran `cmake --install`, i.e. whether it built.
        """
        commands = []

        def fake_run(command, *, cwd=None, env=None):
            commands.append([str(part) for part in command])
            if "--install" in command:
                fake_runtime(pathlib.Path(command[command.index("--prefix") + 1]))

        with patch.object(install, "_run", side_effect=fake_run), \
             patch.object(install.subprocess, "run",
                          return_value=subprocess.CompletedProcess([], 0)), \
             patch.object(install, "_require_tool"), \
             patch.object(install, "_require_cmake"), \
             patch.object(install, "_generator_args", return_value=(["-G", "Ninja"], "Ninja")), \
             patch.object(install, "_verify_runtime"):
            target = install.build_runtime(root, release, root / "tela")
        return target, any("--install" in command for command in commands)

    def test_complete_runtime_is_reused_without_building(self):
        with tempfile.TemporaryDirectory() as folder:
            root = pathlib.Path(folder)
            release = self.RELEASE
            fake_runtime(install.runtime_directory(root, release), release)
            with patch.object(install, "_run") as run, patch.object(install, "_require_tool") as tool, \
                 patch.object(install, "_verify_runtime") as verify:
                target = install.build_runtime(root, release, root / "tela")
            self.assertTrue(install.is_complete(target))
            run.assert_not_called()
            tool.assert_not_called()
            # A reused runtime is still started once: an ABI-4 binary beside an ABI-5 library
            # would otherwise only fail at the first render.
            verify.assert_called_once()

    def test_missing_tool_fails_before_any_network_call(self):
        with tempfile.TemporaryDirectory() as folder:
            root = pathlib.Path(folder)
            release = {"version": "v0.5.1", "url": "https://example.test/tela",
                       "directory": "tela-v0.5.1-linux-aarch64"}
            with patch.object(install.shutil, "which", return_value=None), \
                 patch.object(install, "_run") as run:
                with self.assertRaisesRegex(RuntimeError, "git is required"):
                    install.build_runtime(root, release, root / "tela")
            run.assert_not_called()

    def test_build_clones_configures_builds_and_installs(self):
        with tempfile.TemporaryDirectory() as folder:
            root = pathlib.Path(folder)
            release = {"version": "v0.5.1", "url": "https://example.test/tela",
                       "directory": "tela-v0.5.1-linux-aarch64"}
            commands = []

            def fake_run(command, *, cwd=None, env=None):
                commands.append([str(part) for part in command])
                # `cmake --install` is the last step; produce the runtime layout it would.
                if "--install" in command:
                    fake_runtime(pathlib.Path(command[command.index("--prefix") + 1]))

            def fake_build(command, *, cwd=None, env=None, **kwargs):
                commands.append([str(part) for part in command])
                return subprocess.CompletedProcess(command, 0)

            with patch.object(install, "_run", side_effect=fake_run), \
                 patch.object(install.subprocess, "run", side_effect=fake_build), \
                 patch.object(install, "_require_tool"), \
                 patch.object(install, "_require_cmake"), \
                 patch.object(install, "_generator_args", return_value=(["-G", "Ninja"], "Ninja")), \
                 patch.object(install, "_verify_runtime"):
                target = install.build_runtime(root, release, root / "tela")

            self.assertTrue(install.is_complete(target))
            joined = [" ".join(c) for c in commands]
            self.assertTrue(any("git clone" in c and "--branch v0.5.1" in c for c in joined), joined)
            # The engine patch must reach the source before anything is configured.
            self.assertTrue(any("git apply" in c and "engine-abi5-adaln-full.patch" in c for c in joined),
                            joined)
            apply_at = next(i for i, c in enumerate(joined) if "git apply" in c)
            configure_at = next(i for i, c in enumerate(joined) if "cmake -S native" in c)
            self.assertLess(apply_at, configure_at, joined)
            self.assertTrue(any("cmake -S native -B build" in c for c in joined), joined)
            # The generator is passed explicitly, so a fresh clone does not silently depend on
            # whichever default this CMake happens to pick.
            self.assertTrue(any("-G Ninja" in c for c in joined), joined)
            # `native` fails on this cmake; the arch is passed explicitly.
            self.assertTrue(any("CMAKE_CUDA_ARCHITECTURES=121" in c for c in joined), joined)
            self.assertFalse(any("ARCHITECTURES=native" in c for c in joined), joined)
            self.assertTrue(any("cmake --build build --parallel" in c for c in joined), joined)
            # One job per core can run out of memory on this tree; the installer caps the job count.
            self.assertTrue(any("--parallel 4" in c for c in joined), joined)
            self.assertTrue(any("cmake --install build --prefix" in c for c in joined), joined)

    def test_build_failure_is_reported_and_leaves_no_runtime(self):
        with tempfile.TemporaryDirectory() as folder:
            root = pathlib.Path(folder)
            release = {"version": "v0.5.1", "url": "https://example.test/tela",
                       "directory": "tela-v0.5.1-linux-aarch64"}

            # `git apply --check` must succeed so the run reaches the build step that is meant
            # to fail; only `cmake --build` returns non-zero.
            def fake_subprocess(command, **kwargs):
                if "--build" in command:
                    return subprocess.CompletedProcess(command, 2)
                return subprocess.CompletedProcess(command, 0, stderr="")

            with patch.object(install, "_run"), \
                 patch.object(install.subprocess, "run", side_effect=fake_subprocess), \
                 patch.object(install, "_require_tool"), \
                 patch.object(install, "_require_cmake"), \
                 patch.object(install, "_generator_args", return_value=(["-G", "Ninja"], "Ninja")):
                with self.assertRaisesRegex(RuntimeError, "cmake --build failed with exit 2"):
                    install.build_runtime(root, release, root / "tela")
            self.assertFalse(install.runtime_directory(root, release).exists())

    def test_install_missing_required_files_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root = pathlib.Path(folder)
            release = {"version": "v0.5.1", "url": "https://example.test/tela",
                       "directory": "tela-v0.5.1-linux-aarch64"}

            def fake_run(command, *, cwd=None, env=None):
                if "--install" in command:
                    # A partial install: bin/tela only, no libh3.so or tokenizer.
                    prefix = pathlib.Path(command[command.index("--prefix") + 1])
                    (prefix / "bin").mkdir(parents=True, exist_ok=True)
                    (prefix / "bin" / "tela").write_bytes(b"fixture")

            # `git apply --check` must succeed so the run reaches the install step that is meant
            # to produce a partial runtime.
            def fake_subprocess(command, **kwargs):
                return subprocess.CompletedProcess(command, 0, stderr="")

            with patch.object(install, "_run", side_effect=fake_run), \
                 patch.object(install.subprocess, "run", side_effect=fake_subprocess), \
                 patch.object(install, "_require_tool"), \
                 patch.object(install, "_require_cmake"), \
                 patch.object(install, "_generator_args", return_value=(["-G", "Ninja"], "Ninja")):
                with self.assertRaisesRegex(RuntimeError, "missing required files"):
                    install.build_runtime(root, release, root / "tela")

    def test_incomplete_existing_destination_is_replaced(self):
        with tempfile.TemporaryDirectory() as folder:
            root = pathlib.Path(folder)
            release = {"version": "v0.5.1", "url": "https://example.test/tela",
                       "directory": "tela-v0.5.1-linux-aarch64"}
            broken = install.runtime_directory(root, release) / "bin"
            broken.mkdir(parents=True)
            (broken / "orphan.so").write_bytes(b"leftover")

            def fake_run(command, *, cwd=None, env=None):
                if "--install" in command:
                    fake_runtime(pathlib.Path(command[command.index("--prefix") + 1]))

            with patch.object(install, "_run", side_effect=fake_run), \
                 patch.object(install.subprocess, "run",
                              return_value=subprocess.CompletedProcess([], 0)), \
                 patch.object(install, "_require_tool"), \
                 patch.object(install, "_require_cmake"), \
                 patch.object(install, "_generator_args", return_value=(["-G", "Ninja"], "Ninja")), \
                 patch.object(install, "_verify_runtime"):
                target = install.build_runtime(root, release, root / "tela")

            self.assertTrue(install.is_complete(target))
            self.assertFalse((target / "bin" / "orphan.so").exists())

    def test_a_complete_runtime_without_a_build_stamp_is_rebuilt(self):
        # A runtime the installer built before stamps existed may predate the engine patch this pack
        # ships, so nothing about it can be assumed.
        with tempfile.TemporaryDirectory() as folder:
            root = pathlib.Path(folder)
            fake_runtime(install.runtime_directory(root, self.RELEASE))
            target, built = self.build_with_fake_tools(root, self.RELEASE)
            self.assertTrue(built)
            self.assertTrue(install._engine_is_current(target, self.RELEASE))

    def test_a_built_runtime_records_what_it_was_built_from_and_is_reused_afterwards(self):
        with tempfile.TemporaryDirectory() as folder:
            root = pathlib.Path(folder)
            target, built = self.build_with_fake_tools(root, self.RELEASE)
            self.assertTrue(built)
            self.assertTrue(install._engine_is_current(target, self.RELEASE))
            self.assertFalse(self.build_with_fake_tools(root, self.RELEASE)[1])

    def test_a_runtime_built_from_another_engine_patch_is_rebuilt(self):
        # A pulled engine patch has to reach the machine without the runtime folder being deleted by hand.
        with tempfile.TemporaryDirectory() as folder:
            root = pathlib.Path(folder)
            target, built = self.build_with_fake_tools(root, self.RELEASE)
            self.assertTrue(built)
            other_patch = root / "other.patch"
            other_patch.write_bytes(b"diff --git a/other b/other\n")
            with patch.object(install, "ENGINE_PATCH", other_patch):
                self.assertTrue(self.build_with_fake_tools(root, self.RELEASE)[1])
                self.assertTrue(install._engine_is_current(target, self.RELEASE))
            self.assertFalse(install._engine_is_current(target, self.RELEASE))


class CudaEnvironmentTest(unittest.TestCase):
    def test_cuda_home_is_inferred_when_present(self):
        with patch.dict(install.os.environ, {}, clear=True), \
             patch.object(install.Path, "is_dir", return_value=True):
            env = install._cuda_environment()
        self.assertEqual(env["CUDA_HOME"], "/usr/local/cuda")
        self.assertTrue(env["PATH"].startswith("/usr/local/cuda/bin:"))

    def test_explicit_cuda_home_is_respected(self):
        with patch.dict(install.os.environ, {"CUDA_HOME": "/opt/cuda"}, clear=True):
            env = install._cuda_environment()
        self.assertEqual(env["CUDA_HOME"], "/opt/cuda")
        self.assertTrue(env["PATH"].startswith("/opt/cuda/bin:"))


class StartupTest(unittest.TestCase):
    """prestartup_script.py must never build: ComfyUI starts often and a build needs network."""

    def startup_script(self, plugin):
        source = pathlib.Path(install.__file__).parent
        for name in ("install.py", "prestartup_script.py"):
            shutil.copyfile(source / name, plugin / name)
        # The script runs its copy of install.py, which takes the engine patch from beside itself.
        patch = plugin / install.ENGINE_PATCH.relative_to(source)
        patch.parent.mkdir(parents=True)
        shutil.copyfile(install.ENGINE_PATCH, patch)
        return plugin / "prestartup_script.py"

    def test_startup_never_builds(self):
        with tempfile.TemporaryDirectory() as folder:
            plugin = pathlib.Path(folder)
            write_release(plugin)
            script = self.startup_script(plugin)
            out = io.StringIO()
            with patch.object(sys, "platform", "linux"), \
                 patch("platform.machine", return_value="aarch64"), \
                 patch.object(install, "build_runtime") as build, redirect_stdout(out):
                runpy.run_path(str(script))
            build.assert_not_called()
            self.assertIn("python install.py", out.getvalue())

    def test_startup_is_silent_when_the_runtime_is_already_built(self):
        with tempfile.TemporaryDirectory() as folder:
            plugin = pathlib.Path(folder)
            write_release(plugin)
            script = self.startup_script(plugin)
            release = install.load_runtime_release(plugin)
            self.assertIsNotNone(release)
            fake_runtime(install.runtime_directory(plugin / ".runtime", release), release)
            out = io.StringIO()
            with patch.object(sys, "platform", "linux"), \
                 patch("platform.machine", return_value="aarch64"), \
                 patch.object(install, "build_runtime") as build, redirect_stdout(out):
                runpy.run_path(str(script))
            build.assert_not_called()
            self.assertEqual(out.getvalue(), "")

    def test_startup_says_when_the_runtime_predates_the_engine_patch(self):
        with tempfile.TemporaryDirectory() as folder:
            plugin = pathlib.Path(folder)
            write_release(plugin)
            script = self.startup_script(plugin)
            fake_runtime(install.runtime_directory(plugin / ".runtime", install.load_runtime_release(plugin)))
            out = io.StringIO()
            with patch.object(sys, "platform", "linux"), \
                 patch("platform.machine", return_value="aarch64"), \
                 patch.object(install, "build_runtime") as build, redirect_stdout(out):
                runpy.run_path(str(script))
            build.assert_not_called()
            self.assertIn("engine patch", out.getvalue())
            self.assertIn("python install.py", out.getvalue())


class MainFailureTest(unittest.TestCase):
    def test_failure_explains_the_manual_build(self):
        with tempfile.TemporaryDirectory() as folder:
            plugin = pathlib.Path(folder)
            write_release(plugin)
            message = io.StringIO()
            with patch.object(sys, "platform", "linux"), \
                 patch("platform.machine", return_value="aarch64"), \
                 patch.object(install, "build_runtime", side_effect=RuntimeError("no nvcc")), \
                 redirect_stderr(message):
                self.assertEqual(install.main(), 1)
            text = message.getvalue()
            self.assertIn("no nvcc", text)
            # The version and URL must be named so the fallback is runnable, not just plausible.
            self.assertIn("--branch v0.5.1", text)
            self.assertIn("https://github.com/sfumato-ai/tela", text)
            # The patch step is the part a reader is most likely to skip, and skipping it builds a
            # runtime that cannot load the fusion turbo LoRA. Assert it is spelled out.
            self.assertIn("git -C <clone> apply", text)
            self.assertIn("engine-abi5-adaln-full.patch", text)
            self.assertIn("cmake -S native -B build", text)
            # `native` fails on this cmake; the arch has to be passed explicitly, so the fallback
            # must not send a reader back to it.
            self.assertNotIn("ARCHITECTURES=native", text)
            self.assertIn("TELA_EXECUTABLE", text)


class CmakeFloorTest(unittest.TestCase):
    """Upstream's native/CMakeLists.txt requires 3.28; an older CMake fails at configure with a
    message that blames the wrong thing, so the installer has to name the real requirement."""

    def version_result(self, text):
        return subprocess.CompletedProcess([], 0, stdout=text)

    def test_cmake_older_than_upstreams_floor_is_refused(self):
        with patch.object(install.subprocess, "run",
                          return_value=self.version_result("cmake version 3.27.9\n")):
            with self.assertRaisesRegex(RuntimeError, r"requires 3\.28"):
                install._require_cmake({})

    def test_new_enough_cmake_is_accepted(self):
        for text in ("cmake version 3.28.3\n", "cmake version 4.0.1\n"):
            with self.subTest(text=text), \
                 patch.object(install.subprocess, "run", return_value=self.version_result(text)):
                install._require_cmake({})

    def test_unreadable_version_is_an_error(self):
        with patch.object(install.subprocess, "run",
                          return_value=self.version_result("something else entirely\n")):
            with self.assertRaisesRegex(RuntimeError, "could not read the CMake version"):
                install._require_cmake({})


class GeneratorTest(unittest.TestCase):
    """A fresh clone must not depend on whichever generator this CMake defaults to, and an
    existing build tree must keep the generator its CMakeCache.txt already records — passing a
    different one is a hard CMake error."""

    def test_ninja_is_preferred(self):
        with tempfile.TemporaryDirectory() as folder, \
             patch.object(install.shutil, "which",
                          side_effect=lambda name: "/usr/bin/ninja" if name == "ninja" else None):
            self.assertEqual(install._generator_args(pathlib.Path(folder)),
                             (["-G", "Ninja"], "Ninja"))

    def test_make_is_the_fallback(self):
        with tempfile.TemporaryDirectory() as folder, \
             patch.object(install.shutil, "which",
                          side_effect=lambda name: "/usr/bin/make" if name == "make" else None):
            self.assertEqual(install._generator_args(pathlib.Path(folder)),
                             ([], "Unix Makefiles"))

    def test_no_build_tool_is_an_error(self):
        with tempfile.TemporaryDirectory() as folder, \
             patch.object(install.shutil, "which", return_value=None):
            with self.assertRaisesRegex(RuntimeError, "neither ninja nor make"):
                install._generator_args(pathlib.Path(folder))

    def test_an_existing_build_tree_keeps_its_generator(self):
        with tempfile.TemporaryDirectory() as folder, \
             patch.object(install.shutil, "which", return_value="/usr/bin/ninja"):
            source = pathlib.Path(folder)
            (source / "build").mkdir()
            (source / "build" / "CMakeCache.txt").write_text(
                "# comment\nCMAKE_GENERATOR:INTERNAL=Unix Makefiles\n", encoding="utf-8")
            self.assertEqual(install._generator_args(source),
                             (["-G", "Unix Makefiles"], "Unix Makefiles"))


class HalfPatchedSourceTest(unittest.TestCase):
    """A tree an older revision of the patch left behind matches neither the patch nor its
    reverse. Refusing to build there strands the user with a runtime they cannot replace."""

    def run_apply(self, probe_codes):
        calls = []
        codes = list(probe_codes)

        def fake_subprocess(command, **kwargs):
            calls.append([str(part) for part in command])
            return subprocess.CompletedProcess(command, codes.pop(0), stderr="patch does not apply")

        def fake_run(command, *, cwd=None, env=None):
            calls.append([str(part) for part in command])

        with patch.object(install.subprocess, "run", side_effect=fake_subprocess), \
             patch.object(install, "_run", side_effect=fake_run):
            status = install._apply_engine_patch(pathlib.Path("/nonexistent-source"), {},
                                                 {"version": "v0.5.1"})
        return status, [" ".join(call) for call in calls]

    def test_a_clean_tree_is_never_reset(self):
        status, joined = self.run_apply([0])
        self.assertEqual(status, "applied")
        self.assertFalse(any("git checkout" in call for call in joined), joined)

    def test_already_applied_is_recognised_without_a_reset(self):
        status, joined = self.run_apply([1, 0])
        self.assertEqual(status, "already-applied")
        self.assertTrue(any("--reverse" in call for call in joined), joined)
        self.assertFalse(any("git checkout" in call for call in joined), joined)

    def test_reset_and_reapply_when_neither_direction_matches(self):
        status, joined = self.run_apply([1, 1, 0])
        self.assertEqual(status, "applied-after-reset")
        self.assertTrue(any("git checkout -- ." in call for call in joined), joined)
        # build/ survives the reset, so an incremental compile is not thrown away.
        self.assertTrue(any("git clean" in call and "-e build" in call for call in joined), joined)
        # The apply that finally succeeds is the last thing done, and it is a real apply.
        self.assertTrue(joined[-1].startswith("git apply "), joined)
        self.assertNotIn("--check", joined[-1], joined)

    def test_upstream_moved_is_a_hard_error(self):
        with self.assertRaisesRegex(RuntimeError, "even from a clean tree"):
            self.run_apply([1, 1, 1])


class RuntimeSmokeTestTest(unittest.TestCase):
    """bin/tela and lib/libh3.so carry the ABI independently. A half-copied runtime reports ABI 4
    from the CLI against an ABI 5 library, and the worker then rejects what it just built."""

    def test_a_runtime_reporting_the_wrong_abi_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            runtime = fake_runtime(pathlib.Path(folder))
            with patch.object(install.subprocess, "run", return_value=subprocess.CompletedProcess(
                    [], 0, stdout="sfumato tela 0.5.1 (abi v4)\n")):
                with self.assertRaisesRegex(RuntimeError, "expected ABI 5"):
                    install._verify_runtime(runtime, {})

    def test_a_runtime_that_does_not_start_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            runtime = fake_runtime(pathlib.Path(folder))
            with patch.object(install.subprocess, "run", return_value=subprocess.CompletedProcess(
                    [], 127, stderr="error while loading shared libraries: libh3.so\n")):
                with self.assertRaisesRegex(RuntimeError, "does not start"):
                    install._verify_runtime(runtime, {})

    def test_a_good_runtime_passes_and_says_what_it_reports(self):
        with tempfile.TemporaryDirectory() as folder:
            runtime = fake_runtime(pathlib.Path(folder))
            out = io.StringIO()
            with patch.object(install.subprocess, "run", return_value=subprocess.CompletedProcess(
                    [], 0, stdout="sfumato tela 0.5.1 (abi v5)\n")), redirect_stdout(out):
                install._verify_runtime(runtime, {})
            self.assertIn("abi v5", out.getvalue())

    def test_a_missing_binary_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(RuntimeError, "no bin/tela"):
                install._verify_runtime(pathlib.Path(folder), {})


class EnvironmentReportTest(unittest.TestCase):
    """The report is informational: it names what a fresh machine is missing and must never turn
    a working install into a failure."""

    MODELS = (("diffusion_models", "ckpt.safetensors"), ("text_encoders", "te.safetensors"),
              ("vae", "vvae.safetensors"), ("vae", "avae.safetensors"), ("loras", "turbo.safetensors"),
              ("vae", "minimax_h3_video_vae_int8_convrot.safetensors"))  # the decoder: vvae is not an int8 build

    def make_tree(self, folder, *, with_core=True, with_models=False, with_inputs=False):
        comfyui = pathlib.Path(folder) / "comfyui"
        pack = comfyui / "custom_nodes" / "Tela-Spark"
        (pack / "example_workflow").mkdir(parents=True)
        (comfyui / "models").mkdir(parents=True)
        (comfyui / "input").mkdir(parents=True)
        if with_core:
            (comfyui / "comfy_extras").mkdir()
            for name in ("nodes_minimax_h3.py", "nodes_resolution.py"):
                (comfyui / "comfy_extras" / name).write_text("", encoding="utf-8")
        (pack / "example_workflow" / "example.json").write_text(json.dumps({"nodes": [
            {"type": "TelaSparkRef2VASampler", "widgets_values_named": {
                "checkpoint": "ckpt.safetensors", "text_encoder": "te.safetensors",
                "video_vae": "vvae.safetensors", "audio_vae": "avae.safetensors"}},
            {"type": "TelaSparkAddLoRA", "widgets_values_named": {"lora": "turbo.safetensors"}},
        ]}), encoding="utf-8")
        if with_models:
            for model_folder, name in self.MODELS:
                path = comfyui / "models" / model_folder / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"x")
        if with_inputs:
            for name in ("reference_image.png", "reference_last_frame.png", "example_voice.wav"):
                (comfyui / "input" / name).write_bytes(b"x")
        return pack

    def test_missing_pieces_are_named(self):
        with tempfile.TemporaryDirectory() as folder:
            pack = self.make_tree(folder, with_core=False)
            out = io.StringIO()
            with patch.object(install.shutil, "which", return_value=None), redirect_stdout(out):
                install._warn_environment(pack)
            text = out.getvalue()
            self.assertIn("ffmpeg", text)
            self.assertIn("nodes_minimax_h3.py", text)
            # The weight list comes from the example workflows, not from a hardcoded table.
            self.assertIn("diffusion_models/ckpt.safetensors", text)
            self.assertIn("loras/turbo.safetensors", text)
            # The example inputs are named with the folder they ship in.
            for name in ("reference_image.png", "reference_last_frame.png", "example_voice.wav"):
                self.assertIn(f"example_workflow/{name}", text)

    def test_a_sampler_inside_a_subgraph_still_names_its_models(self):
        # The shipped chain example keeps its three samplers inside subgraph definitions.
        with tempfile.TemporaryDirectory() as folder:
            pack = self.make_tree(folder, with_core=False)
            sampler = {"type": "TelaSparkRef2VASampler", "widgets_values_named": {
                "checkpoint": "inner.safetensors", "text_encoder": "te.safetensors",
                "video_vae": "vvae.safetensors", "audio_vae": "avae.safetensors"}}
            chain = {"nodes": [{"id": "clip", "type": "clip-subgraph", "widgets_values": []}],
                     "definitions": {"subgraphs": [{"id": "clip-subgraph", "nodes": [sampler]}]}}
            (pack / "example_workflow" / "chain.json").write_text(json.dumps(chain), encoding="utf-8")
            out = io.StringIO()
            with patch.object(install.shutil, "which", return_value=None), redirect_stdout(out):
                install._warn_environment(pack)
            self.assertIn("diffusion_models/inner.safetensors", out.getvalue())

    def test_a_complete_environment_reports_nothing_missing(self):
        with tempfile.TemporaryDirectory() as folder:
            pack = self.make_tree(folder, with_models=True, with_inputs=True)
            out = io.StringIO()
            with patch.object(install.shutil, "which", return_value="/usr/bin/ffmpeg"), \
                 redirect_stdout(out):
                install._warn_environment(pack)
            text = out.getvalue()
            self.assertIn("ffmpeg/ffprobe: found", text)
            self.assertIn("all 6 found", text)
            self.assertNotIn("not in", text)
            self.assertNotIn("before running the examples", text, "no copy instruction once the inputs are in place")

    def test_the_report_is_read_only(self):
        with tempfile.TemporaryDirectory() as folder:
            pack = self.make_tree(folder)
            before = sorted(str(path.relative_to(pack)) for path in pack.rglob("*"))
            with patch.object(install.shutil, "which", return_value=None), redirect_stdout(io.StringIO()):
                install._warn_environment(pack)
            self.assertEqual(before, sorted(str(path.relative_to(pack)) for path in pack.rglob("*")))


class StatusTest(unittest.TestCase):
    """`install.py --check` is what the parent wrapper's --check runs: it reports, never builds."""

    def test_check_reports_a_missing_runtime_and_the_environment(self):
        with tempfile.TemporaryDirectory() as folder:
            plugin = pathlib.Path(folder)
            write_release(plugin)
            out = io.StringIO()
            with patch.object(sys, "platform", "linux"), \
                 patch("platform.machine", return_value="aarch64"), \
                 patch.object(install, "build_runtime") as build, redirect_stdout(out):
                self.assertEqual(install._status(plugin), 0)
            build.assert_not_called()
            text = out.getvalue()
            self.assertIn("Runtime not built", text)
            self.assertIn("Environment check:", text)

    def test_check_starts_a_built_runtime_and_reports_its_abi(self):
        with tempfile.TemporaryDirectory() as folder:
            plugin = pathlib.Path(folder)
            write_release(plugin)
            release = install.load_runtime_release(plugin)
            fake_runtime(install.runtime_directory(plugin / ".runtime", release), release)
            out = io.StringIO()
            with patch.object(sys, "platform", "linux"), \
                 patch("platform.machine", return_value="aarch64"), \
                 patch.object(install, "build_runtime") as build, \
                 patch.object(install.subprocess, "run", return_value=subprocess.CompletedProcess(
                     [], 0, stdout="sfumato tela 0.5.1 (abi v5)\n")), redirect_stdout(out):
                self.assertEqual(install._status(plugin), 0)
            build.assert_not_called()
            self.assertIn("abi v5", out.getvalue())
            self.assertNotIn("engine patch", out.getvalue())

    def test_check_reports_a_runtime_that_predates_the_engine_patch(self):
        with tempfile.TemporaryDirectory() as folder:
            plugin = pathlib.Path(folder)
            write_release(plugin)
            release = install.load_runtime_release(plugin)
            fake_runtime(install.runtime_directory(plugin / ".runtime", release))
            out = io.StringIO()
            with patch.object(sys, "platform", "linux"), \
                 patch("platform.machine", return_value="aarch64"), \
                 patch.object(install, "build_runtime") as build, \
                 patch.object(install.subprocess, "run", return_value=subprocess.CompletedProcess(
                     [], 0, stdout="sfumato tela 0.5.1 (abi v5)\n")), redirect_stdout(out):
                self.assertEqual(install._status(plugin), 0)
            build.assert_not_called()
            self.assertIn("engine patch", out.getvalue())
            self.assertIn("install.py", out.getvalue())


class ExampleRequirementsTest(unittest.TestCase):
    def _root_with_vae(self, vae):
        root = pathlib.Path(tempfile.mkdtemp())
        (root / "example_workflow").mkdir()
        (root / "example_workflow" / "w.json").write_text(json.dumps({"nodes": [
            {"type": "TelaSparkRef2VASampler",
             "widgets_values_named": {"checkpoint": "m.safetensors", "video_vae": vae}}]}), encoding="utf-8")
        self.addCleanup(shutil.rmtree, root, ignore_errors=True)
        return root

    def test_a_vae_that_is_not_an_int8_build_brings_the_int8_decoder_build_along(self):
        # Tela decodes in int8 only, and the sampler names that build as the decoder whenever the
        # chosen VAE is not int8: a fresh machine is missing it exactly as much as the files the
        # examples name.
        required = install._example_requirements(self._root_with_vae("minimax_h3_video_vae_fp16.safetensors"))
        self.assertEqual(required, [("diffusion_models", "m.safetensors"), ("vae", "minimax_h3_video_vae_fp16.safetensors"),
                                    ("vae", "minimax_h3_video_vae_int8_convrot.safetensors")])

    def test_an_int8_vae_decodes_itself(self):
        required = install._example_requirements(self._root_with_vae("minimax_h3_video_vae_int8_convrot.safetensors"))
        self.assertEqual([name for folder, name in required if folder == "vae"], ["minimax_h3_video_vae_int8_convrot.safetensors"])


if __name__ == "__main__":
    unittest.main()
