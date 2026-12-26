"""The repository's own housekeeping: what git must never pick up, and that the two licence
documents tell the same story about the engine patch."""
import json
import os
import pathlib
import re
import shutil
import subprocess
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]


def is_ignored(relative):
    """git check-ignore answers for paths that do not exist yet, so every rule can be probed."""
    probe = subprocess.run(["git", "-C", str(ROOT), "check-ignore", "--no-index", "-q", relative],
                           capture_output=True, text=True)
    return probe.returncode == 0


@unittest.skipUnless(shutil.which("git") and (ROOT / ".git").exists(), "needs the git checkout")
class GitIgnoreTest(unittest.TestCase):
    def test_generated_and_private_paths_stay_out_of_the_repository(self):
        # tela/ is a 4 GB upstream clone and .runtime/ a 100 MB build: committed once, the repository
        # is unusable. The rest is development notes, agent scratch, packaging leftovers and OS junk.
        for path in (
            "tela/native/CMakeLists.txt", ".runtime/bin/tela", "dev/ENGINE_TASK.md",
            "dev/engine-two-pass-plan.md", ".superpowers/sdd/progress.md", "tela_spark.egg-info/PKG-INFO",
            "build/tela", "dist/tela-spark-0.5.1.tar.gz", ".DS_Store", "Thumbs.db",
            "__pycache__/nodes.cpython-312.pyc",
        ):
            with self.subTest(path=path):
                self.assertTrue(is_ignored(path), f"{path} must be ignored")

    def test_what_the_pack_ships_is_not_ignored(self):
        for path in ("README.md", "LICENSE", "tela-spark-patch/engine-abi5-adaln-full.patch",
                     "tela-spark-patch/NOTICE.md", "assets/example_voice.wav", "scripts/resync_workflows.py",
                     "tests/test_repo_hygiene.py"):
            with self.subTest(path=path):
                self.assertFalse(is_ignored(path), f"{path} is part of the repository")


class ComfyIgnoreTest(unittest.TestCase):
    def test_every_git_ignored_directory_is_comfy_ignored(self):
        def patterns(name):
            lines = (ROOT / name).read_text(encoding="utf-8").splitlines()
            return {line.strip().lstrip("/") for line in lines
                    if line.strip() and not line.strip().startswith("#")}

        comfy = patterns(".comfyignore")
        git_directories = {pattern for pattern in patterns(".gitignore") if pattern.endswith("/")}
        self.assertTrue(git_directories)
        for pattern in sorted(git_directories):
            with self.subTest(pattern=pattern):
                self.assertIn(pattern, comfy)


class BuildScriptSafetyTest(unittest.TestCase):
    """A mistyped TELA_SRC or TELA_PREFIX must fail before anything is cloned, built or removed."""

    def run_early(self, folder, environment):
        # Only dirname is needed to reach the early safety checks; no git, cmake or nvcc is
        # reachable, so an old script that checked tools first would fail without deleting anything.
        bin_dir = folder / "bin"
        bin_dir.mkdir()
        os.symlink(shutil.which("dirname"), bin_dir / "dirname")
        env = {**os.environ, "PATH": str(bin_dir), **environment}
        return subprocess.run([shutil.which("bash"), str(ROOT / "tela-spark-patch" / "build.sh")],
                              env=env, capture_output=True, text=True)

    def test_refuses_a_tela_src_that_is_not_the_tela_clone(self):
        with tempfile.TemporaryDirectory() as folder:
            root = pathlib.Path(folder)
            source = root / "notes"
            source.mkdir()
            sentinel = source / "important.txt"
            sentinel.write_text("keep me", encoding="utf-8")
            result = self.run_early(root, {"TELA_SRC": str(source)})
            self.assertNotEqual(result.returncode, 0)
            self.assertTrue(sentinel.exists(), "TELA_SRC was modified")
            self.assertIn("TELA_SRC", result.stderr)

    def test_refuses_a_tela_prefix_that_is_not_a_runtime(self):
        with tempfile.TemporaryDirectory() as folder:
            root = pathlib.Path(folder)
            prefix = root / "notes"
            prefix.mkdir()
            sentinel = prefix / "important.txt"
            sentinel.write_text("keep me", encoding="utf-8")
            result = self.run_early(root, {"TELA_SRC": str(root / "missing-tela"),
                                           "TELA_PREFIX": str(prefix)})
            self.assertNotEqual(result.returncode, 0)
            self.assertTrue(sentinel.exists(), "TELA_PREFIX was modified")
            self.assertIn("TELA_PREFIX", result.stderr)


    def test_file_level_ignores_are_mirrored_for_the_registry_package(self):
        # Logs, patch rejects and OS droppings in a working checkout must not ship either.
        gitignore = {line.strip() for line in (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
                     if line.strip() and not line.startswith("#")}
        registry = {line.strip().lstrip("/") for line in (ROOT / ".comfyignore").read_text(encoding="utf-8").splitlines()
                    if line.strip()}
        self.assertEqual({pattern for pattern in gitignore if not pattern.endswith("/")} - registry, set())


class LicenceWordingTest(unittest.TestCase):
    def test_the_docs_put_the_engine_patch_under_tela_licence_not_mit(self):
        # The patch modifies Tela and quotes its source. Tela's licence is source-available and
        # non-commercial, so the patch must not be offered as "MIT, commercial included".
        notice = (ROOT / "tela-spark-patch" / "NOTICE.md").read_text(encoding="utf-8")
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        patch_section = notice.split("## Tela's own licence")[0]
        self.assertIn("covered by Tela's licence", patch_section)
        self.assertNotIn("commercial included", patch_section)
        self.assertNotIn("This patch is MIT", notice)
        # The README's MIT sentence lists what is MIT; the patch is not in that list.
        self.assertNotIn("and the engine patch", readme)
        self.assertIn("tela-spark-patch/NOTICE.md", readme)


class ModelsTableTest(unittest.TestCase):
    """The README's Models table is the download list, and `install.py --check` reads the examples:
    the two must name exactly the same model files."""

    @staticmethod
    def readme_models():
        table = (ROOT / "README.md").read_text(encoding="utf-8").split("## Models", 1)[1].split("\n## ", 1)[0]
        return set(re.findall(r"\| `[^`]+` \| `([^`]+\.safetensors)` \|", table))

    @staticmethod
    def example_models():
        names = set()
        for path in sorted((ROOT / "example_workflow").glob("*.json")):
            for node in json.loads(path.read_text(encoding="utf-8")).get("nodes", []):
                named = node.get("widgets_values_named")
                if node.get("type") == "TelaSparkAddLoRA":
                    names.add(named["lora"] if isinstance(named, dict) else node["widgets_values"][0])
                if isinstance(named, dict):
                    names.update(named[key] for key in ("checkpoint", "text_encoder", "video_vae", "audio_vae") if key in named)
        return names

    def test_the_models_table_names_exactly_what_the_examples_need(self):
        needed = self.example_models()
        if any("int8" not in name.lower() for name in self.example_video_vaes()):
            needed.add("minimax_h3_video_vae_int8_convrot.safetensors")  # the decoder for a non-int8 VAE
        self.assertEqual(self.readme_models(), needed)

    @classmethod
    def example_video_vaes(cls):
        return {node["widgets_values_named"]["video_vae"]
                for path in sorted((ROOT / "example_workflow").glob("*.json"))
                for node in json.loads(path.read_text(encoding="utf-8")).get("nodes", [])
                if isinstance(node.get("widgets_values_named"), dict) and "video_vae" in node["widgets_values_named"]}


if __name__ == "__main__":
    unittest.main()
