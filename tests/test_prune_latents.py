import importlib.util
import json
import pathlib
import tempfile
import time
import unittest
from unittest.mock import patch

ROOT = pathlib.Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("prune_latents", ROOT / "scripts" / "prune_latents.py")
prune_latents = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prune_latents)


def _touch(folder, name, age_days=0.0, size=1024):
    path = pathlib.Path(folder) / name
    path.write_bytes(b"x" * size)
    stamp = time.time() - age_days * 86400
    import os
    os.utime(path, (stamp, stamp))
    return path


def _run(folder, *argv):
    return prune_latents.main(["--root", str(folder), *argv])


class PruneLatentsTest(unittest.TestCase):
    """The four safety rules, one test each."""

    def test_accepted_latents_are_deleted_and_pending_ones_are_kept(self):
        with tempfile.TemporaryDirectory() as folder:
            _touch(folder, "mcstory_s2_p1_00001_.safetensors")
            _touch(folder, "mcstory_s3_p1_00001_.safetensors")
            _run(folder, "--accept", "mcstory_s2")
            _run(folder, "--delete-accepted", "--yes")
            names = sorted(p.name for p in pathlib.Path(folder).glob("*.safetensors"))
        # s2 was accepted → gone; s3 was never accepted → still there
        self.assertEqual(names, ["mcstory_s3_p1_00001_.safetensors"])

    def test_the_newest_link_of_a_project_is_never_deleted(self):
        with tempfile.TemporaryDirectory() as folder:
            old = _touch(folder, "mcstory_s2_p1_00001_.safetensors", age_days=10)
            new = _touch(folder, "mcstory_s3_p1_00002_.safetensors", age_days=0)
            _run(folder, "--delete-older", "5", "--yes")
            names = sorted(p.name for p in pathlib.Path(folder).glob("*.safetensors"))
        # the older link goes, the newest stays: the next clip in the chain needs it
        self.assertEqual(names, [new.name])
        self.assertFalse(old.exists())

    def test_without_yes_nothing_is_removed(self):
        with tempfile.TemporaryDirectory() as folder:
            keep = _touch(folder, "mcstory_s2_p1_00001_.safetensors")
            _run(folder, "--accept", "mcstory_s2")
            _run(folder, "--delete-accepted")
            self.assertTrue(keep.exists(), "a dry run must not delete")

    def test_the_names_the_engine_writes_are_chain_links(self):
        # The engine writes `<clip>_p1.safetensors`; the Save node writes `<clip>_p1_00001_.safetensors`.
        # Only the second form used to count, so none of the real chain files was ever protected.
        for name in ("gsw21_sC_ext2_p1.safetensors", "mcep_sC_ext4_p2.safetensors", "mcstory_s2_p1_00001_.safetensors"):
            self.assertTrue(prune_latents.is_chain_link(name), name)
        self.assertFalse(prune_latents.is_chain_link("weird.safetensors"))
        self.assertEqual(prune_latents.clip_of("gsw21_sC_ext2_p1.safetensors"), "gsw21_sC_ext2")
        self.assertEqual(prune_latents.project_of("gsw9_sA_anchor_p1.safetensors"), "gsw9_sA")

    def test_the_newest_engine_named_link_of_a_project_survives_delete_older(self):
        # A re-rendered stage leaves two links behind; only the newest still feeds the next clip, and
        # it must survive an age-based clean-up however old it is, until --force says otherwise.
        with tempfile.TemporaryDirectory() as folder:
            old = _touch(folder, "mcstory_s2_p1.safetensors", age_days=10)
            new = _touch(folder, "mcstory_s2c_p1.safetensors", age_days=3)
            _run(folder, "--delete-older", "2", "--yes")
            self.assertFalse(old.exists())
            self.assertTrue(new.exists(), "the newest link of the project is the next clip's input")
            _run(folder, "--delete-older", "2", "--yes", "--force")
            self.assertFalse(new.exists())

    def test_the_whole_newest_pair_is_kept_not_only_the_later_pass(self):
        # Pass 2's file is written minutes after pass 1's, so by time alone it is the "newest" file of
        # the project. The next link needs both latents of that clip, so both stay.
        with tempfile.TemporaryDirectory() as folder:
            first = _touch(folder, "gsw9_sA_anchor_p1.safetensors", age_days=4)
            second = _touch(folder, "gsw9_sA_anchor_p2.safetensors", age_days=3.9)
            older = _touch(folder, "gsw9_sA_take1_p1.safetensors", age_days=9)
            _run(folder, "--delete-older", "2", "--yes")
            self.assertTrue(first.exists() and second.exists(), "the newest clip's pair is the next link's input")
            self.assertFalse(older.exists())

    def test_the_manifest_survives_a_delete_and_records_the_acceptance(self):
        with tempfile.TemporaryDirectory() as folder:
            _touch(folder, "mcstory_s2_p1_00001_.safetensors", age_days=3)
            _touch(folder, "mcstory_s2_p2_00002_.safetensors", age_days=2)
            _touch(folder, "mcstory_s3_p1_00003_.safetensors", age_days=0)   # newest link, kept
            _run(folder, "--accept", "mcstory_s2")
            _run(folder, "--delete-accepted", "--yes")
            left = [e["name"] for e in prune_latents.read_manifest(str(folder))]
            on_disk = sorted(p.name for p in pathlib.Path(folder).glob("*.safetensors"))
        # both accepted latents are gone from disk and from the manifest; s3 is untouched
        self.assertEqual(on_disk, ["mcstory_s3_p1_00003_.safetensors"])
        self.assertEqual(left, [])

    def test_clip_of_strips_the_pass_marker(self):
        self.assertEqual(prune_latents.clip_of("mcstory_s2_p1_00001_.safetensors"), "mcstory_s2")
        self.assertEqual(prune_latents.clip_of("mcstory_s2_p2_00001_.safetensors"), "mcstory_s2")
        self.assertEqual(prune_latents.clip_of("mcep_sB_ext1_p2.safetensors"), "mcep_sB_ext1")
        self.assertEqual(prune_latents.clip_of("weird.safetensors"), "weird")


if __name__ == "__main__":
    unittest.main()
