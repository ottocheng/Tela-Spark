#!/usr/bin/env python3
"""Report and prune the motion-context latents kept under ComfyUI's output folder.

    python3 scripts/prune_latents.py                      # report only
    python3 scripts/prune_latents.py --accept mcstory_s2  # mark a clip's latents accepted
    python3 scripts/prune_latents.py --delete-accepted    # dry run of what would go
    python3 scripts/prune_latents.py --delete-accepted --yes
    python3 scripts/prune_latents.py --delete-older 7 --yes

A latent is kept only until the clip it fed is accepted: `--accept` records that in
`tela_mc/manifest.jsonl`, and `--delete-accepted` removes exactly those files.  Everything lives in
`<output>/tela_mc/` so a manual clean-up of the output folder catches the whole pile.

Never deleted, whatever the flags: the newest p1/p2 pair of a project (the next link of a chain
needs it), unless --force. The script cannot see ComfyUI's queue, so run it while nothing renders.
"""
import argparse
import json
import os
import re
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PREFIX = "tela_mc"
MANIFEST = "manifest.jsonl"
# `_p1` / `_p2` followed by an underscore (the Save node's `<clip>_p1_00001_.safetensors`) or ending
# the name (the engine's `<clip>_p1.safetensors`).
PASS_MARKER = re.compile(r"_p[12](?:_|$)")


def output_dir():
    """ComfyUI's output folder: the one its own paths module reports, else the usual layout.

    ROOT is the node pack (`…/comfyui/custom_nodes/Tela-Spark`), so ComfyUI's own output directory
    is two levels up: `…/comfyui/output`.
    """
    try:
        import folder_paths  # only importable inside ComfyUI's process
        return folder_paths.get_output_directory()
    except Exception:
        return os.path.normpath(os.path.join(ROOT, "..", "..", "output"))


def read_manifest(root):
    path = os.path.join(root, MANIFEST)
    if not os.path.isfile(path):
        return []
    out = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except ValueError:
                    continue  # a torn last line from an interrupted write
    return out


def write_manifest(root, entries):
    path = os.path.join(root, MANIFEST)
    with open(path, "w", encoding="utf-8") as handle:
        for entry in entries:
            handle.write(json.dumps(entry, sort_keys=True) + "\n")


def latents_on_disk(root):
    """Every latent file under tela_mc, whether or not the manifest knows about it."""
    found = {}
    for name in os.listdir(root):
        if name.endswith(".safetensors"):
            full = os.path.join(root, name)
            found[name] = dict(path=full, bytes=os.path.getsize(full),
                               written=os.path.getmtime(full))
    return found


def clip_of(name):
    """`gsw21_sC_ext2_p1.safetensors` and `mcstory_s2_p1_00001_.safetensors` -> the clip before `_p1`/`_p2`."""
    return PASS_MARKER.split(name.removesuffix(".safetensors"), maxsplit=1)[0]


def is_chain_link(name):
    """True for a file either naming made: `<project>_<stage>_p1|p2`, then a counter or nothing."""
    return bool(PASS_MARKER.search(name.removesuffix(".safetensors")))


def project_of(name):
    """`mcstory_s2_p1_00001_.safetensors` -> `mcstory`; legacy names group by their own stem."""
    clip = clip_of(name)
    return clip.rsplit("_", 1)[0] if "_" in clip else clip


def newest_links(on_disk):
    """Every file of the newest clip per project: the next link of a chain needs both its latents.

    Only files either naming made count. A legacy latent carries no `_p1`/`_p2` marker, so it is not a
    link of any chain under this scheme — `--delete-older` is how those get cleaned up.
    """
    newest, written = {}, {}
    for name, meta in on_disk.items():
        if is_chain_link(name):
            project = project_of(name)
            if project not in written or meta["written"] > written[project]:
                newest[project], written[project] = clip_of(name), meta["written"]
    return {name for name in on_disk if is_chain_link(name) and clip_of(name) in newest.values()}


def report(entries, on_disk):
    accepted = {e["name"] for e in entries if e.get("accepted")}
    total = sum(m["bytes"] for m in on_disk.values())
    print("tela_mc: %d latent files, %.1f MB" % (len(on_disk), total / 1048576))
    by_clip = {}
    for name, meta in on_disk.items():
        clip = clip_of(name)
        row = by_clip.setdefault(clip, [0, 0, name in accepted])
        row[0] += 1
        row[1] += meta["bytes"]
    for clip in sorted(by_clip):
        count, size, is_accepted = by_clip[clip]
        print("  %-28s %2d file(s) %7.1f MB  %s" % (
            clip, count, size / 1048576, "ACCEPTED" if is_accepted else "pending"))
    return accepted


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=None, help="the tela_mc folder (default: <output>/tela_mc)")
    ap.add_argument("--accept", metavar="CLIP", action="append", default=[],
                    help="mark every latent of this clip accepted, e.g. --accept mcstory_s2")
    ap.add_argument("--delete-accepted", action="store_true", help="remove latents of accepted clips")
    ap.add_argument("--delete-older", type=float, metavar="DAYS", default=None,
                    help="also remove latents written more than DAYS ago, accepted or not")
    ap.add_argument("--force", action="store_true",
                    help="also remove the newest link of a project")
    ap.add_argument("--yes", action="store_true", help="really delete; without it nothing is removed")
    args = ap.parse_args(argv)

    root = args.root or os.path.join(output_dir(), PREFIX)
    if not os.path.isdir(root):
        print("no latent folder at %s" % root)
        return 1
    entries = read_manifest(root)
    on_disk = latents_on_disk(root)

    if args.accept:
        by_name = {e["name"]: e for e in entries}
        marked = 0
        for name in on_disk:
            if clip_of(name) in args.accept:
                entry = by_name.setdefault(name, dict(name=name, bytes=on_disk[name]["bytes"]))
                entry["accepted"] = True
                entry["accepted_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
                marked += 1
        write_manifest(root, sorted(by_name.values(), key=lambda e: e["name"]))
        print("marked %d latent(s) accepted for %s" % (marked, ", ".join(args.accept)))
        entries = read_manifest(root)

    accepted = report(entries, on_disk)
    if not (args.delete_accepted or args.delete_older is not None):
        return 0

    keep_newest = set() if args.force else newest_links(on_disk)
    doomed = []
    for name, meta in on_disk.items():
        if name in keep_newest:
            continue
        if args.delete_accepted and name in accepted:
            doomed.append(name)
        elif args.delete_older is not None and \
                time.time() - meta["written"] > args.delete_older * 86400:
            doomed.append(name)

    freed = sum(on_disk[n]["bytes"] for n in doomed)
    print("\n%d file(s), %.1f MB to remove" % (len(doomed), freed / 1048576))
    for name in sorted(doomed):
        print("  %s" % name)
    if not args.yes:
        print("dry run: pass --yes to delete")
        return 0
    for name in doomed:
        os.remove(on_disk[name]["path"])
    left = [e for e in entries if e["name"] not in doomed]
    write_manifest(root, left)
    print("removed %d file(s), freed %.1f MB" % (len(doomed), freed / 1048576))
    return 0


if __name__ == "__main__":
    sys.exit(main())
