#!/usr/bin/env python3
"""Rebuild every saved workflow's Ref2VA sampler inputs to match the node's current schema.

The socket layout changed: ref_image_ is now 0-5, ref_video_ 0-3, ref_video_audio_ 0-3 and
ref_audio_ 0-3, and the unindexed `ref_video_audio` became `ref_video_audio_0`. A saved workflow
lists the node's inputs explicitly, so this rewrites that list to the live schema order and carries
every link across BY NAME.

Rebuilding from the schema rather than patching in place is what keeps this safe: a link is matched
to the socket it was connected to, never to a position, so nothing can land on the wrong input when
sockets are added or removed.

Reports every file, how many links it carried, and refuses to write if any link would be lost.

    python3 scripts/resync_workflows.py [--dry-run]
"""
import argparse
import json
import os
import sys
import urllib.request

NODE = "TelaSparkRef2VASampler"
RENAMES = {"ref_video_audio": "ref_video_audio_0"}

# With no arguments this resyncs the example shipped in this repository. Pass workflow paths to
# resync your own — a saved workflow lists the node's inputs explicitly, so one written against an
# older socket layout will not match the node until it is rebuilt.
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_TARGETS = [os.path.join(REPO, "example_workflow", "TooT-Tela-Spark-Ref2VA.json")]


def live_schema():
    """The node's real positional input order, taken from the node itself."""
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                    "tests"))
    from _comfy_stubs import load_plugin_module
    sampler_node = load_plugin_module("sampler_node")
    return [port["id"] for port in sampler_node.TelaRef2VASampler.define_schema().inputs]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("workflows", nargs="*", default=None,
                    help="workflow JSON files to resync; defaults to this repo's example")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    order = live_schema()
    print(f"  live schema: {len(order)} inputs\n")
    changed = 0
    for f in (a.workflows or DEFAULT_TARGETS):
        if not os.path.exists(f):
            continue
        d = json.loads(open(f, encoding="utf-8").read())
        if "nodes" not in d:
            print(f"  skip (API format): {os.path.basename(f)}")
            continue
        touched = False
        for node in d["nodes"]:
            if node.get("type") != NODE:
                continue
            old = node.get("inputs", [])
            # links by socket name, after the rename
            links = {}
            for inp in old:
                name = RENAMES.get(inp.get("name"), inp.get("name"))
                if inp.get("link") is not None:
                    links[name] = inp["link"]
            # Carry the saved type across by name too; the schema dict has no type key because
            # ComfyUI infers it, so a rebuild that dropped it wrote empty strings.
            types = {}
            for inp in old:
                name = RENAMES.get(inp.get("name"), inp.get("name"))
                if inp.get("type"):
                    types[name] = inp["type"]
            rebuilt = [{"name": name, "type": types.get(name, _default_type(name)),
                        "link": links.get(name)} for name in order]
            lost = sorted(set(links) - set(order))
            if lost:
                print(f"  !! {os.path.basename(f)}: links on sockets that no longer exist: {lost}")
                continue
            node["inputs"] = rebuilt
            print(f"  {os.path.basename(f)}: {len(old)} -> {len(rebuilt)} inputs, "
                  f"{len(links)} links carried by name")
            touched = True
        if touched:
            changed += 1
            if not a.dry_run:
                with open(f, "w", encoding="utf-8") as fh:
                    fh.write(json.dumps(d, indent=1, ensure_ascii=False) + "\n")
    print(f"\n  {changed} file(s) {'would be ' if a.dry_run else ''}resynced")
    return 0


def _default_type(name):
    """The socket type for a socket that was not in the saved workflow."""
    if name.startswith("ref_image_") or name.startswith("ref_video_") and "audio" not in name:
        return "IMAGE"
    if name.startswith("ref_audio_") or name.startswith("ref_video_audio_"):
        return "AUDIO"
    if name == "samples":
        return "LATENT"
    if name == "lora_stack":
        return "TELA_LORA_STACK"
    return ""


if __name__ == "__main__":
    sys.exit(main())
