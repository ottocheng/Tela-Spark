#!/usr/bin/env python3
"""Bring saved workflows' Tela samplers in line with the nodes' current schema.

The socket layout changed once already: ref_image_ is now 0-5, ref_video_ 0-3, ref_video_audio_ 0-3
and ref_audio_ 0-3, and the unindexed `ref_video_audio` became `ref_video_audio_0`. A saved workflow
lists the node's inputs explicitly, so this rewrites that list to the live schema order and carries
every link across BY NAME.

It also drops a widget the node no longer has (on 25 Dec 2026, `spark_tau`) from the saved values.
ComfyUI restores widget values by position, so the widget has to go from the named values, the
input list and the positional array together; left in any of them, every later value shifts by one.

Rebuilding from the schema rather than patching in place is what keeps this safe: a link is matched
to the socket it was connected to, never to a position, so nothing can land on the wrong input when
sockets are added or removed.

Reports every file, how many links it carried, and refuses to write if any link would be lost. Run
it with ComfyUI's Python, then reload the workflow:

    python3 scripts/resync_workflows.py [--dry-run] [workflow.json ...]
"""
import argparse
import json
import os
import sys

RENAMES = {"ref_video_audio": "ref_video_audio_0"}

# With no arguments this resyncs the examples shipped in this repository. Pass workflow paths to
# resync your own — a saved workflow lists the node's inputs explicitly, so one written against an
# older socket layout will not match the node until it is rebuilt.
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_TARGETS = [os.path.join(REPO, "example_workflow", "TooT-Tela-Spark-Ref2VA.json"),
                   os.path.join(REPO, "example_workflow", "TooT-Tela-Spark-FL2VA.json")]


def live_schema():
    """Each sampler's node id and real input order, taken from the nodes themselves."""
    sys.path.insert(0, os.path.join(REPO, "tests"))
    from _comfy_stubs import load_plugin_module
    sampler_node = load_plugin_module("sampler_node")
    schemas = (sampler_node.TelaRef2VASampler, sampler_node.TelaFL2VASampler)
    return {cls.define_schema().node_id: [port["id"] for port in cls.define_schema().inputs] for cls in schemas}


def resync_node(node, order):
    """Bring one sampler node in line with `order`.

    Returns (links carried, widgets dropped), or None when a link sits on a socket that no longer
    exists, in which case the node is left untouched.
    """
    links, types = {}, {}
    for entry in node.get("inputs", []):
        name = RENAMES.get(entry.get("name"), entry.get("name"))
        if entry.get("link") is not None:
            links[name] = entry["link"]
        # Carry the saved type across by name too; the schema dict has no type key because
        # ComfyUI infers it, so a rebuild that dropped it wrote empty strings.
        if entry.get("type"):
            types[name] = entry["type"]
    if set(links) - set(order):
        return None

    named, positional = node.get("widgets_values_named"), node.get("widgets_values")
    dropped = []
    if named:
        for name in [key for key in named if key not in order and key != "control_after_generate"]:
            index = list(named).index(name)
            del named[name]
            if isinstance(positional, list) and index < len(positional):
                del positional[index]
            dropped.append(name)

    node["inputs"] = [{"name": name, "type": types.get(name, _default_type(name)), "link": links.get(name)}
                      for name in order]
    return len(links), dropped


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


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("workflows", nargs="*", default=None,
                        help="workflow JSON files to resync; defaults to this repo's examples")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    schemas = live_schema()
    changed = 0
    for path in args.workflows or DEFAULT_TARGETS:
        if not os.path.exists(path):
            continue
        workflow = json.loads(open(path, encoding="utf-8").read())
        if "nodes" not in workflow:
            print(f"  skip (API format): {os.path.basename(path)}")
            continue
        touched = False
        for node in workflow["nodes"]:
            order = schemas.get(node.get("type"))
            if order is None:
                continue
            report = resync_node(node, order)
            if report is None:
                print(f"  !! {os.path.basename(path)}: {node['type']} has links on sockets that no longer exist; "
                      "left untouched")
                continue
            links, dropped = report
            print(f"  {os.path.basename(path)}: {node['type']}, {len(order)} inputs, {links} links carried by name"
                  + (f", dropped {', '.join(dropped)}" if dropped else ""))
            touched = True
        if touched:
            changed += 1
            if not args.dry_run:
                with open(path, "w", encoding="utf-8") as handle:
                    handle.write(json.dumps(workflow, indent=1, ensure_ascii=False) + "\n")
    print(f"\n  {changed} file(s) {'would be ' if args.dry_run else ''}resynced")
    return 0


if __name__ == "__main__":
    sys.exit(main())
