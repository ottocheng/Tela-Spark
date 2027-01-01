#!/usr/bin/env python3
"""Bring saved workflows' Tela nodes in line with the nodes' current schema.

The socket layout changed once already: ref_image_ is now 0-5, ref_video_ 0-3, ref_video_audio_ 0-3
and ref_audio_ 0-3, and the unindexed `ref_video_audio` became `ref_video_audio_0`. A saved workflow
lists the node's inputs explicitly, so this rewrites that list to the live schema order and carries
every link across BY NAME.

It also drops widgets a node no longer has (on 25 Dec 2026, `spark_tau` from the samplers; on 27 Dec
2026, `latent_path` from the canvas node) from the saved values, and gives a widget the node gained
its default in both value lists; its input is listed only once it is linked. ComfyUI restores widget
values by position, so the widget has to go from the named values, the input list and the positional
array together; left in any of them, every later value shifts by one.

Rebuilding from the schema rather than patching in place is what keeps this safe: a link is matched
to the socket it was connected to, never to a position, so nothing can land on the wrong input when
sockets are added or removed. Link-table target slots are rewritten to match the rebuilt input list.

Reports every file (in line, or what it carried and dropped) and refuses to write if any link would
be lost. Run
it with ComfyUI's Python, then reload the workflow:

    python3 scripts/resync_workflows.py [--dry-run] [workflow.json ...]
"""
import argparse
import json
import os
import sys

RENAMES = {"ref_video_audio": "ref_video_audio_0"}
PACK_MODULES = ("sampler_node", "motion_context_node", "nodes", "resolution_node", "runtime_node")

# With no arguments this resyncs the examples shipped in this repository. Pass workflow paths to
# resync your own — a saved workflow lists the node's inputs explicitly, so one written against an
# older socket layout will not match the node until it is rebuilt.
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# The socket type ComfyUI writes for each kind of widget.
WIDGET_SOCKET_TYPES = {"Combo": "COMBO", "Float": "FLOAT", "Int": "INT", "String": "STRING", "Boolean": "BOOLEAN"}
DEFAULT_TARGETS = [os.path.join(REPO, "example_workflow", "TooT-Tela-Spark-Ref2VA.json"),
                   os.path.join(REPO, "example_workflow", "TooT-Tela-Spark-FL2VA.json")]


def _pack_node_classes():
    sys.path.insert(0, os.path.join(REPO, "tests"))
    from _comfy_stubs import load_plugin_module
    for module_name in PACK_MODULES:
        module = load_plugin_module(module_name)
        for value in vars(module).values():
            if (isinstance(value, type) and hasattr(value, "define_schema")
                    and value.__module__ == module.__name__):
                yield value


def node_schemas():
    """Each pack node's real input order, widget order, widget defaults and saved socket types, taken
    from the nodes themselves.

    The input order is the node's declaration order. The editor lists a node's inputs as object_info
    does, required ones before optional ones, so a workflow the editor has saved shows that order
    instead; links are matched by name, so both load.
    """
    schemas = {}
    for node_class in _pack_node_classes():
        schema = node_class.define_schema()
        inputs = schema.inputs or []
        widgets, defaults, types = [], {}, {}
        for port in inputs:
            if port.get("type") in ("Combo", "Float", "Int", "String", "Boolean") and not port.get("force_input"):
                widgets.append(port["id"])
                defaults[port["id"]] = _port_default(port)
                types[port["id"]] = WIDGET_SOCKET_TYPES[port["type"]]
                if port["id"] == "seed":
                    widgets.append("control_after_generate")
        schemas[schema.node_id] = {"inputs": [port["id"] for port in inputs], "widgets": widgets,
                                   "defaults": defaults, "types": types,
                                   "names": {port["id"]: port.get("display_name") or port["id"] for port in inputs}}
    return schemas


def _port_default(port):
    """A widget's default: the one it declares, else the default of its type."""
    if "default" in port:
        return port["default"]
    if port["type"] == "Combo":
        return (port.get("options") or [None])[0]
    return {"String": "", "Boolean": False, "Int": 0, "Float": 0.0}.get(port["type"])


def live_schema():
    """Each pack node's real input order, taken from the nodes themselves."""
    return {node_id: schema["inputs"] for node_id, schema in node_schemas().items()}


def drop_removed_widgets(node, order, widgets=None):
    """Drop named widget values whose input no longer exists or is a socket now, and put the rest in
    schema order. `order` lists the inputs; `widgets`, when given, the ones that are still widgets."""
    named, positional = node.get("widgets_values_named"), node.get("widgets_values")
    dropped = []
    if isinstance(named, dict):
        aligned = isinstance(positional, list) and len(positional) == len(named)
        keep = set(order if widgets is None else widgets) | {"control_after_generate"}
        for name in [key for key in named if key not in keep]:
            index = list(named).index(name)
            del named[name]
            if aligned and index < len(positional):
                del positional[index]
            dropped.append(name)
        rank = {name: index for index, name in enumerate(order)}
        rank["control_after_generate"] = rank.get("seed", -1) + 0.5
        ordered = dict(sorted(named.items(), key=lambda item: rank.get(item[0], len(order))))
        if list(ordered) != list(named):
            named.clear()
            named.update(ordered)
    return dropped


def add_new_widgets(node, order, defaults, widgets=None):
    """Give a widget the node gained its default, in schema order, in both value lists."""
    named, positional = node.get("widgets_values_named"), node.get("widgets_values")
    if not isinstance(named, dict):
        return
    # The positional array is rebuilt from the named values only when it cannot hold a value the named
    # ones lack: same length (the two agree), or shorter (stale). A longer one may carry the user's real
    # value for a widget missing from `named`, which filling in a default would overwrite.
    rebuild = isinstance(positional, list) and len(positional) <= len(named)
    for name in order:
        if name not in named and name in defaults:
            named[name] = defaults[name]
    widgets = [name for name in (order if widgets is None else widgets) if name in named]
    if "control_after_generate" in named and "control_after_generate" not in widgets:
        widgets.insert(widgets.index("seed") + 1 if "seed" in widgets else len(widgets), "control_after_generate")
    ordered = {name: named[name] for name in widgets + [name for name in named if name not in widgets]}
    if list(ordered) != list(named):
        named.clear()
        named.update(ordered)
    if rebuild:
        positional[:] = [named[name] for name in widgets]


def resync_node(node, order, defaults=None, types=None, names=None, widgets=None):
    """Bring one pack node in line with `order`.

    Returns (links carried, widgets dropped), or None when a link sits on a socket that no longer
    exists, in which case the node is left untouched.
    """
    defaults, port_types, names = defaults or {}, types or {}, names or {}
    saved, links = {}, {}
    for entry in node.get("inputs", []):
        original = entry.get("name")
        name = RENAMES.get(original, original)
        saved[name] = (entry, name != original)
        if entry.get("link") is not None:
            links[name] = entry["link"]
    if set(links) - set(order):
        return None

    dropped = drop_removed_widgets(node, order, widgets)
    add_new_widgets(node, order, defaults, widgets)
    rebuilt = []
    for name in order:
        item = saved.get(name)
        if item is None:
            if name in defaults:
                # The editor lists a widget's input only once it is linked, and drops it again when the
                # link goes: its value lives in the two value lists. A workflow saved from the editor
                # therefore holds fewer inputs than this used to write, and is in line all the same.
                continue
            rebuilt.append({"name": name, "type": _default_type(name), "link": None})
            continue
        entry, renamed = item
        if renamed:
            entry["name"] = name
        entry["link"] = links.get(name)
        socket_type = entry.get("type") or port_types.get(name) or _default_type(name)
        if socket_type == "TELA_LORA_STACK":
            socket_type = "TELA_SPARK_LORA_STACK"
        entry["type"] = socket_type
        if name in defaults:
            # ComfyUI saves a widget's input typed and marked; an entry without the marker is a bare socket.
            if entry.get("localized_name") in (None, name):  # missing, or the id an older resync wrote
                entry["localized_name"] = names.get(name, name)
            entry.setdefault("widget", {"name": name})
        rebuilt.append(entry)
    node["inputs"] = rebuilt
    return len(links), dropped


def resync_links(workflow, node):
    """Point every link targeting `node` at the slot of the input that owns its link id."""
    owners = {entry["link"]: (index, entry)
              for index, entry in enumerate(node.get("inputs", []))
              if entry.get("link") is not None}
    node_id = node.get("id")
    for link in workflow.get("links", []):
        if link[3] != node_id or link[0] not in owners:
            continue
        index, entry = owners[link[0]]
        link[4] = index
        if entry.get("type"):
            link[5] = entry["type"]
    # One counter numbers the links of the whole workflow, those inside subgraphs included.
    inner_ids = [link["id"] for subgraph in (workflow.get("definitions") or {}).get("subgraphs", [])
                 for link in subgraph.get("links", [])]
    if workflow.get("links") or inner_ids:
        workflow["last_link_id"] = max([link[0] for link in workflow.get("links", [])] + inner_ids)


def _default_type(name):
    """The socket type for a socket that was not in the saved workflow."""
    if name.startswith("ref_image_") or name.startswith("ref_video_") and "audio" not in name:
        return "IMAGE"
    if name.startswith("ref_audio_") or name.startswith("ref_video_audio_") or name == "source_audio":
        return "AUDIO"
    if name == "samples":
        return "LATENT"
    if name in ("lora_stack", "upscaling_lora_stack"):
        return "TELA_SPARK_LORA_STACK"
    if name in ("prompt", "canvas_latent", "canvas_latent_path", "mask", "refmod", "video_path"):
        return "STRING"
    return ""


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("workflows", nargs="*", default=None,
                        help="workflow JSON files to resync; defaults to this repo's examples")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    schemas = node_schemas()
    changed = 0
    for path in args.workflows or DEFAULT_TARGETS:
        if not os.path.exists(path):
            continue
        workflow = json.loads(open(path, encoding="utf-8").read())
        if "nodes" not in workflow:
            print(f"  skip (API format): {os.path.basename(path)}")
            continue
        before = json.dumps(workflow, sort_keys=True)
        refused = False
        for node in workflow["nodes"]:
            schema = schemas.get(node.get("type"))
            if schema is None:
                continue
            report = resync_node(node, schema["inputs"], schema["defaults"], schema["types"], schema["names"],
                                 schema["widgets"])
            if report is None:
                print(f"  !! {os.path.basename(path)}: {node['type']} has links on sockets that no longer exist; "
                      "left untouched")
                refused = True
                continue
            links, dropped = report
            resync_links(workflow, node)
            print(f"  {os.path.basename(path)}: {node['type']}, {len(schema['inputs'])} inputs, {links} links carried by name"
                  + (f", dropped {', '.join(dropped)}" if dropped else ""))
        name = os.path.basename(path)
        if json.dumps(workflow, sort_keys=True) == before:
            print(f"  {name}: {'left untouched' if refused else 'already in line'}")
            continue
        changed += 1
        if not args.dry_run:
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(json.dumps(workflow, indent=1, ensure_ascii=False) + "\n")
    print(f"\n  {changed} file(s) {'would be ' if args.dry_run else ''}resynced")
    return 0


if __name__ == "__main__":
    sys.exit(main())
