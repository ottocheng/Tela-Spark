#!/usr/bin/env python3
"""Wire the motion-context column of a saved workflow the way the nodes work together.

    python3 scripts/wire_motion_context.py [--dry-run] [workflow.json ...]

In every workflow that has the three motion-context nodes this:
  * links MC: Build Canvas . canvas_latent_path into MC: Build mask and MC: Trim pinned head, so
    they do nothing when it found no canvas. The first clip of a chain, a path whose run has not
    happened yet and the switched-off node then all render plain, from the empty latent.
  * feeds tail_frames, pin_frames and trim_frames from one Int node — the node already feeding
    `tail_frames` is kept — so the saved video always has exactly the carried head taken off it.
    0 there is a cut: nothing carried, nothing trimmed.
  * feeds both `frames` from whatever feeds the empty latent's length, when there is such a node, so
    a changed duration cannot leave the canvas built for another clip.
  * takes MC: Save clip latent out of a workflow saved with it, together with its links, on the
    nodes that fed it and on those it fed: the canvas is built from the previous clip's video
    (`video_path`) and nothing saves a latent.

Wires are matched by input name; one of these inputs already wired from elsewhere is re-wired here.
The editor's node counter (`last_node_id`) is kept above every node id. The nodes have to list the
inputs they have now, so run scripts/resync_workflows.py on an older workflow first. With no
arguments this wires the examples shipped in this repository.
"""
import argparse
import json
import os

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_TARGETS = [os.path.join(REPO, "example_workflow", "TooT-Tela-Spark-Ref2VA.json"),
                   os.path.join(REPO, "example_workflow", "TooT-Tela-Spark-FL2VA.json")]

CANVAS, MASK, TRIM = "TelaSparkMotionContextCanvasLatent", "TelaSparkMotionContextMask", "TelaSparkMotionContextTrim"
SAVE_LATENT = "TelaSparkMotionContextSaveLatent"
NUMBER, LENGTH_OWNER = "PrimitiveInt", "EmptyMiniMaxH3LatentAV"
# The Canvas node's widget order, to read a saved value from a workflow that has no named ones.
CANVAS_WIDGETS = ("frames", "tail_frames", "enabled", "geiru_drop", "video_path")


def fed(workflow, node, name):
    """The (node, slot) whose output feeds `node`'s input `name`, or None."""
    entry = next((e for e in node.get("inputs", []) if e.get("name") == name), None)
    if entry is None or entry.get("link") is None:
        return None
    link = next((l for l in workflow["links"] if l[0] == entry["link"]), None)
    if link is None:
        return None
    return next(n for n in workflow["nodes"] if n["id"] == link[1]), link[2]


def _link(workflow, source, slot, target, name, kind, widget=False):
    """Wire `source`'s output `slot` into `target`'s input `name`, replacing a wire that came from elsewhere."""
    entry = next((e for e in target["inputs"] if e.get("name") == name), None)
    if entry is None:
        return False
    links = workflow.setdefault("links", [])
    old = next((l for l in links if l[0] == entry.get("link")), None)
    if old and old[1] == source["id"] and old[2] == slot:
        return False
    if old:
        links.remove(old)
        for node in workflow["nodes"]:
            for output in node.get("outputs", []):
                if old[0] in (output.get("links") or []):
                    output["links"].remove(old[0])
    workflow["last_link_id"] = max([int(l[0]) for l in links] + [int(workflow.get("last_link_id", 0))]) + 1
    new = workflow["last_link_id"]
    links.append([new, source["id"], slot, target["id"], target["inputs"].index(entry), kind])
    entry["link"], entry["type"] = new, kind
    if widget:
        entry["widget"] = {"name": name}
    source["outputs"][slot].setdefault("links", []).append(new)
    return True


def _drop_save_latent(workflow):
    """MC: Save clip latent is gone — the canvas comes from the previous clip's video — so take the
    node out of a workflow saved with it, with the links that fed it."""
    gone = {node["id"] for node in workflow["nodes"] if node["type"] == SAVE_LATENT}
    if not gone:
        return []
    cut = {link[0] for link in workflow["links"] if link[1] in gone or link[3] in gone}
    workflow["nodes"] = [node for node in workflow["nodes"] if node["id"] not in gone]
    workflow["links"] = [link for link in workflow["links"] if link[0] not in cut]
    for node in workflow["nodes"]:
        for output in node.get("outputs", []):
            if output.get("links"):
                output["links"] = [i for i in output["links"] if i not in cut]
        for entry in node.get("inputs", []):
            if entry.get("link") in cut:
                entry["link"] = None
    return ["MC: Save clip latent removed: the canvas comes from the previous clip's video"]


def wire(workflow):
    """Rewire one workflow's motion-context column in place.

    Returns what it wired, [] when everything was already wired, or None when the workflow has no
    MC: Build Canvas.
    """
    column = {node["type"]: node for node in workflow["nodes"] if node["type"] in (CANVAS, MASK, TRIM)}
    if CANVAS not in column:
        return _drop_save_latent(workflow) or None
    wired = _drop_save_latent(workflow)
    canvas = column[CANVAS]
    if MASK not in column or TRIM not in column:
        raise ValueError("the workflow has MC: Build Canvas but not the mask and trim nodes")
    mask, trim = column[MASK], column[TRIM]
    if not all(any(e.get("name") == "canvas_latent_path" for e in n["inputs"]) for n in (mask, trim)):
        raise ValueError("run scripts/resync_workflows.py on this workflow first: the mask and trim nodes "
                         "do not list canvas_latent_path yet")

    carried = fed(workflow, canvas, "tail_frames")
    if carried is None:
        named, positional = canvas.get("widgets_values_named") or {}, canvas.get("widgets_values") or []
        tail = CANVAS_WIDGETS.index("tail_frames")
        number = {
            "id": max(int(node["id"]) for node in workflow["nodes"]) + 1, "type": NUMBER,
            "pos": [canvas["pos"][0] - 430, canvas["pos"][1]], "size": [300, 90], "flags": {},
            "order": canvas.get("order", 0), "mode": 0,
            "title": "MC: carried frames (0 = a cut)",
            "inputs": [{"localized_name": "value", "name": "value", "type": "INT", "widget": {"name": "value"}, "link": None}],
            "outputs": [{"localized_name": "INT", "name": "INT", "type": "INT", "slot_index": 0, "links": []}],
            "properties": {"Node name for S&R": NUMBER},
            "widgets_values": [named.get("tail_frames", positional[tail] if len(positional) > tail else 22)],
        }
        workflow["nodes"].append(number)
        carried = (number, 0)

    for target in (mask, trim):
        if _link(workflow, canvas, 0, target, "canvas_latent_path", "STRING"):
            wired.append(f"{target['type'].removeprefix('TelaSparkMotionContext')}.canvas_latent_path <- Canvas")
    for target, name in ((canvas, "tail_frames"), (mask, "pin_frames"), (trim, "trim_frames")):
        if _link(workflow, carried[0], carried[1], target, name, "INT", widget=True):
            wired.append(f"{target['type'].removeprefix('TelaSparkMotionContext')}.{name} <- one Int node")
    length = next((fed(workflow, node, "length") for node in workflow["nodes"]
                   if node["type"] == LENGTH_OWNER), None)
    if length is not None:
        for target in (canvas, mask):
            if _link(workflow, length[0], length[1], target, "frames", "INT", widget=True):
                wired.append(f"{target['type'].removeprefix('TelaSparkMotionContext')}.frames <- the clip length")
    highest = max(int(node["id"]) for node in workflow["nodes"])
    if int(workflow.get("last_node_id", 0)) < highest:
        workflow["last_node_id"] = highest
        wired.append(f"last_node_id raised to {highest}")
    return wired


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("workflows", nargs="*", default=None,
                        help="workflow JSON files to wire; defaults to this repo's examples")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    changed = 0
    for path in args.workflows or DEFAULT_TARGETS:
        if not os.path.exists(path):
            continue
        workflow = json.loads(open(path, encoding="utf-8").read())
        if "nodes" not in workflow:
            print(f"  skip (API format): {os.path.basename(path)}")
            continue
        wired = wire(workflow)
        name = os.path.basename(path)
        if wired is None:
            print(f"  {name}: no motion-context column, left as it is")
            continue
        for line in wired:
            print(f"  {name}: {line}")
        if not wired:
            print(f"  {name}: already wired")
            continue
        changed += 1
        if not args.dry_run:
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(json.dumps(workflow, indent=1, ensure_ascii=False) + "\n")
    print(f"\n  {changed} file(s) {'would be ' if args.dry_run else ''}wired")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
