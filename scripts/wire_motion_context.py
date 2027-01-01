#!/usr/bin/env python3
"""Wire the motion-context columns of a saved workflow the way the nodes work together.

    python3 scripts/wire_motion_context.py [--dry-run] [workflow.json ...]

In every workflow that has the motion-context nodes this:
  * links MC: Build Canvas . canvas_latent_path into MC: Build mask and MC: Trim pinned head, so
    they do nothing when it found no canvas. The first clip of a chain, a path whose run has not
    happened yet and the switched-off node then render plain, from the empty latent.
  * links MC: Build Canvas . upscaling_canvas_latent_path into its sampler's Upscaling Canvas Latent,
    so pass 2 pins the previous clip's second-pass latent wherever the canvas feeds pass 1.
  * feeds tail_frames, pin_frames and trim_frames from one Int node — the node already feeding
    `tail_frames` is kept — so the saved video always has exactly the carried head taken off it.
    0 there is a cut: nothing carried, nothing trimmed.
  * feeds both `frames` from whatever feeds the empty latent's length, when there is such a node, so
    a changed duration cannot leave the canvas built for another clip.

A chain has one column per clip. A column is the canvas, mask and trim that serve one sampler, and
only the links say which they are: a loose MC node next to two samplers is reported, not guessed.
The anchor of a chain has a trim and nothing carried; the wiring leaves that trim alone.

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
CANVAS_OUTPUTS = ("canvas_latent_path", "upscaling_canvas_latent_path")
SAMPLERS = ("TelaSparkFL2VASampler", "TelaSparkRef2VASampler")
NUMBER, LENGTH_OWNER = "PrimitiveInt", "EmptyMiniMaxH3LatentAV"
# The Canvas node's widget order, to read a saved value from a workflow that has no named ones.
CANVAS_WIDGETS = ("frames", "tail_frames", "enabled", "geiru_drop", "video_path", "latent_path",
                  "upscaling_latent_path")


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


def columns(workflow):
    """One dict per motion-context column: the canvas, mask and trim that serve one sampler.

    The canvas and the mask are whatever feeds a sampler's `canvas_latent` and `mask`; the trim is
    the MC Trim fed by that sampler's frames. A column with a trim but neither canvas nor mask (the
    anchor of a chain) is still its clip's column, so loose nodes beside it are reported and not
    guessed; the wiring itself leaves it alone. MC nodes wired to no sampler are a column of the
    workflow's only sampler, as a single column just dropped on the canvas still is. Beside two
    samplers a loose node could belong to either, so it is reported instead of guessed.
    """
    nodes = workflow["nodes"]
    found, placed = [], set()
    for sampler in (node for node in nodes if node["type"] in SAMPLERS):
        column = dict(canvas=None, mask=None, trim=None, sampler=sampler)
        for role, name in (("canvas", "canvas_latent"), ("mask", "mask")):
            source = fed(workflow, sampler, name)
            column[role] = source[0] if source else None
        for trim in (node for node in nodes if node["type"] == TRIM):
            source = fed(workflow, trim, "images")
            if source and source[0] is sampler:
                column["trim"] = trim
        if any(column[role] for role in ("canvas", "mask", "trim")):
            placed.update(column[role]["id"] for role in ("canvas", "mask", "trim") if column[role])
            found.append(column)
    loose = [node for node in nodes if node["type"] in (CANVAS, MASK, TRIM) and node["id"] not in placed]
    if loose:
        # Only a sampler that already owns part of a column can claim a loose node; a sampler with
        # no motion-context nodes at all (a plain clip) never makes the choice ambiguous.
        samplers = [node for node in nodes if node["type"] in SAMPLERS]
        if len(found) > 1 or (not found and len(samplers) != 1):
            raise ValueError(
                f"{len(loose)} motion-context node(s) are wired to no sampler (MC: Build Canvas, MC: Build "
                "mask, MC: Trim pinned head). Link each MC: Build Canvas output into its sampler's "
                "canvas_latent and each trim's images to that sampler's frames, then run this again.")
        if found:
            column = found[0]
        else:
            column = {"canvas": None, "mask": None, "trim": None, "sampler": samplers[0]}
            found.append(column)
        for role, kind in (("canvas", CANVAS), ("mask", MASK), ("trim", TRIM)):
            column[role] = column[role] or next((node for node in loose if node["type"] == kind), None)
    return found


def free_spot(workflow, size, start):
    """A position for a new node of `size` near `start` that overlaps no node: left of it, then below."""
    boxes = [(node["pos"][0], node["pos"][1],
              node["pos"][0] + node.get("size", [140, 80])[0], node["pos"][1] + node.get("size", [140, 80])[1])
             for node in workflow["nodes"]]
    for row in range(8):
        for column in range(8):
            x, y = start[0] - column * (size[0] + 40), start[1] + row * (size[1] + 40)
            if not any(x < box[2] and box[0] < x + size[0] and y < box[3] and box[1] < y + size[1] for box in boxes):
                return [x, y]
    raise ValueError("no free spot for the carried-frames node near the canvas")


def wire(workflow):
    """Rewire a workflow's motion-context columns in place.

    Returns what it wired, [] when everything was already wired, or None when the workflow has no
    MC: Build Canvas.
    """
    if not any(node["type"] == CANVAS for node in workflow["nodes"]):
        return None
    # The anchor of a chain has a trim but nothing carried: with no canvas wired, MC Trim trims the
    # head by `trim_frames` too, so wiring the carried number into it would cut a clip that pinned none.
    columns_ = [column for column in columns(workflow) if column["canvas"] or column["mask"]]
    if any(column["canvas"] and not (column["mask"] and column["trim"]) for column in columns_):
        raise ValueError("the workflow has MC: Build Canvas but not the mask and trim nodes")
    followers = [node for column in columns_ for node in (column["mask"], column["trim"]) if node]
    if not all(any(entry.get("name") == "canvas_latent_path" for entry in node["inputs"]) for node in followers):
        raise ValueError("run scripts/resync_workflows.py on this workflow first: the mask and trim nodes "
                         "do not list canvas_latent_path yet")

    canvases = [column["canvas"] for column in columns_ if column["canvas"]]
    carried = next((source for canvas in canvases if (source := fed(workflow, canvas, "tail_frames"))), None)
    if carried is None:
        canvas = canvases[0]
        named, positional = canvas.get("widgets_values_named") or {}, canvas.get("widgets_values") or []
        tail = CANVAS_WIDGETS.index("tail_frames")
        number = {
            "id": max(int(node["id"]) for node in workflow["nodes"]) + 1, "type": NUMBER,
            "pos": free_spot(workflow, [300, 90], canvas["pos"]), "size": [300, 90], "flags": {},
            "order": canvas.get("order", 0), "mode": 0,
            "title": "MC: carried frames (0 = a cut)",
            "inputs": [{"localized_name": "value", "name": "value", "type": "INT", "widget": {"name": "value"}, "link": None}],
            "outputs": [{"localized_name": "INT", "name": "INT", "type": "INT", "slot_index": 0, "links": []}],
            "properties": {"Node name for S&R": NUMBER},
            "widgets_values": [named.get("tail_frames", positional[tail] if len(positional) > tail else 22)],
        }
        workflow["nodes"].append(number)
        carried = (number, 0)

    wired = []
    length = next((fed(workflow, node, "length") for node in workflow["nodes"]
                   if node["type"] == LENGTH_OWNER), None)
    for column in columns_:
        canvas, mask, trim, sampler = (column[role] for role in ("canvas", "mask", "trim", "sampler"))
        for target in (mask, trim):
            if target and canvas and _link(workflow, canvas, 0, target, "canvas_latent_path", "STRING"):
                wired.append(f"{target['type'].removeprefix('TelaSparkMotionContext')}.canvas_latent_path <- Canvas")
        # Pass 2 pins the previous clip's second-pass latent wherever this canvas feeds pass 1. A
        # workflow saved before the second output has no slot for it yet.
        if canvas and sampler and (fed(workflow, sampler, "canvas_latent") or (None,))[0] is canvas:
            while len(canvas["outputs"]) < len(CANVAS_OUTPUTS):
                canvas["outputs"].append({"name": CANVAS_OUTPUTS[len(canvas["outputs"])], "type": "STRING",
                                          "slot_index": len(canvas["outputs"]), "links": []})
            if _link(workflow, canvas, 1, sampler, "upscaling_canvas_latent", "STRING"):
                wired.append(f"{sampler['type'].removeprefix('TelaSpark')}.upscaling_canvas_latent <- Canvas")
        for target, name in ((canvas, "tail_frames"), (mask, "pin_frames"), (trim, "trim_frames")):
            if target and _link(workflow, carried[0], carried[1], target, name, "INT", widget=True):
                wired.append(f"{target['type'].removeprefix('TelaSparkMotionContext')}.{name} <- one Int node")
        if length is not None:
            for target in (canvas, mask):
                if target and _link(workflow, length[0], length[1], target, "frames", "INT", widget=True):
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
