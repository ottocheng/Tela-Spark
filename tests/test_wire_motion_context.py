"""Tests for scripts/wire_motion_context.py: the MC column of a saved workflow, wired by one command."""
import copy
import importlib.util
import json
import pathlib
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("wire_motion_context", ROOT / "scripts" / "wire_motion_context.py")
wire_motion_context = importlib.util.module_from_spec(spec)
spec.loader.exec_module(wire_motion_context)


def mc_workflow():
    """The MC column as a saved workflow carries it before wiring: three widgets that must agree by hand,
    and a clip length only the empty latent knows."""
    return {
        "last_link_id": 6,
        "nodes": [
            {"id": 1, "type": "ComfyMathExpression", "pos": [0, 0], "inputs": [], "widgets_values": ["a"],
             "outputs": [{"name": "FLOAT", "type": "FLOAT", "links": []},
                         {"name": "INT", "type": "INT", "slot_index": 1, "links": [1]}]},
            {"id": 2, "type": "EmptyMiniMaxH3LatentAV", "pos": [0, 0], "widgets_values": ["16:9", 2, 90],
             "inputs": [{"name": "length", "type": "INT", "widget": {"name": "length"}, "link": 1}],
             "outputs": [{"name": "LATENT", "type": "LATENT", "links": [2]}]},
            {"id": 14, "type": "TelaSparkMotionContextCanvasLatent", "pos": [400, 0], "order": 3,
             "widgets_values_named": {"frames": 90, "tail_frames": 16, "enabled": True, "geiru_drop": False, "video_path": ""},
             "inputs": [{"name": "frames", "type": "INT", "link": None},
                        {"name": "tail_frames", "type": "INT", "link": None},
                        {"name": "enabled", "type": "BOOLEAN", "link": 6},
                        {"name": "geiru_drop", "type": "BOOLEAN", "link": None},
                        {"name": "video_path", "type": "STRING", "link": None}],
             "outputs": [{"name": "canvas_latent_path", "type": "STRING", "slot_index": 0, "links": [3]}]},
            {"id": 15, "type": "TelaSparkMotionContextMask", "pos": [400, 200], "order": 4, "widgets_values": [90, 16, True],
             "inputs": [{"name": "frames", "type": "INT", "link": None},
                        {"name": "pin_frames", "type": "INT", "link": None},
                        {"name": "enabled", "type": "BOOLEAN", "widget": {"name": "enabled"}, "link": 5},
                        {"name": "canvas_latent_path", "type": "STRING", "link": None}],
             "outputs": [{"name": "mask_path", "type": "STRING", "links": [4]}]},
            {"id": 16, "type": "TelaSparkMotionContextTrim", "pos": [700, 200], "order": 5, "widgets_values": [16, True],
             "inputs": [{"name": "images", "type": "IMAGE", "link": 2},
                        {"name": "trim_frames", "type": "INT", "link": None},
                        {"name": "audio", "type": "AUDIO", "link": None},
                        {"name": "enabled", "type": "BOOLEAN", "widget": {"name": "enabled"}, "link": 5},
                        {"name": "canvas_latent_path", "type": "STRING", "link": None}],
             "outputs": [{"name": "images", "type": "IMAGE", "links": []},
                         {"name": "audio", "type": "AUDIO", "links": []}]},
            {"id": 19, "type": "PrimitiveBoolean", "pos": [0, 400], "order": 0, "widgets_values": [True],
             "inputs": [{"name": "value", "type": "BOOLEAN", "widget": {"name": "value"}, "link": None}],
             "outputs": [{"name": "BOOLEAN", "type": "BOOLEAN", "slot_index": 0, "links": [5, 6]}]},
            {"id": 10, "type": "TelaSparkRef2VASampler", "pos": [700, 0], "order": 6, "widgets_values": [],
             "inputs": [{"name": "samples", "type": "LATENT", "link": 2},
                        {"name": "canvas_latent", "type": "STRING", "link": 3},
                        {"name": "mask", "type": "STRING", "link": 4}],
             "outputs": []},
        ],
        "links": [[1, 1, 1, 2, 0, "INT"], [2, 2, 0, 10, 0, "LATENT"], [3, 14, 0, 10, 1, "STRING"],
                  [4, 15, 0, 10, 2, "STRING"], [5, 19, 0, 15, 2, "BOOLEAN"], [6, 19, 0, 14, 2, "BOOLEAN"]],
    }


def fed(workflow, node_id, name):
    nodes = {node["id"]: node for node in workflow["nodes"]}
    node = nodes[node_id]
    entry = next(e for e in node["inputs"] if e["name"] == name)
    if entry.get("link") is None:
        return None
    link = next(l for l in workflow["links"] if l[0] == entry["link"])
    return nodes[link[1]], link[2]


def two_column_workflow():
    """The MC column twice: each canvas and mask wired into its own sampler, each trim fed by its
    sampler, and each sampler listing the pass-2 canvas socket."""
    workflow = mc_workflow()
    for column, (canvas_id, mask_id, trim_id, sampler_id) in enumerate(((14, 15, 16, 10), (114, 115, 116, 110))):
        if column:
            for node_id, new_id in zip((14, 15, 16, 10), (canvas_id, mask_id, trim_id, sampler_id)):
                clone = copy.deepcopy(next(n for n in workflow["nodes"] if n["id"] == node_id))
                clone["id"] = new_id
                clone["inputs"] = [dict(entry, link=None) for entry in clone["inputs"]]
                clone["outputs"] = [dict(output, links=[]) for output in clone.get("outputs", [])]
                workflow["nodes"].append(clone)
        nodes = {node["id"]: node for node in workflow["nodes"]}
        canvas, mask, trim, sampler = nodes[canvas_id], nodes[mask_id], nodes[trim_id], nodes[sampler_id]
        canvas["outputs"] = [{"name": "canvas_latent_path", "type": "STRING", "slot_index": 0, "links": []},
                             {"name": "upscaling_canvas_latent_path", "type": "STRING", "slot_index": 1, "links": []}]
        sampler["outputs"] = [{"name": "video_latent", "type": "LATENT", "slot_index": 0, "links": []},
                              {"name": "audio", "type": "AUDIO", "slot_index": 1, "links": []},
                              {"name": "images", "type": "IMAGE", "slot_index": 2, "links": []}]
        sampler["inputs"] = [entry for entry in sampler["inputs"] if entry["name"] != "upscaling_canvas_latent"] + [
            {"name": "upscaling_canvas_latent", "type": "STRING", "link": None}]
        next_link = max(link[0] for link in workflow["links"]) + 1
        for source, slot, target, name in ((canvas, 0, sampler, "canvas_latent"), (mask, 0, sampler, "mask"),
                                           (sampler, 2, trim, "images")):
            entry = next(e for e in target["inputs"] if e["name"] == name)
            old = entry.get("link")
            if old is not None:
                workflow["links"] = [link for link in workflow["links"] if link[0] != old]
                for node in workflow["nodes"]:
                    for output in node.get("outputs", []):
                        if old in (output.get("links") or []):
                            output["links"].remove(old)
            workflow["links"].append([next_link, source["id"], slot, target["id"],
                                      target["inputs"].index(entry), entry["type"]])
            entry["link"] = next_link
            source["outputs"][slot]["links"].append(next_link)
            next_link += 1
    workflow["last_link_id"] = next_link - 1
    return workflow


class WireMotionContextTest(unittest.TestCase):
    def test_mask_and_trim_follow_the_canvas_and_one_number_carries_pins_and_trims(self):
        workflow = mc_workflow()
        wired = wire_motion_context.wire(workflow)
        self.assertTrue(wired, "the first run reports what it wired")
        for node_id in (15, 16):
            source, slot = fed(workflow, node_id, "canvas_latent_path")
            self.assertEqual((source["id"], slot), (14, 0), f"node {node_id} follows the Canvas node's output")
        number, slot = fed(workflow, 14, "tail_frames")
        self.assertEqual((number["type"], slot, number["widgets_values"]), ("PrimitiveInt", 0, [16]),
                         "the carried-frames number is the canvas node's own tail_frames, on one Int node")
        for node_id, name in ((14, "tail_frames"), (15, "pin_frames"), (16, "trim_frames")):
            self.assertEqual(fed(workflow, node_id, name), (number, 0), f"{name} comes from the same number")
        entry = next(e for e in next(n for n in workflow["nodes"] if n["id"] == 16)["inputs"] if e["name"] == "trim_frames")
        self.assertEqual(entry["widget"], {"name": "trim_frames"}, "a linked widget keeps its widget name")
        for node_id in (14, 15):
            source, slot = fed(workflow, node_id, "frames")
            self.assertEqual((source["id"], slot), (1, 1), f"node {node_id}.frames comes from what feeds the latent's length")

    def test_wiring_keeps_every_existing_link_and_can_be_repeated(self):
        workflow = mc_workflow()
        before = copy.deepcopy(workflow["links"])
        wire_motion_context.wire(workflow)
        self.assertEqual(workflow["links"][:len(before)], before, "no existing link was touched")
        ids = [link[0] for link in workflow["links"]]
        self.assertEqual(len(ids), len(set(ids)), "link ids stay unique")
        self.assertEqual(workflow["last_link_id"], max(ids))
        for link in workflow["links"]:                 # every link still agrees with the input that owns it
            nodes = {node["id"]: node for node in workflow["nodes"]}
            self.assertEqual(nodes[link[3]]["inputs"][link[4]]["link"], link[0])
            self.assertIn(link[0], nodes[link[1]]["outputs"][link[2]]["links"])
        snapshot = json.dumps(workflow, sort_keys=True)
        self.assertEqual(wire_motion_context.wire(workflow), [], "a second run has nothing left to wire")
        self.assertEqual(json.dumps(workflow, sort_keys=True), snapshot)
        self.assertGreaterEqual(workflow["last_node_id"], max(node["id"] for node in workflow["nodes"]),
                                "the editor allocates ids from last_node_id: a node above it collides with the next one added")

    def test_a_workflow_wired_before_the_counter_was_kept_is_repaired(self):
        workflow = mc_workflow()
        wire_motion_context.wire(workflow)
        workflow["last_node_id"] = 6
        links = json.dumps(workflow["links"], sort_keys=True)
        report = wire_motion_context.wire(workflow)
        self.assertEqual(workflow["last_node_id"], max(node["id"] for node in workflow["nodes"]))
        self.assertTrue(any("last_node_id" in line for line in report), "the repair is reported, so the file is written")
        self.assertEqual(json.dumps(workflow["links"], sort_keys=True), links, "no wire is touched")

    def test_a_wire_from_elsewhere_on_one_of_these_inputs_is_replaced(self):
        workflow = mc_workflow()
        mask = next(node for node in workflow["nodes"] if node["id"] == 15)
        switch = next(node for node in workflow["nodes"] if node["id"] == 19)
        pin = next(entry for entry in mask["inputs"] if entry["name"] == "pin_frames")
        workflow["links"].append([7, 19, 0, 15, 1, "BOOLEAN"])
        pin["link"] = 7
        switch["outputs"][0]["links"].append(7)
        wire_motion_context.wire(workflow)
        number, slot = fed(workflow, 15, "pin_frames")
        self.assertEqual((number["type"], slot), ("PrimitiveInt", 0))
        self.assertNotIn(7, [link[0] for link in workflow["links"]], "the old wire is gone from the link table")
        self.assertNotIn(7, switch["outputs"][0]["links"], "and from the output that used to carry it")
        self.assertNotEqual(pin["link"], 7)

    def test_the_carried_number_comes_from_the_positional_widget_when_there_are_no_named_values(self):
        workflow = mc_workflow()
        canvas = next(node for node in workflow["nodes"] if node["id"] == 14)
        canvas.pop("widgets_values_named")
        canvas["widgets_values"] = [90, 39, True, False, ""]
        wire_motion_context.wire(workflow)
        number, _slot = fed(workflow, 14, "tail_frames")
        self.assertEqual(number["widgets_values"], [39], "not the default 22")

    def test_each_column_is_wired_by_the_sampler_it_feeds(self):
        # A chain has one motion-context column per clip, and only the links say which canvas, mask
        # and trim belong to which sampler. The pass-2 canvas follows the pass-1 one into the sampler.
        workflow = two_column_workflow()
        wired = wire_motion_context.wire(workflow)
        self.assertTrue(wired, "the first run reports what it wired")
        numbers = []
        for canvas_id, mask_id, trim_id, sampler_id in ((14, 15, 16, 10), (114, 115, 116, 110)):
            for follower_id in (mask_id, trim_id):
                source, slot = fed(workflow, follower_id, "canvas_latent_path")
                self.assertEqual((source["id"], slot), (canvas_id, 0), f"node {follower_id} follows its canvas")
            source, slot = fed(workflow, sampler_id, "upscaling_canvas_latent")
            self.assertEqual((source["id"], slot), (canvas_id, 1), f"sampler {sampler_id} gets its pass-2 canvas")
            for node_id, name in ((canvas_id, "tail_frames"), (mask_id, "pin_frames"), (trim_id, "trim_frames")):
                numbers.append(fed(workflow, node_id, name)[0]["id"])
            for node_id in (canvas_id, mask_id):
                self.assertEqual(fed(workflow, node_id, "frames")[0]["id"], 1, "the clip length feeds every column")
        self.assertEqual(len(set(numbers)), 1, "one Int node carries, pins and trims every clip")
        self.assertEqual(wire_motion_context.wire(workflow), [], "a second run has nothing left to wire")

    def test_unwired_nodes_beside_two_samplers_are_reported_not_guessed(self):
        # With two clips on the canvas a loose MC node could belong to either: say so instead of
        # wiring it into the wrong one.
        workflow = two_column_workflow()
        stray = copy.deepcopy(next(n for n in workflow["nodes"] if n["id"] == 114))
        stray["id"] = 214
        stray["inputs"] = [dict(entry, link=None) for entry in stray["inputs"]]
        stray["outputs"] = [dict(output, links=[]) for output in stray["outputs"]]
        workflow["nodes"].append(stray)
        with self.assertRaisesRegex(ValueError, "canvas_latent"):
            wire_motion_context.wire(workflow)

    def test_a_trim_without_a_canvas_is_left_alone(self):
        # The anchor of a chain carries nothing. Its trim only drops the tail at the seam, and with no
        # canvas wired the node trims `trim_frames` off the head as well, so wiring the carried number
        # into it took 22 frames off a clip that had pinned none.
        workflow = two_column_workflow()
        workflow["nodes"] = [node for node in workflow["nodes"] if node["id"] not in (14, 15)]
        workflow["links"] = [link for link in workflow["links"] if link[1] not in (14, 15)]
        sampler = next(node for node in workflow["nodes"] if node["id"] == 10)
        for entry in sampler["inputs"]:
            if entry["name"] in ("canvas_latent", "mask"):
                entry["link"] = None
        anchor_trim = next(node for node in workflow["nodes"] if node["id"] == 16)
        self.assertEqual(fed(workflow, 16, "images")[0]["id"], 10, "the anchor's trim still takes its clip's frames")
        for entry in anchor_trim["inputs"]:
            if entry["name"] != "images":
                entry["link"] = None
        before = json.dumps(anchor_trim, sort_keys=True)
        self.assertTrue(wire_motion_context.wire(workflow))
        self.assertEqual(json.dumps(anchor_trim, sort_keys=True), before, "nothing is wired into the anchor's trim")
        self.assertIsNone(fed(workflow, 16, "trim_frames"))
        self.assertIsNotNone(fed(workflow, 116, "trim_frames"), "a continuation's trim still follows the number")

    def test_a_single_column_whose_trim_is_wired_but_whose_canvas_is_not_is_still_wired(self):
        # The usual way a column arrives: the nodes are dropped on the canvas and only the trim's
        # frames are connected. The loose canvas and mask must still be claimed by that clip.
        workflow = two_column_workflow()
        workflow["nodes"] = [node for node in workflow["nodes"] if node["id"] not in (110, 114, 115, 116)]
        workflow["links"] = [link for link in workflow["links"] if link[1] not in (110, 114, 115, 116) and link[3] not in (110, 114, 115, 116)]
        for node in workflow["nodes"]:
            for entry in node.get("inputs", []):
                if entry.get("link") is not None and not any(link[0] == entry["link"] for link in workflow["links"]):
                    entry["link"] = None
            for output in node.get("outputs", []):
                output["links"] = [i for i in (output.get("links") or []) if any(link[0] == i for link in workflow["links"])]
        sampler = next(node for node in workflow["nodes"] if node["id"] == 10)
        for entry in sampler["inputs"]:
            if entry["name"] in ("canvas_latent", "mask"):
                entry["link"] = None
        self.assertEqual(fed(workflow, 16, "images")[0]["id"], 10, "the trim takes the sampler's frames")
        self.assertTrue(wire_motion_context.wire(workflow))
        self.assertEqual(fed(workflow, 15, "canvas_latent_path")[0]["id"], 14, "the loose mask follows the loose canvas")
        self.assertIsNotNone(fed(workflow, 14, "tail_frames"))

    def test_a_loose_node_beside_an_anchor_is_still_reported(self):
        # Two clips: one full column and one anchor (a trim, nothing carried), plus a canvas wired to
        # nothing. It could only belong to the anchor, so it is reported rather than dropped or guessed.
        workflow = two_column_workflow()
        workflow["nodes"] = [node for node in workflow["nodes"] if node["id"] != 115]
        workflow["links"] = [link for link in workflow["links"] if link[1] not in (114, 115) and link[3] not in (114, 115)]
        for node in workflow["nodes"]:
            for entry in node.get("inputs", []):
                if entry.get("link") is not None and not any(link[0] == entry["link"] for link in workflow["links"]):
                    entry["link"] = None
            for output in node.get("outputs", []):
                output["links"] = [i for i in (output.get("links") or []) if any(link[0] == i for link in workflow["links"])]
        with self.assertRaisesRegex(ValueError, "wired to no sampler"):
            wire_motion_context.wire(workflow)

    def test_the_save_latent_node_is_kept(self):
        # MC: Save clip latent is the only latent writer on a one-pass render, so it stays, links and all.
        workflow = mc_workflow()
        workflow["nodes"].append({"id": 20, "type": "TelaSparkRef2VASampler", "pos": [0, 0], "inputs": [],
                                  "outputs": [{"name": "video_latent", "type": "LATENT", "slot_index": 0, "links": [9]}]})
        workflow["nodes"].append({"id": 17, "type": "TelaSparkMotionContextSaveLatent", "pos": [0, 0],
                                  "inputs": [{"name": "latent", "type": "LATENT", "link": 9}],
                                  "outputs": [], "widgets_values": ["mc/latent"]})
        workflow["links"].append([9, 20, 0, 17, 0, "LATENT"])
        wired = wire_motion_context.wire(workflow)
        self.assertFalse(any("Save clip latent" in line for line in wired))
        self.assertIn(17, [node["id"] for node in workflow["nodes"]])
        self.assertIn([9, 20, 0, 17, 0, "LATENT"], workflow["links"])

    def test_a_canvas_saved_with_one_output_gains_the_pass_2_output(self):
        # Every workflow saved before the second canvas output exists has a canvas with one output.
        # The wiring adds the output it links instead of failing on the missing slot.
        workflow = mc_workflow()
        sampler = next(node for node in workflow["nodes"] if node["id"] == 10)
        sampler["inputs"].append({"name": "upscaling_canvas_latent", "type": "STRING", "link": None})
        canvas = next(node for node in workflow["nodes"] if node["id"] == 14)
        self.assertEqual(len(canvas["outputs"]), 1)
        wired = wire_motion_context.wire(workflow)
        self.assertTrue(any("upscaling_canvas_latent" in line for line in wired))
        self.assertEqual([output["name"] for output in canvas["outputs"]],
                         ["canvas_latent_path", "upscaling_canvas_latent_path"])
        self.assertEqual((fed(workflow, 10, "upscaling_canvas_latent")[0]["id"], fed(workflow, 10, "upscaling_canvas_latent")[1]),
                         (14, 1))

    def test_the_carried_number_node_lands_on_a_free_spot(self):
        # The node used to be put 430 px left of the canvas whatever stood there: in the shipped
        # example that was on top of the Prompt node.
        workflow = mc_workflow()
        prompt = {"id": 21, "type": "PrimitiveStringMultiline", "pos": [-30, 0], "size": [315, 320], "inputs": [],
                  "outputs": [], "widgets_values": [""]}
        workflow["nodes"].append(prompt)
        wire_motion_context.wire(workflow)
        number = fed(workflow, 14, "tail_frames")[0]
        x, y = number["pos"]
        width, height = number["size"]
        self.assertFalse(x < -30 + 315 and -30 < x + width and y < 320 and 0 < y + height, number["pos"])

    def test_a_workflow_without_the_canvas_node_is_left_alone(self):
        workflow = mc_workflow()
        workflow["nodes"] = [node for node in workflow["nodes"] if node["id"] != 14]
        snapshot = json.dumps(workflow, sort_keys=True)
        self.assertIsNone(wire_motion_context.wire(workflow))
        self.assertEqual(json.dumps(workflow, sort_keys=True), snapshot)

    def test_nodes_that_do_not_list_the_follow_input_yet_are_reported_not_patched(self):
        workflow = mc_workflow()
        mask = next(node for node in workflow["nodes"] if node["id"] == 15)
        mask["inputs"] = [entry for entry in mask["inputs"] if entry["name"] != "canvas_latent_path"]
        with self.assertRaisesRegex(ValueError, "resync_workflows"):
            wire_motion_context.wire(workflow)


if __name__ == "__main__":
    unittest.main()
