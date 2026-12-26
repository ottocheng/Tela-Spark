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

    def test_the_obsolete_save_latent_node_is_removed_with_its_links(self):
        # The canvas comes from the previous clip's video now; a workflow saved with the latent-carry
        # pack still has MC: Save clip latent fed from the sampler's first output.
        workflow = mc_workflow()
        workflow["nodes"].append({"id": 20, "type": "TelaSparkRef2VASampler", "pos": [0, 0], "inputs": [],
                                  "outputs": [{"name": "video_latent", "type": "LATENT", "slot_index": 0, "links": [8, 9]}]})
        workflow["nodes"].append({"id": 99, "type": "CreateVideo", "pos": [0, 0],
                                  "inputs": [{"name": "video", "type": "VIDEO", "link": 8}], "outputs": []})
        # A workflow that also wired the Save node's output on keeps a dangling link id unless that
        # link goes too, and resync then refuses the target node for ever.
        workflow["nodes"].append({"id": 18, "type": "String", "pos": [0, 0],
                                  "inputs": [{"name": "string", "type": "STRING", "link": 10}], "outputs": []})
        workflow["nodes"].append({"id": 17, "type": "TelaSparkMotionContextSaveLatent", "pos": [0, 0],
                                  "inputs": [{"name": "latent", "type": "LATENT", "link": 9}],
                                  "outputs": [{"name": "latent_path", "type": "STRING", "links": [10]}],
                                  "widgets_values": ["mc/latent"]})
        workflow["links"] += [[8, 20, 0, 99, 0, "LATENT"], [9, 20, 0, 17, 0, "LATENT"], [10, 17, 0, 18, 0, "STRING"]]
        workflow["last_link_id"] = 10
        wired = wire_motion_context.wire(workflow)
        self.assertTrue(any("Save clip latent" in line for line in wired))
        self.assertNotIn(17, [node["id"] for node in workflow["nodes"]])
        self.assertEqual([link[0] for link in workflow["links"] if link[0] in (8, 9, 10)], [8])
        sampler = next(node for node in workflow["nodes"] if node["id"] == 20)
        self.assertEqual(sampler["outputs"][0]["links"], [8])
        self.assertEqual(next(node for node in workflow["nodes"] if node["id"] == 18)["inputs"][0]["link"], None)

    def test_a_workflow_without_the_canvas_node_loses_the_save_latent_node_too(self):
        # The plain templates ended in MC: Save clip latent so that a chain could start from them.
        workflow = mc_workflow()
        workflow["nodes"] = [node for node in workflow["nodes"] if node["type"] != "TelaSparkMotionContextCanvasLatent"]
        workflow["nodes"].append({"id": 17, "type": "TelaSparkMotionContextSaveLatent", "pos": [0, 0],
                                  "inputs": [{"name": "latent", "type": "LATENT", "link": 9}], "outputs": [], "widgets_values": []})
        workflow["links"].append([9, 10, 0, 17, 0, "LATENT"])
        report = wire_motion_context.wire(workflow)
        self.assertTrue(report and "Save clip latent" in report[0])
        self.assertNotIn(17, [node["id"] for node in workflow["nodes"]])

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
