import contextlib
import importlib.util
import io
import json
import pathlib
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = pathlib.Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("resync_workflows", ROOT / "scripts" / "resync_workflows.py")
resync_workflows = importlib.util.module_from_spec(spec)
spec.loader.exec_module(resync_workflows)


class ResyncWorkflowsTest(unittest.TestCase):
    def test_drops_a_removed_widget_from_the_inputs_the_named_values_and_the_positional_array(self):
        # ComfyUI restores widget values by position, so a widget the node no longer has must go
        # from all three places or every later value shifts by one.
        node = {
            "type": "TelaSparkRef2VASampler",
            "inputs": [
                {"name": "checkpoint", "type": "COMBO", "widget": {"name": "checkpoint"}, "link": None},
                {"name": "samples", "type": "LATENT", "link": 7},
                {"name": "spark_tau", "type": "FLOAT", "widget": {"name": "spark_tau"}, "link": None},
                {"name": "spark", "type": "COMBO", "widget": {"name": "spark"}, "link": None},
            ],
            "widgets_values": ["model.safetensors", 1.3, "on"],
            "widgets_values_named": {"checkpoint": "model.safetensors", "spark_tau": 1.3, "spark": "on"},
        }
        report = resync_workflows.resync_node(node, ["samples", "checkpoint", "spark"])
        self.assertEqual(report, (1, ["spark_tau"]))
        self.assertEqual([entry["name"] for entry in node["inputs"]], ["samples", "checkpoint", "spark"])
        self.assertEqual(node["inputs"][0]["link"], 7)
        self.assertEqual(node["widgets_values"], ["model.safetensors", "on"])
        self.assertEqual(node["widgets_values_named"], {"checkpoint": "model.safetensors", "spark": "on"})

    def test_drops_stale_named_widgets_without_reordering_positional_values_already_in_schema_order(self):
        node = {
            "type": "TelaSparkMotionContextCanvasLatent",
            "inputs": [
                {"name": "latent_path", "type": "STRING", "link": None},
                {"name": "frames", "type": "INT", "link": None},
                {"name": "tail_frames", "type": "INT", "link": None},
                {"name": "enabled", "type": "BOOLEAN", "link": None},
                {"name": "geiru_drop", "type": "BOOLEAN", "link": None},
            ],
            "widgets_values": ["", 90, 22, True, True],
            "widgets_values_named": {
                "video_path": "", "frames": 90, "tail_frames": 22, "enabled": True,
                "fill": "mean", "latent_path": "", "geiru_drop": True, "gain": 1,
            },
        }
        dropped = resync_workflows.drop_removed_widgets(
            node, ["latent_path", "frames", "tail_frames", "enabled", "geiru_drop"])
        self.assertEqual(dropped, ["video_path", "fill", "gain"])
        self.assertEqual(list(node["widgets_values_named"]),
                         ["latent_path", "frames", "tail_frames", "enabled", "geiru_drop"])
        self.assertEqual(node["widgets_values"], ["", 90, 22, True, True])

    def test_reuses_saved_input_entries_and_creates_minimal_only_for_new_names(self):
        node = {
            "type": "TelaSparkRef2VASampler",
            "inputs": [
                {"name": "prompt", "type": "STRING", "localized_name": "prompt", "shape": 7, "link": 3},
                {"name": "ref_video_audio", "type": "AUDIO", "localized_name": "audio", "link": 5},
                {"name": "gone_socket", "type": "LATENT", "link": None},
            ],
            "widgets_values": ["a"],
            "widgets_values_named": {"prompt": "a"},
        }
        report = resync_workflows.resync_node(
            node, ["prompt", "ref_video_audio_0", "ref_image_0", "samples"])
        self.assertEqual(report, (2, []))
        entries = {entry["name"]: entry for entry in node["inputs"]}
        self.assertEqual(entries["prompt"]["localized_name"], "prompt")
        self.assertEqual(entries["prompt"]["shape"], 7)
        self.assertEqual(entries["prompt"]["link"], 3)
        self.assertEqual(entries["ref_video_audio_0"]["localized_name"], "audio")
        self.assertEqual(entries["ref_video_audio_0"]["link"], 5)
        self.assertEqual(entries["ref_image_0"],
                         {"name": "ref_image_0", "type": "IMAGE", "link": None})
        self.assertEqual(entries["samples"], {"name": "samples", "type": "LATENT", "link": None})

    def test_refuses_to_touch_a_node_whose_link_would_be_lost(self):
        node = {"type": "TelaSparkRef2VASampler",
                "inputs": [{"name": "gone_socket", "type": "LATENT", "link": 3}, {"name": "checkpoint", "link": None}],
                "widgets_values": ["a"], "widgets_values_named": {"checkpoint": "a"}}
        before = json.dumps(node, sort_keys=True)
        self.assertIsNone(resync_workflows.resync_node(node, ["checkpoint"]))
        self.assertEqual(json.dumps(node, sort_keys=True), before)

    def test_lora_stack_default_type_is_the_registered_type(self):
        self.assertEqual(resync_workflows._default_type("lora_stack"), "TELA_SPARK_LORA_STACK")
        self.assertEqual(resync_workflows._default_type("upscaling_lora_stack"), "TELA_SPARK_LORA_STACK")

    def test_a_widget_the_node_gained_gets_its_default_in_both_value_lists(self):
        # ComfyUI restores widget values by position, so a new widget needs a value in both lists too.
        node = {
            "type": "TelaSparkMotionContextCanvasLatent",
            "inputs": [{"name": "latent_path", "type": "STRING", "widget": {"name": "latent_path"}, "link": None}],
            "widgets_values": [""],
            "widgets_values_named": {"latent_path": ""},
        }
        report = resync_workflows.resync_node(node, ["latent_path", "video_path"], {"video_path": ""})
        self.assertEqual(report, (0, []))
        self.assertEqual(node["widgets_values"], ["", ""])
        self.assertEqual(node["widgets_values_named"], {"latent_path": "", "video_path": ""})

    def test_a_widget_the_node_gained_gets_a_typed_input_with_its_widget_marker(self):
        # ComfyUI keeps an input a typed widget only when it carries its widget marker; without one it
        # comes up as a bare socket with nothing to type into.
        node = {
            "type": "TelaSparkMotionContextCanvasLatent",
            "inputs": [{"localized_name": "frames", "name": "frames", "type": "INT", "widget": {"name": "frames"}, "link": None}],
            "widgets_values": [39], "widgets_values_named": {"frames": 39},
        }
        resync_workflows.resync_node(node, ["frames", "video_path"], {"video_path": ""})
        self.assertEqual(node["inputs"][1], {"localized_name": "video_path", "name": "video_path", "type": "STRING",
                                             "widget": {"name": "video_path"}, "link": None})

    def test_a_widget_input_saved_without_its_type_or_marker_is_repaired(self):
        node = {
            "type": "TelaSparkMotionContextCanvasLatent",
            "inputs": [{"name": "video_path", "type": "", "link": None}],
            "widgets_values": [""], "widgets_values_named": {"video_path": ""},
        }
        resync_workflows.resync_node(node, ["video_path"], {"video_path": ""})
        self.assertEqual(node["inputs"][0], {"localized_name": "video_path", "name": "video_path", "type": "STRING",
                                             "widget": {"name": "video_path"}, "link": None})

    def test_every_widget_input_gets_the_socket_type_comfyui_saves_for_it(self):
        # Workflows resynced before this wrote widget inputs with an empty type; ComfyUI's own saves
        # carry COMBO / INT / FLOAT / BOOLEAN / STRING and the widget marker for every widget.
        node = {"type": "TelaSparkRef2VASampler",
                "inputs": [{"name": "checkpoint", "type": "", "link": None}, {"name": "steps", "type": "", "link": None}],
                "widgets_values": ["m.safetensors", 4], "widgets_values_named": {"checkpoint": "m.safetensors", "steps": 4}}
        resync_workflows.resync_node(node, ["checkpoint", "steps"], {"checkpoint": "m", "steps": 4},
                                     {"checkpoint": "COMBO", "steps": "INT"})
        self.assertEqual(node["inputs"], [
            {"localized_name": "checkpoint", "name": "checkpoint", "type": "COMBO", "link": None, "widget": {"name": "checkpoint"}},
            {"localized_name": "steps", "name": "steps", "type": "INT", "link": None, "widget": {"name": "steps"}}])

    def test_a_widget_input_is_named_the_way_the_node_displays_it(self):
        # ComfyUI's front-end shows a saved localized_name in place of the definition's: "model", not "checkpoint".
        schemas = resync_workflows.node_schemas()
        self.assertEqual(schemas["TelaSparkRef2VASampler"]["names"]["checkpoint"], "model")
        for saved in ({}, {"localized_name": "checkpoint"}):  # never labelled, or labelled with its id by an older resync
            with self.subTest(saved=saved):
                node = {"type": "TelaSparkRef2VASampler", "inputs": [dict(saved, name="checkpoint", type="", link=None)],
                        "widgets_values": ["m.safetensors"], "widgets_values_named": {"checkpoint": "m.safetensors"}}
                resync_workflows.resync_node(node, ["checkpoint"], {"checkpoint": "m"}, {"checkpoint": "COMBO"},
                                             {"checkpoint": "model"})
                self.assertEqual(node["inputs"][0]["localized_name"], "model")

    def test_a_positional_array_left_out_of_step_is_rebuilt_from_the_named_values(self):
        # A workflow saved with a positional array shorter than its named values cannot be trusted by
        # position; when every widget has a named value, the array is rebuilt from them.
        node = {"widgets_values": [1], "widgets_values_named": {"frames": 1, "tail_frames": 22}}
        resync_workflows.add_new_widgets(node, ["frames", "tail_frames", "enabled"], {"frames": 39, "tail_frames": 22, "enabled": True})
        self.assertEqual(node["widgets_values_named"], {"frames": 1, "tail_frames": 22, "enabled": True})
        self.assertEqual(node["widgets_values"], [1, 22, True])

    def test_a_positional_array_is_left_alone_when_a_widget_has_no_named_value(self):
        # Rebuilding from named values would write the schema default over the value the user saved.
        node = {"widgets_values": [1, 22, False], "widgets_values_named": {"frames": 1, "tail_frames": 22}}
        resync_workflows.add_new_widgets(node, ["frames", "tail_frames", "enabled"],
                                         {"frames": 39, "tail_frames": 22, "enabled": True})
        self.assertEqual(node["widgets_values"], [1, 22, False])

    def test_node_schemas_record_each_widgets_saved_type(self):
        canvas = resync_workflows.node_schemas()["TelaSparkMotionContextCanvasLatent"]
        self.assertEqual(canvas["types"], {"frames": "INT", "tail_frames": "INT", "enabled": "BOOLEAN",
                                           "geiru_drop": "BOOLEAN", "video_path": "STRING"})

    def test_port_default_survives_an_empty_combo(self):
        self.assertIsNone(resync_workflows._port_default({"type": "Combo", "options": []}))

    def test_new_widgets_land_in_schema_order_among_the_saved_values(self):
        node = {"widgets_values": [1, True], "widgets_values_named": {"frames": 1, "enabled": True}}
        resync_workflows.add_new_widgets(node, ["frames", "tail_frames", "enabled", "video_path"],
                                         {"tail_frames": 22, "video_path": ""})
        self.assertEqual(list(node["widgets_values_named"]), ["frames", "tail_frames", "enabled", "video_path"])
        self.assertEqual(node["widgets_values"], [1, 22, True, ""])

    def test_dry_run_reports_only_the_files_that_would_change(self):
        with tempfile.TemporaryDirectory() as folder:
            schema = resync_workflows.node_schemas()["TelaSparkMotionContextCanvasLatent"]
            in_line = {"nodes": [{"id": 1, "type": "TelaSparkMotionContextCanvasLatent", "inputs": [], "links": [],
                                  "widgets_values": [], "widgets_values_named": {}}], "links": []}
            resync_workflows.resync_node(in_line["nodes"][0], schema["inputs"], schema["defaults"], schema["types"])
            paths = []
            for name, workflow in (("in_line.json", in_line), ("behind.json", {"nodes": [
                    {"id": 1, "type": "TelaSparkMotionContextCanvasLatent", "inputs": [], "links": [],
                     "widgets_values": [], "widgets_values_named": {}}], "links": []})):
                path = pathlib.Path(folder) / name
                path.write_text(json.dumps(workflow), encoding="utf-8")
                paths.append(str(path))
            out = io.StringIO()
            with patch.object(sys, "argv", ["resync_workflows.py", "--dry-run", *paths]), contextlib.redirect_stdout(out):
                resync_workflows.main()
            self.assertIn("in_line.json: already in line", out.getvalue())
            self.assertIn("behind.json: TelaSparkMotionContextCanvasLatent", out.getvalue())
            self.assertIn("1 file(s) would be resynced", out.getvalue())

    def test_node_schemas_record_each_widgets_default(self):
        schemas = resync_workflows.node_schemas()
        canvas = schemas["TelaSparkMotionContextCanvasLatent"]
        self.assertEqual(canvas["widgets"][-1], "video_path")
        self.assertEqual(canvas["defaults"]["video_path"], "")

    def test_live_schema_covers_pack_nodes_and_has_no_spark_tau(self):
        schema = resync_workflows.live_schema()
        self.assertTrue({"TelaSparkFL2VASampler", "TelaSparkRef2VASampler"} <= set(schema))
        self.assertIn("TelaSparkResolution", schema)
        self.assertNotIn("TelaSparkResolutionPreset", schema)
        for node_type, order in schema.items():
            with self.subTest(node=node_type):
                self.assertNotIn("spark_tau", order)
        for node_type in ("TelaSparkFL2VASampler", "TelaSparkRef2VASampler"):
            self.assertIn("spark_warmup", schema[node_type])


class ExampleWorkflowTest(unittest.TestCase):
    def load(self, path):
        return json.loads(pathlib.Path(path).read_text(encoding="utf-8"))

    def test_the_mc_column_carries_pins_and_trims_one_number_and_follows_the_canvas(self):
        """One number says how many frames the previous clip lends: the canvas carries it, the mask pins it
        and trim takes it off the saved video. The mask and trim also follow the canvas node's output, so a
        clip with no previous latent, or the switch off, renders plain: nothing pinned, nothing trimmed.
        And the MC nodes take the clip's length from the same node the empty latent does."""
        for path in resync_workflows.DEFAULT_TARGETS:
            workflow = self.load(path)
            nodes = {node["id"]: node for node in workflow["nodes"]}
            mc = {node["type"].removeprefix("TelaSparkMotionContext"): node for node in nodes.values()
                  if node["type"].startswith("TelaSparkMotionContext")}
            if "CanvasLatent" not in mc:
                continue
            with self.subTest(workflow=pathlib.Path(path).name):
                def fed(node, name):
                    entry = next(e for e in node["inputs"] if e["name"] == name)
                    return nodes[next(link[1] for link in workflow["links"] if link[0] == entry["link"])]["id"]

                self.assertEqual(fed(mc["Mask"], "canvas_latent_path"), mc["CanvasLatent"]["id"])
                self.assertEqual(fed(mc["Trim"], "canvas_latent_path"), mc["CanvasLatent"]["id"])
                carried = fed(mc["CanvasLatent"], "tail_frames")
                self.assertEqual(fed(mc["Mask"], "pin_frames"), carried)
                self.assertEqual(fed(mc["Trim"], "trim_frames"), carried)
                self.assertEqual(fed(mc["Mask"], "frames"), fed(mc["CanvasLatent"], "frames"))
                length = next(n for n in nodes.values() if n["type"] == "EmptyMiniMaxH3LatentAV")
                self.assertEqual(fed(mc["CanvasLatent"], "frames"), fed(length, "length"))

    def test_every_pack_nodes_inputs_follow_the_schema_order(self):
        """Every Tela node's saved input list is rebuilt from the schema, samplers included, so a
        link's slot never depends on where an older save put an input."""
        schemas = resync_workflows.node_schemas()
        for path in resync_workflows.DEFAULT_TARGETS:
            workflow = self.load(path)
            for node in workflow["nodes"]:
                schema = schemas.get(node.get("type"))
                if schema is None:
                    continue
                with self.subTest(workflow=pathlib.Path(path).name, node=node["id"], type=node["type"]):
                    self.assertEqual([entry["name"] for entry in node.get("inputs", [])], schema["inputs"])

    def test_every_link_target_slot_names_the_input_owning_that_link(self):
        schemas = resync_workflows.live_schema()
        for path in resync_workflows.DEFAULT_TARGETS:
            workflow = self.load(path)
            nodes = {node["id"]: node for node in workflow["nodes"]}
            for link in workflow["links"]:
                link_id, _, _, target_id, target_slot, link_type = link
                with self.subTest(workflow=pathlib.Path(path).name, link=link_id):
                    inputs = nodes[target_id].get("inputs", [])
                    self.assertLess(target_slot, len(inputs),
                                    f"link {link_id} target slot {target_slot} is out of range")
                    entry = inputs[target_slot]
                    self.assertEqual(entry.get("link"), link_id)
                    if nodes[target_id].get("type") in schemas and entry.get("type"):
                        self.assertEqual(entry.get("type"), link_type)
            max_link_id = max(link[0] for link in workflow["links"])
            self.assertGreaterEqual(workflow["last_link_id"], max_link_id,
                                    f"{pathlib.Path(path).name}: last_link_id is stale")

    def test_every_tela_node_named_widgets_match_its_schema(self):
        schemas = resync_workflows.node_schemas()
        for path in resync_workflows.DEFAULT_TARGETS:
            workflow = self.load(path)
            for node in workflow["nodes"]:
                schema = schemas.get(node.get("type"))
                if schema is None:
                    continue
                widgets = schema["widgets"]
                named = node.get("widgets_values_named")
                with self.subTest(workflow=pathlib.Path(path).name, node=node.get("id"),
                                  type=node.get("type")):
                    if named is None:
                        continue
                    self.assertEqual(list(named), widgets)
                    positional = node.get("widgets_values")
                    if isinstance(positional, list):
                        self.assertEqual(len(positional), len(widgets))
                        for index, name in enumerate(widgets):
                            self.assertEqual(positional[index], named[name],
                                             f"widget {index} ({name})")

    def test_fl2va_saved_input_metadata_survives(self):
        path = pathlib.Path(resync_workflows.DEFAULT_TARGETS[1])
        workflow = self.load(path)
        node = next(n for n in workflow["nodes"] if n.get("type") == "TelaSparkFL2VASampler")
        inputs = {entry["name"]: entry for entry in node["inputs"]}
        self.assertIn("localized_name", inputs["prompt"])
        self.assertIn("shape", inputs["prompt"])
        self.assertIn("widget", inputs["upscaling"])
        self.assertIn("localized_name", inputs["canvas_latent"])


if __name__ == "__main__":
    unittest.main()
