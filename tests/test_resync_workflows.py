import importlib.util
import json
import pathlib
import unittest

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
