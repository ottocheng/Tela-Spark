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

    def test_refuses_to_touch_a_node_whose_link_would_be_lost(self):
        node = {"type": "TelaSparkRef2VASampler",
                "inputs": [{"name": "gone_socket", "type": "LATENT", "link": 3}, {"name": "checkpoint", "link": None}],
                "widgets_values": ["a"], "widgets_values_named": {"checkpoint": "a"}}
        before = json.dumps(node, sort_keys=True)
        self.assertIsNone(resync_workflows.resync_node(node, ["checkpoint"]))
        self.assertEqual(json.dumps(node, sort_keys=True), before)

    def test_live_schema_covers_both_samplers_and_has_no_spark_tau(self):
        schema = resync_workflows.live_schema()
        self.assertEqual(sorted(schema), ["TelaSparkFL2VASampler", "TelaSparkRef2VASampler"])
        for node_type, order in schema.items():
            with self.subTest(node=node_type):
                self.assertNotIn("spark_tau", order)
                self.assertIn("spark_warmup", order)


if __name__ == "__main__":
    unittest.main()
