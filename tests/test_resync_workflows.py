import contextlib
import importlib.util
import io
import itertools
import json
import pathlib
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
import _workflow  # noqa: E402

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

    def test_the_link_counter_covers_the_links_inside_subgraphs(self):
        # The editor numbers every link of a workflow, inside blocks included, with one counter, so
        # a wire added inside a block can carry the highest id. Resync used to lower the counter to
        # the top-level maximum, under ids that already exist.
        sampler = {"id": 2, "type": "TelaSparkRef2VASampler", "outputs": [], "widgets_values": [],
                   "inputs": [{"name": "samples", "type": "LATENT", "link": 4}]}
        workflow = {"last_link_id": 9, "links": [[4, 1, 0, 2, 0, "LATENT"]], "nodes": [sampler],
                    "definitions": {"subgraphs": [{"id": "clip", "inputs": [], "nodes": [], "links": [
                        {"id": 9, "origin_id": -10, "origin_slot": 0, "target_id": 7, "target_slot": 0, "type": "STRING"}]}]}}
        resync_workflows.resync_links(workflow, sampler)
        self.assertEqual(workflow["last_link_id"], 9)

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

    def test_a_widget_the_node_gained_gets_no_input_until_it_is_linked(self):
        # The editor lists a widget's input only once it is linked; a new widget needs its value in the two
        # lists and nothing else.
        node = {
            "type": "TelaSparkMotionContextCanvasLatent",
            "inputs": [{"localized_name": "frames", "name": "frames", "type": "INT", "widget": {"name": "frames"}, "link": None}],
            "widgets_values": [39], "widgets_values_named": {"frames": 39},
        }
        report = resync_workflows.resync_node(node, ["frames", "video_path"], {"video_path": ""})
        self.assertEqual(report, (0, []))
        self.assertEqual(node["inputs"], [{"localized_name": "frames", "name": "frames", "type": "INT", "widget": {"name": "frames"}, "link": None}])
        self.assertEqual(node["widgets_values"], [39, ""])
        self.assertEqual(node["widgets_values_named"], {"frames": 39, "video_path": ""})

    def test_an_unlinked_widget_the_editor_left_out_is_not_written_back(self):
        # A workflow saved from the editor lists only the linked widget inputs. Writing the others back
        # would make every such save "out of line", and the editor would drop them again at the next one.
        node = {"type": "TelaSparkAddLoRA", "inputs": [{"name": "stack", "type": "TELA_SPARK_LORA_STACK", "link": 4}],
                "widgets_values": ["l.safetensors", 0.4, "branch"], "widgets_values_named": {"lora": "l.safetensors", "strength": 0.4, "apply_mode": "branch"}}
        before = json.loads(json.dumps(node))
        report = resync_workflows.resync_node(node, ["lora", "strength", "apply_mode", "stack"],
                                              {"lora": "none", "strength": 1, "apply_mode": "branch"})
        self.assertEqual(report, (1, []))
        self.assertEqual(node, before)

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

    def test_a_named_value_for_an_input_that_became_a_socket_is_dropped(self):
        # Upscaling Canvas Latent was a widget and is a socket now. Its stale named value sat in the
        # middle of the positional list and shifted every widget after it to the wrong widget.
        node = {"inputs": [], "widgets_values": ["tela_mc/a_p2.safetensors", "", 1.0],
                "widgets_values_named": {"pass2_latent_out": "tela_mc/a_p2.safetensors",
                                         "upscaling_canvas_latent": "", "canvas_strength": 1.0}}
        order = ["pass2_latent_out", "upscaling_canvas_latent", "canvas_strength"]
        report = resync_workflows.resync_node(node, order, {"pass2_latent_out": "", "canvas_strength": 1.0},
                                              widgets=["pass2_latent_out", "canvas_strength"])
        self.assertEqual(report, (0, ["upscaling_canvas_latent"]))
        self.assertEqual(list(node["widgets_values_named"]), ["pass2_latent_out", "canvas_strength"])
        self.assertEqual(node["widgets_values"], ["tela_mc/a_p2.safetensors", 1.0])
        # The socket itself is an input, saved as a bare socket rather than a widget's; the two widgets
        # are not listed until they are linked.
        self.assertEqual([entry["name"] for entry in node["inputs"]], ["upscaling_canvas_latent"])
        self.assertNotIn("widget", node["inputs"][0])

    def test_control_after_generate_is_written_once(self):
        # The schema's widget list already carries control_after_generate after seed; inserting it
        # again left the positional list one entry long and shifted every widget after seed.
        node = {"inputs": [], "widgets_values": ["m", 4, 1.0, 66, "fixed"],
                "widgets_values_named": {"checkpoint": "m", "steps": 4, "denoise": 1.0, "seed": 66,
                                         "control_after_generate": "fixed"}}
        order = ["checkpoint", "steps", "denoise", "seed", "control_after_generate", "upscaling"]
        resync_workflows.resync_node(node, order, {"checkpoint": "m", "steps": 4, "denoise": 1.0, "seed": 66,
                                                   "control_after_generate": "fixed", "upscaling": False},
                                     widgets=order)
        self.assertEqual(node["widgets_values"], ["m", 4, 1.0, 66, "fixed", False])
        self.assertEqual(node["widgets_values"][-1], False)

    def test_node_schemas_record_each_widgets_saved_type(self):
        canvas = resync_workflows.node_schemas()["TelaSparkMotionContextCanvasLatent"]
        self.assertEqual(canvas["types"], {"frames": "INT", "tail_frames": "INT", "enabled": "BOOLEAN",
                                           "geiru_drop": "BOOLEAN", "video_path": "STRING",
                                           "latent_path": "STRING",
                                           "upscaling_latent_path": "STRING"})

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
        self.assertEqual(canvas["widgets"][-1], "upscaling_latent_path")
        self.assertEqual(canvas["defaults"]["video_path"], "")
        self.assertEqual(canvas["defaults"]["latent_path"], "")
        self.assertEqual(canvas["defaults"]["upscaling_latent_path"], "")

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

    def top_fed(self, workflow):
        links = [tuple(link[:6]) for link in workflow["links"]]
        return lambda node, name: _workflow.fed(workflow, workflow["nodes"], links, None, node, name)

    def test_the_mc_column_carries_pins_and_trims_one_number_and_follows_the_canvas(self):
        """One number says how many frames the previous clip lends: the canvas carries it, the mask pins it
        and trim takes it off the saved video. The mask and trim also follow the canvas node's output, so a
        clip with no previous latent, or the switch off, renders plain: nothing pinned, nothing trimmed.
        And the MC nodes take the clip's length from the same node the empty latent does. A chain has a
        column per clip, inside its own subgraph or at the top level: every column is checked."""
        for path in resync_workflows.DEFAULT_TARGETS:
            workflow = self.load(path)
            length = next(node for node in _workflow.nodes(workflow) if node["type"] == "EmptyMiniMaxH3LatentAV")
            for scope_nodes, scope_links, _groups, subgraph in _workflow.scopes(workflow):
                fed = lambda node, name: _workflow.fed(workflow, scope_nodes, scope_links, subgraph, node, name)
                kinds = ("TelaSparkMotionContextCanvasLatent", "TelaSparkMotionContextMask",
                         "TelaSparkMotionContextTrim", "TelaSparkRef2VASampler", "TelaSparkFL2VASampler")
                by_kind = {kind: [node for node in scope_nodes if node["type"] == kind] for kind in kinds}
                canvases = by_kind[kinds[0]]
                if not canvases:
                    continue
                with self.subTest(workflow=pathlib.Path(path).name, scope=(subgraph or {}).get("name", "top level")):
                    self.assertEqual(len(by_kind[kinds[1]]), len(canvases))
                    self.assertGreaterEqual(len(by_kind[kinds[2]]), len(canvases))
                    for canvas in canvases:
                        follows = lambda candidates, name: [  # noqa: E731
                            node for node in candidates if (fed(node, name) or (None,))[0] is canvas]
                        mask, trim = follows(by_kind[kinds[1]], "canvas_latent_path"), follows(by_kind[kinds[2]], "canvas_latent_path")
                        self.assertEqual((len(mask), len(trim)), (1, 1))
                        mask, trim = mask[0], trim[0]
                        carried = fed(canvas, "tail_frames")[0]["id"]
                        self.assertEqual(fed(mask, "pin_frames")[0]["id"], carried)
                        self.assertEqual(fed(trim, "trim_frames")[0]["id"], carried)
                        self.assertEqual(fed(mask, "frames"), fed(canvas, "frames"))
                        self.assertEqual(fed(canvas, "frames"), _workflow.fed_any(workflow, length, "length"))
                        sampler = next(s for s in by_kind[kinds[3]] + by_kind[kinds[4]]
                                       if (fed(s, "canvas_latent") or (None,))[0] is canvas)
                        self.assertEqual(fed(sampler, "upscaling_canvas_latent"), (canvas, 1))

    def test_the_example_nodes_do_not_overlap_and_each_group_holds_its_own_nodes(self):
        """The examples are the first thing a user sees: every node on its own patch of canvas as the editor
        draws it, and the groups a clean partition of the graph. The editor draws a node's title bar 30 px
        above its box, and a source badge ("Tela-Spark" on this pack's nodes) 21 px above that, so those count
        as part of the node; a collapsed node is its title bar alone. A node belongs to the group its
        position lies in, which is the editor's rule, and is drawn whole inside it."""
        for path in resync_workflows.DEFAULT_TARGETS:
            workflow = self.load(path)
            for scope_nodes, _links, groups, subgraph in _workflow.scopes(workflow):
                drawn = [(node.get("title") or node["type"], node["pos"], _workflow.drawn(node)) for node in scope_nodes]
                # A group is saved as [x, y, width, height].
                group_boxes = [(group.get("title"), (group["bounding"][0], group["bounding"][1],
                                                    group["bounding"][0] + group["bounding"][2],
                                                    group["bounding"][1] + group["bounding"][3])) for group in groups]

                def apart(a, b):
                    return a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1]

                def holds(box, pos):
                    return box[0] <= pos[0] <= box[2] and box[1] <= pos[1] <= box[3]

                with self.subTest(workflow=pathlib.Path(path).name, scope=(subgraph or {}).get("name", "top level")):
                    for (title_a, _pa, a), (title_b, _pb, b) in itertools.combinations(drawn, 2):
                        self.assertTrue(apart(a, b), f"nodes {title_a!r} and {title_b!r} overlap")
                    for (title_a, a), (title_b, b) in itertools.combinations(group_boxes, 2):
                        self.assertTrue(apart(a, b), f"groups {title_a!r} and {title_b!r} overlap")
                    for title, pos, box in drawn:
                        owners = [group_box for _group_title, group_box in group_boxes if holds(group_box, pos)]
                        self.assertEqual(len(owners), 1, f"node {title!r} is in groups {owners}")
                        if owners:
                            left, top, right, bottom = box
                            self.assertTrue(holds(owners[0], (left, top)) and holds(owners[0], (right, bottom)),
                                            f"node {title!r} is drawn across its group's border")

                    for title, group_box in group_boxes:
                        self.assertTrue(any(holds(group_box, pos) for _t, pos, _b in drawn), f"group {title!r} holds no node")

    def test_the_chain_example_opens_on_one_screen(self):
        """At the saved zoom the whole front page fits what a 1920x1080 editor leaves free, measured in its
        own page: right of the 56 px sidebar, below the toolbar (window y 104), above the bottom bar (window
        y 985) and left of the Job Queue popover (x 1562). The canvas sits at window y 16, and the editor
        draws with the zoom and then the offset, so a graph point lands at zoom * (point + offset)."""
        workflow = self.load(resync_workflows.DEFAULT_TARGETS[0])
        scale, (offset_x, offset_y) = workflow["extra"]["ds"]["scale"], workflow["extra"]["ds"]["offset"]
        boxes = [_workflow.drawn(node) for node in workflow["nodes"]]
        boxes += [(g["bounding"][0], g["bounding"][1], g["bounding"][0] + g["bounding"][2], g["bounding"][1] + g["bounding"][3]) for g in workflow["groups"]]
        window = lambda x, y: (scale * (x + offset_x), 16 + scale * (y + offset_y))   # noqa: E731
        left, top = window(min(box[0] for box in boxes), min(box[1] for box in boxes))
        right, bottom = window(max(box[2] for box in boxes), max(box[3] for box in boxes))
        self.assertGreaterEqual(left, 56, "right of the sidebar")
        self.assertGreaterEqual(top, 104, "below the toolbar")
        self.assertLessEqual(right, 1562, "left of the Job Queue popover")
        self.assertLessEqual(bottom, 985, "above the bottom bar")

    def test_the_ref2va_example_is_a_three_clip_chain_past_fifteen_seconds(self):
        """One Run renders three clips, each pinned to the latents of the one before, and joins them. The front
        page shows every node a user supplies or receives; three blocks fold away only what renders a clip, and
        the shared values reach the clips by name through twelve Set nodes."""
        workflow = self.load(resync_workflows.DEFAULT_TARGETS[0])
        top = self.top_fed(workflow)
        by_id = {node["id"]: node for node in workflow["nodes"]}
        # The owner names and renames the blocks; they are told apart by what they carry: the anchor
        # takes only its prompt, each later clip also takes the latents of the one before.
        top_nodes = {str(node["id"]): node for node in workflow["nodes"]}
        placed = [instance for _definition, instance in _workflow.subgraphs(workflow)]
        clips = [next(instance for instance in placed if not any(entry["name"] == "latent_path" for entry in instance["inputs"]))]
        by_link = {link[0]: link for link in workflow["links"]}

        def fed_by(node, name):
            """The id of the node whose output feeds `node`'s input `name`."""
            return by_link[next(entry for entry in node["inputs"] if entry["name"] == name)["link"]][1]

        while len(clips) < 3:
            # The next clip's latent_path comes out of the previous clip's segment save, whose video
            # comes out of that clip.
            previous = clips[-1]
            clips.append(next(instance for instance in placed
                              if any(entry["name"] == "latent_path" for entry in instance["inputs"])
                              and fed_by(top_nodes[str(fed_by(instance, "latent_path"))], "video") == previous["id"]))
        self.assertEqual([entry["name"] for entry in clips[0]["inputs"]], ["prompt"])
        # Nothing a user supplies or receives hides inside a block; a block folds away only what renders a clip.
        user_facing = {"LoadImage", "LoadAudio", "SaveVideo", "ConcatenateVideo", "TelaSparkResolution", "TelaSparkAddLoRA",
                       "ComfyMathExpression", "EmptyMiniMaxH3LatentAV", "PrimitiveBoolean", "PrimitiveFloat", "PrimitiveInt",
                       "PrimitiveStringMultiline", "TelaSparkMotionContextSaveSegment"}
        inside = {node["type"] for definition, _instance in _workflow.subgraphs(workflow) for node in definition["nodes"]}
        self.assertTrue(user_facing <= {node["type"] for node in workflow["nodes"]}, "an input or output node is missing from the front page")
        self.assertEqual(inside, {"TelaSparkGet", "TelaSparkRef2VASampler", "TelaSparkMotionContextCanvasLatent",
                                  "TelaSparkMotionContextMask", "TelaSparkMotionContextTrim", "CreateVideo"})
        top_links = workflow["links"]
        self.assertEqual(len(top_links), 34, "twelve to the Sets, four among the inputs, three prompts into their clips, two latent paths into each of the first two segment saves and two out of each into the next clip, three segments' videos, three into the join and the film")
        # The server takes its output nodes in no particular order, so each clip's latent paths reach
        # the next clip through its segment save: the next clip then waits until this one is saved.
        segments = {node["widgets_values_named"]["filename_prefix"]: node for node in workflow["nodes"]
                    if node["type"] == "TelaSparkMotionContextSaveSegment"}
        self.assertEqual(sorted(segments), [f"video/Tela_chain/clip_{number}" for number in (1, 2, 3)])
        last = segments["video/Tela_chain/clip_3"]
        self.assertTrue(all(entry["link"] is None for entry in last["inputs"] if entry["name"] != "video")
                        and all(not output["links"] for output in last["outputs"][1:]), "the last clip hands nothing on")
        sets = {node["id"]: node for node in workflow["nodes"] if node["type"] == "TelaSparkSet"}
        self.assertEqual(len(sets), 12, "the Sets live at the top level: a Get inside a block reads a Set in its own graph or an ancestor")
        feeds = {sets[link[3]]["widgets_values"][0]: by_id[link[1]] for link in top_links if link[3] in sets}
        self.assertEqual(len(feeds), 12, "each Set is fed by a node of the front page")
        self.assertTrue({node["type"] for node in feeds.values()} <= user_facing)
        self.assertEqual((feeds["ref_image"]["type"], feeds["voice"]["type"]), ("LoadImage", "LoadAudio"))
        self.assertEqual((feeds["lora"]["widgets_values_named"]["strength"], feeds["upscaling_lora"]["widgets_values_named"]["strength"]), (0.4, 0.8))
        self.assertEqual(feeds["clip_frames"]["type"], "ComfyMathExpression")
        self.assertFalse(any(link[1] in sets for link in top_links), "a Set feeds nothing by wire: the clips read it by name")

        def output_slot(instance, name):
            return next(index for index, output in enumerate(instance["outputs"]) if output["name"] == name)

        def inner_source(instance, name):
            """The (node, slot) inside `instance` that feeds its output `name`: the walker follows a block's
            output to the node inside, so that is what a wire out of a block resolves to."""
            definition = next(definition for definition, candidate in _workflow.subgraphs(workflow) if candidate is instance)
            link = next(link for link in definition["links"] if str(link["target_id"]) == "-20" and link["target_slot"] == output_slot(instance, name))
            return next(node for node in definition["nodes"] if str(node["id"]) == str(link["origin_id"])), link["origin_slot"]

        for number, (earlier, later) in enumerate(zip(clips, clips[1:]), 1):
            self.assertEqual([entry["name"] for entry in later["inputs"]], ["prompt", "latent_path", "upscaling_latent_path"])
            # The links are what make clip N+1 wait for clip N, and for clip N's segment to be saved:
            # each canvas takes the latents the engine wrote for the clip before, one per pass, handed
            # on by that clip's MC: Save segment.
            segment = segments[f"video/Tela_chain/clip_{number}"]
            self.assertEqual(top(segment, "video"), inner_source(earlier, "VIDEO"))
            self.assertEqual(top(segment, "pass1_latent_path"), inner_source(earlier, "pass1_latent_path"))
            self.assertEqual(top(segment, "pass2_latent_path"), inner_source(earlier, "pass2_latent_path"))
            self.assertEqual(top(later, "latent_path"), (segment, 1))
            self.assertEqual(top(later, "upscaling_latent_path"), (segment, 2))
            definition = next(definition for definition, instance in _workflow.subgraphs(workflow) if instance is later)
            links = [tuple(link[key] for key in ("id", "origin_id", "origin_slot", "target_id", "target_slot", "type")) for link in definition["links"]]
            inside = lambda node, name: _workflow.fed(workflow, definition["nodes"], links, definition, node, name)  # noqa: E731
            canvas = next(node for node in definition["nodes"] if node["type"] == "TelaSparkMotionContextCanvasLatent")
            sampler = next(node for node in definition["nodes"] if node["type"] == "TelaSparkRef2VASampler")
            self.assertEqual(inside(canvas, "latent_path"), (segment, 1))
            self.assertEqual(inside(canvas, "upscaling_latent_path"), (segment, 2))
            self.assertEqual(inside(sampler, "upscaling_canvas_latent"), (canvas, 1))
        join = next(node for node in workflow["nodes"] if node["type"] == "ConcatenateVideo")
        self.assertEqual(top(segments["video/Tela_chain/clip_3"], "video"), inner_source(clips[2], "VIDEO"))
        for number, name in enumerate(("videos.video0", "videos.video1", "videos.video2"), 1):
            self.assertEqual(top(join, name), inner_source(clips[number - 1], "VIDEO"))
        saves = {node["widgets_values_named"]["filename_prefix"]: node for node in workflow["nodes"] if node["type"] == "SaveVideo"}
        self.assertEqual(top(saves["video/Tela_chain/film"], "video"), (join, 0))
        self.assertEqual(list(saves), ["video/Tela_chain/film"], "the film is the one Save Video; the segments go through MC: Save segment")
        # Each clip's prompt is a node of the front page, wired into the block, and in the order of the chain.
        for number, (clip, fragment) in enumerate(zip(clips, ("the first of three", "the second of three", "the last of three")), 1):
            prompt = top(clip, "prompt")
            self.assertEqual(prompt[0]["type"], "PrimitiveStringMultiline")
            self.assertEqual(prompt[0].get("title"), f"Prompt {number} ({'anchor' if number == 1 else 'continuation'})")
            self.assertIn(fragment, prompt[0]["widgets_values"][0])
            sampler = next(node for definition, instance in _workflow.subgraphs(workflow) if instance is clip
                           for node in definition["nodes"] if node["type"] == "TelaSparkRef2VASampler")
            self.assertEqual(_workflow.fed_any(workflow, sampler, "prompt"), prompt, "the sampler reads its block's prompt input")

        everything = list(_workflow.nodes(workflow))
        samplers = [node for node in everything if node["type"] == "TelaSparkRef2VASampler"]
        self.assertEqual(len(samplers), 3)
        for sampler in samplers:
            reads = lambda name: _workflow.fed_any(workflow, sampler, name)[0]  # noqa: E731
            self.assertEqual(reads("ref_image_0")["type"], "LoadImage")
            self.assertEqual(reads("ref_audio_0")["type"], "LoadAudio")
            self.assertEqual(reads("lora_stack")["widgets_values_named"]["strength"], 0.4, "the turbo LoRA shapes pass 1")
            self.assertEqual(reads("upscaling_lora_stack")["widgets_values_named"]["strength"], 0.8, "and again for pass 2")
            self.assertEqual(reads("samples")["type"], "EmptyMiniMaxH3LatentAV")
            self.assertEqual(reads("upscaling")["type"], "TelaSparkResolution")
            named = sampler["widgets_values_named"]
            self.assertEqual(named["video_shift"], 12)
            self.assertRegex(named["pass1_latent_out"], r"^tela_mc/tela_chain_clip\d_p1\.safetensors$")
            self.assertTrue(named["pass2_latent_out"].endswith(named["pass1_latent_out"].replace("_p1", "_p2")))
        # Every Get reads a Set of the same name, and every Set is read.
        sets = {node["widgets_values"][0] for node in everything if node["type"] == "TelaSparkSet"}
        gets = {node["widgets_values"][0] for node in everything if node["type"] == "TelaSparkGet"}
        self.assertEqual(gets, sets)
        self.assertEqual(len(sets), 12)
        # One seed for the whole chain, as in the accepted chains.
        self.assertEqual(len({sampler["widgets_values_named"]["seed"] for sampler in samplers}), 1)
        duration = next(node for node in everything if node["type"] == "PrimitiveFloat" and (node.get("title") or "").startswith("Clip"))
        seconds = duration["widgets_values"][0]
        # Three clips of `seconds`, each continuation losing the 22 carried frames it replays.
        self.assertGreater(3 * seconds - 2 * 22 / 24, 15, "the film must run past MiniMax H3's 15 s limit")
        # The anchor carries nothing. With no canvas wired, the trim node trims `trim_frames` off the
        # head too, so the first run of this example lost 22 frames of the opening.
        anchor_trim = next(node for node in everything if node.get("title") == "MC Trim 1")
        # The editor lists an input only once it is linked, so on the anchor it is absent or unlinked.
        trim_frames = next((entry for entry in anchor_trim["inputs"] if entry["name"] == "trim_frames"), None)
        self.assertTrue(trim_frames is None or trim_frames["link"] is None)
        self.assertEqual(anchor_trim["widgets_values_named"]["trim_frames"], 0)
        # The seam cut still reaches it: the earlier clip of a join drops its re-covered tail.
        self.assertEqual(_workflow.fed_any(workflow, anchor_trim, "tail_frames")[0]["type"], "PrimitiveInt")
        self.assertFalse(next(node for node in everything if node["type"] == "TelaSparkMotionContextMask")["widgets_values_named"]["ramp"])

    def test_the_chain_example_ships_at_768p(self):
        """One pass a clip: the example a newcomer runs takes about fifteen minutes on the machine it
        was built on, not over half an hour. The Resolution node's preset moves the whole chain."""
        workflow = self.load(resync_workflows.DEFAULT_TARGETS[0])
        resolution = next(node for node in workflow["nodes"] if node["type"] == "TelaSparkResolution")
        self.assertEqual(resolution["widgets_values_named"]["preset"], "16:9 (768P) - 1344 x 768")

    def test_the_base_model_is_chosen_on_each_clip_block_not_inside_it(self):
        """The diffusion model is a combo on the clip block, so a user changes it without opening the
        block; the sampler inside takes it from the block's input."""
        workflow = self.load(resync_workflows.DEFAULT_TARGETS[0])
        chosen = []
        for definition, instance in _workflow.subgraphs(workflow):
            slot = next(i for i, entry in enumerate(definition["inputs"]) if entry["name"] == "checkpoint")
            chosen.append(instance["widgets_values_named"]["checkpoint"])
            sampler = next(node for node in definition["nodes"] if node["type"] == "TelaSparkRef2VASampler")
            socket = next(entry for entry in sampler["inputs"] if entry["name"] == "checkpoint")
            self.assertIsNotNone(socket.get("link"), f"{definition['name']}: the sampler's model is set inside the block")
            link = next(l for l in definition["links"] if l["id"] == socket["link"])
            self.assertEqual((str(link["origin_id"]), link["origin_slot"]), ("-10", slot),
                             f"{definition['name']}: the sampler's model comes from the block's input")
        self.assertEqual(len(set(chosen)), 1, "one base model for the chain")
        self.assertTrue(chosen[0].endswith(".safetensors"), chosen[0])

    def test_nothing_dead_is_left_inside_a_block(self):
        """A node inside a block whose outputs feed nothing still goes to the server in every Run, and
        editing it changes nothing. Moving the prompts to the front page left the old prompt node in each
        clip."""
        workflow = self.load(resync_workflows.DEFAULT_TARGETS[0])
        for definition, _instance in _workflow.subgraphs(workflow):
            dead = [node.get("title") or node["type"] for node in definition["nodes"]
                    if node.get("outputs") and not any(output.get("links") for output in node["outputs"])]
            self.assertEqual(dead, [], f"a node of {definition['name']} feeds nothing")

    def test_a_get_reads_a_set_in_its_own_graph_or_at_the_top_level_never_in_a_sibling_block(self):
        """The editor's Set/Get lookup stops at the Get's own graph and its ancestors. The first block layout
        kept the Sets inside the inputs block, and every Get-fed input of all three samplers was missing from
        the Run prompt. The walker keeps the same rule, so that layout cannot come back unnoticed."""
        workflow = self.load(resync_workflows.DEFAULT_TARGETS[0])
        continuations = [definition for definition, instance in _workflow.subgraphs(workflow)
                         if any(entry["name"] == "latent_path" for entry in instance["inputs"])]
        voice = next(node for node in workflow["nodes"] if node["type"] == "TelaSparkSet" and node["widgets_values"][0] == "voice")
        workflow["nodes"].remove(voice)
        home, sibling = continuations
        home["nodes"].append(voice)
        video = next(node for node in home["nodes"] if node["type"] == "CreateVideo")
        home["links"].append({"id": 9001, "origin_id": video["id"], "origin_slot": 0, "target_id": voice["id"], "target_slot": 0, "type": "VIDEO"})
        voice["inputs"][0]["link"] = 9001
        for definition, is_home in ((home, True), (sibling, False)):
            sampler = next(node for node in definition["nodes"] if node["type"] == "TelaSparkRef2VASampler")
            if is_home:
                self.assertIs(_workflow.fed_any(workflow, sampler, "ref_audio_0")[0], video, "a Set in the Get's own graph is found")
            else:
                with self.assertRaises(LookupError, msg="a Set in a sibling block is invisible to the editor too"):
                    _workflow.fed_any(workflow, sampler, "ref_audio_0")

    def test_the_examples_use_no_node_outside_this_pack_and_comfyui_core(self):
        """The examples were built on a ComfyUI with thirty custom-node packs installed. A node borrowed
        from any of them would be missing on a fresh clone, so every type an example contains is accounted
        for: this pack's (its Set and Get included) or ComfyUI core's."""
        core = {"LoadImage", "LoadAudio", "ComfyMathExpression", "ConcatenateVideo", "CreateVideo", "SaveVideo",
                "EmptyMiniMaxH3LatentAV", "ResolutionSelector", "PrimitiveBoolean", "PrimitiveFloat", "PrimitiveInt",
                "PrimitiveStringMultiline"}
        for path in resync_workflows.DEFAULT_TARGETS:
            workflow = self.load(path)
            definitions = {definition["id"] for definition, _instance in _workflow.subgraphs(workflow)}
            types = {node["type"] for node in _workflow.nodes(workflow)} - definitions
            with self.subTest(workflow=pathlib.Path(path).name):
                self.assertEqual(types - {t for t in types if t.startswith("TelaSpark")} - core, set(),
                                 "a node a fresh clone cannot provide")

    def test_every_pack_nodes_inputs_match_the_schema(self):
        """Every input a Tela node has saved is one of the node's schema inputs, listed once, samplers included.
        The editor lists a widget's input only once it is linked, so a workflow saved from the editor holds
        fewer inputs than one written by resync; both are in line. A link's slot is checked separately."""
        schemas = resync_workflows.node_schemas()
        for path in resync_workflows.DEFAULT_TARGETS:
            workflow = self.load(path)
            for node in _workflow.nodes(workflow):
                schema = schemas.get(node.get("type"))
                if schema is None:
                    continue
                with self.subTest(workflow=pathlib.Path(path).name, node=node.get("title") or node["id"], type=node["type"]):
                    names = [entry["name"] for entry in node.get("inputs", [])]
                    self.assertEqual(len(names), len(set(names)), "an input listed twice")
                    self.assertFalse(set(names) - set(schema["inputs"]), "an input the node does not have")
                    self.assertFalse(set(schema["inputs"]) - set(schema["widgets"]) - set(names), "a socket input is missing")

    def test_every_link_target_slot_names_the_input_owning_that_link(self):
        schemas = resync_workflows.live_schema()
        for path in resync_workflows.DEFAULT_TARGETS:
            workflow = self.load(path)
            for scope_nodes, scope_links, _groups, subgraph in _workflow.scopes(workflow):
                nodes = {str(node["id"]): node for node in scope_nodes}
                # -10 and -20 are a subgraph's own input and output nodes, not saved with it.
                for link_id, _origin, _origin_slot, target_id, target_slot, link_type in scope_links:
                    if str(target_id) in ("-10", "-20"):
                        continue
                    with self.subTest(workflow=pathlib.Path(path).name, scope=(subgraph or {}).get("name", "top"), link=link_id):
                        inputs = nodes[str(target_id)].get("inputs", [])
                        self.assertLess(target_slot, len(inputs), f"link {link_id} target slot {target_slot} is out of range")
                        entry = inputs[target_slot]
                        self.assertEqual(entry.get("link"), link_id)
                        if nodes[str(target_id)].get("type") in schemas and entry.get("type"):
                            self.assertEqual(entry.get("type"), link_type)
            inner_ids = [link["id"] for _definition, _instance in _workflow.subgraphs(workflow)
                         for link in _definition.get("links", [])]
            if workflow["links"] or inner_ids:
                max_link_id = max([link[0] for link in workflow["links"]] + inner_ids)
                self.assertGreaterEqual(workflow["last_link_id"], max_link_id,
                                        f"{pathlib.Path(path).name}: last_link_id is stale")

    def test_every_tela_node_named_widgets_match_its_schema(self):
        schemas = resync_workflows.node_schemas()
        for path in resync_workflows.DEFAULT_TARGETS:
            workflow = self.load(path)
            for node in _workflow.nodes(workflow):
                schema = schemas.get(node.get("type"))
                if schema is None:
                    continue
                widgets = schema["widgets"]
                named = node.get("widgets_values_named")
                with self.subTest(workflow=pathlib.Path(path).name, node=node.get("title") or node.get("id"),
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
