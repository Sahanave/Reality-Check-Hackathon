import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np

from .camera_poses import CameraPoses
from .grounding import ground_spec, ground_template
from .instruction_catalog import InstructionCatalog, canonical_sentence
from .instructions import (
    ClassifiedInstructionParser, Goal, GoalSpec, _gpt_oss_final, decode_slots, decode_spec, parse_rules,
)
from .kinematics import arm_model
from .policy import TrackedPolicy
from .tracked_control import TrackedControl


TASKS = {doc["task_id"]: doc for path in
         (Path(__file__).resolve().parents[1] / "synth" / "tasks").glob("*.json")
         for doc in [json.loads(path.read_text())]}


class Scene:
    def __init__(self, parts):
        self.parts = {part: dict(centre=np.array([i, 0., 0.]))
                      for i, part in enumerate(parts)}
        self.scene = dict(fixture=[0., 0., 0.])

    def get(self, part):
        return self.parts.get(part)

    def get_seat(self, seat):
        return dict(centre=np.zeros(3))


class InstructionTest(unittest.TestCase):
    def test_gpt_oss_only_decodes_the_final_channel(self):
        spec = '{"goals":[{"kind":"nut","pick":"any","size":null,"seat":"tray"}],"ordered":false}'
        reasoning = f"<|channel|>analysis<|message|>{spec}<|end|><|start|>assistant"
        self.assertIsNone(decode_spec(_gpt_oss_final(reasoning)))
        raw = f"{reasoning}<|channel|>final<|message|>{spec}<|return|>"
        self.assertEqual(decode_spec(_gpt_oss_final(raw)), GoalSpec((Goal("nut", "any", None, "tray"),), False))
        self.assertIsNone(decode_spec(_gpt_oss_final(raw.replace(spec, "{}", 2))))

    def test_object_modifiers_aliases_and_robot_base_grounding(self):
        spec = parse_rules("Put the screw next to you in its socket first, then put the nut farthest from the tray in its slot.")
        self.assertEqual(spec, GoalSpec((Goal("bolt", "nearest:robot", None, "matching_bore"),
                                         Goal("nut", "farthest:tray", None, "matching_hex")), True))
        scene = Scene(["bolt_m24x70", "nut_m36", "nut_m24", "bolt_m16x50"])
        _, _, goals, ordered = ground_spec(spec, scene)
        self.assertTrue(ordered)
        self.assertEqual([(goal.part, goal.seat) for goal in goals],
                         [("bolt_m24x70", "bore_m24"), ("nut_m24", "hex_m24")])
        self.assertEqual(parse_rules("Put the ring closest to the robot in the tray."),
                         GoalSpec((Goal("washer", "nearest:robot", None, "tray"),), False))
        self.assertEqual(parse_rules("Put the screw in its socket; the ring closest to you goes in the tray, before the screw."),
                         GoalSpec((Goal("washer", "nearest:robot", None, "tray"),
                                   Goal("bolt", "any", None, "matching_bore")), True))
        self.assertIsNone(parse_rules("Pick up the bolt next to me and the screw next to me."))
        self.assertIsNone(parse_rules("Pick up the bolt next to you."))

    def test_classified_goal_labels_and_fallback(self):
        labels = "ordered\nnut | none | largest | matching_hex\nbolt | m16 | nearest:tray | matching_bore"
        spec = decode_slots(labels)
        self.assertEqual(spec, GoalSpec((Goal("nut", "largest", None, "matching_hex"),
                                         Goal("bolt", "nearest:tray", "m16", "matching_bore")), True))
        self.assertEqual(canonical_sentence(spec),
                         "Put the largest nut in its matching hex pocket then put the M16 bolt nearest to the tray in its matching bore.")
        for bad in (labels.replace("largest", "longest"), labels.replace("m16", "m33"),
                    labels.replace("matching_hex", "matching_bore"), labels + "\nextra",
                    labels.replace("ordered", "ORDERED")):
            self.assertIsNone(decode_slots(bad))

        catalog = InstructionCatalog(TASKS.values())
        phrase = "After seating the largest nut in its matching hex pocket, fit the M16 bolt nearest the tray into its hole."
        candidates = catalog.candidates(phrase)
        self.assertEqual(len(set(s for _, s in candidates)), len(candidates))
        number = next(i for i, (_, candidate) in enumerate(candidates, 1) if candidate == spec)
        model = Mock(return_value=str(number))
        self.assertEqual(ClassifiedInstructionParser(model, catalog).parse(phrase), spec)
        model.assert_called_once()
        self.assertEqual(catalog.decode("0", candidates), ("none", None))
        self.assertEqual(catalog.decode("1.", candidates), ("invalid", None))
        self.assertEqual(catalog.decode("999", candidates), ("invalid", None))
        fallback = '{"goals":[{"kind":"nut","pick":"any","size":null,"seat":"tray"}],"ordered":false}'
        for bad_answer in ("0", "bad output"):
            model = Mock(side_effect=(bad_answer, fallback))
            self.assertEqual(ClassifiedInstructionParser(model, catalog).parse(phrase), decode_spec(fallback))
            self.assertEqual(model.call_count, 2)

    def test_every_checked_in_phrase_grounds_to_its_scene(self):
        for task, doc in TASKS.items():
            for scene in doc.get("variants", [doc]):
                names = {p["id"]: p["part"] for p in scene["parts"]}
                expected = [(names[g["part"]], g["seat"]) for g in scene["goals"]]
                for phrase in scene["instructions"]:
                    with self.subTest(task=task, phrase=phrase):
                        spec = parse_rules(phrase if isinstance(phrase, str) else phrase["text"])
                        self.assertIsNotNone(spec)
                        plan = ground_spec(spec, Scene(names.values()), scene)
                        self.assertIsNotNone(plan)
                        actual = [(g.part, g.seat) for g in plan[2]]
                        if scene.get("ordered", doc.get("ordered", False)):
                            self.assertTrue(spec.ordered)
                            self.assertEqual(actual, expected)
                        else:
                            self.assertCountEqual(actual, expected)

    def test_novel_phrasings(self):
        small = Goal("bolt", "smallest", None, "matching_bore")
        large = Goal("bolt", "largest", None, "matching_bore")
        nut = Goal("nut", "any", None, "matching_hex")
        washer = Goal("washer", "any", None, "tray")
        near = Goal("bolt", "nearest:tray", None, "matching_bore")
        far = Goal("bolt", "farthest:fixture", None, "matching_bore")
        m24 = Goal("bolt", "any", "m24", "matching_bore")
        m36 = Goal("nut", "any", "m36", "matching_hex")
        table = [
            ("Please fit the shortest bolt in its bore.", (small,), False),
            ("Slip the small bolt into the proper hole.", (small,), False),
            ("Lower the smaller of the bolts into its hole.", (small,), False),
            ("The short bolt goes in the bore.", (small,), False),
            ("Put the biggest bolt into its bore.", (large,), False),
            ("Set the longer bolt inside the corresponding hole.", (large,), False),
            ("Guide the large bolt into its bore.", (large,), False),
            ("Fit the longest bolt into the hole.", (large,), False),
            ("Fit the bolt closest to the tray in its bore.", (near,), False),
            ("The bolt nearest the tray goes in its hole.", (near,), False),
            ("Seat the bolt nearer to the tray in its own bore.", (near,), False),
            ("Seat the bolt farthest from the fixture in its hole.", (far,), False),
            ("The bolt further from the fixture goes in its bore.", (far,), False),
            ("Set the M-24 bolt in its hole.", (m24,), False),
            ("Insert the M24×70 bolt in its bore.", (m24,), False),
            ("Fit the bolt in the M24 hole.", (m24,), False),
            ("Seat the m 36 nut in the hex recess.", (m36,), False),
            ("Drop the washer into the tray.", (washer,), False),
            ("Pick up and place the washer in the tray.", (washer,), False),
            ("Move the washer across and drop it into the tray.", (washer,), False),
            ("Fit the nut into its pocket and put the smaller bolt in its hole.", (nut, small), False),
            ("Seat the shortest bolt into its hole; put the nut in its pocket.", (small, nut), False),
            ("Place the short bolt in its hole, after seating the nut in its pocket.", (nut, small), True),
            ("After fitting the smaller bolt in its hole, lower the nut into its pocket.", (small, nut), True),
            ("Before fitting the smaller bolt into its hole, place the nut in its pocket.", (nut, small), True),
            ("Seat the nut in its pocket before placing the smaller bolt into its hole.", (nut, small), True),
            ("The washer goes in the tray, then seat the nut in its pocket.", (washer, nut), True),
            ("First, fit the short bolt in its bore. Next, put the washer in the tray.", (small, washer), True),
            ("Put the nut in its pocket first, and the washer in the tray.", (nut, washer), True),
            ("Fit the longer bolt in its hole and then put the nut in its pocket.", (large, nut), True),
            ("Place the washer and the nut in the tray.", (washer, Goal("nut", "any", None, "tray")), False),
            ("Place the washer in the tray, the larger bolt in its bore, and the nut in its pocket.",
             (washer, large, nut), False),
            ("The nut farthest from the M24 pocket goes into its own pocket.",
             (Goal("nut", "farthest:hex_m24", None, "matching_hex"),), False),
        ]
        for phrase, goals, ordered in table:
            with self.subTest(phrase=phrase):
                self.assertEqual(parse_rules(phrase), GoalSpec(goals, ordered))

    def test_rejects_invalid_or_unsupported_specs(self):
        valid = '{"goals":[{"kind":"bolt","pick":"nearest:tray","size":null,"seat":"matching_bore"}],"ordered":true}'
        self.assertEqual(decode_spec(valid),
                         GoalSpec((Goal("bolt", "nearest:tray", None, "matching_bore"),), True))
        for invalid in [valid + " narrative", valid.replace("true", '"true"'),
                        valid.replace("true", 'true,"ordered":false'),
                        valid.replace('"nearest:tray"', '[]'),
                        valid.replace('"nearest:tray"', '"nearest:factory"'),
                        valid.replace('"matching_bore"', '"matching_hex"'),
                        valid.replace("null", '"m36"'),
                        valid.replace("null", 'null,"action":[0,0]'),
                        "{}", '{"goals":[],"ordered":false}']:
            with self.subTest(raw=invalid):
                self.assertIsNone(decode_spec(invalid))
        for text in ("Wave to me.", "Do not put the bolt in the tray.",
                     "Put the M36 nut in the M30 pocket.", "Place the M24 washer in the tray."):
            self.assertIsNone(parse_rules(text))

    def test_detected_sizes_distances_and_partial_order(self):
        poses = Scene(["bolt_m30x100", "bolt_m16x50", "nut_m36"])
        for phrase, part, seat in [
            ("Put the smaller bolt into its hole.", "bolt_m16x50", "bore_m16"),
            ("Put the bolt nearest the tray in its hole.", "bolt_m30x100", "bore_m30"),
            ("Put the bolt farthest from the fixture in its hole.", "bolt_m16x50", "bore_m16"),
            ("Seat the nut in its matching pocket.", "nut_m36", "hex_m36"),
        ]:
            goal = ground_spec(parse_rules(phrase), poses)[2][0]
            self.assertEqual((goal.part, goal.seat), (part, seat))
        a, b = "Put the M24 bolt into its hole", "seat the nut in its pocket"
        self.assertIsNone(ground_spec(parse_rules(a + " then " + b), poses, partial=True))
        self.assertEqual(ground_spec(parse_rules(a + " and " + b), poses, partial=True)[2][0].part,
                         "nut_m36")
        exact = dict(TASKS["nut_m24_to_hex_m24"], ordered=False)
        target = ground_template(exact, poses)[2][0]
        self.assertEqual((target.name, target.part, target.seat), ("nut", "nut_m36", "hex_m36"))

    def test_rules_first_and_lm_only_on_rule_miss_or_ambiguity(self):
        policy = TrackedPolicy()
        policy.model = arm_model()
        policy.camera = object.__new__(CameraPoses)
        policy.camera._bind({}, ())
        policy.tasks = TASKS
        policy.lm = SimpleNamespace(parse=Mock(return_value=parse_rules("Put the washer in the tray.")))
        instruction = "Pop the circular spacer into the receptacle."
        episode = policy._episode(dict(task_id="3", instruction=instruction))
        policy.lm.parse.assert_called_once_with(instruction)
        parts = ["bolt_m16x50", "washer_m33"]
        episode.poses.parts = Scene(parts).parts
        goals, _ = episode.driver.ground(partial=False)
        self.assertEqual(goals[0].part, "washer_m33")
        policy.lm.parse.reset_mock()
        instruction = "Insert the smaller bolt in its own hole and put the nut in its pocket."
        episode = policy._episode(dict(task_id="3", instruction=instruction))
        episode.poses.parts = Scene(["bolt_m16x50", "bolt_m24x70", "nut_m36"]).parts
        goals, _ = episode.driver.ground(partial=False)
        policy.lm.parse.assert_not_called()
        self.assertEqual([(goal.part, goal.seat) for goal in goals],
                         [("bolt_m16x50", "bore_m16"), ("nut_m36", "hex_m36")])
        policy.lm.parse.return_value = parse_rules("Put the bolt and the nut in the tray.")
        episode = policy._episode(dict(task_id="3", instruction=instruction))
        episode.poses.parts = Scene(["bolt_m16x50", "bolt_m24x70", "nut_m30", "nut_m36"]).parts
        episode.poses.observation = {}
        policy.lm.parse.assert_not_called()
        goals, _ = episode.driver.ground(partial=False)
        policy.lm.parse.assert_called_once_with(instruction)
        self.assertEqual([(goal.part, goal.seat) for goal in goals],
                         [("bolt_m16x50", "bore_m16"), ("nut_m30", "hex_m30")])
        episode.driver.ground(partial=False)
        policy.lm.parse.assert_called_once_with(instruction)

        policy.lm.parse.reset_mock()
        policy.lm.parse.return_value = parse_rules("Put the M36 nut into the tray.")
        instruction = "Put the nut into the tray."
        episode = policy._episode(dict(task_id="3", instruction=instruction))
        episode.poses.parts = Scene(["nut_m24", "nut_m36"]).parts
        goals, _ = episode.driver.ground(partial=False)
        policy.lm.parse.assert_called_once_with(instruction)
        self.assertEqual(goals[0].part, "nut_m36")

    def test_dispatch_waits_for_scan_before_grounding(self):
        policy = TrackedPolicy()
        policy.model = arm_model()
        policy.camera = object.__new__(CameraPoses)
        policy.camera._bind({}, ())
        policy.tasks, policy.lm = TASKS, None
        episode = policy._episode(dict(task_id="2", instruction="Put the short bolt in its bore."))
        driver = episode.driver
        self.assertIsInstance(driver, TrackedControl)
        self.assertEqual(driver.goals, [])
        def scan(view=0):
            if view == 1:
                episode.poses.parts = Scene(["bolt_m16x50", "bolt_m30x100"]).parts
            yield driver._move("scan", driver.zero)
        driver._scan = scan
        self.assertEqual(next(episode.actions).phase, "scan")
        self.assertEqual(next(episode.actions).phase, "scan")
        self.assertEqual(next(episode.actions).phase, "return_from_park")
        self.assertEqual(driver.goals[0].part, "bolt_m16x50")
