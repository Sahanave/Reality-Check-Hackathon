"""Regressions for seat fusion, spiral bounds, and reserved release steps."""

import unittest
from types import SimpleNamespace

import numpy as np

from .camera_poses import Pose
from .insertion import insert, spiral
from .tracked_poses import TrackedPoses
from synth.placements import Placement, Waypoint


class InsertionTest(unittest.TestCase):
    def test_spiral(self):
        points, yaw = zip(*spiral())
        delta = np.diff(points, axis=0, prepend=np.zeros((1, 3)))
        np.testing.assert_allclose(np.linalg.norm(delta, axis=1), .0025)
        radius = np.linalg.norm(points, axis=1)
        self.assertTrue(np.all(np.diff(radius) > 0))
        self.assertAlmostEqual(radius[-1], .008)
        self.assertEqual(set(np.round(np.rad2deg(yaw))), {-10., 10.})

    def test_height_feedback_and_reserved_release(self):
        class Arm:
            def __init__(self):
                self.q = np.zeros(6)

            def moves(self, wp, speed):
                self.q[:3] = wp.tcp.pos
                yield wp, np.zeros(6)

        goal = Placement("nut", "nut_m30", "hex_m30")
        wp = Waypoint("place_or_insert", Pose(np.zeros(3), np.eye(3)), .39, 0,
                      goal.name, goal.part, goal.seat)
        for budget, high, expected in (
                (1200, .001, ["insert_probe"]),
                (34, .008, ["insert_probe"]),
                (1200, .008, ["insert_probe", "insert_raise", "insert_shift",
                              "insert_lower"])):
            arm = Arm()
            p = dict(ee_pos=np.zeros(3), ee_quat=[1., 0., 0., 0.])
            poses = SimpleNamespace(
                held=SimpleNamespace(offset=Pose(np.array([.01, 0., 0.]),
                                                 np.eye(3))), proprio=p,
                seat=lambda *_: wp.tcp)
            driver = SimpleNamespace(poses=poses, arm=arm, events=[], steps=0,
                                     attempts={"nut": 1}, budget=budget,
                                     goals=[goal])
            def move(phase, dq, opening, **unused):
                driver.steps += 1
                return phase
            driver._move = move
            phases = []
            for phase in insert(driver, wp, goal):
                phases.append(phase)
                p["ee_pos"] = arm.q[:3].copy()
                if phase == "insert_probe":
                    p["ee_pos"][2] += high
                if phase == "insert_raise":
                    self.assertAlmostEqual(arm.q[2], high + .005)
            self.assertEqual(phases, expected)
            self.assertEqual(driver.events[0]["steps"], len(expected))
            self.assertGreaterEqual(budget - driver.steps, 32)

    def test_goal_body_to_pocket_offset_and_cache(self):
        class GoalCamera:
            aliases = {"nut": "nut_m30"}
            goals = {"nut": {"seat": "hex_m30"}}
            tray = []
            calls = 0

            def update(self, obs):
                self.calls += 1

            def get(self, name):
                return dict(centre=np.array([.64, .04, -.08]))

        camera = GoalCamera()
        tracker = TrackedPoses(camera)
        tracker.observation = {"goal": {"left": "...", "right": "..."}}
        for _ in range(2):
            tracker.scene = {"fixture": [0., 0., 0.], "seats": {
                "hex_m30": {"centre": np.array([.60, .02, -.10])}}}
            fixture_body = tracker.seat("nut", "hex_m30")
            tracker._apply_goal_centres()
            desired = tracker.seat("nut", "hex_m30")
            np.testing.assert_allclose(desired.pos,
                .5 * (fixture_body.pos + camera.get("nut")["centre"]))
        self.assertEqual(camera.calls, 1)


if __name__ == "__main__":
    unittest.main()
