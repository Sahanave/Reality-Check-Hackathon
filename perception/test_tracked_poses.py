"""Regression checks for clear-only inference and measured grip tracking."""

import unittest
from types import SimpleNamespace

import numpy as np

from .camera_poses import yaw_matrix
from .tracked_control import TrackedControl
from .tracked_poses import EmptyGrasp, PARK, SCAN_FRAMES, TrackedPoses


class Camera:
    aliases = {"bolt": "bolt_m16x50"}
    goals = {"bolt": {"part": "bolt", "seat": "bore_m16"}}
    tray = []
    threshold = .5

    def __init__(self):
        self.calls = 0

    def update(self, obs):
        self.obs = obs

    def _scene(self):
        self.calls += 1
        xyz, seen = self.obs["images"]
        return dict(fixture=[.5, .01, -1.5], seats={
            "bore_m16": dict(centre=xyz, axis=[0., 0., 1.])}, parts={
                "bolt_m16x50": dict(centre=xyz, axis=np.array([1., 0., 0.]),
                                    presence=float(seen), confidence=.9)})


def frame(joints=PARK, pos=(0., 0., 0.), quat=(1., 0., 0., 0.), opening=1.,
          centre=(.51, -.03, -.14), seen=True):
    return dict(images=(np.array(centre), seen), proprio=dict(
        joint_pos=list(joints), joint_vel=[0.] * 6, ee_pos=list(pos),
        ee_quat=list(quat), gripper=opening))


class TrackingTest(unittest.TestCase):
    def setUp(self):
        self.camera = Camera()
        self.poses = TrackedPoses(self.camera)

    def scan(self, seen=True):
        for x in (.51, .50, .51, .52, 1.0):
            self.poses.update(frame(centre=(x, -.03, -.14), seen=seen))
            self.poses.sample()
        self.poses.finish_scan()

    def test_rotated_palm_median_release_and_occluded_seat(self):
        self.scan()
        tracker = self.poses
        centre = tracker.part("bolt").pos
        np.testing.assert_allclose(centre, [.51, -.03, -.14])
        with self.assertRaises(RuntimeError):
            tracker.sample()  # One observation cannot count twice.
        quat = [2**-.5, 0., 0., 2**-.5]
        rot = yaw_matrix(np.pi / 2)
        palm = np.array([.49, -.04, -.02])
        tracker.update(frame(joints=np.zeros(6), pos=palm, quat=quat))
        with self.assertRaises(RuntimeError):
            tracker.sample()
        tracker.command("bolt", "grasp", .203)
        tracker.update(frame(joints=np.zeros(6), pos=palm, quat=quat,
                             opening=.203))
        tracker.command("bolt", "lift", .203)
        offset = rot.T @ (centre - palm)
        offset[1] = 0.
        raised = palm + [.03, .08, .18]
        tracker.update(frame(pos=raised, opening=.203))
        tracker.check_lift()
        held = tracker.part("bolt")
        np.testing.assert_allclose(held.pos, raised + offset)
        np.testing.assert_allclose(held.rot[:, 0], rot.T[:, 0], atol=1e-12)
        np.testing.assert_allclose(tracker.get("bolt_m16x50")["head"],
                                   held.pos + .025 * held.rot[:, 0])
        np.testing.assert_allclose(tracker.get_seat("bore_m16")["centre"],
                                   centre)
        with self.assertRaises(RuntimeError):
            tracker.sample()  # Even a held part at the park cannot trigger RGB.
        tracker.command("bolt", "release", 1.)
        tracker.update(frame(opening=.7))
        self.assertIsNotNone(tracker.get("bolt"))
        tracker.update(frame(opening=.95))
        self.assertIsNone(tracker.get("bolt"))
        self.assertEqual(self.camera.calls, SCAN_FRAMES)
        self.scan(seen=False)
        self.assertIsNone(tracker.get("bolt"))
        self.scan()
        self.assertIsNotNone(tracker.get("bolt"))

    def test_delayed_closure_and_empty_or_low_lift(self):
        self.scan()
        t = self.poses
        t.command("bolt", "grasp", .203)
        t.update(frame(opening=.95))
        t.command("bolt", "lift", .203)
        t.update(frame(pos=(0, 0, .04), opening=.203))
        with self.assertRaises(EmptyGrasp):
            t.check_lift()
        t.update(frame(pos=(0, 0, .18), opening=.1999))
        with self.assertRaises(EmptyGrasp):
            t.check_lift()
        t.update(frame(pos=(0, 0, .18), opening=.203))
        t.check_lift()
        self.assertAlmostEqual(t.part("bolt").pos[2], -.14 + .18)

    def test_transport_detects_grip_opening_returning_to_free_value(self):
        self.scan()
        t = self.poses
        t.command("bolt", "grasp", .203)
        t.update(frame(opening=.215))
        t.command("bolt", "lift", .203)
        t.update(frame(pos=(0, 0, .18), opening=.215))
        t.check_lift()
        t.command("bolt", "transport", .203)
        t.update(frame(pos=(.1, 0, .18), opening=.215))
        t.check_grip()
        t.update(frame(pos=(.2, 0, .18), opening=.1999))
        with self.assertRaisesRegex(EmptyGrasp, "Grip lost in transport"):
            t.check_grip()
        self.assertEqual(self.camera.calls, SCAN_FRAMES)

    def test_missing_target_three_relooks_then_stays_active(self):
        class Arm:
            q = PARK.copy()

            def joint_steps(self, dest, speed, settle_steps):
                delta = dest - self.q
                self.q = dest.copy()
                yield delta

        arm = Arm()
        goal = SimpleNamespace(name="bolt", seat="bore_m16")
        driver = TrackedControl(arm, self.poses, "bolt_to_tray", [goal])
        actions = driver.actions()
        for _ in range(50):
            action = next(actions)
            self.poses.update(frame(joints=arm.q, seen=False))
        self.assertEqual(action.phase, "await_deadline")
        self.assertEqual(self.poses.scans, 4)
        self.assertEqual(self.camera.calls, SCAN_FRAMES * 4)
        self.assertEqual(driver.relooks, {"bolt": 3})


if __name__ == "__main__":
    unittest.main()
