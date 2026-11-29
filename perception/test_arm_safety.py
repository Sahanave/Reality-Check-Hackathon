"""Protective-stop regression tests on the policy's robot-only model."""

import unittest

import numpy as np

from synth.control import ArmController
from synth.safety import FLANGE_SPEED_LIMIT, FLANGE_SPEED_TARGET, UnsafeMotion

from .kinematics import BASE_Z, HOME_Q, arm_model
from .tracked_poses import PARKS


class ArmSafetyTest(unittest.TestCase):
    def setUp(self):
        self.arm = ArmController(arm_model(), HOME_Q, BASE_Z)

    def test_rejects_joint_and_link_limits_before_emitting_steps(self):
        start = self.arm.q.copy()
        for index, value in ((0, -258.1), (0, -77.9), (2, -160.1), (2, -29.9)):
            dest = start.copy()
            dest[index] = np.deg2rad(value)
            with self.assertRaisesRegex(UnsafeMotion, "J1/J3"):
                next(self.arm.joint_steps(dest, .9, 0))
        dest = start.copy()
        dest[:3] = [-1.55, -1.55, -1.65]
        with self.assertRaisesRegex(UnsafeMotion, "safety box"):
            next(self.arm.joint_steps(dest, .9, 0))
        np.testing.assert_array_equal(start, self.arm.q)

    def test_rejects_unsafe_interior_between_valid_endpoints(self):
        start = np.array([-2.097, -.293, -2.701, -.630, 1.166, .902])
        dest = np.array([-3.144, -.656, -2.296, -1.644, 1.529, -.094])
        self.arm.safety.check_position(start)
        self.arm.safety.check_position(dest)
        self.arm.q = start.copy()
        with self.assertRaisesRegex(UnsafeMotion, "forearm_link"):
            next(self.arm.joint_steps(dest, .9, 0))
        np.testing.assert_array_equal(start, self.arm.q)

    def test_retimes_flange_speed_without_shortening_move(self):
        start = self.arm.q.copy()
        dest = start + np.array([-.036, -.036, -.036, 0., 0., 0.])
        self.assertGreater(self.arm.safety.step_speed(start, dest), FLANGE_SPEED_LIMIT)
        deltas = list(self.arm.joint_steps(dest, .9, 0))
        self.assertGreater(len(deltas), 1)
        for dq in deltas:
            self.assertLessEqual(np.max(np.abs(dq)), .05)
            self.assertLessEqual(self.arm.safety.step_speed(start, start + dq), FLANGE_SPEED_TARGET)
            start = start + dq
        np.testing.assert_allclose(start, dest)

    def test_camera_parks_and_returns_are_safe(self):
        for park in PARKS:
            list(self.arm.joint_steps(park, .9, 3))
            np.testing.assert_array_equal(park, self.arm.q)
            list(self.arm.joint_steps(np.array(HOME_Q), .9, 3))
            np.testing.assert_array_equal(HOME_Q, self.arm.q)
