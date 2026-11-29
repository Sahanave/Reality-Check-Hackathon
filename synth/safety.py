"""Protective-stop limits for the UR12e in its base_link frame."""

import mujoco
import numpy as np


BOX_MIN = np.array([-.50, -.60, -.20])
BOX_MAX = np.array([.95, .45, np.inf])
JOINTS = [0, 2]
JOINT_LIMITS = np.deg2rad([[-258, -78], [-160, -30]])
FLANGE_SPEED_LIMIT = .6
FLANGE_SPEED_TARGET = FLANGE_SPEED_LIMIT - .1
JOINT_ORIGINS = ("shoulder_link", "upper_arm_link", "forearm_link",
                 "wrist_1_link", "wrist_2_link", "wrist_3_link", "tool0")
CONTROL_DT = .05
PHYSICS_DT = .005
SUBSTEPS = round(CONTROL_DT / PHYSICS_DT)


class UnsafeMotion(ValueError):
    """A candidate violates a protective-stop position limit."""


class ArmSafety:
    def __init__(self, model):
        self.model = model
        self.data = mujoco.MjData(model)
        self.base = model.body("base_link").id
        self.origins = [model.body(name).id for name in JOINT_ORIGINS]
        self.flange_jac = np.zeros((3, model.nv))

    def check_position(self, q):
        joints = q[JOINTS]
        if not np.isfinite(q).all() or np.any(joints < JOINT_LIMITS[:, 0]) or np.any(
                joints > JOINT_LIMITS[:, 1]):
            raise UnsafeMotion("Joint target outside the J1/J3 safety limits")
        self.data.qpos[:6] = q
        mujoco.mj_kinematics(self.model, self.data)
        base_rot = self.data.xmat[self.base].reshape(3, 3)
        positions = (self.data.xpos[self.origins] - self.data.xpos[self.base]) @ base_rot
        outside = np.any((positions < BOX_MIN) | (positions > BOX_MAX), axis=1)
        if outside.any():
            origin = JOINT_ORIGINS[np.flatnonzero(outside)[0]]
            raise UnsafeMotion(f"{origin} outside the joint-origin safety box")

    def step_speed(self, start, end):
        """Validate interpolated positions and return peak predicted flange speed."""
        dq = end - start
        peak = 0.
        for i in range(SUBSTEPS + 1):
            q = end if i == SUBSTEPS else start + (i / SUBSTEPS) * dq
            self.check_position(q)
            if dq.any():
                mujoco.mj_comPos(self.model, self.data)
                mujoco.mj_jacBody(self.model, self.data, self.flange_jac, None, self.origins[-1])
                speed = np.linalg.norm(self.flange_jac[:, :6] @ dq) / CONTROL_DT
                peak = max(peak, speed)
            else:
                break
        return peak
