"""Offline damped least-squares control on a private kinematics state."""

from dataclasses import replace

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from .poses import Pose
from .safety import ArmSafety, FLANGE_SPEED_TARGET, JOINTS, JOINT_LIMITS, UnsafeMotion


class ArmController:
    def __init__(self, model, home, base_z):
        self.model = model
        self.data = mujoco.MjData(model)
        self.site = model.site("gripperframe").id
        self.base = np.array([0.0, 0.0, base_z])
        self.q = np.array(home)
        self.limits = model.jnt_range[:6].copy()
        self.limits[JOINTS] = JOINT_LIMITS
        self.jac = np.zeros((6, model.nv))
        self.safety = ArmSafety(model)

    def solve(self, tcp, initial=None):
        q = np.clip(self.q if initial is None else initial, *self.limits.T)
        for _ in range(110):
            self.data.qpos[:6] = q
            mujoco.mj_kinematics(self.model, self.data)
            mujoco.mj_comPos(self.model, self.data)
            pos = self.data.site_xpos[self.site]
            rot = self.data.site_xmat[self.site].reshape(3, 3)
            err = Rotation.from_matrix(tcp.rot @ rot.T).as_rotvec()
            error = np.r_[tcp.pos + self.base - pos, err]
            if max(abs(error)) < 0.0001:
                self.safety.check_position(q)
                return q
            mujoco.mj_jacSite(self.model, self.data, self.jac[:3],
                              self.jac[3:], self.site)
            j = self.jac[:, :6]
            dq = j.T @ np.linalg.solve(j @ j.T + 0.0004 * np.eye(6), error)
            q += dq / max(1.0, max(abs(dq)) / 0.16)
            q = np.clip(q, *self.limits.T)
        raise ValueError("Waypoint beyond local IK reach")

    def pose_at(self, q):
        self.data.qpos[:6] = q
        mujoco.mj_kinematics(self.model, self.data)
        pos = self.data.site_xpos[self.site].copy() - self.base
        rot = self.data.site_xmat[self.site].reshape(3, 3).copy()
        return Pose(pos, rot)

    def moves(self, waypoint, speed):
        segments = []
        try:
            dest = self.solve(waypoint.tcp)
        except UnsafeMotion:
            raise
        except ValueError:
            wrist = self.data.qpos[5]
            limit = self.limits[5, int(wrist > 0)]
            if abs(wrist - limit) > 0.001 or waypoint.phase not in (
                    "approach", "transport", "retreat"):
                raise
            current = self.pose_at(self.q)
            high = current.pos.copy()
            high[2] = max(high[2], 0.405 - self.base[2])
            safe = replace(waypoint, tcp=Pose(high, current.rot))
            raised = self.solve(safe.tcp)
            alternate = raised.copy()
            alternate[5] -= np.sign(wrist) * 2 * np.pi
            alternate[5] = np.clip(alternate[5], *self.limits[5])
            dest = self.solve(waypoint.tcp, alternate)
            # Turn the wrist at clearance, then descend with legal joints.
            turn = raised.copy()
            turn[5] = dest[5]
            turned = replace(safe, tcp=self.pose_at(turn))
            segments.extend(((safe, raised, 4), (turned, turn, 0)))
        segments.append((waypoint, dest, waypoint.settle_steps))
        start = self.q
        plans = []
        for active, target, settle in segments:
            plans.append((active, self._plan_steps(start, target, speed), settle))
            start = target
        for active, targets, settle in plans:
            for dq in self._execute(targets, settle):
                yield active, dq

    def trajectory(self, waypoint, speed):
        for _, dq in self.moves(waypoint, speed):
            yield dq

    def joint_steps(self, dest, speed, settle_steps):
        yield from self._execute(self._plan_steps(self.q, dest, speed), settle_steps)

    def _plan_steps(self, start, dest, speed):
        self.safety.check_position(start)
        self.safety.check_position(dest)
        delta = dest - start
        travel_steps = int(np.ceil(max(abs(delta)) / (0.044 * speed)))
        while True:
            ramp = min(9, max(1, (travel_steps + 1) // 2))
            n = max(1, travel_steps + ramp - 1)
            ticks = np.arange(1, n + 1)
            weights = np.minimum(ramp, np.minimum(ticks, n + 1 - ticks))
            progress = weights.cumsum() / weights.sum()
            targets = np.vstack((start, start + progress[:, None] * delta))
            targets[-1] = dest
            peak = max(self.safety.step_speed(a, b) for a, b in zip(targets, targets[1:]))
            if peak <= FLANGE_SPEED_TARGET:
                return targets[1:]
            travel_steps = max(travel_steps + 1, int(np.ceil(travel_steps * peak / FLANGE_SPEED_TARGET)))

    def _execute(self, targets, settle_steps):
        for target in targets:
            step = target - self.q
            self.q = target
            yield step
        for _ in range(settle_steps):
            yield np.zeros(6)

    def correction(self, dq, measured):
        while max(self.safety.step_speed(q, q + dq) for q in (self.q, measured)) > FLANGE_SPEED_TARGET:
            dq = dq * .5
        self.q = self.q + dq
        return dq
