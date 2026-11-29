"""Shared waypoint driver for temporal camera poses and true-pose controls."""

from collections import Counter
from dataclasses import dataclass, replace

import numpy as np

from synth.placements import GraspFailure, Waypoint, placement
from synth.safety import UnsafeMotion
from synth.skills import m30_tray_lying

from .camera_poses import Pose
from .insertion import insert
from .tracked_poses import (EmptyGrasp, MissingPart, PARKS, SCAN_FRAMES,
                            TrackedPoses)


@dataclass
class Motion:
    phase: str
    dq: np.ndarray
    opening: float
    name: str | None
    capture: bool = False


class TrackedControl:
    """Yield one joint delta per observation until the environment ends."""

    def __init__(self, arm, poses, skill, goals, *, ordered=False, budget=1200,
                 ground=None):
        self.arm = arm
        self.poses = poses
        self.camera = isinstance(poses, TrackedPoses)
        self.skill = skill
        self.goals = goals
        self.ordered = ordered
        self.ground = ground
        self.home = arm.q.copy()
        self.relooks = Counter()
        self.attempts = Counter()
        self.events = []
        self.budget = budget
        self.steps = 0
        self.speed = .9
        self.zero = np.zeros(6)

    def _move(self, phase, dq, opening=1., *, name=None, capture=False):
        self.steps += 1
        if self.camera:
            self.poses.command(name, phase, opening)
        return Motion(phase, dq, opening, name, capture)

    def _joints(self, phase, target):
        for dq in self.arm.joint_steps(target, self.speed, 3):
            yield self._move(phase, dq)

    def _scan(self, view=0):
        park = PARKS[view]
        yield from self._joints("park", park)
        while True:
            # Tick against actual joints, including backlash and servo lag.
            # A displaced arm must never allow inference over the work area.
            while not self.poses.is_clear(park):
                p = self.poses.proprio
                error = park - np.asarray(p["joint_pos"])
                correction = self.zero
                if (np.max(np.abs(p["joint_vel"])) < .09 and
                        np.max(abs(error)) >= .018):
                    correction = np.clip(error * .25, -.012, .012)
                    correction = self.arm.correction(correction, np.asarray(p["joint_pos"]))
                yield self._move("park", correction)
            yield self._move("scan", self.zero, capture=True)
            if self.poses.is_clear(park):
                self.poses.sample()
                if len(self.poses.samples) == SCAN_FRAMES:
                    self.poses.finish_scan()
                    return
            else:
                self.poses.samples.clear()

    def _leave_park(self):
        # Rejoin the skill's original IK branch before its next waypoint.
        yield from self._joints("return_from_park", self.home)

    def _ensure_part(self, name):
        while self.poses.get(name) is None and self.relooks[name] < 3:
            self.relooks[name] += 1
            self.events.append(dict(event="relook", part=name,
                                    attempt=self.relooks[name]))
            yield from self._scan(self.relooks[name])
        if self.poses.get(name) is None:
            raise MissingPart(name)
        self.relooks.pop(name, None)

    def _recover(self):
        # Open where the motion stopped, then retract vertically before park.
        for _ in range(12):
            yield self._move("recover_open", self.zero)
        palm = self.arm.pose_at(self.arm.q)
        high = palm.pos.copy()
        high[2] = max(high[2], .12)
        wp = Waypoint("retreat", Pose(high, palm.rot), 1., 6)
        try:
            for _, dq in self.arm.moves(wp, self.speed):
                yield self._move("recover_retract", dq)
        except ValueError as exc:
            self.events.append(dict(event="retract_error", detail=str(exc)))

    def _place(self, goal):
        plan = (m30_tray_lying(self.poses) if (self.skill == "m30_tray_lying"
                and goal.name == "bolt" and goal.part == "bolt_m30x100"
                and goal.seat == "tray")
                else placement(self.poses, goal, crowded=len(self.goals) > 1))
        previous = None
        inserted = original = None
        for wp in plan:
            if inserted is not None and wp.phase in ("release", "retreat"):
                delta = wp.tcp.pos - original.pos
                wp = replace(wp, tcp=Pose(inserted.pos + delta, inserted.rot))
            for active, dq in self.arm.moves(wp, self.speed):
                yield self._move(active.phase, dq, active.gripper, name=wp.name)
            if self.camera and wp.phase == "lift" and previous != "lift":
                self.poses.check_lift()
            if (self.camera and wp.phase == "transport" and not wp.regrasp
                    and goal.seat.startswith("bore_") and goal.part.startswith("bolt_")):
                self.poses.check_grip()
            if (self.camera and wp.phase == "place_or_insert" and
                    not wp.regrasp and goal.seat.startswith(("bore_", "hex_"))
                    and goal.part.startswith(("bolt_", "nut_"))):
                original = wp.tcp
                inserted = yield from insert(self, wp, goal)
            # Some skills stage a part, release it, then grasp it again
            # within the same generator. Refresh before it resumes.
            if self.camera and wp.phase == "retreat" and self.poses.pending:
                yield from self._scan()
                if wp.regrasp:
                    yield from self._ensure_part(wp.name)
                    yield from self._leave_park()
            previous = wp.phase

    def _distance(self, goal):
        try:
            part = self.poses.part(goal.name)
            target = self.poses.seat(goal.name, goal.seat)
            return np.linalg.norm(part.pos - target.pos)
        except MissingPart:
            return -1.

    def actions(self):
        try:
            yield from self._actions()
        except UnsafeMotion as exc:
            self.events.append(dict(event="unsafe_park", detail=str(exc)))
            while True:
                yield self._move("await_deadline", self.zero)

    def _actions(self):
        if self.camera:
            yield from self._scan()
        if self.ground is not None:
            for view in range(len(PARKS)):
                result = self.ground(partial=view == len(PARKS) - 1)
                if result is not None:
                    self.goals, self.ordered = result
                    break
                if view + 1 < len(PARKS):
                    yield from self._scan(view + 1)
        queue = list(self.goals)
        exhausted = set()
        while True:
            if not queue:
                if self.camera:
                    exhausted = {n for n in exhausted
                                 if self.poses.get(n) is None}
                queue = [g for g in self.goals if g.name not in exhausted]
                if self.ordered and exhausted:
                    queue.clear()
                if not queue:
                    # Three failed relooks for every remaining target. Keep
                    # the cell clear and respect the environment's deadline.
                    yield self._move("await_deadline", self.zero)
                    continue
                if not self.ordered:
                    queue.sort(key=self._distance, reverse=True)
            goal = queue.pop(0)
            try:
                if self.camera:
                    yield from self._ensure_part(goal.name)
                    yield from self._leave_park()
                self.attempts[goal.name] += 1
                yield from self._place(goal)
            except MissingPart as exc:
                if self.relooks[exc.name] >= 3:
                    exhausted.add(goal.name)
                    if self.ordered:
                        queue.clear()
                self.events.append(dict(event="missing", part=exc.name))
            except (EmptyGrasp, GraspFailure, ValueError) as exc:
                self.events.append(dict(event="retry", part=goal.name,
                                        detail=str(exc)))
                if self.ordered:
                    queue.insert(0, goal)
                yield from self._recover()
                if self.camera:
                    yield from self._scan()
