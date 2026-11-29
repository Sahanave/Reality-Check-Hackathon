"""Temporal pose source for scripted skills. Distances use base metres."""

from dataclasses import dataclass

import numpy as np

from .camera_poses import BOLTS, PlacementPoses, Pose, body_pose
from .geometry import axis_and_hex, palm_rotation
from .kinematics import GOAL_Q

# Collision-free posture from the public clear-arm study. The fixed base stays
# visible, but the moving links clear the parts in both views.
PARK = np.array([-1.72, -1.45, -2.60, -1.365526, 1.570474, .615173307])
PARKS = np.tile(PARK, (4, 1))
PARKS[:, 0] += [0., -.12, .12, -.22]
SCAN_FRAMES = 5


class MissingPart(LookupError):
    def __init__(self, name):
        super().__init__(f"No clear-view detection for {name}")
        self.name = name


class EmptyGrasp(Exception):
    """The measured opening or palm displacement failed the lift check."""


def median_angle(values):
    angles = np.asarray(values)
    delta = angles - angles[0]
    return angles[0] + np.median(np.arctan2(np.sin(delta), np.cos(delta)))


def median_estimate(rows, kind):
    # Use an actual measured orientation. Equivalent nut flats, opposite nut
    # faces and free bolt roll must not count as large rotation differences.
    axes = np.array([row["axis"] for row in rows], dtype=float)
    axes /= np.maximum(np.linalg.norm(axes, axis=1, keepdims=True), 1e-12)
    dots = axes @ axes.T
    distance = np.arccos(np.clip(dots if kind in BOLTS else abs(dots), -1, 1))
    if "hex" in rows[0]:
        rot = np.array([body_pose(kind, row).rot for row in rows])
        angles = np.arange(3) * np.pi / 3
        flats = (rot[:, :, :1] * np.cos(angles) +
                 rot[:, :, 1:2] * np.sin(angles))
        best = abs(np.einsum('id,jdk->ijk', rot[:, :, 0], flats)).max(axis=2)
        distance += np.arccos(np.clip(best, 0., 1.))
    out = dict(rows[int(np.argmin(distance.sum(axis=1)))])
    out["centre"] = np.median([r["centre"] for r in rows], axis=0)
    for key in ("presence", "confidence"):
        if key in out:
            out[key] = float(np.median([r[key] for r in rows]))
    if kind in BOLTS:
        out.update(bolt_points(kind, out["centre"], out["axis"]))
    return out


def bolt_points(kind, centre, axis):
    length, head, _ = BOLTS[kind]
    return dict(head=centre + axis * (length / 2),
                tip=centre - axis * ((length + head) / 2))


@dataclass
class Grip:
    kind: str
    offset: Pose
    palm_z: float
    estimate: dict


class TrackedPoses(PlacementPoses):
    """Wrap CameraPoses. Feed every observation and each active jaw command.

    The shared driver requests a scan only after the arm parks. Call sample()
    once per distinct clear frame, then finish_scan() to publish the median.
    """

    def __init__(self, camera):
        self.camera = camera
        self.aliases = camera.aliases
        self.goals, self.tray = camera.goals, camera.tray
        self.refined = {}
        self.parts = {}
        self.scene = {}
        self.proprio = None
        self.observation = None
        self.samples = []
        self.goal_centres = None
        self.frame = self.last_sample = 0
        self.held = None
        self.candidate = None
        self.pending = set()
        self.phase = ""
        self.commanded = 1.
        self.target = None
        self.events = []
        self.scans = self.camera_frames = self.held_queries = 0

    def bind_goals(self, aliases, goals):
        self.camera = self.camera.for_scene(aliases, goals)
        self.aliases = self.camera.aliases
        self.goals, self.tray = self.camera.goals, self.camera.tray
        self.goal_centres = None
        self._apply_goal_centres()

    def is_clear(self, park=None):
        p = self.proprio
        if p is None or self.held is not None or self.candidate is not None:
            return False
        targets = PARKS if park is None else park
        error = abs(np.asarray(p["joint_pos"]) - targets)
        return (np.min(np.max(error, axis=-1)) < .018 and
                np.max(np.abs(p["joint_vel"])) < .09)

    def update(self, obs):
        self.observation = obs
        self.proprio = obs["proprio"]
        self.frame += 1
        grip = self.held or self.candidate
        if grip and self.commanded == 1. and self.proprio["gripper"] > .8:
            self.parts.pop(grip.kind, None)
            self.pending.add(grip.kind)
            self.held = self.candidate = None
            self.events.append(dict(event="release", kind=grip.kind,
                                    step=self.frame))
        if (self.candidate and self.phase in ("grasp", "lift") and
                self.commanded < 1. and self.proprio["gripper"] < .90):
            self.held, self.candidate = self.candidate, None

    def command(self, name, phase, opening):
        if (phase == "grasp" and opening < 1. and
                not (self.held or self.candidate)):
            self.candidate = self._grip_offset(name)
        if self.phase == "grasp" and phase == "lift":
            # The jaw may still be blocked against the table. Save the
            # settled pre-lift transform even if closure occurs in flight.
            if self.held:
                self.held = self._grip_offset(name)
            elif self.candidate:
                self.candidate = self._grip_offset(name)
        self.target, self.phase, self.commanded = name, phase, opening

    def _palm(self):
        return Pose(np.asarray(self.proprio["ee_pos"], dtype=float),
                    palm_rotation(self.proprio["ee_quat"]))

    def _grip_offset(self, name):
        kind = self.aliases.get(name, name)
        estimate = self.parts[kind]
        palm, part = self._palm(), body_pose(kind, estimate)
        local = palm.rot.T @ (part.pos - palm.pos)
        local[1] = 0.  # The palm's +y axis opens the jaws.
        return Grip(kind, Pose(local, palm.rot.T @ part.rot),
                    float(palm.pos[2]), estimate)

    def _loaded(self, opening):
        # At rest a free jaw reads command - 0.0031, with a mechanical
        # floor near 0.073. A loaded, partially closed jaw may differ by
        # only 0.002 from a free one (public simulator, calibration in LOG).
        return max(.082, self.commanded - .0018) < opening < .90

    def check_grip(self):
        if not self.held or not self._loaded(float(self.proprio["gripper"])):
            raise EmptyGrasp(f"Grip lost in transport for {self.target}")

    def check_lift(self):
        opening = float(self.proprio["gripper"])
        height = float(self.proprio["ee_pos"][2])
        grasp = self.held or self.candidate
        rise = height - grasp.palm_z if grasp else 0.
        ok = self.held is not None and rise >= .075 and self._loaded(opening)
        self.events.append(dict(event="lift", part=self.target, step=self.frame,
                                opening=opening, commanded=self.commanded,
                                rise_mm=1000 * rise, passed=bool(ok)))
        if not ok:
            raise EmptyGrasp(f"Lift check failed for {self.target}")

    def sample(self):
        if not self.is_clear() or self.last_sample == self.frame:
            raise RuntimeError("Scan requires a new settled, clear-arm frame")
        self.camera.update(self.observation)
        self.samples.append(self.camera._scene())
        self.last_sample = self.frame
        self.camera_frames += 1

    def finish_scan(self):
        if len(self.samples) != SCAN_FRAMES or not self.is_clear():
            raise RuntimeError("Incomplete clear-arm scan")
        frames, self.samples = self.samples, []
        fixture = np.array([f["fixture"] for f in frames])
        pose = np.median(fixture, axis=0)
        pose[2] = median_angle(fixture[:, 2])
        self.scene = dict(fixture=pose, seats={
            key: median_estimate([f["seats"][key] for f in frames], key)
            for key in frames[0]["seats"]})
        self._apply_goal_centres()
        refreshed = []
        for key in frames[0]["parts"]:
            rows = [f["parts"][key] for f in frames]
            seen = [r for r in rows if r["presence"] >= self.camera.threshold]
            if len(seen) > len(rows) // 2:
                self.parts[key] = median_estimate(seen, key)
                refreshed.append(key)
        self.events.append(dict(event="scan", step=self.frame,
                                refreshed=refreshed))
        self.pending.clear()
        self.scans += 1

    def _apply_goal_centres(self):
        # Only these pockets improved mean, median and P90 on both
        # archived splits. The goal image and its capture posture are fixed.
        if self.goal_centres is None:
            self.goal_centres = {}
            targets = [(name, goal["seat"]) for name, goal in self.goals.items()
                       if goal.get("seat") in ("hex_m24", "hex_m30")]
            if targets and self.observation.get("goal"):
                self.camera.update(dict(images=self.observation["goal"],
                                        proprio=dict(joint_pos=GOAL_Q)))
                for name, seat in targets:
                    part = self.camera.get(name)
                    if part is not None:
                        self.goal_centres[name, seat] = part["centre"].copy()
        for (name, seat), body in self.goal_centres.items():
            entry = self.scene["seats"][seat]
            delta = self.seat(name, seat).pos - entry["centre"]
            entry["centre"] = (entry["centre"] + body - delta) * .5

    def _scene(self):
        if not self.scene:
            raise RuntimeError("Park and scan before a pose query")
        return self.scene

    def get_seat(self, seat_id):
        return self._scene()["seats"][seat_id]

    def carried_pose(self):
        """Compose the stored grip transform with the measured palm pose."""
        palm, local = self._palm(), self.held.offset
        return Pose(palm.pos + palm.rot @ local.pos, palm.rot @ local.rot)

    def get(self, name):
        kind = self.aliases.get(name, name)
        if not self.held or self.held.kind != kind:
            return self.parts.get(kind)
        self.held_queries += 1
        pose = self.carried_pose()
        out = dict(self.held.estimate, centre=pose.pos)
        if kind in BOLTS:
            axis = pose.rot[:, 0]
            out.update(axis=axis, **bolt_points(kind, pose.pos, axis))
        else:
            axis, phase = axis_and_hex(pose.rot)
            out["axis"] = np.asarray(axis)
            if "hex" in out:
                out["hex"] = np.asarray(phase)
        return out

    def part(self, name):
        kind = self.aliases.get(name, name)
        if self.held and self.held.kind == kind:
            self.held_queries += 1
            return self.carried_pose()
        estimate = self.get(name)
        if estimate is None:
            raise MissingPart(name)
        return body_pose(kind, estimate)
