"""Camera estimates for the scripted fastener skills, in robot base metres."""

from copy import copy
import math
from pathlib import Path
from typing import NamedTuple

import numpy as np

from .coarse import CoarseEstimator
from .geometry import PARTS, axis_frame


class Pose(NamedTuple):
    pos: np.ndarray
    rot: np.ndarray


# Public fastener manifest and fixture v3, in metres.
BOLTS = {"bolt_m16x50": (.050, .010, .024),
         "bolt_m24x70": (.070, .015, .036),
         "bolt_m30x100": (.100, .0187, .046)}
THICKNESS = {"nut_m24": .0215, "nut_m30": .0256, "nut_m36": .031,
             "washer_m33": .005}
BORE_RADIUS = {"bore_m16": .010, "bore_m24": .014, "bore_m30": .0175}
POCKET_DEPTH = {"hex_m24": .010, "hex_m30": .013, "hex_m36": .015}
HEAD_UP = np.array([[0., 0., -1.], [0., 1., 0.], [1., 0., 0.]])


def yaw_matrix(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])


def body_pose(kind, estimate):
    axis = np.asarray(estimate["axis"], float)
    normal, tangent, across = axis_frame(axis)
    if kind in BOLTS:
        x = axis / np.linalg.norm(axis)
        rot = np.column_stack((x, tangent, np.cross(x, tangent)))
    else:
        phase = np.arctan2(*estimate["hex"]) / 6 if "hex" in estimate else 0.
        x = np.cos(phase) * tangent + np.sin(phase) * across
        rot = np.column_stack((x, np.cross(normal, x), normal))
    return Pose(np.array(estimate["centre"], float), rot)


class PlacementPoses:
    """Shared conversion from part and fixture estimates to skill poses."""

    def part(self, name):
        estimate = self.get(name)
        if estimate is None:
            raise LookupError(f"No camera detection for {name}")
        return body_pose(self.aliases.get(name, name), estimate)

    def seat(self, part, seat):
        kind = self.aliases.get(part, part)
        if kind not in PARTS:
            raise KeyError(kind)
        goal = self.goals.get(part, {})
        yaw = self._scene()["fixture"][2]
        rot = yaw_matrix(yaw)
        if not seat and goal.get("on"):
            base = goal["on"]
            held = self.part(base)
            length, head, _ = BOLTS[self.aliases.get(base, base)]
            pos = held.pos + held.rot[:, 0] * (length - head) / 2
            pos[2] += THICKNESS[kind] / 2
            return Pose(pos, np.eye(3))
        pos = self.get_seat(seat)["centre"].copy()
        if seat == "tray":
            if part in self.tray:
                slot = (self.tray.index(part) + .5) / len(self.tray) - .5
                pos += rot[:, 1] * (.222 * slot)
            if kind in BOLTS:
                length, head, width = BOLTS[kind]
                if goal.get("pose") == "standing":
                    pos[2] += (length + head) / 2
                    return Pose(pos, rot @ HEAD_UP.T)
                pos[2] += width / 2
                rot = yaw_matrix(yaw + np.pi / 2)
            else:
                pos[2] += THICKNESS[kind] / 2
        elif seat in BORE_RADIUS and kind in BOLTS:
            length, head, width = BOLTS[kind]
            sink = np.clip(BORE_RADIUS[seat] + .008 - width / np.sqrt(3),
                           0., .008)
            support = goal.get("on")
            height = (THICKNESS[self.aliases.get(support, support)] if support
                      else -sink)
            pos[2] += height - (length - head) / 2
            rot = HEAD_UP.copy()
        elif seat in BORE_RADIUS and kind == "washer_m33":
            pos[2] += THICKNESS[kind] / 2
        elif seat in POCKET_DEPTH and kind.startswith("nut"):
            pos[2] += THICKNESS[kind] / 2 - POCKET_DEPTH[seat]
            tool_yaw = yaw + np.pi / 6
            if seat in self.refined:
                estimate = self.refined[seat]
                x = body_pose(seat, estimate).rot[:, 0]
                flat = np.arctan2(x[1], x[0])
                sector = np.pi / 3
                tool_yaw += (flat - tool_yaw + sector / 2) % sector - sector / 2
            rot = yaw_matrix(tool_yaw)
        else:
            raise ValueError(f"No placement for {kind} in {seat}")
        return Pose(pos, rot)


class CameraPoses(PlacementPoses):
    """Pass the planner's instance-to-kit map and ordered placement goals."""

    def __init__(self, weights="/weights/perception",
                 aliases=None, goals=(), threshold=0.5, device="cuda",
                 fine_weights=None, side_weights=None):
        self.coarse = CoarseEstimator(weights, device,
                                      use_bundled_refiner=side_weights is None)
        self.side = None
        if side_weights is not None:
            from .side_crop import SideRefiner
            self.side = SideRefiner(side_weights, weights, device)
        self.fine = None
        folder = Path(weights)
        self.fine_weights = (Path(fine_weights) if fine_weights else
                             (folder if (folder / "stage-b.json").exists()
                              else folder.parent / "fine-stage-b"))
        self.threshold = threshold
        self._bind(aliases, goals)

    def for_scene(self, aliases, goals):
        """Reuse frozen networks with an independent episode cache."""
        source = copy(self)
        source._bind(aliases, goals)
        return source

    def _bind(self, aliases, goals):
        self.refined = {}
        self.aliases = dict(aliases or {})
        self.goals = {g["part"]: dict(g) for g in goals}
        self.tray = [g["part"] for g in goals if g.get("seat") == "tray"]
        self.observation = None
        self.estimate = None

    def update(self, obs):
        """Cache the live observation. Infer once when a skill queries it."""
        self.observation = obs
        self.refined.clear()
        self.estimate = None

    def _scene(self):
        if self.observation is None:
            raise RuntimeError("Call update(obs) before a pose query")
        if self.estimate is None:
            self.estimate = self.coarse.predict(self.observation)
            if self.side is not None:
                self.side.apply(self.observation, self.estimate)
        return self.estimate

    def get(self, part_id):
        kind = self.aliases.get(part_id, part_id)
        estimate = dict(self._scene()["parts"][kind])
        estimate.update(self.refined.get(kind, {}))
        return estimate if estimate["presence"] >= self.threshold else None

    def get_seat(self, seat_id):
        if seat_id in self.refined:
            return self.refined[seat_id]
        return self._scene()["seats"][seat_id]

    def refine(self, target_id, obs):
        """Use a known target in a wrist close-up at 20 to 30 cm."""
        from .fine import WristEstimator

        kind = self.aliases.get(target_id, target_id)
        if self.observation is not obs:
            self.update(obs)
        if self.fine is None:
            self.fine = WristEstimator(self.fine_weights, self.coarse.device)
        self.refined[kind] = self.fine.predict(kind, obs)
        return self.refined[kind]
