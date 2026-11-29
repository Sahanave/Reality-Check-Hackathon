"""Pose inputs for the offline skill library. Coordinates use the robot base."""

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class Pose:
    """Position in metres and an active body-to-base rotation matrix."""

    pos: np.ndarray
    rot: np.ndarray


class PoseSource(Protocol):
    def part(self, name: str) -> Pose: ...

    def seat(self, part: str, seat: str) -> Pose:
        """Return the desired part-body pose for this seat."""
        ...


class NoisyPoses:
    """Draw a fresh translation and rotation error for each pose request."""

    def __init__(self, source, seed, position_mm, rotation_deg):
        levels = np.array([position_mm, rotation_deg], dtype=float)
        if not np.isfinite(levels).all() or min(levels) < 0 or levels[1] > 180:
            raise ValueError("Use finite mm >= 0 and degrees in [0, 180].")
        self.source = source
        self.rng = np.random.default_rng([seed, 0x504F5345])
        self.metres = position_mm / 1000
        self.radians = np.deg2rad(rotation_deg)

    def _perturb(self, pose):
        directions = self.rng.normal(size=(2, 3))
        directions /= np.linalg.norm(directions, axis=1, keepdims=True)
        offset = self.metres * directions[0]
        rotation = Rotation.from_rotvec(self.radians * directions[1])
        return Pose(pose.pos + offset, rotation.as_matrix() @ pose.rot)

    def part(self, name):
        return self._perturb(self.source.part(name))

    def seat(self, part, seat):
        return self._perturb(self.source.seat(part, seat))
