"""Base-frame label conventions. Lengths use metres. Angles use radians."""

import numpy as np


PARTS = ("bolt_m16x50", "bolt_m24x70", "bolt_m30x100", "nut_m24",
         "nut_m30", "nut_m36", "washer_m33")
SIDES = ("left", "right")
VIEWS = ("wrist", *SIDES)
SEATS = ("tray", "bore_m16", "bore_m24", "bore_m30", "hex_m24", "hex_m30",
         "hex_m36")
# Centre and half-extent of the target workspace box.
ORIGIN = (0.72, -0.14, -0.12)
SCALE = (0.32, 0.32, 0.14)
FIXTURE_XY = (0.594, 0.009)
FIXTURE_SCALE = 0.06
# OpenCV optical frame in the observation's palm frame, measured in MuJoCo.
WRIST_IN_PALM = (-0.1103, 0.014, -0.0665)
WRIST_ROT_IN_PALM = ((0., 0.9238808145, 0.3826803374), (-1., 0., 0.),
                     (0., -0.3826803374, 0.9238808145))


def axis_frame(axis):
    """Return a repeatable normal and tangent pair for an unoriented axis."""
    normal = np.asarray(axis) / max(np.linalg.norm(axis), 1e-12)
    component = np.argmax(abs(normal))
    if normal[component] < 0:
        normal = -normal
    reference = np.eye(3)[1 if abs(normal[0]) > 0.9 else 0]
    tangent = reference - (reference @ normal) * normal
    tangent /= np.linalg.norm(tangent)
    return normal, tangent, np.cross(normal, tangent)


def axis_and_hex(rotation):
    """Encode a flat normal about the part axis modulo one sixth turn."""
    normal, tangent, across = axis_frame(rotation[:, 2])
    flat = rotation[:, 0]
    angle = 6 * np.arctan2(across @ flat, tangent @ flat)
    return normal.tolist(), [np.sin(angle), np.cos(angle)]


def seat_positions(fixture, local_seats):
    """Transform fixture-local seat centres into the base frame."""
    x, y, yaw = fixture
    c, s = np.cos(yaw), np.sin(yaw)
    local = np.array(local_seats, dtype=float)
    xy = local[:, :2] @ np.array([[c, s], [-s, c]]) + [x, y]
    return np.column_stack((xy, local[:, 2] - 0.187))


def palm_rotation(quaternion):
    """Rotate palm vectors into the base frame from policy wxyz."""
    q = np.asarray(quaternion, float)
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
