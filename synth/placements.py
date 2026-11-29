"""Offline single-part placement primitives for the public kit."""

from dataclasses import dataclass
from functools import partial
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .poses import Pose


@dataclass(frozen=True)
class Placement:
    name: str
    part: str
    seat: str


@dataclass(frozen=True)
class Waypoint:
    phase: str
    tcp: Pose
    gripper: float
    settle_steps: int
    name: str = "bolt"
    part: str = "bolt_m30x100"
    seat: str = "tray"
    regrasp: bool = False


UP = np.array([0., 0., 1.])
LEFT = np.array([-1., 0., 0.])
BOLTS = {
    # Shank length, head height and head width in metres.
    "bolt_m16x50": (0.050, 0.010, 0.024),
    "bolt_m24x70": (0.070, 0.015, 0.036),
    "bolt_m30x100": (0.100, 0.0187, 0.046),
}
NUTS = {"nut_m24": 0.0215, "nut_m30": 0.0256, "nut_m36": 0.031}
WIDTH = {"nut_m24": 0.036, "nut_m30": 0.046, "nut_m36": 0.055}


class GraspFailure(Exception):
    """The sensed part did not rise with the closed gripper."""


def top_down(axis, reference):
    x = np.array([axis[0], axis[1], 0.0])
    x /= np.linalg.norm(x)
    if x @ reference < 0:
        x = -x
    return np.column_stack((x, np.cross(-UP, x), -UP))


def grasp_pose(p, body, seat=None, retry=False):
    """Choose the jaw direction and pad depth for the observed part pose."""
    kit = p.part
    if kit in BOLTS:
        axis = body.rot[:, 0]
        length, head, _ = BOLTS[kit]
        flat = abs(axis[2]) < 0.5
        if flat and p.seat.startswith("bore_"):
            vertical = UP - axis * axis[2]
            vertical /= np.linalg.norm(vertical)
            approach = -0.64 * axis - np.sqrt(1 - 0.64**2) * vertical
            close = np.cross(axis, vertical)
            if close[1] < 0:
                close = -close
            rot = np.column_stack((np.cross(close, approach), close, approach))
            if seat is not None and rot[:, 0] @ (seat.pos - body.pos) < 0:
                rot[:, :2] *= -1
            grip = body.pos + (0.5 * length - head) * axis
            depth = 0.127 if kit == "bolt_m16x50" else 0.123
            return Pose(grip - approach * depth, rot)
        heading = axis if np.linalg.norm(axis[:2]) > 0.2 else LEFT
        rot = top_down(heading, LEFT)
        depth = 0.122 if kit == "bolt_m30x100" else 0.129
        grip = body.pos - axis * (0.07 * length if flat else 0.15 * length)
        if retry and -0.96 < axis[2] < -0.5:
            outward = np.r_[axis[:2], 0.]
            outward /= np.linalg.norm(outward)
            approach = -0.45 * outward - np.sqrt(1 - 0.45**2) * UP
            close = np.cross(UP, outward)
            rot = np.column_stack((np.cross(close, approach), close, approach))
            return Pose(body.pos - approach * 0.117, rot)
        upright_depth = 0.118 if kit == "bolt_m16x50" else 0.105
        return Pose(grip + UP * (depth if flat else upright_depth), rot)
    if kit in NUTS:
        axis = body.rot[:, 2]
        if abs(axis[2]) < 0.5:
            if p.seat.startswith("hex_"):
                face = axis if axis[0] >= 0 else -axis
                if seat is not None and face @ (seat.pos - body.pos) < 0:
                    face = -face
                approach = 0.60 * face - 0.80 * UP
                approach /= np.linalg.norm(approach)
                close = np.cross(face, UP)
                close /= np.linalg.norm(close)
                rot = np.column_stack((np.cross(close, approach),
                                       close, approach))
                if seat is not None and rot[:, 0] @ (seat.pos - body.pos) < 0:
                    rot[:, :2] *= -1
                return Pose(body.pos - 0.126 * approach, rot)
            rot = top_down(np.cross(axis, UP), LEFT)
            depth = 0.112
        else:
            rot = top_down(body.rot[:, 1], LEFT)
            depth = 0.127 - 0.35 * NUTS[kit]
    else:
        rot = top_down(LEFT, LEFT)
        depth = 0.130
    return Pose(body.pos + UP * depth, rot)


def observe_at_rest(poses, goal, hold, *, include_seat=False):
    """Average observations across distinct control frames at a fixed waypoint."""
    parts, seats = [], []
    for i in range(12):
        if i:
            yield hold
        parts.append(poses.part(goal.name))
        if include_seat:
            seats.append(poses.seat(goal.name, goal.seat))

    def average(samples):
        pos = np.mean([sample.pos for sample in samples], axis=0)
        rotations = Rotation.from_matrix([sample.rot for sample in samples])
        return Pose(pos, rotations.mean().as_matrix())

    return average(parts), average(seats) if include_seat else None


def tray(g, poses, body, held, grasp, lift, target):
    rot = top_down(target.rot[:, 0], grasp.rot[:, 0])
    height = target.pos[2]
    if g.part in BOLTS and abs(body.rot[2, 0]) > 0.5:
        length, head, width = BOLTS[g.part]
        height += (length + head - width) * 0.5
    elif g.part in NUTS and abs(body.rot[2, 2]) < 0.5:
        height += 0.012
    centre = np.array([*target.pos[:2], height + 0.005])
    offset = grasp.rot.T @ (held.pos - lift)
    place = centre - rot @ offset
    yield "transport", Pose(place + UP * 0.18, rot), 0., 5
    yield "align", Pose(place + UP * 0.055, rot), 0., 5
    yield "place_or_insert", Pose(place, rot), 0., 6
    yield "release", Pose(place, rot), 1., 3
    yield "retreat", Pose(place + UP * 0.17, rot), 1., 10


def axis_frame(axis, toward):
    a = axis / np.linalg.norm(axis)
    b = toward - a * (a @ toward)
    b /= np.linalg.norm(b)
    return np.column_stack((a, b, np.cross(a, b)))


def axis_correction(axis, target):
    cross = np.cross(axis, target)
    size = np.linalg.norm(cross)
    if size < 1e-9:
        if axis @ target < 0:
            basis = np.eye(3)[np.argmin(np.abs(axis))]
            orthogonal = np.cross(axis, basis)
            vector = np.pi * orthogonal / np.linalg.norm(orthogonal)
            return Rotation.from_rotvec(vector).as_matrix()
        return np.eye(3)
    angle = np.arctan2(size, axis @ target)
    return Rotation.from_rotvec(cross * angle / size).as_matrix()


def bore(g, poses, body, held, grasp, lift, target):
    length, _, _ = BOLTS[g.part]
    local_axis = grasp.rot.T @ held.rot[:, 0]
    local_hint = UP if abs(local_axis[2]) < 0.9 else -LEFT
    # A lateral approach keeps the elbow inside its 160 degree limit
    # above the two bores nearest the robot base.
    toward = -LEFT if g.seat == "bore_m24" else np.array([0., 1., 0.])
    rot = axis_frame(UP, toward) @ axis_frame(local_axis, local_hint).T
    offset = grasp.rot.T @ (held.pos - lift)
    pos = target.pos + UP * (length + 0.065) - rot @ offset
    halfway = Rotation.from_matrix(rot @ grasp.rot.T).as_rotvec() * 0.5
    mid_rot = Rotation.from_rotvec(halfway).as_matrix() @ grasp.rot
    midpoint = (lift + pos) * 0.5 + UP * 0.085
    yield "transport", Pose(midpoint, mid_rot), 0., 5
    yield "transport", Pose(pos, rot), 0., 10
    previous_phase = "transport"
    for phase, height, wait in (("align", length + 0.012, 9),
                                ("align", length + 0.007, 7),
                                ("place_or_insert", 0.024, 12)):
        hold = (previous_phase, Pose(pos, rot), 0., 0)
        live, _ = yield from observe_at_rest(poses, g, hold)
        corr = axis_correction(live.rot[:, 0], UP)
        pos = target.pos + UP * height + corr @ (pos - live.pos)
        rot = corr @ rot
        yield phase, Pose(pos, rot), 0., wait
        previous_phase = phase
    yield "release", Pose(pos, rot), 1., 5
    yield "retreat", Pose(pos + UP * 0.14, rot), 1., 14


def pocket_rotation(live, target, normal):
    """Level the selected face and align the nearest equivalent hex flat."""
    axis = live.rot[:, 2]
    level = axis_correction(axis, normal)
    flat = (level @ live.rot)[:, 0]
    desired = target.rot[:, 0]
    angle = np.arctan2(desired[1], desired[0]) - np.arctan2(flat[1], flat[0])
    turn = (angle + np.pi / 6) % (np.pi / 3) - np.pi / 6
    return Rotation.from_rotvec(UP * turn).as_matrix() @ level


def pocket(g, poses, body, held, grasp, lift, target):
    # Either face scores. Keep the palm above the nut during the release.
    normal = -UP if grasp.rot[:, 2] @ held.rot[:, 2] > 0 else UP
    align = pocket_rotation(held, target, normal)
    if abs(body.rot[2, 2]) < 0.5:
        # All six hex orientations seat. Keep the wrist farther from the
        # robot base than the nut so the elbow can reach the pocket.
        tool = align @ grasp.rot[:, 2]
        inward = np.arctan2(-target.pos[1], -target.pos[0])
        turn = inward - np.arctan2(tool[1], tool[0])
        yaw = np.round(turn / (np.pi / 3)) * (np.pi / 3)
        align = Rotation.from_rotvec(UP * yaw).as_matrix() @ align
    rot = align @ grasp.rot
    pos = target.pos + UP * 0.115 + align @ (lift - held.pos)
    yield "transport", Pose(pos, rot), 0., 9
    previous_phase = "transport"
    for phase, height, settle in (("align", 0.038, 8),
                                  ("align", 0.022, 7),
                                  ("place_or_insert", 0.013, 10)):
        hold = (previous_phase, Pose(pos, rot), 0., 0)
        live, _ = yield from observe_at_rest(poses, g, hold)
        align = pocket_rotation(live, target, normal)
        pos = target.pos + UP * height + align @ (pos - live.pos)
        rot = align @ rot
        yield phase, Pose(pos, rot), 0., settle
        previous_phase = phase
    yield "release", Pose(pos, rot), 1., 5
    yield "retreat", Pose(pos + UP * 0.15, rot), 1., 12


def stage_bolt(g, poses, body, held, grasp, lift):
    """Lower the bolt onto its head edge, then let it settle onto its side."""
    length, head, width = BOLTS[g.part]
    axis = np.array([0.9, 0., -np.sqrt(1 - 0.9**2)])
    turn = axis_correction(held.rot[:, 0], axis)
    rot = turn @ grasp.rot
    offset = turn @ (held.pos - lift)
    # The original lower head edge locates the tabletop in the base frame.
    h = (length + head) / 2
    table = body.pos[2] + h * body.rot[2, 0]
    table -= width / 2 * np.linalg.norm(body.rot[:2, 0])
    support = -h * axis[2] + width / 2 * np.linalg.norm(axis[:2])
    centre = body.pos.copy()
    centre[0] = max(0.50, centre[0] - 0.07)
    centre[1] = min(centre[1], -0.31)
    centre[2] = table + support + 0.005
    pos = centre - offset
    yield "transport", Pose(pos + UP * 0.14, rot), 0., 6
    yield "place_or_insert", Pose(pos, rot), 0., 6
    yield "release", Pose(pos, rot), 1., 8
    yield "retreat", Pose(pos + UP * 0.17, rot), 1., 12


def placement(poses, goal, staged=False, crowded=False, retry=False):
    body = poses.part(goal.name)
    seat = poses.seat(goal.name, goal.seat) if crowded else None
    grasp = grasp_pose(goal, body, seat, retry)
    hover = Pose(grasp.pos + UP * 0.18, grasp.rot)
    yield Waypoint("approach", hover, 1., 6, goal.name, goal.part, goal.seat)
    hold = Waypoint("approach", hover, 1., 0, goal.name, goal.part, goal.seat)
    body, target = yield from observe_at_rest(poses, goal, hold,
                                             include_seat=True)
    grasp = grasp_pose(goal, body, target if crowded else None, retry)
    lift = grasp.pos + UP * 0.18
    grip = 0.
    if goal.part == "bolt_m16x50":
        grip = 0.203
    elif goal.part == "washer_m33":
        grip = 0.485
    elif goal.part in NUTS:
        flat = abs(body.rot[2, 2]) > 0.5
        width = WIDTH[goal.part] if flat else NUTS[goal.part]
        if goal.seat.startswith("hex_") and not flat:
            width = WIDTH[goal.part] * 2 / np.sqrt(3)
        grip = 0.13 + (width - 0.0045) / 0.157
    if goal.seat.startswith("bore_") and abs(body.rot[2, 0]) < 0.5:
        diameter = int(goal.part.split("_m")[1].split("x")[0]) / 1000
        grip = 0.13 + (diameter - 0.0045) / 0.157

    def wp(phase, pose, opening, steps, regrasp=False):
        return Waypoint(phase, pose, grip if opening == 0 else opening, steps,
                        goal.name, goal.part, goal.seat, regrasp)

    if goal.seat.startswith("bore_") and abs(body.rot[2, 0]) < 0.5:
        pre = grasp.pos - 0.065 * grasp.rot[:, 2]
        yield wp("approach", Pose(pre, grasp.rot), 1., 5)
    yield wp("grasp", grasp, 1., 8)
    if goal.seat.startswith("bore_") and abs(body.rot[2, 0]) < 0.5:
        yield wp("grasp", grasp, grip + 0.04, 6)
    yield wp("grasp", grasp, 0., 12)
    yield wp("lift", Pose(lift, grasp.rot), 0., 8)
    hold = wp("lift", Pose(lift, grasp.rot), 0., 0)
    held, _ = yield from observe_at_rest(poses, goal, hold)
    if held.pos[2] - body.pos[2] < 0.075:
        if crowded and not retry:
            yield wp("retreat", Pose(lift, grasp.rot), 1., 6, regrasp=True)
            yield from placement(poses, goal, staged, crowded, retry=True)
            return
        raise GraspFailure(f"{goal.name} did not lift clear")
    if goal.seat.startswith("bore_") and body.rot[2, 0] < -0.5:
        if staged:
            raise GraspFailure(f"{goal.name} did not settle onto its side")
        for stage in stage_bolt(goal, poses, body, held, grasp, lift):
            yield wp(*stage, regrasp=True)
        yield from placement(poses, goal, staged=True, crowded=crowded)
        return
    finish = {"tray": tray, "bore": bore, "hex": pocket}[
        goal.seat.split("_")[0]]
    for stage in finish(goal, poses, body, held, grasp, lift, target):
        yield wp(*stage)


def program(poses, variant=0, *, plans):
    for goal in plans[variant]:
        yield from placement(poses, goal, crowded=len(plans[variant]) > 1)


def task_skills():
    skills = {}
    for path in sorted((Path(__file__).parent / "tasks").glob("*.json")):
        doc = json.loads(path.read_text())
        plans = []
        for scene in doc.get("variants", [doc]):
            parts = {p["id"]: p["part"] for p in scene["parts"]}
            plans.append([Placement(g["part"], parts[g["part"]], g["seat"])
                          for g in scene["goals"]])
        skills[doc["task_id"]] = partial(program, plans=plans)
    return skills
