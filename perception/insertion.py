"""Height feedback for a held fastener at its bore or hex pocket."""

from dataclasses import replace

import numpy as np

from synth.safety import UnsafeMotion

from .camera_poses import Pose, yaw_matrix
from .geometry import palm_rotation

HEIGHT_TOL = .0025
LIFT = .005


def spiral():
    """Outward spiral with 2.5 mm chords, including the first centre step."""
    angle = 0.
    previous = 0.
    for i, radius in enumerate(np.linspace(.0025, .008, 14)):
        if previous:
            cosine = (previous**2 + radius**2 - .0025**2) / (2 * previous * radius)
            angle += np.arccos(np.clip(cosine, -1., 1.))
        offset = radius * np.array([np.cos(angle), np.sin(angle), 0.])
        yield offset, np.deg2rad(10 if (i // 4) % 2 == 0 else -10)
        previous = radius


def insert(driver, wp, goal):
    source = driver.poses
    offset = source.held.offset.pos
    centre = source.seat(goal.name, goal.seat).pos
    orientation = wp.tcp.rot
    base = Pose(centre - orientation @ offset, orientation)
    # Allow release, retreat and the score hold. An untouched next goal
    # also needs its park, approach, grasp, transport and lowering time.
    untried = sum(g.name != goal.name and not driver.attempts[g.name]
                  for g in driver.goals)
    deadline = driver.budget - 32 - 420 * untried
    record = dict(event="insertion", part=goal.name, seat=goal.seat,
                  steps=0, search_steps=0, probes=[], budget_limited=False)
    driver.events.append(record)

    def execute(waypoints):
        # Cost the complete lift, shift and descent on the private IK arm
        # before moving. Never run out of search budget halfway above a seat.
        arm = driver.arm
        start = arm.q.copy()
        commands = []
        try:
            for phase, pose, settle in waypoints:
                target = replace(wp, phase=phase, tcp=pose, settle_steps=settle)
                for _, dq in arm.moves(target, .65):
                    commands.append((phase, dq, arm.q.copy()))
        except UnsafeMotion:
            return False
        finally:
            arm.q = start
        if driver.steps + len(commands) > deadline:
            record["budget_limited"] = True
            return False
        for phase, dq, target_q in commands:
            arm.q = target_q
            record["steps"] += 1
            if phase != "insert_probe":
                record["search_steps"] += 1
            yield driver._move(phase, dq, wp.gripper, name=goal.name)
        return True

    def measure(tcp, xy, yaw):
        measured = float(source.proprio["ee_pos"][2])
        excess = measured - tcp.pos[2]
        record["probes"].append(dict(xy_mm=(1000 * xy[:2]).tolist(),
                                     yaw_deg=float(np.rad2deg(yaw)),
                                     expected_z=float(tcp.pos[2]),
                                     measured_z=measured,
                                     high_mm=float(1000 * excess)))
        return excess

    def retry(tcp):
        # Rise from the actual stopped height. Rotate about the part centre
        # only after the jaws clear that height.
        p = source.proprio
        raised = np.asarray(p["ee_pos"]) + [0., 0., LIFT]
        up = Pose(raised, palm_rotation(p["ee_quat"]))
        travel = tcp.pos.copy()
        travel[2] = max(raised[2], tcp.pos[2] + LIFT)
        return (yield from execute([("insert_raise", up, 2),
                                    ("insert_shift", Pose(travel, tcp.rot), 2),
                                    ("insert_lower", tcp, 5)]))

    # The original skills open 13 mm (nut) or 24 mm (bolt) above the
    # seated part. First lower to the palm height derived from the grip.
    if not (yield from execute([("insert_probe", base, 6)])):
        return wp.tcp
    best = final = base
    best_high = high = measure(base, np.zeros(3), 0.)
    if high > HEIGHT_TOL:
        for xy, yaw in spiral():
            rot = yaw_matrix(yaw) @ orientation
            candidate = Pose(centre + xy - rot @ offset, rot)
            if not (yield from retry(candidate)):
                if record["budget_limited"]:
                    break
                continue
            final = candidate
            high = measure(final, xy, yaw)
            if high < best_high:
                best_high, best = high, final
            if high <= HEIGHT_TOL:
                break
        if high > HEIGHT_TOL and final is not best:
            if (yield from retry(best)):
                final = best
    record["finished"] = True
    return final
