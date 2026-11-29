"""Height feedback for a held fastener at its bore or hex pocket."""

from dataclasses import replace

import numpy as np

from synth.safety import UnsafeMotion

from .camera_poses import Pose, yaw_matrix
from .geometry import palm_rotation

HEIGHT_TOL = .0025
LIFT = .005
POCKET_PROBE_STEP = .004


def spiral(*, pocket=False):
    """Outward spiral with 2.5 mm chords, including the first centre step."""
    angle = 0.
    previous = 0.
    radii = np.linspace(.0025, .012, 18) if pocket else np.linspace(.0025, .008, 14)
    for i, radius in enumerate(radii):
        if previous:
            cosine = (previous**2 + radius**2 - .0025**2) / (2 * previous * radius)
            angle += np.arccos(np.clip(cosine, -1., 1.))
        offset = radius * np.array([np.cos(angle), np.sin(angle), 0.])
        yaw = (0, 2, -2)[i % 3] if pocket else (10 if (i // 4) % 2 == 0 else -10)
        yield offset, np.deg2rad(yaw)
        previous = radius


def insert(driver, wp, goal):
    source = driver.poses
    offset = source.held.offset.pos
    centre = source.seat(goal.name, goal.seat).pos
    orientation = wp.tcp.rot
    base = Pose(centre - orientation @ offset, orientation)
    pocket = goal.seat.startswith("hex_")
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

    def lower(tcp, phase, settle, *, approach=(), start_z=None):
        command = tcp
        previous = None
        while True:
            if pocket:
                z = float(source.proprio["ee_pos"][2]) if start_z is None else start_z
                if z - tcp.pos[2] > POCKET_PROBE_STEP:
                    pos = tcp.pos.copy()
                    pos[2] = z - POCKET_PROBE_STEP
                    command = Pose(pos, tcp.rot)
                else:
                    command = tcp
            if not (yield from execute((*approach, (phase, command, settle)))):
                return previous
            approach = ()
            start_z = None
            z = float(source.proprio["ee_pos"][2])
            if command is tcp or z - command.pos[2] > HEIGHT_TOL:
                return command
            previous = command

    def retry(tcp):
        # Rise from the actual stopped height. Rotate about the part centre
        # only after the jaws clear that height.
        p = source.proprio
        raised = np.asarray(p["ee_pos"]) + [0., 0., LIFT]
        up = Pose(raised, palm_rotation(p["ee_quat"]))
        travel = tcp.pos.copy()
        travel[2] = max(raised[2], tcp.pos[2] + LIFT)
        if not pocket:
            return tcp if (yield from execute([("insert_raise", up, 2),
                                               ("insert_shift", Pose(travel, tcp.rot), 2),
                                               ("insert_lower", tcp, 5)])) else None
        return (yield from lower(tcp, "insert_lower", 5, start_z=travel[2],
                                 approach=(("insert_raise", up, 2),
                                           ("insert_shift", Pose(travel, tcp.rot), 2))))

    # The original skills open 13 mm (nut) or 24 mm (bolt) above the
    # seated part. First lower to the palm height derived from the grip.
    final = yield from lower(base, "insert_probe", 6)
    if final is None:
        return wp.tcp
    best = final_target = base
    best_high = high = measure(base, np.zeros(3), 0.)
    if high > HEIGHT_TOL:
        for xy, yaw in spiral(pocket=pocket):
            rot = yaw_matrix(yaw) @ orientation
            candidate = Pose(centre + xy - rot @ offset, rot)
            attempted = yield from retry(candidate)
            if attempted is None:
                if record["budget_limited"]:
                    break
                continue
            final, final_target = attempted, candidate
            high = measure(candidate, xy, yaw)
            if high < best_high:
                best_high, best = high, candidate
            if high <= HEIGHT_TOL:
                break
        if (high > HEIGHT_TOL and final_target is not best
                and not (pocket and record["budget_limited"])):
            attempted = yield from retry(best)
            if attempted is not None:
                final = attempted
    record["finished"] = True
    return final
