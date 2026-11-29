"""Simulation-only perturbations and geometric analytical teacher."""

from collections import Counter
from dataclasses import asdict, replace
import math
from pathlib import Path
import subprocess
import time

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from perception.camera_poses import PlacementPoses
from rc_engine import cell
from rc_engine.schema import JointDelta
from rc_engine.tasks.fixture import FIXTURE_BODY
from rc_engine.tasks.tabletop import TabletopEnv
from synth.control import ArmController
from synth.placements import GraspFailure, Placement, Waypoint, placement
from synth.poses import Pose
from synth.safety import ArmSafety, FLANGE_SPEED_LIMIT

from export import ACTION_ENCODING
from failure_evidence import biased_grasp_executed
from specs import check_instructions, make_task


class Rejected(Exception):
    pass


class CheckedEnv(TabletopEnv):
    def _drive(self, data, target, q_cmd, qd_des, grip_ctrl):
        if data is not self.data:
            return super()._drive(data, target, q_cmd, qd_des, grip_ctrl)
        step = mujoco.mj_step

        def checked_step(model, state):
            step(model, state)
            if self.protective_stop is not None:
                return
            try:
                self.validator.check_position(state.qpos[:6])
                mujoco.mj_kinematics(model, state)
                mujoco.mj_comPos(model, state)
                mujoco.mj_comVel(model, state)
                v = np.empty(6)
                mujoco.mj_objectVelocity(model, state, mujoco.mjtObj.mjOBJ_BODY,
                                         self.validator.origins[-1], v, 0)
                if np.linalg.norm(v[3:]) > FLANGE_SPEED_LIMIT:
                    raise ValueError("measured flange speed")
            except ValueError as error:
                self.protective_stop = {"limit": str(error), "step": self.step_count + 1}

        mujoco.mj_step = checked_step
        try:
            return super()._drive(data, target, q_cmd, qd_des, grip_ctrl)
        finally:
            mujoco.mj_step = step


class Poses(PlacementPoses):
    def __init__(self, env):
        self.env = env
        self.aliases = {p.name: p.part.part_id for p in env.task.parts}
        self.goals = {g.part: {"seat": g.seat} for g in env.task.goals}
        self.tray = [g.part for g in env.task.goals if g.seat == "tray"]
        self.refined = {}
        self.error = np.zeros(3)
        self.subject = None

    def _scene(self):
        p = self.env.fixture_pose
        return {"fixture": (p.x, p.y, p.yaw)}

    def get_seat(self, seat):
        s = self.env.seats[seat]
        z = s.floor_z if seat == "tray" else s.top_z
        return {"centre": np.array([*s.xy, z - cell.BASE_Z])}

    def part(self, name):
        xyz, rot = self.env.part_pose(name)
        xyz[2] -= cell.BASE_Z
        if name == self.subject:
            xyz += self.error
        return Pose(xyz, rot)


class Recorder:
    cameras = ("left", "right", "wrist")

    def __init__(self, root):
        self.root = root
        self.rows = []
        self.writers = {}

    def write(self, before, target, action, result, phase, learn):
        for cam in self.cameras:
            frame = before.images[cam]
            if frame.shape != (360, 640, 3):
                raise Rejected(f"bad {cam} frame shape {frame.shape}")
            if cam not in self.writers:
                self.writers[cam] = subprocess.Popen(
                    ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-f", "rawvideo",
                     "-pix_fmt", "rgb24", "-s", "640x360", "-r", "20", "-i", "pipe:0",
                     "-an", "-c:v", "libx264", "-threads", "1", "-preset", "ultrafast",
                     "-pix_fmt", "yuv420p", str(self.root / f"{cam}.mp4")],
                    stdin=subprocess.PIPE,
                )
            self.writers[cam].stdin.write(frame.tobytes())
        self.rows.append(([*before.joint_pos, before.gripper], [*target, action.gripper],
                          list(before.joint_vel), phase, bool(learn), result.limits))

    def close(self):
        failures = []
        for cam, writer in self.writers.items():
            writer.stdin.close()
            if writer.wait() != 0:
                failures.append(cam)
        if failures:
            raise Rejected(f"FFmpeg writers failed: {failures}")


def episode(spec, seed, failure, root):
    started = time.monotonic()
    scene_index = seed // 2 + seed % 2
    task = make_task(spec, scene_index % len(spec["instructions"]))
    task_goals = {g.part: g for g in task.goals}
    env = CheckedEnv(task)
    rec = Recorder(root)
    events, limits = [], Counter()
    injected = recovered = success = False
    reason = ""
    room = spec["rooms"][scene_index % len(spec["rooms"])]
    try:
        env.validator = ArmSafety(env.model)
        env.enforce_safety_stop = True
        before = env.reset(seed, {"profile": "public", "room": room})
        check_instructions(task, [task.instruction], env)
        poses = Poses(env)
        arm = ArmController(env.model, env.target, cell.BASE_Z)
        last = None

        def tick(dq, opening, phase, learn=True):
            nonlocal before, last
            if len(rec.rows) >= 1200:
                raise Rejected("step limit")
            if (not np.isfinite(dq).all() or np.max(abs(dq)) > .05 or not 0 <= opening <= 1):
                raise Rejected("invalid teacher command")
            action = JointDelta(list(dq), float(opening))
            last = env.step(action)
            rec.write(before, env.target, action, last, phase, learn)
            before = last.obs
            limits.update(last.limits.get("speed_scaled", {}))
            if env.protective_stop or not np.isfinite(env.data.qpos).all():
                raise Rejected(f"safety: {env.protective_stop or 'nonfinite state'}")
            if any(limits.values()):
                raise Rejected(f"clamped action: {dict(limits)}")

        def move(wp, label=None, learn=True):
            for active, dq in arm.moves(wp, .70):
                tick(dq, active.gripper, label or active.phase, learn)

        def wait(opening, phase, n, learn=True):
            for _ in range(n):
                tick(np.zeros(6), opening, phase, learn)

        def event(type_, **fields):
            events.append({"type": type_, "frame": len(rec.rows), **fields})

        def target_at(name):
            return env.part_pose(name)[0].copy()

        def release_and_raise():
            wait(1., "recover_open", 10)
            palm = arm.pose_at(arm.q)
            high = palm.pos.copy()
            high[2] = max(high[2], .12)
            move(Waypoint("retreat", Pose(high, palm.rot), 1., 5), "recover_retract")

        def fixture_contact(name):
            expected = {env.part_body[name], env.model.body(FIXTURE_BODY).id}
            bodies = env.model.geom_bodyid
            return any({bodies[c.geom1], bodies[c.geom2]} == expected
                       for c in env.data.contact[:env.data.ncon])

        def retry_seat(goal, waypoint, failure):
            nonlocal injected
            event("inject", failure=failure, part=goal.name)
            injected = True
            desired, _ = env.seated_pose(task_goals[goal.name])
            desired[2] -= cell.BASE_Z
            palm = arm.pose_at(env.data.qpos[:6])
            held = poses.part(goal.name)
            offset = palm.rot.T @ (held.pos - palm.pos)
            rot = Rotation.from_euler("z", 12, degrees=True).as_matrix() @ waypoint.tcp.rot
            stall = failure == "insertion_stall"
            target = desired + [0., .012 if stall else .009, 0.] - rot @ offset
            clearance = .035 if stall and goal.seat.startswith("hex_") else .06
            trial = target + [0., 0., clearance]
            move(replace(waypoint, tcp=Pose(trial, rot)), "injected_alignment", False)
            if stall:
                for _ in range(30):
                    actual = arm.pose_at(env.data.qpos[:6])
                    z = max(target[2] - .003, actual.pos[2] - .004)
                    if fixture_contact(goal.name):
                        break
                    if z >= actual.pos[2] - .0005:
                        break
                    trial[2] = z
                    move(replace(waypoint, tcp=Pose(trial.copy(), rot), settle_steps=8),
                         "injected_probe", False)
                if not fixture_contact(goal.name):
                    height = poses.part(goal.name).pos[2] - desired[2]
                    raise Rejected(f"misaligned probe did not contact the fixture, height above seat {height:.4f} m")
            elif fixture_contact(goal.name):
                raise Rejected("clearance lost before the offset-only retry")
            actual = arm.pose_at(env.data.qpos[:6])
            part = poses.part(goal.name)
            distance = np.linalg.norm(part.pos[:2] - desired[:2])
            blocked = float(part.pos[2] - desired[2])
            if distance < .005 or env._goal_ok(task_goals[goal.name]):
                raise Rejected("insertion misalignment was not established")
            if stall and blocked < .0025:
                raise Rejected("fixture contact did not block seating")
            event("failure_observed", failure=failure, distance_m=float(distance),
                  height_above_seat_m=blocked, yaw_command_deg=12, fixture_contact=stall)
            high = actual.pos + [0., 0., .04]
            move(replace(waypoint, tcp=Pose(high, actual.rot)), "recover_lift")
            above = waypoint.tcp.pos + [0., 0., .035]
            move(replace(waypoint, tcp=Pose(above, waypoint.tcp.rot)), "recover_realign")


        def attempt(goal, perturb=None, *, after_drop=False):
            nonlocal injected
            at_start = target_at(goal.name)
            if perturb == "push":
                event("inject", failure=perturb, part=goal.name)
                injected = True
                body = env.part_body[goal.name]
                mass = env.model.body_mass[body]
                env.data.xfrc_applied[body, 1] = 14 * mass
                try:
                    wait(1., "injected_push", 3, learn=False)
                finally:
                    env.data.xfrc_applied[body] = 0
                wait(1., "recover_observe", 10)
                if np.linalg.norm(target_at(goal.name)[:2] - at_start[:2]) < .004:
                    raise Rejected("external push did not move part")
                event("failure_observed", failure=perturb)
                perturb = None
            if perturb == "perception_noise":
                poses.subject = goal.name
                poses.error[:] = [.025, -.022, 0.]
                event("inject", failure=perturb, part=goal.name)
                injected = True
            for waypoint in placement(poses, goal, crowded=len(task.goals) > 1 and not perturb):
                phase = waypoint.phase
                if perturb == "grasp_offset" and phase in ("grasp", "lift"):
                    if not injected:
                        event("inject", failure=perturb, part=goal.name)
                        injected = True
                    waypoint = replace(waypoint, tcp=Pose(waypoint.tcp.pos + [0., .035, 0.], waypoint.tcp.rot))
                if perturb in ("drop", "slip", "wrong_part") and phase == "transport":
                    if target_at(goal.name)[2] - at_start[2] < .075:
                        raise Rejected("no retained lift before injection")
                    if perturb != "wrong_part":
                        for step, (active, dq) in enumerate(arm.moves(waypoint, .70), 1):
                            tick(dq, active.gripper, active.phase)
                            if step >= 6:
                                break
                    raised = target_at(goal.name)[2]
                    if raised - at_start[2] < .075:
                        raise Rejected("part was not held at the injection point")
                    event("inject", failure=perturb, part=goal.name)
                    injected = True
                    wait(.82 if perturb == "slip" else 1., "injected_release", 20, learn=False)
                    if raised - target_at(goal.name)[2] < .04:
                        raise Rejected("part did not drop")
                    event("failure_observed", failure=perturb)
                    return False
                if (perturb in ("seat_offset", "insertion_stall") and phase == "place_or_insert"
                        and not waypoint.regrasp):
                    retry_seat(goal, waypoint, perturb)
                    perturb = None
                move(waypoint, "injected_" + phase if perturb in ("perception_noise", "grasp_offset", "wrong_part")
                     else None, learn=perturb not in ("perception_noise", "grasp_offset", "wrong_part"))
                if after_drop and phase == "lift":
                    lift = float(target_at(goal.name)[2] - at_start[2])
                    if lift >= .075:
                        event("regrasp", part=goal.name, lift_m=lift)
                        after_drop = False
                if last.success:
                    break
            return True

        for i, g in enumerate(task.goals):
            goal = Placement(g.part, poses.aliases[g.part], g.seat)
            active_failure = failure if i == 0 else None
            if active_failure == "wrong_part":
                distractor = task.decoys[0].part
                attempt(Placement(distractor, poses.aliases[distractor], "tray"), active_failure)
                release_and_raise()
                active_failure = None
            try:
                complete = attempt(goal, active_failure)
            except (GraspFailure, ValueError) as error:
                if active_failure not in ("perception_noise", "grasp_offset") or not biased_grasp_executed(rec.rows):
                    raise
                event("failure_observed", failure=active_failure, detail=str(error))
                complete = False
            poses.error[:] = 0.
            if not complete:
                release_and_raise()
                attempt(goal, after_drop=active_failure in ("drop", "slip"))
            if last.success:
                break
        for _ in range(30):
            if last.success:
                break
            wait(1., "hold", 1)
        success = bool(last.success)
        recovered = (success and any(e["type"] == "failure_observed" for e in events)
                     and (failure not in ("drop", "slip") or any(e["type"] == "regrasp" for e in events)))
        if recovered:
            event("recovered")
        reason = "success" if success and recovered else "failure not verified" if success else "goals not completed"
    except (Rejected, ValueError, GraspFailure, LookupError) as error:
        reason = f"{type(error).__name__}: {error}"
    finally:
        try:
            rec.close()
        finally:
            env.close()
    metadata = {"spec": spec, "seed": seed, "failure": failure, "room": room,
                "instruction": task.instruction, "events": events, "steps": len(rec.rows),
                "action_encoding": ACTION_ENCODING,
                "kept": bool(success and injected and recovered and not env.protective_stop),
                "success": success, "injected": injected, "recovered": recovered,
                "reason": reason, "clamps": dict(limits), "protective_stop": env.protective_stop,
                "goal_first_met": [int(step) for step in env._first_met],
                "safety_peaks": env.safety_peaks, "wall_s": round(time.monotonic() - started, 3),
                "variation": asdict(env.episode) if env.episode is not None else None}
    return metadata, rec.rows
