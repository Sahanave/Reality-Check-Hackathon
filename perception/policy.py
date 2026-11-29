"""Schema-v3 HTTP entry point for the camera-guided public skills."""

from collections import OrderedDict
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
from threading import Lock
from time import perf_counter

from rc_sdk.policy import Policy
from synth.control import ArmController

from .camera_poses import CameraPoses
from .grounding import ground_spec, ground_template
from .instructions import GptOssInstructionParser, parse_rules
from .kinematics import BASE_Z, HOME_Q, arm_model
from .tracked_control import TrackedControl
from .tracked_poses import TrackedPoses


@dataclass
class Episode:
    poses: TrackedPoses
    driver: TrackedControl
    actions: object
    history: list = field(default_factory=list)
    last_phase: str = ""


def _refines(candidate, rules):
    if candidate.ordered != rules.ordered or len(candidate.goals) != len(rules.goals):
        return False

    def matches(proposed, required):
        return (proposed.kind == required.kind and proposed.seat == required.seat
                and (required.size is None or proposed.size == required.size)
                and (required.pick == "any" or
                     (proposed.pick == required.pick and proposed.size == required.size)))

    def match_all(proposed, required):
        if not required:
            return True
        pool = range(1) if rules.ordered else range(len(proposed))
        return any(matches(proposed[i], required[0]) and
                   match_all(proposed[:i] + proposed[i + 1:], required[1:])
                   for i in pool)

    return match_all(candidate.goals, rules.goals)


class TrackedPolicy(Policy):
    def load(self):
        load_started = perf_counter()
        root = Path(os.environ.get("RC_WEIGHTS_DIR", "/weights"))
        weights = root / "perception"
        self.camera = CameraPoses(weights=str(weights))
        self.model = arm_model()
        self.lock = Lock()
        self.episodes = OrderedDict()
        self.trace = os.environ.get("RC_INSERT_TRACE") == "1"
        self.tasks = {}
        directory = Path(__file__).resolve().parents[1] / "synth" / "tasks"
        for path in directory.glob("*.json"):
            doc = json.loads(path.read_text())
            self.tasks[doc["task_id"]] = doc
        self.lm = None
        if (root / "lm").is_dir():
            started = perf_counter()
            try:
                self.lm = GptOssInstructionParser(root / "lm")
                cuda = self.lm.torch.cuda
                print(f"instruction-lm load device={self.lm.device} seconds={perf_counter() - started:.3f} "
                      f"policy_seconds={perf_counter() - load_started:.3f} "
                      f"combined_allocated_mib={cuda.memory_allocated() / 1024**2:.1f} "
                      f"combined_peak_reserved_mib={cuda.max_memory_reserved() / 1024**2:.1f}",
                      flush=True)
            except (ImportError, OSError, RuntimeError, ValueError) as exc:
                print(f"Text parser unavailable ({type(exc).__name__}); using rules", flush=True)
        print(f"Loaded tracked policy from {weights}", flush=True)

    def _template(self, task, instruction):
        docs = [self.tasks[task]] if task in self.tasks else self.tasks.values()
        for doc in docs:
            for scene in doc.get("variants", [doc]):
                phrases = [p if isinstance(p, str) else p["text"]
                           for p in scene.get("instructions", [])]
                if (task != doc["task_id"] or "variants" in doc) and (
                        instruction not in phrases):
                    continue
                return dict(scene, ordered=scene.get("ordered", doc.get("ordered", False)))
        return None

    def _episode(self, obs):
        task, instruction = obs["task_id"], obs["instruction"]
        template = self._template(task, instruction)
        rule_spec = parse_rules(instruction)
        lm_spec = None
        asked = False

        def ask_lm(reason):
            nonlocal lm_spec, asked
            if asked or self.lm is None:
                return
            asked = True
            started = perf_counter()
            try:
                lm_spec = self.lm.parse(instruction)
            except (RuntimeError, ValueError) as exc:
                print(f"Text parser failed ({type(exc).__name__}); using rules", flush=True)
            accepted = lm_spec is not None and (rule_spec is None or _refines(lm_spec, rule_spec))
            print(f"instruction-lm call reason={reason} seconds={perf_counter() - started:.3f} accepted={accepted}",
                  flush=True)
            if not accepted:
                lm_spec = None

        if rule_spec is None:
            ask_lm("rule_miss")
        if rule_spec is None and lm_spec is None and template is None:
            return None
        poses = TrackedPoses(self.camera.for_scene({}, ()))

        def bind(*, partial):
            plan = None
            if rule_spec is not None:
                plan = ground_spec(rule_spec, poses, template)
                if plan is not None and ground_spec(
                        rule_spec, poses, template if task in self.tasks else None,
                        require_unique=True) is None:
                    ask_lm("ambiguous_grounding")
                    if lm_spec is not None:
                        plan = ground_spec(lm_spec, poses, require_unique=True) or plan
            elif lm_spec is not None:
                plan = ground_spec(lm_spec, poses, template)
            if plan is None and template is not None:
                plan = ground_template(template, poses)
            if plan is None and partial:
                spec = rule_spec or lm_spec
                if spec is not None:
                    plan = ground_spec(spec, poses, template, partial=True)
                if plan is None and template is not None:
                    plan = ground_template(template, poses, allow_missing=True)
            if plan is None:
                return None
            aliases, configs, goals, ordered = plan
            poses.bind_goals(aliases, configs)
            return goals, ordered

        arm = ArmController(self.model, HOME_Q, BASE_Z)
        driver = TrackedControl(arm, poses, task, [], ground=bind)
        return Episode(poses, driver, driver.actions())

    def act(self, obs):
        with self.lock:
            key, step = obs["episode_id"], obs["step"]
            if key not in self.episodes:
                if step != 0:
                    raise ValueError("Episode must begin at step zero")
                self.episodes[key] = self._episode(obs)
                # The runner processes one episode at a time. Keep recent
                # episodes for duplicate and interleaved HTTP requests.
                if len(self.episodes) > 16:
                    self.episodes.popitem(last=False)
            self.episodes.move_to_end(key)
            episode = self.episodes[key]
            if episode is None:
                return dict(type="joint_delta", values=[0.] * 6, gripper=1.)
            if step < len(episode.history):
                return episode.history[step]
            if step != len(episode.history):
                raise ValueError("Missing preceding control observation")
            episode.poses.update(obs)
            motion = next(episode.actions)
            if self.trace and motion.phase != episode.last_phase:
                print("motion", json.dumps([key, step, motion.name,
                                            motion.phase]), flush=True)
            episode.last_phase = motion.phase
            action = dict(type="joint_delta", values=motion.dq.tolist(),
                          gripper=float(motion.opening))
            episode.history.append(action)
            return action
