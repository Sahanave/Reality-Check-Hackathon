"""Schema-v3 HTTP entry point for the camera-guided public skills."""

from collections import Counter, OrderedDict
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
from threading import Lock

from rc_sdk.policy import Policy
from synth.control import ArmController

from .camera_poses import CameraPoses
from .grounding import ground_spec, ground_template
from .instructions import QwenInstructionParser, parse_rules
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


class TrackedPolicy(Policy):
    def load(self):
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
            try:
                self.lm = QwenInstructionParser(root / "lm")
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
        lm_spec = None
        if self.lm is not None:
            try:
                lm_spec = self.lm.parse(instruction)
            except (RuntimeError, ValueError) as exc:
                print(f"Text parser failed ({type(exc).__name__}); using rules", flush=True)
        rule_spec = parse_rules(instruction)
        if lm_spec is not None and rule_spec is not None and lm_spec != rule_spec:
            same_unordered_goals = (not lm_spec.ordered and not rule_spec.ordered
                                    and Counter(lm_spec.goals) == Counter(rule_spec.goals))
            if not same_unordered_goals:
                lm_spec = None
        specs = tuple(dict.fromkeys(s for s in (lm_spec, rule_spec) if s is not None))
        if not specs and template is None:
            return None
        poses = TrackedPoses(self.camera.for_scene({}, ()))

        def bind(*, partial):
            plan = None
            for spec in specs:
                plan = ground_spec(spec, poses, template)
                if plan is not None:
                    break
            if plan is None and template is not None:
                plan = ground_template(template, poses)
            if plan is None and partial:
                for spec in specs:
                    plan = ground_spec(spec, poses, template, partial=True)
                    if plan is not None:
                        break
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
