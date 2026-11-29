"""Schema-v3 HTTP entry point for the camera-guided public skills."""

from collections import OrderedDict
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
from threading import Lock

from rc_sdk.policy import Policy
from synth.control import ArmController
from synth.placements import Placement

from .camera_poses import CameraPoses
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
        weights = Path(os.environ.get("RC_WEIGHTS_DIR", "/weights")) / "perception"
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
        print(f"Loaded tracked policy from {weights}", flush=True)

    def _episode(self, obs):
        task, instruction = obs["task_id"], obs["instruction"]
        docs = [self.tasks[task]] if task in self.tasks else self.tasks.values()
        for doc in docs:
            for scene in doc.get("variants", [doc]):
                phrases = [p if isinstance(p, str) else p["text"]
                           for p in scene.get("instructions", [])]
                if (task != doc["task_id"] or "variants" in doc) and (
                        instruction not in phrases):
                    continue
                names = {p["id"]: p["part"] for p in scene["parts"]}
                poses = TrackedPoses(self.camera.for_scene(names, scene["goals"]))
                goals = [Placement(g["part"], names[g["part"]], g["seat"])
                         for g in scene["goals"]]
                arm = ArmController(self.model, HOME_Q, BASE_Z)
                driver = TrackedControl(arm, poses, doc["task_id"], goals,
                                        ordered=scene.get("ordered",
                                                          doc.get("ordered", False)))
                return Episode(poses, driver, driver.actions())
        return None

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
