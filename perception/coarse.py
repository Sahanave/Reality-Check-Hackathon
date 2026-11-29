"""Offline Stage A inference on the policy observation."""

import base64
import json
from pathlib import Path

import cv2
import numpy as np
from safetensors.torch import load_file
import torch

from .geometry import PARTS, SEATS, SIDES, axis_frame, seat_positions
from .model import CoarseNet


def image_tensor(images, names=SIDES):
    views = []
    for name in names:
        value = images[name]
        if isinstance(value, str):
            value = base64.b64decode(value, validate=True)
        if isinstance(value, bytes):
            buffer = np.frombuffer(value, dtype=np.uint8)
            bgr = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
            if bgr is None:
                raise ValueError(f"Invalid {name} JPEG")
            value = bgr[:, :, ::-1]
        if value.shape != (360, 640, 3) or value.dtype != np.uint8:
            raise ValueError(f"{name} must be a 640x360 RGB uint8 image")
        views.append(value.transpose(2, 0, 1))
    return torch.from_numpy(np.stack(views))[None]


class CoarseEstimator:
    def __init__(self, weights, device="cuda", *, use_bundled_refiner=True):
        folder = Path(weights)
        self.config = json.loads((folder / "stage-a.json").read_text())
        if (self.config["version"] != 1 or tuple(self.config["parts"]) != PARTS
                or tuple(self.config["views"]) != SIDES
                or tuple(self.config["seats"]) != SEATS):
            raise ValueError("Incompatible Stage A configuration")
        self.device = torch.device(device)
        self.model = CoarseNet()
        self.model.load_state_dict(load_file(folder / "stage-a.safetensors"))
        self.model.to(self.device, memory_format=torch.channels_last).eval()
        self.refiner = None
        if use_bundled_refiner and self.config.get("side_crop", False):
            from .side_crop import SideRefiner
            self.refiner = SideRefiner(folder, folder, self.device)

    @torch.inference_mode()
    def predict(self, obs):
        images = image_tensor(obs["images"]).to(self.device)
        joints = torch.tensor(obs["proprio"]["joint_pos"], dtype=torch.float32,
                              device=self.device).reshape(1, 6)
        with torch.autocast(self.device.type, torch.bfloat16,
                            enabled=self.device.type == "cuda"):
            out = self.model(images, joints)
        scene = self.decode({k: v[0].cpu().numpy() for k, v in out.items()})
        if self.refiner is not None:
            return self.refiner.apply(obs, scene)
        return scene

    def decode(self, raw):
        fixture = np.r_[raw["fixture_xy"], np.arctan2(*raw["fixture_angle"])]
        xyz = seat_positions(fixture, self.config["local_seats"])
        seats = {}
        for i, name in enumerate(SEATS):
            seat = dict(centre=xyz[i], axis=np.array([0., 0., 1.]))
            if name.startswith("hex"):
                angle = 6 * (fixture[2] + np.pi / 2)
                seat["hex"] = np.array([np.sin(angle), np.cos(angle)])
            seats[name] = seat
        parts = {}
        probability = 1 / (1 + np.exp(-raw["presence"]))
        confidence = probability / (1 + np.exp(-raw["confidence"]))
        for i, name in enumerate(PARTS):
            part = dict(presence=float(probability[i]),
                        confidence=float(confidence[i]),
                        centre=raw["centre"][i], axis=raw["axis"][i])
            if i < 3:
                part["head"], part["tip"] = raw["points"][i]
            else:
                part["axis"] = axis_frame(part["axis"])[0]
            if name.startswith("nut"):
                part["hex"] = raw["hex"][i]
            parts[name] = part
        return dict(fixture=fixture, seats=seats, parts=parts)
