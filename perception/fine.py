"""Target-conditioned wrist localization and base-frame inference."""

import json
from pathlib import Path

import numpy as np
from safetensors.torch import load_file
import timm
import torch
from torch import nn
from torch.nn import functional as F

from .coarse import image_tensor
from .geometry import (PARTS, SEATS, WRIST_IN_PALM, WRIST_ROT_IN_PALM,
                       axis_and_hex, axis_frame, palm_rotation)


TARGETS = PARTS + SEATS
BOLT_OFFSETS = ((.025, -.030), (.035, -.0425), (.050, -.05935))


class WristNet(nn.Module):
    def __init__(self, imagenet=None):
        super().__init__()
        trunk = timm.create_model("resnet18", pretrained=False)
        if imagenet is not None:
            trunk.load_state_dict(torch.load(imagenet, map_location="cpu",
                                             weights_only=True))
        self.early = nn.Sequential(trunk.conv1, trunk.bn1, trunk.act1,
                                   trunk.maxpool, trunk.layer1, trunk.layer2)
        self.deep = trunk.layer3
        self.fuse = nn.Sequential(nn.Conv2d(384, 64, 3, padding=1),
                                  nn.BatchNorm2d(64), nn.SiLU())
        self.heatmap = nn.Conv2d(64, len(TARGETS), 1)
        self.target_embedding = nn.Embedding(len(TARGETS), 16)
        self.pose = nn.Sequential(nn.Linear(64 * 2 + 16 + 3, 192),
                                  nn.LayerNorm(192), nn.SiLU(),
                                  nn.Linear(192, 6))
        self.register_buffer("mean", torch.tensor([.485, .456, .406])[
            None, :, None, None])
        self.register_buffer("std", torch.tensor([.229, .224, .225])[
            None, :, None, None])
        yy, xx = torch.meshgrid(torch.arange(45), torch.arange(80),
                                indexing="ij")
        self.register_buffer("grid", torch.stack((xx, yy), -1).float()
                             .reshape(-1, 2) * 8 + 3.5)
        self.register_buffer("offsets", torch.tensor(
            list(BOLT_OFFSETS) + [(0., 0.)] * (len(TARGETS) - 3)))

    def forward(self, rgb, target, intrinsics):
        x = rgb.contiguous(memory_format=torch.channels_last).float() / 255
        low = self.early((x - self.mean) / self.std)
        high = F.interpolate(self.deep(low), size=low.shape[-2:],
                             mode="bilinear", align_corners=False)
        features = self.fuse(torch.cat((low, high), dim=1))
        batch = torch.arange(len(rgb), device=rgb.device)
        logits = self.heatmap(features)[batch, target].flatten(1).float()
        prob = logits.softmax(-1)
        uv = (prob[..., None] * self.grid).sum(1)
        pooled = (features.flatten(2) * prob[:, None].to(features.dtype)).sum(2)
        ray = (uv - intrinsics[:, 2:]) / intrinsics[:, :2]
        spread = (prob * ((self.grid - uv[:, None]) / 32).square()
                  .sum(-1)).sum(1, keepdim=True).clamp_min(1e-8).sqrt()
        context = torch.cat((pooled, features.mean((-2, -1)),
                             self.target_embedding(target), ray, spread), 1)
        raw = self.pose(context).float()
        depth = .25 + .06 * raw[:, :1]
        centre = torch.cat((ray * depth, depth), 1)
        axis = F.normalize(raw[:, 1:4], dim=-1)
        points = centre[:, None] + self.offsets[target, :, None] * axis[:, None]
        return dict(logits=logits, centre=centre, axis=axis, points=points,
                    hex=F.normalize(raw[:, 4:6], dim=-1))


def wrist_mount(proprio):
    palm = palm_rotation(proprio["ee_quat"])
    return (np.asarray(proprio["ee_pos"]) + palm @ WRIST_IN_PALM,
            palm @ WRIST_ROT_IN_PALM)


def base_estimate(target, out, pos, rotation):
    estimate = dict(centre=pos + rotation @ out["centre"],
                    axis=rotation @ out["axis"])
    if target.startswith("bolt"):
        estimate["head"], estimate["tip"] = pos + out["points"] @ rotation.T
    elif target.startswith(("nut", "hex")):
        normal, tangent, across = axis_frame(out["axis"])
        angle = np.arctan2(*out["hex"]) / 6
        flat = tangent * np.cos(angle) + across * np.sin(angle)
        local = np.column_stack((flat, np.cross(normal, flat), normal))
        basis = rotation @ local
        normal, phase = axis_and_hex(basis)
        estimate.update(axis=np.array(normal), hex=np.array(phase))
    else:
        estimate["axis"] = axis_frame(estimate["axis"])[0]
    if target in SEATS and estimate["axis"][2] < 0:
        estimate["axis"] *= -1
    return estimate


def seat_on_fixture(target, estimate, camera_position):
    """Intersect the measured image ray with the public fixture seat plane."""
    if target not in SEATS:
        return estimate
    # Fixture v3 tray floor and block top, relative to the base-frame table.
    plane_z = -.187 + (.004 if target == "tray" else .115)
    ray = estimate["centre"] - camera_position
    if abs(ray[2]) < 1e-8:
        return estimate
    scale = (plane_z - camera_position[2]) / ray[2]
    if scale <= 0:
        return estimate
    up = np.array([0., 0., 1.])
    result = dict(centre=camera_position + ray * scale, axis=up)
    if "hex" in estimate:
        axis, tangent, across = axis_frame(estimate["axis"])
        phase = np.arctan2(*estimate["hex"]) / 6
        flat = tangent * np.cos(phase) + across * np.sin(phase)
        if axis @ up < 0:
            axis = -axis
        cross = np.cross(axis, up)
        first = np.cross(cross, flat)
        flat += first + np.cross(cross, first) / (1 + axis @ up)
        angle = 6 * np.arctan2(flat[1], flat[0])
        result["hex"] = np.array([np.sin(angle), np.cos(angle)])
    return result


class WristEstimator:
    def __init__(self, weights, device="cuda"):
        folder = Path(weights)
        self.config = json.loads((folder / "stage-b.json").read_text())
        if (self.config["version"] != 1 or
                tuple(self.config["targets"]) != TARGETS):
            raise ValueError("Incompatible Stage B configuration")
        self.device = torch.device(device)
        self.model = WristNet()
        self.model.load_state_dict(load_file(folder / "stage-b.safetensors"))
        self.model.to(self.device, memory_format=torch.channels_last).eval()
        self.K = torch.tensor(self.config["intrinsics"], device=self.device,
                              dtype=torch.float32).view(1, 4)

    @torch.inference_mode()
    def predict(self, target, obs, *, fixture_plane=True):
        image = image_tensor(obs["images"], ("wrist",))[:, 0].to(self.device)
        idx = torch.tensor([TARGETS.index(target)], device=self.device)
        with torch.autocast(self.device.type, torch.bfloat16,
                            enabled=self.device.type == "cuda"):
            out = self.model(image, idx, self.K)
        values = {k: out[k][0].cpu().numpy()
                  for k in ("centre", "axis", "hex", "points")}
        pos, rot = wrist_mount(obs["proprio"])
        estimate = base_estimate(target, values, pos, rot)
        if fixture_plane:
            return seat_on_fixture(target, estimate, pos)
        return estimate
