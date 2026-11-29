"""Estimate kit-part poses from full-resolution side-camera crops."""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file
import timm

from .coarse import image_tensor
from .geometry import ORIGIN, PARTS, SCALE, SIDES, axis_frame


SIZE = 96
BOLT_OFFSETS = ((.025, -.030), (.035, -.0425), (.050, -.05935))


def projection(pos, rotation, intrinsics):
    fx, fy, cx, cy = intrinsics
    k = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
    view = np.asarray(rotation).reshape(3, 3).T
    return k @ np.column_stack((view, -view @ pos))


def nominal_projections(cameras):
    projections = []
    for name in SIDES:
        camera = cameras[name]
        x, y = np.array(camera['xyaxes']).reshape(2, 3)
        x /= np.linalg.norm(x)
        y -= (x @ y) * x
        y /= np.linalg.norm(y)
        rot = np.column_stack((x, -y, -np.cross(x, y)))
        f = 180 / np.tan(np.deg2rad(camera['fovy']) / 2)
        projections.append(projection(camera['pos'], rot, (f, f, 319.5, 179.5)))
    return np.stack(projections)


def project(points, matrices):
    optical = np.einsum('vij,...j->...vi', matrices[..., :3], points)
    optical += matrices[..., 3]
    return optical[..., :2] / optical[..., 2:]


def crop_inputs(images, scene, matrices):
    """Only policy images and the coarse predictions determine each crop."""
    priors = []
    for name in PARTS:
        p = scene['parts'][name]
        priors.append(np.r_[p['centre'], p['axis'], p.get('hex', (0, 1)),
                            p['presence'], p['confidence']])
    priors = np.float32(priors)
    origins = np.rint(project(priors[:, :3], matrices) - SIZE / 2).astype(int)
    crops = np.zeros((len(PARTS), 2, SIZE, SIZE, 3), dtype=np.uint8)
    for i, origin in enumerate(origins):
        for v, (ox, oy) in enumerate(origin):
            x, y = max(0, ox), max(0, oy)
            r, b = min(640, ox + SIZE), min(360, oy + SIZE)
            if x < r and y < b:
                crops[i, v, y-oy:b-oy, x-ox:r-ox] = images[v, y:b, x:r]
    globals_ = np.stack([cv2.resize(cv2.cvtColor(v, cv2.COLOR_RGB2GRAY),
                                    (96, 54), interpolation=cv2.INTER_AREA)
                         for v in images])
    return crops, priors, origins, globals_


def block(inputs, outputs, stride):
    return nn.Sequential(nn.Conv2d(inputs, outputs, 3, stride, 1, bias=False),
                         nn.BatchNorm2d(outputs), nn.SiLU())


class CropNet(nn.Module):
    def __init__(self, imagenet=None):
        super().__init__()
        trunk = timm.create_model('resnet18', pretrained=False)
        if imagenet:
            trunk.load_state_dict(torch.load(imagenet, weights_only=True,
                                             map_location='cpu'))
        self.stem = nn.Sequential(trunk.conv1, trunk.bn1, trunk.act1,
                                  trunk.maxpool, trunk.layer1)
        self.context = nn.Sequential(block(1, 12, 2), block(12, 24, 2),
                                     block(24, 24, 2), nn.AdaptiveAvgPool2d(
                                         (3, 6)), nn.Flatten(),
                                     nn.Linear(24 * 18, 48), nn.SiLU())
        self.kind = nn.Embedding(7, 12)
        self.condition = nn.Linear(12 + 10 + 2, 64)
        self.maps = nn.Sequential(block(64, 48, 1), block(48, 32, 1),
                                  nn.Conv2d(32, 3, 1))
        self.local = nn.Sequential(trunk.layer2, nn.Conv2d(128, 16, 1),
                                   nn.AdaptiveAvgPool2d((3, 3)), nn.Flatten())
        self.shift = nn.Sequential(nn.Linear(48 + 10, 64), nn.SiLU(),
                                   nn.Linear(64, 2))
        ninputs = 2 * (144 + 6 + 3 + 2 + 48) + 12 + 10
        self.head = nn.Sequential(nn.Linear(ninputs, 256), nn.LayerNorm(256),
                                  nn.SiLU(), nn.Dropout(.1),
                                  nn.Linear(256, 128), nn.SiLU(),
                                  nn.Linear(128, 10))
        axis = (torch.arange(SIZE // 4) + .5) * 4
        y, x = torch.meshgrid(axis, axis, indexing='ij')
        self.register_buffer('xy', torch.stack((x, y), -1).reshape(-1, 2))
        self.register_buffer('view_ids', torch.eye(2))
        self.register_buffer('origin', torch.tensor(ORIGIN))
        self.register_buffer('scale', torch.tensor(SCALE))

    def forward(self, crops, priors, globals_, kinds):
        batch = len(kinds)
        rgb = crops.reshape(-1, SIZE, SIZE, 3).permute(0, 3, 1, 2)
        rgb = (rgb.float() / 255 - .45) / .225
        stem = self.stem(rgb.contiguous(memory_format=torch.channels_last))
        context = self.context(globals_.reshape(-1, 1, 54, 96).float() / 255)
        p = torch.cat(((priors[:, :3] - self.origin) / self.scale,
                       priors[:, 3:]), 1)
        part = torch.cat((self.kind(kinds), p), 1)
        per_view = part.repeat_interleave(2, 0)
        bias = self.condition(torch.cat((per_view, self.view_ids.repeat(
            batch, 1)), 1))
        local = stem + bias[:, :, None, None]
        maps = self.maps(local).flatten(2).float()
        probs = maps.softmax(-1)
        uv = probs @ self.xy
        shift = self.shift(torch.cat((context, p.repeat_interleave(2, 0)), 1))
        pixels = (uv - SIZE / 2) / 32 - shift[:, None]
        features = torch.cat((self.local(local), pixels.flatten(1),
                              probs.amax(-1), shift, context), 1)
        joined = torch.cat((features.reshape(batch, -1), part), 1)
        raw = self.head(joined).float()
        axis = F.normalize(priors[:, 3:6] + raw[:, 3:6], dim=-1)
        return dict(centre=priors[:, :3] + raw[:, :3] * .05, axis=axis,
                    hex=F.normalize(raw[:, 6:8], dim=-1), logits=raw[:, 8],
                    confidence=raw[:, 9], uv=uv.reshape(batch, 2, 3, 2),
                    peaks=probs.amax(-1).reshape(batch, 2, 3),
                    maps=maps.reshape(batch, 2, 3, -1),
                    shift=shift.reshape(batch, 2, 2))


def stereo_correction(output, priors, matrices):
    """Correct the direct pose with weighted side-view reprojection errors."""
    centres = output['centre']
    origin = np.rint(project(priors[:, :3], matrices) - SIZE / 2)
    observed = origin + output['uv'][:, :, 0] - 32 * output['shift']
    predicted = project(centres, matrices)
    depth = (centres @ matrices[:, 2, :3].T + matrices[:, 2, 3])
    jac = (matrices[None, :, :2, :3]
           - predicted[..., None] * matrices[None, :, None, 2, :3])
    jac /= depth[:, :, None, None]
    # Diffuse heatmaps, off-screen points and inconsistent matches carry less
    # information. The prior also keeps a single view from determining depth.
    residual = observed - predicted
    weight = np.clip(output['peaks'][:, :, 0] / .16, 0, 1)
    weight *= ((observed >= 0) & (observed < [640, 360])).all(-1)
    weight /= 1 + (np.linalg.norm(residual, axis=-1) / 15)**2
    jt = np.swapaxes(jac * weight[..., None, None], -1, -2)
    system = (jt @ jac).sum(1) + np.diag([110., 110., 230.])**2
    rhs = (jt @ residual[..., None]).sum(1)
    return np.linalg.solve(system, rhs)[..., 0]


class SideRefiner:
    def __init__(self, weights, coarse_weights, device):
        folder = Path(weights)
        self.config = json.loads((folder / 'side-crop.json').read_text())
        digest = hashlib.file_digest
        with (Path(coarse_weights) / 'stage-a.safetensors').open('rb') as f:
            if digest(f, 'sha256').hexdigest() != self.config['coarse_sha256']:
                raise ValueError('Side refiner requires its fitted prior')
        self.matrices = np.array(self.config['projections'])
        self.device = torch.device(device)
        self.model = CropNet().to(device).eval()
        self.model.load_state_dict(load_file(folder / 'side-crop.safetensors'))

    @torch.inference_mode()
    def apply(self, obs, scene):
        images = image_tensor(obs['images'])[0].permute(0, 2, 3, 1).numpy()
        crops, priors, _, global_images = crop_inputs(images, scene,
                                                     self.matrices)
        inputs = (crops, priors, np.repeat(global_images[None], 7, 0),
                  np.arange(7))
        with torch.autocast(self.device.type, torch.bfloat16,
                            enabled=self.device.type == 'cuda'):
            values = self.model(*(torch.as_tensor(x, device=self.device)
                                  for x in inputs))
        out = {k: v.float().cpu().numpy() for k, v in values.items()
               if k != 'maps'}
        if self.config.get('stereo_mix', 0):
            delta = stereo_correction(out, priors, self.matrices)
            out['centre'] += self.config['stereo_mix'] * delta
        for i, name in enumerate(PARTS):
            p = scene['parts'][name]
            mix = self.config['presence_mix']
            previous = np.clip(p['presence'], 1e-6, 1 - 1e-6)
            odds = (1-mix)*np.log(previous/(1-previous)) + mix*out['logits'][i]
            p['presence'] = float(1 / (1 + np.exp(-np.clip(odds, -50, 50))))
            p['confidence'] = float(p['presence'] /
                                    (1 + np.exp(-out['confidence'][i])))
            p['centre'], p['axis'] = out['centre'][i], out['axis'][i]
            if i < 3:
                offsets = np.asarray(BOLT_OFFSETS[i])[:, None]
                p['head'], p['tip'] = p['centre'] + offsets * p['axis']
            else:
                p['axis'] = axis_frame(p['axis'])[0]
                if name.startswith('nut'):
                    p['hex'] = out['hex'][i]
        return scene
