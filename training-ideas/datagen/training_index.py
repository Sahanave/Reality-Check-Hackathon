"""Exclude any training sample with an injected or padded action label."""

import json
from pathlib import Path

import numpy as np


def clean_spans(learn):
    bounds = np.flatnonzero(np.diff([False, *learn, False]))
    return bounds.reshape(-1, 2).tolist()


def chunk_indices(root, action_offsets):
    offsets = list(action_offsets)
    if not offsets or any(isinstance(n, bool) or not isinstance(n, (int, np.integer)) for n in offsets):
        raise ValueError("action_offsets must contain integer frame offsets")
    index = json.loads((Path(root) / "training_index.json").read_text())
    if index["fps"] != 20:
        raise ValueError("expected a 20 Hz training index")
    indices = []
    for ep in index["episodes"]:
        clean = np.zeros(ep["length"], dtype=bool)
        for start, stop in ep["clean_spans"]:
            clean[start:stop] = True
        samples = np.arange(max(0, -min(offsets)), min(len(clean), len(clean) - max(offsets)))
        keep = clean[samples]
        for offset in offsets:
            keep &= clean[samples + offset]
        indices.extend((samples[keep] + ep["start_index"]).tolist())
    return indices
