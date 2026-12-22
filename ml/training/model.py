"""Small 16 Hz imitation policy and masked losses for Chokepoint decisions."""
from functools import lru_cache
from itertools import accumulate

import torch
from torch import nn
from torch.nn import functional as F

from .data import ACTIONS, OBSERVATIONS, SCALES


def _centers(*positive):
    return [-v for v in reversed(positive)] + [0.] + list(positive)


# Interior centers approximate absolute turn medians within buckets in
# training duels. The extremes match the native motor's radian-per-second caps.
YAW = _centers(.010, .027, .062, .130, 3.9 / 16)
PITCH = _centers(.004, .013, .038, 2.5 / 16)
WIDTHS = (3, 3, 1, 1, 1, 1, 1, len(YAW), len(PITCH))
CLASSES = tuple(max(2, width) for width in WIDTHS)
SPEC = {
    "architecture": "chokepoint.mlp.v1", "hidden": [128, 128, 128], "activation": "relu",
    "hz": 16, "history": 4, "observations": list(OBSERVATIONS), "scales": SCALES,
    "input_layout": ["observations_oldest_first", "availability_oldest_first"],
    "input_dim": 288, "output_dim": sum(WIDTHS), "actions": list(ACTIONS),
    "heads": [{"name": name, "offset": sum(WIDTHS[:i]), "width": width,
               "loss": "bce_with_logits" if width == 1 else "cross_entropy"}
              for i, (name, width) in enumerate(zip(ACTIONS, WIDTHS))],
    "movement_classes": [-1, 0, 1], "yaw_bins": YAW, "pitch_bins": PITCH,
    "angle_units": "radians_per_decision", "binary_logit_threshold": 0.,
}


class Policy(nn.Sequential):
    """Packed logits share a single hidden representation across all nine heads."""

    def __init__(self):
        previous = SPEC["input_dim"]
        layers = []
        for width in SPEC["hidden"]:
            layers.extend([nn.Linear(previous, width), nn.ReLU()])
            previous = width
        super().__init__(*layers, nn.Linear(previous, SPEC["output_dim"]))


def _angle_labels(delta, centers):
    # Compare magnitudes so ties resolve toward zero for both signs. The
    # mirrored yaw class is exactly 10 - original even at a bin boundary.
    zero = len(centers) // 2
    edges = [(a + b) / 2 for a, b in zip(centers[zero:], centers[zero+1:])]
    distance = torch.bucketize(delta.abs(), delta.new_tensor(edges))
    return zero + distance * delta.sign().long()


def encode(actions):
    """Convert v1 [B, 9] decisions to integer class labels once on the CPU."""
    labels = actions.long()
    labels[:, :2] += 1
    labels[:, 7] = _angle_labels(actions[:, 7], YAW)
    labels[:, 8] = _angle_labels(actions[:, 8], PITCH)
    return labels


def decode(logits):
    """Greedy [B, 9] decisions in the recorder's axes and radians."""
    movement = logits[:, :6].reshape(-1, 2, 3).argmax(-1) - 1
    buttons = logits[:, 6:11] > 0
    yaw = logits.new_tensor(YAW)[logits[:, 11:22].argmax(1)]
    pitch = logits.new_tensor(PITCH)[logits[:, 22:].argmax(1)]
    return torch.cat([movement.to(logits.dtype), buttons.to(logits.dtype),
                      yaw[:, None], pitch[:, None]], dim=1)


def class_weights(labels, valid):
    """Pack 36 inverse square root weights using valid training labels only.

    Each binary head has separate negative and positive weights. Normalize to
    mean one over observed examples within a head and zero for unseen classes.
    """
    weights = []
    for i, size in enumerate(CLASSES):
        counts = torch.bincount(labels[valid[:, i], i], minlength=size).float()
        scale = counts.sum() / counts.sqrt().sum().clamp_min(1)
        weights.append(torch.where(counts > 0, scale / counts.clamp_min(1).sqrt(), 0.))
    return torch.cat(weights)


def head_losses(logits, labels):
    """Unweighted CE/BCE per example and action. Apply validity before reducing."""
    movement = F.cross_entropy(logits[:, :6].reshape(-1, 3), labels[:, :2].reshape(-1),
                               reduction="none").reshape(-1, 2)
    buttons = F.binary_cross_entropy_with_logits(logits[:, 6:11], labels[:, 2:7].to(logits.dtype),
                                                 reduction="none")
    yaw = F.cross_entropy(logits[:, 11:22], labels[:, 7], reduction="none")
    pitch = F.cross_entropy(logits[:, 22:], labels[:, 8], reduction="none")
    return torch.cat([movement, buttons, yaw[:, None], pitch[:, None]], dim=1)


@lru_cache(maxsize=4)
def _offsets(device):
    # One device-local gather for all heads, without copying indices each step.
    return torch.tensor(list(accumulate(CLASSES[:-1], initial=0)), device=device)


def loss(logits, labels, valid, weights, classes=None):
    """Mean across active heads of independently normalized weighted losses."""
    effective = valid * weights[:, None]
    if classes is not None:
        indices = labels + _offsets(labels.device)
        effective = effective * classes.index_select(0, indices.flatten()).view_as(labels)
    totals = (head_losses(logits, labels) * effective).sum(0)
    mass = effective.sum(0)
    means = totals / mass.clamp_min(1e-8)
    return means.sum() / (mass > 0).sum().clamp_min(1)
