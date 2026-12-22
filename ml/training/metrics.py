"""Masked evaluation in the original action units, independent of training weights."""
import math

import numpy as np
import torch

from .data import ACTIONS
from .model import SPEC, decode, encode, head_losses


def training_counts(labels, valid):
    """One histogram per head from the training split only."""
    return {
        name: torch.bincount(labels[valid[:, i], i], minlength=max(2, head["width"])).tolist()
        for i, (name, head) in enumerate(zip(ACTIONS, SPEC["heads"]))
    }


def prior_logits(counts):
    """Constant baseline with additive smoothing for unseen classes."""
    logits = []
    for name, head in zip(ACTIONS, SPEC["heads"]):
        log_counts = [math.log(c + 0.5) for c in counts[name]]
        if head["width"] == 1:
            logits.append(log_counts[1] - log_counts[0])
        else:
            logits.extend(log_counts)
    return torch.tensor(logits, dtype=torch.float32)


class Metrics:
    """Accumulate sums on CPU, then normalize each head over all its valid labels."""

    def __init__(self):
        self.support = np.zeros(9, dtype=np.int64)
        self.correct = np.zeros(9, dtype=np.int64)
        self.loss = np.zeros(9, dtype=np.float64)
        self.positive = np.zeros(9, dtype=np.int64)
        self.predicted = np.zeros(9, dtype=np.int64)
        self.true_positive = np.zeros(9, dtype=np.int64)
        self.error = np.zeros(2, dtype=np.float64)

    def update(self, logits, actions, valid):
        targets = encode(actions)
        predicted = decode(logits)
        self.support += valid.sum(0).numpy()
        self.correct += ((encode(predicted) == targets) & valid).sum(0).numpy()
        self.loss += (head_losses(logits, targets) * valid).double().sum(0).numpy()
        actual = (actions == 1) & valid
        positive = (predicted == 1) & valid
        self.positive += actual.sum(0).numpy()
        self.predicted += positive.sum(0).numpy()
        self.true_positive += (actual & positive).sum(0).numpy()
        self.error += ((predicted - actions).abs() * valid)[:, 7:].double().sum(0).numpy()

    def report(self):
        heads = {}
        losses = []
        for i, name in enumerate(ACTIONS):
            n = int(self.support[i])
            head = heads[name] = {"valid": n}
            if not n:
                continue
            head.update(loss=float(self.loss[i] / n), accuracy=float(self.correct[i] / n))
            losses.append(head["loss"])
            if 2 <= i < 7:
                p, q, tp = int(self.positive[i]), int(self.predicted[i]), int(self.true_positive[i])
                head.update(positives=p, predicted=q, truePositives=tp,
                            precision=tp/q if q else None, recall=tp/p if p else None,
                            f1=2*tp/(p+q) if p+q else None)
            if i >= 7:
                head["maeDegrees"] = math.degrees(self.error[i-7] / n)
        if not losses or not all(map(math.isfinite, losses)):
            raise ValueError("No valid labels or non-finite evaluation loss")
        return {"loss": sum(losses)/len(losses), "heads": heads}


@torch.no_grad()
def evaluate(data, batch_size, device, model=None, counts=None):
    """Use either policy outputs or the constant distribution learned on train."""
    if model is not None:
        model.eval()
    else:
        prior = prior_logits(counts)
    stats = Metrics()
    for start in range(0, len(data), batch_size):
        stop = min(start + batch_size, len(data))
        if model is None:
            logits = prior.expand(stop-start, -1)
        else:
            inputs = torch.from_numpy(data.inputs(np.arange(start, stop))).to(device)
            logits = model(inputs).cpu()
        stats.update(logits, torch.from_numpy(data.actions[start:stop]),
                     torch.from_numpy(data.valid[start:stop]))
    return stats.report()
