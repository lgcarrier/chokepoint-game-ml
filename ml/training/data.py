"""Assemble split-specific v1 decisions, stacking history only for a requested batch."""
from bisect import bisect_left
from collections import Counter, defaultdict
from contextlib import ExitStack
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from ml.dataset.dataset import Dataset, SPLITS


# The order and normalization are part of the policy's input contract.
OBSERVATIONS = tuple("""
velForward velRight velUp isGrounded isCrouching hpRatio ammoRatio recoilPitch
ads reloading canFire isPistol isRifle isSniper navSin navCos navDist navDeltaY
clearance0 clearance1 clearance2 clearance3 clearance4 clearance5 clearance6 clearance7 clearance8
hasTarget targetDeltaYaw targetDeltaPitch targetDist targetVelRight targetVelForward
timeSinceLastSeen dangerSin dangerCos
""".split())
ACTIONS = ("forward", "right", "crouch", "jump", "walk", "fire", "reload", "yaw", "pitch")
CONTEXTS = ("travel", "combat", "peek", "retreat", "handling", "objective")
SCALES = {
    "horizontalMps": 8, "verticalMps": 12, "hp": 100, "recoilDegrees": 16,
    "navMetres": 25, "riseMetres": 8, "clearanceMetres": 8, "yawRadians": math.pi,
    "pitchRadians": math.pi / 2, "targetMetres": 50, "memorySeconds": 4, "soundSeconds": .75,
}
SOURCES = ("native", "model", "human")


def _include(intervals, seg):
    """Keep the first whole clip covering an actor's time on a scenario."""
    start, duration = seg["t"], seg["duration"]
    if (not math.isfinite(start) or start < 0 or not math.isfinite(duration) or duration <= 0
            or not isinstance(seg["round"], int) or seg["round"] < 1
            or not isinstance(seg["actor"], str) or not seg["actor"]):
        raise ValueError("Invalid clip identity or interval")
    # Windows are half-open. Ignore floating-point noise at adjacent boundaries.
    start, end = round(start, 9), round(start + duration, 9)
    spans = intervals[seg["matchId"], seg["round"], seg["actor"]]
    i = bisect_left(spans, (start,))
    if (i and spans[i-1][1] > start) or (i < len(spans) and spans[i][0] < end):
        return False
    spans.insert(i, (start, end))
    return True


def _select(datasets, split, sources, mirror):
    intervals = defaultdict(list)
    clips, skipped, skipped_rows = [], 0, 0
    counts, maps = Counter(), Counter()
    matches, scenarios = set(), set()
    for dataset in datasets:
        m = dataset.meta
        if (tuple(m["observations"]) != OBSERVATIONS or tuple(m["actions"]) != ACTIONS
                or tuple(m["contexts"]) != CONTEXTS or m.get("scales") != SCALES):
            raise ValueError("Incompatible v1 observation, action, context or normalization schema")
        for i, seg in enumerate(m["segments"]):
            if seg["split"] != split or seg["source"] not in sources:
                continue
            if not _include(intervals, seg):
                skipped += 1
                skipped_rows += seg["rows"]
                continue
            clips.append((dataset, i, seg))
            rows = seg["rows"] * (2 if mirror else 1)
            counts[seg["source"]] += rows
            maps[seg.get("map"), seg.get("variant"), seg.get("mode"), seg.get("mapHash")] += rows
            matches.add(seg["matchId"])
            # A repeat of a seeded simulation may have a new match ID. Keep
            # the scenario independent across splits even if its policy changed.
            if "simulationHz" in seg:
                scenarios.add((seg.get("mapHash") or seg["map"], seg.get("variant") or "",
                               seg["mode"], seg["seed"]))
    rows = sum(counts.values())
    return clips, {
        "split": split, "rows": rows, "segments": len(clips), "matches": sorted(matches),
        "scenarios": sorted(scenarios),
        "maps": [dict(map=name, variant=variant, mode=mode, mapHash=digest, rows=count)
                 for (name, variant, mode, digest), count in maps.items()],
        "sources": dict(counts), "mirroredRows": rows // 2 if mirror else 0,
        "skippedSegments": skipped, "skippedRows": skipped_rows,
    }


class Decisions:
    def __init__(self, clips, summary, mirror):
        n = summary["rows"]
        self.summary = summary
        # The last row is shared zero padding for missing history. Keep fully
        # masked actions in the timeline so the next observation stays causal.
        self._values = np.zeros((n + 1, 36), np.float32)
        self._mask = np.zeros((n + 1, 36), bool)
        self._start = np.empty(n, np.int64)
        self.actions = np.empty((n, 9), np.float32)
        self.valid = np.empty((n, 9), bool)
        context = np.empty(n, np.uint8)
        at = 0
        for dataset, index, seg in clips:
            for reflected in range(2 if mirror else 1):
                block = slice(at, at + seg["rows"])
                self._start[block] = at
                if reflected and not seg["mirrored"]:
                    self._reflect(slice(at - seg["rows"], at), block, context)
                else:
                    # Reuse the v1 reader's per-row and duration validation on
                    # selected segments only. Store just the latest frame.
                    samples = dataset.segment_samples(index, mirrored=bool(reflected))
                    for j, sample in enumerate(samples, at):
                        self._values[j] = sample["obs"][-36:]
                        self._mask[j] = sample["feature_mask"][-36:]
                        self.actions[j] = sample["act"]
                        self.valid[j] = sample["action_mask"]
                        context[j] = CONTEXTS.index(sample["context"])
                at += seg["rows"]
        self._values[~self._mask] = 0
        active = self.valid.any(axis=1)
        counts = np.bincount(context[active], minlength=len(CONTEXTS))
        self.weights = active.astype(np.float32)
        if summary["split"] == "train" and active.any():
            roots = np.sqrt(counts)
            self.weights[active] = (counts.sum() / roots.sum()) / roots[context[active]]
        summary.update(eligible=int(active.sum()), contexts=dict(zip(CONTEXTS, counts.tolist())))

    def _reflect(self, src, dst, context):
        # Match CPBotObservations.mirror/mirrorMask and convert.cjs.
        self._values[dst] = self._values[src]
        self._mask[dst] = self._mask[src]
        self._values[dst, 18:27] = self._values[src, 26:17:-1]
        self._mask[dst, 18:27] = self._mask[src, 26:17:-1]
        self._values[dst, [1, 14, 28, 31, 34]] *= -1
        self.actions[dst] = self.actions[src]
        self.actions[dst, [1, 7]] *= -1
        self.valid[dst] = self.valid[src]
        context[dst] = context[src]

    def __len__(self):
        return len(self.actions)

    def inputs(self, indices):
        """Four frames, oldest first, followed by their four availability masks."""
        ids = np.asarray(indices)
        if ids.ndim != 1 or (ids.size and (ids.dtype.kind not in "iu" or ids.min() < 0 or ids.max() >= len(self))):
            raise IndexError("Expected a batch of valid decision indices")
        ids = ids.astype(np.intp, copy=False)
        history = ids[:, None] + np.arange(-3, 1)
        history[history < self._start[ids, None]] = -1
        return np.concatenate((self._values[history].reshape(len(ids), 144),
                               self._mask[history].reshape(len(ids), 144)), axis=1)


def _priority_rows(directory, datasets, clips, summary, mirror):
    """Read one quarter-unit multiplier per original row, in selected.bin order."""
    root = Path(directory)
    if summary["split"] != "train" or not mirror:
        raise ValueError("Priority weights require mirrored training data")
    if not datasets or Path(summary["files"][0]["prefix"]).resolve() != (root / "selected").resolve():
        raise ValueError("The first prefix must be the priority directory's selected dataset")
    meta = datasets[0].meta
    if (summary["skippedRows"] or any(ds.meta["splits"]["train"] for ds in datasets[1:])
            or len(clips) != len(meta["segments"])
            or any(ds is not datasets[0] or i != n or seg["mirrored"]
                   for n, (ds, i, seg) in enumerate(clips))):
        raise ValueError("Priorities require every selected clip in order and no other training data")
    stats = json.loads((root / "selection.json").read_text(encoding="utf-8"))
    raw = (root / "priority.u8").read_bytes()
    if (stats["sha256"] != meta["sha256"] or hashlib.sha256(raw).hexdigest() != stats["prioritySha256"]
            or len(raw) != stats["rows"] or len(raw) != meta["rows"] or stats["selected"] != len(clips)):
        raise ValueError("Priority digest or dimensions do not match the selected data")
    factors = np.frombuffer(raw, dtype=np.uint8)
    counts = {"retake": int((factors == 8).sum()), "hold": int((factors == 5).sum())}
    if counts != stats["priorityRows"] or not np.isin(factors, (4, 5, 8)).all():
        raise ValueError("Invalid priority values or counts")
    return factors, stats


def load_data(prefixes, split, sources, mirror=True, *, priority_dir=None):
    """Load one split from v1 prefixes. Earlier prefixes win overlapping clips."""
    if isinstance(prefixes, (str, Path)):
        prefixes = [prefixes]
    sources = {sources} if isinstance(sources, str) else set(sources)
    if split not in SPLITS or not sources or sources.difference(SOURCES):
        raise ValueError("Unknown split or controller source")
    mirror = mirror and split == "train"
    with ExitStack() as stack:
        datasets, files = [], []
        for prefix in prefixes:
            dataset = stack.enter_context(Dataset(prefix))
            datasets.append(dataset)
            files.append({"prefix": str(prefix), "sha256": dataset.meta["sha256"],
                          "metaSha256": hashlib.sha256(Path(str(prefix) + ".meta.json").read_bytes()).hexdigest()})
        clips, summary = _select(datasets, split, sources, mirror)
        summary["files"] = files
        if priority_dir is None:
            return Decisions(clips, summary, mirror)
        factors, stats = _priority_rows(priority_dir, datasets, clips, summary, mirror)
        data = Decisions(clips, summary, mirror)
        # Each clip is immediately followed by its own mirror. Reflect the
        # multiplier at that boundary instead of duplicating the whole file.
        before = float(data.weights.sum())
        if summary["eligible"] != 2 * stats["unmasked"]:
            raise ValueError("Priority selection does not match the number of eligible rows")
        for _, _, seg in clips:
            i, n = seg["start"], seg["rows"]
            block = data.weights[2*i:2*(i+n)].reshape(2, n)
            scale = factors[i:i+n].astype(np.float32) / 4
            if ((block[0] == 0) & (scale != 1)).any():
                raise ValueError("Masked actions cannot receive priority boosts")
            block *= scale
        summary["selectionWeights"] = dict(multiplierSha256=stats["prioritySha256"],
            boostedIncludingMirrors=2 * sum(stats["priorityRows"].values()),
            before=before, after=float(data.weights.sum()), retake=2., hold=1.25)
        return data
