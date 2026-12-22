#!/usr/bin/env python3
"""Select non-overlapping 3–5 second demonstrations from a Chokepoint v1 dataset."""
import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
import hashlib
from itertools import groupby, islice
import json
import math
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ml.dataset.dataset import Dataset, ROW, SPLITS

HZ = 16
ACTIONS = ["forward", "right", "crouch", "jump", "walk", "fire", "reload", "yaw", "pitch"]
OBJECTIVES = {"planted", "defused", "hostageRescued", "vipEscaped"}
# Combat is rare compared with navigation. A successful retreat is also useful.
PRIORITY = {"combat": 3, "peek": 3, "retreat": 2, "objective": 3,
            "recovery": 1, "handling": 1, "travel": 1}


def check_labels(segment):
    """Scoring metadata is stored separately from the binary decision digest."""
    for e in segment["events"]:
        i = e["row"]
        if (not isinstance(i, int) or not 0 <= i < segment["rows"] or
                not segment["t"] + i/HZ - 1e-6 <= e["t"] <= segment["t"] + (i+1)/HZ + 1e-6):
            raise ValueError("Event outside its decision")
        if e["type"] in ("damageDealt", "damageTaken") and not 0 <= e["amount"] < math.inf:
            raise ValueError("Invalid damage label")
    previous = -1
    for g in segment["weaponGroups"]:
        if not isinstance(g["row"], int) or not previous < g["row"] < segment["rows"]:
            raise ValueError("Invalid weapon transition")
        previous = g["row"]


def spans(segment, seconds):
    """Tile backwards to retain terminal events. Never reach into the next life."""
    n = segment["rows"]
    width = HZ * seconds
    # A short final decision can leave 48 rows just under three seconds.
    tail = width + int(seconds == 3 and segment["duration"] < n/HZ - 1e-8)
    last = max(0, n - tail)
    first = last % width
    if first:
        yield 0, first
    for start in range(first, last, width):
        yield start, start + width
    yield last, n


def clip(segment, start, stop):
    events = [dict(e, row=e["row"]-start) for e in segment["events"] if start <= e["row"] < stop]
    metrics = dict.fromkeys(("kill", "death", "damageDealt", "damageTaken", "fire"), 0)
    for e in events:
        if e["type"] in metrics:
            metrics[e["type"]] += e["amount"] if e["type"] in ("damageDealt", "damageTaken") else 1
    groups = [{"row": 0, "category": None}]
    for g in segment["weaponGroups"]:
        if g["row"] <= start:
            groups[0]["category"] = g["category"]
        elif g["row"] < stop:
            groups.append(dict(g, row=g["row"]-start))
    duration = (segment["duration"] if stop == segment["rows"] else stop/HZ) - start/HZ
    return dict(segment, rows=stop-start, t=segment["t"]+start/HZ, duration=duration,
                events=events, metrics=metrics, weaponGroups=groups)


def dominant_weapon(window):
    counts = Counter()
    groups = window["weaponGroups"]
    for current, after in zip(groups, groups[1:] + [{"row": window["rows"]}]):
        counts[current["category"] or "unknown"] += after["row"] - current["row"]
    return counts.most_common(1)[0][0]


def evaluate(window, samples):
    """Return a rejection reason or the activity and score for one original window."""
    if window["duration"] < 3 - 1e-8:
        return "short", None
    active = [s for s in samples if any(s["action_mask"])]
    if len(active) * 4 < len(samples):
        return "masked", None
    # Require actual movement as well as an input. Holding W against a wall,
    # standing still and surviving, or just taking damage earns no credit.
    moving = sum(bool(s["act"][0] or s["act"][1]) and math.hypot(*s["obs"][-36:-34]) > .05
                 for s in active)
    target = 27 - 36  # hasTarget in the newest observation
    visible = any(s["feature_mask"][target] and s["obs"][target] > .5 for s in active)
    contexts = Counter(s["context"] for s in active)
    objective = any(e["type"] in OBJECTIVES and e.get("own") for e in window["events"])
    m = window["metrics"]
    hit = bool(m["kill"] or m["damageDealt"])
    duel = hit or (visible and (m["fire"] or m["damageTaken"]))
    if not (hit or objective or (visible and m["fire"]) or moving >= 4):
        return "idle", None

    net = m["damageDealt"] - m["damageTaken"]
    if objective:
        context = "objective"
    elif duel and not m["death"] and net < 0 and moving >= 4:
        context = "recovery"
    elif duel or visible:
        context = "peek" if contexts["peek"] >= 4 else "retreat" if contexts["retreat"] >= 4 else "combat"
    else:
        context = contexts.most_common(1)[0][0]

    # Bound overkill and reward survival only after active engagement. Compare
    # scores within the same kind of activity, map, controller and weapon.
    score = (4*(m["kill"] - m["death"]) + max(-2, min(2, net/50)) +
             3*int(objective) + int(duel and not m["death"]) + .25*moving/len(samples))
    return context, round(score, 6)


def select(dataset, seconds, keep, keep_short_model=False):
    chosen = defaultdict(list)
    preserved = 0
    groups = defaultdict(list)
    rejected = Counter()
    passthrough = Counter()
    # Dataset.samples validates both halves and all durations. groupby drains
    # skipped rows without computing any score for a mirror, human or holdout.
    for (index, mirror), rows in groupby(dataset.samples(), lambda r: (r["segment"], r["mirrored"])):
        seg = dataset.meta["segments"][index]
        if mirror:
            continue
        if seg["split"] != "train" or seg["source"] == "human":
            passthrough[seg["split"]] += 1
            continue
        if seg["source"] not in ("native", "model"):
            raise ValueError("Unknown controller source")
        check_labels(seg)
        for start, stop in spans(seg, seconds):
            samples = list(islice(rows, stop-start))
            window = clip(seg, start, stop)
            context, score = evaluate(window, samples)
            # In a hybrid round the model can take over for only a handful
            # of ticks. Keep these bursts separate from the native guards.
            if (keep_short_model and context == "short" and seg["source"] == "model" and
                    any(any(row["action_mask"]) for row in samples)):
                window["selection"] = {"segment": index, "row": start, "context": "short-model",
                                       "weapon": dominant_weapon(window), "score": None}
                chosen[index].append(window)
                preserved += 1
                continue
            if score is None:
                rejected[context] += 1
                continue
            weapon = dominant_weapon(window)
            key = (seg["source"], seg["map"], context, weapon,
                   seg.get("variant", ""), seg.get("mapHash", ""))
            window["selection"] = {"segment": index, "row": start, "score": score,
                                   "context": context, "weapon": weapon}
            # A stable tie-break avoids selecting the first player of each match.
            identity = (seg["matchId"], seg["round"], seg["actor"], window["t"])
            tie = hashlib.sha256(json.dumps(identity).encode()).digest()
            groups[key].append((-score, tie, window))

    ranked = []
    for key, entries in groups.items():
        # One opportunity per stratum, then allocate more to large groups
        # sublinearly. Only the top-ranked prefix of each group can be selected.
        weight = PRIORITY[key[2]] * math.sqrt(len(entries))
        for rank, (loss, tie, window) in enumerate(sorted(entries, key=lambda v: v[:2])):
            ranked.append((rank/weight, loss, tie, key, window))
    count = math.ceil(len(ranked) * keep)
    selected = Counter()
    for _, _, _, key, window in sorted(ranked, key=lambda v: v[:3])[:count]:
        selected[key] += 1
        chosen[window["selection"]["segment"]].append(window)
    rejected["rank"] = len(ranked) - count
    report = {"algorithm": "filtered-self-play-v1", "seconds": seconds, "keep": keep,
              "eligible": len(ranked) + preserved, "selected": count + preserved,
              "keepShortModel": keep_short_model, "preservedShortModel": preserved, "rejected": dict(rejected),
              "passthroughSegments": dict(passthrough), "groups": [
                  dict(source=key[0], map=key[1], context=key[2], weapon=key[3],
                       variant=key[4] or None, mapHash=key[5] or None,
                       eligible=len(groups[key]), selected=selected[key])
                  for key in sorted(groups)]}
    return chosen, report


def weights(counts):
    norm = sum(math.sqrt(n) for n in counts)
    return [sum(counts)/(norm*math.sqrt(n)) if n else 0 for n in counts]


def write_dataset(dataset, chosen, stream):
    meta = dict(dataset.meta, rows=0, segments=[], splits=dict.fromkeys(SPLITS, 0))
    counts = [0] * len(meta["contexts"])
    classes = [[0]*3, [0]*3] + [[0]*2 for _ in range(5)]
    digest = hashlib.sha256()
    for i, original in enumerate(dataset.meta["segments"]):
        if original["split"] != "train" or original["source"] == "human":
            windows = [original]
        else:
            windows = sorted(chosen[i], key=lambda w: w["selection"]["row"])
        for window in windows:
            meta["segments"].append(dict(window, start=meta["rows"]))
            first = original["start"] + (0 if window is original else window["selection"]["row"])
            for copy in range(2 if window["mirrored"] else 1):
                # In v1 each reflected block follows the complete original track.
                offset = (first + copy * original["rows"]) * ROW.size
                chunk = dataset.data[offset:offset + window["rows"]*ROW.size]
                stream.write(chunk)
                digest.update(chunk)
                meta["rows"] += window["rows"]
                meta["splits"][window["split"]] += window["rows"]
                if window["split"] == "train":
                    for row in ROW.iter_unpack(chunk):
                        valid = int(row[47])
                        if valid:
                            counts[int(row[49])] += 1
                        for head, labels in enumerate(classes):
                            if valid & (1 << head):
                                labels[int(row[36+head]) + (head < 2)] += 1
    if not meta["rows"]:
        raise ValueError("No usable decisions. Check window lengths, movement and action masks.")
    meta["sha256"] = digest.hexdigest()
    meta["trainContextCounts"] = counts
    meta["trainContextWeights"] = weights(counts)
    meta["trainActions"] = {name: {"counts": labels, "weights": weights(labels)}
                            for name, labels in zip(ACTIONS, classes)}
    return meta


def filter_dataset(prefix, out, keep=.25, seconds=4, keep_short_model=False):
    if not 0 < keep <= 1 or not isinstance(seconds, int) or seconds not in (3, 4, 5):
        raise ValueError("Expected 0 < keep <= 1 and 3, 4 or 5 seconds")
    paths = [Path(str(out)+suffix) for suffix in (".bin", ".meta.json", ".report.json")]
    if any(p.exists() for p in paths):
        raise FileExistsError("Output exists. Use a fresh --out prefix.")
    with Dataset(prefix) as dataset:
        m = dataset.meta
        if (m["actions"] != ACTIONS or m["observations"][:2] != ["velForward", "velRight"]
                or m["observations"][27] != "hasTarget" or not set(m["contexts"]).issubset(PRIORITY)):
            raise ValueError("Unexpected self-play columns")
        chosen, report = select(dataset, seconds, keep, keep_short_model)
        source = Path(str(prefix)+".meta.json")
        report.update(inputSha256=m["sha256"], inputMetaSha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                      inputRows=m["rows"], inputSplits=m["splits"])
        paths[0].parent.mkdir(parents=True, exist_ok=True)
        created = []
        try:
            with ExitStack() as stack:
                files = []
                for path in paths:
                    files.append(stack.enter_context(path.open("xb")))
                    created.append(path)
                meta = write_dataset(dataset, chosen, files[0])
                meta["selection"] = {k: v for k, v in report.items() if k != "groups"}
                report.update(sha256=meta["sha256"], rows=meta["rows"], splits=meta["splits"])
                for f, value in zip(files[1:], (meta, report)):
                    f.write((json.dumps(value, allow_nan=False, separators=(",", ":")) + "\n").encode())
        except BaseException:
            for path in created:
                path.unlink(missing_ok=True)
            raise
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prefix", help="Input v1 dataset prefix")
    parser.add_argument("--out", required=True, help="Fresh output prefix")
    parser.add_argument("--keep", type=float, default=.25, help="Fraction of eligible train windows (default 0.25)")
    parser.add_argument("--seconds", type=int, choices=(3, 4, 5), default=4)
    parser.add_argument("--keep-short-model", action="store_true",
                        help="Keep model bursts under three seconds with at least one trainable action")
    args = parser.parse_args()
    try:
        result = filter_dataset(args.prefix, args.out, args.keep, args.seconds, args.keep_short_model)
        print(json.dumps(dict(prefix=args.out, **{k: result[k] for k in ("rows", "splits", "eligible", "selected", "preservedShortModel")})))
    except (ValueError, KeyError, OSError, TypeError) as error:
        parser.error(str(error))
