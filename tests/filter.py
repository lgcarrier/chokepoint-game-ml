"""Exercise self-play selection on original, mirrored, human and held-out tracks."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ml.dataset.dataset import Dataset, ROW, SPLITS
from ml.selfplay.filter import ACTIONS, filter_dataset

FIELDS = """velForward velRight velUp isGrounded isCrouching hpRatio ammoRatio recoilPitch
ads reloading canFire isPistol isRifle isSniper navSin navCos navDist navDeltaY
clearance0 clearance1 clearance2 clearance3 clearance4 clearance5 clearance6 clearance7 clearance8
hasTarget targetDeltaYaw targetDeltaPitch targetDist targetVelRight targetVelForward
timeSinceLastSeen dangerSin dangerCos""".split()
CONTEXTS = ["travel", "combat", "peek", "retreat", "handling", "objective"]


def row(moving=True, valid=511, visible=True, dt=1/16, right=1):
    obs = [0.] * len(FIELDS)
    obs[0], obs[27] = .4 if moving else 0, int(visible)
    return obs + [1, right, 0, 0, 0, 0, 0, .01, 0, 262143, 262143, valid, dt, int(visible)]


def track(rows, events=(), source="native", split="train", mirrored=False, level="a", groups=None):
    match = {"train": "round-demo-1", "validation": "round-demo-0", "test": "round-demo-13"}[split]
    meta = dict(matchId=match, round=1, seed=713, build="qa", mode="defusal", map=level, bots="tactical",
                split=split, source=source, team="OPS", complete=True, mirrored=mirrored, t=10,
                rows=len(rows), duration=sum(r[48] for r in rows), metrics={"fire": 0},
                weaponGroups=groups or [{"row": 0, "category": "Rifle"}],
                events=[dict(e, t=10+e["row"]/16) for e in events])
    return meta, rows


def write(prefix, tracks):
    data = bytearray()
    splits = dict.fromkeys(SPLITS, 0)
    for i, (seg, rows) in enumerate(tracks):
        seg.update(start=len(data)//ROW.size, actor="human" if seg["source"] == "human" else f"OPS-{i}")
        for mirror in range(2 if seg["mirrored"] else 1):
            for r in rows:
                x = r[:]
                if mirror:
                    x[37] *= -1
                    x[43] *= -1
                data.extend(ROW.pack(*x))
            splits[seg["split"]] += len(rows)
    meta = dict(format="chokepoint.dataset", version=1, hz=16, history=4, dtype="float32-le",
                actions=ACTIONS, observations=FIELDS, contexts=CONTEXTS,
                columns=FIELDS + ACTIONS + ["obsMaskLo", "obsMaskHi", "actionMask", "dt", "context"],
                trainContextWeights=[1]*len(CONTEXTS), splits=splits, segments=[s for s, _ in tracks],
                rows=sum(splits.values()), sha256=hashlib.sha256(data).hexdigest())
    prefix.with_suffix(".meta.json").write_text(json.dumps(meta))
    prefix.with_suffix(".bin").write_bytes(data)
    return data


class FilterTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.src, self.dst = (Path(temp.name)/name for name in ("original", "filtered"))

    def test_selection_clipping_mirroring_weights_and_holdouts(self):
        rows = [row()] * 8 + [row(moving=False)]*64 + [row(valid=0)]*64 + [row()]*192
        events = [{"type": "damageDealt", "row": 156, "amount": 10},
                  {"type": "fire", "row": 200}, {"type": "kill", "row": 208},
                  {"type": "damageDealt", "row": 208, "amount": 110},
                  {"type": "fire", "row": 264}, {"type": "death", "row": 327}]
        groups = [dict(row=0, category="Rifle"), dict(row=196, category="Pistol"),
                  dict(row=245, category="Rifle")]
        tracks = [track(rows, events, mirrored=True, groups=groups),
                  track([row(visible=False, right=0)]*6, source="human"),
                  track([row()]*64, [{"type": "kill", "row": 2}], split="validation"),
                  track([row(moving=False)]*64, source="model", split="test")]
        original = write(self.src, tracks)
        summary = json.loads(subprocess.check_output(
            [sys.executable, "-B", str(ROOT/"ml/selfplay/filter.py"), str(self.src), "--out", str(self.dst)]))
        self.assertEqual((summary["eligible"], summary["selected"]), (3, 1))
        report = json.loads(self.dst.with_suffix(".report.json").read_text())
        self.assertEqual(report["rejected"], {"short": 1, "idle": 1, "masked": 1, "rank": 2})
        self.assertEqual(report["passthroughSegments"], dict.fromkeys(SPLITS, 1))
        self.assertEqual(report["inputSha256"], hashlib.sha256(original).hexdigest())
        with Dataset(self.dst) as data:
            m = data.meta
            self.assertEqual(m["splits"], {"train": 134, "validation": 64, "test": 64})
            seg = m["segments"][0]
            self.assertEqual(seg["selection"]["row"], 200)
            self.assertEqual((seg["t"], seg["duration"], seg["rows"]), (22.5, 4., 64))
            self.assertEqual(seg["weaponGroups"], [dict(row=0, category="Pistol"), dict(row=45, category="Rifle")])
            self.assertEqual([(e["row"], e["t"]) for e in seg["events"]], [(0, 22.5), (8, 23), (8, 23)])
            self.assertEqual(seg["metrics"], dict(kill=1, death=0, damageDealt=110, damageTaken=0, fire=1))
            for a, b in [(0, 200), (64, 200+len(rows))]:
                self.assertEqual(data.data[a*200:(a+64)*200], original[b*200:(b+64)*200])
            self.assertEqual(data.data[128*200:], original[2*len(rows)*200:])
            for output, (raw, _) in zip(m["segments"][1:], tracks[1:]):
                self.assertEqual(output, dict(raw, start=output["start"]))
            self.assertEqual(m["trainActions"]["right"]["counts"], [64, 6, 64])
            self.assertEqual(m["trainContextCounts"], [6, 128, 0, 0, 0, 0])
            samples = list(data.samples())
            self.assertAlmostEqual(sum(s["weight"] for s in samples[:134]), 134)
            for index in (0, 64, 128, 134, 198):
                self.assertEqual(samples[index]["history_mask"], (0, 0, 0, 1))
        other = self.dst.parent/"second"
        filter_dataset(self.src, other)
        for suffix in (".bin", ".meta.json", ".report.json"):
            self.assertEqual(self.dst.with_suffix(suffix).read_bytes(), other.with_suffix(suffix).read_bytes())

    def test_diversity_and_policy_provenance(self):
        # A high-scoring map cannot win every spot. Keep the rare map,
        # different weapon, model recovery and objective when budget allows.
        tracks = [track([row()]*1024, [dict(type="kill", row=i*64+40) for i in range(16)]),
                  track([row()]*64, level="b"),
                  track([row()]*64, groups=[dict(row=0, category="Pistol")]),
                  track([row()]*64, [dict(type="damageTaken", row=30, amount=25)], source="model"),
                  track([row()]*64, [dict(type="defused", row=63, own=True)])]
        policy = dict(generation=1, policy="candidate", opponent="baseline", exploration=.04, botProfile="mixed")
        tracks[3][0].update(policy)
        write(self.src, tracks)
        report = filter_dataset(self.src, self.dst)
        self.assertEqual((report["eligible"], report["selected"]), (20, 5))
        self.assertEqual([g["selected"] for g in report["groups"]], [1]*5)
        with Dataset(self.dst) as data:
            segs = data.meta["segments"]
            self.assertEqual(Counter(s["selection"]["context"] for s in segs),
                             {"combat": 3, "recovery": 1, "objective": 1})
            for key, value in policy.items():
                self.assertEqual(segs[3][key], value)

    def test_interventions_and_package_metadata(self):
        # Two different packages may share a user-chosen mod ID.
        tags = dict(variant="defusal", mapName="Example", mapVersion="1.2.3",
                    mapHash="a"*64, model="b"*64, postPlantModel="b"*64,
                    simulationHz=60, policy="b"*64, opponent="scripted", generation=0)
        tracks = [track([row()]*64, level="mod-example") for _ in range(2)]
        tracks += [track([row(visible=False, moving=False)]*3, source="model", level="mod-example"),
                   track([row(valid=0)]*8, source="model"), track([row()]*8)]
        for segment, _ in tracks[:3]:
            segment.update(tags)
        tracks[1][0]["mapHash"] = "c"*64
        write(self.src, tracks)
        normal = filter_dataset(self.src, self.dst, keep=1)
        self.assertEqual(normal["preservedShortModel"], 0)
        self.assertEqual(len(normal["groups"]), 2)
        self.assertEqual(normal["rows"], 128)
        out = self.dst.parent/"interventions"
        report = filter_dataset(self.src, out, keep=1, keep_short_model=True)
        self.assertEqual(report["preservedShortModel"], 1)
        self.assertEqual(report["rejected"]["short"], 2)
        with Dataset(out) as data:
            self.assertEqual(len(list(data.samples())), 131)
            last = data.meta["segments"][-1]
            self.assertEqual(last["selection"]["context"], "short-model")
            self.assertEqual(last["rows"], 3)
            for key, value in tags.items():
                self.assertEqual(last[key], value)

    def test_tail_timing_and_no_overlap(self):
        write(self.src, [track([row()]*96+[row(dt=.032)], [dict(type="death", row=96)])])
        for seconds in (3, 4, 5):
            out = self.dst.parent / str(seconds)
            filter_dataset(self.src, out, seconds=seconds, keep=1)
            with Dataset(out) as data:
                segments = data.meta["segments"]
                samples = list(data.samples())
                self.assertTrue(all(3 <= s["duration"] <= 5 for s in segments))
                self.assertEqual(len(set(s["t"] for s in samples)), len(samples))
                self.assertEqual(segments[-1]["metrics"]["death"], 1)
                self.assertEqual(segments[-1]["events"][0]["row"], segments[-1]["rows"]-1)
                self.assertEqual(len(samples), {3: 97, 4: 64, 5: 80}[seconds])

    def test_held_out_only_and_invalid_training_labels(self):
        original = write(self.src, [track([row(moving=False)]*3, split="test")])
        report = filter_dataset(self.src, self.dst)
        self.assertEqual((report["eligible"], report["selected"]), (0, 0))
        with Dataset(self.dst) as data:
            self.assertEqual(data.data[:], original)
            self.assertFalse(any(data.meta["trainContextWeights"]))
        for event, reason in [(dict(type="kill", row=64), "Event outside"),
                              (dict(type="damageTaken", row=63, amount=-1), "Invalid damage")]:
            write(self.src, [track([row()]*64, [event])])
            with self.assertRaisesRegex(ValueError, reason):
                filter_dataset(self.src, self.dst.parent/"bad-label")

    def test_reject_empty_corrupt_or_existing_outputs(self):
        write(self.src, [track([row(moving=False)]*64)])
        with self.assertRaisesRegex(ValueError, "No usable"):
            filter_dataset(self.src, self.dst)
        self.assertFalse(list(self.dst.parent.glob("filtered.*")))
        with self.assertRaises(ValueError):
            filter_dataset(self.src, self.dst, keep=0)
        with self.assertRaises(FileExistsError):
            filter_dataset(self.src, self.src)
        report = self.dst.with_suffix(".report.json")
        report.write_text("preserve")
        with self.assertRaises(FileExistsError):
            filter_dataset(self.src, self.dst)
        self.assertEqual(report.read_text(), "preserve")
        with self.src.with_suffix(".bin").open("r+b") as f:
            f.write(b"bad")
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            filter_dataset(self.src, self.dst.parent/"other")


if __name__ == "__main__":
    unittest.main()
