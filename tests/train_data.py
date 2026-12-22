"""Decision dataset input parity, split isolation and clip selection tests."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ml.dataset.dataset import ROW, SPLITS
from ml.training.data import ACTIONS, CONTEXTS, OBSERVATIONS, SCALES, load_data


def row(value, valid=511, context=0):
    obs = [value] + [i / 64 for i in range(1, 36)]
    # The third clearance reading is unavailable, even though it has a value.
    return obs + [1, -1, 0, 0, 1, 0, 0, .02, -.03, 262143, 262143 - 4, valid, 1/16, context]


def clip(rows, start=0., actor="OPS-1", source="native", split="train", round=1, reflection=None):
    # These identifiers map to train, validation, and test respectively.
    label = {"train": 1, "validation": 0, "test": 13}[split]
    segment = dict(rows=len(rows), t=start, duration=len(rows)/16, actor=actor, round=round,
                   matchId=f"round-demo-{label}", source=source,
                   split=split, mirrored=reflection is not None)
    return segment, rows + (reflection or [])


def write(prefix, *clips, **overrides):
    segments, records = [], []
    counts = dict.fromkeys(SPLITS, 0)
    for seg, rows in clips:
        segments.append(dict(seg, start=len(records)))
        counts[seg["split"]] += len(rows)
        records.extend(ROW.pack(*r) for r in rows)
    data = b"".join(records)
    suffix = ("obsMaskLo", "obsMaskHi", "actionMask", "dt", "context")
    meta = dict(format="chokepoint.dataset", version=1, history=4, hz=16, dtype="float32-le",
                observations=OBSERVATIONS, scales=SCALES, actions=ACTIONS, contexts=CONTEXTS,
                columns=OBSERVATIONS + ACTIONS + suffix, trainContextWeights=[99] * len(CONTEXTS),
                sha256=hashlib.sha256(data).hexdigest(), rows=len(records), splits=counts,
                segments=segments)
    prefix.with_suffix(".bin").write_bytes(data)
    prefix.with_suffix(".meta.json").write_text(json.dumps(dict(meta, **overrides)))
    return prefix

class TrainingData(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)

    def write(self, name, *clips, **overrides):
        return write(self.folder / name, *clips, **overrides)

    def test_stacking_uses_only_observations_and_availability(self):
        prefix = self.write("x", clip([row(.1), row(.2, 0), row(.3), row(.4), row(.5)]),
                            clip([row(.9, 5)], start=5/16))
        data = load_data(prefix, "train", "native", mirror=False)
        x = data.inputs([4, 5, 0, 2])
        self.assertEqual(x.shape, (4, 288))
        self.assertEqual(x.dtype, np.float32)
        np.testing.assert_allclose(x[:, :144:36], [[.2, .3, .4, .5], [0, 0, 0, .9],
                                                  [0, 0, 0, .1], [0, .1, .2, .3]])
        np.testing.assert_array_equal(x[:, 144::36], [[1]*4, [0, 0, 0, 1], [0, 0, 0, 1], [0, 1, 1, 1]])
        self.assertFalse(x[:, 20::36].any())
        np.testing.assert_array_equal(data.weights, [1, 0, 1, 1, 1, 1])
        np.testing.assert_array_equal(data.valid[5], [1, 0, 1, 0, 0, 0, 0, 0, 0])
        with self.assertRaises(IndexError):
            data.inputs([-1])

    def test_mirror_matches_browser_and_resets_history(self):
        rows = [row(.2), row(.3)]
        js = """
            const encoder=require('./ml/dataset/observations.cjs');
            const reflection=JSON.parse(process.argv[1]).map(row=>{
              const bits=Array.from({length:36},(_,i)=>(row[45+Math.floor(i/18)]>>(i%18))&1);
              const mask=encoder.mirrorMask(bits);
              const hi=mask.slice(18).reduce((v,k,i)=>v|(k<<i),0);
              row[37]*=-1; row[43]*=-1; row[46]=hi;
              return [...encoder.mirror(row.slice(0,36)),...row.slice(36)];
            });
            console.log(JSON.stringify({fields:encoder.fields,scales:encoder.scales,reflection}));
        """
        expected = json.loads(subprocess.check_output(["node", "-e", js, json.dumps(rows)], cwd=ROOT))
        self.assertEqual(tuple(expected["fields"]), OBSERVATIONS)
        self.assertEqual(expected["scales"], SCALES)
        raw = self.write("plain", clip(rows))
        both = self.write("mirrored", clip(rows, reflection=expected["reflection"]))
        synthetic = load_data(raw, "train", ["native"])
        stored = load_data(both, "train", ["native"])
        self.assertEqual(len(stored), 4)
        self.assertEqual(len(load_data(both, "train", ["native"], mirror=False)), 2)
        np.testing.assert_array_equal(synthetic.inputs(range(4)), stored.inputs(range(4)))
        np.testing.assert_array_equal(synthetic.actions, stored.actions)
        self.assertFalse(stored.inputs([2])[0, :108].any())

    def test_whole_clip_deduplication_and_context_weights(self):
        a = self.write("a", clip([row(.1)] * 4, start=2/16))
        b = self.write("b", clip([row(.2)] * 3, start=5/16),   # partial overlap
                       clip([row(.3)] * 4, start=2/16),       # exact repeat
                       clip([row(.4)] * 2),                   # earlier adjacent
                       clip([row(.5)] * 2, start=6/16),       # later adjacent
                       clip([row(.6, context=1)], start=2/16, actor="OPS-2"),
                       clip([row(.7, context=1)], start=2/16, round=2))
        data = load_data([a, b], "train", ["native"], mirror=False)
        self.assertEqual(data.summary["skippedSegments"], 2)
        self.assertEqual(data.summary["skippedRows"], 7)
        self.assertEqual(len(data), 10)
        np.testing.assert_allclose(data.inputs(range(10))[:, 108], [.1]*4 + [.4]*2 + [.5]*2 + [.6, .7])
        self.assertAlmostEqual(float(data.weights.mean()), 1., places=6)
        self.assertAlmostEqual(float(data.weights[-1]/data.weights[0]), 2.)
        json.dumps(data.summary)

    def test_source_and_split_isolation(self):
        path = self.write("mixed", clip([row(.2)], actor="human", source="human"),
                          clip([row(.3), row(.4, context=1), row(.5)], split="validation"),
                          clip([row(float("nan"))], source="model", split="test"))
        train = load_data(path, "train", ["human"])
        self.assertEqual(train.summary["sources"], {"human": 2})
        valid = load_data(path, "validation", ["native"])
        np.testing.assert_array_equal(valid.weights, [1, 1, 1])
        self.assertEqual(valid.summary["mirroredRows"], 0)
        empty = load_data(path, "train", ["model"])
        self.assertEqual(empty.inputs([]).shape, (0, 288))
        with self.assertRaisesRegex(ValueError, "Invalid decision"):
            load_data(path, "test", ["model"])

    def test_distinct_versions_of_a_community_map(self):
        packages = []
        for label, actor in [("a", "OPS-1"), ("b", "OPS-2")]:
            seg, rows = clip([row(.25), row(.5)], actor=actor)
            seg.update(map="mod-demo", mapHash=label * 64, variant="defusal", mode="defusal")
            packages.append((seg, rows))
        data = load_data(self.write("packages", *packages), "train", "native")
        self.assertEqual([m["mapHash"] for m in data.summary["maps"]], ["a"*64, "b"*64])
        self.assertEqual([m["rows"] for m in data.summary["maps"]], [4, 4])

    def test_incompatible_manifest_or_corruption(self):
        wrong = self.write("wrong", clip([row(.1)]), scales=dict(SCALES, clearanceMetres=25))
        with self.assertRaisesRegex(ValueError, "Incompatible"):
            load_data(wrong, "train", ["native"])
        bad = self.write("bad", clip([row(.1)]))
        bad.with_suffix(".bin").write_bytes(ROW.pack(*row(.2)))
        with self.assertRaisesRegex(ValueError, "digest"):
            load_data(bad, "train", ["native"])


if __name__ == "__main__":
    unittest.main()
