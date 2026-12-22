"""Verify optional row priorities independently of saved experiments."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from train_cli import command
from train_data import clip, row, write
from ml.training.data import load_data


class PriorityTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.selected = write(self.folder/"selected",
                              clip([row(.1), row(.2), row(.3, 0)], source="model"),
                              clip([row(.4), row(.5)], actor="OPS-2", source="model"))
        self.held = write(self.folder/"held", clip([row(.1)], split="validation", source="model"),
                          clip([row(.2)], split="test", source="model"))
        self.raw = bytes([5, 8, 4, 4, 8])
        self.stats = dict(rows=5, unmasked=4, selected=2, priorityRows=dict(retake=2, hold=1),
                          sha256=hashlib.sha256(self.selected.with_suffix(".bin").read_bytes()).hexdigest(),
                          prioritySha256=hashlib.sha256(self.raw).hexdigest())
        self.path = self.folder/"selection.json"
        self.path.write_text(json.dumps(self.stats))
        (self.folder/"priority.u8").write_bytes(self.raw)

    def test_weights_follow_clip_boundaries(self):
        data = load_data([self.selected, self.held], "train", "model", priority_dir=self.folder)
        np.testing.assert_array_equal(data.weights, [1.25, 2, 0, 1.25, 2, 0, 1, 2, 1, 2])
        self.assertEqual(data.summary["selectionWeights"]["boostedIncludingMirrors"], 6)
        run = self.folder / "run"
        command("train", self.selected, self.held, "--source", "model", "--epochs", "1",
                "--priority-dir", self.folder, "--device", "cpu", "--out", run)
        summary = json.loads((run/"data.json").read_text())
        self.assertEqual(summary["train"]["selectionWeights"], data.summary["selectionWeights"])
        self.assertNotIn("selectionWeights", summary["validation"])
        test = command("evaluate", self.held, "--checkpoint", run/"best.pt", "--device", "cpu", "--split", "test")
        self.assertNotIn("selectionWeights", test["data"])

    def test_priority_input_alignment(self):
        for updates in [dict(rows=6), dict(selected=1), dict(unmasked=5),
                        dict(sha256="0"*64), dict(prioritySha256="0"*64)]:
            with self.subTest(updates=updates), self.assertRaisesRegex(ValueError, "Priority"):
                self.path.write_text(json.dumps(dict(self.stats, **updates)))
                load_data(self.selected, "train", "model", priority_dir=self.folder)

    def test_reject_wrong_selection(self):
        other = write(self.folder/"other", clip([row(.4)], source="model", actor="MRC-1"))
        for prefixes, split, mirror in [
            ([self.selected], "train", False), ([self.held, self.selected], "train", True),
            ([self.selected, other], "train", True), ([self.selected, self.selected], "train", True),
            ([self.selected, self.held], "validation", True), ([self.selected, self.held], "test", True)
        ]:
            with self.subTest(prefixes=prefixes, split=split), self.assertRaises(ValueError):
                load_data(prefixes, split, "model", mirror, priority_dir=self.folder)


if __name__ == "__main__":
    unittest.main()
