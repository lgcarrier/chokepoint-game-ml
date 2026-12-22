"""Exercise the offline CLI against a temporary synthetic decision dataset."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from train_data import clip, row, write
from ml.training.metrics import Metrics
from ml.training.trainer import load_checkpoint, select_device, score, train


def read(path):
    return json.loads(path.read_text())


def command(*args):
    output = subprocess.run([sys.executable, "-B", "-m", "ml.training", *args], cwd=ROOT,
                            capture_output=True, text=True)
    if output.returncode:
        raise AssertionError(output.stderr)
    return json.loads(output.stdout)


class TrainerTests(unittest.TestCase):
    def test_device_selection(self):
        with patch("torch.backends.mps.is_available", return_value=False):
            self.assertEqual(select_device("auto").type, "cpu")
            with self.assertRaisesRegex(ValueError, "MPS is unavailable"):
                select_device("mps")
        with patch("torch.backends.mps.is_available", return_value=True):
            self.assertEqual(select_device("auto").type, "mps")
            self.assertEqual(select_device("cpu").type, "cpu")

    def test_metric_masks_and_positive_support(self):
        metrics = Metrics()
        labels = torch.zeros(4, 9)
        labels[:2, 5] = 1
        mask = torch.zeros_like(labels, dtype=torch.bool)
        mask[:3, 5] = True
        logits = torch.zeros(4, 31)
        logits[[0, 2, 3], 9] = 1
        metrics.update(logits[:1], labels[:1], mask[:1])
        metrics.update(logits[1:], labels[1:], mask[1:])
        report = metrics.report()
        head = report["heads"]["fire"]
        self.assertEqual(report["heads"]["jump"], {"valid": 0})
        self.assertEqual(head["positives"], 2)
        self.assertEqual(head["predicted"], 2)
        self.assertEqual(head["valid"], 3)
        self.assertEqual(head["f1"], .5)
        self.assertEqual(head["loss"], report["loss"])

    def test_held_out_isolation(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp)

            def simulated(split, seed):
                seg, rows = clip([row(.2), row(.4)], split=split)
                seg.update(simulationHz=60, map="pilot", mode="defusal", variant="defusal", seed=seed)
                return seg, rows

            train_set = write(folder / "train", simulated("train", 713))
            collision = write(folder / "validation", simulated("validation", 713))
            options = SimpleNamespace(out=folder / "model", seed=73, fine_tune=None,
                                      source="bots", lr=None, mirror=True, batch_size=8,
                                      epochs=1, patience=0, prefixes=[train_set, collision])
            cpu = torch.device("cpu")
            with self.assertRaisesRegex(ValueError, "held-out scenario"):
                train(options, cpu)
            self.assertFalse(options.out.exists())

            validation = write(folder / "valid", simulated("validation", 714))
            options.prefixes = [train_set, validation]
            train(options, cpu)
            evaluation = SimpleNamespace(checkpoint=options.out / "best.pt", source=None, split="test",
                                         batch_size=8, out=None, prefixes=[train_set])
            with self.assertRaisesRegex(ValueError, "No eligible"):
                score(evaluation, cpu)
            for seed in [713, 714]:
                evaluation.prefixes = [write(folder / f"overlap{seed}", simulated("test", seed))]
                with self.assertRaisesRegex(ValueError, "held-out scenario"):
                    score(evaluation, cpu)

    def test_training_evaluation_and_fine_tuning(self):
        with TemporaryDirectory() as temp:
            run = Path(temp)
            observations = [row(i / 16, context=i % 2) for i in range(16)]
            prefix = write(run / "sample", clip(observations), clip(observations, actor="OPS-2"),
                           clip(observations, source="model", actor="MRC-1"),
                           clip(observations, split="validation"), clip(observations, split="test"))
            meta = read(prefix.with_suffix(".meta.json"))
            out = run / "train"
            result = command("train", prefix, "--out", out, "--device", "cpu",
                             "--epochs", "3", "--batch-size", "256")
            self.assertEqual(result["trainRows"], 2 * meta["splits"]["train"])
            self.assertEqual(result["validationRows"], meta["splits"]["validation"])
            report = read(out / "report.json")
            self.assertEqual(result["bestValidationLoss"], min(r["validationLoss"] for r in report["history"]))
            best = out / "best.pt"
            model, checkpoint = load_checkpoint(best)
            self.assertEqual(checkpoint["epoch"], result["bestEpoch"])
            self.assertEqual(len(checkpoint["trainMatches"]), 1)
            self.assertEqual(load_checkpoint(out / "last.pt")[1]["epoch"], 3)
            self.assertLess(best.stat().st_size, 500_000)

            scored = command("evaluate", prefix, "--checkpoint", best, "--device", "cpu")
            self.assertAlmostEqual(scored["metrics"]["loss"], result["bestValidationLoss"], places=5)
            test = command("evaluate", prefix, "--checkpoint", best, "--device", "cpu", "--split", "test")
            self.assertEqual(test["data"]["rows"], meta["splits"]["test"])
            self.assertEqual(test["data"]["mirroredRows"], 0)
            self.assertFalse(set(checkpoint["trainMatches"]).intersection(test["data"]["matches"]))

            # Give just one training clip a synthetic human source to verify
            # source selection on mixed data without needing personal recordings.
            synthetic = run / "synthetic"
            segment = next(s for s in meta["segments"] if s["split"] == "train")
            segment.update(source="human", actor="human")
            synthetic.with_suffix(".bin").write_bytes(prefix.with_suffix(".bin").read_bytes())
            synthetic.with_suffix(".meta.json").write_text(json.dumps(meta))
            tuned = run / "tuned"
            result = command("train", synthetic, "--out", tuned, "--device", "cpu", "--epochs", "1",
                             "--fine-tune", best, "--no-mirror")
            self.assertEqual(result["trainRows"], segment["rows"])
            self.assertEqual(result["selection"], "last_epoch")
            self.assertIsNone(result["bestValidationLoss"])
            self.assertLess(read(tuned / "config.json")["lr"], read(out / "config.json")["lr"])
            new_model, child = load_checkpoint(tuned / "best.pt")
            self.assertEqual(child["source"], "human")
            self.assertEqual(child["parent"]["sha256"], hashlib.sha256(best.read_bytes()).hexdigest())
            self.assertTrue(any(not torch.equal(a, b) for a, b in zip(model.parameters(), new_model.parameters())))

            # Exercise the specialization contract with a synthetic flag on
            # the mixed data. Only scripted seats may be used in this mode.
            meta["postPlant"] = True
            synthetic.with_suffix(".meta.json").write_text(json.dumps(meta))
            specialist = run / "specialist"
            options = ["--post-plant", best, "--out", specialist, "--device", "cpu", "--epochs", "1"]
            with self.assertRaisesRegex(AssertionError, "every prefix"):
                command("train", synthetic, prefix, *options)
            with self.assertRaisesRegex(AssertionError, "native demonstrations only"):
                command("train", synthetic, *options, "--source", "bots")
            with self.assertRaisesRegex(AssertionError, "not allowed"):
                command("train", synthetic, *options, "--fine-tune", best)
            result = command("train", synthetic, *options)
            native_rows = sum(s["rows"] for s in meta["segments"]
                              if s["split"] == "train" and s["source"] == "native")
            self.assertEqual(result["trainRows"], 2 * native_rows)
            config = read(specialist / "config.json")
            self.assertEqual(config["lr"], 3e-4)
            self.assertTrue(config["postPlant"])
            _, adjusted = load_checkpoint(specialist / "best.pt")
            self.assertTrue(adjusted["postPlant"])
            self.assertEqual(adjusted["source"], "native")
            self.assertEqual(adjusted["parent"], child["parent"])
            self.assertTrue(set(checkpoint["trainMatches"]).issubset(adjusted["trainMatches"]))

            checkpoint["spec"]["input_dim"] = 144
            torch.save(checkpoint, run / "bad.pt")
            with self.assertRaisesRegex(ValueError, "Incompatible"):
                load_checkpoint(run / "bad.pt")


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
