"""Test the browser weight layout and reference vectors without private run files."""
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ml.training.export import FORMAT, export
from ml.training.model import Policy, SPEC, decode
from ml.training.trainer import save_checkpoint


class ExportTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.checkpoint = self.folder / "best.pt"
        self.out = self.folder / "policy"
        self.fixture = self.folder / "fixture.json"
        torch.manual_seed(713)
        self.model = Policy()
        save_checkpoint(self.checkpoint, self.model, source="bots", epoch=3,
                        parent={"checkpoint": "/private/local/path"}, trainMatches=["private-match"])

    def test_layout_and_provenance(self):
        meta = export(self.checkpoint, self.out, self.fixture)
        self.assertEqual(meta["format"], FORMAT)
        self.assertEqual(meta["spec"], SPEC)
        self.assertEqual(meta["epoch"], 3)
        self.assertEqual(meta["source"], "bots")
        self.assertEqual(meta["checkpointSha256"], hashlib.sha256(self.checkpoint.read_bytes()).hexdigest())
        manifest = self.out.with_suffix(".json").read_text()
        self.assertNotIn("private", manifest)
        self.assertEqual(meta, json.loads(manifest))
        raw = self.out.with_suffix(".bin").read_bytes()
        self.assertEqual(len(raw), meta["bytes"])
        self.assertEqual(meta["sha256"], hashlib.sha256(raw).hexdigest())
        flat = np.frombuffer(raw, dtype="<f4")
        offset = 0
        self.assertEqual(len(meta["layers"]), 4)
        for layer, info in zip(list(self.model)[::2], meta["layers"]):
            n = layer.weight.numel()
            self.assertEqual(info, dict(input=layer.in_features, output=layer.out_features,
                                        weights=offset, bias=offset+n))
            np.testing.assert_array_equal(flat[offset:offset+n], layer.weight.detach().numpy().ravel())
            offset += n
            np.testing.assert_array_equal(flat[offset:offset+layer.out_features], layer.bias.detach().numpy())
            offset += layer.out_features
        self.assertEqual(offset, len(flat))

    def test_exported_policy_matches_pytorch(self):
        meta = export(self.checkpoint, self.out, self.fixture)
        data = self.out.with_suffix(".bin").read_bytes()
        vectors = json.loads(self.fixture.read_text())
        self.assertEqual(meta["spec"], SPEC)
        self.assertEqual(len(data), meta["bytes"])
        self.assertEqual(hashlib.sha256(data).hexdigest(), vectors["sha256"])
        self.assertEqual(meta["sha256"], vectors["sha256"])
        weights = torch.from_numpy(np.frombuffer(data, dtype="<f4").copy())
        self.assertLess(len(data), 500_000)
        with torch.no_grad():
            reloaded = Policy()
            torch.nn.utils.vector_to_parameters(weights, reloaded.parameters())
            rows = vectors["rows"]
            self.assertEqual(len(rows), 9)
            logits = reloaded(torch.tensor([r["input"] for r in rows]))
            torch.testing.assert_close(logits, torch.tensor([r["logits"] for r in rows]),
                                       rtol=2e-5, atol=2e-5)
            torch.testing.assert_close(decode(logits), torch.tensor([r["actions"] for r in rows]))

    def test_replacement_is_explicit(self):
        self.fixture.write_text("existing")
        with self.assertRaises(FileExistsError):
            export(self.checkpoint, self.out, self.fixture)
        self.assertEqual(self.fixture.read_text(), "existing")
        self.assertFalse(self.out.with_suffix(".bin").exists())
        result = export(self.checkpoint, self.out, self.fixture, force=True)
        vectors = self.fixture.read_bytes()
        self.assertEqual(result, export(self.checkpoint, self.out, self.fixture, force=True))
        self.assertEqual(vectors, self.fixture.read_bytes())
        with self.assertRaises(ValueError):
            export(self.checkpoint, self.out, self.checkpoint, force=True)

    def test_incompatible_and_invalid_checkpoints(self):
        for kind in ("epoch", "spec", "nonfinite", "dtype"):
            with self.subTest(kind=kind):
                ckpt = torch.load(self.checkpoint, map_location="cpu", weights_only=True)
                if kind == "epoch":
                    ckpt["epoch"] = 0
                elif kind == "spec":
                    ckpt["spec"]["pitch_bins"][0] = 0.
                elif kind == "nonfinite":
                    ckpt["state"]["0.bias"][0] = float("nan")
                else:
                    ckpt["state"]["0.weight"] = ckpt["state"]["0.weight"].half()
                bad = self.folder / "bad.pt"
                torch.save(ckpt, bad)
                with self.assertRaises(ValueError):
                    export(bad, self.out)
                self.assertFalse(self.out.with_suffix(".bin").exists())


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
