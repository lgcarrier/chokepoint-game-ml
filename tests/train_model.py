"""Check the PyTorch policy contract, action bins and masked training gradients."""
import json
import math
from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ml.training.model import SPEC, Policy, class_weights, decode, encode, head_losses, loss


class PolicyTests(unittest.TestCase):
    def test_contract_and_size(self):
        self.assertEqual(json.loads(json.dumps(SPEC)), SPEC)
        self.assertEqual(SPEC["input_dim"], 2 * SPEC["history"] * len(SPEC["observations"]))
        self.assertEqual(SPEC["actions"], [head["name"] for head in SPEC["heads"]])
        self.assertEqual([head["offset"] for head in SPEC["heads"]], [0, 3, 6, 7, 8, 9, 10, 11, 22])
        model = Policy()
        self.assertEqual(model(torch.zeros(9, 288)).shape, (9, 31))
        self.assertLess(sum(p.numel() * p.element_size() for p in model.parameters()), 500_000)

    def test_greedy_roundtrip(self):
        # Exercise every class, including negative, positive and zero turns.
        rows = torch.arange(11)
        actions = torch.zeros(11, 9)
        actions[:, 0], actions[:, 1] = rows % 3 - 1, 1 - rows % 3
        actions[:, 2:7] = (rows[:, None] + torch.arange(5)) % 2
        actions[:, 7] = torch.tensor(SPEC["yaw_bins"])
        actions[:, 8] = torch.tensor(SPEC["pitch_bins"])[rows % 9]
        labels = encode(actions)
        self.assertEqual(labels.dtype, torch.long)
        torch.testing.assert_close(labels[:, 7], rows)
        torch.testing.assert_close(labels[:, 8], rows % 9)
        logits = torch.full((11, 31), -20.)
        for i, head in enumerate(SPEC["heads"]):
            if head["width"] == 1:
                logits[:, head["offset"]] = 20 * (2 * labels[:, i] - 1)
            else:
                logits[rows, head["offset"] + labels[:, i]] = 20.
        torch.testing.assert_close(decode(logits), actions)
        self.assertLess(head_losses(logits, labels).max().item(), 1e-6)

    def test_symmetric_turn_boundaries_and_clipping(self):
        self.assertEqual(SPEC["yaw_bins"][-1], 3.9 / 16)
        self.assertEqual(SPEC["pitch_bins"][-1], 2.5 / 16)
        actions = torch.zeros(5, 9)
        actions[:, 7:] = torch.tensor([[0., 0.], [.005, .002], [.006, .003],
                                       [.08, .02], [math.pi, math.pi]])
        labels = encode(actions)[:, 7:]
        self.assertEqual(labels.tolist(), [[5, 4], [5, 4], [6, 5], [8, 6], [10, 8]])
        self.assertTrue(torch.all(labels + encode(-actions)[:, 7:] == torch.tensor([10, 8])))

    def test_weights_and_head_normalization(self):
        labels = encode(torch.zeros(5, 9))
        labels[0, 5] = 1
        valid = torch.zeros_like(labels, dtype=torch.bool)
        valid[:, 5] = True  # fire
        valid[1, 7] = True  # yaw
        classes = class_weights(labels, valid)
        self.assertEqual(classes.shape, (36,))
        self.assertEqual(classes.count_nonzero(), 3)
        torch.testing.assert_close(classes[12:14], torch.tensor([5 / 6, 5 / 3]))
        logits = torch.zeros(5, 31, requires_grad=True)
        with torch.no_grad():
            logits[0, 9] = -3
        weight = torch.tensor([2., 1., 1., 1., 1.])
        score = loss(logits, labels, valid, weight, classes)
        fire = (math.log1p(math.exp(3)) + math.log(2)) / 2
        self.assertAlmostEqual(score.item(), (fire + math.log(11)) / 2, places=6)
        score.backward()
        self.assertEqual(logits.grad.count_nonzero(), 5 + 11)
        self.assertEqual(logits.grad[0, 11:22].count_nonzero(), 0)
        self.assertAlmostEqual(logits.grad[1, 9].item(), .5 / 16)
        self.assertLess(logits.grad[0, 9], 0)
        self.assertLess(logits.grad[1, 16], 0)

    def test_zero_mask_or_weight(self):
        labels = encode(torch.zeros(2, 9))
        valid = torch.ones_like(labels, dtype=torch.bool)
        valid[0] = False
        logits = torch.zeros(2, 31, requires_grad=True)
        score = loss(logits, labels, valid, torch.tensor([1., 0.]))
        self.assertEqual(score.item(), 0)
        score.backward()
        self.assertEqual(logits.grad.count_nonzero(), 0)

    @unittest.skipUnless(torch.backends.mps.is_available(), "Apple MPS unavailable")
    def test_mps_loss_and_backward(self):
        torch.manual_seed(17)
        logits = torch.randn(37, 31)
        labels = encode(decode(logits))
        valid = torch.rand(37, 9) > .25
        weights = torch.rand(37)
        classes = class_weights(labels, valid)

        def result(device):
            values = logits.to(device).requires_grad_()
            score = loss(values, labels.to(device), valid.to(device), weights.to(device), classes.to(device))
            score.backward()
            return score.detach().cpu(), values.grad.cpu()

        torch.testing.assert_close(result("mps"), result("cpu"), rtol=2e-4, atol=2e-6)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
