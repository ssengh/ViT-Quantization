import unittest
from collections import Counter

import numpy as np
import torch

from src.experiment import ExperimentSuite
from src.paths import project_path
from src.pcfo import gate_passed, pcfo_correction, quadratic_score, spearman
from src.profiles import PROFILES
from src.quantization import _oracle, _specialization, split_grid
from src.sampling import ImageRecord, nested_subset, per_image_kl, select_records


class ReproductionTests(unittest.TestCase):
    def test_pcfo_bound_and_gradient(self):
        parts = torch.tensor([[3.0, 4.0], [4.0, 6.0]])
        initial = torch.tensor([2.0, 3.0])
        q = quadratic_score(parts, initial, 0.5).requires_grad_()
        torch.testing.assert_close(q, parts[0] / 2 + parts[1] / 3)
        torch.testing.assert_close(quadratic_score(parts, initial, 0.0), parts[0])
        torch.testing.assert_close(quadratic_score(parts, initial, 1.0), 2 * parts[1] / 3)
        signed = torch.tensor([-2.0, 3.0], requires_grad=True)
        correction = pcfo_correction(q, signed, 2.0, 0.05, 0.15)
        self.assertTrue((correction.abs() <= 0.05 * q).all())
        self.assertLess(correction[0].item(), 0)
        self.assertGreater(correction[1].item(), 0)
        correction.sum().backward()
        self.assertIsNone(q.grad)
        self.assertTrue((signed.grad > 0).all())
        torch.testing.assert_close(pcfo_correction(q, signed, 2.0, 0, 0.15), torch.zeros_like(q))

    def test_spearman_ties_and_degenerate_inputs(self):
        self.assertAlmostEqual(spearman([1, 2, 2, 3], [3, 2, 2, 1]), -1.0)
        self.assertIsNone(spearman([1, 1, 1], [1, 2, 3]))

    def test_gate_thresholds(self):
        self.assertTrue(gate_passed(0.05, 7, 10))
        self.assertFalse(gate_passed(0.049, 12, 12))
        self.assertFalse(gate_passed(0.4, 8, 12))
        self.assertFalse(gate_passed(None, 0, 12))

    def test_kl_direction(self):
        a = torch.tensor([[0.8, 0.2], [0.9, 0.1]])
        b = torch.tensor([[0.5, 0.5], [0.9, 0.1]])
        scores = per_image_kl(a.log(), b.log(), 1.0)
        torch.testing.assert_close(scores, (a * (a.log() - b.log())).sum(1))

    def test_kl_windows(self):
        items = [ImageRecord(f"train/c/{i}", 0) for i in range(1024)]
        scores = {r.path: i for i, r in enumerate(items)}
        windows = [set(range(i, i + 128)) for i in (0, 448, 896)]

        def choose(mode):
            return {scores[r.path] for r in select_records(items, 128, "kl-" + mode, scores=scores)}

        for mode, window in zip(("low", "middle", "high"), windows):
            self.assertEqual(choose(mode), window)
        mixed = choose("mixed")
        self.assertEqual([len(mixed & w) for w in windows], [43, 42, 43])

    def test_geometric_quota_and_nested_subsets(self):
        items = [ImageRecord(f"train/{i}/{j}", i) for i in range(10) for j in range(12)]
        features = {r.path: np.array([1.0, k, k % 5]) for k, r in enumerate(items)}
        for method in ("classwise", "herding", "kcenter", "global"):
            a = nested_subset(items, 10, method, 3407, features)
            b = nested_subset(items, 40, method, 3407, features)
            self.assertEqual(b[:10], a)
            if method != "global":
                self.assertEqual(len(set(r.label for r in a)), 10)
                self.assertEqual(set(Counter(r.label for r in b).values()), {4})

    def test_experiment_membership(self):
        suite = ExperimentSuite.__new__(ExperimentSuite)
        suite.train = [ImageRecord(f"train/c{i}/{j}", i) for i in range(1000) for j in range(6)]

        def manifest(key):
            return {k: set(v) for k, v in suite._manifests(None, PROFILES[key], None)[0].items()}

        small = manifest("coreset-deit-tiny-w2a3-n1000-classwise")
        large = manifest("coreset-deit-tiny-w2a3-n4000-classwise")
        self.assertTrue(small["calibration"] < small["optimization"] < large["optimization"])
        self.assertEqual(small["calibration"], large["calibration"])
        kl = manifest("exact-kl-deit-tiny-w2a3-global")
        self.assertTrue(kl["calibration"] < kl["optimization"])
        self.assertFalse(kl["bootstrap"] & kl["optimization"])
        for key in ("final-alpha-0p2", "final-pcfo-best", "gate-w2a3"):
            x = manifest(key)
            self.assertFalse(x["gate"] & (x["optimization"] | x["calibration"]))
            if key == "final-alpha-0p2":
                reference = x
            else:
                self.assertEqual(reference, x)

    def test_top_split_and_transfers(self):
        for bits in (3, 4):
            for delta in (0.0, 0.25, 0.50, 0.75):
                grid = split_grid(
                    torch.tensor(1.0), torch.tensor(45.0), 2**bits - 1, torch.tensor(delta)
                )
                self.assertTrue((grid[1:] > grid[:-1]).all())
                self.assertEqual(grid.numel(), 2**bits)
                self.assertEqual((grid[0], grid[-1]), (0.0, 1.0))
        self.assertEqual(_specialization("tulq", "gelu"), "adalog")
        self.assertEqual(_specialization("hluq", "softmax"), "adalog")

    def test_oracle_needs_defined_region(self):
        raw = torch.tensor([[[[0.75, 0.25], [0.20, 0.80]]]])
        q = raw.round()
        with self.assertRaises(ValueError):
            _oracle(q, raw, "restore-l-region")
        restored = _oracle(q, raw, "restore-l-region", 0.7)
        self.assertEqual(int((restored != q).sum()), 2)
        self.assertEqual(int((_oracle(q, raw, "remove-near-one") != q).sum()), 1)

    def test_output_boundaries(self):
        with self.assertRaises(ValueError):
            project_path("../escape")

    def test_parameter_grid(self):
        final = [p for p in PROFILES.values() if p.family == "final" and p.quantizer == "adalog"]
        self.assertEqual(len({p.alpha for p in final if not p.beta}), 9)
        self.assertEqual(len({(p.beta, p.lam) for p in final if p.beta}), 9)
        self.assertTrue(all(p.alpha == 0.2 for p in final if p.beta))
