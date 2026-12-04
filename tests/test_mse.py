"""Standalone NumPy/SciPy checks for CPU MSE replay."""
import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mse.data import load, paired_mc_se
from mse.replay import MissingMC, evaluate, select


class MSETests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest, cls.estimates, cls.mc = load(ROOT / "mse/statistics")

    def test_snapshot_and_mc_pairing(self):
        self.assertEqual(len(self.manifest["checkpoints"]), 19)
        self.assertEqual(len(self.estimates["checkpoint"]), 14250)
        self.assertEqual(int(self.estimates["excluded"].sum()), 147)
        self.assertEqual(len(self.mc["mse"]), 605)
        blocks = self.mc["leave_block"]
        calculated = paired_mc_se(np.zeros_like(blocks), blocks)
        np.testing.assert_allclose(calculated, self.mc["se"], rtol=1e-6, atol=1e-10)
        np.testing.assert_array_equal(paired_mc_se(blocks, blocks), 0.)

    def test_executable_weights(self):
        c = self.manifest["allocation"]
        for row in c["candidates"]:
            count = row["prompt_count"]
            low, remainder = divmod(c["budget"], count)
            sizes = np.array([low + 1] * remainder + [low] * (count - remainder))
            self.assertEqual(sizes.sum(), c["budget"])
            self.assertAlmostEqual(row["w1"], np.sum(sizes ** 2) / c["budget"])
            self.assertAlmostEqual(row["w3"], np.sum(sizes / (sizes - 1)) / c["budget"])

    def test_ratio_projection(self):
        e = {k: v[:2].copy() for k, v in self.estimates.items()}
        e["biased"][:, 0] = 1.
        e["biased"][:, 2] = [4., 9.]
        np.testing.assert_array_equal(select(self.manifest, e, dict(method="biased")), [171, 128])
        e["debiased"][:, 0] = [-1., 0.]
        np.testing.assert_array_equal(select(self.manifest, e, dict(method="debiased")), [8, 8])

    def test_pessimistic_objective(self):
        from statistics import NormalDist
        e = {k: v[:20].copy() for k, v in self.estimates.items()}
        candidates = self.manifest["allocation"]["candidates"]
        rule = self.manifest["rules"]["pessimistic"]
        selected = select(self.manifest, e, rule)
        for i in range(20):
            cov = e["covariance"][i][np.ix_([0, 2], [0, 2])]
            def objective(row):
                w = np.array([row["w1"], row["w3"]])
                return (w @ np.array([max(0, e["debiased"][i, 0]), e["debiased"][i, 2]])
                        + NormalDist().inv_cdf(rule["confidence"]) * np.sqrt(max(0., w @ cov @ w)))
            expected = min(candidates, key=objective)["prompt_count"]
            self.assertEqual(selected[i], expected)

    def test_floor_changes_only_eligible_batches(self):
        base = self.manifest["rules"]["pessimistic"]
        floor = dict(base, floor_a=1000., floor_b=0.)
        original = select(self.manifest, self.estimates, base)
        changed = select(self.manifest, self.estimates, floor)
        e = self.estimates
        active = np.sqrt(np.maximum(e["covariance"][:, 0, 0], 0)) < 1000 / (e["G_e"] * np.sqrt(e["B_e"]))
        np.testing.assert_array_equal(original[~active], changed[~active])
        self.assertTrue(np.all(changed >= original))

    def test_student_t_and_invalid_inputs(self):
        e = {k: v[:20] for k, v in self.estimates.items()}
        rule = dict(self.manifest["rules"]["pessimistic"], distribution="student_t")
        counts = select(self.manifest, e, rule)
        self.assertEqual(counts.shape, (20,))
        for options in (dict(confidence=1), dict(confidence=float("nan")), dict(floor_a=-1),
                        dict(floor_b=float("inf")), dict(distribution="unknown")):
            with self.assertRaises(ValueError):
                select(self.manifest, e, dict(rule, **options))
        bad = copy.deepcopy(e)
        bad["covariance"][0, 0, 0] = -1e20
        with self.assertRaises(ValueError):
            select(self.manifest, bad, rule)

    def test_average_before_minimum(self):
        m = dict(self.manifest, checkpoints=["toy"], display_methods=["biased", "debiased"],
                 reference_methods=["biased", "debiased"], fixed_prompt_counts=[3])
        e = {k: v[:2].copy() for k, v in self.estimates.items()}
        e["checkpoint"][:] = 0
        e["B_e"][:] = 8
        e["G_e"][:] = 4
        e["excluded"][:] = False
        mc = dict(checkpoint=np.array([0, 0, 0]), prompt_count=np.array([1, 2, 3]), mse=np.array([1., 9., 6.]))
        with patch("mse.replay.select", side_effect=[np.array([1, 2]), np.array([2, 1])]):
            result, _ = evaluate(m, e, mc)
        self.assertEqual(result["cells"][0]["denominator"], 5.)
        self.assertEqual(result["cells"][0]["relative_excess_percent"], dict(biased=0., debiased=0.))

    def test_reference_does_not_change_when_hiding_a_method(self):
        full, _ = evaluate(self.manifest, self.estimates, self.mc)
        subset, _ = evaluate(self.manifest, self.estimates, self.mc, methods=["pessimistic"])
        self.assertEqual(full["cells"], subset["cells"])
        self.assertEqual(full["retained"], 14103)
        self.assertEqual(len(full["cells"]), 570)

    def test_missing_mc_is_explicit(self):
        mc = {k: v[1:] for k, v in self.mc.items()}
        with self.assertRaises(MissingMC) as exc:
            evaluate(self.manifest, self.estimates, mc)
        self.assertTrue(exc.exception.records)

    def test_checksums(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            (folder / "manifest.json").write_text(json.dumps(self.manifest))
            (folder / "estimates.npz").write_bytes(b"not the snapshot")
            with self.assertRaisesRegex(ValueError, "checksum"):
                load(folder)

    def test_import_without_training_stack(self):
        code = "import sys; import mse.data, mse.replay; assert not {'torch','verl','ray'} & sys.modules.keys()"
        subprocess.run([sys.executable, "-c", code], cwd=ROOT, check=True)


if __name__ == "__main__":
    unittest.main()
