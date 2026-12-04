"""CPU checks for statistics, selection, allocation, and explicit inputs.

Load the scientific modules independently of VERL's optional GPU/Ray stack.
"""
import ast
import importlib
from pathlib import Path
import sys
import types
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
for name in ("verl", "verl.trainer", "verl.trainer.ppo", "verl.utils",
             "verl.experimental", "verl.experimental.dataset"):
    mod = types.ModuleType(name)
    mod.__path__ = [str(ROOT.joinpath(*name.split(".")))]
    sys.modules[name] = mod
sys.modules["verl"].DataProto = object  # Type annotation only in the sampler module.

from verl.trainer.ppo.allocation import allocation, candidate_grid
from verl.trainer.ppo.allocation_rules import choose, METHODS
from verl.trainer.ppo.pessimistic import select, penalty_multiplier
from verl.trainer.ppo.jackknife import DeleteGroupJackknife, coefficients
from verl.trainer.ppo.distributed_jackknife import DistributedObserver
from verl.trainer.ppo.joint_probe import apply_unbiased_c_correction
from verl.trainer.ppo.allocation_schedule import due, validate_schedule
from verl.experimental.dataset.sampler import AdaptiveGroupSizeBatchSampler
from verl.utils.group_allocation import group_size_counts


class AlgorithmTests(unittest.TestCase):
    # Synthetic inputs for selection and allocation tests.
    def select(self, coeff, covariance, **kwargs):
        options = dict(quantile=.90, previous_g=16., budget=512,
                       lower=2, upper=64, groups=16)
        options.update(kwargs)
        return select(coeff, covariance, **options)

    def choose(self, coeff, method="pessimistic", **kwargs):
        options = dict(previous=16., quantile=.90,
                       settings=dict(budget=512, lower=2, upper=64, jackknife_groups=16))
        options.update(kwargs)
        return choose(coeff, method, **options)

    def test_matrix_correction(self):
        rng = np.random.default_rng(19)
        for b in (4, 16, 64, 128):
            for g in (3, 4, 16, 32, 128):
                matrix = np.array([
                    [1, 1/b, 1/(b*g), 1/(b*g*(g-1))],
                    [0, 1, 1/g, 1/(g*(g-1))],
                    [-g/(g-1)**2, -g/(g-1)**2, 1, 1/(g-1)],
                    [2/g, 2/g, 2/g, (g*g-2*g+2)/(g*(g-1))]])
                for _ in range(30):
                    raw = rng.normal(size=4)
                    expected = np.linalg.solve(matrix, raw)
                    got = apply_unbiased_c_correction(group_size=g,
                        c0_tilde_hat=raw[0]-raw[1]/b, c1_raw_hat=raw[1],
                        c2_hat=raw[2], c3_hat=raw[3])
                    np.testing.assert_allclose([got[f"c{i}_unbiased_hat"] for i in (1, 2, 3)],
                                               expected[1:], atol=1e-12, rtol=1e-12)

    def test_allocation(self):
        for dp in (1, 2, 4):
            rows = candidate_grid(512, lower=2, upper=64, dp_size=dp)
            self.assertEqual(len(rows), len({x["prompt_count"] for x in rows}))
            for row in rows:
                sizes = group_size_counts(512, row["prompt_count"])
                self.assertEqual(sum(sizes), 512)
                self.assertEqual(row["prompt_count"] % dp, 0)
                self.assertTrue(2 <= min(sizes) <= max(sizes) <= 64)
                self.assertAlmostEqual(row["a1"], sum(g*g for g in sizes)/512)
                self.assertAlmostEqual(row["a3"], sum(g/(g-1) for g in sizes)/512)

    def test_pessimism_objective_and_clipping(self):
        coeff = dict(c1_unbiased_hat=-.03, c3_unbiased_hat=1.)
        cov = np.array([[.0004, -.0001], [-.0001, .0064]])
        old = self.select(coeff, cov, clip_negative_c1=False)
        new = self.select(coeff, cov)
        self.assertTrue(new["clipping_triggered"])
        for before, after in zip(old["candidates"], new["candidates"]):
            w = np.array([after["a1"], after["a3"]])
            self.assertAlmostEqual(after["standard_error"], np.sqrt(w @ cov @ w))
            self.assertAlmostEqual(after["estimate"]-before["estimate"], .03*w[0])
            self.assertEqual(before["standard_error"], after["standard_error"])
            self.assertAlmostEqual(after["objective"], after["estimate"]+new["z"]*after["standard_error"])
        self.assertEqual(new["objective"], min(x["objective"] for x in new["candidates"]))

    def test_quantiles(self):
        self.assertAlmostEqual(penalty_multiplier(.90), 1.2815515655446004)
        self.assertAlmostEqual(penalty_multiplier(.90, "student_t", 16), 1.3406056078504776)
        with self.assertRaises(ValueError):
            penalty_multiplier(.9, "invalid")
        with self.assertRaises(ValueError):
            penalty_multiplier(.9, "student_t")

    def test_zero_and_invalid_covariance(self):
        zero = dict(c1_unbiased_hat=0., c3_unbiased_hat=0.)
        self.assertEqual(self.select(zero, np.zeros((2, 2)), previous_g=16)["applied_g"], 16)
        for cov in ([[1., 2.], [2., 1.]], [[1., .1], [0., 1.]], [[float("nan"), 0.], [0., 1.]]):
            with self.assertRaises(ValueError):
                self.select(zero, cov)

    def test_interfaces(self):
        coeff = dict(c1raw=.04, c3raw=1., c1_unbiased_hat=.01, c3_unbiased_hat=1.)
        self.assertEqual(METHODS, ("pessimistic", "biased", "debiased"))
        self.assertEqual(self.choose(coeff, "biased")["target_g"], 6.)
        self.assertEqual(self.choose(coeff, "debiased")["target_g"], 11.)
        self.assertEqual(self.choose(dict(coeff, c1_unbiased_hat=-.01), "debiased")["target_g"], 64.)
        with self.assertRaises(ValueError):
            self.choose(coeff, "unrecognized")
        with self.assertRaises(ValueError):
            self.choose(coeff)
        self.assertIn("pessimistic", self.choose(coeff, covariance=np.eye(3)))

    def test_streaming_jackknife(self):
        rng = np.random.default_rng(112)
        b, g, p, k = 32, 8, 11, 16
        z = rng.integers(0, 2, size=(b, g)).astype(float)
        score = rng.normal(size=(b, g, p))
        adv = (z-z.mean(axis=1, keepdims=True))*g/(g-1)
        q = np.mean(score*adv[:, :, None], axis=1)
        diag = np.sum(score**2, axis=2)
        h = (np.sum(adv**2*diag, axis=1)-g*np.sum(q*q, axis=1))/(g-1)
        j = z.var(axis=1, ddof=1)*diag.mean(axis=1)+np.sum(q*q, axis=1)
        def direct(mask):
            return coefficients(int(mask.sum()), np.sum(q[mask].sum(axis=0)**2),
                                np.sum(q[mask]**2), h[mask].sum(), j[mask].sum(), g)
        for cls in (DeleteGroupJackknife, DistributedObserver):
            obs = cls(torch.zeros(p, dtype=torch.float64), b, k, g)
            for i in range(b):
                obs.add_prompt(str(i), torch.tensor(q[i]), z[i], diag[i])
            got = obs.finalize()
            expected = direct(np.ones(b, dtype=bool))
            for name, value in expected.items():
                self.assertAlmostEqual(got["coefficients"][name], value, places=12)
            leave = []
            for group in range(k):
                mask = np.arange(b)//(b//k) != group
                c = direct(mask)
                leave.append([c["c1_unbiased_hat"], c["c1raw"]-c["c1_unbiased_hat"], c["c3_unbiased_hat"]])
            centered = np.array(leave)-np.mean(leave, axis=0)
            np.testing.assert_allclose(got["covariance"], (k-1)/k*centered.T@centered, atol=1e-12)
            with self.assertRaises(ValueError):
                obs.finalize()

    def test_sampler_preserves_training_order(self):
        sampler = AdaptiveGroupSizeBatchSampler(range(1000), 512, 16, fractional=True)
        iterator = iter(sampler)
        first = next(iterator)
        sampler.set_group_size(32)
        second = next(iterator)
        sampler.set_group_size(8)
        third = next(iterator)
        self.assertEqual(first+second+third, list(range(32+16+64)))

    def test_schedule(self):
        self.assertTrue(due(0, [0, 25, 50], 100))
        self.assertFalse(due(100, [0, 25, 50], 100))
        with self.assertRaises(ValueError):
            validate_schedule([0, 100], 100)

    def test_explicit_parameters(self):
        coeff = dict(c1raw=.04, c3raw=1., c1_unbiased_hat=.01, c3_unbiased_hat=1.)
        with self.assertRaisesRegex(ValueError, "Supply previous"):
            choose(coeff, "biased")
        settings = dict(budget=120, lower=2, upper=20)
        with self.assertRaisesRegex(ValueError, "Supply quantile"):
            choose(coeff, covariance=np.eye(2), previous=5., settings=settings)
        with self.assertRaises(TypeError):
            select(coeff, np.eye(2))
        with self.assertRaises(TypeError):
            penalty_multiplier()
        with self.assertRaises(TypeError):
            candidate_grid()

    def test_caller_supplied_bounds(self):
        coeff = dict(c1_unbiased_hat=.01, c3_unbiased_hat=1.)
        for low, high in ((2, 20), (3, 30)):
            rule = self.select(coeff, np.eye(2), budget=120, lower=low, upper=high, previous_g=5.)
            for row in rule["candidates"]:
                sizes = group_size_counts(120, row["prompt_count"])
                self.assertTrue(low <= min(sizes) <= max(sizes) <= high)
                self.assertEqual(sum(sizes), 120)

    def test_python_syntax(self):
        for folder in ("verl", "tests"):
            for path in (ROOT / folder).rglob("*.py"):
                ast.parse(path.read_text(), filename=str(path))

    def test_training_example_configuration(self):
        from omegaconf import OmegaConf
        from verl.trainer.ppo.adaptive_g import AdaptiveGController
        from verl.trainer.ppo.joint_probe import JointProbeSettings

        overlay = OmegaConf.load(ROOT / "examples/policy_optimization/allocation/adaptive.yaml")
        self.assertTrue(OmegaConf.is_missing(overlay.allocation, "confidence"))
        self.assertTrue(OmegaConf.is_missing(overlay.allocation, "data_seed"))
        # Synthetic inputs exercise configuration wiring.
        task = OmegaConf.create({
            "allocation": dict(budget=120, lower=2, upper=20, prompts=24,
                completions=6, update_steps=[0, 7, 14], confidence=.83,
                jackknife_groups=6, dp_size=1, parameter_layers=2, data_seed=101),
            "actor_rollout_ref": {"rollout": {"n": 3},
                "actor": {"ppo_micro_batch_size_per_gpu": 1, "use_dynamic_bsz": True}},
            "data": {"train_batch_size": 40},
            "trainer": {"nnodes": 1, "n_gpus_per_node": 1,
                "total_training_steps": 18, "default_local_dir": "outputs/example-test"},
        })
        cfg = OmegaConf.merge(task, overlay)
        OmegaConf.resolve(cfg)
        self.assertEqual(OmegaConf.missing_keys(cfg), set())
        controller = AdaptiveGController.from_config(cfg)
        self.assertTrue(controller.enabled and controller.fractional)
        self.assertEqual(controller.response_budget, 120)
        probe = JointProbeSettings.from_mapping(OmegaConf.to_container(cfg.trainer.ghost_score))
        self.assertTrue(probe.enabled and probe.streaming_pool)
        self.assertEqual(probe.num_groups * probe.rounds, 24)
        self.assertEqual(validate_schedule(cfg.allocation.update_steps, 18), [0, 7, 14])
        self.assertEqual(cfg.trainer.online_m.artifact_dir, "outputs/example-test/allocation_updates")
        for key in ("module_mode", "module_filter", "last_n_layers", "include_lm_head"):
            self.assertEqual(cfg.trainer.c1_sketch[key], cfg.trainer.ghost_score[key])
        coeff = dict(c1raw=.04, c3raw=1., c1_unbiased_hat=.01, c3_unbiased_hat=1.)
        for method in METHODS:
            cfg.allocation.method = method
            settings = OmegaConf.to_container(OmegaConf.merge(overlay.trainer.probe_selection,
                dict(method=method, budget=120, lower=2, upper=20, dp_size=1,
                     jackknife_groups=6, quantile=.83, quantile_distribution="normal",
                     clip_negative_c1=True)), resolve=True)
            chosen = choose(coeff, method, np.eye(2), previous=3, quantile=.83, settings=settings)
            self.assertEqual(chosen["response_budget"], 120)


if __name__ == "__main__":
    unittest.main(verbosity=2)
