<div align="center">

# U-Statistics-Powered LLM Reasoning

**Shijin Gong**<sup>1,*</sup> · **Kai Ye**<sup>2,*</sup> · **Victor Chernozhukov**<sup>3,†</sup> · **Xinyu Zhang**<sup>4,1</sup> · **Chengchun Shi**<sup>2,†</sup>

<sup>1</sup>USTC &nbsp;·&nbsp; <sup>2</sup>LSE &nbsp;·&nbsp; <sup>3</sup>MIT &nbsp;·&nbsp; <sup>4</sup>CAS &nbsp;&nbsp; (*Equal contribution &nbsp; †Co-corresponding)

<p>
  <a href="https://arxiv.org/abs/2611.33064"><img src="figures/badges/arxiv.svg" alt="arXiv: 2611.33064"></a>&nbsp;
  <a href="LICENSE"><img src="figures/badges/license.svg" alt="License: Apache 2.0"></a>
</p>

<p>
  <a href="#overview">Overview</a> ·
  <a href="#adaptive-grpo-algorithm">Algorithm</a> ·
  <a href="#empirical-results">Empirical Results</a> ·
  <a href="#installation">Installation</a> ·
  <a href="#policy-optimization-with-verl">VERL Training</a> ·
  <a href="#gradient-mse-on-cpu">Gradient MSE on CPU</a> ·
  <a href="#citation">Citation</a>
</p>

</div>

---

Official implementation of **[U-Statistics-Powered LLM Reasoning](https://arxiv.org/abs/2611.33064)**. This repository provides streaming U-statistic moment estimation, exact finite-group bias correction, single-pass grouped jackknife uncertainty quantification, pessimistic group-size selection integrated into [VERL](https://github.com/verl-project/verl), and standalone CPU tools for replaying gradient-MSE evaluations.

## Overview

Group Relative Policy Optimization (GRPO) and related leave-one-out reinforcement learning algorithms train reasoning models by sampling $B$ prompts and generating $G$ completions per prompt at each step. When token generation dominates training time, fixing the per-step budget $N = BG$ creates a fundamental allocation trade-off: a larger group size $G$ sharpens within-prompt baselines at the expense of fewer distinct prompts $B$, whereas a smaller $G$ broadens prompt coverage with noisier baselines.

Because the leave-one-out policy gradient for each prompt is a second-order U-statistic, its Hoeffding decomposition yields an exact three-term mean squared error (MSE) identity:

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="figures/equations/gradient-mse-dark.svg">
    <img src="figures/equations/gradient-mse-light.svg" alt="MSE of the RLOO gradient equals c1/B + c2/(BG) + c3/[BG(G-1)] = [c1 G + c2 + c3/(G-1)]/N, where N = BG.">
  </picture>
</p>

Here $c_1$ captures between-prompt gradient variability, while $c_2$ and $c_3$ capture within-prompt variability. Under a fixed sampling budget $N = BG$, minimizing gradient MSE reduces to minimizing the allocation loss $\ell(G)$ and estimating a variance ratio:

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="figures/equations/allocation-loss-dark.svg">
    <img src="figures/equations/allocation-loss-light.svg" alt="\ell(G)=c_1G+\frac{c_3}{G-1}, \qquad G^*=1+\sqrt{\frac{c_3}{c_1}}\quad(c_1>0).">
  </picture>
</p>

Estimating $G^*$ from a small pilot batch of $b$ prompts and $g$ completions per prompt exposes a counterintuitive bias-variance trade-off. Naive plug-in estimation without finite-group correction (**Biased**) retains a positive bias of order $O(1/g)$ in the denominator $c_1$ that increasing the prompt count $b$ alone cannot eliminate. Exact finite-group bias removal (**Debiased**) achieves the fastest convergence rate among the three rules in the regular regime where $c_1$ is estimated accurately, yet in LLM reasoning $c_1$ is frequently small relative to estimation noise (**weak signal**). Removing the positive denominator bias can then produce near-zero or negative $\widetilde c_1$ estimates, driving the selected group size to its upper bound. Our **Pessimistic** estimator penalizes each candidate $G$ by the grouped-jackknife standard error of its estimated loss, matching the convergence rate of the debiased estimator in the regular regime while preventing variance-ratio blow-up under weak signal.

<p align="center">
  <img src="figures/regime_comparison.png" width="96%" alt="Polynomial convergence rates of expected excess gradient MSE across sample-size regimes">
</p>
<p align="center">
  <sub><b>Figure 1.</b> Polynomial rates of expected excess gradient MSE for the Biased, Debiased, and Pessimistic group-size estimators across pilot batch-size and group-size growth exponents. Green denotes the fastest convergence rate among the three rules, orange a slower rate, and red the worst rate.</sub>
</p>

## Adaptive GRPO Algorithm

As the policy evolves during post-training, the variance ratio $c_3 / c_1$ and optimal group size $G^*$ shift across tasks and training stages. Rather than probing at every step, Algorithm 1 runs an independent pilot batch of $b$ prompts and $g$ responses only at scheduled steps $t \in \mathcal{T}$, updates the group size $G_t$, and reuses $G_t$ on fresh training rollouts under the fixed budget $N = B_t G_t$.

<p align="center">
  <img src="figures/adaptive_grpo.png" width="98%" alt="Algorithm 1 and streaming VERL integration pipeline">
</p>
<p align="center">
  <sub><b>Figure 2.</b> <b>(a)</b> GRPO-type policy optimization with periodic adaptive group-size updates. <b>(b)</b> Streaming moment accumulation, single-pass grouped jackknife covariance estimation, and sampler integration in VERL.</sub>
</p>

At each scheduled update step, the pessimistic rule selects $\widehat G_{\mathrm{pes}} = \arg\min_{G \in \mathcal{G}} \widehat Q_k(G)$ over the candidate grid $\mathcal{G}$ by minimizing an upper confidence bound on the allocation loss:

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="figures/equations/pessimistic-objective-dark.svg">
    <img src="figures/equations/pessimistic-objective-light.svg" alt="\widehat Q_k(G) = G(\widetilde c_1)_+ + \frac{\widetilde c_3}{G-1} + k\widehat\sigma(G), \qquad (u)_+ = \max\{u, 0\}.">
  </picture>
</p>

Here $(\widetilde c_1, \widetilde c_3)$ are the finite-group debiased variance estimates ($g \ge 3$), $\widehat\sigma(G)$ is the grouped-jackknife standard error of the estimated loss $G\widetilde c_1 + \widetilde c_3/(G-1)$, and $k$ is calibrated via a standard normal or Student-$t_{K-1}$ quantile at nominal confidence level $q$.

**Systems highlights in this codebase:**

- **Streaming $O(d)$ moment estimation** ([`single_score_joint.py`](verl/workers/utils/single_score_joint.py), [`joint_probe.py`](verl/trainer/ppo/joint_probe.py)): Recovers per-completion score norms and prompt gradients layer by layer on the final Transformer blocks, maintaining one vector sum and three scalar sums on GPU with $O(d)$ memory before solving the $4 \times 4$ linear bias-correction system in closed form.
- **Zero-extra-pass grouped jackknife** ([`jackknife.py`](verl/trainer/ppo/jackknife.py), [`distributed_jackknife.py`](verl/trainer/ppo/distributed_jackknife.py)): Partitions pilot prompts into $K$ equal groups and forms leave-one-group-out moment replicates by subtracting cached CPU group sums from full-batch sums, requiring no extra forward or backward passes.
- **Budget-preserving adaptive sampler** ([`pessimistic.py`](verl/trainer/ppo/pessimistic.py), [`allocation_rules.py`](verl/trainer/ppo/allocation_rules.py), [`sampler.py`](verl/experimental/dataset/sampler.py)): Projects selected group sizes onto executable prompt counts compatible with data-parallel ranks while keeping the per-step response budget $N$, training prompt order, and optimizer state intact.

## Empirical Results

### Gradient Estimation Accuracy

Across 19 checkpoints from 6 Reasoning Gym tasks and GSM8K (`Qwen2.5-1.5B-Instruct`), we evaluate the relative excess gradient MSE over a $5 \times 6$ grid of pilot sizes $b \in \{8, 16, 32, 64, 128\}$ and $g \in \{4, 8, 16, 32, 64, 128\}$. Debiasing alone suffers heavy excess MSE under small $(b, g)$ where weak signal prevails, whereas the biased rule plateaus when $b$ grows at small $g$. Clipped pessimistic selection achieves lower mean excess MSE than both plug-in estimators in **27 out of 30** pilot configurations, and adding the optional standard-error floor improves 23 of 30 settings further.

<p align="center">
  <img src="figures/gradient_mse.png" width="98%" alt="Gradient MSE comparison across estimation-batch sizes">
</p>
<p align="center">
  <sub><b>Figure 3.</b> Relative excess gradient MSE (%) across dataset-checkpoint combinations, with pilot prompt count $b$ along rows and pilot completions $g$ along columns. Black bars mark medians and white circles mark means.</sub>
</p>

### Downstream Policy Optimization

Improved gradient accuracy translates directly into stronger post-trained reasoning policies across mathematical reasoning and code generation benchmarks, while periodic pilot estimation accounts for only **7.0%–10.3%** (~8.1% GPU-hour weighted average) of end-to-end training time on NVIDIA GH200 GPUs.

<p align="center">
  <img src="figures/policy_optimization.png" width="98%" alt="Downstream policy optimization test accuracy curves">
</p>
<p align="center">
  <sub><b>Figure 4.</b> Test accuracy curves of <code>Qwen2.5-1.5B-Instruct</code> trained on Reasoning Gym tasks and GSM8K (mean ± SE over 5 seeds), comparing adaptive pessimistic group-size selection against fixed group sizes $G \in \{2, 4, 8, 16, 32, 64\}$.</sub>
</p>

| Base Model | Training Dataset | Evaluation Suite | Fixed-$G$ Baselines | **Adaptive (Pessimistic)** | Pilot Time Share |
| :--- | :--- | :--- | :---: | :---: | :---: |
| `Qwen2.5-1.5B-Instruct` | Reasoning Gym & GSM8K | In-domain test splits (4 tasks, 5 seeds) | 57.95% – 63.73% avg. | **64.38% avg.** (best on 4/4) | 7.0% – 10.3% |
| `Qwen3-8B` | DAPO Math | 10 math benchmarks (MATH500, AIME24/25, AMC23, HMMT, Olympiad, etc.) | 40.81% – 44.47% avg. | **45.14% avg.** (best on 6/10) | 7.2% |
| `DeepSeek-Coder-1.3B-Base` | AceCode | HumanEval+, MBPP+, AceCode (Avg@8 / Pass@8) | 36.95% – 37.55% / 52.95% – 53.79% | **38.06% / 54.93%** | 9.8% |

---

## Installation

The training implementation builds on VERL `0.8.0.dev0` (pinned to upstream commit `e9972368aa6a6078eacd7f0678bdfdd0196ce7b5`). Install this repository in editable mode inside a Python environment with PyTorch and the rollout-engine dependencies required by VERL:

```bash
pip install -e .
pip install scipy
```

`scipy` is used when calibrating Student-$t$ quantiles (`quantile_distribution: student_t`). To run only the standalone CPU gradient-MSE replay or unit tests without GPU dependencies, see [Gradient MSE on CPU](#gradient-mse-on-cpu) and [Running Tests](#running-tests).

## Policy Optimization with VERL

### Launching Adaptive Training

Add the [`adaptive.yaml`](examples/policy_optimization/allocation/adaptive.yaml) configuration overlay to an existing VERL RLOO task configuration and launch from the repository root:

```bash
python -m verl.trainer.main_ppo \
  --config-path "$TASK_CONFIG_DIR" \
  --config-name "$TASK_CONFIG_NAME" \
  --config-dir "$PWD/examples/policy_optimization" \
  +allocation@_global_=adaptive
```

Your task configuration supplies model paths, dataset splits, reward scoring, optimizer hyperparameters, and the `allocation` block controlling the response budget and pilot schedule:

```yaml
allocation:
  method: pessimistic          # "pessimistic" (default), "debiased", or "biased"
  budget: 512                  # fixed responses N = B_t * G_t per training step
  lower: 2                     # minimum candidate group size in G
  upper: 64                    # maximum candidate group size in G
  prompts: 64                  # pilot prompt count b (divisible by jackknife_groups)
  completions: 8               # pilot completions per prompt g (g >= 3)
  update_steps: [0, 50, 100]   # scheduled steps T for pilot re-estimation
  confidence: 0.90             # nominal quantile level q for penalty multiplier k
  jackknife_groups: 16         # number of delete-groups K
  dp_size: 4                   # actor data-parallel world size
  parameter_layers: 4          # final Transformer blocks used for score moments
  data_seed: 42                # RNG seed for the independent pilot stream
```

Each scheduled update writes moment estimates, jackknife covariances, and selected allocations to `trainer.default_local_dir/allocation_updates`. Append `--cfg job --resolve` to validate Hydra composition before launching a GPU run. Full configuration constraints are documented in [`examples/policy_optimization/README.md`](examples/policy_optimization/README.md).

### Selection interface

To call the group-size selector directly from precomputed moments and grouped-jackknife covariances in Python:

```python
from verl.trainer.ppo.allocation_rules import choose

result = choose(
    moments,                      # dict with c1_unbiased_hat, c3_unbiased_hat (and c1raw, c3raw for "biased")
    method="pessimistic",         # "pessimistic", "debiased", or "biased"
    covariance=covariance,        # 2x2 covariance of (c1, c3) or 3x3 accumulator matrix
    previous=current_g,           # fallback group size if moments vanish
    quantile=0.90,                # confidence level q
    settings={
        "budget": 512,
        "lower": 2,
        "upper": 64,
        "jackknife_groups": 16,
        "dp_size": 1,
        "clip_negative_c1": True,
        "quantile_distribution": "normal",  # or "student_t"
    },
)
```

`result` returns the executable prompt count, effective group size, candidate grid evaluations, and clipping diagnostics.

## Gradient MSE on CPU

All numeric statistics needed to reproduce Figure 3 (19 checkpoints, 14,103 retained pilot batches, and 605 cached checkpoint-allocation pairs, each based on 256 Monte Carlo gradient draws) are archived in [`mse/statistics/`](mse/statistics/) and run purely on CPU:

```bash
pip install -r requirements-mse.txt
python -m mse --out outputs/mse
```

This generates `mse.pdf`, `mse.png`, `summary.json`, and `selections.npz` under `outputs/mse/`. Useful flags include:

- `--methods biased debiased pessimistic`: restrict plotted rules to the three core estimators.
- `--level batch`: plot individual pilot-batch outcomes rather than checkpoint means.
- `--confidence`, `--distribution`, `--no-clip`, `--floor`: customize pessimistic UCB calibration and standard-error flooring.

Data schemas and paired Monte Carlo standard-error formulas are detailed in [`mse/README.md`](mse/README.md).

## Repository Layout & Running Tests

```text
adaptiveg-algorithm/
├── verl/                          # VERL framework + streaming moments, jackknife, pessimistic selector & sampler
│   ├── trainer/ppo/               # joint_probe.py, jackknife.py, pessimistic.py, allocation_rules.py, adaptive_g.py
│   ├── workers/utils/             # single_score_joint.py (layer-wise O(d) score moment hooks)
│   └── experimental/dataset/      # sampler.py (budget-preserving AdaptiveGroupSizeBatchSampler)
├── examples/policy_optimization/  # Hydra overlay (adaptive.yaml) and VERL integration guide
├── mse/                           # Standalone CPU selection replay, archived statistics, and plotting
├── figures/                       # Paper figures, algorithm diagram, and light/dark SVG equations
├── tests/                         # CPU unit tests for bias correction, jackknife, selection, and MSE replay
└── provenance/                    # Upstream VERL commit pin, SHA-256 file inventory, and verification summary
```

### Running Tests

Run the full 24-test CPU verification suite (covering matrix-inversion equivalence, streaming vs. exact delete-group jackknife, clipping and quantile calibration, sampler ordering, Hydra config wiring, and MSE snapshot checksums):

```bash
pip install -r requirements-test.txt
PYTHONDONTWRITEBYTECODE=1 python -m unittest discover -s tests -v
```

To run only the standalone NumPy/SciPy MSE replay checks without PyTorch:

```bash
python -m unittest discover -s tests -p 'test_mse.py' -v
```

## Citation

If you find this repository or paper helpful, please cite:

```bibtex
@article{gong2026ustatistics,
  title   = {U-Statistics-Powered LLM Reasoning},
  author  = {Gong, Shijin and Ye, Kai and Chernozhukov, Victor and Zhang, Xinyu and Shi, Chengchun},
  journal = {arXiv preprint arXiv:2611.33064},
  year    = {2026},
  url     = {https://arxiv.org/abs/2611.33064}
}
```

## License

This project retains VERL's [Apache 2.0 License](LICENSE) and upstream copyright notices. Pinned upstream commit metadata and file-level checksums are recorded in [`provenance/upstream.json`](provenance/upstream.json) and [`provenance/source_files.json`](provenance/source_files.json).
