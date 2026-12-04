# Gradient-MSE diagnostics

The workflow has three stages: estimate moments on an independent batch, select an executable allocation, and evaluate its gradient MSE on independent draws. The CPU interface replays the last two steps from saved moment estimates and MC evaluations.

From the repository root:

```bash
pip install -r requirements-mse.txt
python -m mse --out outputs/mse
```

Outputs are `mse.pdf`, `mse.png`, `summary.json`, and `selections.npz`. The summary records the rules, input checksums, retained counts, checkpoint-level means, and reference denominators. Columns in `selections.npz` follow `evaluated_methods` in the summary.

Use `--methods biased debiased pessimistic` to select the core methods and `--level batch` for estimation-batch-level boxplots. `--confidence`, `--distribution`, `--no-clip`, `--floor`, and `--prompt-floor` modify the pessimistic rules; `--absolute` plots MSE in archived units. All options are available through `python -m mse --help`.

## Numeric snapshot

The included snapshot covers 19 checkpoints and 14,250 estimation batches. It retains 14,103 batches for the comparison and marks the 147 batches whose three corrected moments are exactly zero. The 605 cached checkpoint/allocation pairs each use 256 MC gradient draws and eight matched delete-block estimates.

| File | Contents |
| --- | --- |
| `manifest.json` | Checkpoint identifiers, executable target map, candidate loss weights, fixed reference allocations, rule settings, and file checksums. |
| `estimates.npz` | Checkpoint index, estimation prompt and completion counts `B_e`, `G_e`, replicate index, jackknife group count, biased and corrected moments, covariance, and exclusion flag. |
| `mc.npz` | Checkpoint index, actual prompt count, MSE, MC standard error, MC repetition count, and aligned delete-block estimates. |

Moment arrays have columns $(c_1,c_2,c_3)$. The stored covariance follows the streaming accumulator's order: corrected $c_1$, its bias correction, and corrected $c_3$. Replay extracts rows and columns 0 and 2. The covariance already includes estimation-batch uncertainty, so its standard errors are used directly.

The snapshot stores method-independent estimates and allocation-level MC evaluations. Selection results are computed on each run.

## Selection and aggregation

The biased and debiased rules use the ratio formula and the saved integer-allocation projection. Pessimistic rules evaluate all candidate allocations with weights $w_1,w_3$. The optional standard-error floor adds

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../figures/equations/standard-error-floor-dark.svg">
    <img src="../figures/equations/standard-error-floor-light.svg" alt="k w_1\left(\epsilon_0-\sqrt{\widehat V_{11}}\right)_+, \qquad \epsilon_0=\max\left\{\frac{a}{G_e\sqrt{B_e}},\frac{b}{B_e}\right\},">
  </picture>
</p>

to the objective in the main README. Here, `--floor` sets $a$ and `--prompt-floor` sets $b$; the floored rule uses the constants recorded in the manifest unless overridden. The signed covariance is retained when clipping the corrected $c_1$ in the loss.

For checkpoint $t$ and estimation geometry $(B_e,G_e)$, first average over retained estimation replicates:

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../figures/equations/checkpoint-aggregation-dark.svg">
    <img src="../figures/equations/checkpoint-aggregation-light.svg" alt="\overline M_{t,m} =\frac{1}{R_t}\sum_{r=1}^{R_t} \widehat M_t(\widehat G_{t,r,m}), \qquad d_t=\min\left\{\min_{g\in\mathcal G_{\mathrm{fixed}}}\widehat M_t(g), \min_{m\in\mathcal M_{\mathrm{ref}}}\overline M_{t,m}\right\}.">
  </picture>
</p>

Each checkpoint-level point is $100(\overline M_{t,m}/d_t-1)$. A batch-level point uses its individual MC MSE with the same checkpoint/cell denominator. The reference methods are recorded separately from displayed methods, so hiding a method does not change the denominator. `--reference fixed` uses only the fixed allocations.

The plot displays quartiles and the median, a hollow white mean marker, and offset individual points. It uses a linear scale near zero and logarithmic scaling further away.

## Shared MC evaluations

MC estimates are indexed by checkpoint and actual prompt count. For two allocations within the same checkpoint, the standard error of their MSE difference is calculated from matched delete-block estimates:

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../figures/equations/paired-mc-error-dark.svg">
    <img src="../figures/equations/paired-mc-error-light.svg" alt="\widehat{\mathrm{SE}}(\widehat M_2-\widehat M_1) =\left\{\frac{J-1}{J}\sum_{j=1}^{J} \left(D_{(-j)}-\overline D\right)^2\right\}^{1/2}, \qquad D_{(-j)}=\widehat M_{2,(-j)}-\widehat M_{1,(-j)}.">
  </picture>
</p>

`mse.data.paired_mc_se` implements this calculation. These MC errors are conditional on the saved response pool; multiple estimation batches selecting the same allocation reuse the same MC result.

If a rule chooses an allocation absent from the cache, replay writes `missing_mc.json` and stops before aggregation. Evaluate those distinct allocations on independent gradient draws, append their MC records, and update the file checksums to extend coverage.

## Using another snapshot

Supply a directory with the same three-file schema through `--data`. Estimation records use finite numeric arrays and unique `(checkpoint, B_e, G_e, replicate)` keys; MC records have unique `(checkpoint, prompt_count)` keys. Checkpoint indices address `manifest.checkpoints`. The covariance and exclusion conventions follow the definitions above.

The manifest defines each named rule by its `method` (`biased`, `debiased`, or `pessimistic`), optional label and colour, and, for pessimistic selection, its confidence level, quantile distribution, clipping flag, and optional floor constants. `display_methods` and `reference_methods` specify the two method lists. `allocation.integer_targets` and `target_prompt_counts` encode the executable projection, while `candidates` supplies each distinct allocation's prompt count, effective group size, and loss weights. This keeps the replay geometry identical to the geometry evaluated by MC.

Generate estimates and covariance with the same streaming estimators used by training, then compute the MC sample covariance trace for each distinct selected allocation. Store the scalar MC estimates and their matched delete-block values; the replay and plotting stages run on CPU.
