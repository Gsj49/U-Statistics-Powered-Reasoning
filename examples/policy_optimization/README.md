# Policy optimization example

Use the adaptive allocation components with your own VERL task configuration. The [configuration group](allocation/adaptive.yaml) connects independent estimation, grouped jackknife, group-size selection, and the batch sampler.

## Configure a task

Start with a working VERL RLOO configuration for your model, dataset, reward function, optimizer, and FSDP/FSDP2 deployment. Add an `allocation` section with the fields below. Each `???` is a required value supplied by your application:

```yaml
allocation:
  budget: ???             # responses per training update
  lower: ???              # smallest candidate group size
  upper: ???              # largest candidate group size
  prompts: ???            # prompts in an independent estimation batch
  completions: ???        # responses per estimation prompt
  update_steps: ???       # increasing list starting at 0
  confidence: ???         # quantile level for the penalty
  jackknife_groups: ???   # equally sized delete-groups
  dp_size: ???            # number of data-parallel ranks
  parameter_layers: ???  # last transformer layers used for score statistics
  data_seed: ???          # separate estimation-prompt sampling stream
```

The configuration group uses `pessimistic` selection, clips negative corrected estimates of the denominator, and uses normal quantiles. Set `allocation.method=biased` or `allocation.method=debiased` for the plug-in rules; set `allocation.quantile_distribution=student_t` for the grouped-jackknife Student-$t$ penalty. The confidence level is supplied by the application.

Estimation requires at least three completions per prompt. The prompt count must be divisible by the jackknife-group count. The current distributed observer supports one, two, or four data-parallel ranks, with an equal number of prompts and jackknife groups on each rank and at least three jackknife groups per rank. Set `dp_size` to the actor's actual data-parallel size, and ensure the response budget and candidate bounds permit the corresponding prompt counts. Update steps start at zero and precede the final training update.

The example evaluates all linear parameter coordinates in the requested final transformer layers, excluding the language-model head. Both moment accumulators use this same parameter subset. Score microbatches contain one completion; adjust `trainer.ghost_score.probe_group_size` to a divisor of `completions` to use larger microbatches. The task supplies `actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu`, even when ordinary training uses dynamic batching.

## Launch

From the repository root, point to your task configuration directory and its YAML filename without the extension:

```bash
python -m verl.trainer.main_ppo \
  --config-path "$TASK_CONFIG_DIR" \
  --config-name "$TASK_CONFIG_NAME" \
  --config-dir "$PWD/examples/policy_optimization" \
  +allocation@_global_=adaptive
```

Use an absolute path for `TASK_CONFIG_DIR`. The task configuration keeps its usual VERL defaults and Hydra search path. For example, a configuration inheriting from `ppo_trainer` can include:

```yaml
defaults:
  - ppo_trainer
  - _self_

hydra:
  searchpath:
    - pkg://verl.trainer.config
```

Append `--cfg job --resolve` to the launch command to inspect the composed configuration without starting training. Hydra displays any required values that still need to be supplied as `???`.

The overlay sets the RLOO score-estimation requirements, including sequence-level loss aggregation, one on-policy epoch, and the engine worker path. Model and data paths, optimization settings, generation options, training random streams, output directories, evaluation, and cluster launch are configured in your task configuration. The first estimation batch selects the initial training allocation; `rollout.n` only initializes the sampler before that selection and must be at least two.

## Allocation records

Each update saves the estimated moments, signed jackknife covariance, selection diagnostics, and chosen allocation under `trainer.default_local_dir/allocation_updates`. The selected allocation updates the training sampler while keeping the response budget fixed. Independent estimation does not advance the training iterator or take an optimizer step.

For direct use of precomputed statistics, see the [selection interface](../../README.md#selection-interface). For offline comparison with independent MC gradient draws, see [Gradient MSE on CPU](../../README.md#gradient-mse-on-cpu).
