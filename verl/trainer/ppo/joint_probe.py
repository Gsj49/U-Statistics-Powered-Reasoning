from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from statistics import median
from typing import Any, Mapping, Sequence


@dataclass(frozen=True)
class JointProbeSettings:
    """Configuration for periodic probe-only estimation of c0--c3."""

    enabled: bool = False
    rounds: int = 1
    num_groups: int = 2
    aggregation: str = "mean"
    round_replacement: bool = False
    sketch_seed_stride: int = 104729
    backward_mode: str = "separate"
    streaming_pool: bool = False

    @classmethod
    def from_mapping(cls, cfg: Mapping[str, Any] | None) -> "JointProbeSettings":
        if cfg is None:
            return cls()
        estimator_mode = str(cfg.get("estimator_mode", "hybrid")).strip().lower()
        enabled = estimator_mode == "joint_probe"
        if estimator_mode not in {"hybrid", "joint_probe"}:
            raise ValueError(
                "trainer.ghost_score.estimator_mode must be one of hybrid/joint_probe, "
                f"got {estimator_mode!r}."
            )
        settings = cls(
            enabled=enabled,
            rounds=int(cfg.get("probe_rounds", 1)),
            num_groups=int(cfg.get("probe_num_groups", 2)),
            aggregation=str(cfg.get("probe_round_aggregation", "mean")).strip().lower(),
            round_replacement=bool(cfg.get("probe_round_replacement", False)),
            sketch_seed_stride=int(cfg.get("probe_sketch_seed_stride", 104729)),
            backward_mode=str(cfg.get("probe_backward_mode", "separate")).strip().lower(),
            streaming_pool=bool(cfg.get("probe_streaming_pool", False)),
        )
        settings.validate()
        return settings

    def validate(self) -> None:
        if self.rounds < 1:
            raise ValueError(f"joint probe requires probe_rounds >= 1, got {self.rounds}.")
        if self.num_groups < 2:
            raise ValueError(
                "joint probe requires probe_num_groups >= 2 because c1 is a between-prompt variance, "
                f"got {self.num_groups}."
            )
        if self.aggregation not in {"mean", "median"}:
            raise ValueError(
                "joint probe probe_round_aggregation must be one of mean/median, "
                f"got {self.aggregation!r}."
            )
        if self.sketch_seed_stride < 0:
            raise ValueError(
                "joint probe probe_sketch_seed_stride must be non-negative, "
                f"got {self.sketch_seed_stride}."
            )
        if self.backward_mode not in {"shared", "separate"}:
            raise ValueError(
                "joint probe probe_backward_mode must be one of shared/separate, "
                f"got {self.backward_mode!r}."
            )


def aligned_probe_group_count(*, requested: int, available: int, dp_size: int) -> int:
    """Largest requested group count that keeps complete prompt groups on every DP rank."""

    if requested < 1 or available < 1 or dp_size < 1:
        return 0
    count = min(int(requested), int(available))
    return (count // int(dp_size)) * int(dp_size)


def aligned_probe_micro_batch_size(*, group_size: int, requested_shard_size: int) -> int:
    """Choose a positive per-rank micro-batch that never crosses a prompt boundary."""

    if group_size < 2:
        raise ValueError(f"joint probe requires group_size > 1, got {group_size}.")
    shard_size = max(1, min(int(requested_shard_size), int(group_size)))
    if group_size % shard_size == 0:
        return shard_size
    return math.gcd(int(group_size), shard_size)


def homogeneous_probe_group_size(
    *,
    group_sizes: Sequence[int],
    target_group_size: float,
    dp_size: int,
    min_group_size: int = 3,
) -> int:
    """Choose the largest DP-aligned homogeneous stratum from a fractional batch.

    The finite-G correction is applied only within this stratum.  The corrected
    c-statistics are population quantities, so floor/ceil strata must not be
    pooled before correction.
    """

    if dp_size < 1:
        raise ValueError(f"joint probe requires dp_size >= 1, got {dp_size}.")
    counts = Counter(int(group_size) for group_size in group_sizes if int(group_size) >= min_group_size)
    minimum_groups = max(2, int(dp_size))
    candidates = []
    for group_size, count in counts.items():
        aligned_count = (int(count) // int(dp_size)) * int(dp_size)
        if aligned_count >= minimum_groups:
            candidates.append((group_size, aligned_count))
    if not candidates:
        raise ValueError(
            "joint probe found no DP-aligned homogeneous group-size stratum with "
            f"G >= {min_group_size}; observed={dict(sorted(counts.items()))}, dp_size={dp_size}."
        )
    group_size, _ = max(
        candidates,
        key=lambda item: (item[1], -abs(float(item[0]) - float(target_group_size)), -item[0]),
    )
    return int(group_size)


def apply_unbiased_c_correction(
    *,
    group_size: int,
    c0_tilde_hat: float,
    c1_raw_hat: float,
    c2_hat: float,
    c3_hat: float,
) -> dict[str, float]:
    """Apply the paper's finite-(B,G) correction to one coherent probe snapshot."""

    if group_size <= 2:
        return {
            "c1_unbiased_hat": float("nan"),
            "c2_unbiased_hat": float("nan"),
            "c3_unbiased_hat": float("nan"),
        }
    values = (c0_tilde_hat, c1_raw_hat, c2_hat, c3_hat)
    if not all(math.isfinite(float(value)) for value in values):
        return {
            "c1_unbiased_hat": float("nan"),
            "c2_unbiased_hat": float("nan"),
            "c3_unbiased_hat": float("nan"),
        }

    g = float(group_size)
    quad = g * g - 2.0 * g + 2.0
    denom_c1 = g * quad
    denom_c23 = g * g * (g - 2.0) * quad
    c0 = float(c0_tilde_hat)
    c1 = float(c1_raw_hat)
    c2 = float(c2_hat)
    c3 = float(c3_hat)

    c1_unbiased_hat = (((g - 1.0) ** 2) * (g * c1 - c2) - g * c0) / denom_c1
    c2_unbiased_hat = (
        (g**4 - 2.0 * g * g + 2.0 * g) * (c0 + c1)
        + (g**5 - 4.0 * g**4 + 7.0 * g**3 - 8.0 * g * g + 6.0 * g - 2.0) * c2
        + (-g**4 + 2.0 * g**3 - 2.0 * g * g) * c3
    ) / denom_c23
    c3_unbiased_hat = (
        (g - 1.0)
        * (
            g**4 * c3
            - 2.0 * g**3 * (c0 + c1 + c2 + c3)
            + 2.0 * g * g * (c0 + c1 + 3.0 * c2 + c3)
            - 2.0 * g * (c0 + c1 + 3.0 * c2)
            + 2.0 * c2
        )
    ) / denom_c23
    return {
        "c1_unbiased_hat": c1_unbiased_hat,
        "c2_unbiased_hat": c2_unbiased_hat,
        "c3_unbiased_hat": c3_unbiased_hat,
    }


def pooled_sketch_c1_from_sufficient_stats(
    *,
    sum_vec_sq: float,
    sum_sq: float,
    count: float,
    eps: float,
) -> dict[str, float]:
    """Compute one equal-weight c0/c1 estimate from streamed sketch sufficient statistics.

    All chunks must use the same sketch coordinates.  ``sum_vec_sq`` is the
    squared norm of the sum of the per-prompt sketch vectors across every
    chunk, while ``sum_sq`` is the corresponding sum of squared norms.
    """

    values = (sum_vec_sq, sum_sq, count, eps)
    if not all(math.isfinite(float(value)) for value in values) or count < 2.0 or eps < 0.0:
        return {
            "c0_tilde_hat": float("nan"),
            "c1_base_hat": float("nan"),
        }
    count_float = float(count)
    c0_hat = float(sum_vec_sq) / (count_float * count_float)
    c1_base_hat = (float(sum_sq) - count_float * c0_hat) / (count_float - 1.0)
    c0_tilde_hat = c0_hat - c1_base_hat / count_float
    return {
        "c0_tilde_hat": c0_tilde_hat,
        "c1_base_hat": c1_base_hat,
    }


def aggregate_probe_rounds(
    round_metrics: Sequence[Mapping[str, float]],
    *,
    aggregation: str,
) -> dict[str, float]:
    """Aggregate already corrected rounds from one policy snapshot."""

    if aggregation not in {"mean", "median"}:
        raise ValueError(f"Unsupported joint probe aggregation: {aggregation!r}.")
    if not round_metrics:
        return {"joint_probe/rounds_completed": 0.0}

    output: dict[str, float] = {"joint_probe/rounds_completed": float(len(round_metrics))}
    keys = sorted(set().union(*(metrics.keys() for metrics in round_metrics)))
    for key in keys:
        values = [float(metrics[key]) for metrics in round_metrics if key in metrics]
        values = [value for value in values if math.isfinite(value)]
        if not values:
            output[key] = float("nan")
        elif aggregation == "median":
            output[key] = float(median(values))
        else:
            output[key] = float(sum(values) / len(values))
    return output
