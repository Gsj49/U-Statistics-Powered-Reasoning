from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping


@dataclass(frozen=True)
class AdaptiveGHistoryConfig:
    mode: str = "ema"
    block_weight_scheme: str = "linear_recent"
    block_min_weight: float = 0.5
    block_history_decay: float = 0.0

    @classmethod
    def from_mapping(cls, cfg: Mapping[str, Any] | None) -> "AdaptiveGHistoryConfig":
        if cfg is None:
            return cls()

        mode = str(cfg.get("history_mode", "ema")).strip().lower()
        block_weight_scheme = str(cfg.get("block_weight_scheme", "linear_recent")).strip().lower()
        block_min_weight = float(cfg.get("block_min_weight", 0.5))
        block_history_decay = float(cfg.get("block_history_decay", 0.0))

        if mode not in {"ema", "block"}:
            raise ValueError(f"adaptive_g.history_mode must be one of ema/block, got {mode}.")
        if block_weight_scheme not in {"uniform", "linear_recent"}:
            raise ValueError(
                "adaptive_g.block_weight_scheme must be one of uniform/linear_recent, "
                f"got {block_weight_scheme}."
            )
        if not (0.0 < block_min_weight <= 1.0):
            raise ValueError(
                "adaptive_g.block_min_weight must lie in (0, 1], "
                f"got {block_min_weight}."
            )
        if not (0.0 <= block_history_decay < 1.0):
            raise ValueError(
                "adaptive_g.block_history_decay must lie in [0, 1), "
                f"got {block_history_decay}."
            )
        return cls(
            mode=mode,
            block_weight_scheme=block_weight_scheme,
            block_min_weight=block_min_weight,
            block_history_decay=block_history_decay,
        )

    @property
    def uses_block(self) -> bool:
        return self.mode == "block"

    @property
    def uses_ema(self) -> bool:
        return self.mode == "ema"


def compute_block_step_weight(
    *,
    step_index: int,
    total_steps: int,
    history_cfg: AdaptiveGHistoryConfig,
) -> float:
    if total_steps <= 1:
        return 1.0
    if history_cfg.block_weight_scheme == "uniform":
        return 1.0
    clipped_index = min(max(step_index, 0), total_steps - 1)
    frac = float(clipped_index) / float(total_steps - 1)
    return history_cfg.block_min_weight + (1.0 - history_cfg.block_min_weight) * frac


def weighted_effective_count(weight_sum: float, weight_sq_sum: float, eps: float = 1e-12) -> float:
    if weight_sum <= eps or weight_sq_sum <= eps:
        return float("nan")
    return (weight_sum * weight_sum) / max(weight_sq_sum, eps)


def weighted_variance_denom(weight_sum: float, weight_sq_sum: float, eps: float = 1e-12) -> float:
    if weight_sum <= eps:
        return float("nan")
    denom = weight_sum - (weight_sq_sum / max(weight_sum, eps))
    if denom <= eps:
        return float("nan")
    return denom


def weighted_mean_square_bias(weight_sum: float, weight_sq_sum: float, eps: float = 1e-12) -> float:
    if weight_sum <= eps:
        return float("nan")
    return weight_sq_sum / max(weight_sum * weight_sum, eps)


class ProbeBlockAccumulator:
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._group_size: int | None = None
        self._c2_sum = 0.0
        self._c2_weight = 0.0
        self._c2_raw_groups = 0.0
        self._c3_sum = 0.0
        self._c3_weight = 0.0
        self._c3_raw_valid_groups = 0.0
        self._probe_steps = 0

    def add(
        self,
        *,
        ghost_probe_metrics: Mapping[str, float],
        step_weight: float,
        group_size: int,
    ) -> None:
        if step_weight <= 0.0:
            return

        if self._group_size is None:
            self._group_size = int(group_size)
        elif int(group_size) != self._group_size:
            raise ValueError(
                "ProbeBlockAccumulator observed multiple runtime group sizes in one block: "
                f"{self._group_size} vs {group_size}."
            )

        c2_sum_hat = ghost_probe_metrics.get("ghost_probe/c2_sum_hat")
        c2_num_groups = ghost_probe_metrics.get("ghost_probe/c2_num_groups")
        if c2_sum_hat is not None and c2_num_groups is not None and float(c2_num_groups) > 0.0:
            self._c2_sum += step_weight * float(c2_sum_hat)
            self._c2_weight += step_weight * float(c2_num_groups)
            self._c2_raw_groups += float(c2_num_groups)

        c3_sum_hat = ghost_probe_metrics.get("ghost_probe/c3_sum_hat")
        c3_num_valid_groups = ghost_probe_metrics.get("ghost_probe/c3_num_valid_groups")
        if c3_sum_hat is not None and c3_num_valid_groups is not None and float(c3_num_valid_groups) > 0.0:
            self._c3_sum += step_weight * float(c3_sum_hat)
            self._c3_weight += step_weight * float(c3_num_valid_groups)
            self._c3_raw_valid_groups += float(c3_num_valid_groups)

        self._probe_steps += 1

    def has_data(self) -> bool:
        return self._c2_weight > 0.0 or self._c3_weight > 0.0

    def finalize(self) -> dict[str, float]:
        metrics: dict[str, float] = {
            "ghost_probe/probe_block_steps": float(self._probe_steps),
            "ghost_probe/c2_raw_num_groups": float(self._c2_raw_groups),
            "ghost_probe/c2_weight_total": float(self._c2_weight),
            "ghost_probe/c3_raw_num_valid_groups": float(self._c3_raw_valid_groups),
            "ghost_probe/c3_weight_total": float(self._c3_weight),
        }
        if self._c2_weight > 0.0:
            metrics["ghost_probe/c2_hat"] = self._c2_sum / self._c2_weight
        else:
            metrics["ghost_probe/c2_hat"] = float("nan")

        if self._c3_weight > 0.0:
            metrics["ghost_probe/c3_hat"] = self._c3_sum / self._c3_weight
        else:
            metrics["ghost_probe/c3_hat"] = float("nan")

        if self._c2_weight > 0.0:
            metrics["ghost_probe/c3_valid_group_ratio"] = self._c3_weight / self._c2_weight
        else:
            metrics["ghost_probe/c3_valid_group_ratio"] = float("nan")
        return metrics
