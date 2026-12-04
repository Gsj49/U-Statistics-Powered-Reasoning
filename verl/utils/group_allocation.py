"""Helpers for realizing a fractional group size under a fixed response budget.

A continuous target group size G is realized by choosing an integer prompt
batch size B ~= budget / G and splitting the budget into B groups whose sizes
are the two integers adjacent to budget / B (floor/ceil mix). Because the
per-group variance contribution is convex in the group size, this balanced
mix is the variance-optimal integer allocation for a given B.
"""

from __future__ import annotations

import math


def fractional_prompt_batch_size(
    response_budget: int,
    group_size: float,
    *,
    min_group_size: int = 2,
    dp_size: int = 1,
) -> int:
    """Integer prompt batch size realizing ``group_size`` under the budget.

    The result B satisfies: B is a positive multiple of ``dp_size`` and every
    group has at least ``min_group_size`` responses (i.e. B <= budget // min_group_size).
    """
    response_budget = int(response_budget)
    min_group_size = max(2, int(min_group_size))
    dp_size = max(1, int(dp_size))
    if response_budget < min_group_size * dp_size:
        raise ValueError(
            f"response_budget={response_budget} cannot host dp_size={dp_size} groups "
            f"of at least min_group_size={min_group_size} responses."
        )
    if not math.isfinite(group_size) or group_size <= 1.0:
        raise ValueError(f"group_size must be a finite value > 1, got {group_size}.")

    prompt_batch_size = int(round(response_budget / float(group_size)))
    max_prompt_batch_size = (response_budget // min_group_size) // dp_size * dp_size
    # Round to the nearest feasible multiple of dp_size.
    prompt_batch_size = int(round(prompt_batch_size / dp_size)) * dp_size
    prompt_batch_size = min(max(prompt_batch_size, dp_size), max_prompt_batch_size)
    return prompt_batch_size


def group_size_counts(response_budget: int, prompt_batch_size: int) -> list[int]:
    """Per-prompt response counts: a floor/ceil mix summing exactly to the budget."""
    response_budget = int(response_budget)
    prompt_batch_size = int(prompt_batch_size)
    if prompt_batch_size <= 0:
        raise ValueError(f"prompt_batch_size must be positive, got {prompt_batch_size}.")
    if response_budget < 2 * prompt_batch_size:
        raise ValueError(
            f"response_budget={response_budget} is too small for {prompt_batch_size} groups of size >= 2."
        )
    base = response_budget // prompt_batch_size
    remainder = response_budget - base * prompt_batch_size
    return [base + 1] * remainder + [base] * (prompt_batch_size - remainder)


def effective_group_size(response_budget: int, prompt_batch_size: int) -> float:
    """The realized (fractional) group size budget / B."""
    return float(response_budget) / float(prompt_batch_size)
