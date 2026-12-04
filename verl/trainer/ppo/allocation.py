"""Use the production fractional allocator for both selection and training."""
import math
from types import SimpleNamespace


def allocation(target, previous, budget, dp_size, lower, upper):
    from verl.trainer.ppo.adaptive_g import AdaptiveGController
    from verl.utils.group_allocation import group_size_counts
    proxy = SimpleNamespace(fractional=True, fractional_target='integer',
        min_group_size=float(lower), max_group_size=float(upper), response_budget=int(budget),
        dp_size=int(dp_size), current_group_size=previous)
    applied = AdaptiveGController.project_group_size(proxy, float(target))
    count = round(budget / applied)
    sizes = group_size_counts(budget, count)
    assert count % dp_size == 0 and sum(sizes) == budget
    assert min(sizes) >= lower and max(sizes) <= upper
    return dict(target_g=float(target), applied_g=budget/count, prompt_count=count,
        a1=sum(g*g for g in sizes)/budget, a3=sum(g/(g-1) for g in sizes)/budget,
        low_group=min(sizes), high_groups=sum(g>min(sizes) for g in sizes),
        response_budget=budget, dp_size=dp_size)


def candidate_grid(budget, lower, upper, dp_size=1):
    if lower < 2 or upper < lower or budget < 2 or dp_size < 1:
        raise ValueError("Require 2 <= lower <= upper and positive budget and DP size")
    rows = {}
    for target in range(lower, upper+1):
        row = allocation(target, previous=lower, budget=budget, dp_size=dp_size, lower=lower, upper=upper)
        rows.setdefault(row['prompt_count'], row)
    return list(rows.values())
