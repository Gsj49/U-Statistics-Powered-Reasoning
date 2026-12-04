"""Public selection interface: pessimistic, biased, and debiased only."""
import math
import numpy as np

from verl.trainer.ppo.allocation import allocation
from verl.trainer.ppo.pessimistic import select

METHODS = ("pessimistic", "biased", "debiased")


def choose(coeff, method="pessimistic", covariance=None, previous=None, quantile=None, settings=None):
    settings = settings or {}
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got {method!r}")
    missing = [key for key in ("budget", "lower", "upper") if key not in settings]
    if missing or previous is None:
        raise ValueError("Supply previous and allocation settings: budget, lower, upper")
    budget, dp = int(settings["budget"]), int(settings.get("dp_size", 1))
    low, high = int(settings["lower"]), int(settings["upper"])
    if low < 2 or high < low or budget < 2 or dp < 1:
        raise ValueError("Require 2 <= lower <= upper and positive budget and DP size")
    if method == "pessimistic":
        if covariance is None:
            raise ValueError("Pessimistic selection requires the same-batch jackknife covariance")
        if quantile is None or "jackknife_groups" not in settings:
            raise ValueError("Supply quantile and the number of jackknife_groups")
        cov = np.asarray(covariance, dtype=np.float64)
        # Streaming accumulator order: (corrected c1, correction of c1, corrected c3).
        if cov.shape == (3, 3):
            cov = cov[np.ix_([0, 2], [0, 2])]
        rule = select(coeff, cov, quantile=quantile, previous_g=previous, budget=budget,
                      dp_size=dp, lower=low, upper=high,
                      clip_negative_c1=settings.get("clip_negative_c1", True),
                      distribution=settings.get("quantile_distribution", "normal"),
                      groups=settings["jackknife_groups"])
        return dict(method=method, branch=rule["branch"],
                    **allocation(rule["target_g"], previous, budget, dp, low, high),
                    quantile=quantile, pessimistic=rule)
    keys = ("c1raw", "c3raw") if method == "biased" else ("c1_unbiased_hat", "c3_unbiased_hat")
    a, c = (float(coeff[key]) for key in keys)
    if not all(map(math.isfinite, (a, c, previous))):
        raise ValueError("Nonfinite coefficient or previous allocation")
    if a <= 0 or (c < 0 if method == "biased" else c <= 0):
        target, branch = float(high), "nonpositive_coefficient_max"
    else:
        target, branch = min(high, max(low, 1 + math.sqrt(c / a))), method
    return dict(method=method, branch=branch,
                **allocation(target, previous, budget, dp, low, high))
