"""Select an executable allocation using the gradient-risk standard error.

The jackknife covariance already includes the estimation batch size: do not
divide its standard errors by sqrt(B) again. Clipping changes the estimated
linear term, not the covariance estimated from the original corrected moments.
"""
import math
from statistics import NormalDist

import numpy as np

from verl.trainer.ppo.allocation import candidate_grid


def penalty_multiplier(quantile, distribution="normal", groups=None):
    if not 0.5 <= quantile < 1:
        raise ValueError("quantile must lie in [0.5, 1)")
    if distribution == "normal":
        return NormalDist().inv_cdf(quantile)
    if distribution == "student_t":
        if groups is None or isinstance(groups, bool) or int(groups) != groups or groups < 3:
            raise ValueError("Student-t requires at least three jackknife groups")
        from scipy.stats import t
        return float(t.ppf(quantile, df=int(groups) - 1))
    raise ValueError("distribution must be normal or student_t")


def select(coeff, covariance, *, quantile, previous_g, budget, lower, upper,
           dp_size=1, clip_negative_c1=True, distribution="normal", groups=None):
    a_signed = float(coeff["c1_unbiased_hat"])
    c = float(coeff["c3_unbiased_hat"])
    a = max(a_signed, 0.) if clip_negative_c1 else a_signed
    cov = np.asarray(covariance, dtype=np.float64)
    if cov.shape != (2, 2) or not np.isfinite(cov).all() or not all(
            map(math.isfinite, (a_signed, c, previous_g))):
        raise ValueError("Nonfinite coefficients or malformed covariance")
    scale = max(float(np.max(np.abs(cov))), 1e-300)
    if not np.allclose(cov, cov.T, rtol=1e-10, atol=1e-12 * scale):
        raise ValueError("Asymmetric covariance")
    eig, vec = np.linalg.eigh((cov + cov.T) / 2)
    if eig[0] < -1e-10 * scale:
        raise ValueError("Covariance is not positive semidefinite")
    psd_clipped = bool(eig[0] < 0)
    cov = (vec * np.maximum(eig, 0)) @ vec.T
    s1, s3 = map(float, np.sqrt(np.maximum(np.diag(cov), 0)))
    z = penalty_multiplier(quantile, distribution, groups)
    normalizer = max(abs(a), abs(c), s1, s3, 1e-300)
    v = cov / normalizer / normalizer
    candidates = candidate_grid(budget, lower=lower, upper=upper, dp_size=dp_size)
    for row in candidates:
        w = np.array([row["a1"], row["a3"]])
        estimate = row["a1"] * (a / normalizer) + row["a3"] * (c / normalizer)
        se = math.sqrt(max(0., float(w @ v @ w)))
        row.update(estimate=estimate * normalizer, standard_error=se * normalizer,
                   objective=(estimate + z * se) * normalizer)
    zero = a == c == s1 == s3 == 0
    if zero:
        chosen = min(candidates, key=lambda x: abs(x["applied_g"] - previous_g))
    else:
        chosen = min(candidates, key=lambda x: (
            x["objective"], abs(x["applied_g"] - previous_g), x["applied_g"]))
    return dict(**chosen, branch="zero_signal_keep_previous" if zero else "pessimistic",
                quantile=quantile, quantile_distribution=distribution, z=z,
                c1=a, c1_signed=a_signed, c3=c, se1=s1, se3=s3,
                clip_negative_c1=bool(clip_negative_c1), clipping_triggered=bool(a_signed < 0 and clip_negative_c1),
                covariance13=float(cov[0, 1]), covariance_psd_roundoff_clipped=psd_clipped,
                candidates=candidates,
                interpretation="Pointwise quantile penalty; not simultaneous confidence coverage")
