"""Re-evaluate allocation rules on saved batches and independent MC estimates.

The executable target map is part of the snapshot, so CPU replay uses the
same allocation geometry as the gradient measurements.
"""
from statistics import NormalDist

import numpy as np


class MissingMC(ValueError):
    def __init__(self, records):
        super().__init__(f"Missing MC for {len(records)} checkpoint/allocation pairs")
        self.records = records


def select(manifest, estimates, rule):
    """Return actual prompt counts, one per estimation batch."""
    config = manifest["allocation"]
    method = rule["method"]
    low, high = config["lower"], config["upper"]
    if method in ("biased", "debiased"):
        moments = estimates[method]
        a, c = moments[:, 0], moments[:, 2]
        valid = (a > 0) & (c >= 0 if method == "biased" else c > 0)
        target = np.full(len(a), float(high))
        target[valid] = np.clip(1 + np.sqrt(c[valid] / a[valid]), low, high)
        # The production projection compares the two neighbouring integers
        # using g + (target - 1)^2/(g - 1), before applying the saved target map.
        lower = np.floor(target).astype(int)
        upper = np.minimum(lower + 1, high)
        score_low = lower + (target - 1) ** 2 / (lower - 1)
        score_high = upper + (target - 1) ** 2 / (upper - 1)
        integer = np.where(score_low <= score_high, lower, upper)
        mapping = dict(zip(config["integer_targets"], config["target_prompt_counts"]))
        return np.asarray([mapping[int(g)] for g in integer], dtype=np.int32)
    if method != "pessimistic":
        raise ValueError("Method must be biased, debiased or pessimistic")
    q = float(rule["confidence"])
    if not .5 <= q < 1:
        raise ValueError("Confidence must lie in [0.5, 1)")
    distribution = rule.get("distribution", "normal")
    if distribution == "normal":
        k = np.full(len(estimates["checkpoint"]), NormalDist().inv_cdf(q))
    elif distribution == "student_t":
        from scipy.stats import t
        k = t.ppf(q, estimates["jackknife_groups"] - 1)
    else:
        raise ValueError("Distribution must be normal or student_t")
    floor_a, floor_b = float(rule.get("floor_a", 0.)), float(rule.get("floor_b", 0.))
    if not np.isfinite([floor_a, floor_b]).all() or min(floor_a, floor_b) < 0:
        raise ValueError("Floor constants must be finite and nonnegative")
    cov = estimates["covariance"][:, [0, 2]][:, :, [0, 2]]
    scale = np.maximum(np.max(np.abs(cov), axis=(1, 2)), 1e-300)
    if np.any(np.max(np.abs(cov - cov.transpose(0, 2, 1)), axis=(1, 2)) > 1e-10 * scale):
        raise ValueError("Asymmetric jackknife covariance")
    eig, vectors = np.linalg.eigh((cov + cov.transpose(0, 2, 1)) / 2)
    if np.any(eig[:, 0] < -1e-10 * scale):
        raise ValueError("Jackknife covariance is not positive semidefinite")
    cov = (vectors * np.maximum(eig, 0)[:, None, :]) @ vectors.transpose(0, 2, 1)
    candidates = sorted(config["candidates"], key=lambda x: (
        abs(x["effective_g"] - config["previous_g"]), x["effective_g"]))
    weights = np.array([[row["w1"], row["w3"]] for row in candidates])
    moments = estimates["debiased"][:, [0, 2]].copy()
    if rule.get("clip", True):
        moments[:, 0] = np.maximum(moments[:, 0], 0)
    sigma = np.sqrt(np.maximum(0, np.einsum("ai,nij,aj->na", weights, cov, weights)))
    floor = np.maximum(floor_a / (estimates["G_e"] * np.sqrt(estimates["B_e"])),
                       floor_b / estimates["B_e"])
    slope = np.maximum(floor - np.sqrt(cov[:, 0, 0]), 0)
    objective = moments @ weights.T + k[:, None] * (sigma + slope[:, None] * weights[:, 0])
    counts = np.asarray([row["prompt_count"] for row in candidates], dtype=np.int32)
    return counts[np.argmin(objective, axis=1)]


def evaluate(manifest, estimates, mc, rules=None, methods=None, reference="best", reference_methods=None):
    """Average before minimising the reference; keep the same batches for all rules."""
    rules = manifest["rules"] if rules is None else rules
    methods = manifest["display_methods"] if methods is None else methods
    reference_methods = manifest["reference_methods"] if reference_methods is None else reference_methods
    if reference not in ("best", "fixed"):
        raise ValueError("Reference must be best or fixed")
    if not methods or len(methods) != len(set(methods)):
        raise ValueError("Select a nonempty, distinct list of methods")
    names = list(dict.fromkeys([*methods, *(reference_methods if reference == "best" else [])]))
    unknown = set(names) - set(rules)
    if unknown:
        raise ValueError(f"Unknown rules: {sorted(unknown)}")
    kept = np.flatnonzero(~estimates["excluded"])
    e = {key: value[kept] for key, value in estimates.items()}
    lookup = {(int(cp), int(count)): i for i, (cp, count) in enumerate(zip(mc["checkpoint"], mc["prompt_count"]))}
    choices = np.column_stack([select(manifest, e, rules[name]) for name in names])
    mc_index = np.full(choices.shape, -1, dtype=int)
    missing = {}
    for j, name in enumerate(names):
        for i, (cp, count) in enumerate(zip(e["checkpoint"], choices[:, j])):
            key = int(cp), int(count)
            mc_index[i, j] = lookup.get(key, -1)
            if key not in lookup:
                missing.setdefault(key, set()).add(name)
    fixed = {}
    for cp in np.unique(e["checkpoint"]):
        values = []
        for count in manifest["fixed_prompt_counts"]:
            index = lookup.get((int(cp), int(count)))
            if index is None:
                missing.setdefault((int(cp), int(count)), set()).add("fixed reference")
            else:
                values.append(float(mc["mse"][index]))
        if values:
            fixed[int(cp)] = min(values)
    if missing:
        raise MissingMC([dict(checkpoint=manifest["checkpoints"][cp], prompt_count=count,
                              methods=sorted(affected)) for (cp, count), affected in sorted(missing.items())])
    mse = mc["mse"][mc_index]
    cells = []
    denominator = np.empty(len(kept))
    reference_columns = [names.index(name) for name in reference_methods] if reference == "best" else []
    for cp, b, g in np.unique(np.column_stack([e[k] for k in ("checkpoint", "B_e", "G_e")]), axis=0):
        mask = (e["checkpoint"] == cp) & (e["B_e"] == b) & (e["G_e"] == g)
        means = mse[mask].mean(axis=0)
        den = min(fixed[int(cp)], *means[reference_columns]) if reference_columns else fixed[int(cp)]
        denominator[mask] = den
        cells.append(dict(checkpoint=manifest["checkpoints"][cp], B_e=int(b), G_e=int(g),
                          repetitions=int(mask.sum()), denominator=float(den),
                          mean_mse={name: float(means[j]) for j, name in enumerate(names)},
                          relative_excess_percent={name: float(100 * (means[j] / den - 1)) for j, name in enumerate(names)}))
    result = dict(schema="gradient-mse-replay-v1", rules=rules, methods=methods,
                  evaluated_methods=names, reference=reference, reference_methods=reference_methods,
                  checkpoints=manifest["checkpoints"], retained=len(kept), excluded=int(estimates["excluded"].sum()),
                  cells=cells, input_files=manifest["files"],
                  mc_pairing=manifest["mc_pairing"],
                  aggregation="Average estimation replicates within each checkpoint/cell before taking the reference minimum.")
    records = {key: e[key] for key in ("checkpoint", "B_e", "G_e", "replicate")}
    records.update(prompt_count=choices, mse=mse, mc_index=mc_index, denominator=denominator,
                   relative_excess_percent=100 * (mse / denominator[:, None] - 1))
    return result, records
