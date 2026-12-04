"""Portable numeric snapshots; importing this module does not import VERL."""
import hashlib
import json
from pathlib import Path

import numpy as np


def load(folder):
    folder = Path(folder)
    manifest = json.loads((folder / "manifest.json").read_text())
    if manifest["schema"] != "gradient-mse-statistics-v1":
        raise ValueError("Unsupported statistics schema")
    loaded = []
    for name in ("estimates.npz", "mc.npz"):
        path = folder / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != manifest["files"][name]:
            raise ValueError(f"Statistics checksum mismatch: {name}")
        with np.load(path, allow_pickle=False) as source:
            loaded.append({key: source[key] for key in source.files})
    estimates, mc = loaded
    n = len(estimates["checkpoint"])
    if estimates["biased"].shape != (n, 3) or estimates["debiased"].shape != (n, 3):
        raise ValueError("Expected three biased and corrected moments per estimation batch")
    if estimates["covariance"].shape != (n, 3, 3):
        raise ValueError("Expected covariance order (corrected c1, c1 correction, corrected c3)")
    if manifest["covariance_order"] != ["debiased_c1", "c1_correction", "debiased_c3"]:
        raise ValueError("Unsupported covariance order")
    for values in (estimates, mc):
        length = len(values["checkpoint"])
        if any(len(a) != length or not np.isfinite(a).all() for a in values.values()):
            raise ValueError("Inconsistent or nonfinite numeric records")
        cp = values["checkpoint"]
        if np.any(cp < 0) or np.any(cp >= len(manifest["checkpoints"])):
            raise ValueError("Invalid checkpoint index")
    keys = np.column_stack([estimates[k] for k in ("checkpoint", "B_e", "G_e", "replicate")])
    if len(np.unique(keys, axis=0)) != n:
        raise ValueError("Duplicate estimation batch")
    if len(np.unique(np.column_stack([mc["checkpoint"], mc["prompt_count"]]), axis=0)) != len(mc["mse"]):
        raise ValueError("Duplicate MC allocation")
    if not np.array_equal(estimates["excluded"], np.all(estimates["debiased"] == 0, axis=1)):
        raise ValueError("Exclusion flags do not match the declared all-zero rule")
    if np.any(mc["mse"] <= 0) or np.any(mc["se"] < 0) or np.any(mc["repetitions"] < 2):
        raise ValueError("Invalid MC estimate or repetition count")
    if mc["leave_block"].ndim != 2 or mc["leave_block"].shape[1] < 2:
        raise ValueError("At least two matched delete-block estimates are required")
    for b, k in zip(estimates["B_e"], estimates["jackknife_groups"]):
        if k < 3 or b % k:
            raise ValueError("Jackknife groups must partition the estimation prompts equally")
    return manifest, estimates, mc


def paired_mc_se(left, right):
    """SE of a contrast using aligned delete-block MC estimates."""
    difference = np.asarray(right) - np.asarray(left)
    blocks = difference.shape[-1]
    return np.sqrt((blocks - 1) / blocks * np.sum(
        (difference - difference.mean(axis=-1, keepdims=True)) ** 2, axis=-1))
