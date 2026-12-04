"""Coherent controller history owned only by completed joint probes."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Mapping


@dataclass
class JointProbeEMA:
    values: dict[str, float] = field(default_factory=dict)
    last_input: dict[str, float] = field(default_factory=dict)
    updates: int = 0
    last_probe_step: int | None = None
    source_debiased: bool | None = None
    beta: float | None = None
    snapshot_valid: bool = False

    def update(self, coefficients: Mapping[str, float], *, step: int,
               beta: float, source_debiased: bool) -> bool:
        if not math.isfinite(beta) or not 0.0 <= beta < 1.0:
            raise ValueError(f"joint-probe EMA beta must be in [0,1), got {beta}")
        keys = ("c1", "c2", "c3")
        if not all(k in coefficients and math.isfinite(float(coefficients[k])) for k in keys):
            # Do not silently combine a new partial snapshot with old coefficients.
            self.snapshot_valid = False
            return False
        current = {k: float(coefficients[k]) for k in keys}
        if self.values and (self.source_debiased != source_debiased or self.beta != beta):
            raise ValueError("Cannot mix raw/debiased sources or EMA beta within one joint-probe history")
        if self.last_probe_step is not None and step <= self.last_probe_step:
            if step == self.last_probe_step and current == self.last_input:
                self.snapshot_valid = True
                return False  # A repeated consumer cannot advance history twice.
            raise ValueError("Joint-probe history requires increasing probe steps")
        self.values = {k: current[k] if not self.values else beta*self.values[k] + (1-beta)*current[k]
                       for k in keys}
        self.last_input = current
        self.last_probe_step = int(step)
        self.source_debiased = bool(source_debiased)
        self.beta = float(beta)
        self.updates += 1
        self.snapshot_valid = True
        return True

    def state_dict(self) -> dict[str, Any]:
        return {"version": 1, "values": dict(self.values), "last_input": dict(self.last_input),
                "updates": self.updates, "last_probe_step": self.last_probe_step,
                "source_debiased": self.source_debiased, "beta": self.beta,
                "snapshot_valid": self.snapshot_valid}

    def load_state_dict(self, state: Mapping[str, Any], *, beta: float, source_debiased: bool) -> None:
        if state.get("version") != 1:
            raise ValueError("Unsupported joint-probe history version")
        values, last_input = dict(state["values"]), dict(state["last_input"])
        updates = int(state["updates"])
        if updates:
            if state["source_debiased"] != source_debiased or state["beta"] != beta:
                raise ValueError("Checkpoint joint-probe history does not match beta/debias configuration")
            if set(values) != {"c1", "c2", "c3"} or set(last_input) != set(values):
                raise ValueError("Incomplete checkpoint joint-probe coefficient tuple")
            if not all(math.isfinite(float(x)) for x in (*values.values(), *last_input.values())):
                raise ValueError("Nonfinite checkpoint joint-probe history")
            if state["last_probe_step"] is None:
                raise ValueError("Missing checkpoint joint-probe step")
        elif values or last_input:
            raise ValueError("Uninitialized checkpoint history cannot contain coefficients")
        if updates < 0:
            raise ValueError("Negative joint-probe history update count")
        self.values = {k: float(v) for k,v in values.items()}
        self.last_input = {k: float(v) for k,v in last_input.items()}
        self.updates = updates
        self.last_probe_step = state["last_probe_step"]
        self.source_debiased = state["source_debiased"]
        self.beta = state["beta"]
        self.snapshot_valid = bool(state["snapshot_valid"])

