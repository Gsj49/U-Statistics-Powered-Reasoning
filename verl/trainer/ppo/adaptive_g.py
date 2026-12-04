from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from typing import Any

from omegaconf import DictConfig, OmegaConf

from verl.utils.adaptive_g_history import AdaptiveGHistoryConfig, compute_block_step_weight
from verl.utils.group_allocation import effective_group_size, fractional_prompt_batch_size


def _to_int_tuple(values: Any) -> tuple[int, ...]:
    if values is None:
        return ()
    if isinstance(values, (list, tuple)):
        return tuple(int(v) for v in values)
    container = OmegaConf.to_container(values, resolve=True)
    if container is None:
        return ()
    if not isinstance(container, list):
        raise ValueError(f"adaptive_g.candidate_group_sizes must be a list, got {type(container)!r}.")
    return tuple(int(v) for v in container)


def _parse_schedule_group_size(value: Any) -> "int | float":
    group_size = float(value)
    if group_size <= 1:
        raise ValueError(f"adaptive_g.fixed_schedule values must be > 1, got {group_size}.")
    if group_size.is_integer():
        return int(group_size)
    return group_size


def _parse_schedule_string(value: str) -> tuple[tuple[int, "int | float"], ...]:
    schedule_text = value.strip()
    if not schedule_text:
        return ()

    if schedule_text.startswith("{") and schedule_text.endswith("}"):
        schedule_text = schedule_text[1:-1]
    schedule_text = schedule_text.replace('"', "").replace("'", "").strip()
    if not schedule_text:
        return ()

    step_to_group_size: dict[int, int] = {}
    for item in schedule_text.split(","):
        item = item.strip()
        if not item:
            continue
        if ":" in item:
            step_raw, group_size_raw = item.split(":", 1)
        elif "=" in item:
            step_raw, group_size_raw = item.split("=", 1)
        else:
            raise ValueError(
                "adaptive_g.fixed_schedule string must look like '100:8,200:16' "
                f"or '100=8,200=16', got {value!r}."
            )
        step = int(step_raw.strip())
        group_size = _parse_schedule_group_size(group_size_raw.strip())
        if step < 0:
            raise ValueError(f"adaptive_g.fixed_schedule keys must be non-negative, got {step}.")
        step_to_group_size[step] = group_size
    return tuple(sorted(step_to_group_size.items()))


def _to_schedule_tuple(values: Any) -> tuple[tuple[int, "int | float"], ...]:
    if values is None:
        return ()
    if isinstance(values, str):
        return _parse_schedule_string(values)
    if isinstance(values, dict):
        container = values
    else:
        container = OmegaConf.to_container(values, resolve=True)
    if container is None:
        return ()
    if isinstance(container, str):
        return _parse_schedule_string(container)
    if not isinstance(container, dict):
        raise ValueError(f"adaptive_g.fixed_schedule must be a dict, got {type(container)!r}.")

    step_to_group_size: dict[int, int] = {}
    for step_raw, group_size_raw in container.items():
        step = int(step_raw)
        group_size = _parse_schedule_group_size(group_size_raw)
        if step < 0:
            raise ValueError(f"adaptive_g.fixed_schedule keys must be non-negative, got {step}.")
        step_to_group_size[step] = group_size
    return tuple(sorted(step_to_group_size.items()))


@dataclass
class AdaptiveGController:
    enabled: bool
    response_budget: int
    current_group_size: int | float
    micro_batch_size: int
    dp_size: int
    mode: str = "score_unbiased"
    update_unit: str = "step"
    update_interval: int = 1
    warmup_steps: int = 0
    epsilon: float = 1e-12
    negative_c1_fallback: str = "max"
    history: AdaptiveGHistoryConfig = field(default_factory=AdaptiveGHistoryConfig)
    valid_group_sizes: tuple[int, ...] = field(default_factory=tuple)
    fixed_schedule: tuple[tuple[int, int | float], ...] = field(default_factory=tuple)
    fractional: bool = False
    fractional_target: str = "integer"
    min_group_size: float = 2.0
    max_group_size: float | None = None
    batch_sampler: Any = None
    last_update_step: int = 0
    last_projected_group_size: int | float | None = None

    @classmethod
    def from_config(cls, config: DictConfig) -> "AdaptiveGController":
        adaptive_cfg = OmegaConf.select(config, "trainer.adaptive_g")
        enabled = bool(adaptive_cfg and adaptive_cfg.get("enable", False))

        default_group_size = int(config.actor_rollout_ref.rollout.n)
        initial_runtime_group_size: int | float = default_group_size
        default_prompt_batch_size = int(config.data.get("gen_batch_size", config.data.train_batch_size))
        response_budget = default_prompt_batch_size * default_group_size
        dp_size = int(config.trainer.nnodes) * int(config.trainer.n_gpus_per_node)
        if not enabled:
            return cls(
                enabled=False,
                response_budget=response_budget,
                current_group_size=default_group_size,
                micro_batch_size=default_group_size,
                dp_size=dp_size,
                valid_group_sizes=(default_group_size,),
            )
        micro_batch_size_cfg = OmegaConf.select(config, "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu")
        actor_use_dynamic_bsz_cfg = OmegaConf.select(config, "actor_rollout_ref.actor.use_dynamic_bsz")
        actor_use_dynamic_bsz = False if actor_use_dynamic_bsz_cfg is None else bool(actor_use_dynamic_bsz_cfg)

        update_interval = 1
        warmup_steps = 0
        epsilon = 1e-12
        mode = "score_unbiased"
        update_unit = "step"
        candidate_group_sizes: tuple[int, ...] = ()
        fixed_schedule: tuple[tuple[int, int | float], ...] = ()
        history = AdaptiveGHistoryConfig()
        negative_c1_fallback = "max"
        fractional = False
        fractional_target = "integer"

        if adaptive_cfg is not None:
            fractional = bool(adaptive_cfg.get("fractional_g", False))
            fractional_target = str(adaptive_cfg.get("fractional_target", "integer")).strip().lower()
            if fractional_target not in {"integer", "continuous"}:
                raise ValueError(
                    f"adaptive_g.fractional_target must be one of integer/continuous, got {fractional_target}."
                )
            response_budget = int(adaptive_cfg.get("response_budget", response_budget))
            update_interval = max(1, int(adaptive_cfg.get("update_interval", 1)))
            warmup_steps = max(0, int(adaptive_cfg.get("warmup_steps", 0)))
            epsilon = max(0.0, float(adaptive_cfg.get("epsilon", 1e-12)))
            mode = str(adaptive_cfg.get("mode", "score_unbiased")).strip().lower()
            update_unit = str(adaptive_cfg.get("update_unit", "step")).strip().lower()
            negative_c1_fallback = str(adaptive_cfg.get("negative_c1_fallback", "max")).strip().lower()
            candidate_group_sizes = _to_int_tuple(adaptive_cfg.get("candidate_group_sizes", None))
            fixed_schedule = _to_schedule_tuple(adaptive_cfg.get("fixed_schedule", None))
            history = AdaptiveGHistoryConfig.from_mapping(
                OmegaConf.to_container(adaptive_cfg, resolve=True) if adaptive_cfg is not None else None
            )
            if not fixed_schedule:
                fixed_schedule = _to_schedule_tuple(os.environ.get("ADAPTIVE_G_FIXED_SCHEDULE", ""))

        if mode not in {"score_unbiased", "fixed_schedule"}:
            raise ValueError(
                "adaptive_g.mode must be one of "
                f"score_unbiased/fixed_schedule, got {mode}."
            )
        ghost_cfg = OmegaConf.select(config, "trainer.ghost_score")
        joint_probe_enabled = bool(
            ghost_cfg is not None
            and str(ghost_cfg.get("estimator_mode", "hybrid")).strip().lower() == "joint_probe"
        )
        if enabled and fractional and mode == "score_unbiased" and not joint_probe_enabled:
            raise ValueError(
                "adaptive_g.fractional_g=True with mode=score_unbiased requires "
                "trainer.ghost_score.estimator_mode=joint_probe so each finite-G correction is computed "
                "within a homogeneous floor/ceil group-size stratum."
            )
        if enabled and fractional:
            filter_cfg = OmegaConf.select(config, "algorithm.filter_groups")
            if filter_cfg is not None and bool(filter_cfg.get("enable", False)):
                raise ValueError("adaptive_g.fractional_g=True is incompatible with algorithm.filter_groups.")
            if ghost_cfg is not None and int(ghost_cfg.get("probe_every", 0)) > 0 and not joint_probe_enabled:
                raise ValueError(
                    "adaptive_g.fractional_g=True is incompatible with trainer.ghost_score "
                    "(the ghost probe assumes uniform prompt groups)."
                )
            c1_sketch_cfg = OmegaConf.select(config, "trainer.c1_sketch")
            if (
                c1_sketch_cfg is not None
                and bool(c1_sketch_cfg.get("enable", False))
                and not joint_probe_enabled
            ):
                raise ValueError(
                    "adaptive_g.fractional_g=True is incompatible with trainer.c1_sketch "
                    "(the c1 sketch assumes uniform prompt groups)."
                )
        if negative_c1_fallback not in {"max", "previous"}:
            raise ValueError(
                "adaptive_g.negative_c1_fallback must be one of max/previous, "
                f"got {negative_c1_fallback}."
            )
        if update_unit not in {"step", "epoch"}:
            raise ValueError(f"adaptive_g.update_unit must be one of step/epoch, got {update_unit}.")

        if enabled and mode == "score_unbiased":
            if actor_use_dynamic_bsz and not joint_probe_enabled:
                raise ValueError(
                    "adaptive_g.mode=score_unbiased is incompatible with actor.use_dynamic_bsz=True. "
                    "Score sketching requires fixed actor micro-batching. "
                    "Use trainer.ghost_score.estimator_mode=joint_probe to isolate fixed micro-batching "
                    "to the extra probe backward passes."
                )
            if micro_batch_size_cfg is None:
                raise ValueError(
                    "adaptive_g.mode=score_unbiased requires actor.ppo_micro_batch_size_per_gpu to be set. "
                    "Got None."
                )
            ghost_cfg = OmegaConf.select(config, "trainer.ghost_score")
            probe_every = 0 if ghost_cfg is None else int(ghost_cfg.get("probe_every", 0))
            if probe_every <= 0:
                raise ValueError(
                    "adaptive_g.mode=score_unbiased requires trainer.ghost_score.probe_every > 0 "
                    f"so that c2/c3 can be refreshed. Got probe_every={probe_every}."
                )

        micro_batch_size = 1 if micro_batch_size_cfg is None else int(micro_batch_size_cfg)

        if response_budget <= 0:
            raise ValueError(f"adaptive_g requires a positive response budget, got {response_budget}.")
        if dp_size <= 0:
            raise ValueError(f"adaptive_g requires a positive dp_size, got {dp_size}.")
        if micro_batch_size <= 0:
            raise ValueError(f"adaptive_g requires a positive ppo_micro_batch_size_per_gpu, got {micro_batch_size}.")

        if not candidate_group_sizes:
            candidate_group_sizes = tuple(g for g in range(2, response_budget + 1) if response_budget % g == 0)


        min_group_size = 2.0
        max_group_size: float | None = None
        if fractional:
            # No divisor/grid constraints: any prompt batch size B (multiple of dp_size, groups >= 2)
            # realizes the effective group size response_budget / B. Candidate sizes, when given,
            # only bound the continuous projection range.
            valid_group_sizes = ()
            # Fixed independent joint probes estimate coefficients on their own
            # prompt pool. Ordinary training only needs >=1 prompt per DP rank;
            # LOO's >=2 responses/prompt is enforced by the allocator, separately.
            independent_joint_probe = (
                mode == "score_unbiased"
                and joint_probe_enabled
                and int(ghost_cfg.get("probe_rollout_group_size", 0)) > 0
            )
            min_prompts_per_rank = 1 if independent_joint_probe else 2
            max_group_size = float(response_budget // (min_prompts_per_rank * dp_size))
            if candidate_group_sizes:
                min_group_size = max(2.0, float(min(candidate_group_sizes)))
                max_group_size = min(max_group_size, float(max(candidate_group_sizes)))
            # Only an independent homogeneous probe (G>=3) can estimate the
            # finite-G coefficients while ordinary RLOO training uses G=2.
            if mode == "score_unbiased" and min_group_size < 3.0 and not (
                independent_joint_probe and int(ghost_cfg.get("probe_rollout_group_size", 0)) >= 3
            ):
                raise ValueError(
                    "fractional score_unbiased requires candidate_group_sizes with minimum >= 3; "
                    "the finite-G c1/c2/c3 correction is singular at G=2."
                )
            if float(default_group_size) < 2.0:
                raise ValueError(f"adaptive_g requires rollout.n >= 2, got {default_group_size}.")
            # Raises if the budget cannot host dp_size groups of size >= 2.
            initial_prompt_batch_size = fractional_prompt_batch_size(
                response_budget,
                float(default_group_size),
                min_group_size=int(math.ceil(min_group_size)),
                dp_size=dp_size,
            )
            # The requested initial target may not be exactly realizable once the
            # prompt count is constrained to a DP multiple.  Keep controller,
            # sampler, advantage metadata, and probe diagnostics on the same
            # effective G from the first step onward.
            initial_runtime_group_size = effective_group_size(response_budget, initial_prompt_batch_size)
        else:
            require_micro_batch_alignment = True
            valid_group_sizes = tuple(
                g for g in sorted(set(candidate_group_sizes)) if cls._is_valid_group_size(
                    g=g,
                    response_budget=response_budget,
                    micro_batch_size=micro_batch_size,
                    dp_size=dp_size,
                    require_micro_batch_alignment=require_micro_batch_alignment,
                    response_mini_batch_size=None,
                )
            )
            if default_group_size not in valid_group_sizes:
                raise ValueError(
                    "adaptive_g requires the configured rollout.n to be a valid runtime group size. "
                    f"Got rollout.n={default_group_size}, valid_group_sizes={valid_group_sizes}."
                )
            if enabled and not valid_group_sizes:
                raise ValueError("adaptive_g found no valid runtime group sizes under the current constraints.")
        if enabled and mode == "fixed_schedule" and not fixed_schedule:
            raise ValueError("adaptive_g.mode=fixed_schedule requires a non-empty fixed_schedule.")
        if not fractional:
            invalid_scheduled_group_sizes = [
                group_size for _, group_size in fixed_schedule if group_size not in valid_group_sizes
            ]
            if invalid_scheduled_group_sizes:
                raise ValueError(
                    "adaptive_g.fixed_schedule contains invalid runtime group sizes: "
                    f"{sorted(set(invalid_scheduled_group_sizes))}, valid_group_sizes={valid_group_sizes}."
                )

        return cls(
            enabled=enabled,
            response_budget=response_budget,
            current_group_size=initial_runtime_group_size,
            micro_batch_size=micro_batch_size,
            dp_size=dp_size,
            mode=mode,
            update_unit=update_unit,
            update_interval=update_interval,
            warmup_steps=warmup_steps,
            epsilon=epsilon,
            negative_c1_fallback=negative_c1_fallback,
            history=history,
            valid_group_sizes=valid_group_sizes if enabled else (default_group_size,),
            fixed_schedule=fixed_schedule,
            fractional=fractional,
            fractional_target=fractional_target,
            min_group_size=min_group_size,
            max_group_size=max_group_size,
        )

    @staticmethod
    def _is_valid_group_size(
        g: int,
        response_budget: int,
        micro_batch_size: int,
        dp_size: int,
        require_micro_batch_alignment: bool = True,
        response_mini_batch_size: int | None = None,
    ) -> bool:
        if g <= 1 or response_budget % g != 0:
            return False
        if require_micro_batch_alignment and (g < micro_batch_size or g % micro_batch_size != 0):
            return False
        if response_mini_batch_size is not None and response_mini_batch_size % g != 0:
            return False
        prompt_batch_size = response_budget // g
        return prompt_batch_size % dp_size == 0

    def attach_batch_sampler(self, batch_sampler: Any) -> None:
        self.batch_sampler = batch_sampler

    @property
    def uses_score_estimator(self) -> bool:
        return self.mode == "score_unbiased"



    @property
    def uses_fixed_schedule(self) -> bool:
        return self.mode == "fixed_schedule"

    @property
    def uses_epoch_update(self) -> bool:
        return self.update_unit == "epoch"

    @property
    def uses_block_history(self) -> bool:
        return self.history.uses_block

    @property
    def uses_ema_history(self) -> bool:
        return self.history.uses_ema

    @property
    def current_prompt_batch_size(self) -> int:
        if self.fractional:
            return fractional_prompt_batch_size(
                self.response_budget,
                float(self.current_group_size),
                min_group_size=int(math.ceil(self.min_group_size)),
                dp_size=self.dp_size,
            )
        return self.response_budget // int(self.current_group_size)

    def is_update_due(self, global_step: int, *, epoch_boundary: bool = False) -> bool:
        if self.uses_epoch_update:
            return global_step >= self.warmup_steps and epoch_boundary
        return global_step >= self.warmup_steps and (global_step - self.last_update_step) >= self.update_interval

    def current_block_total_steps(self) -> int:
        if self.last_update_step == 0:
            return max(self.warmup_steps, self.update_interval)
        return self.update_interval

    def current_block_step_index(self, global_step: int) -> int:
        total_steps = self.current_block_total_steps()
        step_index = global_step - self.last_update_step - 1
        return min(max(step_index, 0), max(total_steps - 1, 0))

    def current_block_step_weight(self, global_step: int) -> float:
        return compute_block_step_weight(
            step_index=self.current_block_step_index(global_step),
            total_steps=self.current_block_total_steps(),
            history_cfg=self.history,
        )

    def block_step_weight(self, *, step_index: int, total_steps: int) -> float:
        return compute_block_step_weight(
            step_index=step_index,
            total_steps=total_steps,
            history_cfg=self.history,
        )

    def project_group_size(self, target_group_size: float) -> int | float:
        if not math.isfinite(target_group_size):
            return self.current_group_size
        if self.fractional:
            clamped = min(max(float(target_group_size), float(self.min_group_size)), float(self.max_group_size))
            if self.fractional_target == "integer":
                # Pick the neighboring integer with the lower predicted budget MSE.
                # N*MSE(G) = c1*[G + (G*-1)^2/(G-1)] + const with (G*-1)^2 = c3/c1.
                g_lo = max(int(math.ceil(self.min_group_size)), int(math.floor(clamped)))
                g_hi = g_lo + 1

                def mse_score(g: int) -> float:
                    return g + (clamped - 1.0) ** 2 / (g - 1.0)

                if float(g_hi) > float(self.max_group_size) or mse_score(g_lo) <= mse_score(g_hi):
                    clamped = float(g_lo)
                else:
                    clamped = float(g_hi)
            prompt_batch_size = fractional_prompt_batch_size(
                self.response_budget,
                clamped,
                min_group_size=int(math.ceil(self.min_group_size)),
                dp_size=self.dp_size,
            )
            return effective_group_size(self.response_budget, prompt_batch_size)
        if not self.valid_group_sizes:
            return self.current_group_size
        # Use the same fixed-budget MSE objective as the fractional-integer
        # branch.  Given G* = 1 + sqrt(c3 / c1), the G-dependent part of
        # N * MSE(G) / c1 is G + (G* - 1)^2 / (G - 1).
        target_group_size = max(float(target_group_size), 1.0)

        def mse_score(g: int) -> float:
            return float(g) + (target_group_size - 1.0) ** 2 / float(g - 1)

        return min(self.valid_group_sizes, key=lambda g: (mse_score(g), g))

    def current_metrics(self) -> dict[str, float]:
        return {
            "adaptive_g/current_group_size": float(self.current_group_size),
            "adaptive_g/current_prompt_batch_size": float(self.current_prompt_batch_size),
            "adaptive_g/update_unit_epoch": 1.0 if self.uses_epoch_update else 0.0,
            "adaptive_g/fractional": 1.0 if self.fractional else 0.0,
        }

    def negative_c1_fallback_group_size(self) -> int | float:
        if self.negative_c1_fallback == "previous":
            if self.last_projected_group_size is not None:
                return self.last_projected_group_size
            return self.current_group_size
        if self.fractional and self.max_group_size is not None:
            return self.max_group_size
        if self.valid_group_sizes:
            return max(self.valid_group_sizes)
        return self.current_group_size

    def maybe_apply_fixed_schedule(self, global_step: int) -> dict[str, float]:
        if not self.enabled or not self.uses_fixed_schedule:
            return {}

        target_step = None
        target_group_size = self.current_group_size
        for schedule_step, schedule_group_size in self.fixed_schedule:
            if global_step >= schedule_step:
                target_step = schedule_step
                target_group_size = schedule_group_size
            else:
                break
        if self.fractional:
            # Quantize to the realizable effective group size so controller and sampler agree.
            target_group_size = self.project_group_size(float(target_group_size))

        previous_group_size = self.current_group_size
        if target_group_size != self.current_group_size:
            self.current_group_size = target_group_size
            if self.batch_sampler is not None:
                self.batch_sampler.set_group_size(self.current_group_size)

        return {
            "adaptive_g/schedule_target_step": float(target_step) if target_step is not None else float("nan"),
            "adaptive_g/projected_group_size": float(target_group_size),
            "adaptive_g/applied_group_size": float(self.current_group_size),
            "adaptive_g/group_size_updated": 1.0 if self.current_group_size != previous_group_size else 0.0,
        }

    def maybe_update(
        self,
        global_step: int,
        g_star_hat: float | None,
        *,
        epoch_boundary: bool = False,
        force: bool = False,
    ) -> dict[str, float]:
        if not self.enabled or self.uses_fixed_schedule:
            return {}

        update_due = force or self.is_update_due(global_step, epoch_boundary=epoch_boundary)
        g_star_valid = g_star_hat is not None and math.isfinite(float(g_star_hat))
        next_group_size = self.current_group_size if not g_star_valid else self.project_group_size(float(g_star_hat))
        if g_star_valid:
            self.last_projected_group_size = next_group_size
        previous_group_size = self.current_group_size

        if update_due and g_star_valid:
            self.current_group_size = next_group_size
            if self.batch_sampler is not None:
                self.batch_sampler.set_group_size(self.current_group_size)
        if update_due and (g_star_valid or self.uses_block_history):
            self.last_update_step = global_step

        return {
            "adaptive_g/update_due": 1.0 if update_due else 0.0,
            "adaptive_g/update_forced": 1.0 if force else 0.0,
            "adaptive_g/g_star_valid": 1.0 if g_star_valid else 0.0,
            "adaptive_g/projected_group_size": float(next_group_size),
            "adaptive_g/applied_group_size": float(self.current_group_size),
            "adaptive_g/group_size_updated": 1.0 if self.current_group_size != previous_group_size else 0.0,
        }
