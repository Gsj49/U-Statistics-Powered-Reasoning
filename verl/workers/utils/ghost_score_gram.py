from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn
from torch.utils.hooks import RemovableHandle

from verl.utils import tensordict_utils as tu
from verl.utils.metric import AggregationType, Metric


_LAYER_PATTERN = re.compile(r"(?:^|\.)(?:layers|h|block|blocks)\.(\d+)(?:\.|$)")


@dataclass(frozen=True)
class GhostScoreConfig:
    collect_mode: str = "gram"
    gradient_checkpointing: bool = False
    module_mode: str = "last_n_linear"
    module_filter: str = "all"
    offload_activations_to_cpu: bool = False
    last_n_layers: int = 4
    include_lm_head: bool = False
    coordinate_sketch_dim: int = 0
    coordinate_sketch_seed: int = 0
    emit_full_diag: bool = False
    eps: float = 1e-12

    @classmethod
    def from_dict(cls, cfg: dict[str, Any] | None) -> "GhostScoreConfig":
        if cfg is None:
            raise ValueError("GhostScoreConfig.from_dict expects a non-null config dictionary.")
        return cls(
            collect_mode=str(cfg.get("collect_mode", "gram")),
            gradient_checkpointing=bool(cfg.get("gradient_checkpointing", False)),
            module_mode=str(cfg.get("module_mode", "last_n_linear")),
            module_filter=str(cfg.get("module_filter", "all")),
            offload_activations_to_cpu=bool(cfg.get("offload_activations_to_cpu", False)),
            last_n_layers=int(cfg.get("last_n_layers", 4)),
            include_lm_head=bool(cfg.get("include_lm_head", False)),
            coordinate_sketch_dim=int(cfg.get("coordinate_sketch_dim", 0)),
            coordinate_sketch_seed=int(cfg.get("coordinate_sketch_seed", 0)),
            emit_full_diag=bool(cfg.get("emit_full_diag", False)),
            eps=float(cfg.get("eps", 1e-12)),
        )


def _is_linear_like(module: nn.Module) -> bool:
    weight = getattr(module, "weight", None)
    if not isinstance(weight, torch.Tensor):
        return False
    # FSDP1 with use_orig_params=True exposes the logical nn.Linear weight as
    # a rank-local flattened shard between forward calls.  The hooks below use
    # activations and output gradients (not weight.data), so the module remains
    # a valid logical Linear even when the currently exposed shard is 1-D.
    return (isinstance(module, nn.Linear) or weight.ndim == 2) and weight.requires_grad


def _is_lm_head(name: str) -> bool:
    suffix = name.rsplit(".", maxsplit=1)[-1]
    return suffix == "lm_head"


def _is_attention_linear(name: str) -> bool:
    suffix = name.rsplit(".", maxsplit=1)[-1]
    if ".self_attn." in name or ".attention." in name or ".attn." in name:
        return True
    return suffix in {"q_proj", "k_proj", "v_proj", "o_proj", "qkv_proj", "out_proj"}


def _matches_module_filter(name: str, module_filter: str) -> bool:
    if module_filter == "all":
        return True
    if module_filter == "attn_only":
        return _is_attention_linear(name)
    raise ValueError(f"Unsupported ghost module_filter: {module_filter}")


def _extract_layer_id(name: str) -> int | None:
    match = _LAYER_PATTERN.search(name)
    if match is None:
        return None
    return int(match.group(1))


def _flatten_hidden(hidden: torch.Tensor) -> torch.Tensor:
    if hidden.ndim < 2:
        raise ValueError(f"Expected at least 2 dims for hidden tensor, got {tuple(hidden.shape)}")
    if hidden.ndim == 2:
        return hidden
    return hidden.reshape(-1, hidden.shape[-1])


def _sample_lengths_from_micro_batch(micro_batch) -> torch.Tensor:
    input_ids = micro_batch["input_ids"]
    if not input_ids.is_nested:
        raise ValueError("Ghost score hook currently requires no-padding nested input_ids.")
    lengths = input_ids.offsets().diff()
    if lengths.ndim != 1:
        raise ValueError(f"Expected 1D sequence lengths, got {tuple(lengths.shape)}")
    return lengths.to(torch.int64)


def _sample_advantages(micro_batch: Any, eps: float) -> torch.Tensor:
    advantages = micro_batch["advantages"].to(torch.float32)
    response_mask = micro_batch["response_mask"].to(torch.float32)
    token_counts = response_mask.sum(dim=-1)
    return (advantages * response_mask).sum(dim=-1) / token_counts.clamp_min(eps)


def _sample_rewards(micro_batch: Any) -> torch.Tensor:
    token_level_rewards = micro_batch["token_level_rewards"].to(torch.float32)
    return token_level_rewards.sum(dim=-1)


def _compute_alpha(micro_batch: Any, loss_function: Any, eps: float) -> torch.Tensor:
    config = loss_function.keywords["config"]
    advantages = _sample_advantages(micro_batch=micro_batch, eps=eps)
    dp_size = float(tu.get_non_tensor_data(micro_batch, key="dp_size", default=1))
    batch_num_tokens = float(tu.get_non_tensor_data(micro_batch, key="batch_num_tokens", default=0))
    global_batch_size = float(tu.get_non_tensor_data(micro_batch, key="global_batch_size", default=0))
    loss_agg_mode = config.loss_agg_mode

    if loss_agg_mode == "token-mean":
        scale = dp_size / max(batch_num_tokens, eps)
        return -advantages * scale
    if loss_agg_mode == "seq-mean-token-sum":
        scale = dp_size / max(global_batch_size, eps)
        return -advantages * scale
    if loss_agg_mode == "seq-mean-token-sum-norm":
        scale = dp_size / max(global_batch_size, eps)
        loss_scale_factor = config.loss_scale_factor
        if loss_scale_factor is None:
            loss_scale_factor = micro_batch["response_mask"].shape[-1]
        return -advantages * scale / max(float(loss_scale_factor), eps)
    if loss_agg_mode == "seq-mean-token-mean":
        response_mask = micro_batch["response_mask"].to(torch.float32)
        seq_lengths = response_mask.sum(dim=-1)
        scale = dp_size / max(global_batch_size, eps)
        return -advantages * scale / seq_lengths.clamp_min(eps)
    raise NotImplementedError(f"Unsupported loss_agg_mode for ghost score hook: {loss_agg_mode}")


def _compute_group_statistics(
    raw_gram: torch.Tensor,
    rewards: torch.Tensor,
    alpha: torch.Tensor,
    group_size: int,
    eps: float,
) -> dict[str, float]:
    num_samples = raw_gram.shape[0]
    if num_samples == 0 or group_size <= 1:
        return {
            "ghost/c2_hat": float("nan"),
            "ghost/c2_sum_hat": 0.0,
            "ghost/c2_num_groups": 0.0,
            "ghost/c3_hat": float("nan"),
            "ghost/c3_sum_hat": 0.0,
            "ghost/c3_num_valid_groups": 0.0,
        }
    if num_samples % group_size != 0:
        raise ValueError(f"num_samples ({num_samples}) must be divisible by group_size ({group_size})")

    num_groups = num_samples // group_size
    gram = raw_gram.reshape(num_groups, group_size, num_groups, group_size)
    z = rewards.reshape(num_groups, group_size)
    alpha_group = alpha.reshape(num_groups, group_size)
    diag = raw_gram.diag().reshape(num_groups, group_size)

    within = gram.diagonal(dim1=0, dim2=2).permute(2, 0, 1)
    centered_z = z - z.mean(dim=-1, keepdim=True)
    group_grad_sq = torch.einsum("bg,bh,bgh->b", centered_z, centered_z, within) / float((group_size - 1) ** 2)

    scale = float(group_size) / float(group_size - 1)
    psi_sq = (scale**2) * torch.einsum("bg,bg,bg->b", centered_z, centered_z, diag)
    c2_group = (psi_sq - float(group_size) * group_grad_sq) / float(group_size - 1)

    var_z = centered_z.square().sum(dim=-1) / max(group_size - 1, 1)
    c2_hat = float(c2_group.mean().detach().cpu())
    c2_sum_hat = float(c2_group.sum().detach().cpu())

    c3_group_valid = (alpha_group.abs() > eps).all(dim=-1)
    c3_valid_groups = int(c3_group_valid.sum().item())
    c3_sum_hat = 0.0
    if c3_valid_groups > 0:
        tau_s = diag[c3_group_valid].mean(dim=-1)
        c3_terms = var_z[c3_group_valid] * tau_s + group_grad_sq[c3_group_valid]
        c3_base = c3_terms.mean()
        c3_hat = float(c3_base.detach().cpu())
        c3_sum_hat = float(c3_terms.sum().detach().cpu())
    else:
        c3_hat = float("nan")

    return {
        "ghost/c2_hat": c2_hat,
        "ghost/c2_sum_hat": c2_sum_hat,
        "ghost/c2_num_groups": float(num_groups),
        "ghost/c3_hat": c3_hat,
        "ghost/c3_sum_hat": c3_sum_hat,
        "ghost/c3_num_valid_groups": float(c3_valid_groups),
    }


class GhostScoreGramCollector:
    def __init__(self, model: nn.Module, micro_batch: Any, loss_function: Any, cfg: GhostScoreConfig):
        self.model = model
        self.micro_batch = micro_batch
        self.loss_function = loss_function
        self.cfg = cfg

        self.sample_lengths = _sample_lengths_from_micro_batch(micro_batch)
        self.sample_offsets = torch.cat(
            [torch.zeros(1, device=self.sample_lengths.device, dtype=torch.int64), self.sample_lengths.cumsum(dim=0)]
        )
        self.alpha = _compute_alpha(micro_batch=micro_batch, loss_function=loss_function, eps=cfg.eps)
        self.rewards = _sample_rewards(micro_batch=micro_batch)
        self.group_size = int(tu.get_non_tensor_data(micro_batch, key="force_group_size", default=1))

        self._forward_handles: list[RemovableHandle] = []
        self._backward_handles: list[RemovableHandle] = []
        self._weighted_gram: torch.Tensor | None = None
        self._module_names = self._select_module_names()
        self._activation_stacks: dict[str, list[torch.Tensor]] = {name: [] for name in self._module_names}

    def _select_module_names(self) -> set[str]:
        candidates: list[tuple[str, nn.Module, int | None]] = []
        for name, module in self.model.named_modules():
            if not name or not _is_linear_like(module):
                continue
            if not self.cfg.include_lm_head and _is_lm_head(name):
                continue
            if not _matches_module_filter(name, self.cfg.module_filter):
                continue
            candidates.append((name, module, _extract_layer_id(name)))

        if not candidates:
            raise ValueError("No trainable linear-like modules found for ghost score collection.")

        if self.cfg.module_mode == "all_linear":
            return {name for name, _, _ in candidates}
        if self.cfg.module_mode != "last_n_linear":
            raise ValueError(f"Unsupported ghost module_mode: {self.cfg.module_mode}")

        layer_ids = sorted({layer_id for _, _, layer_id in candidates if layer_id is not None})
        if layer_ids:
            selected_layers = set(layer_ids[-self.cfg.last_n_layers :])
            selected_names = {name for name, _, layer_id in candidates if layer_id in selected_layers}
            if selected_names:
                return selected_names
        return {name for name, _, _ in candidates[-self.cfg.last_n_layers :]}

    def _accumulate_module_contrib(self, module: nn.Module, activation: torch.Tensor, grad_output: torch.Tensor) -> None:
        act = _flatten_hidden(activation.detach())
        grad = _flatten_hidden(grad_output.detach())

        expected_tokens = int(self.sample_offsets[-1].item())
        if act.shape[0] != expected_tokens or grad.shape[0] != expected_tokens:
            raise ValueError(
                "Ghost score hook expects flattened token dimension to match packed input length, "
                f"got act={act.shape[0]}, grad={grad.shape[0]}, expected={expected_tokens}"
            )

        num_samples = len(self.sample_lengths)
        if self._weighted_gram is None:
            self._weighted_gram = torch.zeros((num_samples, num_samples), device=act.device, dtype=torch.float32)

        has_trainable_bias = getattr(module, "bias", None) is not None and module.bias.requires_grad

        for i in range(num_samples):
            start_i = int(self.sample_offsets[i].item())
            end_i = int(self.sample_offsets[i + 1].item())
            act_i = act[start_i:end_i]
            grad_i = grad[start_i:end_i]
            grad_i_sum = grad_i.sum(dim=0) if has_trainable_bias else None

            for j in range(i, num_samples):
                start_j = int(self.sample_offsets[j].item())
                end_j = int(self.sample_offsets[j + 1].item())
                act_j = act[start_j:end_j]
                grad_j = grad[start_j:end_j]

                contrib = ((act_i @ act_j.T) * (grad_i @ grad_j.T)).sum(dtype=torch.float32)
                if has_trainable_bias:
                    assert grad_i_sum is not None
                    contrib = contrib + (grad_i_sum * grad_j.sum(dim=0)).sum(dtype=torch.float32)
                self._weighted_gram[i, j] += contrib
                if i != j:
                    self._weighted_gram[j, i] += contrib

    def install(self) -> None:
        named_modules = dict(self.model.named_modules())
        for name in self._module_names:
            target_module = named_modules[name]

            def _forward_hook(module: nn.Module, inputs: tuple[Any, ...], output: Any, *, module_name: str = name):
                if not inputs:
                    return
                activation = inputs[0]
                if not isinstance(activation, torch.Tensor):
                    return
                del output
                cached_activation = activation.detach()
                if self.cfg.offload_activations_to_cpu:
                    cached_activation = cached_activation.to(device="cpu", copy=True)
                self._activation_stacks[module_name].append(cached_activation)

            def _backward_hook(
                module: nn.Module,
                grad_input: tuple[torch.Tensor | None, ...],
                grad_output: tuple[torch.Tensor | None, ...],
                *,
                module_name: str = name,
            ) -> None:
                del grad_input
                activation_stack = self._activation_stacks[module_name]
                if not activation_stack:
                    raise RuntimeError(f"Missing cached activation for ghost score module '{module_name}'.")
                activation = activation_stack.pop()
                if not grad_output:
                    return
                output_grad = grad_output[0]
                if not isinstance(output_grad, torch.Tensor):
                    return
                if activation.device != output_grad.device:
                    activation = activation.to(device=output_grad.device, non_blocking=True)
                self._accumulate_module_contrib(module=module, activation=activation, grad_output=output_grad)

            self._forward_handles.append(target_module.register_forward_hook(_forward_hook))
            self._backward_handles.append(target_module.register_full_backward_hook(_backward_hook))

    def close(self) -> None:
        for handle in self._backward_handles:
            handle.remove()
        for handle in self._forward_handles:
            handle.remove()
        self._backward_handles.clear()
        self._forward_handles.clear()
        for activation_stack in self._activation_stacks.values():
            activation_stack.clear()

    def finalize_output(self) -> tuple[dict[str, Metric], dict[str, torch.Tensor]]:
        if self._weighted_gram is None:
            raise RuntimeError("Ghost score collector did not capture any module contributions.")

        alpha = self.alpha.to(device=self._weighted_gram.device, dtype=self._weighted_gram.dtype)
        rewards = self.rewards.to(device=self._weighted_gram.device, dtype=self._weighted_gram.dtype)
        denom = alpha[:, None] * alpha[None, :]
        valid_mask = denom.abs() > self.cfg.eps
        raw_gram = torch.zeros_like(self._weighted_gram)
        raw_gram[valid_mask] = self._weighted_gram[valid_mask] / denom[valid_mask]

        scalar_metrics = _compute_group_statistics(
            raw_gram=raw_gram,
            rewards=rewards,
            alpha=alpha,
            group_size=self.group_size,
            eps=self.cfg.eps,
        )
        scalar_metrics.update(
            {
                "ghost/diag_mean": float(raw_gram.diag().mean().detach().cpu()),
                "ghost/num_groups": float(len(self.sample_lengths) // max(self.group_size, 1)),
                "ghost/num_zero_alpha": float((alpha.abs() <= self.cfg.eps).sum().detach().cpu()),
            }
        )
        sum_metric_keys = {
            "ghost/c2_sum_hat",
            "ghost/c2_num_groups",
            "ghost/c3_sum_hat",
            "ghost/c3_num_valid_groups",
        }
        metrics = Metric.from_dict(
            {key: value for key, value in scalar_metrics.items() if key not in sum_metric_keys},
            aggregation=AggregationType.MEAN,
        )
        metrics["ghost/c2_sum_hat"] = Metric(AggregationType.SUM, scalar_metrics["ghost/c2_sum_hat"])
        metrics["ghost/c2_num_groups"] = Metric(AggregationType.SUM, scalar_metrics["ghost/c2_num_groups"])
        metrics["ghost/c3_sum_hat"] = Metric(AggregationType.SUM, scalar_metrics["ghost/c3_sum_hat"])
        metrics["ghost/c3_num_valid_groups"] = Metric(AggregationType.SUM, scalar_metrics["ghost/c3_num_valid_groups"])
        return metrics, {}

    def finalize(self) -> dict[str, Metric]:
        metrics, _ = self.finalize_output()
        return metrics


class GhostScoreDiagCollector:
    def __init__(self, model: nn.Module, micro_batch: Any, loss_function: Any, cfg: GhostScoreConfig,
                 joint_score_accumulator=None):
        self.model = model
        self.micro_batch = micro_batch
        self.loss_function = loss_function
        self.cfg = cfg
        self.joint_score_accumulator = joint_score_accumulator
        if joint_score_accumulator is not None and cfg.coordinate_sketch_dim > 0:
            raise ValueError("single-score joint path requires full ghost coordinates")

        self.sample_lengths = _sample_lengths_from_micro_batch(micro_batch)
        self.sample_offsets = torch.cat(
            [torch.zeros(1, device=self.sample_lengths.device, dtype=torch.int64), self.sample_lengths.cumsum(dim=0)]
        )
        self.alpha = _compute_alpha(micro_batch=micro_batch, loss_function=loss_function, eps=cfg.eps)
        self._forward_handles: list[RemovableHandle] = []
        self._backward_handles: list[RemovableHandle] = []
        self._weighted_diag: torch.Tensor | None = None
        self._weighted_full_diag: torch.Tensor | None = None
        self._module_names = self._select_module_names()
        self._coordinate_specs_by_module: dict[
            int, list[tuple[str, int, torch.Tensor]]
        ] = {}
        self._coordinate_total_numel = 0
        self._coordinate_effective_dim = 0
        self._coordinate_scale_sq = 1.0
        if self.cfg.coordinate_sketch_dim > 0:
            self._initialize_coordinate_sketch()
        self._activation_stacks: dict[str, list[torch.Tensor]] = {name: [] for name in self._module_names}
        self.sample_ids = micro_batch.get("ghost_probe_sample_id", None)

    def _initialize_coordinate_sketch(self) -> None:
        # Import lazily because group_grad_sketch imports the shared module-
        # selection helpers from this file.  At collector construction time both
        # modules are fully initialized, and reusing these helpers guarantees the
        # ghost diagonal uses exactly the same logical parameter ordering and
        # sampled coordinates as the c1 sketch.
        from verl.workers.utils.group_grad_sketch import _sample_flat_indices, _selected_linear_specs

        linear_specs, total_numel, _ = _selected_linear_specs(self.model, self._module_names)
        effective_dim = min(max(int(self.cfg.coordinate_sketch_dim), 1), total_numel)
        flat_indices = _sample_flat_indices(total_numel, effective_dim, self.cfg.coordinate_sketch_seed)

        param_offset = 0
        selected_count = 0
        for _, module, kind, out_features, in_features in linear_specs:
            param_numel = out_features * in_features if kind == "weight" else out_features
            next_offset = param_offset + param_numel
            mask = (flat_indices >= param_offset) & (flat_indices < next_offset)
            if mask.any():
                local_indices = (flat_indices[mask] - param_offset).to(dtype=torch.long)
                self._coordinate_specs_by_module.setdefault(id(module), []).append(
                    (kind, in_features, local_indices)
                )
                selected_count += int(local_indices.numel())
            param_offset = next_offset

        if param_offset != total_numel or selected_count != effective_dim:
            raise RuntimeError(
                "ghost/c1 coordinate sketch accounting mismatch: "
                f"{param_offset=}, {total_numel=}, {selected_count=}, {effective_dim=}."
            )
        self._coordinate_total_numel = total_numel
        self._coordinate_effective_dim = effective_dim
        self._coordinate_scale_sq = float(total_numel) / float(effective_dim)

    def _select_module_names(self) -> set[str]:
        candidates: list[tuple[str, nn.Module, int | None]] = []
        for name, module in self.model.named_modules():
            if not name or not _is_linear_like(module):
                continue
            if not self.cfg.include_lm_head and _is_lm_head(name):
                continue
            if not _matches_module_filter(name, self.cfg.module_filter):
                continue
            candidates.append((name, module, _extract_layer_id(name)))

        if not candidates:
            raise ValueError("No trainable linear-like modules found for ghost score collection.")

        if self.cfg.module_mode == "all_linear":
            return {name for name, _, _ in candidates}
        if self.cfg.module_mode != "last_n_linear":
            raise ValueError(f"Unsupported ghost module_mode: {self.cfg.module_mode}")

        layer_ids = sorted({layer_id for _, _, layer_id in candidates if layer_id is not None})
        if layer_ids:
            selected_layers = set(layer_ids[-self.cfg.last_n_layers :])
            selected_names = {name for name, _, layer_id in candidates if layer_id in selected_layers}
            if selected_names:
                return selected_names
        return {name for name, _, _ in candidates[-self.cfg.last_n_layers :]}

    def _accumulate_module_contrib(self, module: nn.Module, activation: torch.Tensor, grad_output: torch.Tensor) -> None:
        act = _flatten_hidden(activation.detach())
        grad = _flatten_hidden(grad_output.detach())

        expected_tokens = int(self.sample_offsets[-1].item())
        if act.shape[0] != expected_tokens or grad.shape[0] != expected_tokens:
            raise ValueError(
                "Ghost score hook expects flattened token dimension to match packed input length, "
                f"got act={act.shape[0]}, grad={grad.shape[0]}, expected={expected_tokens}"
            )

        num_samples = len(self.sample_lengths)
        if self.joint_score_accumulator is not None:
            self.joint_score_accumulator.record_module(module)
        if self._weighted_diag is None:
            self._weighted_diag = torch.zeros((num_samples,), device=act.device, dtype=torch.float32)
        if self.cfg.coordinate_sketch_dim > 0 and self.cfg.emit_full_diag and self._weighted_full_diag is None:
            self._weighted_full_diag = torch.zeros((num_samples,), device=act.device, dtype=torch.float32)

        has_trainable_bias = getattr(module, "bias", None) is not None and module.bias.requires_grad
        coordinate_specs = self._coordinate_specs_by_module.get(id(module), [])
        if self.cfg.coordinate_sketch_dim > 0 and not coordinate_specs and not self.cfg.emit_full_diag:
            return

        if self.cfg.coordinate_sketch_dim > 0:
            from verl.workers.utils.group_grad_sketch import _linear_coordinate_piece

        for i in range(num_samples):
            start_i = int(self.sample_offsets[i].item())
            end_i = int(self.sample_offsets[i + 1].item())
            act_i = act[start_i:end_i]
            grad_i = grad[start_i:end_i]
            if self.cfg.coordinate_sketch_dim > 0:
                aligned_contrib = torch.zeros((), device=grad_i.device, dtype=torch.float32)
                for kind, in_features, cpu_indices in coordinate_specs:
                    selected_grad = _linear_coordinate_piece(
                        act_i,
                        grad_i,
                        kind=kind,
                        in_features=in_features,
                        indices=cpu_indices,
                    )
                    aligned_contrib += selected_grad.square().sum(dtype=torch.float32)
                self._weighted_diag[i] += aligned_contrib * self._coordinate_scale_sq

                if self.cfg.emit_full_diag:
                    full_contrib = torch.matmul(grad_i.transpose(0, 1), act_i).square().sum(dtype=torch.float32)
                    if has_trainable_bias:
                        full_contrib = full_contrib + grad_i.sum(dim=0).square().sum(dtype=torch.float32)
                    assert self._weighted_full_diag is not None
                    self._weighted_full_diag[i] += full_contrib
            else:
                weighted_piece = torch.matmul(grad_i.transpose(0, 1), act_i)
                contrib = weighted_piece.square().sum(dtype=torch.float32)
                if self.joint_score_accumulator is not None:
                    self.joint_score_accumulator.add_piece(
                        module, i, "weight", weighted_piece, self.alpha[i]
                    )
                del weighted_piece
                if has_trainable_bias:
                    weighted_bias = grad_i.sum(dim=0)
                    contrib = contrib + weighted_bias.square().sum(dtype=torch.float32)
                    if self.joint_score_accumulator is not None:
                        self.joint_score_accumulator.add_piece(
                            module, i, "bias", weighted_bias, self.alpha[i]
                        )
                    del weighted_bias
                self._weighted_diag[i] += contrib

    def install(self) -> None:
        named_modules = dict(self.model.named_modules())
        for name in self._module_names:
            target_module = named_modules[name]

            def _forward_hook(module: nn.Module, inputs: tuple[Any, ...], output: Any, *, module_name: str = name):
                if not inputs:
                    return
                activation = inputs[0]
                if not isinstance(activation, torch.Tensor):
                    return
                del output
                cached_activation = activation.detach()
                if self.cfg.offload_activations_to_cpu:
                    cached_activation = cached_activation.to(device="cpu", copy=True)
                self._activation_stacks[module_name].append(cached_activation)

            def _backward_hook(
                module: nn.Module,
                grad_input: tuple[torch.Tensor | None, ...],
                grad_output: tuple[torch.Tensor | None, ...],
                *,
                module_name: str = name,
            ) -> None:
                del grad_input
                activation_stack = self._activation_stacks[module_name]
                if not activation_stack:
                    raise RuntimeError(f"Missing cached activation for ghost score module '{module_name}'.")
                activation = activation_stack.pop()
                if not grad_output:
                    return
                output_grad = grad_output[0]
                if not isinstance(output_grad, torch.Tensor):
                    return
                if activation.device != output_grad.device:
                    activation = activation.to(device=output_grad.device, non_blocking=True)
                self._accumulate_module_contrib(module=module, activation=activation, grad_output=output_grad)

            self._forward_handles.append(target_module.register_forward_hook(_forward_hook))
            self._backward_handles.append(target_module.register_full_backward_hook(_backward_hook))

    def close(self) -> None:
        for handle in self._backward_handles:
            handle.remove()
        for handle in self._forward_handles:
            handle.remove()
        self._backward_handles.clear()
        self._forward_handles.clear()
        for activation_stack in self._activation_stacks.values():
            activation_stack.clear()

    def finalize_output(self) -> tuple[dict[str, Metric], dict[str, torch.Tensor]]:
        if self._weighted_diag is None:
            raise RuntimeError("Ghost score diagonal collector did not capture any module contributions.")

        alpha = self.alpha.to(device=self._weighted_diag.device, dtype=self._weighted_diag.dtype)
        denom = alpha.square()
        valid_mask = denom.abs() > self.cfg.eps
        raw_diag = torch.zeros_like(self._weighted_diag)
        raw_diag[valid_mask] = self._weighted_diag[valid_mask] / denom[valid_mask]
        raw_full_diag = None
        if self._weighted_full_diag is not None:
            raw_full_diag = torch.zeros_like(self._weighted_full_diag)
            raw_full_diag[valid_mask] = self._weighted_full_diag[valid_mask] / denom[valid_mask]

        sample_ids = self.sample_ids
        if sample_ids is None:
            sample_ids = torch.arange(raw_diag.shape[0], device=raw_diag.device, dtype=torch.long)
        else:
            sample_ids = sample_ids.to(device=raw_diag.device, dtype=torch.long)

        metrics = Metric.from_dict(
            {
                "ghost/diag_mean": float(raw_diag.mean().detach().cpu()),
                "ghost/diag_num_samples": float(raw_diag.shape[0]),
                "ghost/num_zero_alpha": float((alpha.abs() <= self.cfg.eps).sum().detach().cpu()),
                "ghost/coordinate_sketch_aligned": float(self.cfg.coordinate_sketch_dim > 0),
                "ghost/coordinate_sketch_dim": float(self._coordinate_effective_dim),
                "ghost/coordinate_total_numel": float(self._coordinate_total_numel),
                "ghost/coordinate_scale_sq": float(self._coordinate_scale_sq),
                "ghost/full_diag_emitted": float(raw_full_diag is not None),
            },
            aggregation=AggregationType.MEAN,
        )
        model_output = {
            "ghost_diag_raw": raw_diag.detach(),
            "ghost_diag_sample_id": sample_ids.detach(),
        }
        if raw_full_diag is not None:
            model_output["ghost_diag_full_raw"] = raw_full_diag.detach()
        return metrics, model_output
