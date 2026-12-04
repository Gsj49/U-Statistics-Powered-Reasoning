from __future__ import annotations

import math
import time
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from verl.utils import tensordict_utils as tu
from verl.utils.adaptive_g_history import (
    weighted_effective_count,
    weighted_mean_square_bias,
    weighted_variance_denom,
)
from verl.utils.metric import AggregationType, Metric
from verl.workers.utils.fsdp2_local_grad_hook import (
    activate_fsdp2_pre_reduce_collector,
    install_fsdp2_pre_reduce_patch,
)
from verl.workers.utils.ghost_score_gram import (
    _extract_layer_id,
    _is_linear_like,
    _is_lm_head,
    _matches_module_filter,
)

try:
    from torch.distributed.tensor import DTensor
except ImportError:
    from torch.distributed._tensor import DTensor

try:
    from torch.distributed.fsdp import FSDPModule
except ImportError:
    FSDPModule = ()  # type: ignore[assignment]

try:
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
except ImportError:
    FSDP = ()  # type: ignore[assignment]


@dataclass(frozen=True)
class GroupGradSketchConfig:
    enable: bool = False
    module_mode: str = "last_n_linear"
    module_filter: str = "all"
    last_n_layers: int = 1
    include_lm_head: bool = False
    sketch_dim: int = 256
    full_coordinates: bool = False
    seed: int = 0
    accumulation_device: str = "gpu"
    profile_timing: bool = False
    eps: float = 1e-12

    @classmethod
    def from_dict(cls, cfg: dict[str, Any] | None) -> "GroupGradSketchConfig":
        if cfg is None:
            return cls()
        return cls(
            enable=bool(cfg.get("enable", False)),
            module_mode=str(cfg.get("module_mode", "last_n_linear")),
            module_filter=str(cfg.get("module_filter", "all")),
            last_n_layers=int(cfg.get("last_n_layers", 1)),
            include_lm_head=bool(cfg.get("include_lm_head", False)),
            sketch_dim=int(cfg.get("sketch_dim", 256)),
            full_coordinates=bool(cfg.get("full_coordinates", False)),
            seed=int(cfg.get("seed", 0)),
            accumulation_device=str(cfg.get("accumulation_device", "gpu")),
            profile_timing=bool(cfg.get("profile_timing", False)),
            eps=float(cfg.get("eps", 1e-12)),
        )


@dataclass
class GroupGradSketchSufficientStats:
    sum_vec: torch.Tensor
    sum_sq: torch.Tensor
    count: torch.Tensor
    profile_metrics: dict[str, float]
    group_uids: list[str]
    group_q_sq: torch.Tensor


class GroupGradSketchBlockAccumulator:
    def __init__(self, *, device: torch.device, dim: int, eps: float) -> None:
        self._device = device
        self._dim = dim
        self._eps = eps
        self.reset()

    def reset(self) -> None:
        self._sum_vec = torch.zeros(self._dim, dtype=torch.float32, device=self._device)
        self._sum_sq = torch.zeros((), dtype=torch.float64, device=self._device)
        self._weight_sum = 0.0
        self._weight_sq_sum = 0.0
        self._raw_count = 0.0
        self._block_steps = 0

    def add_step(self, stats: GroupGradSketchSufficientStats, *, step_weight: float) -> None:
        if step_weight <= 0.0:
            return
        count = float(stats.count.item())
        if count <= 0.0:
            return
        sum_vec = stats.sum_vec
        if sum_vec.device != self._device:
            sum_vec = sum_vec.to(device=self._device, dtype=torch.float32, non_blocking=True)
        self._sum_vec.add_(sum_vec, alpha=step_weight)
        self._sum_sq.add_(stats.sum_sq.to(device=self._device, dtype=torch.float64), alpha=step_weight)
        self._weight_sum += step_weight * count
        self._weight_sq_sum += (step_weight * step_weight) * count
        self._raw_count += count
        self._block_steps += 1

    def has_data(self) -> bool:
        return self._weight_sum > self._eps

    def scalar_sufficient_stats(self) -> dict[str, torch.Tensor]:
        """Return exact scalar c1 statistics without copying the dense vector sum."""
        if not self.has_data():
            raise RuntimeError("Cannot export c1 block statistics before any data were accumulated.")
        return {
            "sum_vec_sq": torch.dot(self._sum_vec, self._sum_vec),
            "sum_sq": self._sum_sq.clone(),
            "count": torch.tensor(self._weight_sum, dtype=torch.float32, device=self._device),
        }

    def finalize(self) -> dict[str, float]:
        return _compute_sketch_metrics(
            sum_vec=self._sum_vec,
            sum_sq=self._sum_sq,
            weight_sum=self._weight_sum,
            weight_sq_sum=self._weight_sq_sum,
            raw_count=self._raw_count,
            eps=self._eps,
            block_steps=float(self._block_steps),
        )


def _select_module_names(model: nn.Module, cfg: GroupGradSketchConfig) -> set[str]:
    candidates: list[tuple[str, int | None]] = []
    for name, module in model.named_modules():
        # FSDP1 with use_orig_params=True can expose an original parameter as a
        # rank-local 1-D shard outside forward.  nn.Linear's logical dimensions
        # remain available through in_features/out_features in that state.
        is_logical_linear = isinstance(module, nn.Linear) or _is_linear_like(module)
        if not name or not is_logical_linear:
            continue
        if not cfg.include_lm_head and _is_lm_head(name):
            continue
        if not _matches_module_filter(name, cfg.module_filter):
            continue
        candidates.append((name, _extract_layer_id(name)))

    if not candidates:
        raise ValueError("No trainable linear-like modules found for c1 sketch collection.")

    if cfg.module_mode == "all_linear":
        return {name for name, _ in candidates}
    if cfg.module_mode != "last_n_linear":
        raise ValueError(f"Unsupported c1 sketch module_mode: {cfg.module_mode}")

    layer_ids = sorted({layer_id for _, layer_id in candidates if layer_id is not None})
    if layer_ids:
        selected_layers = set(layer_ids[-cfg.last_n_layers :])
        selected_names = {name for name, layer_id in candidates if layer_id in selected_layers}
        if selected_names:
            return selected_names
    return {name for name, _ in candidates[-cfg.last_n_layers :]}


def _selected_parameters(
    model: nn.Module, module_names: set[str]
    ) -> tuple[list[tuple[str, nn.Parameter]], int, int]:
    named_modules = dict(model.named_modules())
    params: list[tuple[str, nn.Parameter]] = []
    total_numel = 0
    num_modules = 0
    seen_param_ids: set[int] = set()

    for module_name in sorted(module_names):
        module = named_modules[module_name]
        has_param = False

        for param_name, param in module.named_parameters(recurse=True):
            if not isinstance(param, nn.Parameter) or not param.requires_grad or not param.is_leaf:
                continue
            param_id = id(param)
            if param_id in seen_param_ids:
                continue
            seen_param_ids.add(param_id)
            params.append((f"{module_name}.{param_name}", param))
            total_numel += param.numel()
            has_param = True

        if has_param:
            num_modules += 1

    if not params or total_numel <= 0:
        raise ValueError(
            "No trainable parameters found in selected modules for c1 sketch collection. "
            "If you are using FSDP1, set actor.fsdp_config.use_orig_params=true."
        )
    return params, total_numel, num_modules


def _sample_flat_indices(total_numel: int, sketch_dim: int, seed: int) -> torch.Tensor:
    """Sample sorted coordinates without allocating randperm(total_numel).

    A last attention block in an 8B model has tens of millions of parameters;
    torch.randperm(total_numel) would otherwise allocate hundreds of MiB on
    every data-parallel rank merely to retain a few thousand coordinates.
    """
    effective_dim = min(max(int(sketch_dim), 1), total_numel)
    if effective_dim == total_numel:
        return torch.arange(total_numel, dtype=torch.long)

    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    selected: set[int] = set()
    while len(selected) < effective_dim:
        needed = effective_dim - len(selected)
        draws = torch.randint(
            low=0,
            high=total_numel,
            size=(max(2 * needed, 64),),
            generator=generator,
            dtype=torch.long,
        )
        for value in draws.tolist():
            selected.add(int(value))
            if len(selected) == effective_dim:
                break
    return torch.tensor(sorted(selected), dtype=torch.long)


def _linear_coordinate_piece(
    activation: torch.Tensor,
    output_grad: torch.Tensor,
    *,
    kind: str,
    in_features: int,
    indices: torch.Tensor,
) -> torch.Tensor:
    """Exact selected coordinates of a logical Linear parameter gradient.

    Selected-coordinate products are evaluated in bounded coordinate blocks.
    This is algebraically identical to the vectorized expression, but avoids a
    tokens-by-all-selected-coordinates temporary.  Long-response probes with a
    wide sketch can otherwise fragment enough GPU memory that the subsequent
    FSDP reduce-scatter allocation fails.
    """
    if activation.ndim < 2 or output_grad.ndim < 2:
        raise ValueError(
            "Linear coordinate sketch expects activation/output_grad with at least two dimensions, "
            f"got {tuple(activation.shape)} and {tuple(output_grad.shape)}."
        )
    act = activation if activation.ndim == 2 else activation.reshape(-1, activation.shape[-1])
    grad = output_grad if output_grad.ndim == 2 else output_grad.reshape(-1, output_grad.shape[-1])
    if act.shape[0] != grad.shape[0]:
        raise ValueError(f"Linear coordinate token mismatch: act={act.shape[0]} grad={grad.shape[0]}")
    indices = indices.to(device=grad.device, dtype=torch.long, non_blocking=True)
    if kind == "weight":
        coordinate_chunk_size = 1024
        if indices.numel() <= coordinate_chunk_size:
            out_indices = torch.div(indices, in_features, rounding_mode="floor")
            in_indices = torch.remainder(indices, in_features)
            return (grad[:, out_indices] * act[:, in_indices]).sum(dim=0, dtype=torch.float32)

        piece = torch.empty(indices.numel(), dtype=torch.float32, device=grad.device)
        for start in range(0, indices.numel(), coordinate_chunk_size):
            end = min(start + coordinate_chunk_size, indices.numel())
            chunk_indices = indices[start:end]
            out_indices = torch.div(chunk_indices, in_features, rounding_mode="floor")
            in_indices = torch.remainder(chunk_indices, in_features)
            piece[start:end] = (grad[:, out_indices] * act[:, in_indices]).sum(
                dim=0, dtype=torch.float32
            )
        return piece
    if kind == "bias":
        return grad[:, indices].sum(dim=0, dtype=torch.float32)
    raise ValueError(f"Unsupported logical Linear parameter kind: {kind!r}")


def _linear_full_piece(
    activation: torch.Tensor,
    output_grad: torch.Tensor,
    *,
    kind: str,
) -> torch.Tensor:
    """Exact full logical-parameter gradient for one Linear backward.

    This is the dense-coordinate counterpart of ``_linear_coordinate_piece``.
    It avoids materializing a tokens-by-parameters tensor: the weight gradient
    is formed directly by one FP32 matrix multiplication.
    """
    if activation.ndim < 2 or output_grad.ndim < 2:
        raise ValueError(
            "Full Linear gradient expects activation/output_grad with at least two dimensions, "
            f"got {tuple(activation.shape)} and {tuple(output_grad.shape)}."
        )
    act = activation if activation.ndim == 2 else activation.reshape(-1, activation.shape[-1])
    grad = output_grad if output_grad.ndim == 2 else output_grad.reshape(-1, output_grad.shape[-1])
    if act.shape[0] != grad.shape[0]:
        raise ValueError(f"Full Linear gradient token mismatch: act={act.shape[0]} grad={grad.shape[0]}")
    if kind == "weight":
        return torch.mm(grad.to(torch.float32).transpose(0, 1), act.to(torch.float32)).reshape(-1)
    if kind == "bias":
        return grad.sum(dim=0, dtype=torch.float32)
    raise ValueError(f"Unsupported logical Linear parameter kind: {kind!r}")


def _selected_linear_specs(
    model: nn.Module, module_names: set[str]
) -> tuple[list[tuple[str, nn.Module, str, int, int]], int, int]:
    """Return logical Linear parameter blocks, independent of FSDP1 shards."""
    named_modules = dict(model.named_modules())
    specs: list[tuple[str, nn.Module, str, int, int]] = []
    total_numel = 0
    seen_param_ids: set[int] = set()
    num_modules = 0

    for module_name in sorted(module_names):
        module = named_modules[module_name]
        if not isinstance(module, nn.Linear):
            raise ValueError(
                "FSDP1 local c1 sketch currently supports torch.nn.Linear modules only, "
                f"got {type(module).__name__} for {module_name!r}."
            )
        weight = module.weight
        if weight.requires_grad and id(weight) not in seen_param_ids:
            seen_param_ids.add(id(weight))
            out_features = int(module.out_features)
            in_features = int(module.in_features)
            specs.append((f"{module_name}.weight", module, "weight", out_features, in_features))
            total_numel += out_features * in_features
        bias = module.bias
        if bias is not None and bias.requires_grad and id(bias) not in seen_param_ids:
            seen_param_ids.add(id(bias))
            specs.append((f"{module_name}.bias", module, "bias", int(module.out_features), 1))
            total_numel += int(module.out_features)
        num_modules += 1

    if not specs or total_numel <= 0:
        raise ValueError("No trainable logical Linear parameters found for the FSDP1 c1 sketch.")
    return specs, total_numel, num_modules


def _compute_group_grad_scale(
    micro_batch: Any,
    loss_function: Any,
    group_size: int,
    adv_estimator: str,
    eps: float,
) -> float:
    config = loss_function.keywords["config"]
    dp_size = float(tu.get_non_tensor_data(micro_batch, key="dp_size", default=1))
    global_batch_size = float(tu.get_non_tensor_data(micro_batch, key="global_batch_size", default=0))
    loss_agg_mode = config.loss_agg_mode

    if loss_agg_mode == "seq-mean-token-sum":
        scale = dp_size / max(global_batch_size, eps)
    elif loss_agg_mode == "seq-mean-token-sum-norm":
        scale = dp_size / max(global_batch_size, eps)
        loss_scale_factor = config.loss_scale_factor
        if loss_scale_factor is None:
            loss_scale_factor = micro_batch["response_mask"].shape[-1]
        scale /= max(float(loss_scale_factor), eps)
    else:
        raise NotImplementedError(
            f"c1 sketch currently supports seq-mean-token-sum(-norm) only, got {loss_agg_mode!r}."
        )

    if adv_estimator == "grpo":
        return abs(scale) * max(group_size - 1, 1)
    if adv_estimator == "rloo":
        return abs(scale) * max(group_size, 1)
    raise ValueError(f"Unsupported c1 sketch advantage estimator: {adv_estimator!r}")


def _materialize_grad(grad: torch.Tensor) -> torch.Tensor:
    if isinstance(grad, DTensor):
        grad = grad.full_tensor()
    return grad


class GroupGradSketcher:
    def __init__(self, model: nn.Module, loss_function: Any, cfg: GroupGradSketchConfig, group_size: int):
        self.model = model
        self.loss_function = loss_function
        self.cfg = cfg
        self.group_size = group_size
        self._world_size = torch.distributed.get_world_size() if torch.distributed.is_initialized() else 1
        self._use_fsdp2_pre_reduce_hook = self._world_size > 1 and isinstance(model, FSDPModule)
        # FSDP1's logical Linear coordinates use the same local hook on one
        # rank and on multiple ranks.
        self._use_fsdp1_local_hook = isinstance(model, FSDP)
        self._full_coordinates = bool(cfg.full_coordinates)

        if self._full_coordinates and not self._use_fsdp1_local_hook:
            raise ValueError(
                "full-coordinate c1 collection currently requires FSDP1 local Linear hooks."
            )

        if self._world_size > 1 and not (self._use_fsdp2_pre_reduce_hook or self._use_fsdp1_local_hook):
            raise ValueError(
                "c1 sketch multi-process support requires FSDP1 or FSDP2 so rank-local gradients can be "
                "captured before DP synchronization."
            )
        if self._use_fsdp2_pre_reduce_hook:
            install_fsdp2_pre_reduce_patch()

        self._module_names = _select_module_names(model, cfg)
        self._linear_specs: list[tuple[str, nn.Module, str, int, int]] = []
        if self._use_fsdp1_local_hook:
            self._linear_specs, self._total_numel, self._num_modules = _selected_linear_specs(
                model, self._module_names
            )
            self._params: list[tuple[str, nn.Parameter]] = []
        else:
            self._params, self._total_numel, self._num_modules = _selected_parameters(model, self._module_names)
        self._buffer_device = self._resolve_buffer_device()
        if self._use_fsdp1_local_hook:
            self._coord_specs = []
            self._linear_coord_specs, self._effective_dim = self._build_linear_coordinate_specs()
        else:
            self._coord_specs, self._effective_dim = self._build_coordinate_specs()
            self._linear_coord_specs = []
        self._coord_scale = math.sqrt(self._total_numel / self._effective_dim) if self._effective_dim else 1.0
        self._coord_spec_by_fqn = self._build_coord_spec_by_fqn()
        self._pending_micro_vec = torch.zeros(self._effective_dim, dtype=torch.float32, device=self._buffer_device)
        self._pending_has_data = False
        self._activation_stacks: dict[str, list[torch.Tensor]] = {
            name: [] for name in self._module_names
        }
        self._module_hook_handles: list[Any] = []

        self._prev_snapshot = (
            torch.zeros(self._effective_dim, dtype=torch.float32, device=self._buffer_device)
            if not self._use_fsdp1_local_hook
            else torch.zeros(0, dtype=torch.float32, device=self._buffer_device)
        )
        self._sum_vec = torch.zeros(self._effective_dim, dtype=torch.float32, device=self._buffer_device)
        self._sum_sq = torch.zeros((), dtype=torch.float32, device=self._buffer_device)
        self._count = torch.zeros((), dtype=torch.float32, device=self._buffer_device)
        self._current_uid: str | None = None
        self._current_group_vec = torch.zeros(self._effective_dim, dtype=torch.float32, device=self._buffer_device)
        self._completed_group_uids: list[str] = []
        self._completed_group_q_sq_local: list[float] = []
        self._pre_reduce_time_s = 0.0
        self._pre_reduce_calls = 0
        self._pre_reduce_matched_params = 0
        self._pre_reduce_sampled_coords = 0
        self._update_time_s = 0.0
        self._finalize_time_s = 0.0
        self._allreduce_time_s = 0.0

    def _resolve_buffer_device(self) -> torch.device:
        accumulation_device = self.cfg.accumulation_device.lower()
        if accumulation_device == "cpu":
            return torch.device("cpu")
        if accumulation_device == "gpu":
            return next(self.model.parameters()).device
        raise ValueError(f"Unsupported c1 sketch accumulation_device: {self.cfg.accumulation_device!r}")

    def _maybe_sync(self, device: torch.device) -> None:
        if self.cfg.profile_timing and device.type == "cuda":
            torch.cuda.synchronize(device)

    def _build_coordinate_specs(self) -> tuple[list[tuple[str, nn.Parameter, torch.Tensor]], int]:
        sketch_dim = max(int(self.cfg.sketch_dim), 1)
        effective_dim = min(sketch_dim, self._total_numel)
        flat_indices = _sample_flat_indices(self._total_numel, effective_dim, self.cfg.seed)

        coord_specs: list[tuple[str, nn.Parameter, torch.Tensor]] = []
        offset = 0
        for param_fqn, param in self._params:
            next_offset = offset + param.numel()
            mask = (flat_indices >= offset) & (flat_indices < next_offset)
            if mask.any():
                local_indices = (flat_indices[mask] - offset).to(device=param.device, dtype=torch.long)
                coord_specs.append((param_fqn, param, local_indices))
            offset = next_offset
        return coord_specs, effective_dim

    def _build_linear_coordinate_specs(
        self,
    ) -> tuple[list[tuple[str, nn.Module, str, int, int, int, torch.Tensor | None]], int]:
        effective_dim = (
            self._total_numel
            if self._full_coordinates
            else min(max(int(self.cfg.sketch_dim), 1), self._total_numel)
        )
        flat_indices = None
        if not self._full_coordinates:
            flat_indices = _sample_flat_indices(self._total_numel, effective_dim, self.cfg.seed)
        specs: list[tuple[str, nn.Module, str, int, int, int, torch.Tensor | None]] = []
        param_offset = 0
        sketch_offset = 0
        for fqn, module, kind, out_features, in_features in self._linear_specs:
            param_numel = out_features * in_features if kind == "weight" else out_features
            next_offset = param_offset + param_numel
            if self._full_coordinates:
                local_indices = None
                next_sketch_offset = sketch_offset + param_numel
                specs.append(
                    (
                        fqn,
                        module,
                        kind,
                        sketch_offset,
                        next_sketch_offset,
                        in_features,
                        local_indices,
                    )
                )
                sketch_offset = next_sketch_offset
            else:
                assert flat_indices is not None
                mask = (flat_indices >= param_offset) & (flat_indices < next_offset)
                if mask.any():
                    local_indices = (flat_indices[mask] - param_offset).to(dtype=torch.long)
                    next_sketch_offset = sketch_offset + local_indices.numel()
                    specs.append(
                        (
                            fqn,
                            module,
                            kind,
                            sketch_offset,
                            next_sketch_offset,
                            in_features,
                            local_indices,
                        )
                    )
                    sketch_offset = next_sketch_offset
            param_offset = next_offset
        if sketch_offset != effective_dim:
            raise RuntimeError(
                f"FSDP1 c1 sketch coordinate accounting mismatch: {sketch_offset=} {effective_dim=}"
            )
        return specs, effective_dim

    def _build_coord_spec_by_fqn(self) -> dict[str, tuple[int, int, torch.Tensor]]:
        coord_spec_by_fqn: dict[str, tuple[int, int, torch.Tensor]] = {}
        offset = 0
        for param_fqn, _, local_indices in self._coord_specs:
            coord_spec_by_fqn[param_fqn] = (offset, offset + local_indices.numel(), local_indices)
            offset += local_indices.numel()
        return coord_spec_by_fqn

    def _get_local_indices(self, param_fqn: str, device: torch.device) -> tuple[int, int, torch.Tensor] | None:
        spec = self._coord_spec_by_fqn.get(param_fqn)
        if spec is None:
            return None
        start, end, local_indices = spec
        if local_indices.device != device:
            local_indices = local_indices.to(device=device, dtype=torch.long, non_blocking=True)
            self._coord_spec_by_fqn[param_fqn] = (start, end, local_indices)
        return start, end, local_indices

    def _snapshot_sampled_grad(self) -> torch.Tensor:
        pieces: list[torch.Tensor] = []
        for _, param, local_indices in self._coord_specs:
            grad = param.grad
            if grad is None:
                piece = torch.zeros(local_indices.numel(), dtype=torch.float32, device=local_indices.device)
            else:
                grad = _materialize_grad(grad.detach())
                piece = grad.reshape(-1)[local_indices].to(torch.float32)
            pieces.append(piece.to(device=self._buffer_device, dtype=torch.float32))
        if not pieces:
            raise RuntimeError("c1 sketch failed to capture sampled gradients.")
        return torch.cat(pieces, dim=0)

    def _finalize_current_group(self) -> None:
        if self._current_uid is None:
            return
        self._sum_vec += self._current_group_vec
        group_q_sq = torch.dot(self._current_group_vec, self._current_group_vec)
        self._sum_sq += group_q_sq
        self._count += 1.0
        self._completed_group_uids.append(self._current_uid)
        self._completed_group_q_sq_local.append(float(group_q_sq.item()))
        self._current_uid = None
        self._current_group_vec.zero_()

    def hook_context(self) -> Any:
        if self._use_fsdp2_pre_reduce_hook:
            return activate_fsdp2_pre_reduce_collector(self)
        if self._use_fsdp1_local_hook:
            return self._fsdp1_local_hook_context()
        return nullcontext()

    @staticmethod
    def _flatten_tokens(value: torch.Tensor) -> torch.Tensor:
        if value.ndim < 2:
            raise ValueError(f"Expected at least 2-D Linear input/output gradient, got {tuple(value.shape)}")
        if value.ndim == 2:
            return value
        return value.reshape(-1, value.shape[-1])

    def _install_fsdp1_local_hooks(self) -> None:
        specs_by_module: dict[
            int, list[tuple[str, nn.Module, str, int, int, int, torch.Tensor | None]]
        ] = {}
        for spec in self._linear_coord_specs:
            specs_by_module.setdefault(id(spec[1]), []).append(spec)

        for module_name in sorted(self._module_names):
            module_specs = specs_by_module.get(id(dict(self.model.named_modules())[module_name]), [])
            if not module_specs:
                continue
            module = module_specs[0][1]

            def _forward_hook(
                _module: nn.Module,
                inputs: tuple[Any, ...],
                _output: Any,
                *,
                name: str = module_name,
            ) -> None:
                if inputs and isinstance(inputs[0], torch.Tensor):
                    self._activation_stacks[name].append(inputs[0].detach())

            def _backward_hook(
                _module: nn.Module,
                _grad_input: tuple[torch.Tensor | None, ...],
                grad_output: tuple[torch.Tensor | None, ...],
                *,
                name: str = module_name,
                selected_specs: list[
                    tuple[str, nn.Module, str, int, int, int, torch.Tensor | None]
                ] = module_specs,
            ) -> None:
                stack = self._activation_stacks[name]
                if not stack:
                    raise RuntimeError(f"Missing c1 sketch activation for module {name!r}.")
                activation = stack.pop()
                if not grad_output or not isinstance(grad_output[0], torch.Tensor):
                    return
                output_grad = grad_output[0].detach()
                if activation.device != output_grad.device:
                    activation = activation.to(device=output_grad.device, non_blocking=True)
                for _, _, kind, start, end, in_features, cpu_indices in selected_specs:
                    if cpu_indices is None:
                        piece = _linear_full_piece(activation, output_grad, kind=kind)
                        sampled_coords = end - start
                    else:
                        indices = cpu_indices.to(device=output_grad.device, non_blocking=True)
                        piece = _linear_coordinate_piece(
                            activation,
                            output_grad,
                            kind=kind,
                            in_features=in_features,
                            indices=indices,
                        )
                        sampled_coords = int(indices.numel())
                    self._pending_micro_vec[start:end] += piece.to(
                        device=self._buffer_device, dtype=torch.float32
                    )
                    self._pending_has_data = True
                    self._pre_reduce_matched_params += 1
                    self._pre_reduce_sampled_coords += sampled_coords
                self._pre_reduce_calls += 1

            self._module_hook_handles.append(module.register_forward_hook(_forward_hook))
            self._module_hook_handles.append(module.register_full_backward_hook(_backward_hook))

    def _remove_fsdp1_local_hooks(self) -> None:
        for handle in self._module_hook_handles:
            handle.remove()
        self._module_hook_handles.clear()
        for stack in self._activation_stacks.values():
            stack.clear()

    @contextmanager
    def _fsdp1_local_hook_context(self):
        self._install_fsdp1_local_hooks()
        try:
            yield
        finally:
            self._remove_fsdp1_local_hooks()

    def on_fsdp2_pre_reduce(self, fsdp_params: list[Any], unsharded_grads: list[Any]) -> None:
        timer_device = unsharded_grads[0].device if unsharded_grads else self._buffer_device
        self._maybe_sync(timer_device)
        start_time = time.perf_counter()
        matched_params = 0
        sampled_coords = 0
        for fsdp_param, unsharded_grad in zip(fsdp_params, unsharded_grads):
            param_fqn = getattr(fsdp_param, "_param_fqn", None)
            if param_fqn is None:
                continue
            local_spec = self._get_local_indices(str(param_fqn), unsharded_grad.device)
            if local_spec is None:
                continue
            start, end, local_indices = local_spec
            piece = unsharded_grad.detach().reshape(-1)[local_indices].to(device=self._buffer_device, dtype=torch.float32)
            self._pending_micro_vec[start:end] += piece
            self._pending_has_data = True
            matched_params += 1
            sampled_coords += local_indices.numel()
        self._maybe_sync(timer_device)
        self._pre_reduce_time_s += time.perf_counter() - start_time
        self._pre_reduce_calls += 1
        self._pre_reduce_matched_params += matched_params
        self._pre_reduce_sampled_coords += sampled_coords

    def update(self, micro_batch: Any) -> None:
        self._maybe_sync(self._buffer_device)
        start_time = time.perf_counter()
        uid = tu.get_non_tensor_data(micro_batch, key="uid", default=None)
        if uid is None:
            raise ValueError("c1 sketch requires uid metadata so prompt-group shards can be tracked across micro-batches.")

        uid_values = uid.tolist() if hasattr(uid, "tolist") else list(uid)
        if len(set(uid_values)) != 1:
            raise ValueError(
                "c1 sketch requires each actor micro-batch to contain samples from at most one prompt group "
                "(single uid only)."
            )
        uid_value = str(uid_values[0])

        if self._use_fsdp2_pre_reduce_hook or self._use_fsdp1_local_hook:
            if not self._pending_has_data:
                raise RuntimeError("c1 sketch did not capture any rank-local gradients for this micro-batch.")
            delta = self._pending_micro_vec * self._coord_scale
            self._pending_micro_vec.zero_()
            self._pending_has_data = False
        else:
            snapshot = self._snapshot_sampled_grad() * self._coord_scale
            delta = snapshot - self._prev_snapshot
            self._prev_snapshot = snapshot

        adv_estimator = str(
            tu.get_non_tensor_data(micro_batch, key="c1_sketch_adv_estimator", default="grpo")
        ).lower()
        grad_scale = _compute_group_grad_scale(
            micro_batch=micro_batch,
            loss_function=self.loss_function,
            group_size=self.group_size,
            adv_estimator=adv_estimator,
            eps=self.cfg.eps,
        )
        if grad_scale <= self.cfg.eps:
            raise ValueError(f"c1 sketch encountered a degenerate gradient scale: {grad_scale}")

        if self._current_uid is None:
            self._current_uid = uid_value
        elif uid_value != self._current_uid:
            self._finalize_current_group()
            self._current_uid = uid_value

        self._current_group_vec += delta / grad_scale
        self._maybe_sync(self._buffer_device)
        self._update_time_s += time.perf_counter() - start_time

    def _collect_sufficient_stats(self) -> GroupGradSketchSufficientStats | None:
        self._maybe_sync(self._buffer_device)
        finalize_start = time.perf_counter()
        self._finalize_current_group()
        if float(self._count.item()) == 0.0:
            return None

        # Full-coordinate probes can contain hundreds of millions of selected
        # parameters.  Finalization is terminal for this collector, so reuse
        # its sum buffer instead of briefly allocating a fourth dense vector.
        sum_vec = self._sum_vec if self._full_coordinates else self._sum_vec.clone()
        sum_sq = self._sum_sq.clone()
        count = self._count.clone()
        group_uids = list(self._completed_group_uids)
        group_q_sq_local = list(self._completed_group_q_sq_local)

        if self._world_size > 1:
            device = next(self.model.parameters()).device
            sum_vec = sum_vec.to(device=device, dtype=torch.float32, non_blocking=True)
            sum_sq = sum_sq.to(device=device, dtype=torch.float32, non_blocking=True)
            count = count.to(device=device, dtype=torch.float32, non_blocking=True)
            self._maybe_sync(device)
            allreduce_start = time.perf_counter()
            torch.distributed.all_reduce(sum_vec, op=torch.distributed.ReduceOp.SUM)
            torch.distributed.all_reduce(sum_sq, op=torch.distributed.ReduceOp.SUM)
            torch.distributed.all_reduce(count, op=torch.distributed.ReduceOp.SUM)
            self._maybe_sync(device)
            self._allreduce_time_s += time.perf_counter() - allreduce_start

        self._maybe_sync(self._buffer_device)
        self._finalize_time_s += time.perf_counter() - finalize_start
        profile_metrics: dict[str, float] = {}
        if self.cfg.profile_timing:
            profile_metrics.update(
                {
                    "c1_sketch/full_coordinates": float(self._full_coordinates),
                    "c1_sketch/total_numel": float(self._total_numel),
                    "c1_sketch/effective_dim": float(self._effective_dim),
                    "c1_sketch/pre_reduce_calls": float(self._pre_reduce_calls),
                    "c1_sketch/pre_reduce_matched_params": float(self._pre_reduce_matched_params),
                    "c1_sketch/pre_reduce_sampled_coords": float(self._pre_reduce_sampled_coords),
                    "c1_sketch/pre_reduce_time_s": self._pre_reduce_time_s,
                    "c1_sketch/pre_reduce_time_ms_per_call": (
                        1000.0 * self._pre_reduce_time_s / self._pre_reduce_calls
                        if self._pre_reduce_calls > 0
                        else 0.0
                    ),
                    "c1_sketch/update_time_s": self._update_time_s,
                    "c1_sketch/finalize_time_s": self._finalize_time_s,
                    "c1_sketch/allreduce_time_s": self._allreduce_time_s,
                }
            )
        return GroupGradSketchSufficientStats(
            sum_vec=sum_vec,
            sum_sq=sum_sq,
            count=count,
            profile_metrics=profile_metrics,
            group_uids=group_uids,
            group_q_sq=torch.tensor(group_q_sq_local, dtype=torch.float32),
        )

    def finalize_sufficient_stats(self) -> GroupGradSketchSufficientStats | None:
        return self._collect_sufficient_stats()

    def finalize(self) -> dict[str, Metric]:
        stats = self._collect_sufficient_stats()
        if stats is None:
            return {}
        metrics = sketch_metrics_from_sufficient_stats(stats, eps=self.cfg.eps, block_steps=1.0)
        metrics.update(stats.profile_metrics)
        return Metric.from_dict(metrics, aggregation=AggregationType.MEAN)


def sketch_metrics_from_sufficient_stats(
    stats: GroupGradSketchSufficientStats,
    *,
    eps: float,
    block_steps: float,
) -> dict[str, float]:
    return _compute_sketch_metrics(
        sum_vec=stats.sum_vec,
        sum_sq=stats.sum_sq,
        weight_sum=float(stats.count.item()),
        weight_sq_sum=float(stats.count.item()),
        raw_count=float(stats.count.item()),
        eps=eps,
        block_steps=block_steps,
    )


def _compute_sketch_metrics(
    *,
    sum_vec: torch.Tensor,
    sum_sq: torch.Tensor,
    weight_sum: float,
    weight_sq_sum: float,
    raw_count: float,
    eps: float,
    block_steps: float,
) -> dict[str, float]:
    metrics = {
        "c1_sketch/num_groups": float(raw_count),
        "c1_sketch/effective_num_groups": weighted_effective_count(weight_sum, weight_sq_sum, eps=eps),
        "c1_sketch/weight_sum": float(weight_sum),
        "c1_sketch/weight_sq_sum": float(weight_sq_sum),
        "c1_sketch/block_num_steps": float(block_steps),
    }
    if weight_sum <= eps:
        metrics["c1_sketch/c1_base_hat"] = float("nan")
        metrics["c1_sketch/c0_tilde_hat"] = float("nan")
        return metrics

    mean_vec = sum_vec / weight_sum
    c0_hat = float(torch.dot(mean_vec, mean_vec).item())
    denom = weighted_variance_denom(weight_sum, weight_sq_sum, eps=eps)
    if not math.isfinite(denom):
        metrics["c1_sketch/c1_base_hat"] = float("nan")
        metrics["c1_sketch/c0_tilde_hat"] = float("nan")
        return metrics

    centered_sq_sum = float(sum_sq.item()) - weight_sum * c0_hat
    c1_hat = centered_sq_sum / denom
    c0_tilde_hat = c0_hat - weighted_mean_square_bias(weight_sum, weight_sq_sum, eps=eps) * c1_hat
    metrics["c1_sketch/c1_base_hat"] = c1_hat
    metrics["c1_sketch/c0_tilde_hat"] = c0_tilde_hat
    return metrics
