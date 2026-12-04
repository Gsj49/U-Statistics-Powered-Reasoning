"""Opt-in full-coordinate q statistics from the score-only backward.

The retained vectors use the policy-gradient loss sign (-q). Statistics are
computed from sample-local module derivatives before FSDP/DP synchronization.
"""
from contextlib import nullcontext

import torch

from verl.utils import tensordict_utils as tu
from verl.workers.utils.group_grad_sketch import (
    GroupGradSketchSufficientStats, _select_module_names, _selected_linear_specs,
)


class SingleScoreJointAccumulator:
    def __init__(self, model, loss_function, cfg, group_size):
        if not cfg.full_coordinates or group_size < 2:
            raise ValueError("single-score joint probe requires full coordinates and G>=2")
        if loss_function.keywords["config"].loss_agg_mode not in {
            "seq-mean-token-sum", "seq-mean-token-sum-norm"
        }:
            raise ValueError("single-score requires seq-mean-token-sum or seq-mean-token-sum-norm")
        self.cfg, self.group_size = cfg, group_size
        self.names = _select_module_names(model, cfg)
        specs, dim, _ = _selected_linear_specs(model, self.names)
        self.module_specs = {}
        offset = 0
        for _, module, kind, out_features, in_features in specs:
            end = offset + (out_features * in_features if kind == "weight" else out_features)
            self.module_specs.setdefault(id(module), {})[kind] = (offset, end)
            offset = end
        # Sharing one parameter across selected modules needs cross terms in d;
        # reject rather than silently treating the tied uses as separate axes.
        occurrences = []
        for name, module in model.named_modules():
            if name in self.names:
                occurrences += [id(p) for p in module.parameters(recurse=False) if p.requires_grad]
        if len(occurrences) != len(set(occurrences)):
            raise ValueError("single-score does not support tied selected parameters")
        device = next(model.parameters()).device if cfg.accumulation_device == "gpu" else "cpu"
        self.sum_vec = torch.zeros(dim, dtype=torch.float32, device=device)
        self.group_vec = torch.zeros_like(self.sum_vec)
        # Accumulate this scalar in FP64 while retaining the score derivatives'
        # dtype and the FP32 gradient-vector accumulators.
        self.sum_sq = torch.zeros((), dtype=torch.float64, device=device)
        self.uids, self.q_sq = [], []
        self.uid, self.seen = None, 0
        self.prompt_observer = None
        self.observer_rewards, self.observer_diag = [], []
        self.world_size = torch.distributed.get_world_size() if torch.distributed.is_initialized() else 1

    def hook_context(self):
        return nullcontext()

    def start_micro(self, micro_batch):
        uids = tu.get_non_tensor_data(micro_batch, key="uid", default=None)
        if uids is None:
            raise ValueError("single-score requires prompt uid")
        uids = uids.tolist() if hasattr(uids, "tolist") else list(uids)
        if not uids or len(set(map(str, uids))) != 1:
            raise ValueError("single-score microbatch must not cross prompt boundaries")
        uid = str(uids[0])
        if self.uid != uid:
            self._finish_group()
            if uid in self.uids:
                raise ValueError("single-score prompt groups must be contiguous")
            self.uid = uid
        original = micro_batch["joint_probe_original_advantages"].detach().float()
        mask = micro_batch["response_mask"].float()
        lengths = mask.sum(-1)
        if (lengths <= 0).any():
            raise ValueError("single-score requires a nonempty response for every sample")
        self.advantages = (original * mask).sum(-1) / lengths
        # Do not silently accept token-varying advantages or standardized GRPO.
        if not torch.allclose(original * mask, self.advantages[:, None] * mask):
            raise ValueError("single-score requires constant stop-gradient sequence advantages")
        estimator = str(tu.get_non_tensor_data(micro_batch, key="c1_sketch_adv_estimator", default="rloo"))
        if estimator not in {"rloo", "grpo"}:
            raise ValueError("single-score requires RLOO or unstandardized GRPO")
        self.adv_factor = 1.0 if estimator == "rloo" else self.group_size / (self.group_size - 1)
        self.seen += len(uids)
        self.micro_modules = set()

    def record_module(self, module):
        if id(module) in self.micro_modules:
            raise RuntimeError("single-score saw a repeated selected module backward; refusing double count")
        self.micro_modules.add(id(module))

    def add_piece(self, module, sample, kind, weighted_piece, alpha):
        if not torch.isfinite(alpha) or alpha.abs() <= self.cfg.eps:
            raise ValueError("score-only alpha must be finite and nonzero, including when original A=0")
        spec = self.module_specs[id(module)].get(kind)
        if spec is None:
            return
        start, end = spec
        # Restore score-loss sign/normalization/scale BEFORE multiplying by A/G.
        # The internal minus sign matches the existing PG collector's -q.
        weight = -self.advantages[sample] * self.adv_factor / (alpha * self.group_size)
        weight = weight.to(device=self.group_vec.device, dtype=torch.float32)
        self.group_vec[start:end].add_(
            weighted_piece.reshape(-1).to(device=self.group_vec.device, dtype=torch.float32) * weight
        )

    def update(self, micro_batch):
        del micro_batch
        if self.micro_modules != set(self.module_specs):
            raise RuntimeError("single-score missed a selected module backward")

    def observe_score_micro(self, micro_batch, model_output):
        if self.prompt_observer is None:
            return
        self.observer_rewards.extend(micro_batch['token_level_rewards'].sum(-1).detach().float().cpu().tolist())
        self.observer_diag.extend(model_output['ghost_diag_raw'].detach().float().cpu().tolist())

    def _finish_group(self):
        if self.uid is None:
            return
        if self.seen != self.group_size:
            raise ValueError(f"single-score incomplete prompt {self.uid}: {self.seen}!={self.group_size}")
        sq = torch.dot(self.group_vec, self.group_vec)
        self.sum_vec.add_(self.group_vec)
        self.sum_sq.add_(sq)
        self.uids.append(self.uid)
        self.q_sq.append(float(sq))
        if self.prompt_observer is not None:
            self.prompt_observer.add_prompt(self.uid, self.group_vec, self.observer_rewards,
                                            self.observer_diag, q_sq=self.q_sq[-1])
            self.observer_rewards, self.observer_diag = [], []
        self.group_vec.zero_()
        self.uid, self.seen = None, 0

    def finalize_sufficient_stats(self):
        self._finish_group()
        if not self.uids:
            return None
        count = torch.tensor(float(len(self.uids)), device=self.sum_vec.device)
        if self.world_size > 1:
            # Partition complete prompts by rank and sum their statistics.
            for value in (self.sum_vec, self.sum_sq, count):
                torch.distributed.all_reduce(value, op=torch.distributed.ReduceOp.SUM)
        return GroupGradSketchSufficientStats(
            sum_vec=self.sum_vec, sum_sq=self.sum_sq, count=count,
            profile_metrics={"c1_sketch/single_score_backward": 1.0,
                             "c1_sketch/full_coordinates": 1.0,
                             "c1_sketch/total_numel": float(self.sum_vec.numel()),
                             "c1_sketch/effective_dim": float(self.sum_vec.numel())},
            group_uids=self.uids, group_q_sq=torch.tensor(self.q_sq, dtype=torch.float32),
        )
