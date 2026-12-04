# Copyright 2024 Bytedance Ltd. and/or its affiliates
# Copyright 2023-2024 SGLang Team
# Copyright 2025 ModelBest Inc. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
PPO Trainer with Ray-based single controller.
This trainer supports model-agonistic model initialization with huggingface
"""

import json
import math
import os
import time
import uuid
from collections import defaultdict
from copy import deepcopy
from pprint import pprint
from typing import Any, Callable, Iterator, Optional

import numpy as np
import torch
from omegaconf import OmegaConf, open_dict
from torch.utils.data import Dataset, Sampler
from torchdata.stateful_dataloader import StatefulDataLoader
from tqdm import tqdm

from verl import DataProto
from verl.workers.utils.single_score_config import use_single_score_backward
from verl.experimental.dataset.sampler import AbstractCurriculumSampler, AdaptiveGroupSizeBatchSampler
from verl.protocol import pad_dataproto_to_divisor, unpad_dataproto
from verl.single_controller.ray import RayClassWithInitArgs, RayWorkerGroup, ResourcePoolManager
from verl.single_controller.ray.base import create_colocated_worker_cls
from verl.trainer.config import AlgoConfig
from verl.trainer.distillation.losses import is_distillation_enabled
from verl.trainer.ppo import core_algos
from verl.trainer.ppo.adaptive_g import AdaptiveGController
from verl.trainer.ppo.joint_probe_history import JointProbeEMA
from verl.trainer.ppo.core_algos import AdvantageEstimator, agg_loss
from verl.trainer.ppo.joint_probe import (
    JointProbeSettings,
    aggregate_probe_rounds,
    aligned_probe_group_count,
    aligned_probe_micro_batch_size,
    apply_unbiased_c_correction,
    homogeneous_probe_group_size,
    pooled_sketch_c1_from_sufficient_stats,
)
from verl.trainer.ppo.metric_utils import (
    compute_data_metrics,
    compute_throughout_metrics,
    compute_timing_metrics,
    compute_variance_proxy_metrics,
    process_validation_metrics,
)
from verl.trainer.ppo.reward import extract_reward
from verl.trainer.ppo.utils import (
    Role,
    WorkerType,
    need_critic,
    need_reference_policy,
    need_reward_model,
    need_teacher_policy,
)
from verl.utils import tensordict_utils as tu
from verl.utils.checkpoint.checkpoint_manager import find_latest_ckpt_path, should_save_ckpt_esi
from verl.utils.config import omega_conf_to_dataclass
from verl.utils.debug import marked_timer
from verl.utils.import_utils import load_class_from_fqn
from verl.utils.metric import reduce_metrics
from verl.utils.py_functional import rename_dict
from verl.utils.rollout_skip import RolloutSkip
from verl.utils.seqlen_balancing import calculate_workload, get_seqlen_balanced_partitions, log_seqlen_unbalance
from verl.utils.adaptive_g_history import ProbeBlockAccumulator
from verl.utils.group_allocation import group_size_counts
from verl.utils.torch_functional import masked_mean
from verl.utils.tracking import ValidationGenerationsLogger
from verl.workers.config import DistillationConfig, EngineConfig
from verl.workers.utils.padding import left_right_2_no_padding, no_padding_2_padding


def apply_kl_penalty(data: DataProto, kl_ctrl: core_algos.AdaptiveKLController, kl_penalty="kl"):
    """Apply KL penalty to the token-level rewards.

    This function computes the KL divergence between the reference policy and current policy,
    then applies a penalty to the token-level rewards based on this divergence.

    Args:
        data (DataProto): The data containing batched model outputs and inputs.
        kl_ctrl (core_algos.AdaptiveKLController): Controller for adaptive KL penalty.
        kl_penalty (str, optional): Type of KL penalty to apply. Defaults to "kl".

    Returns:
        tuple: A tuple containing:
            - The updated data with token-level rewards adjusted by KL penalty
            - A dictionary of metrics related to the KL penalty
    """
    response_mask = data.batch["response_mask"]
    token_level_scores = data.batch["token_level_scores"]
    batch_size = data.batch.batch_size[0]

    # compute kl between ref_policy and current policy
    # When apply_kl_penalty, algorithm.use_kl_in_reward=True, so the reference model has been enabled.
    kld = core_algos.kl_penalty(
        data.batch["old_log_probs"], data.batch["ref_log_prob"], kl_penalty=kl_penalty
    )  # (batch_size, response_length)
    kld = kld * response_mask
    beta = kl_ctrl.value

    token_level_rewards = token_level_scores - beta * kld

    current_kl = masked_mean(kld, mask=response_mask, axis=-1)  # average over sequence
    current_kl = torch.mean(current_kl, dim=0).item()

    # according to https://github.com/huggingface/trl/blob/951ca1841f29114b969b57b26c7d3e80a39f75a0/trl/trainer/ppo_trainer.py#L837
    kl_ctrl.update(current_kl=current_kl, n_steps=batch_size)
    data.batch["token_level_rewards"] = token_level_rewards

    metrics = {"actor/reward_kl_penalty": current_kl, "actor/reward_kl_penalty_coeff": beta}

    return data, metrics


def compute_response_mask(data: DataProto):
    """Compute the attention mask for the response part of the sequence.

    This function extracts the portion of the attention mask that corresponds to the model's response,
    which is used for masking computations that should only apply to response tokens.

    Args:
        data (DataProto): The data containing batched model outputs and inputs.

    Returns:
        torch.Tensor: The attention mask for the response tokens.
    """
    responses = data.batch["responses"]
    response_length = responses.size(1)
    attention_mask = data.batch["attention_mask"]
    return attention_mask[:, -response_length:]


def compute_advantage(
    data: DataProto,
    adv_estimator: AdvantageEstimator,
    gamma: float = 1.0,
    lam: float = 1.0,
    num_repeat: int = 1,
    norm_adv_by_std_in_grpo: bool = True,
    config: Optional[AlgoConfig] = None,
) -> DataProto:
    """Compute advantage estimates for policy optimization.

    This function computes advantage estimates using various estimators like GAE, GRPO, REINFORCE++, etc.
    The advantage estimates are used to guide policy optimization in RL algorithms.

    Args:
        data (DataProto): The data containing batched model outputs and inputs.
        adv_estimator (AdvantageEstimator): The advantage estimator to use (e.g., GAE, GRPO, REINFORCE++).
        gamma (float, optional): Discount factor for future rewards. Defaults to 1.0.
        lam (float, optional): Lambda parameter for GAE. Defaults to 1.0.
        num_repeat (int, optional): Number of times to repeat the computation. Defaults to 1.
        norm_adv_by_std_in_grpo (bool, optional): Whether to normalize advantages by standard deviation in
            GRPO. Defaults to True.
        config (dict, optional): Configuration dictionary for algorithm settings. Defaults to None.

    Returns:
        DataProto: The updated data with computed advantages and returns.
    """
    # Back-compatible with trainers that do not compute response mask in fit
    if "response_mask" not in data.batch.keys():
        data.batch["response_mask"] = compute_response_mask(data)
    # prepare response group
    if adv_estimator == AdvantageEstimator.GAE:
        # Compute advantages and returns using Generalized Advantage Estimation (GAE)
        advantages, returns = core_algos.compute_gae_advantage_return(
            token_level_rewards=data.batch["token_level_rewards"],
            values=data.batch["values"],
            response_mask=data.batch["response_mask"],
            gamma=gamma,
            lam=lam,
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
        if config.get("use_pf_ppo", False):
            data = core_algos.compute_pf_ppo_reweight_data(
                data,
                config.pf_ppo.get("reweight_method"),
                config.pf_ppo.get("weight_pow"),
            )
    elif adv_estimator == AdvantageEstimator.GRPO:
        # Initialize the mask for GRPO calculation
        grpo_calculation_mask = data.batch["response_mask"]

        # Call compute_grpo_outcome_advantage with parameters matching its definition
        advantages, returns = core_algos.compute_grpo_outcome_advantage(
            token_level_rewards=data.batch["token_level_rewards"],
            response_mask=grpo_calculation_mask,
            index=data.non_tensor_batch["uid"],
            norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    else:
        # handle all other adv estimator type other than GAE and GRPO
        adv_estimator_fn = core_algos.get_adv_estimator_fn(adv_estimator)
        adv_kwargs = {
            "token_level_rewards": data.batch["token_level_rewards"],
            "response_mask": data.batch["response_mask"],
            "config": config,
        }
        if "uid" in data.non_tensor_batch:  # optional
            adv_kwargs["index"] = data.non_tensor_batch["uid"]
        if "reward_baselines" in data.batch:  # optional
            adv_kwargs["reward_baselines"] = data.batch["reward_baselines"]
        # GDPO: pass raw data for per-dimension reward extraction
        if adv_estimator in (AdvantageEstimator.GDPO, "gdpo"):
            adv_kwargs["non_tensor_batch"] = data.non_tensor_batch
            adv_kwargs["batch"] = data.batch
        # Add sum_pi_squared for Optimal Token Baseline
        if adv_estimator in (AdvantageEstimator.OPTIMAL_TOKEN_BASELINE, AdvantageEstimator.TIR_OPTIMAL_TOKEN_BASELINE):
            # Check if sum_pi_squared is available
            assert "sum_pi_squared" in data.batch, (
                "Step-dependent optimal baseline requires sum_pi_squared from actor. "
                "Please set actor.calculate_sum_pi_squared=True in config."
            )
            adv_kwargs["sum_pi_squared"] = data.batch["sum_pi_squared"]
            # old_log_probs needed for path-variance proxy: w_t = 1 - 2*exp(old_log_probs) + sum_pi_squared
            adv_kwargs["old_log_probs"] = data.batch["old_log_probs"]
            # Get pre-computed rollout IS weights if available
            rollout_is_weights = data.batch.get("rollout_is_weights", None)
            adv_kwargs["rollout_is_weights"] = rollout_is_weights

        # calculate advantage estimator
        advantages, returns = adv_estimator_fn(**adv_kwargs)
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    return data


class RayPPOTrainer:
    """Distributed PPO trainer using Ray for scalable reinforcement learning.

    This trainer orchestrates distributed PPO training across multiple nodes and GPUs,
    managing actor rollouts, critic training, and reward computation with Ray backend.
    Supports various model architectures including FSDP, Megatron, vLLM, and SGLang integration.
    """

    # TODO: support each role have individual ray_worker_group_cls,
    # i.e., support different backend of different role
    def __init__(
        self,
        config,
        tokenizer,
        role_worker_mapping: dict[Role, WorkerType],
        resource_pool_manager: ResourcePoolManager,
        ray_worker_group_cls: type[RayWorkerGroup] = RayWorkerGroup,
        processor=None,
        train_dataset: Optional[Dataset] = None,
        val_dataset: Optional[Dataset] = None,
        collate_fn=None,
        train_sampler: Optional[Sampler] = None,
        device_name=None,
    ):
        """
        Initialize distributed PPO trainer with Ray backend.
        Note that this trainer runs on the driver process on a single CPU/GPU node.

        Args:
            config: Configuration object containing training parameters.
            tokenizer: Tokenizer used for encoding and decoding text.
            role_worker_mapping (dict[Role, WorkerType]): Mapping from roles to worker classes.
            resource_pool_manager (ResourcePoolManager): Manager for Ray resource pools.
            ray_worker_group_cls (RayWorkerGroup, optional): Class for Ray worker groups. Defaults to RayWorkerGroup.
            processor: Optional data processor, used for multimodal data
            train_dataset (Optional[Dataset], optional): Training dataset. Defaults to None.
            val_dataset (Optional[Dataset], optional): Validation dataset. Defaults to None.
            collate_fn: Function to collate data samples into batches.
            train_sampler (Optional[Sampler], optional): Sampler for the training dataset. Defaults to None.
            device_name (str, optional): Device name for training (e.g., "cuda", "cpu"). Defaults to None.
        """

        # Store the tokenizer for text processing
        self.tokenizer = tokenizer
        self.processor = processor
        self.config = config

        self.hybrid_engine = config.actor_rollout_ref.hybrid_engine
        assert self.hybrid_engine, "Currently, only support hybrid engine"

        if self.hybrid_engine:
            assert Role.ActorRollout in role_worker_mapping or Role.ActorRolloutRef in role_worker_mapping, (
                f"{role_worker_mapping.keys()=}"
            )

        self.role_worker_mapping = role_worker_mapping
        self.resource_pool_manager = resource_pool_manager
        self.use_reference_policy = need_reference_policy(self.config)
        self.use_teacher_policy = need_teacher_policy(self.config)

        self.use_rm = need_reward_model(self.config)

        self.use_critic = need_critic(self.config)
        self.ray_worker_group_cls = ray_worker_group_cls
        self.device_name = device_name if device_name else self.config.trainer.device
        self.validation_generations_logger = ValidationGenerationsLogger(
            project_name=self.config.trainer.project_name,
            experiment_name=self.config.trainer.experiment_name,
        )

        # if ref_in_actor is True, the reference policy will be actor without lora applied
        lora_rank = config.actor_rollout_ref.model.get("lora", {}).get("rank", 0)
        if lora_rank <= 0:
            lora_rank = config.actor_rollout_ref.model.get("lora_rank", 0)
        self.ref_in_actor = lora_rank > 0 or config.actor_rollout_ref.model.get("lora_adapter_path") is not None

        # define in-reward KL control
        # kl loss control currently not suppoorted
        if self.config.algorithm.use_kl_in_reward:
            self.kl_ctrl_in_reward = core_algos.get_kl_controller(self.config.algorithm.kl_ctrl)

        self.use_prefix_grouper = self.config.actor_rollout_ref.actor.get("use_prefix_grouper", False)
        self.use_legacy_worker_impl = config.trainer.get("use_legacy_worker_impl", "auto")
        self._adaptive_g = AdaptiveGController.from_config(self.config)

        self._create_dataloader(train_dataset, val_dataset, collate_fn, train_sampler)

        self.checkpoint_manager = None
        self._latest_c1_probe_stats_global: dict[str, float] = {}
        self._latest_joint_probe_metrics: dict[str, float] = {}
        self._joint_probe_history = JointProbeEMA()
        self._unbiased_ema_state: dict[str, float] = {}
        self._ghost_probe_block_accumulator = ProbeBlockAccumulator()
        self._adaptive_g_epoch_step_index = 0
        self._adaptive_g_epoch_total_steps = 1
        self._adaptive_g_epoch_boundary = False

    def _create_dataloader(self, train_dataset, val_dataset, collate_fn, train_sampler: Optional[Sampler]):
        """
        Creates the train and validation dataloaders.
        """
        # TODO: we have to make sure the batch size is divisible by the dp size
        from verl.trainer.main_ppo import create_rl_dataset, create_rl_sampler

        if train_dataset is None:
            train_dataset = create_rl_dataset(
                self.config.data.train_files,
                self.config.data,
                self.tokenizer,
                self.processor,
                max_samples=self.config.data.get("train_max_samples", -1),
            )
        if val_dataset is None:
            val_dataset = create_rl_dataset(
                self.config.data.val_files,
                self.config.data,
                self.tokenizer,
                self.processor,
                max_samples=self.config.data.get("val_max_samples", -1),
            )
        self.train_dataset, self.val_dataset = train_dataset, val_dataset

        if train_sampler is None:
            train_sampler = create_rl_sampler(self.config.data, self.train_dataset)
        if collate_fn is None:
            from verl.utils.dataset.rl_dataset import collate_fn as default_collate_fn

            collate_fn = default_collate_fn
        # Fixed independent joint probes sample from the training dataset with
        # their own deterministic index stream.  Keep the collator so those
        # samples never advance or otherwise perturb the training dataloader.
        self._train_collate_fn = collate_fn

        num_workers = self.config.data["dataloader_num_workers"]

        if self._adaptive_g.enabled:
            if num_workers != 0:
                print(
                    "Warning: adaptive_g forces data.dataloader_num_workers=0 so runtime group-size updates "
                    "take effect on the very next batch without worker-side prefetch lag."
                )
                num_workers = 0
            adaptive_batch_sampler = AdaptiveGroupSizeBatchSampler(
                base_sampler=train_sampler,
                response_budget=self._adaptive_g.response_budget,
                initial_group_size=self._adaptive_g.current_group_size,
                fractional=self._adaptive_g.fractional,
                min_group_size=int(math.ceil(self._adaptive_g.min_group_size)),
                dp_size=self._adaptive_g.dp_size,
            )
            self._adaptive_g.attach_batch_sampler(adaptive_batch_sampler)
            self.train_dataloader = StatefulDataLoader(
                dataset=self.train_dataset,
                batch_sampler=adaptive_batch_sampler,
                num_workers=num_workers,
                collate_fn=collate_fn,
            )
        else:
            self.train_dataloader = StatefulDataLoader(
                dataset=self.train_dataset,
                batch_size=self.config.data.get("gen_batch_size", self.config.data.train_batch_size),
                num_workers=num_workers,
                drop_last=True,
                collate_fn=collate_fn,
                sampler=train_sampler,
            )

        val_batch_size = self.config.data.val_batch_size  # Prefer config value if set
        if val_batch_size is None:
            val_batch_size = len(self.val_dataset)

        self.val_dataloader = StatefulDataLoader(
            dataset=self.val_dataset,
            batch_size=val_batch_size,
            num_workers=num_workers,
            shuffle=self.config.data.get("validation_shuffle", True),
            drop_last=False,
            collate_fn=collate_fn,
        )

        assert len(self.train_dataloader) >= 1, "Train dataloader is empty!"
        assert len(self.val_dataloader) >= 1, "Validation dataloader is empty!"

        print(
            f"Size of train dataloader: {len(self.train_dataloader)}, Size of val dataloader: "
            f"{len(self.val_dataloader)}"
        )

        total_training_steps = len(self.train_dataloader) * self.config.trainer.total_epochs

        if self.config.trainer.total_training_steps is not None:
            total_training_steps = self.config.trainer.total_training_steps
        elif self._adaptive_g.enabled:
            print(
                "Warning: adaptive_g changes prompt batch size over time. "
                "Set trainer.total_training_steps explicitly if you need an exact step budget."
            )

        self.total_training_steps = total_training_steps
        print(f"Total training steps: {self.total_training_steps}")

        try:
            OmegaConf.set_struct(self.config, True)
            with open_dict(self.config):
                if OmegaConf.select(self.config, "actor_rollout_ref.actor.optim"):
                    self.config.actor_rollout_ref.actor.optim.total_training_steps = total_training_steps
                if OmegaConf.select(self.config, "critic.optim"):
                    self.config.critic.optim.total_training_steps = total_training_steps
        except Exception as e:
            print(f"Warning: Could not set total_training_steps in config. Structure missing? Error: {e}")

    def _get_runtime_group_size(self) -> "int | float":
        if self._adaptive_g.enabled:
            return self._adaptive_g.current_group_size
        return int(self.config.actor_rollout_ref.rollout.n)

    def _get_runtime_group_size_counts(self, num_prompts: int) -> "list[int] | None":
        """Per-prompt rollout counts in fractional adaptive-G mode; None means uniform groups."""
        if not (self._adaptive_g.enabled and self._adaptive_g.fractional):
            return None
        return group_size_counts(self._adaptive_g.response_budget, num_prompts)

    def _get_runtime_prompt_batch_size(self) -> int:
        if self._adaptive_g.enabled:
            return self._adaptive_g.current_prompt_batch_size
        return int(self.config.data.get("gen_batch_size", self.config.data.train_batch_size))

    def _filter_groups_enabled(self) -> bool:
        filter_cfg = self.config.algorithm.get("filter_groups", None)
        return bool(filter_cfg is not None and filter_cfg.get("enable", False))

    def _get_runtime_train_prompt_batch_size(self) -> int:
        if self._adaptive_g.enabled:
            return self._adaptive_g.current_prompt_batch_size
        return int(self.config.data.train_batch_size)

    def _get_prompt_batch_size_from_batch(self, batch: DataProto) -> int:
        uid_array = batch.non_tensor_batch.get("uid", None)
        if uid_array is not None:
            return len(dict.fromkeys(uid_array.tolist()))
        if self._adaptive_g.enabled and self._adaptive_g.fractional:
            raise ValueError("fractional adaptive_g requires uid to be present to infer the prompt batch size.")
        group_size = self._get_runtime_group_size()
        if len(batch) % group_size != 0:
            raise ValueError(
                f"Unable to infer prompt batch size: batch_size={len(batch)} is not divisible by group_size={group_size}."
            )
        return len(batch) // group_size

    def _dump_generations(self, inputs, outputs, gts, scores, reward_extra_infos_dict, dump_path):
        """Dump rollout/validation samples as JSONL."""
        os.makedirs(dump_path, exist_ok=True)
        filename = os.path.join(dump_path, f"{self.global_steps}.jsonl")

        n = len(inputs)
        base_data = {
            "input": inputs,
            "output": outputs,
            "gts": gts,
            "score": scores,
            "step": [self.global_steps] * n,
        }

        for k, v in reward_extra_infos_dict.items():
            if len(v) == n:
                base_data[k] = v

        lines = []
        for i in range(n):
            entry = {k: v[i] for k, v in base_data.items()}
            lines.append(json.dumps(entry, ensure_ascii=False))

        with open(filename, "w") as f:
            f.write("\n".join(lines) + "\n")

        print(f"Dumped generations to {filename}")

    def _log_rollout_data(
        self, batch: DataProto, reward_extra_infos_dict: dict, timing_raw: dict, rollout_data_dir: str
    ):
        """Log rollout data to disk.
        Args:
            batch (DataProto): The batch containing rollout data
            reward_extra_infos_dict (dict): Additional reward information to log
            timing_raw (dict): Timing information for profiling
            rollout_data_dir (str): Directory path to save the rollout data
        """
        with marked_timer("dump_rollout_generations", timing_raw, color="green"):
            inputs = self.tokenizer.batch_decode(batch.batch["prompts"], skip_special_tokens=True)
            outputs = self.tokenizer.batch_decode(batch.batch["responses"], skip_special_tokens=True)
            scores = batch.batch["token_level_scores"].sum(-1).cpu().tolist()
            sample_gts = [item.non_tensor_batch.get("reward_model", {}).get("ground_truth", None) for item in batch]

            reward_extra_infos_to_dump = reward_extra_infos_dict.copy()
            if "request_id" in batch.non_tensor_batch:
                reward_extra_infos_dict.setdefault(
                    "request_id",
                    batch.non_tensor_batch["request_id"].tolist(),
                )

            self._dump_generations(
                inputs=inputs,
                outputs=outputs,
                gts=sample_gts,
                scores=scores,
                reward_extra_infos_dict=reward_extra_infos_to_dump,
                dump_path=rollout_data_dir,
            )

    def _maybe_log_val_generations(self, inputs, outputs, scores):
        """Log a table of validation samples to the configured logger (wandb or swanlab)"""

        generations_to_log = self.config.trainer.log_val_generations

        if generations_to_log == 0:
            return

        import numpy as np

        # Create tuples of (input, output, score) and sort by input text
        samples = list(zip(inputs, outputs, scores, strict=True))
        samples.sort(key=lambda x: x[0])  # Sort by input text

        # Use fixed random seed for deterministic shuffling
        rng = np.random.RandomState(42)
        rng.shuffle(samples)

        # Take first N samples after shuffling
        samples = samples[:generations_to_log]

        # Log to each configured logger
        self.validation_generations_logger.log(self.config.trainer.logger, samples, self.global_steps)

    def _get_gen_batch(self, batch: DataProto) -> DataProto:
        reward_keys = set({"data_source", "reward_model", "extra_info", "uid"}) & batch.non_tensor_batch.keys()

        # pop those keys for generation
        batch_keys_to_pop = []
        non_tensor_batch_keys_to_pop = set(batch.non_tensor_batch.keys()) - reward_keys
        gen_batch = batch.pop(
            batch_keys=batch_keys_to_pop,
            non_tensor_batch_keys=list(non_tensor_batch_keys_to_pop),
        )

        # For agent loop, we need reward model keys to compute score.
        gen_batch.non_tensor_batch.update(batch.non_tensor_batch)

        return gen_batch

    def _compute_reward_colocate(self, batch: DataProto) -> tuple[torch.Tensor, dict[str, Any]] | torch.Tensor:
        """
        compute reward use colocate reward model
        """
        assert self.reward_loop_manager is not None, "RewardLoopManager is None"
        batch_reward = self.reward_loop_manager.compute_rm_score(batch)
        return batch_reward

    def _should_compute_teacher_colocate(self, batch: DataProto) -> bool:
        return self.use_teacher_policy and not self.distillation_config.teacher_model.enable_resource_pool

    def _compute_teacher_colocate(self, batch: DataProto) -> DataProto:
        """Compute teacher logprobs after rollout when teacher and student are colocated."""
        assert self.teacher_model_manager is not None, "TeacherModelManager is None"
        teacher_batch = self.teacher_model_manager.compute_logprobs(batch)
        if "teacher_multi_modal_data" in batch.non_tensor_batch:
            batch.pop(non_tensor_batch_keys=["teacher_multi_modal_data"])
        return teacher_batch

    def _assign_rollout_uids(self, batch: DataProto) -> None:
        batch.non_tensor_batch["uid"] = np.array([str(uuid.uuid4()) for _ in range(len(batch))], dtype=object)

    def _accumulate_rollout_timing(self, timing_raw: dict[str, float], rollout_timing: dict[str, Any]) -> None:
        for key, value in rollout_timing.items():
            timing_raw[key] = timing_raw.get(key, 0.0) + float(value)

    def _attach_training_batch_meta(self, batch: DataProto) -> None:
        batch.meta_info["global_token_num"] = torch.sum(batch.batch["attention_mask"], dim=-1).tolist()
        if "multi_modal_inputs" not in batch.non_tensor_batch:
            return
        images_seqlens_all = []
        for multi_modal_input in batch.non_tensor_batch["multi_modal_inputs"]:
            if "image_grid_thw" not in multi_modal_input.keys():
                continue
            images_seqlens_all.extend(multi_modal_input["images_seqlens"].tolist())
        batch.meta_info["images_seqlens"] = images_seqlens_all

    def _generate_and_score_prompt_batch(
        self,
        prompt_batch: DataProto,
        *,
        group_size: "int | float",
        timing_raw: dict[str, float],
        curr_step_profile: bool,
        sleep_replicas_after_generation: bool = True,
        group_size_counts: "list[int] | None" = None,
    ) -> tuple[DataProto, dict[str, Any]]:
        if group_size_counts is not None and len(group_size_counts) != len(prompt_batch):
            raise ValueError(
                f"group_size_counts has {len(group_size_counts)} entries but the prompt batch has "
                f"{len(prompt_batch)} prompts."
            )
        prompt_batch.meta_info["temperature"] = self.config.actor_rollout_ref.rollout.temperature
        self._assign_rollout_uids(prompt_batch)

        gen_batch = self._get_gen_batch(prompt_batch)
        gen_batch.meta_info["global_steps"] = self.global_steps
        if group_size_counts is not None:
            gen_batch_output = gen_batch.sample_level_repeat(group_size_counts)
        else:
            gen_batch_output = gen_batch.repeat(repeat_times=group_size, interleave=True)

        with marked_timer("gen", timing_raw, color="red"):
            if curr_step_profile:
                self.async_rollout_manager.start_profile()
            gen_batch_output = self.async_rollout_manager.generate_sequences(gen_batch_output)
            if sleep_replicas_after_generation:
                self.checkpoint_manager.sleep_replicas()
            if curr_step_profile:
                self.async_rollout_manager.stop_profile()

            self._accumulate_rollout_timing(timing_raw, gen_batch_output.meta_info.get("timing", {}))
            gen_batch_output.meta_info.pop("timing", None)

        if self.config.algorithm.adv_estimator == AdvantageEstimator.REMAX:
            with marked_timer("gen_max", timing_raw, color="purple"):
                gen_baseline_batch = deepcopy(gen_batch)
                gen_baseline_batch.meta_info["do_sample"] = False
                if curr_step_profile:
                    self.async_rollout_manager.start_profile()
                gen_baseline_output = self.async_rollout_manager.generate_sequences(gen_baseline_batch)
                if sleep_replicas_after_generation:
                    self.checkpoint_manager.sleep_replicas()
                if curr_step_profile:
                    self.async_rollout_manager.stop_profile()

                baseline_batch = deepcopy(prompt_batch).union(gen_baseline_output)
                if self.use_rm and "rm_scores" not in baseline_batch.batch.keys():
                    baseline_reward = self._compute_reward_colocate(baseline_batch)
                    baseline_batch = baseline_batch.union(baseline_reward)
                baseline_reward_tensor, _ = extract_reward(baseline_batch)
                prompt_batch.batch["reward_baselines"] = baseline_reward_tensor.sum(dim=-1)

        if group_size_counts is not None:
            rollout_batch = prompt_batch.sample_level_repeat(group_size_counts)
        else:
            rollout_batch = prompt_batch.repeat(repeat_times=group_size, interleave=True)
        rollout_batch = rollout_batch.union(gen_batch_output)

        if "response_mask" not in rollout_batch.batch.keys():
            rollout_batch.batch["response_mask"] = compute_response_mask(rollout_batch)

        with marked_timer("reward", timing_raw, color="yellow"):
            if self.use_rm and "rm_scores" not in rollout_batch.batch.keys():
                batch_reward = self._compute_reward_colocate(rollout_batch)
                rollout_batch = rollout_batch.union(batch_reward)

            reward_tensor, reward_extra_infos_dict = extract_reward(rollout_batch)
            rollout_batch.batch["token_level_scores"] = reward_tensor
            if reward_extra_infos_dict:
                rollout_batch.non_tensor_batch.update({k: np.array(v) for k, v in reward_extra_infos_dict.items()})
            if not self.config.algorithm.use_kl_in_reward:
                rollout_batch.batch["token_level_rewards"] = rollout_batch.batch["token_level_scores"]

        return rollout_batch, reward_extra_infos_dict

    def _get_filter_group_metric_values(self, batch: DataProto, metric_name: str) -> np.ndarray:
        if metric_name == "seq_final_reward":
            if "token_level_rewards" not in batch.batch.keys():
                raise ValueError("filter_groups.metric=seq_final_reward requires token_level_rewards to be available.")
            return batch.batch["token_level_rewards"].sum(dim=-1).detach().cpu().numpy()
        if metric_name == "seq_reward":
            return batch.batch["token_level_scores"].sum(dim=-1).detach().cpu().numpy()
        if metric_name in batch.non_tensor_batch:
            return np.asarray(batch.non_tensor_batch[metric_name], dtype=np.float32)
        if metric_name in batch.batch.keys():
            value = batch.batch[metric_name]
            if value.ndim > 1:
                value = value.sum(dim=-1)
            return value.detach().cpu().numpy()
        raise ValueError(
            f"filter_groups.metric={metric_name!r} is not present in reward extras or tensor batch. "
            f"Available reward extras: {list(batch.non_tensor_batch.keys())}."
        )

    def _filter_dapo_prompt_groups(
        self, batch: DataProto, *, group_size: int, metric_name: str
    ) -> tuple[DataProto | None, dict[str, float]]:
        metric_values = self._get_filter_group_metric_values(batch, metric_name)
        uids = batch.non_tensor_batch.get("uid", None)
        if uids is None:
            raise ValueError("DAPO dynamic sampling requires uid in non_tensor_batch.")

        prompt_uid2metric_vals: dict[str, list[float]] = defaultdict(list)
        prompt_uid2idxs: dict[str, list[int]] = defaultdict(list)
        for idx, (uid, metric_val) in enumerate(zip(uids, metric_values, strict=True)):
            prompt_uid = str(uid)
            prompt_uid2metric_vals[prompt_uid].append(float(metric_val))
            prompt_uid2idxs[prompt_uid].append(idx)

        bad_group_sizes = {uid: len(idxs) for uid, idxs in prompt_uid2idxs.items() if len(idxs) != group_size}
        if bad_group_sizes:
            raise ValueError(
                "DAPO dynamic sampling expects complete prompt groups before filtering. "
                f"Expected group_size={group_size}, got mismatched groups={bad_group_sizes}."
            )

        kept_prompt_uids = [
            uid
            for uid, values in prompt_uid2metric_vals.items()
            if np.std(np.asarray(values, dtype=np.float32)) > 0 or len(values) == 1
        ]
        kept_uid_set = set(kept_prompt_uids)
        kept_traj_idxs = [idx for idx, uid in enumerate(uids) if str(uid) in kept_uid_set]

        candidate_prompt_count = len(prompt_uid2idxs)
        kept_prompt_count = len(kept_prompt_uids)
        metrics = {
            "dapo/candidate_prompt_count": float(candidate_prompt_count),
            "dapo/kept_prompt_count": float(kept_prompt_count),
            "dapo/rejected_prompt_count": float(candidate_prompt_count - kept_prompt_count),
            "dapo/filter_keep_ratio": float(kept_prompt_count / candidate_prompt_count)
            if candidate_prompt_count > 0
            else float("nan"),
        }
        if not kept_traj_idxs:
            return None, metrics
        return batch[kept_traj_idxs], metrics

    def _select_first_prompt_groups(self, batch: DataProto, *, num_prompt_groups: int, group_size: int) -> DataProto:
        uids = batch.non_tensor_batch.get("uid", None)
        if uids is None:
            raise ValueError("Cannot select prompt groups without uid in non_tensor_batch.")

        selected_uids: list[str] = []
        seen: set[str] = set()
        for uid in uids:
            prompt_uid = str(uid)
            if prompt_uid in seen:
                continue
            seen.add(prompt_uid)
            selected_uids.append(prompt_uid)
            if len(selected_uids) == num_prompt_groups:
                break

        if len(selected_uids) < num_prompt_groups:
            raise ValueError(
                f"Requested {num_prompt_groups} prompt groups but only found {len(selected_uids)} in batch."
            )

        selected_uid_set = set(selected_uids)
        selected_idxs = [idx for idx, uid in enumerate(uids) if str(uid) in selected_uid_set]
        expected_traj_count = num_prompt_groups * group_size
        if len(selected_idxs) != expected_traj_count:
            raise ValueError(
                "Selected prompt groups are not complete. "
                f"Expected {expected_traj_count} trajectories, got {len(selected_idxs)}."
            )
        return batch[selected_idxs]

    def _collect_dapo_dynamic_sampling_batch(
        self,
        *,
        first_prompt_batch: DataProto,
        train_iter: Iterator,
        train_iter_factory: Callable[[], Iterator] | None,
        group_size: int,
        target_prompt_batch_size: int,
        timing_raw: dict[str, float],
        curr_step_profile: bool,
    ) -> tuple[DataProto, dict[str, Any], dict[str, float], Iterator]:
        if self.config.algorithm.use_kl_in_reward:
            raise NotImplementedError("DAPO dynamic sampling is currently only supported with use_kl_in_reward=False.")

        filter_cfg = self.config.algorithm.filter_groups
        metric_name = filter_cfg.get("metric", None)
        if metric_name is None:
            raise ValueError("algorithm.filter_groups.metric must be set when filter_groups.enable=True.")

        max_num_gen_batches = int(filter_cfg.get("max_num_gen_batches", 0))
        collected_batches: list[DataProto] = []
        prompt_batch = first_prompt_batch
        num_gen_batches = 0
        total_candidate_prompt_count = 0
        total_kept_prompt_count = 0
        dataloader_restarts = 0

        rollout_replicas_awake = False
        try:
            while True:
                num_gen_batches += 1
                rollout_batch, _ = self._generate_and_score_prompt_batch(
                    prompt_batch,
                    group_size=group_size,
                    timing_raw=timing_raw,
                    curr_step_profile=curr_step_profile,
                    sleep_replicas_after_generation=False,
                )
                rollout_replicas_awake = True
                kept_batch, filter_metrics = self._filter_dapo_prompt_groups(
                    rollout_batch, group_size=group_size, metric_name=metric_name
                )
                total_candidate_prompt_count += int(filter_metrics["dapo/candidate_prompt_count"])
                total_kept_prompt_count += int(filter_metrics["dapo/kept_prompt_count"])
                if kept_batch is not None:
                    collected_batches.append(kept_batch)

                if total_kept_prompt_count >= target_prompt_batch_size:
                    break

                if max_num_gen_batches > 0 and num_gen_batches >= max_num_gen_batches:
                    raise ValueError(
                        f"{num_gen_batches=} >= {max_num_gen_batches=}. "
                        f"Only collected {total_kept_prompt_count}/{target_prompt_batch_size} trainable prompt groups. "
                        "Please check whether the filter metric is too strict or increase max_num_gen_batches."
                    )

                try:
                    next_batch_dict = next(train_iter)
                except StopIteration as exc:
                    if train_iter_factory is None:
                        raise ValueError(
                            "The train dataloader was exhausted before DAPO dynamic sampling collected enough "
                            f"prompt groups. Collected {total_kept_prompt_count}/{target_prompt_batch_size} "
                            "prompt groups."
                        ) from exc
                    train_iter = train_iter_factory()
                    dataloader_restarts += 1
                    try:
                        next_batch_dict = next(train_iter)
                    except StopIteration as restart_exc:
                        raise ValueError(
                            "The train dataloader is empty; DAPO dynamic sampling cannot collect prompt groups."
                        ) from restart_exc
                prompt_batch = DataProto.from_single_dict(next_batch_dict)
        finally:
            if rollout_replicas_awake:
                self.checkpoint_manager.sleep_replicas()

        batch = DataProto.concat(collected_batches)
        batch = self._select_first_prompt_groups(
            batch, num_prompt_groups=target_prompt_batch_size, group_size=group_size
        )
        _, reward_extra_infos_dict = extract_reward(batch)

        metrics = {
            "train/num_gen_batches": float(num_gen_batches),
            "dapo/num_gen_batches": float(num_gen_batches),
            "dapo/target_prompt_batch_size": float(target_prompt_batch_size),
            "dapo/current_group_size": float(group_size),
            "dapo/total_candidate_prompt_count": float(total_candidate_prompt_count),
            "dapo/total_kept_prompt_count": float(total_kept_prompt_count),
            "dapo/total_rejected_prompt_count": float(total_candidate_prompt_count - total_kept_prompt_count),
            "dapo/final_prompt_batch_size": float(target_prompt_batch_size),
            "dapo/final_traj_batch_size": float(len(batch)),
            "dapo/dataloader_restarts": float(dataloader_restarts),
            "dapo/overall_filter_keep_ratio": float(total_kept_prompt_count / total_candidate_prompt_count)
            if total_candidate_prompt_count > 0
            else float("nan"),
        }
        return batch, reward_extra_infos_dict, metrics, train_iter

    def _validate(self, merged: bool = False):
        data_source_lst = []
        reward_extra_infos_dict: dict[str, list] = defaultdict(list)

        # Lists to collect samples for the table
        sample_inputs = []
        sample_outputs = []
        sample_gts = []
        sample_scores = []
        sample_turns = []
        sample_uids = []

        for test_data in self.val_dataloader:
            test_batch = DataProto.from_single_dict(test_data)

            if "uid" not in test_batch.non_tensor_batch:
                test_batch.non_tensor_batch["uid"] = np.array(
                    [str(uuid.uuid4()) for _ in range(len(test_batch.batch))], dtype=object
                )

            # repeat test batch
            test_batch = test_batch.repeat(
                repeat_times=self.config.actor_rollout_ref.rollout.val_kwargs.n, interleave=True
            )

            ground_truths = [
                item.non_tensor_batch.get("reward_model", {}).get("ground_truth", None) for item in test_batch
            ]
            sample_gts.extend(ground_truths)

            test_gen_batch = self._get_gen_batch(test_batch)
            test_gen_batch.meta_info = {
                "eos_token_id": self.tokenizer.eos_token_id,
                "pad_token_id": self.tokenizer.pad_token_id,
                "recompute_log_prob": False,
                "do_sample": self.config.actor_rollout_ref.rollout.val_kwargs.do_sample,
                "validate": True,
                "global_steps": self.global_steps,
            }
            print(f"test_gen_batch meta info: {test_gen_batch.meta_info}")

            # pad to be divisible by dp_size
            size_divisor = self.config.actor_rollout_ref.rollout.agent.num_workers
            test_gen_batch_padded, pad_size = pad_dataproto_to_divisor(test_gen_batch, size_divisor)
            test_output_gen_batch_padded = self.async_rollout_manager.generate_sequences(test_gen_batch_padded)

            if self.use_rm and "rm_scores" not in test_output_gen_batch_padded.batch.keys():
                # for colocate reward models, we need to sleep rollout model
                # to spare GPU memory for reward model
                self.checkpoint_manager.sleep_replicas()
                batch_reward = self._compute_reward_colocate(test_output_gen_batch_padded)
                test_output_gen_batch_padded = test_output_gen_batch_padded.union(batch_reward)
                # wake up rollout model
                # replace with wake_up method once supported
                self.checkpoint_manager.update_weights(self.global_steps)

            # unpad
            test_output_gen_batch = unpad_dataproto(test_output_gen_batch_padded, pad_size=pad_size)

            print("validation generation end")

            # Store generated outputs
            output_ids = test_output_gen_batch.batch["responses"]
            output_texts = [self.tokenizer.decode(ids, skip_special_tokens=True) for ids in output_ids]
            sample_outputs.extend(output_texts)

            test_batch = test_batch.union(test_output_gen_batch)
            test_batch.meta_info["validate"] = True

            # Store original inputs
            input_ids = test_batch.batch["prompts"]
            # TODO: Can we keep special tokens except for padding tokens?
            input_texts = [self.tokenizer.decode(ids, skip_special_tokens=True) for ids in input_ids]
            sample_inputs.extend(input_texts)
            sample_uids.extend(test_batch.non_tensor_batch["uid"])

            # evaluate using reward_function
            reward_tensor, reward_extra_info = extract_reward(test_batch)

            scores = reward_tensor.sum(-1).cpu().tolist()
            sample_scores.extend(scores)

            reward_extra_infos_dict["reward"].extend(scores)
            for key, values in reward_extra_info.items():
                if key not in reward_extra_infos_dict:
                    reward_extra_infos_dict[key] = []
                if isinstance(values, np.ndarray):
                    reward_extra_infos_dict[key].extend(values.tolist())
                else:
                    reward_extra_infos_dict[key].extend(values if isinstance(values, list) else [values])

            # collect num_turns of each prompt
            if "__num_turns__" in test_batch.non_tensor_batch:
                sample_turns.append(test_batch.non_tensor_batch["__num_turns__"])

            data_source_lst.append(test_batch.non_tensor_batch.get("data_source", ["unknown"] * reward_tensor.shape[0]))

        self._maybe_log_val_generations(inputs=sample_inputs, outputs=sample_outputs, scores=sample_scores)

        # dump generations
        val_data_dir = self.config.trainer.get("validation_data_dir", None)
        if val_data_dir:
            self._dump_generations(
                inputs=sample_inputs,
                outputs=sample_outputs,
                gts=sample_gts,
                scores=sample_scores,
                reward_extra_infos_dict=reward_extra_infos_dict,
                dump_path=val_data_dir,
            )

        for key_info, lst in reward_extra_infos_dict.items():
            assert len(lst) == 0 or len(lst) == len(sample_scores), f"{key_info}: {len(lst)=}, {len(sample_scores)=}"

        if merged:
            print("_merge_validation_results validate result will be merged")
            return {
                "data_sources": data_source_lst,
                "sample_uids": sample_uids,
                "sample_turns": sample_turns,
                "reward_extra_infos_dict": reward_extra_infos_dict,
            }
        data_sources = np.concatenate(data_source_lst, axis=0)
        return self._val_metrics_update(data_sources, sample_uids, reward_extra_infos_dict, sample_turns)

    def _val_metrics_update(self, data_sources, sample_uids, reward_extra_infos_dict, sample_turns):
        data_src2var2metric2val = process_validation_metrics(data_sources, sample_uids, reward_extra_infos_dict)
        metric_dict = {}

        def add_validation_metrics(data_source: str, var2metric2val) -> None:
            core_var = "acc" if "acc" in var2metric2val else "reward"
            for var_name, metric2val in var2metric2val.items():
                n_max = max([int(name.split("@")[-1].split("/")[0]) for name in metric2val.keys()])
                for metric_name, metric_val in metric2val.items():
                    if (
                        (var_name == core_var)
                        and any(metric_name.startswith(pfx) for pfx in ["mean", "maj", "best"])
                        and (f"@{n_max}" in metric_name)
                    ):
                        metric_sec = "val-core"
                    else:
                        metric_sec = "val-aux"
                    pfx = f"{metric_sec}/{data_source}/{var_name}/{metric_name}"
                    metric_dict[pfx] = metric_val

        for data_source, var2metric2val in data_src2var2metric2val.items():
            add_validation_metrics(data_source, var2metric2val)

        if len(data_sources) > 0:
            all_data_sources = np.full(len(data_sources), "all", dtype=object)
            all_var2metric2val = process_validation_metrics(
                all_data_sources, sample_uids, reward_extra_infos_dict
            ).get("all", {})
            if all_var2metric2val:
                add_validation_metrics("all", all_var2metric2val)

        if len(sample_turns) > 0:
            sample_turns = np.concatenate(sample_turns)
            metric_dict["val-aux/num_turns/min"] = sample_turns.min()
            metric_dict["val-aux/num_turns/max"] = sample_turns.max()
            metric_dict["val-aux/num_turns/mean"] = sample_turns.mean()

        return metric_dict

    def _merge_validation_results(self, result_a, result_b):
        if result_a is None and result_b is None:
            return {}
        if result_a is None:
            result_a = {"data_sources": [], "sample_uids": [], "sample_turns": [], "reward_extra_infos_dict": {}}
        if result_b is None:
            result_b = {"data_sources": [], "sample_uids": [], "sample_turns": [], "reward_extra_infos_dict": {}}

        if not result_a.get("data_sources") and not result_b.get("data_sources"):
            return {}

        data_sources = np.concatenate(result_a["data_sources"] + result_b["data_sources"], axis=0)
        sample_uids = result_a["sample_uids"] + result_b["sample_uids"]
        sample_turns = result_a["sample_turns"] + result_b["sample_turns"]

        reward_extra_infos_dict = {}
        all_keys = set(result_a["reward_extra_infos_dict"].keys()) | set(result_b["reward_extra_infos_dict"].keys())
        for key in all_keys:
            list_a = result_a["reward_extra_infos_dict"].get(key, [])
            list_b = result_b["reward_extra_infos_dict"].get(key, [])
            reward_extra_infos_dict[key] = list_a + list_b

        return self._val_metrics_update(data_sources, sample_uids, reward_extra_infos_dict, sample_turns)

    def init_workers(self):
        """Initialize distributed training workers using Ray backend.

        Creates:
        1. Ray resource pools from configuration
        2. Worker groups for each role (actor, critic, etc.)
        """
        self.resource_pool_manager.create_resource_pool()

        self.resource_pool_to_cls = {pool: {} for pool in self.resource_pool_manager.resource_pool_dict.values()}

        # create actor and rollout
        actor_role = Role.ActorRolloutRef if Role.ActorRolloutRef in self.role_worker_mapping else Role.ActorRollout
        if self.hybrid_engine:
            actor_rollout_resource_pool = self.resource_pool_manager.get_resource_pool(actor_role)
            actor_rollout_cls = RayClassWithInitArgs(
                cls=self.role_worker_mapping[actor_role],
                config=self.config.actor_rollout_ref,
                distillation_config=self.config.get("distillation"),
                role=str(actor_role),
            )
            self.resource_pool_to_cls[actor_rollout_resource_pool][str(actor_role)] = actor_rollout_cls
        else:
            raise NotImplementedError

        # create critic
        if self.use_critic:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.Critic)

            from verl.workers.config import CriticConfig

            critic_cfg: CriticConfig = omega_conf_to_dataclass(self.config.critic)

            if self.use_legacy_worker_impl == "disable":
                # convert critic_cfg into TrainingWorkerConfig
                from verl.workers.engine_workers import TrainingWorkerConfig

                orig_critic_cfg = critic_cfg
                engine_config: EngineConfig = orig_critic_cfg.engine
                engine_config.infer_max_token_len_per_gpu = critic_cfg.ppo_infer_max_token_len_per_gpu
                engine_config.max_token_len_per_gpu = critic_cfg.ppo_max_token_len_per_gpu

                critic_cfg = TrainingWorkerConfig(
                    model_type="value_model",
                    model_config=orig_critic_cfg.model,
                    engine_config=engine_config,
                    optimizer_config=orig_critic_cfg.optim,
                    checkpoint_config=orig_critic_cfg.checkpoint,
                )

            critic_cls = RayClassWithInitArgs(cls=self.role_worker_mapping[Role.Critic], config=critic_cfg)
            self.resource_pool_to_cls[resource_pool][str(Role.Critic)] = critic_cls

        # create reference policy if needed
        if self.use_reference_policy and Role.RefPolicy in self.role_worker_mapping:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.RefPolicy)
            ref_policy_cls = RayClassWithInitArgs(
                self.role_worker_mapping[Role.RefPolicy],
                config=self.config.actor_rollout_ref,
                role=str(Role.RefPolicy),
            )
            self.resource_pool_to_cls[resource_pool][str(Role.RefPolicy)] = ref_policy_cls

        # initialize WorkerGroup
        # NOTE: if you want to use a different resource pool for each role, which can support different parallel size,
        # you should not use `create_colocated_worker_cls`.
        # Instead, directly pass different resource pool to different worker groups.
        # See https://github.com/volcengine/verl/blob/master/examples/ray/tutorial.ipynb for more information.
        all_wg = {}
        wg_kwargs = {}  # Setting up kwargs for RayWorkerGroup
        if OmegaConf.select(self.config.trainer, "ray_wait_register_center_timeout") is not None:
            wg_kwargs["ray_wait_register_center_timeout"] = self.config.trainer.ray_wait_register_center_timeout
        if OmegaConf.select(self.config.global_profiler, "steps") is not None:
            wg_kwargs["profile_steps"] = OmegaConf.select(self.config.global_profiler, "steps")
            # Only require nsight worker options when tool is nsys
            if OmegaConf.select(self.config.global_profiler, "tool") == "nsys":
                assert (
                    OmegaConf.select(self.config.global_profiler.global_tool_config.nsys, "worker_nsight_options")
                    is not None
                ), "worker_nsight_options must be set when using nsys with profile_steps"
                wg_kwargs["worker_nsight_options"] = OmegaConf.to_container(
                    OmegaConf.select(self.config.global_profiler.global_tool_config.nsys, "worker_nsight_options")
                )
        wg_kwargs["device_name"] = self.device_name

        for resource_pool, class_dict in self.resource_pool_to_cls.items():
            if not class_dict:
                continue
            worker_dict_cls = create_colocated_worker_cls(class_dict=class_dict)
            wg_dict = self.ray_worker_group_cls(
                resource_pool=resource_pool,
                ray_cls_with_init=worker_dict_cls,
                **wg_kwargs,
            )
            spawn_wg = wg_dict.spawn(prefix_set=class_dict.keys())
            all_wg.update(spawn_wg)

        if self.use_critic:
            self.critic_wg = all_wg[str(Role.Critic)]
            if self.use_legacy_worker_impl == "disable":
                self.critic_wg.reset()
                # assign critic loss
                from functools import partial

                from verl.workers.utils.losses import value_loss

                value_loss_ = partial(value_loss, config=orig_critic_cfg)
                self.critic_wg.set_loss_fn(value_loss_)
            else:
                self.critic_wg.init_model()

        if self.use_reference_policy and not self.ref_in_actor:
            if str(Role.RefPolicy) in all_wg:
                self.ref_policy_wg = all_wg[str(Role.RefPolicy)]
                self.ref_policy_wg.init_model()
            else:
                # Model engine: ActorRolloutRefWorker
                assert str(Role.ActorRolloutRef) in all_wg, f"{all_wg.keys()=}"
                self.ref_policy_wg = all_wg[str(Role.ActorRolloutRef)]

        # we should create rollout at the end so that vllm can have a better estimation of kv cache memory
        self.actor_rollout_wg = all_wg[str(actor_role)]
        self.actor_rollout_wg.init_model()

        if self.ref_in_actor:
            self.ref_policy_wg = self.actor_rollout_wg

        # create reward loop manager
        from verl.experimental.reward_loop import RewardLoopManager

        # initalize reward loop manager
        # reward model (colocate or standalone): get resource_pool
        # no reward model: resource_pool = None
        resource_pool = self.resource_pool_manager.get_resource_pool(Role.RewardModel) if self.use_rm else None
        self.reward_loop_manager = RewardLoopManager(
            config=self.config,
            rm_resource_pool=resource_pool,
        )

        # create async rollout manager and request scheduler
        # Note: mode is always "async" since sync mode is deprecated
        self.async_rollout_mode = True

        # initialize teacher loop manager
        if self.use_teacher_policy:
            from verl.experimental.teacher_loop import TeacherModelManager

            teacher_resource_pool = self.resource_pool_manager.get_resource_pool(Role.TeacherModel)
            self.teacher_model_manager = TeacherModelManager(
                config=self.config.distillation,
                resource_pool=teacher_resource_pool,
            )
            self.distillation_config: DistillationConfig = omega_conf_to_dataclass(self.config.distillation)
        else:
            self.teacher_model_manager = None
            self.distillation_config = None

        # Support custom AgentLoopManager via config
        manager_class_fqn = self.config.actor_rollout_ref.rollout.get("agent", {}).get("agent_loop_manager_class")
        if manager_class_fqn:
            AgentLoopManager = load_class_from_fqn(manager_class_fqn, "AgentLoopManager")
        else:
            from verl.experimental.agent_loop import AgentLoopManager

        # infrastructure overview: https://verl.readthedocs.io/en/latest/advance/reward_loop.html#architecture-design
        # agent_reward_loop: streaming reward computation with actor rollout
        # two conditions satisfied: (1) no reward model, or (2) reward model with extra resource pool
        enable_agent_reward_loop = not self.use_rm or self.config.reward.reward_model.enable_resource_pool

        # if enable_agent_reward_loop, we directly pass reward_loop_workers to agent loop manager
        # to stream reward computation with actor rollout
        # To stream teacher computation with actor rollout, we instead pass the full manager so that the
        # teacher loop workers can sleep/wake together with rollout workers
        reward_loop_worker_handles = self.reward_loop_manager.reward_loop_workers if enable_agent_reward_loop else None
        self.async_rollout_manager = AgentLoopManager.create(
            config=self.config,
            worker_group=self.actor_rollout_wg,
            rollout_resource_pool=actor_rollout_resource_pool,
            reward_loop_worker_handles=reward_loop_worker_handles,
            teacher_model_manager=self.teacher_model_manager,
        )

        checkpoint_engine_config = omega_conf_to_dataclass(self.config.actor_rollout_ref.rollout.checkpoint_engine)
        # Support custom CheckpointEngineManager via config
        checkpoint_manager_class_fqn = self.config.actor_rollout_ref.rollout.get("checkpoint_manager_class")
        if checkpoint_manager_class_fqn:
            CheckpointEngineManager = load_class_from_fqn(checkpoint_manager_class_fqn, "CheckpointEngineManager")
        else:
            from verl.checkpoint_engine import CheckpointEngineManager
        self.checkpoint_manager = CheckpointEngineManager(
            config=checkpoint_engine_config,
            trainer=self.actor_rollout_wg,
            replicas=self.async_rollout_manager.rollout_replicas,
        )

        # sleep all replicas to load checkpoint
        self.checkpoint_manager.sleep_replicas()

    def _save_checkpoint(self):
        from verl.utils.fs import local_mkdir_safe

        # path: given_path + `/global_step_{global_steps}` + `/actor`
        local_global_step_folder = os.path.join(
            self.config.trainer.default_local_dir, f"global_step_{self.global_steps}"
        )

        print(f"local_global_step_folder: {local_global_step_folder}")
        actor_local_path = os.path.join(local_global_step_folder, "actor")

        actor_remote_path = (
            None
            if self.config.trainer.default_hdfs_dir is None
            else os.path.join(self.config.trainer.default_hdfs_dir, f"global_step_{self.global_steps}", "actor")
        )

        remove_previous_ckpt_in_save = self.config.trainer.get("remove_previous_ckpt_in_save", False)
        if remove_previous_ckpt_in_save:
            print(
                "Warning: remove_previous_ckpt_in_save is deprecated,"
                + " set max_actor_ckpt_to_keep=1 and max_critic_ckpt_to_keep=1 instead"
            )
        max_actor_ckpt_to_keep = (
            self.config.trainer.get("max_actor_ckpt_to_keep", None) if not remove_previous_ckpt_in_save else 1
        )
        max_critic_ckpt_to_keep = (
            self.config.trainer.get("max_critic_ckpt_to_keep", None) if not remove_previous_ckpt_in_save else 1
        )

        self.actor_rollout_wg.save_checkpoint(
            actor_local_path, actor_remote_path, self.global_steps, max_ckpt_to_keep=max_actor_ckpt_to_keep
        )

        if self.use_critic:
            critic_local_path = os.path.join(local_global_step_folder, str(Role.Critic))
            critic_remote_path = (
                None
                if self.config.trainer.default_hdfs_dir is None
                else os.path.join(
                    self.config.trainer.default_hdfs_dir, f"global_step_{self.global_steps}", str(Role.Critic)
                )
            )
            self.critic_wg.save_checkpoint(
                critic_local_path, critic_remote_path, self.global_steps, max_ckpt_to_keep=max_critic_ckpt_to_keep
            )

        # save dataloader
        local_mkdir_safe(local_global_step_folder)
        dataloader_local_path = os.path.join(local_global_step_folder, "data.pt")
        dataloader_state_dict = self.train_dataloader.state_dict()
        torch.save(dataloader_state_dict, dataloader_local_path)
        self._save_joint_probe_state(local_global_step_folder)

        # latest checkpointed iteration tracker (for atomic usage)
        if (
            hasattr(self.config.actor_rollout_ref.actor.checkpoint, "async_save")
            and self.config.actor_rollout_ref.actor.checkpoint.async_save
        ) or (
            "async_save" in self.config.actor_rollout_ref.actor.checkpoint
            and self.config.actor_rollout_ref.actor.checkpoint["async_save"]
        ):
            print("skip write latest_checkpointed_iteration.txt when async_save is True")
            return
        local_latest_checkpointed_iteration = os.path.join(
            self.config.trainer.default_local_dir, "latest_checkpointed_iteration.txt"
        )
        with open(local_latest_checkpointed_iteration, "w") as f:
            f.write(str(self.global_steps))

    def _load_checkpoint(self):
        if self.config.trainer.resume_mode == "disable":
            return 0

        # load from hdfs
        if self.config.trainer.default_hdfs_dir is not None:
            raise NotImplementedError("load from hdfs is not implemented yet")
        else:
            checkpoint_folder = self.config.trainer.default_local_dir  # TODO: check path
            if not os.path.isabs(checkpoint_folder):
                working_dir = os.getcwd()
                checkpoint_folder = os.path.join(working_dir, checkpoint_folder)
            global_step_folder = find_latest_ckpt_path(checkpoint_folder)  # None if no latest

        # find global_step_folder
        if self.config.trainer.resume_mode == "auto":
            if global_step_folder is None:
                print("Training from scratch")
                return 0
        else:
            if self.config.trainer.resume_mode == "resume_path":
                assert isinstance(self.config.trainer.resume_from_path, str), "resume ckpt must be str type"
                assert "global_step_" in self.config.trainer.resume_from_path, (
                    "resume ckpt must specify the global_steps"
                )
                global_step_folder = self.config.trainer.resume_from_path
                if not os.path.isabs(global_step_folder):
                    working_dir = os.getcwd()
                    global_step_folder = os.path.join(working_dir, global_step_folder)
        print(f"Load from checkpoint folder: {global_step_folder}")
        # set global step
        self.global_steps = int(global_step_folder.split("global_step_")[-1])

        print(f"Setting global step to {self.global_steps}")
        print(f"Resuming from {global_step_folder}")

        actor_path = os.path.join(global_step_folder, "actor")
        critic_path = os.path.join(global_step_folder, str(Role.Critic))
        # load actor
        self.actor_rollout_wg.load_checkpoint(
            actor_path, del_local_after_load=self.config.trainer.del_local_ckpt_after_load
        )
        # load critic
        if self.use_critic:
            self.critic_wg.load_checkpoint(
                critic_path, del_local_after_load=self.config.trainer.del_local_ckpt_after_load
            )

        # load dataloader,
        # TODO: from remote not implemented yet
        dataloader_local_path = os.path.join(global_step_folder, "data.pt")
        if os.path.exists(dataloader_local_path):
            steps_per_epoch = len(self.train_dataloader)
            at_epoch_boundary = steps_per_epoch > 0 and self.global_steps % steps_per_epoch == 0
            fresh_probe_dataloader = bool(self.config.trainer.get("joint_probe_only_run", False)) and bool(
                self.config.trainer.get("joint_probe_only_fresh_dataloader", False)
            )
            if fresh_probe_dataloader:
                print(
                    "Skipping dataloader state restore for joint-probe-only run; "
                    "using the configured data seed for an independent prompt sample."
                )
            elif at_epoch_boundary:
                print(
                    f"Skipping dataloader state restore: global_steps={self.global_steps} "
                    f"is at an epoch boundary (steps_per_epoch={steps_per_epoch}). "
                    f"The saved state marks the dataloader as exhausted. "
                    f"Next epoch will iterate from scratch."
                )
            else:
                dataloader_state_dict = torch.load(dataloader_local_path, weights_only=False)
                self.train_dataloader.load_state_dict(dataloader_state_dict)
        else:
            print(f"Warning: No dataloader state found at {dataloader_local_path}, will start from scratch")
        # Restore controller/sampler after the dataloader's saved pre-selection
        # state, so the next-step allocation remains authoritative on resume.
        self._load_joint_probe_state(global_step_folder)

    def _start_profiling(self, do_profile: bool) -> None:
        """Start profiling for all worker groups if profiling is enabled."""
        if do_profile:
            self.actor_rollout_wg.start_profile(role="e2e", profile_step=self.global_steps)
            if self.use_reference_policy:
                self.ref_policy_wg.start_profile(profile_step=self.global_steps)
            if self.use_critic:
                self.critic_wg.start_profile(profile_step=self.global_steps)

    def _stop_profiling(self, do_profile: bool) -> None:
        """Stop profiling for all worker groups if profiling is enabled."""
        if do_profile:
            self.actor_rollout_wg.stop_profile()
            if self.use_reference_policy:
                self.ref_policy_wg.stop_profile()
            if self.use_critic:
                self.critic_wg.stop_profile()

    def _get_dp_size(self, worker_group, role: str) -> int:
        """Get data parallel size from worker group dispatch info.

        This method retrieves the data parallel size by querying the dispatch info
        for the specified role. The dispatch info is cached for subsequent calls.

        Args:
            worker_group: The worker group to query dispatch info from.
            role: The role name (e.g., "actor", "critic") to get DP size for.

        Returns:
            The data parallel size (number of DP ranks).
        """
        if role not in worker_group._dispatch_info:
            dp_rank_mapping = worker_group._query_dispatch_info(role)
            worker_group._dispatch_info[role] = dp_rank_mapping
        else:
            dp_rank_mapping = worker_group._dispatch_info[role]
        return max(dp_rank_mapping) + 1

    def _balance_batch(self, batch: DataProto, metrics, logging_prefix="global_seqlen", keep_minibatch=False):
        """Reorder the data on single controller such that each dp rank gets similar total tokens.

        When use_prefix_grouper is enabled, uses group-level balancing to keep samples with
        the same uid together on the same rank for prefix sharing optimization.
        """
        attention_mask = batch.batch["attention_mask"]
        batch_size = attention_mask.shape[0]
        global_seqlen_lst = batch.batch["attention_mask"].view(batch_size, -1).sum(-1)  # (train_batch_size,)
        workload_lst = calculate_workload(global_seqlen_lst)
        # Get dp_size from dispatch info to correctly balance across data parallel ranks
        # Note: world_size may include tensor/pipeline parallel dimensions, but we only want DP
        dp_size = self._get_dp_size(self.actor_rollout_wg, "actor")

        # Use group-level balancing for PrefixGrouper to keep same-uid samples together
        if getattr(self, "use_prefix_grouper", False) and "uid" in batch.non_tensor_batch:
            from verl.utils.seqlen_balancing import get_group_balanced_partitions

            uid_list = list(batch.non_tensor_batch["uid"])
            seqlen_list = global_seqlen_lst.tolist()

            # Count number of uid groups
            num_groups = len(set(uid_list))

            if num_groups % dp_size != 0:
                raise ValueError(
                    f"PrefixGrouper with balance_batch requires num_uid_groups ({num_groups}) "
                    f"% dp_size ({dp_size}) == 0. "
                    f"This ensures each rank gets equal number of groups. "
                    f"Current batch_size={batch_size}, adjust batch_size to be a multiple of "
                    f"dp_size * rollout.n."
                )

            global_partition_lst = get_group_balanced_partitions(
                seqlen_list=seqlen_list,
                uid_list=uid_list,
                k_partitions=dp_size,
            )

        elif keep_minibatch:
            # Decouple the DP balancing and mini-batching.
            minibatch_size = self.config.actor_rollout_ref.actor.get("ppo_mini_batch_size")
            minibatch_num = len(workload_lst) // minibatch_size
            global_partition_lst = [[] for _ in range(dp_size)]
            for i in range(minibatch_num):
                rearrange_minibatch_lst = get_seqlen_balanced_partitions(
                    workload_lst[i * minibatch_size : (i + 1) * minibatch_size],
                    k_partitions=dp_size,
                    equal_size=True,
                )
                for j, part in enumerate(rearrange_minibatch_lst):
                    global_partition_lst[j].extend([x + minibatch_size * i for x in part])
        else:
            global_partition_lst = get_seqlen_balanced_partitions(workload_lst, k_partitions=dp_size, equal_size=True)
        # Place smaller micro-batches at both ends to reduce the bubbles in pipeline parallel.
        # Skip reordering within partitions for PrefixGrouper to maintain uid grouping
        if not getattr(self, "use_prefix_grouper", False):
            for idx, partition in enumerate(global_partition_lst):
                partition.sort(key=lambda x: (workload_lst[x], x))
                ordered_partition = partition[::2] + partition[1::2][::-1]
                global_partition_lst[idx] = ordered_partition

        # reorder based on index. The data will be automatically equally partitioned by dispatch function
        global_idx = torch.tensor([j for partition in global_partition_lst for j in partition])
        batch.reorder(global_idx)
        global_balance_stats = log_seqlen_unbalance(
            seqlen_list=global_seqlen_lst.tolist(), partitions=global_partition_lst, prefix=logging_prefix
        )
        metrics.update(global_balance_stats)

    def _compute_values(self, batch: DataProto) -> DataProto:
        if self.use_legacy_worker_impl == "disable":
            batch_td = batch.to_tensordict()
            # step 2: convert from padding to nopadding
            batch_td = left_right_2_no_padding(batch_td)
            # step 3: add meta info
            tu.assign_non_tensor(batch_td, compute_loss=False)
            output = self.critic_wg.infer_batch(batch_td)
            output = output.get()
            values = tu.get(output, "values")
            values = no_padding_2_padding(values, batch_td)
            values = tu.get_tensordict({"values": values.float()})
            values = DataProto.from_tensordict(values)
        else:
            values = self.critic_wg.compute_values(batch)
        return values

    def _compute_ref_log_prob(self, batch: DataProto) -> DataProto:
        if self.use_legacy_worker_impl == "disable":
            # step 1: convert dataproto to tensordict.
            batch_td = batch.to_tensordict()
            # step 2: convert from padding to nopadding
            batch_td = left_right_2_no_padding(batch_td)
            # step 3: add meta info
            metadata = {"calculate_entropy": False, "compute_loss": False}
            if self.ref_in_actor:
                metadata["no_lora_adapter"] = True
            tu.assign_non_tensor(batch_td, **metadata)
            if self.ref_in_actor:
                output = self.actor_rollout_wg.compute_log_prob(batch_td)
            else:
                output = self.ref_policy_wg.compute_ref_log_prob(batch_td)
            # gather output
            log_probs = tu.get(output, "log_probs")
            # step 4. No padding to padding
            log_probs = no_padding_2_padding(log_probs, batch_td)
            # step 5: rebuild a tensordict and convert to dataproto
            ref_log_prob = tu.get_tensordict({"ref_log_prob": log_probs.float()})
            ref_log_prob = DataProto.from_tensordict(ref_log_prob)
        else:
            ref_log_prob = self.ref_policy_wg.compute_ref_log_prob(batch)

        return ref_log_prob

    def _compute_old_log_prob(self, batch: DataProto):
        if self.use_legacy_worker_impl == "disable":
            # TODO: remove step 1, 2, 4 after we make the whole training tensordict and padding free
            # step 1: convert dataproto to tensordict.
            batch_td = batch.to_tensordict()
            # step 2: convert from padding to nopadding
            batch_td = left_right_2_no_padding(batch_td)
            # step 3: add meta info
            tu.assign_non_tensor(batch_td, calculate_entropy=True, compute_loss=False)
            output = self.actor_rollout_wg.compute_log_prob(batch_td)
            # gather output
            entropy = tu.get(output, "entropy")
            log_probs = tu.get(output, "log_probs")
            routed_experts = tu.get(output, "routed_experts")

            old_log_prob_mfu = tu.get(output, "metrics")["mfu"]
            # step 4. No padding to padding
            entropy = no_padding_2_padding(entropy, batch_td)
            log_probs = no_padding_2_padding(log_probs, batch_td)
            # step 5: rebuild a tensordict and convert to dataproto
            if routed_experts is not None:
                old_log_prob = tu.get_tensordict(
                    {"old_log_probs": log_probs.float(), "entropys": entropy.float(), "routed_experts": routed_experts}
                )
            else:
                old_log_prob = tu.get_tensordict({"old_log_probs": log_probs.float(), "entropys": entropy.float()})
            old_log_prob = DataProto.from_tensordict(old_log_prob)
        else:
            old_log_prob = self.actor_rollout_wg.compute_log_prob(batch)
            old_log_prob_mfu = 0
        return old_log_prob, old_log_prob_mfu

    def _validate_ghost_score_requirements(self, shuffle: bool, group_size: int) -> None:
        rollout_config = self.config.actor_rollout_ref.rollout
        actor_cfg = self.config.actor_rollout_ref.actor
        rollout_corr_config = self.config.algorithm.get("rollout_correction", None)
        rollout_corr_enabled = rollout_corr_config is not None and (
            rollout_corr_config.get("bypass_mode", False)
            or rollout_corr_config.get("rollout_is", None) is not None
            or rollout_corr_config.get("rollout_rs", None) is not None
        )
        adv_estimator = self.config.algorithm.adv_estimator
        adv_estimator_name = adv_estimator.value if isinstance(adv_estimator, AdvantageEstimator) else str(adv_estimator)

        assert self.use_legacy_worker_impl == "disable", "ghost_score requires the new engine worker path."
        assert adv_estimator_name in {AdvantageEstimator.GRPO.value, AdvantageEstimator.RLOO.value}, (
            "ghost_score currently supports GRPO or RLOO only."
        )
        if adv_estimator_name == AdvantageEstimator.GRPO.value:
            assert not self.config.algorithm.get("norm_adv_by_std_in_grpo", True), (
                "ghost_score currently expects Dr.GRPO without std normalization."
            )
        assert not rollout_corr_enabled, "ghost_score currently supports fully on-policy training only."
        assert actor_cfg.ppo_epochs == 1, "ghost_score currently requires actor.ppo_epochs=1."
        assert actor_cfg.entropy_coeff == 0.0, "ghost_score currently requires entropy_coeff=0."
        assert not actor_cfg.use_kl_loss, "ghost_score currently requires actor.use_kl_loss=false."
        assert actor_cfg.policy_loss.get("loss_mode", "vanilla") == "vanilla", (
            "ghost_score currently supports vanilla PPO loss only."
        )
        assert not shuffle, "ghost_score currently requires actor.shuffle=false to preserve groups."
        joint_probe = self._get_joint_probe_settings()
        if not joint_probe.enabled:
            assert not self.config.trainer.balance_batch, "ghost_score currently requires trainer.balance_batch=false."
        assert not actor_cfg.get("use_prefix_grouper", False), (
            "ghost_score currently requires actor.use_prefix_grouper=false."
        )
        assert actor_cfg.get("ulysses_sequence_parallel_size", 1) == 1, (
            "ghost_score currently requires ulysses_sequence_parallel_size=1."
        )
        assert actor_cfg.fsdp_config.get("ulysses_sequence_parallel_size", 1) == 1, (
            "ghost_score currently requires fsdp_config.ulysses_sequence_parallel_size=1."
        )
        assert group_size > 1, "ghost_score requires runtime group_size > 1."

        if joint_probe.enabled:
            c1_cfg = self.config.trainer.get("c1_sketch", None)
            if c1_cfg is None or not bool(c1_cfg.get("enable", False)):
                raise ValueError(
                    "trainer.ghost_score.estimator_mode=joint_probe requires trainer.c1_sketch.enable=true."
                )
            ghost_cfg = self.config.trainer.get("ghost_score", {})
            if str(ghost_cfg.get("probe_group_selection", "random")).strip().lower() != "random":
                raise ValueError(
                    "joint probe requires trainer.ghost_score.probe_group_selection=random so c0-c3 "
                    "target the rollout prompt distribution."
                )
            if int(ghost_cfg.get("probe_groups_per_micro_batch", 1)) != 1:
                raise ValueError(
                    "joint probe requires probe_groups_per_micro_batch=1 because c1 micro-batches must not mix UIDs."
                )
            fixed_probe_group_size = int(ghost_cfg.get("probe_rollout_group_size", 0))
            probe_at_step_zero = bool(ghost_cfg.get("probe_at_step_zero", False))
            probe_streaming_pool = bool(ghost_cfg.get("probe_streaming_pool", False))
            if probe_streaming_pool and fixed_probe_group_size <= 0:
                raise ValueError(
                    "trainer.ghost_score.probe_streaming_pool=true requires a fixed independent "
                    "probe_rollout_group_size."
                )
            if probe_at_step_zero and fixed_probe_group_size <= 0:
                raise ValueError(
                    "trainer.ghost_score.probe_at_step_zero=true requires a fixed independent "
                    "probe_rollout_group_size."
                )
            if probe_at_step_zero and not (self._adaptive_g.enabled and self._adaptive_g.uses_score_estimator):
                raise ValueError(
                    "trainer.ghost_score.probe_at_step_zero=true requires score-based adaptive G."
                )
            if fixed_probe_group_size:
                if fixed_probe_group_size <= 2:
                    raise ValueError(
                        "fixed independent joint probe requires probe_rollout_group_size > 2 for finite-G correction, "
                        f"got {fixed_probe_group_size}."
                    )
                if adv_estimator_name != AdvantageEstimator.RLOO.value:
                    raise ValueError("fixed independent joint probe currently supports RLOO only.")
                if self.use_critic or self.use_teacher_policy:
                    raise ValueError("fixed independent joint probe currently requires no critic or teacher policy.")
                if self.config.algorithm.use_kl_in_reward:
                    raise ValueError("fixed independent joint probe currently requires algorithm.use_kl_in_reward=false.")
                if self._filter_groups_enabled():
                    raise ValueError(
                        "fixed independent joint probe currently requires algorithm.filter_groups.enable=false."
                    )
                if bool(self.config.trainer.get("joint_probe_only_run", False)) and not probe_streaming_pool:
                    raise ValueError(
                        "probe_rollout_group_size with trainer.joint_probe_only_run currently requires "
                        "trainer.ghost_score.probe_streaming_pool=true."
                    )
                probe_data_seed_stride = int(ghost_cfg.get("probe_data_seed_stride", 1000003))
                if probe_data_seed_stride < 1:
                    raise ValueError("fixed independent joint probe requires probe_data_seed_stride >= 1.")

    def _get_joint_probe_settings(self) -> JointProbeSettings:
        ghost_cfg = self.config.trainer.get("ghost_score", None)
        if ghost_cfg is None:
            return JointProbeSettings()
        container = OmegaConf.to_container(ghost_cfg, resolve=True)
        assert isinstance(container, dict)
        return JointProbeSettings.from_mapping(container)

    def _get_fixed_joint_probe_group_size(self) -> int:
        ghost_cfg = self.config.trainer.get("ghost_score", None)
        if ghost_cfg is None or not self._get_joint_probe_settings().enabled:
            return 0
        return max(int(ghost_cfg.get("probe_rollout_group_size", 0)), 0)

    def _is_joint_probe_step(self) -> bool:
        if self._get_joint_probe_settings().enabled and not bool(self.config.trainer.get("joint_probe_only_run", False)) and (
            self.global_steps >= self.total_training_steps
        ):
            return False  # A terminal selection cannot be used by any next step.
        ghost_cfg = self.config.trainer.get("ghost_score", None)
        if ghost_cfg is None:
            return False
        explicit = ghost_cfg.get("probe_steps", None)
        if explicit is not None:
            from verl.trainer.ppo.allocation_schedule import due
            return due(self.global_steps, explicit, self.total_training_steps)
        probe_every = int(ghost_cfg.get("probe_every", 0))
        return probe_every > 0 and self.global_steps % probe_every == 0

    def _validate_c1_sketch_requirements(
        self,
        shuffle: bool,
        group_size: int,
        *,
        micro_batch_size_per_gpu: int | None = None,
        use_dynamic_bsz: bool | None = None,
    ) -> None:
        actor_cfg = self.config.actor_rollout_ref.actor
        rollout_corr_config = self.config.algorithm.get("rollout_correction", None)
        rollout_corr_enabled = rollout_corr_config is not None and (
            rollout_corr_config.get("bypass_mode", False)
            or rollout_corr_config.get("rollout_is", None) is not None
            or rollout_corr_config.get("rollout_rs", None) is not None
        )
        adv_estimator = self.config.algorithm.adv_estimator
        adv_estimator_name = adv_estimator.value if isinstance(adv_estimator, AdvantageEstimator) else str(adv_estimator)

        assert self.use_legacy_worker_impl == "disable", "c1 sketch requires the new engine worker path."
        assert adv_estimator_name in {AdvantageEstimator.GRPO.value, AdvantageEstimator.RLOO.value}, (
            "c1 sketch currently supports GRPO or RLOO only."
        )
        if adv_estimator_name == AdvantageEstimator.GRPO.value:
            assert not self.config.algorithm.get("norm_adv_by_std_in_grpo", True), (
                "c1 sketch currently expects Dr.GRPO without std normalization."
            )
        assert not rollout_corr_enabled, "c1 sketch currently supports fully on-policy training only."
        assert actor_cfg.ppo_epochs == 1, "c1 sketch currently requires actor.ppo_epochs=1."
        assert actor_cfg.entropy_coeff == 0.0, "c1 sketch currently requires entropy_coeff=0."
        assert not actor_cfg.use_kl_loss, "c1 sketch currently requires actor.use_kl_loss=false."
        assert actor_cfg.policy_loss.get("loss_mode", "vanilla") == "vanilla", (
            "c1 sketch currently supports vanilla PPO loss only."
        )
        assert actor_cfg.loss_agg_mode == "seq-mean-token-sum-norm", (
            "c1 sketch currently requires actor.loss_agg_mode=seq-mean-token-sum-norm."
        )
        assert not shuffle, "c1 sketch currently requires actor.shuffle=false to preserve groups."
        joint_probe = self._get_joint_probe_settings()
        if not joint_probe.enabled:
            assert not self.config.trainer.balance_batch, "c1 sketch currently requires trainer.balance_batch=false."
        effective_use_dynamic_bsz = actor_cfg.use_dynamic_bsz if use_dynamic_bsz is None else use_dynamic_bsz
        assert not effective_use_dynamic_bsz, "c1 sketch currently requires use_dynamic_bsz=false."
        fsdp_strategy = actor_cfg.strategy
        assert fsdp_strategy in {"fsdp", "fsdp2"}, (
            f"c1 sketch currently supports actor.strategy in {{'fsdp','fsdp2'}}, got {fsdp_strategy!r}."
        )
        effective_micro_batch_size = (
            int(actor_cfg.ppo_micro_batch_size_per_gpu)
            if micro_batch_size_per_gpu is None
            else int(micro_batch_size_per_gpu)
        )
        assert effective_micro_batch_size <= group_size, (
            "c1 sketch currently requires micro_batch_size_per_gpu <= runtime group_size. "
            "Single-group shards are supported, but a micro-batch must not mix multiple prompt groups."
        )
        assert group_size % effective_micro_batch_size == 0, (
            "c1 sketch currently requires runtime group_size to be divisible by "
            "micro_batch_size_per_gpu so fixed-size micro-batches align with prompt-group shard boundaries."
        )
        assert group_size > 1, "c1 sketch requires runtime group_size > 1."

    def _build_actor_batch_td(
        self,
        batch: DataProto,
        *,
        mini_batch_size: int,
        group_size: int,
        epochs: int,
        seed: int,
        shuffle: bool,
        ghost_cfg: dict[str, Any] | None,
        c1_sketch_cfg: dict[str, Any] | None = None,
        c1_sketch_history_step: dict[str, Any] | None = None,
        probe_only: bool = False,
        micro_batch_size_per_gpu: int | None = None,
        use_dynamic_bsz: bool | None = None,
        force_group_size: int | None = None,
    ):
        batch_td = batch.to_tensordict()
        batch_td = left_right_2_no_padding(batch_td)
        calculate_entropy = self.config.actor_rollout_ref.actor.entropy_coeff != 0.0
        distillation_use_topk = (
            self.distillation_config.distillation_loss.loss_settings.use_topk
            if is_distillation_enabled(self.config.get("distillation"))
            else False
        )
        ghost_enabled = ghost_cfg is not None
        c1_sketch_enabled = c1_sketch_cfg is not None and bool(c1_sketch_cfg.get("enable", False))
        adv_estimator = self.config.algorithm.adv_estimator
        adv_estimator_name = adv_estimator.value if isinstance(adv_estimator, AdvantageEstimator) else str(adv_estimator)

        if ghost_enabled:
            self._validate_ghost_score_requirements(shuffle=shuffle, group_size=group_size)
        if c1_sketch_enabled:
            self._validate_c1_sketch_requirements(
                shuffle=shuffle,
                group_size=group_size,
                micro_batch_size_per_gpu=micro_batch_size_per_gpu,
                use_dynamic_bsz=use_dynamic_bsz,
            )

        assign_kwargs = dict(
            calculate_entropy=calculate_entropy,
            distillation_use_topk=distillation_use_topk,
            global_batch_size=mini_batch_size,
            mini_batch_size=mini_batch_size,
            epochs=epochs,
            seed=seed,
            dataloader_kwargs={"shuffle": shuffle},
            compute_loss=True,
            probe_only=probe_only,
            c1_sketch_cfg=c1_sketch_cfg if c1_sketch_enabled else None,
            c1_sketch_history_step=c1_sketch_history_step if c1_sketch_enabled else None,
            c1_sketch_adv_estimator=adv_estimator_name if c1_sketch_enabled else None,
            c1_sketch_group_size=group_size if c1_sketch_enabled else 1,
            ghost_score_cfg=ghost_cfg if ghost_enabled else None,
            force_group_size=(
                int(force_group_size)
                if force_group_size is not None
                else (group_size if ghost_enabled else 1)
            ),
        )
        if micro_batch_size_per_gpu is not None:
            assign_kwargs["micro_batch_size_per_gpu"] = micro_batch_size_per_gpu
        if use_dynamic_bsz is not None:
            assign_kwargs["use_dynamic_bsz"] = use_dynamic_bsz

        tu.assign_non_tensor(
            batch_td,
            **assign_kwargs,
        )
        if probe_only and bool(self.config.trainer.get("profile_joint_probe_memory", False)):
            tu.assign_non_tensor(batch_td, profile_joint_probe_memory=True)
        return batch_td

    def _select_ghost_probe_batch(
        self,
        batch: DataProto,
        probe_num_groups: int,
        group_size: int,
        selection: str = "shortest",
        selection_seed: int | None = None,
        excluded_uids: set[str] | None = None,
    ) -> tuple[DataProto, list[dict[str, Any]]]:
        if group_size <= 1:
            raise ValueError(f"ghost_score runtime group_size must be > 1, got {group_size}.")

        uid_array = batch.non_tensor_batch.get("uid", None)
        if uid_array is None:
            num_groups = min(probe_num_groups, len(batch) // group_size)
            selected_batch = batch[: num_groups * group_size]
            sample_ids = torch.arange(len(selected_batch), dtype=torch.long)
            selected_batch.batch["ghost_probe_sample_id"] = sample_ids
            selected_groups = []
            rewards = selected_batch.batch["token_level_rewards"].sum(dim=-1).detach().cpu().numpy().astype(np.float32)
            offset = 0
            for group_idx in range(num_groups):
                next_offset = offset + group_size
                selected_groups.append(
                    {
                        "uid": str(group_idx),
                        "start": offset,
                        "stop": next_offset,
                        "rewards": rewards[offset:next_offset].copy(),
                    }
                )
                offset = next_offset
            return selected_batch, selected_groups

        if "attention_mask" in batch.batch.keys():
            seq_lens = batch.batch["attention_mask"].sum(dim=-1).detach().cpu().numpy()
        else:
            seq_lens = np.ones(len(batch), dtype=np.int64)
        if "token_level_rewards" not in batch.batch.keys():
            raise ValueError("ghost_score probe requires token_level_rewards in batch.")
        sample_rewards = batch.batch["token_level_rewards"].sum(dim=-1).detach().cpu().numpy().astype(np.float32, copy=False)

        probe_groups: list[dict[str, Any]] = []
        excluded_uids = excluded_uids or set()
        unique_uids = [uid for uid in dict.fromkeys(uid_array.tolist()) if str(uid) not in excluded_uids]
        for uid in unique_uids:
            uid_indices = np.flatnonzero(uid_array == uid)
            if len(uid_indices) != group_size:
                continue
            probe_groups.append(
                {
                    "uid": str(uid),
                    "indices": uid_indices,
                    "seq_len_sum": int(seq_lens[uid_indices].sum()),
                    "rewards": sample_rewards[uid_indices].copy(),
                }
            )

        if not probe_groups:
            return batch[:0], []

        if selection == "shortest":
            selected_groups = sorted(probe_groups, key=lambda item: int(item["seq_len_sum"]))[:probe_num_groups]
        elif selection == "random":
            if selection_seed is None:
                selection_seed = self.global_steps + self.config.actor_rollout_ref.actor.data_loader_seed
            rng = np.random.default_rng(selection_seed)
            selected_group_ids = rng.choice(
                len(probe_groups), size=min(probe_num_groups, len(probe_groups)), replace=False
            )
            selected_groups = [probe_groups[int(group_id)] for group_id in selected_group_ids.tolist()]
        else:
            raise ValueError(f"Unsupported ghost probe_group_selection: {selection}")

        selected_indices = np.concatenate([group["indices"] for group in selected_groups]).astype(np.int64)
        selected_batch = batch.select_idxs(selected_indices)
        selected_batch.batch["ghost_probe_sample_id"] = torch.arange(len(selected_indices), dtype=torch.long)
        materialized_groups: list[dict[str, Any]] = []
        offset = 0
        for group in selected_groups:
            next_offset = offset + len(group["indices"])
            materialized_groups.append(
                {
                    "uid": str(group["uid"]),
                    "start": offset,
                    "stop": next_offset,
                    "rewards": np.asarray(group["rewards"], dtype=np.float32).copy(),
                }
            )
            offset = next_offset
        return selected_batch, materialized_groups

    def _extract_actor_group_q_sq(self, actor_output: DataProto, batch: DataProto) -> dict[str, float]:
        if actor_output.batch is None or "c1_sketch_group_q_sq" not in actor_output.batch.keys():
            return {}
        q_sq = actor_output.batch["c1_sketch_group_q_sq"].detach().cpu().numpy().astype(np.float32, copy=False)
        uid_array = batch.non_tensor_batch.get("uid", None)
        if uid_array is None:
            return {}
        uid_values = list(dict.fromkeys(uid_array.tolist()))
        num_groups = len(uid_values)
        num_q = int(q_sq.shape[0])
        if num_q == num_groups:
            return {str(uid): float(q_val) for uid, q_val in zip(uid_values, q_sq, strict=True)}

        batch_uids = uid_array.tolist()
        if num_q != len(batch_uids):
            raise ValueError(
                "c1 sketch group payload mismatch: expected either per-group or per-sample q values, "
                f"got {num_q} values for {num_groups} groups and {len(batch_uids)} samples."
            )

        q_sq_by_uid: dict[str, float] = {}
        for uid, q_val in zip(batch_uids, q_sq, strict=True):
            uid_str = str(uid)
            q_float = float(q_val)
            prev = q_sq_by_uid.get(uid_str)
            if prev is None:
                q_sq_by_uid[uid_str] = q_float
                continue
            if not math.isclose(prev, q_float, rel_tol=1e-5, abs_tol=1e-6):
                raise ValueError(
                    f"c1 sketch sample-aligned q payload is inconsistent within uid={uid_str}: "
                    f"{prev} vs {q_float}."
                )
        return q_sq_by_uid

    def _compute_diag_probe_metrics(
        self,
        probe_output: DataProto,
        probe_groups: list[dict[str, Any]],
        actor_output: DataProto,
        batch: DataProto,
        group_size: int,
        *,
        diag_key: str = "ghost_diag_raw",
        metric_prefix: str = "ghost_probe",
    ) -> dict[str, float]:
        if probe_output.batch is None or diag_key not in probe_output.batch.keys():
            return {}
        diag_raw = probe_output.batch[diag_key].detach().cpu().numpy().astype(np.float32, copy=False)
        sample_ids = probe_output.batch["ghost_diag_sample_id"].detach().cpu().numpy().astype(np.int64, copy=False)
        if diag_raw.shape[0] != sample_ids.shape[0]:
            raise ValueError(
                f"ghost probe diagonal payload mismatch: {diag_raw.shape[0]} diag values vs {sample_ids.shape[0]} sample ids."
            )
        ordered_diag = np.zeros_like(diag_raw)
        ordered_diag[sample_ids] = diag_raw

        q_sq_by_uid = self._extract_actor_group_q_sq(actor_output, batch)
        c2_group_values: list[float] = []
        c3_group_values: list[float] = []
        diag_mean_sum = 0.0
        total_probe_samples = 0.0
        group_size_float = float(group_size)

        for group in probe_groups:
            start = int(group["start"])
            stop = int(group["stop"])
            uid = str(group["uid"])
            rewards = np.asarray(group["rewards"], dtype=np.float32)
            diag = ordered_diag[start:stop]
            if diag.shape[0] != rewards.shape[0]:
                raise ValueError(
                    f"ghost probe diagonal payload returned {diag.shape[0]} samples for group {uid} "
                    f"with {rewards.shape[0]} rewards."
                )
            q_b = q_sq_by_uid.get(uid)
            if q_b is None:
                continue
            centered_rewards = rewards - rewards.mean()
            psi_sq_b = ((group_size_float / max(group_size_float - 1.0, 1.0)) ** 2) * float(
                np.dot(centered_rewards * centered_rewards, diag)
            )
            reward_var_b = float(np.dot(centered_rewards, centered_rewards) / max(group_size_float - 1.0, 1.0))
            tau_s_b = float(diag.mean())
            c2_group_values.append((psi_sq_b - group_size_float * float(q_b)) / max(group_size_float - 1.0, 1.0))
            c3_group_values.append(reward_var_b * tau_s_b + float(q_b))
            diag_mean_sum += float(diag.sum())
            total_probe_samples += float(diag.shape[0])

        c2_num_groups = float(len(c2_group_values))
        c3_num_valid_groups = float(len(c3_group_values))
        return {
            f"{metric_prefix}/c2_hat": (
                float(sum(c2_group_values)) / c2_num_groups if c2_num_groups > 0 else float("nan")
            ),
            f"{metric_prefix}/c2_sum_hat": float(sum(c2_group_values)),
            f"{metric_prefix}/c2_num_groups": c2_num_groups,
            f"{metric_prefix}/c3_hat": (
                float(sum(c3_group_values)) / c3_num_valid_groups if c3_num_valid_groups > 0 else float("nan")
            ),
            f"{metric_prefix}/c3_sum_hat": float(sum(c3_group_values)),
            f"{metric_prefix}/c3_num_valid_groups": c3_num_valid_groups,
            f"{metric_prefix}/c3_valid_group_ratio": (
                c3_num_valid_groups / c2_num_groups if c2_num_groups > 0 else float("nan")
            ),
            f"{metric_prefix}/diag_mean": (
                diag_mean_sum / total_probe_samples if total_probe_samples > 0 else float("nan")
            ),
            f"{metric_prefix}/probe_num_groups": float(len(probe_groups)),
        }

    def _count_complete_probe_groups(
        self,
        batch: DataProto,
        *,
        group_size: int,
        excluded_uids: set[str],
    ) -> int:
        uid_array = batch.non_tensor_batch.get("uid", None)
        if uid_array is None:
            return 0 if excluded_uids else len(batch) // group_size
        count = 0
        for uid in dict.fromkeys(uid_array.tolist()):
            if str(uid) in excluded_uids:
                continue
            if int(np.count_nonzero(uid_array == uid)) == group_size:
                count += 1
        return count

    def _record_joint_probe_metrics(self, metrics: dict[str, float]) -> None:
        finite_metrics = {
            key: float(value)
            for key, value in metrics.items()
            if math.isfinite(float(value))
        }
        use_debiased = self._joint_probe_debias_coefficients_enabled()
        controller_sources = (
            {
                "c1": "actor/c1_sketch/c1_unbiased_hat",
                "c2": "actor/c1_sketch/c2_unbiased_hat",
                "c3": "actor/c1_sketch/c3_unbiased_hat",
            }
            if use_debiased
            else {
                "c1": "actor/c1_sketch/c1_base_hat",
                "c2": "ghost_probe/c2_hat",
                "c3": "ghost_probe/c3_hat",
            }
        )
        for coefficient, source_key in controller_sources.items():
            value = finite_metrics.get(source_key)
            if value is None:
                continue
            controller_key = f"actor/c1_sketch/{coefficient}_controller_hat"
            metrics[controller_key] = value
            finite_metrics[controller_key] = value
        source_flag = float(use_debiased)
        metrics["joint_probe/debias_coefficients"] = source_flag
        metrics["adaptive_g/coefficient_source_debiased"] = source_flag
        finite_metrics["joint_probe/debias_coefficients"] = source_flag
        finite_metrics["adaptive_g/coefficient_source_debiased"] = source_flag
        self._latest_joint_probe_metrics.update(finite_metrics)
        history = self._joint_probe_history
        ema_beta = self._get_joint_probe_ema_beta()
        coefficients = {c: finite_metrics[k] for c, k in controller_sources.items() if k in finite_metrics}
        history.update(coefficients, step=self.global_steps, beta=ema_beta, source_debiased=use_debiased)
        metrics["joint_probe/snapshot_valid"] = float(history.snapshot_valid)
        metrics["joint_probe/ema_beta"] = ema_beta
        metrics["joint_probe/ema_enabled"] = float(ema_beta > 0.0)
        metrics["joint_probe/ema_updates"] = float(history.updates)
        if history.snapshot_valid:
            for c, value in history.values.items():
                key = f"actor/c1_sketch/{c}_controller_hat"
                metrics[f"{key}_joint_probe_ema"] = value
                metrics[f"{key}_ema"] = value
                if use_debiased:
                    metrics[f"actor/c1_sketch/{c}_unbiased_hat_joint_probe_ema"] = value
        self._latest_joint_probe_metrics.update({k: float(v) for k,v in metrics.items()
                                               if math.isfinite(float(v))})

    def _probe_joint_score(
        self,
        batch: DataProto,
        *,
        group_size: int,
        probe_cfg: dict[str, Any],
        settings: JointProbeSettings,
        round_index_offset: int = 0,
        sketch_seed_round_offset: int | None = None,
        record_metrics: bool = True,
        timing_raw: dict[str, float] | None = None,
    ) -> DataProto | None:
        probe_timing_raw = timing_raw if timing_raw is not None else {}
        if bool(probe_cfg.get("probe_compare_single_score_backward", False)):
            if settings.streaming_pool or settings.rounds != 1:
                raise ValueError("paired diagnostic must be invoked on one streamed chunk at a time")
            warm_cfg = dict(probe_cfg)
            warm_cfg["probe_compare_single_score_backward"] = False
            warm_cfg["probe_single_score_backward"] = False
            warm_cfg.pop("_full_coordinate_streaming_history_step", None)
            # Warm both PG and score kernels on the SAME responses; exclude this
            # call from the timing comparison, and never update controller/EMA.
            if round_index_offset == 0:
                self._probe_joint_score(
                    batch, group_size=group_size, probe_cfg=warm_cfg, settings=settings,
                    round_index_offset=round_index_offset,
                    sketch_seed_round_offset=sketch_seed_round_offset, record_metrics=False,
                )
            paired = []
            for single in (False, True):
                cfg = dict(probe_cfg)
                cfg["probe_compare_single_score_backward"] = False
                cfg["probe_single_score_backward"] = single
                start = time.perf_counter()
                result = self._probe_joint_score(
                    batch, group_size=group_size, probe_cfg=cfg, settings=settings,
                    round_index_offset=round_index_offset,
                    sketch_seed_round_offset=sketch_seed_round_offset, record_metrics=False,
                )
                result.meta_info["metrics"]["comparison/wall_s"] = time.perf_counter() - start
                paired.append(result)
            old, new = paired
            keys = ("actor/c1_sketch/c0_tilde_hat", "actor/c1_sketch/c1_base_hat",
                    "actor/c1_sketch/c1_unbiased_hat", "actor/c1_sketch/c2_unbiased_hat",
                    "actor/c1_sketch/c3_unbiased_hat", "ghost_probe/c2_hat", "ghost_probe/c3_hat")
            evidence = {"old": old.meta_info["metrics"], "new": new.meta_info["metrics"]}
            print("SINGLE_SCORE_PAIRED_EVIDENCE " + json.dumps(evidence, sort_keys=True), flush=True)
            for key in keys:
                a, b = old.meta_info["metrics"][key], new.meta_info["metrics"][key]
                # Corrected c1's relative error is ill-conditioned near cancellation.
                scale = abs(a)
                if key.endswith("c1_unbiased_hat"):
                    scale = max(scale, abs(old.meta_info["metrics"]["actor/c1_sketch/c1_base_hat"]))
                if not math.isfinite(a) or not math.isfinite(b) or abs(a-b) > 0.02 * scale + 1e-6:
                    raise RuntimeError(f"paired single-score mismatch {key}: old={a}, new={b}")
            new.meta_info["metrics"]["comparison/paired_pass"] = 1.0
            new.meta_info["metrics"]["comparison/old_wall_s"] = old.meta_info["metrics"]["comparison/wall_s"]
            for method, result in (("old", old), ("new", new)):
                for flag in ("optimizer_step_skipped", "parameter_versions_unchanged",
                             "optimizer_lrs_unchanged", "lr_scheduler_step_skipped"):
                    if result.meta_info["metrics"].get("joint_probe/audit/" + flag) != 1.0:
                        raise RuntimeError(f"paired {method} failed immutable-state audit: {flag}")
                for flag in ("complete_group_layout_passed", "sample_id_q_alignment_passed"):
                    if result.meta_info["metrics"].get("joint_probe/" + flag) != 1.0:
                        raise RuntimeError(f"paired {method} failed sample/group audit: {flag}")
            new.meta_info["comparison_old_metrics"] = dict(old.meta_info["metrics"])
            new.meta_info["comparison_old_sufficient_stats"] = old.meta_info["joint_probe_sufficient_stats"]
            if record_metrics:
                self._record_joint_probe_metrics(new.meta_info["metrics"])
            print("SINGLE_SCORE_PAIRED_PASS", flush=True)
            return new
        c1_cfg_raw = self.config.trainer.get("c1_sketch", None)
        if c1_cfg_raw is None:
            raise ValueError("joint probe requires trainer.c1_sketch configuration.")
        c1_cfg_base = OmegaConf.to_container(c1_cfg_raw, resolve=True)
        assert isinstance(c1_cfg_base, dict)

        dp_size = self._get_dp_size(self.actor_rollout_wg, "actor")
        probe_estimation_group_size = int(group_size)
        if self._adaptive_g.enabled and self._adaptive_g.fractional:
            uid_array = batch.non_tensor_batch.get("uid", None)
            if uid_array is None:
                raise ValueError("fractional joint probe requires uid to identify homogeneous prompt groups.")
            uid_group_sizes = [
                int(np.count_nonzero(uid_array == uid)) for uid in dict.fromkeys(uid_array.tolist())
            ]
            probe_estimation_group_size = homogeneous_probe_group_size(
                group_sizes=uid_group_sizes,
                target_group_size=float(group_size),
                dp_size=dp_size,
                min_group_size=3,
            )
        probe_shard_size = max(int(probe_cfg.get("probe_group_size", probe_estimation_group_size)), 1)
        probe_micro_batch_size = aligned_probe_micro_batch_size(
            group_size=probe_estimation_group_size,
            requested_shard_size=probe_shard_size,
        )
        probe_selection = str(probe_cfg.get("probe_group_selection", "random"))
        selection_seed_base = int(self.config.actor_rollout_ref.actor.data_loader_seed) + self.global_steps * 104729
        sketch_seed_base = int(c1_cfg_base.get("seed", 0))
        excluded_uids: set[str] = set()
        round_metrics: list[dict[str, float]] = []
        round_sufficient_stats: list[dict[str, Any]] = []
        unique_probe_uids: set[str] = set()
        valid_rounds = 0

        for round_index in range(settings.rounds):
            absolute_round_index = round_index_offset + round_index
            available_groups = self._count_complete_probe_groups(
                batch,
                group_size=probe_estimation_group_size,
                excluded_uids=excluded_uids,
            )
            probe_num_groups = aligned_probe_group_count(
                requested=settings.num_groups,
                available=available_groups,
                dp_size=dp_size,
            )
            if probe_num_groups < 2:
                if round_index == 0:
                    raise ValueError(
                        "joint probe has too few complete prompt groups after DP alignment: "
                        f"requested={settings.num_groups}, available={available_groups}, dp_size={dp_size}."
                    )
                break

            probe_batch, probe_groups = self._select_ghost_probe_batch(
                batch=batch,
                probe_num_groups=probe_num_groups,
                group_size=probe_estimation_group_size,
                selection=probe_selection,
                selection_seed=selection_seed_base + absolute_round_index,
                excluded_uids=excluded_uids,
            )
            if len(probe_groups) != probe_num_groups:
                raise RuntimeError(
                    "joint probe selected an unexpected number of complete groups: "
                    f"requested={probe_num_groups}, selected={len(probe_groups)}."
                )
            selected_uids = {str(group["uid"]) for group in probe_groups}
            unique_probe_uids.update(selected_uids)
            if not settings.round_replacement:
                excluded_uids.update(selected_uids)

            round_ghost_cfg = dict(probe_cfg)
            round_ghost_cfg["collect_mode"] = "diag"
            round_ghost_cfg["gradient_checkpointing"] = bool(
                probe_cfg.get("probe_gradient_checkpointing", False)
            )
            round_c1_cfg = dict(c1_cfg_base)
            round_c1_cfg["enable"] = True
            full_coordinate_c1 = bool(round_c1_cfg.get("full_coordinates", False))
            sketch_round_index = (
                absolute_round_index if sketch_seed_round_offset is None else int(sketch_seed_round_offset)
            )
            round_c1_cfg["seed"] = sketch_seed_base + sketch_round_index * settings.sketch_seed_stride
            align_ghost_to_c1 = bool(probe_cfg.get("probe_align_ghost_to_c1_sketch", False))
            if full_coordinate_c1 and align_ghost_to_c1:
                raise ValueError(
                    "full-coordinate c1 already matches the unsketched ghost geometry; "
                    "probe_align_ghost_to_c1_sketch must be false."
                )
            if align_ghost_to_c1:
                for key in ("module_mode", "module_filter", "last_n_layers", "include_lm_head"):
                    ghost_value = round_ghost_cfg.get(key)
                    c1_value = round_c1_cfg.get(key)
                    if ghost_value != c1_value:
                        raise ValueError(
                            "aligned joint probe requires identical c1/ghost parameter subspaces: "
                            f"{key}: ghost={ghost_value!r}, c1={c1_value!r}."
                        )
                round_ghost_cfg["coordinate_sketch_dim"] = int(round_c1_cfg.get("sketch_dim", 0))
                round_ghost_cfg["coordinate_sketch_seed"] = int(round_c1_cfg["seed"])
                round_ghost_cfg["emit_full_diag"] = bool(
                    probe_cfg.get("probe_emit_full_diag_for_comparison", True)
                )
            common_batch_kwargs = {
                "mini_batch_size": len(probe_batch),
                "group_size": probe_estimation_group_size,
                "epochs": 1,
                "seed": selection_seed_base + absolute_round_index,
                "shuffle": False,
                "c1_sketch_history_step": probe_cfg.get("_full_coordinate_streaming_history_step"),
                "probe_only": True,
                "micro_batch_size_per_gpu": probe_micro_batch_size,
                "use_dynamic_bsz": False,
                "force_group_size": 1,
            }
            score_gradient_scale = float(probe_cfg.get("probe_score_gradient_scale", 1.0))
            if not math.isfinite(score_gradient_scale) or score_gradient_scale <= 0.0:
                raise ValueError(
                    "trainer.ghost_score.probe_score_gradient_scale must be finite and positive, "
                    f"got {score_gradient_scale}."
                )
            if settings.backward_mode != "separate" and score_gradient_scale != 1.0:
                raise ValueError(
                    "probe_score_gradient_scale is only supported by separate joint-probe backward."
                )
            single_score_backward = use_single_score_backward(
                probe_cfg, round_c1_cfg, round_ghost_cfg, backward_mode=settings.backward_mode,
            )
            if single_score_backward:
                if settings.backward_mode != "separate" or not full_coordinate_c1 or align_ghost_to_c1:
                    raise ValueError("single-score joint requires separate mode and full coordinates without sketch")
                for key in ("module_mode", "module_filter", "last_n_layers", "include_lm_head"):
                    if round_ghost_cfg.get(key) != round_c1_cfg.get(key):
                        raise ValueError(f"single-score joint subspace mismatch: {key}")
                score_probe_batch = deepcopy(probe_batch)
                score_probe_batch.batch["joint_probe_original_advantages"] = (
                    probe_batch.batch["advantages"].detach().clone()
                )
                score_probe_batch.batch["advantages"] = (
                    score_probe_batch.batch["response_mask"].to(
                        dtype=score_probe_batch.batch["advantages"].dtype
                    ) * score_gradient_scale
                )
                batch_td = self._build_actor_batch_td(
                    score_probe_batch, ghost_cfg=round_ghost_cfg, c1_sketch_cfg=round_c1_cfg,
                    **common_batch_kwargs,
                )
                # _build_actor_batch_td selects the ordinary actor tensor keys;
                # carry this diagnostic-only tensor explicitly to worker slicing.
                batch_td["joint_probe_original_advantages"] = (
                    score_probe_batch.batch["joint_probe_original_advantages"]
                )
                tu.assign_non_tensor(batch_td, joint_probe_single_score_backward=True)
                if probe_cfg.get('_online_m_observer') is not None:
                    tu.assign_non_tensor(batch_td, online_m_observer=probe_cfg['_online_m_observer'])
                with marked_timer("single_score_backward", probe_timing_raw, color="red"):
                    combined_output = self.actor_rollout_wg.update_actor(batch_td)
                c1_output_raw = ghost_output_raw = combined_output
                worker_metrics = reduce_metrics(tu.get(combined_output, "metrics"))
            elif settings.backward_mode == "shared":
                batch_td = self._build_actor_batch_td(
                    probe_batch,
                    ghost_cfg=round_ghost_cfg,
                    c1_sketch_cfg=round_c1_cfg,
                    **common_batch_kwargs,
                )
                with marked_timer("shared_backward", probe_timing_raw, color="red"):
                    shared_output = self.actor_rollout_wg.update_actor(batch_td)
                c1_output_raw = shared_output
                ghost_output_raw = shared_output
                worker_metrics = reduce_metrics(tu.get(shared_output, "metrics"))
            else:
                c1_batch_td = self._build_actor_batch_td(
                    probe_batch,
                    ghost_cfg=None,
                    c1_sketch_cfg=round_c1_cfg,
                    **common_batch_kwargs,
                )
                with marked_timer("c1_backward", probe_timing_raw, color="red"):
                    c1_output_raw = self.actor_rollout_wg.update_actor(c1_batch_td)

                score_probe_batch = deepcopy(probe_batch)
                # Numerically scale the score-only backward without changing the
                # estimator. GhostScoreDiagCollector derives the matching alpha
                # from these advantages and divides squared parameter gradients
                # by alpha**2, so the recovered per-sample score norm is invariant
                # in exact arithmetic. This is useful when long-context reduced-
                # precision backward would otherwise underflow tiny gradients.
                score_probe_batch.batch["advantages"] = (
                    score_probe_batch.batch["response_mask"].to(
                        dtype=score_probe_batch.batch["advantages"].dtype
                    )
                    * score_gradient_scale
                )
                ghost_batch_td = self._build_actor_batch_td(
                    score_probe_batch,
                    ghost_cfg=round_ghost_cfg,
                    c1_sketch_cfg=None,
                    **common_batch_kwargs,
                )
                with marked_timer("ghost_backward", probe_timing_raw, color="red"):
                    ghost_output_raw = self.actor_rollout_wg.update_actor(ghost_batch_td)
                worker_metrics = reduce_metrics(tu.get(c1_output_raw, "metrics"))
                ghost_worker_metrics = reduce_metrics(tu.get(ghost_output_raw, "metrics"))
                for key in ("probe_only/peak_allocated_gib", "probe_only/peak_reserved_gib"):
                    if key in ghost_worker_metrics and key in worker_metrics:
                        ghost_worker_metrics[key] = max(ghost_worker_metrics[key], worker_metrics[key])
                worker_metrics.update(ghost_worker_metrics)
            current_metrics: dict[str, float] = {}
            current_metrics.update({k:float(v) for k,v in worker_metrics.items() if k.startswith('regularization/')})
            current_metrics["joint_probe/score_gradient_scale"] = score_gradient_scale
            current_metrics["joint_probe/single_score_backward"] = float(single_score_backward)
            current_metrics.update(
                {
                    f"ghost_probe/{key[len('ghost/') :]}": float(value)
                    for key, value in worker_metrics.items()
                    if key.startswith("ghost/")
                }
            )
            current_metrics.update(
                {
                    f"actor/{key}": float(value)
                    for key, value in worker_metrics.items()
                    if key.startswith("c1_sketch/")
                }
            )
            current_metrics.update(
                {
                    f"joint_probe/audit/{key[len('probe_only/') :]}": float(value)
                    for key, value in worker_metrics.items()
                    if key.startswith("probe_only/")
                }
            )

            probe_tensors: dict[str, torch.Tensor] = {}
            for output, key, dtype in (
                (ghost_output_raw, "ghost_diag_raw", torch.float32),
                (ghost_output_raw, "ghost_diag_full_raw", torch.float32),
                (ghost_output_raw, "ghost_diag_sample_id", torch.long),
                (c1_output_raw, "c1_sketch_group_q_sq", torch.float32),
                (c1_output_raw, "c1_sketch_sum_vec", torch.float32),
                (c1_output_raw, "c1_sketch_sum_vec_sq", torch.float32),
                (c1_output_raw, "c1_sketch_streaming_cumulative", torch.float32),
                (c1_output_raw, "c1_sketch_sum_sq", torch.float64),
                (c1_output_raw, "c1_sketch_count", torch.float32),
            ):
                tensor = tu.get(output, key, default=None)
                if tensor is not None:
                    probe_tensors[key] = tensor.to(dtype)
            required_tensors = {
                "ghost_diag_raw",
                "ghost_diag_sample_id",
                "c1_sketch_group_q_sq",
                "c1_sketch_sum_sq",
                "c1_sketch_count",
            }
            required_tensors.add(
                "c1_sketch_sum_vec_sq" if full_coordinate_c1 else "c1_sketch_sum_vec"
            )
            if not required_tensors.issubset(probe_tensors):
                missing = sorted(required_tensors.difference(probe_tensors))
                raise RuntimeError(f"joint probe worker output is missing tensors: {missing}")
            sum_sq_rows = probe_tensors["c1_sketch_sum_sq"].reshape(-1)
            count_rows = probe_tensors["c1_sketch_count"].reshape(-1)
            if not torch.allclose(sum_sq_rows, sum_sq_rows[0].expand_as(sum_sq_rows)):
                raise RuntimeError("joint probe c1 sketch sum_sq replicas disagree across actor outputs.")
            if not torch.allclose(count_rows, count_rows[0].expand_as(count_rows)):
                raise RuntimeError("joint probe c1 sketch count replicas disagree across actor outputs.")
            sufficient_stats = {
                "sum_sq": float(sum_sq_rows[0].detach().cpu().item()),
                "count": float(count_rows[0].detach().cpu().item()),
            }
            if full_coordinate_c1:
                sum_vec_sq_rows = probe_tensors["c1_sketch_sum_vec_sq"].reshape(-1)
                if not torch.allclose(
                    sum_vec_sq_rows, sum_vec_sq_rows[0].expand_as(sum_vec_sq_rows)
                ):
                    raise RuntimeError(
                        "joint probe full-coordinate sum_vec_sq replicas disagree across actor outputs."
                    )
                sufficient_stats["sum_vec_sq"] = float(
                    sum_vec_sq_rows[0].detach().cpu().item()
                )
                cumulative_rows = probe_tensors.get("c1_sketch_streaming_cumulative")
                sufficient_stats["streaming_cumulative"] = float(
                    cumulative_rows.reshape(-1)[0].detach().cpu().item()
                    if cumulative_rows is not None
                    else 0.0
                )
            else:
                sum_vec_rows = probe_tensors["c1_sketch_sum_vec"]
                if sum_vec_rows.ndim != 2 or sum_vec_rows.shape[0] == 0:
                    raise RuntimeError(
                        "joint probe c1 sketch returned invalid streamed sum_vec shape: "
                        f"{tuple(sum_vec_rows.shape)}."
                    )
                if not torch.allclose(sum_vec_rows, sum_vec_rows[0:1].expand_as(sum_vec_rows)):
                    raise RuntimeError(
                        "joint probe c1 sketch sum_vec replicas disagree across actor outputs."
                    )
                sufficient_stats["sum_vec"] = sum_vec_rows[0].detach().cpu().clone()
            probe_output = DataProto.from_tensordict(
                tu.get_tensordict(
                    {
                        key: value
                        for key, value in probe_tensors.items()
                        if key
                        not in {
                            "c1_sketch_sum_vec",
                            "c1_sketch_sum_vec_sq",
                            "c1_sketch_streaming_cumulative",
                            "c1_sketch_sum_sq",
                            "c1_sketch_count",
                        }
                    }
                )
            )
            current_metrics.update(
                self._compute_diag_probe_metrics(
                    probe_output=probe_output,
                    probe_groups=probe_groups,
                    actor_output=probe_output,
                    batch=probe_batch,
                    group_size=probe_estimation_group_size,
                )
            )
            if "ghost_diag_full_raw" in probe_tensors:
                full_geometry_metrics = self._compute_diag_probe_metrics(
                    probe_output=probe_output,
                    probe_groups=probe_groups,
                    actor_output=probe_output,
                    batch=probe_batch,
                    group_size=probe_estimation_group_size,
                    diag_key="ghost_diag_full_raw",
                    metric_prefix="ghost_probe/full_geometry",
                )
                current_metrics.update(full_geometry_metrics)
            current_metrics["joint_probe/complete_group_layout_passed"] = 1.0
            current_metrics["joint_probe/sample_id_q_alignment_passed"] = 1.0
            for key in (
                "ghost_probe/c2_sum_hat",
                "ghost_probe/c2_num_groups",
                "ghost_probe/c3_sum_hat",
                "ghost_probe/c3_num_valid_groups",
            ):
                sufficient_stats[key.removeprefix("ghost_probe/")] = float(current_metrics[key])
            self._attach_derived_probe_metrics(current_metrics)

            c0_tilde_hat = current_metrics.get("actor/c1_sketch/c0_tilde_hat", float("nan"))
            c1_base_hat = current_metrics.get("actor/c1_sketch/c1_base_hat", float("nan"))
            c2_hat = current_metrics.get("ghost_probe/c2_hat", float("nan"))
            c3_hat = current_metrics.get("ghost_probe/c3_hat", float("nan"))
            corrected = apply_unbiased_c_correction(
                group_size=probe_estimation_group_size,
                c0_tilde_hat=float(c0_tilde_hat),
                c1_raw_hat=float(c1_base_hat),
                c2_hat=float(c2_hat),
                c3_hat=float(c3_hat),
            )
            current_metrics.update({f"actor/c1_sketch/{key}": value for key, value in corrected.items()})
            if "ghost_probe/full_geometry/c2_hat" in current_metrics:
                full_geometry_corrected = apply_unbiased_c_correction(
                    group_size=probe_estimation_group_size,
                    c0_tilde_hat=float(c0_tilde_hat),
                    c1_raw_hat=float(c1_base_hat),
                    c2_hat=float(current_metrics["ghost_probe/full_geometry/c2_hat"]),
                    c3_hat=float(current_metrics["ghost_probe/full_geometry/c3_hat"]),
                )
                current_metrics.update(
                    {
                        f"joint_probe/full_geometry/{key}": value
                        for key, value in full_geometry_corrected.items()
                    }
                )
                for key in (
                    "c2_sum_hat",
                    "c2_num_groups",
                    "c3_sum_hat",
                    "c3_num_valid_groups",
                ):
                    sufficient_stats[f"full_geometry_{key}"] = float(
                        current_metrics[f"ghost_probe/full_geometry/{key}"]
                    )
            current_metrics["joint_probe/aligned_coordinate_geometry"] = float(align_ghost_to_c1)
            current_metrics["joint_probe/full_coordinate_c1"] = float(full_coordinate_c1)
            current_metrics["joint_probe/round_index"] = float(absolute_round_index)
            current_metrics["joint_probe/sketch_round_index"] = float(sketch_round_index)
            current_metrics["joint_probe/groups_this_round"] = float(len(probe_groups))
            round_valid = all(math.isfinite(float(value)) for value in corrected.values())
            current_metrics["joint_probe/round_valid"] = float(round_valid)
            valid_rounds += int(round_valid)
            round_metrics.append(current_metrics)
            round_sufficient_stats.append(sufficient_stats)

        if not round_metrics:
            return None
        if valid_rounds == 0:
            raise RuntimeError(
                "joint probe completed backward passes but produced no finite corrected c1/c2/c3 round."
            )
        metrics = aggregate_probe_rounds(round_metrics, aggregation=settings.aggregation)
        metrics.update(
            {
                "joint_probe/enabled": 1.0,
                "joint_probe/rounds_requested": float(settings.rounds),
                "joint_probe/valid_rounds": float(valid_rounds),
                "joint_probe/groups_requested_per_round": float(settings.num_groups),
                "joint_probe/unique_groups": float(len(unique_probe_uids)),
                "joint_probe/dp_size": float(dp_size),
                "joint_probe/runtime_group_size": float(group_size),
                "joint_probe/estimation_group_size": float(probe_estimation_group_size),
                "joint_probe/micro_batch_size_per_gpu": float(probe_micro_batch_size),
                "joint_probe/round_replacement": float(settings.round_replacement),
                "joint_probe/separate_backward": float(settings.backward_mode == "separate"),
            }
        )
        if record_metrics:
            self._record_joint_probe_metrics(metrics)
        round_evidence_keys = (
            "actor/c1_sketch/c0_tilde_hat",
            "actor/c1_sketch/c1_base_hat",
            "actor/c1_sketch/c1_unbiased_hat",
            "actor/c1_sketch/c2_unbiased_hat",
            "actor/c1_sketch/c3_unbiased_hat",
            "ghost_probe/c2_hat",
            "ghost_probe/c3_hat",
            "ghost_probe/num_zero_alpha",
        )
        for current_metrics in round_metrics:
            evidence_round_index = int(current_metrics["joint_probe/round_index"])
            for key in round_evidence_keys:
                value = current_metrics.get(key)
                if value is not None:
                    metrics[f"joint_probe/round_{evidence_round_index}/{key}"] = float(value)
        return DataProto.from_single_dict(
            data={},
            meta_info={
                "metrics": metrics,
                "joint_probe_sufficient_stats": round_sufficient_stats,
            },
        )

    def _prepare_fixed_joint_probe_batch(
        self,
        prompt_batch: DataProto,
        *,
        probe_group_size: int,
        timing_raw: dict[str, float],
        sleep_replicas_after_generation: bool,
    ) -> tuple[DataProto, float]:
        """Generate one independent probe rollout and attach RLOO training fields without updating theta."""

        batch, _ = self._generate_and_score_prompt_batch(
            prompt_batch,
            group_size=probe_group_size,
            timing_raw=timing_raw,
            curr_step_profile=False,
            sleep_replicas_after_generation=sleep_replicas_after_generation,
        )
        if "response_mask" not in batch.batch.keys():
            batch.batch["response_mask"] = compute_response_mask(batch)
        if self.config.trainer.balance_batch:
            self._balance_batch(batch, metrics={}, logging_prefix="fixed_joint_probe_seqlen")
        self._attach_training_batch_meta(batch)

        with marked_timer("old_log_prob", timing_raw, color="blue"):
            old_log_prob, _ = self._compute_old_log_prob(batch)
        if "entropys" in old_log_prob.batch:
            old_log_prob.batch.pop("entropys")
        batch = batch.union(old_log_prob)
        if "old_log_probs" not in batch.batch:
            raise RuntimeError("fixed independent joint probe failed to compute old_log_probs.")

        reward_tensor, _ = extract_reward(batch)
        batch.batch["token_level_scores"] = reward_tensor
        batch.batch["token_level_rewards"] = reward_tensor
        with marked_timer("advantage", timing_raw):
            batch = compute_advantage(
                batch,
                adv_estimator=self.config.algorithm.adv_estimator,
                gamma=self.config.algorithm.gamma,
                lam=self.config.algorithm.lam,
                num_repeat=probe_group_size,
                norm_adv_by_std_in_grpo=self.config.algorithm.get("norm_adv_by_std_in_grpo", True),
                config=self.config.algorithm,
            )
        reward_mean = float(reward_tensor.sum(dim=-1).float().mean().detach().cpu().item())
        return batch, reward_mean

    def _run_fixed_independent_joint_probe(
        self,
        *,
        runtime_group_size: "int | float",
        timing_raw: dict[str, float],
    ) -> DataProto | None:
        """Estimate c0--c3 from fixed-size, independently generated rollouts at the current theta."""

        if not self._is_joint_probe_step():
            return None
        probe_group_size = self._get_fixed_joint_probe_group_size()
        if probe_group_size <= 0:
            return None

        ghost_cfg = self.config.trainer.get("ghost_score", None)
        if ghost_cfg is None:
            return None
        probe_cfg = OmegaConf.to_container(ghost_cfg, resolve=True)
        assert isinstance(probe_cfg, dict)
        settings = self._get_joint_probe_settings()
        streaming_pool = bool(settings.streaming_pool)
        external_chunk_index = int(probe_cfg.get("probe_external_chunk_index", -1))
        external_total_chunks = int(probe_cfg.get("probe_external_total_chunks", 0))
        if external_chunk_index >= 0:
            if settings.rounds != 1:
                raise ValueError("external streamed chunks require probe_rounds=1 per process.")
            if external_total_chunks <= external_chunk_index:
                raise ValueError(
                    "probe_external_total_chunks must exceed probe_external_chunk_index: "
                    f"index={external_chunk_index}, total={external_total_chunks}."
                )
            sample_prompts = settings.num_groups * external_total_chunks
        else:
            sample_prompts = settings.num_groups * settings.rounds
        required_prompts = settings.num_groups * settings.rounds
        dataset_size = len(self.train_dataset)
        online_m = self.config.trainer.get('online_m', {})
        sampling_wr = bool(online_m.get('enable', False))
        if sampling_wr:
            if self._get_dp_size(self.actor_rollout_wg, 'actor') not in (1, 2, 4) or not streaming_pool or self._get_joint_probe_ema_beta() != 0.:
                raise ValueError('Allocation selection requires DP1/DP2/DP4, pooled streaming, no EMA')
        if sample_prompts > dataset_size and not sampling_wr:
            raise ValueError(
                "fixed independent joint probe requires distinct prompts across rollout repeats: "
                f"requested={sample_prompts}, dataset_size={dataset_size}."
            )

        base_seed = int(probe_cfg["probe_data_seed"])
        seed_stride = int(probe_cfg.get("probe_data_seed_stride", 1000003))
        step_seed = base_seed + self.global_steps * seed_stride
        rng = np.random.default_rng(step_seed)
        sampled_prompt_indices = rng.choice(dataset_size, size=sample_prompts, replace=sampling_wr).tolist()
        if external_chunk_index >= 0:
            external_start = external_chunk_index * settings.num_groups
            external_stop = external_start + settings.num_groups
            prompt_indices = sampled_prompt_indices[external_start:external_stop]
        else:
            prompt_indices = sampled_prompt_indices
        single_round_settings = JointProbeSettings(
            enabled=True,
            rounds=1,
            num_groups=settings.num_groups,
            aggregation=settings.aggregation,
            round_replacement=False,
            sketch_seed_stride=settings.sketch_seed_stride,
            backward_mode=settings.backward_mode,
        )

        repeat_metrics: list[dict[str, float]] = []
        repeat_sufficient_stats: list[dict[str, Any]] = []
        comparison_old_metrics: list[dict[str, float]] = []
        comparison_old_stats: list[dict[str, Any]] = []
        total_probe_responses = 0
        for repeat_index in range(settings.rounds):
            if repeat_index > 0:
                # The preceding probe rollout slept colocated vLLM replicas so
                # FSDP can unshard for log-prob and probe backward without
                # overlapping the rollout engine's weights/KV cache.  Wake the
                # same-theta replicas before generating the next independent
                # repeat; no optimizer or parameter update occurs here.
                with marked_timer("wake_weights", timing_raw, color="red"):
                    self.checkpoint_manager.update_weights(self.global_steps)
            absolute_repeat_index = (
                external_chunk_index if external_chunk_index >= 0 else repeat_index
            )
            start = repeat_index * settings.num_groups
            stop = start + settings.num_groups
            examples = [self.train_dataset[int(index)] for index in prompt_indices[start:stop]]
            prompt_batch = DataProto.from_single_dict(self._train_collate_fn(examples))
            probe_batch, reward_mean = self._prepare_fixed_joint_probe_batch(
                prompt_batch,
                probe_group_size=probe_group_size,
                timing_raw=timing_raw,
                # Free rollout weights/KV cache before FSDP old-log-prob and
                # probe backward.  Leaving replicas awake here can exhaust a
                # 96-GiB device when FSDP unshards the Qwen3-8B actor.
                sleep_replicas_after_generation=True,
            )
            repeat_probe_cfg = dict(probe_cfg)
            if sampling_wr:
                repeat_probe_cfg['_online_m_observer'] = dict(first=repeat_index==0,
                    last=repeat_index==settings.rounds-1, B=required_prompts, G=probe_group_size,
                    previous_g=float(runtime_group_size), step=int(self.global_steps),
                    probe_selection=dict(self.config.trainer.get('probe_selection', {})),
                    artifact=os.path.join(str(online_m['artifact_dir']),f'probe_step{self.global_steps}.json'))
            full_coordinate_streaming = bool(
                streaming_pool
                and settings.rounds > 1
                and self.config.trainer.c1_sketch.get("full_coordinates", False)
            )
            if full_coordinate_streaming:
                repeat_probe_cfg["_full_coordinate_streaming_history_step"] = {
                    "step_weight": 1.0,
                    "emit_step_metrics": True,
                    "emit_block_metrics": repeat_index == settings.rounds - 1,
                }
            probe_output = self._probe_joint_score(
                probe_batch,
                group_size=probe_group_size,
                probe_cfg=repeat_probe_cfg,
                settings=single_round_settings,
                round_index_offset=absolute_repeat_index,
                # A streamed pooled estimator must use one common sketch basis
                # so its chunk-level vector sums are additive.
                sketch_seed_round_offset=0 if streaming_pool else None,
                record_metrics=False,
                timing_raw=timing_raw,
            )
            if probe_output is None:
                raise RuntimeError(f"fixed independent joint probe repeat {repeat_index} emitted no metrics.")
            current_metrics = dict(probe_output.meta_info["metrics"])
            current_metrics["joint_probe/reward_mean"] = reward_mean
            current_metrics["joint_probe/chunk_num_responses"] = float(len(probe_batch))
            current_metrics[f"joint_probe/round_{absolute_repeat_index}/reward_mean"] = reward_mean
            current_metrics[f"joint_probe/round_{absolute_repeat_index}/data_seed"] = float(
                step_seed + absolute_repeat_index
            )
            repeat_metrics.append(current_metrics)
            current_stats = probe_output.meta_info.get("joint_probe_sufficient_stats", [])
            if len(current_stats) != 1:
                raise RuntimeError(
                    "fixed independent joint probe expected one sufficient-statistics payload per streamed chunk, "
                    f"got {len(current_stats)}."
                )
            repeat_sufficient_stats.append(dict(current_stats[0]))
            if bool(probe_cfg.get("probe_compare_single_score_backward", False)):
                comparison_old_metrics.append(dict(probe_output.meta_info["comparison_old_metrics"]))
                old_stats = probe_output.meta_info["comparison_old_sufficient_stats"]
                if len(old_stats) != 1:
                    raise RuntimeError("paired streaming expected one old-path payload per chunk")
                comparison_old_stats.append(dict(old_stats[0]))
            sufficient_stats_output = str(
                probe_cfg.get("probe_sufficient_stats_output", "") or ""
            ).strip()
            if sufficient_stats_output:
                if not os.path.isabs(sufficient_stats_output):
                    raise ValueError(
                        "probe_sufficient_stats_output must be an absolute path, got "
                        f"{sufficient_stats_output!r}."
                    )
                artifact_parent = os.path.dirname(sufficient_stats_output)
                os.makedirs(artifact_parent, exist_ok=True)
                artifact_payload = {
                    "schema_version": 1,
                    "global_step": int(self.global_steps),
                    "probe_group_size": int(probe_group_size),
                    "chunk_num_groups": int(settings.num_groups),
                    "external_chunk_index": int(external_chunk_index),
                    "external_total_chunks": int(external_total_chunks),
                    "data_seed": int(step_seed + absolute_repeat_index),
                    "sketch_seed": int(self.config.trainer.c1_sketch.seed),
                    "stats": dict(current_stats[0]),
                    "metrics": {key: float(value) for key, value in current_metrics.items()},
                }
                artifact_tmp = (
                    f"{sufficient_stats_output}.tmp.{os.getpid()}.{uuid.uuid4().hex}"
                )
                torch.save(artifact_payload, artifact_tmp)
                os.replace(artifact_tmp, sufficient_stats_output)
                current_metrics["joint_probe/sufficient_stats_artifact_written"] = 1.0
            total_probe_responses += len(probe_batch)

        # The ordinary training rollout follows the fixed probe at the same
        # theta and expects rollout replicas to be awake.
        with marked_timer("wake_weights", timing_raw, color="red"):
            self.checkpoint_manager.update_weights(self.global_steps)

        metrics = aggregate_probe_rounds(repeat_metrics, aggregation=settings.aggregation)
        for timing_name in (
            "gen",
            "reward",
            "old_log_prob",
            "advantage",
            "c1_backward",
            "ghost_backward",
            "shared_backward",
            "single_score_backward",
            "wake_weights",
        ):
            if timing_name in timing_raw:
                metrics[f"joint_probe/timing_s/{timing_name}"] = float(timing_raw[timing_name])
        for current_metrics in repeat_metrics:
            for key, value in current_metrics.items():
                if key.startswith("joint_probe/round_"):
                    metrics[key] = float(value)
        valid_rounds = sum(int(current.get("joint_probe/valid_rounds", 0.0)) for current in repeat_metrics)
        unique_groups = sum(int(current.get("joint_probe/unique_groups", 0.0)) for current in repeat_metrics)
        if streaming_pool:
            if len(repeat_sufficient_stats) != settings.rounds or valid_rounds != settings.rounds:
                raise RuntimeError(
                    "streaming joint probe requires every configured chunk to complete with finite diagnostics: "
                    f"chunks={len(repeat_sufficient_stats)}/{settings.rounds}, "
                    f"valid={valid_rounds}/{settings.rounds}."
                )
            has_full_coordinate_scalar = all(
                "sum_vec_sq" in stats for stats in repeat_sufficient_stats
            )
            if has_full_coordinate_scalar:
                cumulative_stats = [
                    stats
                    for stats in repeat_sufficient_stats
                    if float(stats.get("streaming_cumulative", 0.0)) == 1.0
                ]
                if len(repeat_sufficient_stats) == 1:
                    c1_pooled_stats = repeat_sufficient_stats[0]
                elif len(cumulative_stats) == 1:
                    c1_pooled_stats = cumulative_stats[0]
                else:
                    raise RuntimeError(
                        "full-coordinate streaming requires exactly one final cumulative scalar payload; "
                        f"chunks={len(repeat_sufficient_stats)}, cumulative={len(cumulative_stats)}."
                    )
                pooled_sum_vec_sq = float(c1_pooled_stats["sum_vec_sq"])
                pooled_sum_sq = float(c1_pooled_stats["sum_sq"])
                pooled_count = float(c1_pooled_stats["count"])
            else:
                sum_vecs = [stats["sum_vec"].to(dtype=torch.float64) for stats in repeat_sufficient_stats]
                if len({tuple(value.shape) for value in sum_vecs}) != 1:
                    raise RuntimeError(
                        "streaming joint probe received inconsistent sketch dimensions across chunks."
                    )
                pooled_sum_vec = torch.stack(sum_vecs, dim=0).sum(dim=0)
                if not bool(torch.isfinite(pooled_sum_vec).all().item()):
                    raise RuntimeError("streaming joint probe produced a non-finite c1 vector sum.")
                pooled_sum_vec_sq = float(torch.dot(pooled_sum_vec, pooled_sum_vec).item())
                pooled_sum_sq = sum(float(stats["sum_sq"]) for stats in repeat_sufficient_stats)
                pooled_count = sum(float(stats["count"]) for stats in repeat_sufficient_stats)
            expected_count = float(required_prompts)
            if not math.isclose(pooled_count, expected_count, rel_tol=0.0, abs_tol=1e-5):
                raise RuntimeError(
                    "streaming joint probe pooled an unexpected number of prompt gradients: "
                    f"expected={expected_count}, actual={pooled_count}."
                )
            if not math.isfinite(pooled_sum_vec_sq) or not math.isfinite(pooled_sum_sq):
                raise RuntimeError("streaming joint probe produced non-finite c1 sufficient statistics.")
            pooled_c1 = pooled_sketch_c1_from_sufficient_stats(
                sum_vec_sq=pooled_sum_vec_sq,
                sum_sq=pooled_sum_sq,
                count=pooled_count,
                eps=float(probe_cfg.get("eps", 1e-12)),
            )
            pooled_c2_sum = sum(float(stats["c2_sum_hat"]) for stats in repeat_sufficient_stats)
            pooled_c2_count = sum(float(stats["c2_num_groups"]) for stats in repeat_sufficient_stats)
            pooled_c3_sum = sum(float(stats["c3_sum_hat"]) for stats in repeat_sufficient_stats)
            pooled_c3_count = sum(float(stats["c3_num_valid_groups"]) for stats in repeat_sufficient_stats)
            if not math.isclose(pooled_c2_count, expected_count, rel_tol=0.0, abs_tol=1e-5):
                raise RuntimeError(
                    "streaming joint probe c2 group count does not match the pooled prompt count: "
                    f"c2={pooled_c2_count}, prompts={expected_count}."
                )
            if not math.isclose(pooled_c3_count, expected_count, rel_tol=0.0, abs_tol=1e-5):
                raise RuntimeError(
                    "streaming joint probe c3 group count does not match the pooled prompt count: "
                    f"c3={pooled_c3_count}, prompts={expected_count}."
                )
            pooled_c2 = pooled_c2_sum / pooled_c2_count
            pooled_c3 = pooled_c3_sum / pooled_c3_count
            pooled_corrected = apply_unbiased_c_correction(
                group_size=probe_group_size,
                c0_tilde_hat=float(pooled_c1["c0_tilde_hat"]),
                c1_raw_hat=float(pooled_c1["c1_base_hat"]),
                c2_hat=pooled_c2,
                c3_hat=pooled_c3,
            )
            pooled_full_geometry: dict[str, float] = {}
            full_geometry_keys = {
                "c2_sum": "full_geometry_c2_sum_hat",
                "c2_count": "full_geometry_c2_num_groups",
                "c3_sum": "full_geometry_c3_sum_hat",
                "c3_count": "full_geometry_c3_num_valid_groups",
            }
            if all(all(key in stats for key in full_geometry_keys.values()) for stats in repeat_sufficient_stats):
                full_c2_sum = sum(
                    float(stats[full_geometry_keys["c2_sum"]]) for stats in repeat_sufficient_stats
                )
                full_c2_count = sum(
                    float(stats[full_geometry_keys["c2_count"]]) for stats in repeat_sufficient_stats
                )
                full_c3_sum = sum(
                    float(stats[full_geometry_keys["c3_sum"]]) for stats in repeat_sufficient_stats
                )
                full_c3_count = sum(
                    float(stats[full_geometry_keys["c3_count"]]) for stats in repeat_sufficient_stats
                )
                if not math.isclose(full_c2_count, expected_count, rel_tol=0.0, abs_tol=1e-5):
                    raise RuntimeError(
                        "streaming full-geometry c2 count does not match the pooled prompt count: "
                        f"c2={full_c2_count}, prompts={expected_count}."
                    )
                if not math.isclose(full_c3_count, expected_count, rel_tol=0.0, abs_tol=1e-5):
                    raise RuntimeError(
                        "streaming full-geometry c3 count does not match the pooled prompt count: "
                        f"c3={full_c3_count}, prompts={expected_count}."
                    )
                full_c2 = full_c2_sum / full_c2_count
                full_c3 = full_c3_sum / full_c3_count
                full_corrected = apply_unbiased_c_correction(
                    group_size=probe_group_size,
                    c0_tilde_hat=float(pooled_c1["c0_tilde_hat"]),
                    c1_raw_hat=float(pooled_c1["c1_base_hat"]),
                    c2_hat=full_c2,
                    c3_hat=full_c3,
                )
                pooled_full_geometry = {
                    "ghost_probe/full_geometry/c2_hat": full_c2,
                    "ghost_probe/full_geometry/c3_hat": full_c3,
                    "joint_probe/full_geometry/c1_unbiased_hat": float(
                        full_corrected["c1_unbiased_hat"]
                    ),
                    "joint_probe/full_geometry/c2_unbiased_hat": float(
                        full_corrected["c2_unbiased_hat"]
                    ),
                    "joint_probe/full_geometry/c3_unbiased_hat": float(
                        full_corrected["c3_unbiased_hat"]
                    ),
                    "joint_probe/full_geometry/c2_sum_hat": full_c2_sum,
                    "joint_probe/full_geometry/c2_num_groups": full_c2_count,
                    "joint_probe/full_geometry/c3_sum_hat": full_c3_sum,
                    "joint_probe/full_geometry/c3_num_valid_groups": full_c3_count,
                }
            pooled_values = (*pooled_c1.values(), pooled_c2, pooled_c3, *pooled_corrected.values())
            if not all(math.isfinite(float(value)) for value in pooled_values):
                raise RuntimeError("streaming joint probe produced non-finite pooled c0-c3 statistics.")
            metrics.update(
                {
                    "actor/c1_sketch/c0_tilde_hat": float(pooled_c1["c0_tilde_hat"]),
                    "actor/c1_sketch/c1_base_hat": float(pooled_c1["c1_base_hat"]),
                    "actor/c1_sketch/c1_unbiased_hat": float(pooled_corrected["c1_unbiased_hat"]),
                    "actor/c1_sketch/c2_unbiased_hat": float(pooled_corrected["c2_unbiased_hat"]),
                    "actor/c1_sketch/c3_unbiased_hat": float(pooled_corrected["c3_unbiased_hat"]),
                    "actor/c1_sketch/num_groups": pooled_count,
                    "actor/c1_sketch/effective_num_groups": pooled_count,
                    "actor/c1_sketch/weight_sum": pooled_count,
                    "actor/c1_sketch/weight_sq_sum": pooled_count,
                    "actor/c1_sketch/block_num_steps": 1.0,
                    "ghost_probe/c2_hat": pooled_c2,
                    "ghost_probe/c3_hat": pooled_c3,
                    "ghost_probe/c3_valid_group_ratio": pooled_c3_count / pooled_c2_count,
                    "joint_probe/reward_mean": sum(
                        float(current["joint_probe/reward_mean"])
                        * float(current["joint_probe/chunk_num_responses"])
                        for current in repeat_metrics
                    )
                    / float(total_probe_responses),
                    "joint_probe/streaming_pool": 1.0,
                    "joint_probe/pooled_num_groups": pooled_count,
                    "joint_probe/pooled_chunks": float(len(repeat_sufficient_stats)),
                    "joint_probe/pooled_sum_vec_sq": pooled_sum_vec_sq,
                    "joint_probe/pooled_sum_sq": pooled_sum_sq,
                    "joint_probe/pooled_c1_sufficient_stats_passed": 1.0,
                    "joint_probe/shared_sketch_seed_passed": 1.0,
                    "joint_probe/pooled_c2_sum_hat": pooled_c2_sum,
                    "joint_probe/pooled_c2_num_groups": pooled_c2_count,
                    "joint_probe/pooled_c3_sum_hat": pooled_c3_sum,
                    "joint_probe/pooled_c3_num_valid_groups": pooled_c3_count,
                }
            )
            metrics.update(pooled_full_geometry)
        dp_size = self._get_dp_size(self.actor_rollout_wg, "actor")
        metrics.update(
            {
                "joint_probe/enabled": 1.0,
                "joint_probe/fixed_independent_rollout": 1.0,
                "joint_probe/rounds_requested": float(settings.rounds),
                "joint_probe/rounds_completed": float(len(repeat_metrics)),
                "joint_probe/valid_rounds": float(valid_rounds),
                "joint_probe/groups_requested_per_round": float(settings.num_groups),
                "joint_probe/unique_groups": float(unique_groups),
                "joint_probe/unique_prompts": float(required_prompts),
                "joint_probe/dp_size": float(dp_size),
                "joint_probe/runtime_group_size": float(runtime_group_size),
                "joint_probe/estimation_group_size": float(probe_group_size),
                "joint_probe/rollout_repeats": float(settings.rounds),
                "joint_probe/responses_per_round": float(settings.num_groups * probe_group_size),
                "joint_probe/total_probe_responses": float(total_probe_responses),
                "joint_probe/data_seed": float(step_seed),
                "joint_probe/round_replacement": 0.0,
                "joint_probe/separate_backward": float(settings.backward_mode == "separate"),
                "joint_probe/streaming_pool": float(streaming_pool),
            }
        )
        if comparison_old_stats:
            # Diagnostic-only pooling uses the SAME established sufficient-stat
            # helpers; it never feeds the controller or changes normal pooling.
            expected_count = float(required_prompts)
            cumulative = [s for s in comparison_old_stats if s.get("streaming_cumulative", 0.0) == 1.0]
            if len(comparison_old_stats) == 1:
                old_c1_stats = comparison_old_stats[0]
            elif len(cumulative) == 1:
                old_c1_stats = cumulative[0]
            else:
                raise RuntimeError("paired old-path streaming must emit one final cumulative payload")
            for actual in (old_c1_stats["count"],
                           sum(s["c2_num_groups"] for s in comparison_old_stats),
                           sum(s["c3_num_valid_groups"] for s in comparison_old_stats)):
                if not math.isclose(float(actual), expected_count, rel_tol=0.0, abs_tol=1e-5):
                    raise RuntimeError(f"paired old-path pooled count mismatch: {actual}!={expected_count}")
            old_c1 = pooled_sketch_c1_from_sufficient_stats(
                sum_vec_sq=float(old_c1_stats["sum_vec_sq"]),
                sum_sq=float(old_c1_stats["sum_sq"]), count=expected_count,
                eps=float(probe_cfg.get("eps", 1e-12)),
            )
            old_c2 = sum(s["c2_sum_hat"] for s in comparison_old_stats) / expected_count
            old_c3 = sum(s["c3_sum_hat"] for s in comparison_old_stats) / expected_count
            old_corrected = apply_unbiased_c_correction(
                group_size=probe_group_size, c0_tilde_hat=old_c1["c0_tilde_hat"],
                c1_raw_hat=old_c1["c1_base_hat"], c2_hat=old_c2, c3_hat=old_c3,
            )
            old_pooled = {f"actor/c1_sketch/{k}": float(v) for k, v in {**old_c1, **old_corrected}.items()}
            old_pooled.update({"ghost_probe/c2_hat": old_c2, "ghost_probe/c3_hat": old_c3})
            for key, a in old_pooled.items():
                if key not in metrics:
                    continue
                b = float(metrics[key])
                scale = abs(a)
                if key.endswith("c1_unbiased_hat"):
                    scale = max(scale, abs(old_c1["c1_base_hat"]))
                if not math.isfinite(a) or not math.isfinite(b) or abs(a-b) > 0.02 * scale + 1e-6:
                    raise RuntimeError(f"paired pooled mismatch {key}: old={a}, new={b}")
            evidence = {
                "old": old_pooled, "new": {key: metrics[key] for key in old_pooled if key in metrics},
                "groups": required_prompts, "chunks": settings.rounds,
                "responses": total_probe_responses, "dp_size": dp_size,
                "old_compute_s": sum(m["comparison/wall_s"] for m in comparison_old_metrics),
                "new_compute_s": sum(m["comparison/wall_s"] for m in repeat_metrics),
                "peak_memory_gib": {
                    method: {key: max(m[key] for m in values)
                             for key in ("joint_probe/audit/peak_allocated_gib", "joint_probe/audit/peak_reserved_gib")}
                    for method, values in (("old", comparison_old_metrics), ("new", repeat_metrics))
                },
            }
            print("SINGLE_SCORE_STREAMING_PAIRED_EVIDENCE " + json.dumps(evidence, sort_keys=True), flush=True)
            metrics["comparison/streaming_paired_pass"] = 1.0
            print("SINGLE_SCORE_STREAMING_PAIRED_PASS", flush=True)
        if sampling_wr:
            from verl.trainer.ppo.allocation_update import finalize_pooled
            finalize_pooled(metrics, dict(self.config.trainer.probe_selection), repeat_metrics,
                float(runtime_group_size), int(self.global_steps), required_prompts, probe_group_size,
                os.path.join(str(online_m['artifact_dir']), f'probe_step{self.global_steps}.json'))
            metrics['regularization/prompt_sampling_with_replacement'] = 1.
            metrics['regularization/distinct_source_prompts'] = float(len(set(prompt_indices)))
        self._record_joint_probe_metrics(metrics)
        return DataProto.from_single_dict(data={}, meta_info={"metrics": metrics})

    def _probe_ghost_score(self, batch: DataProto, group_size: int) -> tuple[DataProto | None, list[dict[str, Any]] | None]:
        if self.use_legacy_worker_impl != "disable":
            return None, None
        if self._adaptive_g.enabled and not self._adaptive_g.uses_score_estimator:
            return None, None

        ghost_cfg = self.config.trainer.get("ghost_score", None)
        if ghost_cfg is None:
            return None, None

        probe_every = int(ghost_cfg.get("probe_every", 0))
        if probe_every <= 0:
            return None, None

        is_interval_probe = self.global_steps % probe_every == 0
        if not is_interval_probe:
            return None, None

        probe_cfg = OmegaConf.to_container(ghost_cfg, resolve=True)
        assert isinstance(probe_cfg, dict)
        joint_probe_settings = self._get_joint_probe_settings()
        if joint_probe_settings.enabled:
            return (
                self._probe_joint_score(
                    batch,
                    group_size=group_size,
                    probe_cfg=probe_cfg,
                    settings=joint_probe_settings,
                ),
                None,
            )

        probe_num_groups = max(int(probe_cfg.get("probe_num_groups", 1)), 1)
        probe_shard_size = max(int(probe_cfg.get("probe_group_size", group_size)), 1)
        probe_groups_per_micro_batch = max(int(probe_cfg.get("probe_groups_per_micro_batch", 1)), 1)
        probe_selection = str(probe_cfg.get("probe_group_selection", "shortest"))
        probe_batch, probe_groups = self._select_ghost_probe_batch(
            batch=batch,
            probe_num_groups=probe_num_groups,
            group_size=group_size,
            selection=probe_selection,
        )
        if not probe_groups:
            return None, None

        probe_cfg["collect_mode"] = "diag"
        probe_sample_micro_batch_size = max(probe_shard_size * probe_groups_per_micro_batch, 1)

        batch_td = self._build_actor_batch_td(
            probe_batch,
            mini_batch_size=len(probe_batch),
            group_size=group_size,
            epochs=1,
            seed=self.config.actor_rollout_ref.actor.data_loader_seed + self.global_steps,
            shuffle=False,
            ghost_cfg=probe_cfg,
            c1_sketch_cfg=None,
            probe_only=True,
            micro_batch_size_per_gpu=probe_sample_micro_batch_size,
            use_dynamic_bsz=False,
            force_group_size=1,
        )
        probe_output_raw = self.actor_rollout_wg.update_actor(batch_td)
        probe_metrics = tu.get(probe_output_raw, "metrics")
        probe_metrics = {
            f"ghost_probe/{key[len('ghost/') :]}": val for key, val in probe_metrics.items() if key.startswith("ghost/")
        }
        probe_tensors: dict[str, torch.Tensor] = {}
        ghost_diag_raw = tu.get(probe_output_raw, "ghost_diag_raw", default=None)
        if ghost_diag_raw is not None:
            probe_tensors["ghost_diag_raw"] = ghost_diag_raw.to(torch.float32)
        ghost_diag_sample_id = tu.get(probe_output_raw, "ghost_diag_sample_id", default=None)
        if ghost_diag_sample_id is not None:
            probe_tensors["ghost_diag_sample_id"] = ghost_diag_sample_id.to(torch.long)
        if not probe_metrics and not probe_tensors:
            return None, None
        if probe_tensors:
            probe_output = DataProto.from_tensordict(
                tu.get_tensordict(probe_tensors),
                meta_info={"metrics": probe_metrics},
            )
        else:
            probe_output = DataProto.from_single_dict(data={}, meta_info={"metrics": probe_metrics})
        return probe_output, probe_groups

    def _update_latest_c1_probe_stats(self, ghost_probe_metrics: dict[str, float], group_size: int) -> None:
        del group_size
        stats = dict(self._latest_c1_probe_stats_global)
        updated = False

        c2_hat = ghost_probe_metrics.get("ghost_probe/c2_hat")
        if c2_hat is not None and math.isfinite(float(c2_hat)):
            stats["c2_hat"] = float(c2_hat)
            updated = True

        c3_hat = ghost_probe_metrics.get("ghost_probe/c3_hat")
        if c3_hat is not None and math.isfinite(float(c3_hat)):
            stats["c3_hat"] = float(c3_hat)
            updated = True

        if updated:
            self._latest_c1_probe_stats_global = stats

    def _attach_derived_probe_metrics(self, ghost_probe_metrics: dict[str, float]) -> None:
        c2_sum_hat = ghost_probe_metrics.get("ghost_probe/c2_sum_hat")
        c2_num_groups = ghost_probe_metrics.get("ghost_probe/c2_num_groups")
        c2_num_groups_for_ratio: float | None = None
        if c2_sum_hat is not None and c2_num_groups is not None:
            c2_num_groups = float(c2_num_groups)
            c2_num_groups_for_ratio = c2_num_groups
            if c2_num_groups > 0:
                ghost_probe_metrics["ghost_probe/c2_hat"] = float(c2_sum_hat) / c2_num_groups
            else:
                ghost_probe_metrics["ghost_probe/c2_hat"] = float("nan")

        c3_sum_hat = ghost_probe_metrics.get("ghost_probe/c3_sum_hat")
        c3_num_valid_groups = ghost_probe_metrics.get("ghost_probe/c3_num_valid_groups")
        if c3_sum_hat is not None and c3_num_valid_groups is not None:
            c3_num_valid_groups = float(c3_num_valid_groups)
            if c3_num_valid_groups > 0:
                ghost_probe_metrics["ghost_probe/c3_hat"] = float(c3_sum_hat) / c3_num_valid_groups
            else:
                ghost_probe_metrics["ghost_probe/c3_hat"] = float("nan")

            group_count_for_ratio = c2_num_groups_for_ratio
            if group_count_for_ratio is None or group_count_for_ratio <= 0:
                probe_num_groups = ghost_probe_metrics.get("ghost_probe/probe_num_groups")
                if probe_num_groups is None:
                    probe_num_groups = self.config.trainer.get("ghost_score", {}).get("probe_num_groups", None)
                group_count_for_ratio = float(probe_num_groups) if probe_num_groups is not None else None
            if group_count_for_ratio is not None and group_count_for_ratio > 0:
                ghost_probe_metrics["ghost_probe/c3_valid_group_ratio"] = c3_num_valid_groups / group_count_for_ratio
        ghost_probe_metrics.pop("ghost_probe/c2_sum_hat", None)
        ghost_probe_metrics.pop("ghost_probe/c2_num_groups", None)
        ghost_probe_metrics.pop("ghost_probe/c3_sum_hat", None)
        ghost_probe_metrics.pop("ghost_probe/c3_num_valid_groups", None)
        ghost_probe_metrics.pop("ghost_probe/probe_num_groups", None)

    def _uses_block_history(self) -> bool:
        return self._adaptive_g.enabled and self._adaptive_g.uses_block_history and not self._adaptive_g.uses_fixed_schedule

    def _set_adaptive_g_epoch_context(
        self,
        *,
        step_index: int,
        total_steps: int,
        epoch_boundary: bool,
    ) -> None:
        self._adaptive_g_epoch_total_steps = max(int(total_steps), 1)
        self._adaptive_g_epoch_step_index = min(
            max(int(step_index), 0),
            self._adaptive_g_epoch_total_steps - 1,
        )
        self._adaptive_g_epoch_boundary = bool(epoch_boundary)

    def _get_block_history_context(self) -> dict[str, float | bool]:
        if not self._uses_block_history():
            return {
                "enabled": False,
                "step_weight": 1.0,
                "emit_block_metrics": False,
                "block_total_steps": 1.0,
                "block_step_index": 0.0,
            }
        if self._adaptive_g.uses_epoch_update:
            total_steps = max(int(self._adaptive_g_epoch_total_steps), 1)
            step_index = min(max(int(self._adaptive_g_epoch_step_index), 0), total_steps - 1)
            return {
                "enabled": True,
                "step_weight": self._adaptive_g.block_step_weight(
                    step_index=step_index,
                    total_steps=total_steps,
                ),
                # In epoch mode each dataloader epoch is one statistics block. We still gate the
                # actual G update by warmup inside maybe_update, but finalize/reset the block here.
                "emit_block_metrics": bool(self._adaptive_g_epoch_boundary),
                "block_total_steps": float(total_steps),
                "block_step_index": float(step_index),
            }
        return {
            "enabled": True,
            "step_weight": self._adaptive_g.current_block_step_weight(self.global_steps),
            "emit_block_metrics": self._adaptive_g.is_update_due(self.global_steps),
            "block_total_steps": float(self._adaptive_g.current_block_total_steps()),
            "block_step_index": float(self._adaptive_g.current_block_step_index(self.global_steps)),
        }

    def _reset_block_history_accumulators(self) -> None:
        self._ghost_probe_block_accumulator.reset()

    def _get_unbiased_ema_beta(self) -> float:
        adaptive_cfg = self.config.trainer.get("adaptive_g", None)
        if adaptive_cfg is not None and adaptive_cfg.get("ema_beta", None) is not None:
            ema_beta = float(adaptive_cfg.get("ema_beta", 0.9))
        else:
            ema_beta = 0.9
            c1_sketch_cfg = self.config.trainer.get("c1_sketch", None)
            if c1_sketch_cfg is not None:
                ema_beta = float(c1_sketch_cfg.get("ema_beta", 0.9))

        if not (0.0 <= ema_beta < 1.0):
            raise ValueError(f"adaptive_g ema_beta must be in [0, 1), got {ema_beta}")
        return ema_beta

    def _get_joint_probe_ema_beta(self) -> float:
        # Offline probe-only measurements never inherit a training history.
        if bool(self.config.trainer.get("joint_probe_only_run", False)):
            return 0.0
        ghost_cfg = self.config.trainer.get("ghost_score", {})
        beta = ghost_cfg.get("probe_ema_beta", None)
        beta = self._get_unbiased_ema_beta() if beta is None else float(beta)
        if not math.isfinite(beta) or not 0.0 <= beta < 1.0:
            raise ValueError(f"joint-probe EMA beta must be in [0,1), got {beta}")
        return beta

    def _save_joint_probe_state(self, checkpoint_folder: str) -> None:
        if not (self._adaptive_g.enabled and self._get_joint_probe_settings().enabled):
            return
        if bool(self.config.trainer.get("joint_probe_only_run", False)):
            return
        payload = {"version": 1, "checkpoint_step": self.global_steps,
                   "history": self._joint_probe_history.state_dict(),
                   "current_group_size": float(self._adaptive_g.current_group_size),
                   "last_update_step": self._adaptive_g.last_update_step,
                   "last_projected_group_size": self._adaptive_g.last_projected_group_size}
        if self.config.trainer.get('online_m', {}).get('enable', False):
            selection = {k:float(v) for k,v in self._latest_joint_probe_metrics.items() if k.startswith('regularization/')}
            if 'regularization/g_star_hat' not in selection:
                raise RuntimeError('Refusing to save online-m checkpoint without selection state')
            payload['online_m'] = dict(version=1, selection=selection, probe_selection=dict(self.config.trainer.get('probe_selection', {})))
        path = os.path.join(checkpoint_folder, "joint_probe_state.json")
        temporary = path + ".tmp"
        with open(temporary, "w") as handle:
            json.dump(payload, handle, allow_nan=False)
        os.replace(temporary, path)

    def _load_joint_probe_state(self, checkpoint_folder: str) -> None:
        if not (self._adaptive_g.enabled and self._get_joint_probe_settings().enabled):
            return
        if bool(self.config.trainer.get("joint_probe_only_run", False)):
            return
        path = os.path.join(checkpoint_folder, "joint_probe_state.json")
        if not os.path.isfile(path):
            print("Warning: old checkpoint has no joint_probe_state.json; joint history starts fresh.")
            return
        with open(path) as handle:
            payload = json.load(handle)
        if payload.get("version") != 1 or payload["checkpoint_step"] != self.global_steps:
            raise ValueError("Joint-probe controller checkpoint step/version mismatch")
        group_size = float(payload["current_group_size"])
        in_range = (
            self._adaptive_g.min_group_size <= group_size <= self._adaptive_g.max_group_size
            if self._adaptive_g.fractional
            else group_size in self._adaptive_g.valid_group_sizes
        )
        if not math.isfinite(group_size) or not in_range:
            raise ValueError("Checkpoint group size is outside the current controller range")
        self._joint_probe_history.load_state_dict(payload["history"], beta=self._get_joint_probe_ema_beta(),
                                                source_debiased=self._joint_probe_debias_coefficients_enabled())
        if self.config.trainer.get('online_m', {}).get('enable', False):
            saved = payload.get('online_m', {})
            if saved.get('version') != 1:
                raise ValueError('Missing online-m resume state')
            if saved.get('probe_selection') != dict(self.config.trainer.get('probe_selection', {})):
                raise ValueError('Pessimistic resume rule/quantile mismatch')
            selection = saved['selection']
            bounds = self.config.trainer.get('probe_selection', {})
            if not all(math.isfinite(float(v)) for v in selection.values()) or not float(bounds['lower']) <= selection['regularization/g_star_hat'] <= float(bounds['upper']):
                raise ValueError('Invalid online-m resume selection')
            self._latest_joint_probe_metrics.update(selection)
        self._adaptive_g.current_group_size = group_size
        self._adaptive_g.last_update_step = int(payload["last_update_step"])
        self._adaptive_g.last_projected_group_size = payload.get("last_projected_group_size")
        if self._adaptive_g.batch_sampler is not None:
            self._adaptive_g.batch_sampler.set_group_size(group_size)

    def _joint_probe_debias_coefficients_enabled(self) -> bool:
        ghost_cfg = self.config.trainer.get("ghost_score", None)
        if ghost_cfg is None:
            return True
        value = ghost_cfg.get("probe_debias_coefficients", True)
        if isinstance(value, bool):
            return value
        normalized = str(value).strip().lower()
        if normalized == "true":
            return True
        if normalized == "false":
            return False
        raise ValueError(
            "trainer.ghost_score.probe_debias_coefficients must be true or false, "
            f"got {value!r}."
        )



    def _get_adaptive_g_unbiased_metric_prefix(self) -> str | None:
        if not self._adaptive_g.enabled:
            return None
        if self._adaptive_g.uses_score_estimator:
            return "actor/c1_sketch"
        return None

    def _attach_unbiased_c_metrics(self, metrics: dict[str, float], group_size: int) -> None:
        if self._adaptive_g.enabled and not self._adaptive_g.uses_score_estimator:
            return
        if self._get_joint_probe_settings().enabled:
            # Joint-probe corrections are applied independently per round before mean/median
            # aggregation. Recomputing here would be wrong for median aggregation.
            return
        c1_base_hat = metrics.get("actor/c1_sketch/c1_base_hat")
        c0_tilde_hat = metrics.get("actor/c1_sketch/c0_tilde_hat")
        if self._uses_block_history():
            c2_hat = metrics.get("ghost_probe/c2_hat")
            c3_hat = metrics.get("ghost_probe/c3_hat")
        else:
            latest_probe_stats = self._latest_c1_probe_stats_global
            c2_hat = metrics.get("ghost_probe/c2_hat")
            if c2_hat is None or not math.isfinite(float(c2_hat)):
                c2_hat = latest_probe_stats.get("c2_hat")
            c3_hat = metrics.get("ghost_probe/c3_hat")
            if c3_hat is None or not math.isfinite(float(c3_hat)):
                c3_hat = latest_probe_stats.get("c3_hat")
        if c1_base_hat is None or c0_tilde_hat is None or c2_hat is None or c3_hat is None:
            return

        if group_size <= 2:
            return

        c0 = float(c0_tilde_hat)
        c1 = float(c1_base_hat)
        c2 = float(c2_hat)
        c3 = float(c3_hat)
        if not all(math.isfinite(value) for value in (c0, c1, c2, c3)):
            return

        corrected = apply_unbiased_c_correction(
            group_size=group_size,
            c0_tilde_hat=c0,
            c1_raw_hat=c1,
            c2_hat=c2,
            c3_hat=c3,
        )
        c1_unbiased_hat = corrected["c1_unbiased_hat"]
        c2_unbiased_hat = corrected["c2_unbiased_hat"]
        c3_unbiased_hat = corrected["c3_unbiased_hat"]

        metrics["actor/c1_sketch/c1_unbiased_hat"] = c1_unbiased_hat
        metrics["actor/c1_sketch/c2_unbiased_hat"] = c2_unbiased_hat
        metrics["actor/c1_sketch/c3_unbiased_hat"] = c3_unbiased_hat

        if self._uses_block_history():
            return

        ema_beta = self._get_unbiased_ema_beta()
        for key, value in (
            ("actor/c1_sketch/c1_unbiased_hat", c1_unbiased_hat),
            ("actor/c1_sketch/c2_unbiased_hat", c2_unbiased_hat),
            ("actor/c1_sketch/c3_unbiased_hat", c3_unbiased_hat),
        ):
            if math.isfinite(value):
                prev = self._unbiased_ema_state.get(key)
                ema_value = value if prev is None else ema_beta * prev + (1.0 - ema_beta) * value
                self._unbiased_ema_state[key] = ema_value
                metrics[f"{key}_ema"] = ema_value

    def _attach_adaptive_g_metrics(self, metrics: dict[str, float], group_size: int) -> None:
        if not self._adaptive_g.enabled:
            return
        if self._adaptive_g.uses_fixed_schedule:
            return

        metric_prefix = self._get_adaptive_g_unbiased_metric_prefix()
        if metric_prefix is None:
            return

        if self.config.trainer.get('online_m', {}).get('enable', False):
            if self.config.trainer.ghost_score.get('probe_steps', None) is not None and not self._is_joint_probe_step():
                return  # No stale target is re-applied on skipped probe steps.
            target = self._latest_joint_probe_metrics.get('regularization/g_star_hat')
            if target is not None:
                metrics['adaptive_g/g_star_hat'] = float(target)
            return
        if self._get_joint_probe_settings().enabled:
            history = self._joint_probe_history
            if not history.updates:
                if self._latest_joint_probe_metrics.get("joint_probe/snapshot_valid") == 0.0:
                    metrics["adaptive_g/g_star_hat"] = float(self._adaptive_g.negative_c1_fallback_group_size())
                return
            if not history.snapshot_valid:
                metrics["adaptive_g/g_star_hat"] = float(self._adaptive_g.negative_c1_fallback_group_size())
                return
            c1_metric, c3_metric = history.values["c1"], history.values["c3"]
            if c1_metric <= 0.0:
                metrics["adaptive_g/g_star_hat"] = float(self._adaptive_g.negative_c1_fallback_group_size())
                return
        elif self._uses_block_history():
            c1_metric = metrics.get(f"{metric_prefix}/c1_unbiased_hat")
            c3_metric = metrics.get(f"{metric_prefix}/c3_unbiased_hat")
        else:
            c1_metric = metrics.get(f"{metric_prefix}/c1_unbiased_hat_ema")
            if c1_metric is None:
                c1_metric = self._unbiased_ema_state.get(f"{metric_prefix}/c1_unbiased_hat")
            c3_metric = metrics.get(f"{metric_prefix}/c3_unbiased_hat_ema")
            if c3_metric is None:
                c3_metric = self._unbiased_ema_state.get(f"{metric_prefix}/c3_unbiased_hat")
        if c1_metric is None or c3_metric is None:
            return

        c1_unbiased_hat = float(c1_metric)
        c3_unbiased_hat = float(c3_metric)
        if not math.isfinite(c1_unbiased_hat) or not math.isfinite(c3_unbiased_hat):
            metrics["adaptive_g/g_star_hat"] = float("nan")
            return
        if c1_unbiased_hat < 0.0:
            metrics["adaptive_g/g_star_hat"] = float(self._adaptive_g.negative_c1_fallback_group_size())
            return
        if c1_unbiased_hat == 0.0 or c3_unbiased_hat < 0.0:
            metrics["adaptive_g/g_star_hat"] = float("nan")
            return

        metrics["adaptive_g/g_star_hat"] = 1.0 + math.sqrt(c3_unbiased_hat / c1_unbiased_hat)

    def _get_runtime_ppo_mini_batch_size(self, configured_prompt_mini_batch_size: int, batch: DataProto) -> int:
        # ppo_mini_batch_size counts prompts at the configured rollout.n.
        # Preserve the response count per optimizer mini-batch as G changes.
        reference_group_size = int(self.config.actor_rollout_ref.rollout.n)
        response_mini_batch_size = int(configured_prompt_mini_batch_size) * reference_group_size
        return min(response_mini_batch_size, len(batch))

    def _update_actor(self, batch: DataProto, group_size: int | None = None) -> DataProto:
        if group_size is None:
            group_size = self._get_runtime_group_size()
        rollout_config = self.config.actor_rollout_ref.rollout
        batch.meta_info["multi_turn"] = rollout_config.multi_turn.enable
        # TODO: Make "temperature" single source of truth from generation.
        batch.meta_info["temperature"] = rollout_config.temperature
        # update actor
        if self.use_legacy_worker_impl == "disable":
            ppo_mini_batch_size = self._get_runtime_ppo_mini_batch_size(
                configured_prompt_mini_batch_size=int(self.config.actor_rollout_ref.actor.ppo_mini_batch_size),
                batch=batch,
            )
            ppo_epochs = self.config.actor_rollout_ref.actor.ppo_epochs
            seed = self.config.actor_rollout_ref.actor.data_loader_seed
            shuffle = self.config.actor_rollout_ref.actor.shuffle
            c1_sketch_cfg = self.config.trainer.get("c1_sketch", None)
            c1_sketch_cfg_container = None
            if (
                c1_sketch_cfg is not None
                and bool(c1_sketch_cfg.get("enable", False))
                and (not self._adaptive_g.enabled or self._adaptive_g.uses_score_estimator)
                and not self._get_joint_probe_settings().enabled
            ):
                c1_sketch_cfg_container = OmegaConf.to_container(c1_sketch_cfg, resolve=True)
                assert isinstance(c1_sketch_cfg_container, dict)
            c1_sketch_history_step = None
            if c1_sketch_cfg_container is not None and self._uses_block_history():
                block_ctx = self._get_block_history_context()
                c1_sketch_history_step = {
                    "step_weight": float(block_ctx["step_weight"]),
                    "emit_block_metrics": bool(block_ctx["emit_block_metrics"]),
                }

            batch_td = self._build_actor_batch_td(
                batch,
                mini_batch_size=ppo_mini_batch_size,
                group_size=group_size,
                epochs=ppo_epochs,
                seed=seed,
                shuffle=shuffle,
                ghost_cfg=None,
                c1_sketch_cfg=c1_sketch_cfg_container,
                c1_sketch_history_step=c1_sketch_history_step,
            )
            actor_output_raw = self.actor_rollout_wg.update_actor(batch_td)
            actor_metrics = tu.get(actor_output_raw, "metrics")
            actor_metrics = rename_dict(actor_metrics, "actor/")
            actor_metrics["actor/ppo_mini_batch_size"] = float(ppo_mini_batch_size)
            actor_metrics["actor/ppo_num_minibatches"] = float(len(batch)) / float(ppo_mini_batch_size)
            # modify key name
            actor_metrics["perf/mfu/actor"] = actor_metrics.pop("actor/mfu")
            actor_tensors: dict[str, torch.Tensor] = {}
            c1_sketch_group_q_sq = tu.get(actor_output_raw, "c1_sketch_group_q_sq", default=None)
            if c1_sketch_group_q_sq is not None:
                actor_tensors["c1_sketch_group_q_sq"] = c1_sketch_group_q_sq.to(torch.float32)
            if actor_tensors:
                actor_output = DataProto.from_tensordict(
                    tu.get_tensordict(actor_tensors),
                    meta_info={"metrics": actor_metrics},
                )
            else:
                actor_output = DataProto.from_single_dict(data={}, meta_info={"metrics": actor_metrics})
        else:
            actor_output = self.actor_rollout_wg.update_actor(batch)

        return actor_output

    def _update_critic(self, batch: DataProto, group_size: int | None = None) -> DataProto:
        if group_size is None:
            group_size = self._get_runtime_group_size()
        if self.use_legacy_worker_impl == "disable":
            batch_td = batch.to_tensordict()
            # step 2: convert from padding to no-padding
            batch_td = left_right_2_no_padding(batch_td)
            ppo_mini_batch_size = self._get_runtime_ppo_mini_batch_size(
                configured_prompt_mini_batch_size=int(self.config.critic.ppo_mini_batch_size),
                batch=batch,
            )
            ppo_epochs = self.config.critic.ppo_epochs
            seed = self.config.critic.data_loader_seed
            shuffle = self.config.critic.shuffle
            tu.assign_non_tensor(
                batch_td,
                global_batch_size=ppo_mini_batch_size,
                mini_batch_size=ppo_mini_batch_size,
                epochs=ppo_epochs,
                seed=seed,
                dataloader_kwargs={"shuffle": shuffle},
            )

            output = self.critic_wg.train_mini_batch(batch_td)
            output = output.get()
            output = tu.get(output, "metrics")
            output = rename_dict(output, "critic/")
            # modify key name
            output["perf/mfu/critic"] = output.pop("critic/mfu")
            critic_output = DataProto.from_single_dict(data={}, meta_info={"metrics": output})
        else:
            critic_output = self.critic_wg.update_critic(batch)
        return critic_output

    def fit(self):
        """
        The training loop of PPO.
        The driver process only need to call the compute functions of the worker group through RPC
        to construct the PPO dataflow.
        The light-weight advantage computation is done on the driver process.
        """
        from omegaconf import OmegaConf

        from verl.utils.tracking import Tracking

        logger = Tracking(
            project_name=self.config.trainer.project_name,
            experiment_name=self.config.trainer.experiment_name,
            default_backend=self.config.trainer.logger,
            config=OmegaConf.to_container(self.config, resolve=True),
        )

        self.global_steps = 0

        # load checkpoint and update weights before doing anything
        self._load_checkpoint()
        self.checkpoint_manager.update_weights(self.global_steps)

        current_epoch = self.global_steps // len(self.train_dataloader)

        # perform validation before training
        # currently, we only support validation using the reward_function.
        if self.config.trainer.get("val_before_train", True):
            val_metrics = self._validate()
            assert val_metrics, f"{val_metrics=}"
            pprint(f"Initial validation metrics: {val_metrics}")
            logger.log(data=val_metrics, step=self.global_steps)
            if self.config.trainer.get("val_only", False):
                return

        if self.config.actor_rollout_ref.rollout.skip.get("enable", False):
            rollout_skip = RolloutSkip(self.config, self.async_rollout_manager)
            rollout_skip.wrap_generate_sequences()

        ghost_cfg = self.config.trainer.get("ghost_score", None)
        probe_at_step_zero = bool(ghost_cfg and ghost_cfg.get("probe_at_step_zero", False))
        if probe_at_step_zero and self.global_steps == 0:
            runtime_group_size = self._get_runtime_group_size()
            step_zero_timing_raw: dict[str, float] = {}
            fixed_probe_timing_raw: dict[str, float] = {}
            with marked_timer("fixed_joint_probe", step_zero_timing_raw, color="red"):
                step_zero_probe_output = self._run_fixed_independent_joint_probe(
                    runtime_group_size=runtime_group_size,
                    timing_raw=fixed_probe_timing_raw,
                )
            if step_zero_probe_output is None:
                raise RuntimeError("The configured step-zero fixed independent joint probe emitted no metrics.")
            step_zero_metrics = reduce_metrics(step_zero_probe_output.meta_info["metrics"])
            step_zero_metrics["timing_s/fixed_joint_probe"] = float(step_zero_timing_raw["fixed_joint_probe"])
            step_zero_metrics["joint_probe/step_zero"] = 1.0
            step_zero_metrics["adaptive_g/pre_probe_group_size"] = float(runtime_group_size)
            self._attach_unbiased_c_metrics(step_zero_metrics, group_size=runtime_group_size)
            self._attach_adaptive_g_metrics(step_zero_metrics, group_size=runtime_group_size)
            step_zero_metrics.update(
                self._adaptive_g.maybe_update(
                    global_step=0,
                    g_star_hat=step_zero_metrics.get("adaptive_g/g_star_hat"),
                    force=True,
                )
            )
            step_zero_metrics.update(self._adaptive_g.current_metrics())
            step_zero_metrics["training/global_step"] = 0.0
            logger.log(data=step_zero_metrics, step=0)
            pprint(
                "Step-zero fixed independent probe applied before the first optimizer step: "
                f"G={runtime_group_size} -> {self._get_runtime_group_size()}"
            )

        # add tqdm
        progress_bar = tqdm(total=self.total_training_steps, initial=self.global_steps, desc="Training Progress")

        # we start from step 1
        self.global_steps += 1
        last_val_metrics = None
        self.max_steps_duration = 0

        prev_step_profile = False
        curr_step_profile = (
            self.global_steps in self.config.global_profiler.steps
            if self.config.global_profiler.steps is not None
            else False
        )
        next_step_profile = False

        for epoch in range(current_epoch, self.config.trainer.total_epochs):
            steps_per_epoch = max(len(self.train_dataloader), 1)
            epoch_start_step = (self.global_steps - 1) % steps_per_epoch if epoch == current_epoch else 0
            epoch_step = epoch_start_step
            train_iter = iter(self.train_dataloader)
            while True:
                pre_step_adaptive_metrics: dict[str, float] = {}
                if self._adaptive_g.enabled:
                    pre_step_adaptive_metrics = self._adaptive_g.maybe_apply_fixed_schedule(self.global_steps)
                try:
                    batch_dict = next(train_iter)
                except StopIteration:
                    break
                if hasattr(self.actor_rollout_wg, "async_calls_finalize_fn_exec"):
                    self.actor_rollout_wg.async_calls_finalize_fn_exec(blocking=False)
                metrics = {}
                timing_raw = {}

                is_last_step = self.global_steps >= self.total_training_steps
                epoch_block_total_steps = max(steps_per_epoch - epoch_start_step, 1)
                epoch_block_step_index = max(epoch_step - epoch_start_step, 0)
                epoch_boundary = epoch_block_step_index >= epoch_block_total_steps - 1 or is_last_step
                self._set_adaptive_g_epoch_context(
                    step_index=epoch_block_step_index,
                    total_steps=epoch_block_total_steps,
                    epoch_boundary=epoch_boundary,
                )

                with marked_timer("start_profile", timing_raw):
                    self._start_profiling(
                        not prev_step_profile and curr_step_profile
                        if self.config.global_profiler.profile_continuous_steps
                        else curr_step_profile
                    )
                current_group_size = self._get_runtime_group_size()
                filter_groups_enabled = self._filter_groups_enabled()
                if self._adaptive_g.enabled:
                    metrics.update(pre_step_adaptive_metrics)
                    metrics.update(self._adaptive_g.current_metrics())
                    if self._uses_block_history():
                        block_ctx = self._get_block_history_context()
                        metrics["adaptive_g/block_step_weight"] = float(block_ctx["step_weight"])
                        metrics["adaptive_g/block_total_steps"] = float(block_ctx["block_total_steps"])
                        metrics["adaptive_g/block_step_index"] = float(block_ctx["block_step_index"])

                with marked_timer("step", timing_raw):
                    fixed_joint_probe_output = None
                    if self._get_fixed_joint_probe_group_size() > 0 and self._is_joint_probe_step():
                        fixed_probe_timing_raw: dict[str, float] = {}
                        with marked_timer("fixed_joint_probe", timing_raw, color="red"):
                            fixed_joint_probe_output = self._run_fixed_independent_joint_probe(
                                runtime_group_size=current_group_size,
                                timing_raw=fixed_probe_timing_raw,
                            )
                    prompt_batch: DataProto = DataProto.from_single_dict(batch_dict)
                    if filter_groups_enabled:
                        (
                            batch,
                            reward_extra_infos_dict,
                            dapo_metrics,
                            train_iter,
                        ) = self._collect_dapo_dynamic_sampling_batch(
                            first_prompt_batch=prompt_batch,
                            train_iter=train_iter,
                            train_iter_factory=lambda: iter(self.train_dataloader),
                            group_size=current_group_size,
                            target_prompt_batch_size=self._get_runtime_train_prompt_batch_size(),
                            timing_raw=timing_raw,
                            curr_step_profile=curr_step_profile,
                        )
                        metrics.update(dapo_metrics)
                    else:
                        current_prompt_batch_size = int(prompt_batch.batch.batch_size[0])
                        if self._adaptive_g.enabled:
                            expected_prompt_batch_size = self._adaptive_g.current_prompt_batch_size
                            if current_prompt_batch_size != expected_prompt_batch_size:
                                raise ValueError(
                                    "Adaptive G prompt batch mismatch: dataloader yielded "
                                    f"{current_prompt_batch_size} prompts but controller expects "
                                    f"{expected_prompt_batch_size} for group_size={current_group_size}."
                                )
                        batch, reward_extra_infos_dict = self._generate_and_score_prompt_batch(
                            prompt_batch,
                            group_size=current_group_size,
                            timing_raw=timing_raw,
                            curr_step_profile=curr_step_profile,
                            group_size_counts=self._get_runtime_group_size_counts(current_prompt_batch_size),
                        )

                    if self._should_compute_teacher_colocate(batch):
                        with marked_timer("teacher", timing_raw, color="cyan"):
                            batch_teacher = self._compute_teacher_colocate(batch)
                            batch = batch.union(batch_teacher)

                    if "response_mask" not in batch.batch.keys():
                        batch.batch["response_mask"] = compute_response_mask(batch)
                    # Balance the number of valid tokens across DP ranks.
                    # NOTE: This usually changes the order of data in the `batch`,
                    # which won't affect the advantage calculation (since it's based on uid),
                    # but might affect the loss calculation (due to the change of mini-batching).
                    if self.config.trainer.balance_batch:
                        self._balance_batch(batch, metrics=metrics)

                    self._attach_training_batch_meta(batch)
                    reward_tensor, reward_extra_infos_dict = extract_reward(batch)

                    # Operating Mode Selection:
                    # - Bypass mode: Sets old_log_probs = rollout_log_probs (2 policies: π_rollout, π_θ)
                    # - Decoupled mode: Recomputes old_log_probs as proximal anchor (3 policies: π_rollout, π_old, π_θ)
                    #   Note: π_old computed once per data batch, serves as stable reference during mini-batch updates
                    rollout_corr_config = self.config.algorithm.get("rollout_correction", None)
                    bypass_recomputing_logprobs = rollout_corr_config and rollout_corr_config.get("bypass_mode", False)
                    if bypass_recomputing_logprobs:  # Use `rollout_log_probs`
                        from verl.trainer.ppo.rollout_corr_helper import apply_bypass_mode

                        apply_bypass_mode(
                            batch=batch,
                            rollout_corr_config=rollout_corr_config,
                            policy_loss_config=self.config.actor_rollout_ref.actor.policy_loss,
                        )
                    else:  # Recompute old_log_probs
                        with marked_timer("old_log_prob", timing_raw, color="blue"):
                            old_log_prob, old_log_prob_mfu = self._compute_old_log_prob(batch)
                            entropys = old_log_prob.batch["entropys"]
                            response_masks = batch.batch["response_mask"]
                            actor_config = self.config.actor_rollout_ref.actor
                            entropy_agg = agg_loss(
                                loss_mat=entropys,
                                loss_mask=response_masks,
                                loss_agg_mode=actor_config.loss_agg_mode,
                                loss_scale_factor=actor_config.loss_scale_factor,
                            )
                            old_log_prob_metrics = {
                                "actor/entropy": entropy_agg.detach().item(),
                                "perf/mfu/actor_infer": old_log_prob_mfu,
                            }
                            metrics.update(old_log_prob_metrics)
                            old_log_prob.batch.pop("entropys")
                            if "routed_experts" in batch.batch and "routed_experts" in old_log_prob.batch:
                                raise ValueError(
                                    "Detected conflicting router replay configuration: "
                                    "router_replay.mode='R2' and enable_rollout_routing_replay=True "
                                    "cannot be enabled simultaneously. "
                                    "The enable_rollout_routing_replay option is only used in R3 mode; "
                                    "it should not be set when using R2 mode."
                                )
                            batch = batch.union(old_log_prob)
                            if "rollout_log_probs" in batch.batch.keys():
                                # TODO: we may want to add diff of probs too.
                                from verl.utils.debug.metrics import calculate_debug_metrics

                                metrics.update(calculate_debug_metrics(batch))

                    assert "old_log_probs" in batch.batch, f'"old_log_prob" not in {batch.batch.keys()=}'

                    if self.use_reference_policy:
                        # compute reference log_prob
                        with marked_timer(str(Role.RefPolicy), timing_raw, color="olive"):
                            ref_log_prob = self._compute_ref_log_prob(batch)
                            batch = batch.union(ref_log_prob)

                    # compute values
                    if self.use_critic:
                        with marked_timer("values", timing_raw, color="cyan"):
                            values = self._compute_values(batch)
                            batch = batch.union(values)

                    with marked_timer("adv", timing_raw, color="brown"):
                        # we combine with rule-based rm
                        reward_extra_infos_dict: dict[str, list]
                        batch.batch["token_level_scores"] = reward_tensor

                        if reward_extra_infos_dict:
                            batch.non_tensor_batch.update({k: np.array(v) for k, v in reward_extra_infos_dict.items()})

                        # compute rewards. apply_kl_penalty if available
                        if self.config.algorithm.use_kl_in_reward:
                            batch, kl_metrics = apply_kl_penalty(
                                batch, kl_ctrl=self.kl_ctrl_in_reward, kl_penalty=self.config.algorithm.kl_penalty
                            )
                            metrics.update(kl_metrics)
                        else:
                            batch.batch["token_level_rewards"] = batch.batch["token_level_scores"]

                        # Compute rollout correction: IS weights, rejection sampling, and metrics
                        # Only runs in decoupled mode (computes once per batch using stable π_old)
                        # In bypass mode, this is skipped - actor computes metrics from evolving π_θ vs π_rollout
                        if (
                            rollout_corr_config is not None
                            and "rollout_log_probs" in batch.batch
                            and not bypass_recomputing_logprobs  # Only in decoupled mode
                        ):
                            from verl.trainer.ppo.rollout_corr_helper import compute_rollout_correction_and_add_to_batch

                            # Compute IS weights, apply rejection sampling, compute metrics
                            batch, is_metrics = compute_rollout_correction_and_add_to_batch(batch, rollout_corr_config)
                            # IS and off-policy metrics already have rollout_corr/ prefix
                            metrics.update(is_metrics)

                        # compute advantages, executed on the driver process
                        norm_adv_by_std_in_grpo = self.config.algorithm.get(
                            "norm_adv_by_std_in_grpo", True
                        )  # GRPO adv normalization factor

                        batch = compute_advantage(
                            batch,
                            adv_estimator=self.config.algorithm.adv_estimator,
                            gamma=self.config.algorithm.gamma,
                            lam=self.config.algorithm.lam,
                            num_repeat=current_group_size,
                            norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
                            config=self.config.algorithm,
                        )

                    joint_probe_only_run = bool(self.config.trainer.get("joint_probe_only_run", False))
                    joint_probe_enabled = self._get_joint_probe_settings().enabled
                    if joint_probe_only_run and not joint_probe_enabled:
                        raise ValueError(
                            "trainer.joint_probe_only_run=true requires "
                            "trainer.ghost_score.estimator_mode=joint_probe."
                        )

                    # update critic
                    if self.use_critic and not joint_probe_only_run:
                        with marked_timer("update_critic", timing_raw, color="pink"):
                            critic_output = self._update_critic(batch, group_size=current_group_size)
                        critic_output_metrics = reduce_metrics(critic_output.meta_info["metrics"])
                        metrics.update(critic_output_metrics)

                    # implement critic warmup
                    if not joint_probe_only_run and self.config.trainer.critic_warmup > self.global_steps:
                        # Still in critic warmup, only update weights to wake up rollout replicas.
                        self.checkpoint_manager.update_weights(self.global_steps)
                    else:
                        with marked_timer("ghost_probe", timing_raw, color="red"):
                            if self._get_fixed_joint_probe_group_size() > 0:
                                ghost_probe_output = fixed_joint_probe_output
                                ghost_probe_groups = None
                            else:
                                ghost_probe_output, ghost_probe_groups = self._probe_ghost_score(
                                    batch, group_size=current_group_size
                                )
                        if joint_probe_only_run and ghost_probe_output is None:
                            raise RuntimeError(
                                "joint-probe-only run reached a step where no joint probe was emitted; "
                                "set trainer.ghost_score.probe_every so the first resumed step is a probe event."
                            )

                        if not joint_probe_only_run:
                            # update actor
                            with marked_timer("update_actor", timing_raw, color="red"):
                                actor_output = self._update_actor(batch, group_size=current_group_size)

                        # Check if the ESI (Elastic Server Instance)/training plan is close to expiration.
                        esi_close_to_expiration = should_save_ckpt_esi(
                            max_steps_duration=self.max_steps_duration,
                            redundant_time=self.config.trainer.esi_redundant_time,
                        )
                        # Check if the conditions for saving a checkpoint are met.
                        # The conditions include a mandatory condition (1) and
                        # one of the following optional conditions (2/3/4):
                        # 1. The save frequency is set to a positive value.
                        # 2. It's the last training step.
                        # 3. The current step number is a multiple of the save frequency.
                        # 4. The ESI(Elastic Server Instance)/training plan is close to expiration.
                        if not joint_probe_only_run and self.config.trainer.save_freq > 0 and (
                            is_last_step
                            or self.global_steps % self.config.trainer.save_freq == 0
                            or esi_close_to_expiration
                        ):
                            if esi_close_to_expiration:
                                print("Force saving checkpoint: ESI instance expiration approaching.")
                            with marked_timer("save_checkpoint", timing_raw, color="green"):
                                self._save_checkpoint()

                        # update weights from trainer to rollout
                        if not joint_probe_only_run:
                            with marked_timer("update_weights", timing_raw, color="red"):
                                self.checkpoint_manager.update_weights(self.global_steps)

                        if not joint_probe_only_run:
                            actor_output_metrics = reduce_metrics(actor_output.meta_info["metrics"])
                            metrics.update(actor_output_metrics)
                        block_ctx = self._get_block_history_context()
                        if ghost_probe_output is not None:
                            ghost_probe_metrics_raw = reduce_metrics(ghost_probe_output.meta_info["metrics"])
                            if joint_probe_enabled:
                                metrics.update(ghost_probe_metrics_raw)
                            else:
                                ghost_probe_metrics_raw.update(
                                    self._compute_diag_probe_metrics(
                                        probe_output=ghost_probe_output,
                                        probe_groups=ghost_probe_groups or [],
                                        actor_output=actor_output,
                                        batch=batch,
                                        group_size=current_group_size,
                                    )
                                )
                                if self._uses_block_history() and self._adaptive_g.uses_score_estimator:
                                    self._ghost_probe_block_accumulator.add(
                                        ghost_probe_metrics=ghost_probe_metrics_raw,
                                        step_weight=float(block_ctx["step_weight"]),
                                        group_size=current_group_size,
                                    )
                                ghost_probe_metrics = dict(ghost_probe_metrics_raw)
                                self._attach_derived_probe_metrics(ghost_probe_metrics)
                                metrics.update(ghost_probe_metrics)
                                if not self._uses_block_history():
                                    self._update_latest_c1_probe_stats(
                                        ghost_probe_metrics,
                                        group_size=current_group_size,
                                    )
                        if (
                            not joint_probe_enabled
                            and self._uses_block_history()
                            and self._adaptive_g.uses_score_estimator
                            and bool(block_ctx["emit_block_metrics"])
                        ):
                            if self._ghost_probe_block_accumulator.has_data():
                                metrics.update(self._ghost_probe_block_accumulator.finalize())
                            self._ghost_probe_block_accumulator.reset()
                        self._attach_unbiased_c_metrics(metrics, group_size=current_group_size)
                        self._attach_adaptive_g_metrics(metrics, group_size=current_group_size)
                        if self._adaptive_g.enabled:
                            metrics.update(
                                self._adaptive_g.maybe_update(
                                    global_step=self.global_steps,
                                    g_star_hat=metrics.get("adaptive_g/g_star_hat"),
                                    epoch_boundary=epoch_boundary,
                                )
                            )
                            # A model checkpoint is saved before this controller
                            # update. Refresh only its tiny history sidecar so
                            # resume uses the allocation selected for the next step.
                            if joint_probe_enabled and not joint_probe_only_run:
                                checkpoint_folder = os.path.join(
                                    self.config.trainer.default_local_dir, f"global_step_{self.global_steps}"
                                )
                                if os.path.isfile(os.path.join(checkpoint_folder, "joint_probe_state.json")):
                                    self._save_joint_probe_state(checkpoint_folder)

                    # Log rollout generations if enabled
                    rollout_data_dir = self.config.trainer.get("rollout_data_dir", None)
                    if rollout_data_dir:
                        self._log_rollout_data(batch, reward_extra_infos_dict, timing_raw, rollout_data_dir)

                # validate
                if self.config.trainer.test_freq > 0 and (
                    is_last_step or self.global_steps % self.config.trainer.test_freq == 0
                ):
                    with marked_timer("testing", timing_raw, color="green"):
                        val_metrics: dict = self._validate()
                        if is_last_step:
                            last_val_metrics = val_metrics
                    metrics.update(val_metrics)

                with marked_timer("stop_profile", timing_raw):
                    next_step_profile = (
                        self.global_steps + 1 in self.config.global_profiler.steps
                        if self.config.global_profiler.steps is not None
                        else False
                    )
                    self._stop_profiling(
                        curr_step_profile and not next_step_profile
                        if self.config.global_profiler.profile_continuous_steps
                        else curr_step_profile
                    )
                    prev_step_profile = curr_step_profile
                    curr_step_profile = next_step_profile

                steps_duration = timing_raw["step"]
                self.max_steps_duration = max(self.max_steps_duration, steps_duration)

                # training metrics
                metrics.update(
                    {
                        "training/global_step": self.global_steps,
                        "training/epoch": epoch,
                    }
                )
                # collect metrics
                metrics.update(compute_data_metrics(batch=batch, use_critic=self.use_critic))
                # GDPO per-component reward metrics
                gdpo_reward_keys = self.config.algorithm.get("gdpo_reward_keys", None)
                if gdpo_reward_keys and self.config.algorithm.adv_estimator in ("gdpo", AdvantageEstimator.GDPO):
                    for key in gdpo_reward_keys:
                        if key in batch.non_tensor_batch:
                            vals = np.asarray(batch.non_tensor_batch[key], dtype=np.float32)
                            metrics[f"gdpo/{key}/mean"] = float(np.mean(vals))
                            metrics[f"gdpo/{key}/std"] = float(np.std(vals))
                            metrics[f"gdpo/{key}/max"] = float(np.max(vals))
                            metrics[f"gdpo/{key}/min"] = float(np.min(vals))
                metrics.update(compute_timing_metrics(batch=batch, timing_raw=timing_raw))
                # TODO: implement actual tflpo and theoretical tflpo
                n_gpus = self.resource_pool_manager.get_n_gpus()
                metrics.update(compute_throughout_metrics(batch=batch, timing_raw=timing_raw, n_gpus=n_gpus))
                # compute variance proxy metrics
                gradient_norm = metrics.get("actor/grad_norm", None)
                metrics.update(compute_variance_proxy_metrics(batch=batch, gradient_norm=gradient_norm))
                # Note: mismatch metrics (KL, PPL, etc.) are collected at line 1179 after advantage computation

                # this is experimental and may be changed/removed in the future in favor of a general-purpose one
                if isinstance(self.train_dataloader.sampler, AbstractCurriculumSampler):
                    self.train_dataloader.sampler.update(batch=batch)

                # TODO: make a canonical logger that supports various backend
                logger.log(data=metrics, step=self.global_steps)

                progress_bar.update(1)
                self.global_steps += 1
                epoch_step += 1

                if (
                    hasattr(self.config.actor_rollout_ref.actor, "profiler")
                    and self.config.actor_rollout_ref.actor.profiler.tool == "torch_memory"
                ):
                    self.actor_rollout_wg.dump_memory_snapshot(
                        tag=f"post_update_step{self.global_steps}", sub_dir=f"step{self.global_steps}"
                    )

                if joint_probe_only_run or is_last_step:
                    if hasattr(self.actor_rollout_wg, "async_calls_finalize_fn_exec"):
                        self.actor_rollout_wg.async_calls_finalize_fn_exec(blocking=True)
                    pprint(f"Final validation metrics: {last_val_metrics}")
                    progress_bar.close()
                    return

                # this is experimental and may be changed/removed in the future
                # in favor of a general-purpose data buffer pool
                if hasattr(self.train_dataset, "on_batch_end"):
                    # The dataset may be changed after each training batch
                    self.train_dataset.on_batch_end(batch=batch)
