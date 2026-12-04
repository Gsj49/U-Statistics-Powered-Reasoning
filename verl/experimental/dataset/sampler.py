# Copyright 2025 Amazon.com Inc and/or its affiliates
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
from abc import abstractmethod
from collections.abc import Iterator, Sized

from omegaconf import DictConfig
from torch.utils.data import Sampler

from verl import DataProto
from verl.utils.group_allocation import effective_group_size, fractional_prompt_batch_size, group_size_counts


class AbstractSampler(Sampler[int]):
    """Abstract interface for custom samplers."""

    @abstractmethod
    def __init__(
        self,
        data_source: Sized,
        data_config: DictConfig,
    ):
        pass


class AbstractCurriculumSampler(AbstractSampler):
    """Experimental interface for curriculum learning samplers."""

    @abstractmethod
    def update(self, batch: DataProto) -> None:
        pass


class AdaptiveGroupSizeBatchSampler(Sampler[list[int]]):
    """Keep a fixed response budget while varying prompt batch size with runtime group size."""

    def __init__(
        self,
        base_sampler: Sampler[int],
        response_budget: int,
        initial_group_size: "int | float",
        fractional: bool = False,
        min_group_size: int = 2,
        dp_size: int = 1,
    ):
        self.base_sampler = base_sampler
        self.response_budget = int(response_budget)
        if self.response_budget <= 0:
            raise ValueError(f"response_budget must be positive, got {self.response_budget}.")
        self.fractional = bool(fractional)
        self.min_group_size = max(2, int(min_group_size))
        self.dp_size = max(1, int(dp_size))

        self._current_group_size: int | float = 1
        self._current_prompt_batch_size = self.response_budget
        self._resume_batches_to_skip = 0
        self._yielded_batches = 0
        self.set_group_size(initial_group_size)

    def set_group_size(self, group_size: "int | float") -> None:
        if self.fractional:
            prompt_batch_size = fractional_prompt_batch_size(
                self.response_budget,
                float(group_size),
                min_group_size=self.min_group_size,
                dp_size=self.dp_size,
            )
            self._current_prompt_batch_size = prompt_batch_size
            self._current_group_size = effective_group_size(self.response_budget, prompt_batch_size)
            return
        group_size = int(group_size)
        if group_size <= 0:
            raise ValueError(f"group_size must be positive, got {group_size}.")
        if self.response_budget % group_size != 0:
            raise ValueError(
                f"response_budget ({self.response_budget}) must be divisible by group_size ({group_size})."
            )
        self._current_group_size = group_size
        self._current_prompt_batch_size = self.response_budget // group_size

    @property
    def current_group_size(self) -> "int | float":
        return self._current_group_size

    @property
    def current_prompt_batch_size(self) -> int:
        return self._current_prompt_batch_size

    def current_group_size_counts(self) -> list[int]:
        """Per-prompt response counts for the current batch (floor/ceil mix in fractional mode)."""
        return group_size_counts(self.response_budget, self._current_prompt_batch_size)

    def __iter__(self) -> Iterator[list[int]]:
        batch: list[int] = []
        yielded_batches = 0
        resume_batches_to_skip = self._resume_batches_to_skip

        for sample_idx in self.base_sampler:
            batch.append(sample_idx)
            if len(batch) < self.current_prompt_batch_size:
                continue

            if yielded_batches < resume_batches_to_skip:
                yielded_batches += 1
                batch = []
                continue

            yield list(batch)
            yielded_batches += 1
            self._yielded_batches = yielded_batches
            batch = []

        self._resume_batches_to_skip = 0
        self._yielded_batches = 0

    def __len__(self) -> int:
        return len(self.base_sampler) // self.current_prompt_batch_size

    def state_dict(self) -> dict[str, "int | float"]:
        return {
            "current_group_size": self._current_group_size,
            "yielded_batches": self._yielded_batches,
        }

    def load_state_dict(self, state_dict: dict[str, int]) -> None:
        self.set_group_size(state_dict["current_group_size"])
        self._resume_batches_to_skip = int(state_dict.get("yielded_batches", 0))
