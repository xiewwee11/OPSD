# Copyright 2026 Bytedance Ltd. and/or its affiliates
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

from __future__ import annotations

import random
from collections import defaultdict
from typing import Any, Iterator

import torch
from torch.utils.data import Sampler


BRIDGE_STRATEGY = "bridge"
SOFTMAX_WITHOUT_REPLACEMENT_STRATEGY = "softmax_without_replacement"
SUPPORTED_STRATEGIES = {BRIDGE_STRATEGY, SOFTMAX_WITHOUT_REPLACEMENT_STRATEGY}


def build_softmax_order(scores: list[float], temperature: float, seed: int) -> list[int]:
    """Sample a reproducible softmax-weighted permutation with the Gumbel-top-k trick."""
    if temperature <= 0:
        raise ValueError(f"temperature must be positive, got {temperature}.")
    if not scores:
        return []

    score_tensor = torch.tensor(scores, dtype=torch.float64)
    if not torch.isfinite(score_tensor).all():
        raise ValueError("Every curriculum score must be finite.")

    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    uniform = torch.rand(len(scores), generator=generator, dtype=torch.float64)
    uniform.clamp_min_(torch.finfo(uniform.dtype).tiny)
    gumbel_noise = -torch.log(-torch.log(uniform))

    # Sorting score / temperature + Gumbel noise is exactly a sequential
    # softmax draw without replacement (a Plackett-Luce permutation).
    ranking_scores = score_tensor / temperature + gumbel_noise
    return torch.argsort(ranking_scores, descending=True).tolist()


def build_bridge_order(sorted_indices: list[int], batch_size: int, bridge_size: int) -> list[int]:
    """Mix adjacent difficulty strata without repeating samples."""
    if batch_size <= 2 * bridge_size or bridge_size <= 0:
        raise ValueError("bridge_size must be positive and smaller than half of batch_size.")
    if len(sorted_indices) % batch_size != 0:
        raise ValueError(f"Dataset size {len(sorted_indices)} must be divisible by batch_size {batch_size}.")

    strata = [sorted_indices[i : i + batch_size] for i in range(0, len(sorted_indices), batch_size)]
    if len(strata) < 2:
        return sorted_indices

    batches = [strata[0][:-bridge_size] + strata[1][:bridge_size]]
    for index in range(1, len(strata) - 1):
        batches.append(
            strata[index - 1][-bridge_size:]
            + strata[index][bridge_size:-bridge_size]
            + strata[index + 1][:bridge_size]
        )
    batches.append(strata[-2][-bridge_size:] + strata[-1][bridge_size:])
    return [sample_index for batch in batches for sample_index in batch]


class BridgeCurriculumSampler(Sampler[int]):
    """Build each epoch with either bridge batches or softmax-weighted sampling."""

    def __init__(self, dataset: Any, config: Any) -> None:
        self.dataset = dataset
        self.batch_size = int(config.get("batch_size", 30))
        self.bridge_size = int(config.get("bridge_size", 6))
        self.ema_alpha = float(config.get("ema_alpha", 0.2))
        self.seed = int(config.get("seed", 42))
        self.strategy = str(config.get("strategy", BRIDGE_STRATEGY))
        self.temperature = float(config.get("temperature", 1.0))
        if self.batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {self.batch_size}.")
        if not 0 <= self.ema_alpha <= 1:
            raise ValueError(f"ema_alpha must be in [0, 1], got {self.ema_alpha}.")
        if self.strategy not in SUPPORTED_STRATEGIES:
            raise ValueError(
                f"Unknown curriculum strategy {self.strategy!r}; expected one of {sorted(SUPPORTED_STRATEGIES)}."
            )
        if self.temperature <= 0:
            raise ValueError(f"temperature must be positive, got {self.temperature}.")

        self.sample_keys = [str(info["index"]) for info in dataset.dataframe["extra_info"]]
        if len(self.sample_keys) != len(set(self.sample_keys)):
            raise ValueError("Bridge curriculum requires unique extra_info.index values.")

        if "correct_count" not in dataset.dataframe.column_names:
            raise KeyError("Bridge curriculum requires a `correct_count` column in the training dataset.")
        correct_counts = list(dataset.dataframe["correct_count"])
        if len(correct_counts) != len(self.sample_keys):
            raise ValueError("The correct_count column length does not match the training dataset.")
        if any(type(count) is not int or not 0 <= count <= 8 for count in correct_counts):
            raise ValueError("Every correct_count must be an integer in [0, 8].")

        self.scores = {key: (count + 1) / 10 for key, count in zip(self.sample_keys, correct_counts, strict=True)}
        shuffled_indices = list(range(len(dataset)))
        random.Random(self.seed).shuffle(shuffled_indices)
        self.tie_rank = {sample_index: rank for rank, sample_index in enumerate(shuffled_indices)}
        self.progress: dict[str, list[float]] = defaultdict(list)
        self.epoch = 0
        self.order = self._build_order()

    def _build_order(self) -> list[int]:
        if len(self.dataset) < self.batch_size:
            raise ValueError(
                f"Dataset size {len(self.dataset)} must contain at least one complete batch of "
                f"size {self.batch_size}."
            )

        if self.strategy == SOFTMAX_WITHOUT_REPLACEMENT_STRATEGY:
            scores = [self.scores[self.sample_keys[index]] for index in range(len(self.dataset))]
            return build_softmax_order(scores, self.temperature, self.seed + self.epoch)

        return self._build_bridge_order()

    def _build_bridge_order(self) -> list[int]:
        sorted_indices = sorted(
            range(len(self.dataset)),
            key=lambda index: (-self.scores[self.sample_keys[index]], self.tie_rank[index]),
        )
        remainder = len(sorted_indices) % self.batch_size
        if remainder == 0:
            return build_bridge_order(sorted_indices, self.batch_size, self.bridge_size)

        full_batch_size = len(sorted_indices) - remainder
        # Randomly choose the final full batch from the last batch plus the
        # remainder. Keep the chosen samples in difficulty order, and append
        # the deferred samples so DataLoader(drop_last=True) skips only them.
        tail_start = full_batch_size - self.batch_size
        prefix = sorted_indices[:tail_start]
        tail_pool = sorted_indices[tail_start:]
        shuffled_tail = list(tail_pool)
        random.Random(self.seed + self.epoch).shuffle(shuffled_tail)
        selected_tail = set(shuffled_tail[: self.batch_size])
        active_tail = [index for index in tail_pool if index in selected_tail]
        deferred_tail = [index for index in tail_pool if index not in selected_tail]

        active_indices = prefix + active_tail
        return build_bridge_order(active_indices, self.batch_size, self.bridge_size) + deferred_tail

    def record_progress(self, sample_keys: Any, selections: Any) -> None:
        if selections is None:
            return
        for sample_key, selection in zip(sample_keys, selections, strict=True):
            if not isinstance(selection, dict) or selection.get("fallback", True):
                continue
            value = selection.get("reasoning_progress")
            if isinstance(value, int | float) and 0 <= value <= 1:
                self.progress[str(sample_key)].append(float(value))

    def advance_epoch(self) -> None:
        for key, values in self.progress.items():
            if key not in self.scores or not values:
                continue
            reasoning_progress = sum(values) / len(values)
            self.scores[key] = (1 - self.ema_alpha) * self.scores[key] + self.ema_alpha * reasoning_progress
        self.progress.clear()
        self.epoch += 1
        self.order = self._build_order()

    def __iter__(self) -> Iterator[int]:
        return iter(self.order)

    def __len__(self) -> int:
        return len(self.order)

    def state_dict(self) -> dict[str, Any]:
        return {"epoch": self.epoch, "scores": self.scores, "order": self.order}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        self.epoch = int(state_dict["epoch"])
        self.scores = {str(key): float(value) for key, value in state_dict["scores"].items()}
        self.order = [int(index) for index in state_dict["order"]]
        self.progress.clear()
