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

"""Online teacher-continuation weights for sampled-token PG-OPD."""

import asyncio
import time
from dataclasses import dataclass
from typing import Any, Optional
from uuid import uuid4

import torch

from verl.workers.config import DistillationContinuationConfig
from verl.workers.rollout.replica import TokenOutput

# Compact, fixed-size statistics transferred with each trajectory.
CONTINUATION_STATS_SIZE = 7
TRIGGER_COUNT = 0
VALID_COUNT = 1
M_SUM = 2
ALPHA_SUM = 3
BETA_SUM = 4
WEIGHT_SUM = 5
ELAPSED_SECONDS = 6


@dataclass
class TeacherContinuationResult:
    teacher_ids: torch.Tensor
    teacher_logprobs: torch.Tensor
    token_weights: torch.Tensor
    trigger_mask: torch.Tensor
    stats: torch.Tensor


def continuation_weight(
    *,
    trigger_index: int,
    student_y_logprobs: torch.Tensor,
    teacher_y_logprobs: torch.Tensor,
    teacher_z_logprobs: torch.Tensor,
    student_z_logprobs: torch.Tensor,
    max_tokens: int,
) -> tuple[float, float, float, int]:
    """Compute ``(weight, alpha, beta, m)`` while excluding ``y_t`` and ``z_0``."""
    tensors = (student_y_logprobs, teacher_y_logprobs, teacher_z_logprobs, student_z_logprobs)
    if any(not torch.isfinite(value).all() for value in tensors):
        raise ValueError("Teacher continuation received non-finite log probabilities.")
    if any(value.ndim != 1 for value in tensors):
        raise ValueError("Teacher continuation expects one-dimensional sampled-token logprob tensors.")
    if student_y_logprobs.shape != teacher_y_logprobs.shape:
        raise ValueError(
            "Student/teacher trajectory logprobs must have the same shape, got "
            f"{tuple(student_y_logprobs.shape)} and {tuple(teacher_y_logprobs.shape)}."
        )
    if trigger_index < 0 or trigger_index >= student_y_logprobs.numel():
        raise IndexError(f"Invalid continuation trigger index {trigger_index}.")

    m = min(
        max_tokens - 1,
        student_y_logprobs.numel() - trigger_index - 1,
        teacher_z_logprobs.numel() - 1,
        student_z_logprobs.numel() - 1,
    )
    if m <= 0:
        return 1.0, 1.0, 1.0, 0

    student_y_future = student_y_logprobs[trigger_index + 1 : trigger_index + 1 + m].float()
    teacher_y_future = teacher_y_logprobs[trigger_index + 1 : trigger_index + 1 + m].float()
    teacher_z_future = teacher_z_logprobs[1 : 1 + m].float()
    student_z_future = student_z_logprobs[1 : 1 + m].float()
    alpha = torch.exp(-torch.relu(student_y_future - teacher_y_future).mean())
    beta = torch.exp(-torch.relu(teacher_z_future - student_z_future).mean())

    # r_t = teacher_logprob - student_logprob = -D_t.
    reward = teacher_y_logprobs[trigger_index] - student_y_logprobs[trigger_index]
    if reward > 0:
        weight = alpha * beta
    elif reward < 0:
        weight = (1.0 - alpha) * beta
    else:
        weight = 0.5 * beta
    values = (weight, alpha, beta)
    if any(not torch.isfinite(value) for value in values):
        raise ValueError("Teacher continuation produced a non-finite alpha, beta, or weight.")
    if not 0.0 <= weight.item() <= 1.0:
        raise ValueError(f"Teacher continuation weight must be in [0, 1], got {weight.item()}.")
    return weight.item(), alpha.item(), beta.item(), m


def _routing_scalar(value: Any, default: Any = None) -> Any:
    if value is None:
        return default
    item = getattr(value, "item", None)
    if callable(item):
        try:
            return item()
        except (TypeError, ValueError, RuntimeError):
            pass
    return value


def continuation_routing(sample_kwargs: dict[str, Any]) -> tuple[str, int]:
    """Reconstruct the routing identity used by ``SingleTurnAgentLoop``."""
    uid = _routing_scalar(sample_kwargs.get("uid"))
    sample_index = _routing_scalar(sample_kwargs.get("index"), "unknown")
    global_steps = _routing_scalar(sample_kwargs.get("global_steps"), "unknown")
    rollout_id = int(_routing_scalar(sample_kwargs.get("session_id"), 0))
    return f"{global_steps}:{uid if uid is not None else sample_index}", rollout_id


class TeacherContinuationCalculator:
    """Compute stop-gradient weights with Student and Teacher vLLM clients."""

    def __init__(
        self,
        *,
        student_client: Any,
        teacher_client: Any,
        config: DistillationContinuationConfig,
        student_max_model_len: Optional[int],
        teacher_max_model_len: Optional[int],
    ) -> None:
        self.student_client = student_client
        self.teacher_client = teacher_client
        self.config = config
        self.student_max_model_len = student_max_model_len
        self.teacher_max_model_len = teacher_max_model_len
        self._teacher_semaphore = asyncio.Semaphore(config.max_in_flight)
        # A dedicated Teacher has independent scheduler/GPU capacity. Do not make
        # its decode requests compete with Student branch scoring for one permit.
        self._student_semaphore = (
            self._teacher_semaphore
            if student_client is teacher_client
            else asyncio.Semaphore(config.max_in_flight)
        )

    async def _generate(
        self,
        client: Any,
        semaphore: asyncio.Semaphore,
        **kwargs: Any,
    ) -> TokenOutput:
        async with semaphore:
            return await client.generate(request_id=uuid4().hex, **kwargs)

    @staticmethod
    def _prompt_scores(output: TokenOutput, expected_length: int) -> tuple[torch.Tensor, torch.Tensor]:
        prompt_ids = output.extra_fields.get("prompt_ids")
        prompt_logprobs = output.extra_fields.get("prompt_logprobs")
        if prompt_ids is None or prompt_logprobs is None:
            raise ValueError("vLLM prompt scoring did not return prompt_ids and prompt_logprobs.")
        ids = torch.as_tensor(prompt_ids, dtype=torch.int32)
        logprobs = torch.as_tensor(prompt_logprobs, dtype=torch.float32)
        if ids.shape[0] != expected_length or logprobs.shape[0] != expected_length:
            raise ValueError(
                "Unexpected vLLM prompt-score length: "
                f"expected {expected_length}, got ids={ids.shape[0]}, logprobs={logprobs.shape[0]}."
            )
        if ids.ndim != 2 or logprobs.ndim != 2 or ids.shape[1] != 1 or logprobs.shape[1] != 1:
            raise ValueError(
                "Sampled-token continuation requires exactly one prompt logprob per token, got "
                f"ids={tuple(ids.shape)}, logprobs={tuple(logprobs.shape)}."
            )
        if not torch.isfinite(logprobs).all():
            raise ValueError("vLLM prompt scoring returned non-finite log probabilities.")
        return ids, logprobs

    def _headroom(
        self,
        max_model_len: Optional[int],
        prefix_length: int,
        *,
        reserve_generated_token: bool,
    ) -> int:
        if max_model_len is None:
            return self.config.max_tokens
        return max_model_len - prefix_length - int(reserve_generated_token)

    async def _compute_branch(
        self,
        *,
        trigger_index: int,
        branch_token_limit: int,
        teacher_prompt_ids: list[int],
        student_prompt_ids: list[int],
        response_ids: list[int],
        routing_group_id: str,
        rollout_id: int,
        multi_modal_data: dict[str, Any],
        mm_processor_kwargs: Optional[dict[str, Any]],
    ) -> tuple[int, torch.Tensor, torch.Tensor]:
        teacher_prefix = teacher_prompt_ids + response_ids[:trigger_index]
        generated = await self._generate(
            self.teacher_client,
            self._teacher_semaphore,
            prompt_ids=teacher_prefix,
            sampling_params={
                "max_tokens": branch_token_limit,
                "temperature": 0.0,
                "top_p": 1.0,
                "top_k": -1,
                "repetition_penalty": 1.0,
                "ignore_eos": False,
                "logprobs": True,
            },
            image_data=multi_modal_data.get("images"),
            video_data=multi_modal_data.get("videos"),
            audio_data=multi_modal_data.get("audios"),
            mm_processor_kwargs=mm_processor_kwargs,
            routing_group_id=routing_group_id,
            rollout_id=rollout_id,
        )
        teacher_z_logprobs = torch.as_tensor(generated.log_probs or [], dtype=torch.float32)
        if len(generated.token_ids) != teacher_z_logprobs.numel():
            raise ValueError(
                "Teacher continuation token/logprob length mismatch: "
                f"tokens={len(generated.token_ids)}, logprobs={teacher_z_logprobs.numel()}."
            )
        if len(generated.token_ids) <= 1:
            return trigger_index, teacher_z_logprobs, torch.empty(0, dtype=torch.float32)

        student_prefix = student_prompt_ids + response_ids[:trigger_index]
        student_sequence = student_prefix + generated.token_ids
        scored = await self._generate(
            self.student_client,
            self._student_semaphore,
            prompt_ids=student_sequence,
            sampling_params={"max_tokens": 1, "temperature": 1.0, "prompt_logprobs": 0},
            image_data=multi_modal_data.get("images"),
            video_data=multi_modal_data.get("videos"),
            audio_data=multi_modal_data.get("audios"),
            mm_processor_kwargs=mm_processor_kwargs,
            routing_group_id=routing_group_id,
            rollout_id=rollout_id,
        )
        _, student_prompt_logprobs = self._prompt_scores(scored, len(student_sequence))
        start = len(student_prefix) - 1
        student_z_logprobs = student_prompt_logprobs[start : start + len(generated.token_ids), 0]
        if student_z_logprobs.numel() != len(generated.token_ids):
            raise ValueError("Student branch prompt scoring did not cover the full teacher continuation.")
        return trigger_index, teacher_z_logprobs, student_z_logprobs

    async def compute(
        self,
        *,
        teacher_prompt_ids: list[int],
        student_prompt_ids: list[int],
        response_ids: list[int],
        response_logprobs: list[float],
        sample_kwargs: dict[str, Any],
        multi_modal_data: Optional[dict[str, Any]] = None,
        mm_processor_kwargs: Optional[dict[str, Any]] = None,
    ) -> TeacherContinuationResult:
        started = time.perf_counter()
        if len(response_logprobs) != len(response_ids):
            raise ValueError(
                "Teacher continuation requires one rollout logprob per response token, got "
                f"{len(response_logprobs)} logprobs for {len(response_ids)} tokens."
            )
        student_y = torch.as_tensor(response_logprobs, dtype=torch.float32)
        if student_y.ndim != 1:
            raise ValueError(
                f"Teacher continuation requires flat rollout logprobs, got shape {tuple(student_y.shape)}."
            )
        if not torch.isfinite(student_y).all():
            raise ValueError("Rollout returned non-finite sampled-token log probabilities.")
        if not teacher_prompt_ids or not student_prompt_ids:
            raise ValueError("Teacher continuation requires non-empty teacher and student prompts.")

        routing_group_id, rollout_id = continuation_routing(sample_kwargs)
        multi_modal_data = multi_modal_data or {}
        teacher_sequence = teacher_prompt_ids + response_ids
        if self.teacher_max_model_len is not None and len(teacher_sequence) >= self.teacher_max_model_len:
            raise ValueError(
                "Teacher continuation needs one free context position for full-trajectory prompt scoring, "
                f"got sequence length {len(teacher_sequence)} and "
                f"teacher_max_model_len={self.teacher_max_model_len}."
            )
        teacher_scored = await self._generate(
            self.teacher_client,
            self._teacher_semaphore,
            prompt_ids=teacher_sequence,
            sampling_params={"max_tokens": 1, "temperature": 1.0, "prompt_logprobs": 0},
            image_data=multi_modal_data.get("images"),
            video_data=multi_modal_data.get("videos"),
            audio_data=multi_modal_data.get("audios"),
            mm_processor_kwargs=mm_processor_kwargs,
            routing_group_id=routing_group_id,
            rollout_id=rollout_id,
        )
        teacher_ids, teacher_logprobs = self._prompt_scores(teacher_scored, len(teacher_sequence))
        response_start = len(teacher_prompt_ids) - 1
        teacher_y = teacher_logprobs[response_start : response_start + len(response_ids), 0]
        if teacher_y.numel() != student_y.numel():
            raise ValueError("Teacher prompt scoring did not cover the full student response.")

        raw_gap = student_y - teacher_y
        trigger_mask = raw_gap.abs() >= self.config.trigger_threshold
        token_weights = torch.ones_like(student_y)
        trigger_indices = trigger_mask.nonzero(as_tuple=False).flatten().tolist()

        branch_specs: list[tuple[int, int]] = []
        for trigger_index in trigger_indices:
            teacher_prefix_length = len(teacher_prompt_ids) + trigger_index
            student_prefix_length = len(student_prompt_ids) + trigger_index
            branch_token_limit = min(
                self.config.max_tokens,
                len(response_ids) - trigger_index,
                self._headroom(
                    self.teacher_max_model_len,
                    teacher_prefix_length,
                    reserve_generated_token=False,
                ),
                self._headroom(
                    self.student_max_model_len,
                    student_prefix_length,
                    reserve_generated_token=True,
                ),
            )
            # With only z_0 there is no term in alpha/beta, so avoid both requests.
            if branch_token_limit > 1:
                branch_specs.append((trigger_index, branch_token_limit))

        valid_count = 0
        m_sum = 0
        alpha_sum = 0.0
        beta_sum = 0.0
        weight_sum = 0.0
        # Keep a rolling window instead of imposing a barrier after each chunk.
        # As soon as one Teacher decode finishes it can enter Student scoring,
        # while another trigger immediately occupies the freed Teacher slot.
        next_spec = 0
        task_window = max(1, 2 * self.config.max_in_flight)
        pending: set[asyncio.Task] = set()
        try:
            while next_spec < len(branch_specs) or pending:
                while next_spec < len(branch_specs) and len(pending) < task_window:
                    trigger_index, branch_token_limit = branch_specs[next_spec]
                    next_spec += 1
                    pending.add(
                        asyncio.create_task(
                            self._compute_branch(
                                trigger_index=trigger_index,
                                branch_token_limit=branch_token_limit,
                                teacher_prompt_ids=teacher_prompt_ids,
                                student_prompt_ids=student_prompt_ids,
                                response_ids=response_ids,
                                routing_group_id=routing_group_id,
                                rollout_id=rollout_id,
                                multi_modal_data=multi_modal_data,
                                mm_processor_kwargs=mm_processor_kwargs,
                            )
                        )
                    )
                completed, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
                for task in completed:
                    trigger_index, teacher_z, student_z = task.result()
                    weight, alpha, beta, m = continuation_weight(
                        trigger_index=trigger_index,
                        student_y_logprobs=student_y,
                        teacher_y_logprobs=teacher_y,
                        teacher_z_logprobs=teacher_z,
                        student_z_logprobs=student_z,
                        max_tokens=self.config.max_tokens,
                    )
                    if m == 0:
                        continue
                    token_weights[trigger_index] = weight
                    valid_count += 1
                    m_sum += m
                    alpha_sum += alpha
                    beta_sum += beta
                    weight_sum += weight
        except BaseException:
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
            raise

        if not torch.isfinite(token_weights).all() or ((token_weights < 0) | (token_weights > 1)).any():
            raise ValueError("Teacher continuation produced invalid token weights.")
        stats = torch.tensor(
            [
                len(trigger_indices),
                valid_count,
                m_sum,
                alpha_sum,
                beta_sum,
                weight_sum,
                time.perf_counter() - started,
            ],
            dtype=torch.float32,
        )
        return TeacherContinuationResult(
            teacher_ids=teacher_ids,
            teacher_logprobs=teacher_logprobs,
            token_weights=token_weights,
            trigger_mask=trigger_mask,
            stats=stats,
        )
