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
import logging
import math
import time
from dataclasses import dataclass
from typing import Any, Optional
from uuid import uuid4

import torch

from verl.workers.config import DistillationContinuationConfig
from verl.workers.rollout.replica import TokenOutput

logger = logging.getLogger(__name__)

# Compact, fixed-size statistics transferred with each trajectory.
CONTINUATION_STATS_SIZE = 6
TRIGGER_COUNT = 0
VALID_COUNT = 1
M_SUM = 2
NLL_SUM = 3
WEIGHT_SUM = 4
ELAPSED_SECONDS = 5


@dataclass
class TeacherContinuationResult:
    teacher_ids: torch.Tensor
    teacher_logprobs: torch.Tensor
    token_weights: torch.Tensor
    trigger_mask: torch.Tensor
    stats: torch.Tensor


class _NonFinitePromptScoresError(ValueError):
    """A retryable vLLM prompt-scoring numerical failure."""


def continuation_weight(
    *,
    student_z_logprobs: torch.Tensor,
    weight_peak_nll: float,
) -> tuple[float, float, int]:
    """Compute ``(weight, nll, m)`` on a Teacher continuation."""
    if student_z_logprobs.ndim != 1:
        raise ValueError("Teacher continuation expects one-dimensional Student log probabilities.")
    if not torch.isfinite(student_z_logprobs).all():
        raise ValueError("Teacher continuation received non-finite log probabilities.")
    if isinstance(weight_peak_nll, bool) or not math.isfinite(weight_peak_nll) or weight_peak_nll <= 0:
        raise ValueError("Teacher continuation weight_peak_nll must be finite and positive.")

    m = student_z_logprobs.numel()
    if m == 0:
        return 1.0, 0.0, 0

    nll = -student_z_logprobs.float().mean()
    scaled_nll = nll / weight_peak_nll
    # Peak-normalized L * exp(-L / beta): multiplying by e / beta keeps
    # the maximum equal to one for every beta while preserving its shape.
    weight = scaled_nll * torch.exp(1.0 - scaled_nll)
    if not torch.isfinite(nll) or not torch.isfinite(weight) or nll.item() < 0 or weight.item() < 0:
        raise ValueError("Teacher continuation produced an invalid NLL or weight.")
    return weight.item(), nll.item(), m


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
        student_prompt_logprob_temperature: float = 1.0,
        teacher_prompt_logprob_temperature: float = 1.0,
    ) -> None:
        self.student_client = student_client
        self.teacher_client = teacher_client
        self.config = config
        self.student_max_model_len = student_max_model_len
        self.teacher_max_model_len = teacher_max_model_len
        self.student_prompt_logprob_temperature = student_prompt_logprob_temperature
        self.teacher_prompt_logprob_temperature = teacher_prompt_logprob_temperature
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
        return ids, logprobs

    @staticmethod
    def _prompt_score_slice(
        logprobs: torch.Tensor,
        *,
        start: int,
        length: int,
        stage: str,
    ) -> torch.Tensor:
        """Return and validate only the next-token scores consumed by training."""
        end = start + length
        if start < 0 or length < 0 or end > logprobs.shape[0]:
            raise ValueError(
                f"vLLM prompt scoring did not cover {stage}: sequence_length={logprobs.shape[0]}, "
                f"requested_slice=[{start}:{end}]."
            )
        used = logprobs[start:end, 0]
        finite = torch.isfinite(used)
        if finite.all():
            return used

        invalid = used[~finite]
        relative_positions = (~finite).nonzero(as_tuple=False).flatten()
        absolute_positions = (relative_positions + start).tolist()
        position_summary = absolute_positions[:8]
        if len(absolute_positions) > len(position_summary):
            position_summary.append("...")
        raise _NonFinitePromptScoresError(
            f"vLLM prompt scoring returned non-finite log probabilities in {stage}: "
            f"sequence_length={logprobs.shape[0]}, used_slice=[{start}:{end}], "
            f"invalid_count={invalid.numel()}, nan_count={torch.isnan(invalid).sum().item()}, "
            f"posinf_count={torch.isposinf(invalid).sum().item()}, "
            f"neginf_count={torch.isneginf(invalid).sum().item()}, positions={position_summary}."
        )

    async def _score_prompt(
        self,
        client: Any,
        semaphore: asyncio.Semaphore,
        *,
        prompt_ids: list[int],
        score_start: int,
        score_length: int,
        stage: str,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Score a prompt and retry only retryable non-finite results."""
        for attempt in range(self.config.prompt_score_max_retries + 1):
            scored = await self._generate(
                client,
                semaphore,
                prompt_ids=prompt_ids,
                **kwargs,
            )
            ids, logprobs = self._prompt_scores(scored, len(prompt_ids))
            try:
                used = self._prompt_score_slice(
                    logprobs,
                    start=score_start,
                    length=score_length,
                    stage=stage,
                )
            except _NonFinitePromptScoresError as exc:
                if attempt >= self.config.prompt_score_max_retries:
                    raise
                logger.warning(
                    "%s Retrying the identical prompt-scoring request (%d/%d).",
                    exc,
                    attempt + 1,
                    self.config.prompt_score_max_retries,
                )
                continue
            return ids, logprobs, used
        raise AssertionError("unreachable")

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
        keep_student_trigger: bool,
        teacher_prompt_ids: list[int],
        student_prompt_ids: list[int],
        response_ids: list[int],
        routing_group_id: str,
        rollout_id: int,
        multi_modal_data: dict[str, Any],
        mm_processor_kwargs: Optional[dict[str, Any]],
    ) -> tuple[int, torch.Tensor]:
        prefix_end = trigger_index + int(keep_student_trigger)
        teacher_prefix = teacher_prompt_ids + response_ids[:prefix_end]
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
            },
            image_data=multi_modal_data.get("images"),
            video_data=multi_modal_data.get("videos"),
            audio_data=multi_modal_data.get("audios"),
            mm_processor_kwargs=mm_processor_kwargs,
            routing_group_id=routing_group_id,
            rollout_id=rollout_id,
        )
        if not generated.token_ids:
            return trigger_index, torch.empty(0, dtype=torch.float32)

        student_prefix = student_prompt_ids + response_ids[:prefix_end]
        student_sequence = student_prefix + generated.token_ids
        # The token at position t is the branch anchor and is excluded from L_t
        # on both sides.  A positive branch already has y_t in student_prefix;
        # a negative branch has Teacher-generated z_t as generated.token_ids[0].
        score_offset = int(not keep_student_trigger)
        score_length = len(generated.token_ids) - score_offset
        if score_length == 0:
            return trigger_index, torch.empty(0, dtype=torch.float32)
        start = len(student_prefix) - 1 + score_offset
        _, _, student_z_logprobs = await self._score_prompt(
            self.student_client,
            self._student_semaphore,
            prompt_ids=student_sequence,
            score_start=start,
            score_length=score_length,
            stage=f"Student continuation branch at trigger_index={trigger_index}",
            sampling_params={
                "max_tokens": 1,
                "temperature": self.student_prompt_logprob_temperature,
                "prompt_logprobs": 0,
                "prompt_logprob_temperature": self.student_prompt_logprob_temperature,
            },
            image_data=multi_modal_data.get("images"),
            video_data=multi_modal_data.get("videos"),
            audio_data=multi_modal_data.get("audios"),
            mm_processor_kwargs=mm_processor_kwargs,
            routing_group_id=routing_group_id,
            rollout_id=rollout_id,
        )
        if student_z_logprobs.numel() != score_length:
            raise ValueError("Student branch prompt scoring did not cover the weighted Teacher suffix.")
        return trigger_index, student_z_logprobs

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
        response_start = len(teacher_prompt_ids) - 1
        teacher_ids, teacher_logprobs, teacher_y = await self._score_prompt(
            self.teacher_client,
            self._teacher_semaphore,
            prompt_ids=teacher_sequence,
            score_start=response_start,
            score_length=len(response_ids),
            stage=f"Teacher response scoring for routing_group_id={routing_group_id!r}",
            sampling_params={
                "max_tokens": 1,
                "temperature": self.teacher_prompt_logprob_temperature,
                "prompt_logprobs": 0,
                "prompt_logprob_temperature": self.teacher_prompt_logprob_temperature,
            },
            image_data=multi_modal_data.get("images"),
            video_data=multi_modal_data.get("videos"),
            audio_data=multi_modal_data.get("audios"),
            mm_processor_kwargs=mm_processor_kwargs,
            routing_group_id=routing_group_id,
            rollout_id=rollout_id,
        )
        if teacher_y.numel() != student_y.numel():
            raise ValueError("Teacher prompt scoring did not cover the full student response.")

        # d_t = log p_T(y_t | s_t) - log p_S(y_t | s_t).  Both tails are
        # informative, but they use different branch roots:
        #   d_t >= tau: keep y_t, then let the Teacher continue after it;
        #   d_t <= -tau: reject y_t and let the Teacher choose from position t.
        teacher_preference_gap = teacher_y - student_y
        trigger_mask = teacher_preference_gap.abs() >= self.config.trigger_threshold
        token_weights = torch.ones_like(student_y)
        trigger_indices = trigger_mask.nonzero(as_tuple=False).flatten().tolist()

        branch_specs: list[tuple[int, int, bool]] = []
        for trigger_index in trigger_indices:
            keep_student_trigger = teacher_preference_gap[trigger_index].item() >= 0
            prefix_end = trigger_index + int(keep_student_trigger)
            teacher_prefix_length = len(teacher_prompt_ids) + prefix_end
            student_prefix_length = len(student_prompt_ids) + prefix_end
            branch_token_limit = min(
                self.config.max_tokens - int(keep_student_trigger),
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
            if branch_token_limit > 0:
                branch_specs.append((trigger_index, branch_token_limit, keep_student_trigger))

        valid_count = 0
        m_sum = 0
        nll_sum = 0.0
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
                    trigger_index, branch_token_limit, keep_student_trigger = branch_specs[next_spec]
                    next_spec += 1
                    pending.add(
                        asyncio.create_task(
                            self._compute_branch(
                                trigger_index=trigger_index,
                                branch_token_limit=branch_token_limit,
                                keep_student_trigger=keep_student_trigger,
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
                    trigger_index, student_z = task.result()
                    preference_gap = teacher_preference_gap[trigger_index].item()
                    weight_beta = self.config.beta_for_gap(preference_gap)
                    weight, nll, m = continuation_weight(
                        student_z_logprobs=student_z,
                        weight_peak_nll=weight_beta,
                    )
                    if m == 0:
                        continue
                    token_weights[trigger_index] = weight
                    valid_count += 1
                    m_sum += m
                    nll_sum += nll
                    weight_sum += weight
        except BaseException:
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
            raise

        if not torch.isfinite(token_weights).all() or (token_weights < 0).any():
            raise ValueError("Teacher continuation produced invalid token weights.")
        stats = torch.tensor(
            [
                len(trigger_indices),
                valid_count,
                m_sum,
                nll_sum,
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
