# Copyright 2024 Bytedance Ltd. and/or its affiliates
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
import logging
import os
from typing import Any
from uuid import uuid4

from verl.experimental.agent_loop.agent_loop import AgentLoopBase, AgentLoopOutput, register
from verl.utils.profiler import simple_timer
from verl.utils.rollout_trace import rollout_trace_op
from verl.workers.rollout.replica import TokenOutput

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


def _to_routing_scalar(value: Any, default: Any = None) -> Any:
    """Convert numpy/torch scalar-like values to stable Python scalars."""
    if value is None:
        return default

    item = getattr(value, "item", None)
    if callable(item):
        try:
            return item()
        except (TypeError, ValueError, RuntimeError):
            pass

    return value


@register("single_turn_agent")
class SingleTurnAgentLoop(AgentLoopBase):
    """Single-turn chat completion with adaptive rollout-group routing."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.prompt_length = self.rollout_config.prompt_length
        self.response_length = self.rollout_config.response_length

    @rollout_trace_op
    async def run(
        self,
        sampling_params: dict[str, Any],
        priority: int = 0,
        **kwargs,
    ) -> AgentLoopOutput:
        # Values may arrive as numpy/torch scalar types from non_tensor_batch.
        priority = int(_to_routing_scalar(priority, 0))
        rollout_id = int(_to_routing_scalar(kwargs.get("session_id"), 0))

        messages = list(kwargs["raw_prompt"])

        # Build a prompt-instance routing group shared by all rollout sessions
        # of this sample. ``uid`` is preferred because TransferQueue assigns it
        # per prompt instance. ``global_steps`` prevents accidental reuse if a
        # dataset index appears again in a later training step.
        uid = _to_routing_scalar(kwargs.get("uid"))
        sample_index = _to_routing_scalar(kwargs.get("index"), "unknown")
        global_steps = _to_routing_scalar(kwargs.get("global_steps"), "unknown")
        group_identity = uid if uid is not None else sample_index
        routing_group_id = f"{global_steps}:{group_identity}"

        # 1. Extract multimodal inputs from messages.
        multi_modal_data = await self.process_multi_modal_info(messages)
        images = multi_modal_data.get("images")
        videos = multi_modal_data.get("videos")
        audios = multi_modal_data.get("audios")
        mm_processor_kwargs = self._get_mm_processor_kwargs(audios)

        # 2. Apply chat template and tokenize.
        use_continuous_token = self.enable_continuous_token and not multi_modal_data
        if use_continuous_token:
            prompt_ids = await self.ct_build_initial_tokens(messages)
        else:
            prompt_ids = await self.apply_chat_template(
                messages,
                images=images,
                videos=videos,
                audios=audios,
                mm_processor_kwargs=mm_processor_kwargs,
            )

        # 3. Generate one rollout.
        metrics = {}
        with simple_timer("generate_sequences", metrics):
            if getattr(self.rollout_config, "full_determinism", False):
                # Keep deterministic request IDs unique across prompt groups and
                # rollout sessions. Using only priority can collide when several
                # trajectories share a priority value.
                request_id = f"det-{routing_group_id}-{rollout_id}-{priority}"
            else:
                request_id = uuid4().hex

            output: TokenOutput = await self.server_manager.generate(
                request_id=request_id,
                prompt_ids=prompt_ids,
                sampling_params=sampling_params,
                image_data=images,
                audio_data=audios,
                video_data=videos,
                mm_processor_kwargs=mm_processor_kwargs,
                priority=priority,
                routing_group_id=routing_group_id,
                rollout_id=rollout_id,
            )

        if metrics.get("num_preempted") is None:
            metrics["num_preempted"] = (
                output.num_preempted if output.num_preempted is not None else -1
            )

        if use_continuous_token:
            if "student_topk_ids" in output.extra_fields:
                raise NotImplementedError("reverse_kl_topk is not supported with continuous-token rollouts.")
            merge_result, response_mask, response_logprobs = (
                await self.ct_merge_assistant_token(
                    prompt_ids,
                    output.token_ids,
                    [],
                    [] if output.log_probs else None,
                    assistant_logprobs=(
                        output.log_probs if output.log_probs else None
                    ),
                )
            )
            response_ids = (
                merge_result.token_ids[-len(response_mask) :]
                if response_mask
                else []
            )
            prompt_ids = merge_result.token_ids[
                : len(merge_result.token_ids) - len(response_mask)
            ]
        else:
            response_ids = output.token_ids
            response_mask = [1] * len(output.token_ids)
            response_logprobs = output.log_probs

        agent_output = AgentLoopOutput(
            prompt_ids=prompt_ids,
            response_ids=response_ids[: self.response_length],
            response_mask=response_mask[: self.response_length],
            response_logprobs=(
                response_logprobs[: self.response_length]
                if response_logprobs
                else None
            ),
            routed_experts=(
                output.routed_experts[
                    : len(prompt_ids) + self.response_length
                ]
                if output.routed_experts is not None
                else None
            ),
            multi_modal_data=multi_modal_data,
            mm_processor_kwargs=mm_processor_kwargs,
            num_turns=2,
            metrics=metrics,
            extra_fields=output.extra_fields,
        )

        # ``extra_fields`` is forwarded to the reward manager as
        # ``tool_extra_fields``. Preserve the final termination reason there so
        # rewards do not need to infer truncation from response token counts.
        agent_output.extra_fields["rollout_finish_reason"] = output.stop_reason

        # Keep the schema consistent with tool_agent_loop.
        agent_output.extra_fields.update(
            {"turn_scores": [], "tool_rewards": []}
        )
        return agent_output
