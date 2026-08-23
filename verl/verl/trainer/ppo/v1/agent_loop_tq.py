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

# TODO: move this file to verl.experimental.agent_loop after V1 is stable
"""TransferQueue adapter for AgentLoopManager and AgentLoopWorker"""

import asyncio
import logging
import os
from typing import Any

import ray
import torch
import transfer_queue as tq
from tensordict import NonTensorData, NonTensorStack, TensorDict

from verl.experimental.agent_loop import (
    AgentLoopManager,
    AgentLoopOutput,
    AgentLoopWorker,
    get_trajectory_info,
)
from verl.utils.ray_utils import auto_await
from verl.utils.tensordict_utils import list_of_dict_to_tensordict

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "INFO"))


def apply_greedy_sampling_params(params: dict[str, Any]) -> None:
    params["top_p"] = 1.0
    params["top_k"] = -1
    params["temperature"] = 0


def _validate_teacher_output_lengths(field: dict[str, Any], expected_length: int, trajectory_key: str) -> None:
    """Reject unaligned teacher outputs before they enter TransferQueue."""
    teacher_ids = field.get("teacher_ids")
    teacher_logprobs = field.get("teacher_logprobs")
    if teacher_ids is None and teacher_logprobs is None:
        return
    if teacher_ids is None or teacher_logprobs is None:
        raise ValueError(
            f"Trajectory {trajectory_key} must contain both teacher_ids and teacher_logprobs, "
            f"got teacher_ids={teacher_ids is not None} and teacher_logprobs={teacher_logprobs is not None}."
        )
    teacher_ids_length = teacher_ids.shape[0]
    teacher_logprobs_length = teacher_logprobs.shape[0]
    if teacher_ids_length != expected_length or teacher_logprobs_length != expected_length:
        raise ValueError(
            f"Refusing to write unaligned teacher outputs for trajectory {trajectory_key}: "
            f"student sequence length={expected_length}, teacher_ids length={teacher_ids_length}, "
            f"teacher_logprobs length={teacher_logprobs_length}. Teacher outputs must be aligned "
            "to student prompt + response before TransferQueue serialization."
        )


def _validate_student_topk_ids(field: dict[str, Any], expected_length: int, topk: int, trajectory_key: str) -> None:
    student_topk_ids = field.get("student_topk_ids")
    if student_topk_ids is None:
        raise ValueError(f"Trajectory {trajectory_key} is missing student_topk_ids required by reverse_kl_topk.")
    if student_topk_ids.shape != (expected_length, topk):
        raise ValueError(
            f"Trajectory {trajectory_key} has student_topk_ids shape {tuple(student_topk_ids.shape)}, "
            f"expected ({expected_length}, {topk})."
        )


def _validate_continuation_outputs(field: dict[str, Any], expected_length: int, trajectory_key: str) -> None:
    names = ("distillation_token_weights", "continuation_trigger_mask", "continuation_stats")
    present = [name in field for name in names]
    if not any(present):
        return
    if not all(present):
        missing = [name for name, exists in zip(names, present, strict=True) if not exists]
        raise ValueError(f"Trajectory {trajectory_key} is missing continuation fields: {missing}.")

    weights = field["distillation_token_weights"]
    trigger_mask = field["continuation_trigger_mask"]
    stats = field["continuation_stats"]
    if weights.shape != (expected_length,) or trigger_mask.shape != (expected_length,):
        raise ValueError(
            f"Trajectory {trajectory_key} continuation fields must be response-aligned; "
            f"expected ({expected_length},), got weights={tuple(weights.shape)} and "
            f"trigger_mask={tuple(trigger_mask.shape)}."
        )
    from verl.experimental.teacher_loop.continuation import CONTINUATION_STATS_SIZE

    if stats.shape != (CONTINUATION_STATS_SIZE,):
        raise ValueError(
            f"Trajectory {trajectory_key} continuation_stats must have shape "
            f"({CONTINUATION_STATS_SIZE},), got {tuple(stats.shape)}."
        )
    if not torch.isfinite(weights).all() or ((weights < 0) | (weights > 1)).any():
        raise ValueError(f"Trajectory {trajectory_key} has non-finite or out-of-range continuation weights.")
    if not torch.isfinite(stats).all():
        raise ValueError(f"Trajectory {trajectory_key} has non-finite continuation statistics.")


@ray.remote
class AgentLoopWorkerTQ(AgentLoopWorker):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        tq.init()
        self.background_tasks = set()

    async def generate_sequences(self, batch: TensorDict) -> None:
        """Spawn agent loop for each sample in the batch without waiting for the results."""
        validate = batch["validate"] if "validate" in batch else False
        batch.pop("validate", None)
        config = self.config.actor_rollout_ref.rollout
        sampling_params = dict(
            temperature=config.temperature,
            top_p=config.top_p,
            top_k=config.top_k,
            repetition_penalty=1.0,
            logprobs=config.calculate_log_probs,
        )
        if self.distillation_enabled and getattr(self, "use_student_topk_teacher", False) and not validate:
            sampling_params["logprobs"] = self.distillation_config.distillation_loss.topk

        # override sampling params for validation
        if validate:
            sampling_params["top_p"] = config.val_kwargs.top_p
            sampling_params["top_k"] = config.val_kwargs.top_k
            sampling_params["temperature"] = config.val_kwargs.temperature
            if config.val_kwargs.max_tokens is not None:
                sampling_params["max_tokens"] = config.val_kwargs.max_tokens

        # by default, we assume it's a single turn agent
        if "agent_name" not in batch:
            default_agent_loop = config.agent.default_agent_loop
            batch["agent_name"] = NonTensorData(default_agent_loop)

        trajectory_info = await get_trajectory_info(batch["global_steps"], batch["index"], validate)

        # create background tasks for each sample in the batch
        for i in range(len(batch)):
            # TODO(wuxibin): add trace support
            trace_this_sample = False
            prompt = {}
            for k, v in batch.items():
                if isinstance(v, torch.Tensor):
                    prompt[k] = v[i]
                elif isinstance(v, NonTensorStack):
                    prompt[k] = v[i].data
                elif isinstance(v, NonTensorData):
                    prompt[k] = v.data
                else:
                    logger.exception(f"Unsupported type {type(v)} for key {k}")

            # “fire-and-forget” background tasks
            task = asyncio.create_task(
                self._run_prompt(prompt, sampling_params, trajectory=trajectory_info[i], trace=trace_this_sample)
            )
            self.background_tasks.add(task)
            task.add_done_callback(self.background_tasks.discard)

    async def _run_prompt(self, prompt: dict, sampling_params: dict, trajectory: dict, trace: bool = False) -> None:
        """Spawn multiple agent loops in parallel according to rollout.n or rollout.val_kwargs.n."""
        uid, partition_id = prompt["uid"], "train" if not trajectory["validate"] else "val"
        await tq.async_kv_put(key=uid, partition_id=partition_id, tag={"status": "running"})
        try:
            # NOTE: user can dynamically adjust n for each sample here, e.g according to task difficulty.
            config = self.config.actor_rollout_ref.rollout
            n = prompt.pop("__rollout_n__", config.n if not trajectory["validate"] else config.val_kwargs.n)
            do_sample = prompt.pop("__do_sample__", True)

            run_sampling_params = dict(sampling_params)
            if not trajectory["validate"] and not do_sample:
                apply_greedy_sampling_params(run_sampling_params)

            tasks = []
            for i in range(n):
                task = asyncio.create_task(
                    self._run_agent_loop(
                        run_sampling_params, trajectory=trajectory, trace=trace, session_id=i, **prompt
                    )
                )
                tasks.append(task)
            await asyncio.gather(*tasks)
            await tq.async_kv_put(key=uid, partition_id=partition_id, tag={"status": "finished"})
        except Exception as e:
            logger.exception(f"Error in _run_prompt: {e}")
            await tq.async_kv_put(key=uid, partition_id=partition_id, tag={"status": "failure"})

    async def _agent_loop_postprocess(
        self, output: AgentLoopOutput | list[AgentLoopOutput], validate, **kwargs
    ) -> None:
        """Put agent loop outputs into TransferQueue."""
        uid, session_id = kwargs["uid"], kwargs["session_id"]
        outputs = output if isinstance(output, list) else [output]
        if not outputs:
            logger.warning(f"Empty output for prompt {uid}_{session_id}")
            return

        await self._compute_score(outputs, kwargs=kwargs)

        final_output = outputs[-1]
        await asyncio.gather(
            *(
                self._compute_teacher_logprobs(
                    current_output,
                    prompt_ids=current_output.prompt_ids,
                    response_ids=current_output.response_ids,
                    validate=validate,
                    sample_kwargs=kwargs,
                )
                for current_output in outputs
            )
        )

        if final_output.reward_score is not None:
            for output in outputs[:-1]:
                output.reward_score = final_output.reward_score
                output.extra_fields["reward_extra_info"] = final_output.extra_fields["reward_extra_info"]

        # NOTE: agent loop may has multiple outputs, put each output into TransferQueue.
        # key format: {uid}_{session_id}_{index}
        # - uid: raw prompt uid from dataset
        # - session_id: session id for rollout.n sampling
        # - index: index of agent loop output
        keys, fields, tags = [], [], []
        for i, output in enumerate(outputs):
            trajectory_key = f"{uid}_{session_id}_{i}"
            prompts = torch.tensor(output.prompt_ids, dtype=torch.int64)
            responses = torch.tensor(output.response_ids, dtype=torch.int64)
            input_ids = torch.cat([prompts, responses], dim=0)
            attention_mask = torch.ones_like(input_ids, dtype=torch.int64)
            multi_modal_inputs = self._compute_multi_modal_inputs(output, input_ids)
            position_ids = self._compute_position_ids(
                input_ids.unsqueeze(0), attention_mask.unsqueeze(0), multi_modal_inputs
            ).squeeze(0)

            keys.append(trajectory_key)
            field = output.as_dict()
            fresh_output_fields = {
                name: field[name]
                for name in (
                    "teacher_ids",
                    "teacher_logprobs",
                    "teacher_input_ids",
                    "student_topk_ids",
                    "distillation_token_weights",
                    "continuation_trigger_mask",
                    "continuation_stats",
                )
                if name in field
            }
            field.update(kwargs)
            # Input metadata must not overwrite freshly computed rollout/teacher outputs.
            for name in fresh_output_fields:
                field.pop(name, None)
            field.update(fresh_output_fields)
            # do not store raw image/video
            field.pop("multi_modal_data", None)
            # TODO: uniform response_mask and loss_mask
            field["loss_mask"] = field["response_mask"]
            field["input_ids"] = input_ids
            field["position_ids"] = position_ids
            field["multi_modal_inputs"] = multi_modal_inputs
            _validate_teacher_output_lengths(field, input_ids.size(0), trajectory_key)
            _validate_continuation_outputs(field, responses.size(0), trajectory_key)
            if getattr(self, "use_student_topk_teacher", False) and not validate:
                _validate_student_topk_ids(
                    field,
                    expected_length=responses.size(0),
                    topk=self.distillation_config.distillation_loss.topk,
                    trajectory_key=trajectory_key,
                )
            fields.append(field)
            prompt_len, response_len = field["prompts"].size(0), field["responses"].size(0)
            tag = {
                "status": "success",
                "prompt_len": prompt_len,
                "response_len": response_len,
                "seq_len": prompt_len + response_len,
                # These tags are used for off-policy staleness control, if a trajectory
                # spans too many global steps, we need to filter it out.
                # global_steps: which global steps this sample is from dataloader
                "global_steps": kwargs["global_steps"],
                # min_global_steps: start generation model weights version of this trajectory
                "min_global_steps": field["extra_fields"].get("min_global_steps"),
                # max_global_steps: end generation model weights version of this trajectory
                "max_global_steps": field["extra_fields"].get("max_global_steps"),
            }
            dag_selection = field["extra_fields"].get("dag_selection")
            if isinstance(dag_selection, dict):
                fallback = bool(dag_selection.get("fallback", True))
                tag["teacher_prompt_selector_fallback"] = fallback
                reasoning_progress = dag_selection.get("reasoning_progress")
                if type(reasoning_progress) in (int, float) and 0 <= reasoning_progress <= 1:
                    tag["teacher_prompt_selector_reasoning_progress"] = float(reasoning_progress)
                    if not fallback:
                        tag["curriculum_sample_key"] = str(kwargs["index"])
                        tag["curriculum_reasoning_progress"] = float(reasoning_progress)
                selected_steps = dag_selection.get("selected_steps")
                if isinstance(selected_steps, list):
                    tag["teacher_prompt_selector_selected_nodes"] = len(selected_steps)
            tags.append(tag)

        await tq.async_kv_batch_put(
            keys=keys,
            fields=list_of_dict_to_tensordict(fields),
            tags=tags,
            partition_id="train" if not validate else "val",
        )


class AgentLoopManagerTQ(AgentLoopManager):
    def __init__(self, *args, **kwargs):
        self.agent_loop_workers_class = AgentLoopWorkerTQ
        super().__init__(*args, **kwargs)

    @classmethod
    @auto_await
    async def create(cls, *args, **kwargs):
        """Create agent loop manager."""
        instance = cls(*args, **kwargs)
        await instance._init_agent_loop_workers()
        return instance

    def generate_sequences(self, prompts: TensorDict) -> None:
        """
        Dispatch prompts evenly to all AgentLoopWorkers.

        Unlike Tensor.chunk(), this guarantees that all workers receive work
        whenever len(prompts) >= len(workers).
        """
        num_prompts = len(prompts)
        num_workers = min(
            len(self.agent_loop_workers),
            num_prompts,
        )

        # Round-robin split:
        # 5 prompts, 4 workers -> [0, 4], [1], [2], [3]
        worker_indices: list[list[int]] = [[] for _ in range(num_workers)]

        for prompt_idx in range(num_prompts):
            worker_indices[prompt_idx % num_workers].append(prompt_idx)

        refs = []

        for worker_idx, indices in enumerate(worker_indices):
            index_tensor = torch.tensor(
                indices,
                dtype=torch.long,
            )

            chunk = prompts[index_tensor]

            # print(
            #     "[TQ DISPATCH] "
            #     f"worker={worker_idx}, "
            #     f"indices={indices}, "
            #     f"chunk_size={len(chunk)}",
            #     flush=True,
            # )

            refs.append(self.agent_loop_workers[worker_idx].generate_sequences.remote(chunk))

        ray.get(refs)
