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

import torch
from tensordict import TensorDict


def _response_lengths(data: TensorDict) -> torch.Tensor:
    responses = data["responses"]
    if responses.is_nested:
        return responses.offsets().diff()
    prompt_width = data["prompts"].shape[1]
    return data["attention_mask"][:, prompt_width:].sum(dim=-1).to(torch.long)


def _rows(tensor: torch.Tensor, lengths: torch.Tensor | None = None) -> list[torch.Tensor]:
    if tensor.is_nested:
        return list(tensor.unbind())
    if lengths is None:
        return list(tensor.unbind(0))
    return [tensor[i, : int(length.item())] for i, length in enumerate(lengths)]


def build_teacher_topk_scoring_batch(data: TensorDict, student_topk_ids: torch.Tensor) -> TensorDict:
    """Build DAG-conditioned teacher inputs with per-position student top-k IDs."""
    teacher_input_ids = data["teacher_input_ids"]
    response_lengths = _response_lengths(data)
    teacher_rows = _rows(teacher_input_ids)
    response_rows = _rows(data["responses"], response_lengths)
    topk_rows = _rows(student_topk_ids, response_lengths)
    mask_rows = _rows(data["response_mask"], response_lengths)

    prompts = []
    candidate_rows = []
    position_rows = []
    loss_mask_rows = []
    for sample_idx, (teacher_row, response_row, topk_row, mask_row) in enumerate(
        zip(teacher_rows, response_rows, topk_rows, mask_rows, strict=True)
    ):
        response_len = response_row.shape[0]
        prompt_len = teacher_row.shape[0] - response_len
        if prompt_len <= 0:
            raise ValueError(
                f"Teacher sequence must contain a non-empty prompt: sample={sample_idx}, "
                f"teacher_len={teacher_row.shape[0]}, response_len={response_len}."
            )
        if response_len > 0 and not torch.equal(teacher_row[-response_len:].cpu(), response_row.cpu()):
            raise ValueError(f"Teacher and student response token IDs differ for sample {sample_idx}.")
        if topk_row.shape[0] != response_len:
            raise ValueError(
                f"Student top-k length mismatch for sample {sample_idx}: "
                f"topk_len={topk_row.shape[0]}, response_len={response_len}."
            )

        candidates = torch.zeros(
            (teacher_row.shape[0], topk_row.shape[-1]), dtype=topk_row.dtype, device=topk_row.device
        )
        if response_len > 0:
            candidates[prompt_len - 1 : prompt_len - 1 + response_len] = topk_row
        full_loss_mask = torch.zeros(teacher_row.shape[0], dtype=mask_row.dtype, device=mask_row.device)
        full_loss_mask[prompt_len:] = mask_row

        prompts.append(teacher_row[:prompt_len])
        candidate_rows.append(candidates)
        position_rows.append(torch.arange(teacher_row.shape[0], dtype=torch.long, device=teacher_row.device))
        loss_mask_rows.append(full_loss_mask)

    return TensorDict(
        {
            "prompts": torch.nested.as_nested_tensor(prompts, layout=torch.jagged),
            "responses": torch.nested.as_nested_tensor(response_rows, layout=torch.jagged),
            "response_mask": torch.nested.as_nested_tensor(mask_rows, layout=torch.jagged),
            "loss_mask": torch.nested.as_nested_tensor(loss_mask_rows, layout=torch.jagged),
            "input_ids": torch.nested.as_nested_tensor(teacher_rows, layout=torch.jagged),
            "position_ids": torch.nested.as_nested_tensor(position_rows, layout=torch.jagged),
            "distillation_topk_ids": torch.nested.as_nested_tensor(candidate_rows, layout=torch.jagged),
        },
        batch_size=[len(teacher_rows)],
    )


def build_teacher_sampled_token_scoring_batch(data: TensorDict) -> TensorDict:
    """Build DAG-conditioned inputs for full-normalized sampled-token scoring."""
    teacher_data = build_teacher_topk_scoring_batch(data, data["responses"].unsqueeze(-1))
    teacher_data.pop("distillation_topk_ids")
    return teacher_data


def align_teacher_topk_to_student(
    data: TensorDict,
    response_topk_ids: torch.Tensor,
    response_topk_log_probs: torch.Tensor,
    pad_token_id: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Place response teacher scores on the student's causal-LM sequence layout."""
    response_lengths = _response_lengths(data)
    ids_rows = _rows(response_topk_ids, response_lengths)
    logprob_rows = _rows(response_topk_log_probs, response_lengths)
    input_ids = data["input_ids"]

    if input_ids.is_nested:
        student_rows = _rows(input_ids)
        response_rows = _rows(data["responses"], response_lengths)
        aligned_ids = []
        aligned_logprobs = []
        for student_row, response_row, ids_row, logprob_row in zip(
            student_rows, response_rows, ids_rows, logprob_rows, strict=True
        ):
            response_len = response_row.shape[0]
            prompt_len = student_row.shape[0] - response_len
            ids = torch.full(
                (student_row.shape[0], ids_row.shape[-1]),
                pad_token_id,
                dtype=ids_row.dtype,
                device=ids_row.device,
            )
            logprobs = torch.zeros(
                (student_row.shape[0], logprob_row.shape[-1]),
                dtype=logprob_row.dtype,
                device=logprob_row.device,
            )
            if response_len > 0:
                ids[prompt_len - 1 : prompt_len - 1 + response_len] = ids_row
                logprobs[prompt_len - 1 : prompt_len - 1 + response_len] = logprob_row
            aligned_ids.append(ids)
            aligned_logprobs.append(logprobs)
        return (
            torch.nested.as_nested_tensor(aligned_ids, layout=torch.jagged),
            torch.nested.as_nested_tensor(aligned_logprobs, layout=torch.jagged),
        )

    batch_size, sequence_width = input_ids.shape
    prompt_width = data["prompts"].shape[1]
    topk = response_topk_ids.shape[-1]
    aligned_ids = torch.full(
        (batch_size, sequence_width, topk),
        pad_token_id,
        dtype=response_topk_ids.dtype,
        device=response_topk_ids.device,
    )
    aligned_logprobs = torch.zeros(
        (batch_size, sequence_width, topk),
        dtype=response_topk_log_probs.dtype,
        device=response_topk_log_probs.device,
    )
    for sample_idx, response_len_tensor in enumerate(response_lengths):
        response_len = int(response_len_tensor.item())
        if response_len > 0:
            stop = prompt_width - 1 + response_len
            aligned_ids[sample_idx, prompt_width - 1 : stop] = ids_rows[sample_idx]
            aligned_logprobs[sample_idx, prompt_width - 1 : stop] = logprob_rows[sample_idx]
    return aligned_ids, aligned_logprobs
