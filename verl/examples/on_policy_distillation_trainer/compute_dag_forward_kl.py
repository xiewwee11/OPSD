#!/usr/bin/env python3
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
"""Compute compact per-token teacher-top-k forward KL records for fixed student rollouts.

The input must be a parquet file produced by ``prepare_math_dag_opd_data.py``.
For every row, the student samples one response from ``prompt``. At every
response position, the DAG-conditioned teacher selects its top-k tokens under
``teacher_prompt``. The student then scores those same token IDs under the
student prompt. Both log-probability sets use the full vocabulary normalizer,
matching ``loss_mode=forward_kl_topk``::

    d_i_mean = mean_t(max(0, sum_j p_teacher(j) *
                                (log p_teacher(j) - log p_student(j))))

The top-k distributions are not renormalized, so the raw truncated sum can be
negative. The output retains the raw aggregates and the per-token values
clamped to zero by the training loss collector. To avoid unnecessarily large
records, candidate-level teacher/student details are limited to
``--detail-topk`` (eight by default), while the KL itself is still computed on
the full ``--topk`` support. Student rollout, teacher scoring, and student
scoring run in separate spawned processes so the models do not need to reside
in GPU memory at the same time.
"""

from __future__ import annotations

import argparse
import math
import multiprocessing as mp
import os
import tempfile
from pathlib import Path
from typing import Any

import pandas as pd
from transformers import AutoTokenizer

try:
    from .compute_dag_reverse_kl import (
        build_llm,
        build_scoring_model,
        normalize_messages,
        problem_from_row,
        tokenize_chat,
        tokenizer_fingerprint,
    )
except ImportError:
    from compute_dag_reverse_kl import (  # type: ignore[no-redef]
        build_llm,
        build_scoring_model,
        normalize_messages,
        problem_from_row,
        tokenize_chat,
        tokenizer_fingerprint,
    )


def _prediction_components(
    model: Any,
    sequence_ids: list[int],
    prompt_length: int,
    response_length: int,
):
    """Return response prediction states and the model output projection."""
    import torch

    if prompt_length <= 0:
        raise ValueError(f"prompt_length must be positive, got {prompt_length}.")
    if response_length <= 0:
        raise ValueError("Cannot score an empty response.")
    if len(sequence_ids) != prompt_length + response_length:
        raise ValueError(
            "Scoring sequence must contain exactly prompt plus response tokens: "
            f"sequence={len(sequence_ids)}, prompt={prompt_length}, response={response_length}."
        )

    device = next(model.parameters()).device
    input_ids = torch.tensor(sequence_ids, dtype=torch.long, device=device).unsqueeze(0)
    attention_mask = torch.ones_like(input_ids)
    base_model_prefix = getattr(model, "base_model_prefix", None)
    backbone = getattr(model, base_model_prefix, None) if base_model_prefix else None
    if backbone is None or backbone is model:
        raise NotImplementedError(
            f"Could not locate the causal-LM backbone for {type(model).__name__}; "
            "the scorer requires a Hugging Face model with base_model_prefix."
        )
    output_embeddings = model.get_output_embeddings()
    if output_embeddings is None or not hasattr(output_embeddings, "weight"):
        raise NotImplementedError(f"{type(model).__name__} does not expose output embedding weights.")

    with torch.inference_mode():
        outputs = backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
            return_dict=True,
        )
        prediction_hidden = outputs.last_hidden_state[0, prompt_length - 1 : prompt_length - 1 + response_length]
        if prediction_hidden.shape[0] != response_length:
            raise RuntimeError(
                f"Expected {response_length} causal prediction states, got {prediction_hidden.shape[0]}."
            )
    return prediction_hidden, output_embeddings


def _full_vocab_logits(prediction_hidden: Any, output_embeddings: Any, temperature: float):
    import torch

    logits = torch.nn.functional.linear(
        prediction_hidden,
        output_embeddings.weight,
        getattr(output_embeddings, "bias", None),
    ).float()
    return logits / temperature


def teacher_topk_full_vocab_log_probs(
    model: Any,
    sequence_ids: list[int],
    prompt_length: int,
    response_length: int,
    topk: int,
    temperature: float,
    chunk_size: int,
    sampled_token_ids: list[int],
):
    """Score teacher top-k IDs and the sampled response token at each position."""
    import torch

    if temperature <= 0:
        raise ValueError(f"temperature must be positive, got {temperature}.")
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}.")

    prediction_hidden, output_embeddings = _prediction_components(
        model=model,
        sequence_ids=sequence_ids,
        prompt_length=prompt_length,
        response_length=response_length,
    )
    vocab_size = output_embeddings.weight.shape[0]
    if not 0 < topk <= vocab_size:
        raise ValueError(f"topk must be in [1, {vocab_size}], got {topk}.")
    if len(sampled_token_ids) != response_length:
        raise ValueError(
            f"sampled_token_ids must have length {response_length}, got {len(sampled_token_ids)}."
        )
    sampled_tensor = torch.as_tensor(sampled_token_ids, dtype=torch.long)
    if sampled_tensor.min().item() < 0 or sampled_tensor.max().item() >= vocab_size:
        raise ValueError(f"sampled_token_ids contains a token ID outside vocabulary size {vocab_size}.")

    topk_ids_chunks = []
    topk_log_probs_chunks = []
    sampled_log_probs_chunks = []
    with torch.inference_mode():
        for start in range(0, response_length, chunk_size):
            end = min(start + chunk_size, response_length)
            logits = _full_vocab_logits(prediction_hidden[start:end], output_embeddings, temperature)
            log_normalizer = torch.logsumexp(logits, dim=-1, keepdim=True)
            topk_logits, topk_ids = torch.topk(logits, k=topk, dim=-1, sorted=True)
            topk_ids_chunks.append(topk_ids.cpu())
            topk_log_probs_chunks.append((topk_logits - log_normalizer).cpu())
            sampled_ids = sampled_tensor[start:end].to(device=logits.device).unsqueeze(-1)
            sampled_log_probs_chunks.append((torch.gather(logits, dim=-1, index=sampled_ids) - log_normalizer).cpu())

    return (
        torch.cat(topk_ids_chunks, dim=0),
        torch.cat(topk_log_probs_chunks, dim=0),
        torch.cat(sampled_log_probs_chunks, dim=0).squeeze(-1),
    )


def selected_full_vocab_log_probs(
    model: Any,
    sequence_ids: list[int],
    prompt_length: int,
    selected_ids: list[list[int]],
    temperature: float,
    chunk_size: int,
    sampled_token_ids: list[int],
):
    """Score fixed IDs and the sampled response token under the full-vocabulary normalizer."""
    import torch

    if temperature <= 0:
        raise ValueError(f"temperature must be positive, got {temperature}.")
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}.")

    selected_tensor = torch.as_tensor(selected_ids, dtype=torch.long)
    if selected_tensor.ndim != 2:
        raise ValueError(f"selected_ids must have shape [response_length, K], got {tuple(selected_tensor.shape)}.")
    response_length = selected_tensor.shape[0]
    prediction_hidden, output_embeddings = _prediction_components(
        model=model,
        sequence_ids=sequence_ids,
        prompt_length=prompt_length,
        response_length=response_length,
    )
    vocab_size = output_embeddings.weight.shape[0]
    if selected_tensor.numel() == 0:
        raise ValueError("selected_ids must contain at least one token ID per response position.")
    if selected_tensor.min().item() < 0 or selected_tensor.max().item() >= vocab_size:
        raise ValueError(f"selected_ids contains a token ID outside vocabulary size {vocab_size}.")
    if len(sampled_token_ids) != response_length:
        raise ValueError(
            f"sampled_token_ids must have length {response_length}, got {len(sampled_token_ids)}."
        )
    sampled_tensor = torch.as_tensor(sampled_token_ids, dtype=torch.long)
    if sampled_tensor.min().item() < 0 or sampled_tensor.max().item() >= vocab_size:
        raise ValueError(f"sampled_token_ids contains a token ID outside vocabulary size {vocab_size}.")

    selected_log_probs_chunks = []
    sampled_log_probs_chunks = []
    device = prediction_hidden.device
    with torch.inference_mode():
        for start in range(0, response_length, chunk_size):
            end = min(start + chunk_size, response_length)
            logits = _full_vocab_logits(prediction_hidden[start:end], output_embeddings, temperature)
            log_normalizer = torch.logsumexp(logits, dim=-1, keepdim=True)
            ids_chunk = selected_tensor[start:end].to(device=device)
            selected_log_probs_chunks.append((torch.gather(logits, dim=-1, index=ids_chunk) - log_normalizer).cpu())
            sampled_ids = sampled_tensor[start:end].to(device=device).unsqueeze(-1)
            sampled_log_probs_chunks.append((torch.gather(logits, dim=-1, index=sampled_ids) - log_normalizer).cpu())

    return (
        torch.cat(selected_log_probs_chunks, dim=0),
        torch.cat(sampled_log_probs_chunks, dim=0).squeeze(-1),
    )


def compute_forward_kl_topk(
    student_topk_log_probs: Any,
    teacher_topk_log_probs: Any,
    log_prob_min_clamp: float | None,
):
    """Compute raw token-wise forward KL on the teacher-selected support."""
    import torch

    def as_float_matrix(values: Any):
        if hasattr(values, "tolist"):
            values = values.tolist()
        values = [row.tolist() if hasattr(row, "tolist") else row for row in values]
        return torch.as_tensor(values, dtype=torch.float32)

    student = as_float_matrix(student_topk_log_probs)
    teacher = as_float_matrix(teacher_topk_log_probs)
    if student.shape != teacher.shape or student.ndim != 2:
        raise ValueError(
            "Student and teacher top-k log probabilities must have the same [response_length, K] shape, "
            f"got student={tuple(student.shape)} and teacher={tuple(teacher.shape)}."
        )
    if log_prob_min_clamp is not None:
        student = student.clamp_min(log_prob_min_clamp)
        teacher = teacher.clamp_min(log_prob_min_clamp)
    return (teacher.exp() * (teacher - student)).sum(dim=-1)


def select_worker_rows(data: pd.DataFrame, rank: int, world_size: int) -> pd.DataFrame:
    return data.iloc[rank::world_size].copy()


def run_student_rollout(
    args: argparse.Namespace,
    rollout_output: Path,
    rank: int = 0,
    world_size: int = 1,
    visible_device: str | None = None,
) -> None:
    if visible_device is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = visible_device
    from vllm import SamplingParams

    data = pd.read_parquet(args.input)
    missing = {"problem_id", "prompt", "teacher_prompt"} - set(data.columns)
    if missing:
        raise ValueError(f"Input parquet is missing required columns: {sorted(missing)}.")
    if args.limit is not None:
        data = data.iloc[: args.limit].copy()
    if data.empty:
        raise ValueError("Input parquet contains no rows to evaluate.")
    data["_forward_kl_row_index"] = range(len(data))
    data = select_worker_rows(data, rank, world_size)
    data["problem"] = data.apply(problem_from_row, axis=1)

    tokenizer = AutoTokenizer.from_pretrained(args.student_model, trust_remote_code=args.trust_remote_code)
    prompt_token_ids = [
        tokenize_chat(tokenizer, normalize_messages(value, "prompt")) for value in data["prompt"].tolist()
    ]
    llm = build_llm(
        args,
        model=args.student_model,
        tensor_parallel_size=args.student_tensor_parallel_size,
        gpu_memory_utilization=args.student_gpu_memory_utilization,
    )
    sampling_params = SamplingParams(
        max_tokens=args.max_response_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        seed=args.seed,
    )
    response_ids_column = []
    response_tokens_column = []
    response_text_column = []
    for batch_start in range(0, len(prompt_token_ids), args.batch_size):
        batch_prompt_ids = prompt_token_ids[batch_start : batch_start + args.batch_size]
        outputs = llm.generate(
            [{"prompt_token_ids": token_ids} for token_ids in batch_prompt_ids],
            sampling_params=sampling_params,
        )
        if len(outputs) != len(batch_prompt_ids):
            raise ValueError(f"Expected {len(batch_prompt_ids)} student outputs, got {len(outputs)}.")

        for batch_index, output in enumerate(outputs):
            row_index = batch_start + batch_index
            if len(output.outputs) != 1:
                raise ValueError(f"Expected one rollout for row {row_index}, got {len(output.outputs)}.")
            response_ids = [int(token_id) for token_id in output.outputs[0].token_ids]
            if not response_ids:
                raise ValueError(f"Student produced an empty response for row {row_index}.")
            response_ids_column.append(response_ids)
            response_tokens_column.append(tokenizer.convert_ids_to_tokens(response_ids))
            response_text_column.append(tokenizer.decode(response_ids, skip_special_tokens=True))

    data["student_response"] = response_text_column
    data["student_prompt_token_ids"] = prompt_token_ids
    data["student_response_token_ids"] = response_ids_column
    data["student_response_tokens"] = response_tokens_column
    data["response_num_tokens"] = [len(token_ids) for token_ids in response_ids_column]
    data["student_tokenizer_fingerprint"] = tokenizer_fingerprint(tokenizer)
    rollout_output.parent.mkdir(parents=True, exist_ok=True)
    data.to_parquet(rollout_output, index=False)


def _validate_scoring_tokenizer(data: pd.DataFrame, tokenizer: Any) -> None:
    scoring_fingerprint = tokenizer_fingerprint(tokenizer)
    student_fingerprints = set(data["student_tokenizer_fingerprint"].tolist())
    if student_fingerprints != {scoring_fingerprint}:
        raise ValueError(
            "Student and teacher tokenizers do not have identical token-id semantics; "
            "teacher-support forward KL is undefined for this model pair."
        )


def run_teacher_scoring(
    args: argparse.Namespace,
    scoring_input: Path,
    worker_output: Path,
    rank: int = 0,
    world_size: int = 1,
    visible_device: str | None = None,
) -> None:
    if visible_device is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = visible_device

    data = pd.read_parquet(scoring_input)
    required = {
        "teacher_prompt",
        "student_response_token_ids",
        "student_tokenizer_fingerprint",
    }
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Teacher scoring parquet is missing required columns: {sorted(missing)}.")
    data = select_worker_rows(data, rank, world_size)

    tokenizer = AutoTokenizer.from_pretrained(args.teacher_model, trust_remote_code=args.trust_remote_code)
    _validate_scoring_tokenizer(data, tokenizer)
    prompt_ids_column = [
        tokenize_chat(tokenizer, normalize_messages(value, "teacher_prompt"))
        for value in data["teacher_prompt"].tolist()
    ]
    response_ids_column = [
        [int(token_id) for token_id in token_ids] for token_ids in data["student_response_token_ids"].tolist()
    ]

    model = build_scoring_model(args, args.teacher_model)
    teacher_topk_ids_column = []
    teacher_topk_log_probs_column = []
    teacher_sampled_token_logp_column = []
    for row_index, (prompt_ids, response_ids) in enumerate(zip(prompt_ids_column, response_ids_column, strict=True)):
        full_sequence = prompt_ids + response_ids
        if len(full_sequence) > args.max_model_len:
            raise ValueError(
                f"Teacher sequence for row {row_index} has {len(full_sequence)} tokens, "
                f"exceeding --max-model-len={args.max_model_len}."
            )
        topk_ids, topk_log_probs, sampled_token_logp = teacher_topk_full_vocab_log_probs(
            model=model,
            sequence_ids=full_sequence,
            prompt_length=len(prompt_ids),
            response_length=len(response_ids),
            topk=args.topk,
            temperature=args.kl_temperature,
            chunk_size=args.scoring_token_chunk_size,
            sampled_token_ids=response_ids,
        )
        teacher_topk_ids_column.append(topk_ids.tolist())
        teacher_topk_log_probs_column.append(topk_log_probs.tolist())
        teacher_sampled_token_logp_column.append(sampled_token_logp.tolist())

    data["teacher_topk_token_ids"] = teacher_topk_ids_column
    data["teacher_topk_log_probs"] = teacher_topk_log_probs_column
    data["teacher_sampled_token_logp"] = teacher_sampled_token_logp_column
    worker_output.parent.mkdir(parents=True, exist_ok=True)
    data.to_parquet(worker_output, index=False)


def run_student_scoring(
    args: argparse.Namespace,
    scoring_input: Path,
    worker_output: Path,
    rank: int = 0,
    world_size: int = 1,
    visible_device: str | None = None,
) -> None:
    if visible_device is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = visible_device

    data = pd.read_parquet(scoring_input)
    required = {
        "student_prompt_token_ids",
        "student_response_token_ids",
        "student_tokenizer_fingerprint",
        "teacher_topk_token_ids",
        "teacher_topk_log_probs",
    }
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Student scoring parquet is missing required columns: {sorted(missing)}.")
    data = select_worker_rows(data, rank, world_size)

    tokenizer = AutoTokenizer.from_pretrained(args.student_model, trust_remote_code=args.trust_remote_code)
    _validate_scoring_tokenizer(data, tokenizer)
    prompt_ids_column = [
        [int(token_id) for token_id in token_ids] for token_ids in data["student_prompt_token_ids"].tolist()
    ]
    response_ids_column = [
        [int(token_id) for token_id in token_ids] for token_ids in data["student_response_token_ids"].tolist()
    ]
    teacher_topk_ids_column = [
        [[int(token_id) for token_id in row] for row in topk_rows]
        for topk_rows in data["teacher_topk_token_ids"].tolist()
    ]

    model = build_scoring_model(args, args.student_model)
    student_topk_log_probs_column = []
    student_sampled_token_logp_column = []
    for row_index, (prompt_ids, response_ids, teacher_topk_ids) in enumerate(
        zip(prompt_ids_column, response_ids_column, teacher_topk_ids_column, strict=True)
    ):
        full_sequence = prompt_ids + response_ids
        if len(full_sequence) > args.max_model_len:
            raise ValueError(
                f"Student sequence for row {row_index} has {len(full_sequence)} tokens, "
                f"exceeding --max-model-len={args.max_model_len}."
            )
        if len(teacher_topk_ids) != len(response_ids):
            raise ValueError(
                f"Teacher top-k/response length mismatch for row {row_index}: "
                f"{len(teacher_topk_ids)} top-k rows versus {len(response_ids)} response tokens."
            )
        student_topk_log_probs, student_sampled_token_logp = selected_full_vocab_log_probs(
            model=model,
            sequence_ids=full_sequence,
            prompt_length=len(prompt_ids),
            selected_ids=teacher_topk_ids,
            temperature=args.kl_temperature,
            chunk_size=args.scoring_token_chunk_size,
            sampled_token_ids=response_ids,
        )
        student_topk_log_probs_column.append(student_topk_log_probs.tolist())
        student_sampled_token_logp_column.append(student_sampled_token_logp.tolist())

    token_forward_kl_column = []
    raw_sum_column = []
    raw_mean_column = []
    d_i_sum_column = []
    d_i_mean_column = []
    for student_log_probs, teacher_log_probs in zip(
        student_topk_log_probs_column,
        data["teacher_topk_log_probs"].tolist(),
        strict=True,
    ):
        token_forward_kl_raw = compute_forward_kl_topk(
            student_topk_log_probs=student_log_probs,
            teacher_topk_log_probs=teacher_log_probs,
            log_prob_min_clamp=args.log_prob_min_clamp,
        )
        token_forward_kl = token_forward_kl_raw.clamp_min(0.0)
        raw_values = token_forward_kl_raw.tolist()
        values = token_forward_kl.tolist()
        raw_sum = math.fsum(raw_values)
        d_i_sum = math.fsum(values)
        token_forward_kl_column.append(values)
        raw_sum_column.append(raw_sum)
        raw_mean_column.append(raw_sum / len(raw_values))
        d_i_sum_column.append(d_i_sum)
        d_i_mean_column.append(d_i_sum / len(values))

    detail_topk = args.detail_topk
    teacher_detail_ids = [
        [candidates[:detail_topk] for candidates in positions] for positions in teacher_topk_ids_column
    ]
    teacher_detail_tokens = [
        [
            [
                tokenizer.decode(
                    [token_id],
                    skip_special_tokens=False,
                    clean_up_tokenization_spaces=False,
                )
                for token_id in candidates
            ]
            for candidates in positions
        ]
        for positions in teacher_detail_ids
    ]
    teacher_detail_log_probs = [
        [candidates[:detail_topk] for candidates in positions]
        for positions in data["teacher_topk_log_probs"].tolist()
    ]
    student_detail_log_probs = [
        [candidates[:detail_topk] for candidates in positions] for positions in student_topk_log_probs_column
    ]
    sampled_token_in_teacher_detail = [
        [sampled_id in top_ids for sampled_id, top_ids in zip(response_ids, detail_ids, strict=True)]
        for response_ids, detail_ids in zip(response_ids_column, teacher_detail_ids, strict=True)
    ]

    # Build the final record explicitly so bulky prompts, DAG metadata, full
    # top-k details, and diagnostic masses never reach the output JSONL.
    detail_suffix = f"top{detail_topk}"
    kl_suffix = f"top{args.topk}"
    data = pd.DataFrame(
        {
            "_forward_kl_row_index": data["_forward_kl_row_index"].tolist(),
            "problem_id": data["problem_id"].tolist(),
            "problem": data["problem"].tolist(),
            "student_response": data["student_response"].tolist(),
            "student_response_token_ids": response_ids_column,
            "student_response_tokens": data["student_response_tokens"].tolist(),
            "teacher_sampled_token_logp": data["teacher_sampled_token_logp"].tolist(),
            "student_sampled_token_logp": student_sampled_token_logp_column,
            f"sampled_token_in_teacher_{detail_suffix}": sampled_token_in_teacher_detail,
            f"teacher_{detail_suffix}_token_ids": teacher_detail_ids,
            f"teacher_{detail_suffix}_tokens": teacher_detail_tokens,
            f"teacher_{detail_suffix}_log_probs": teacher_detail_log_probs,
            f"student_log_probs_on_teacher_{detail_suffix}": student_detail_log_probs,
            f"token_forward_kl_{kl_suffix}": token_forward_kl_column,
            f"forward_kl_{kl_suffix}_raw_sum": raw_sum_column,
            f"forward_kl_{kl_suffix}_raw_mean": raw_mean_column,
            f"forward_kl_{kl_suffix}_sum": d_i_sum_column,
            f"forward_kl_{kl_suffix}_mean": d_i_mean_column,
        }
    )

    worker_output.parent.mkdir(parents=True, exist_ok=True)
    data.to_parquet(worker_output, index=False)


def visible_devices(num_workers: int) -> list[str]:
    configured = os.environ.get("CUDA_VISIBLE_DEVICES")
    devices = configured.split(",") if configured else [str(index) for index in range(num_workers)]
    if len(devices) < num_workers:
        raise ValueError(
            f"Requested {num_workers} GPU workers, but CUDA_VISIBLE_DEVICES exposes only {len(devices)} devices."
        )
    return devices[:num_workers]


def run_workers(target: Any, worker_args: list[tuple[Any, ...]]) -> None:
    context = mp.get_context("spawn")
    processes = [context.Process(target=target, args=args) for args in worker_args]
    for process in processes:
        process.start()
    for process in processes:
        process.join()
    failures = [(rank, process.exitcode) for rank, process in enumerate(processes) if process.exitcode != 0]
    if failures:
        raise RuntimeError(f"Evaluation workers failed: {failures}.")


def merge_parquet_shards(shard_paths: list[Path], output: Path, jsonl: bool) -> None:
    data = pd.concat([pd.read_parquet(path) for path in shard_paths], ignore_index=True)
    data = data.sort_values("_forward_kl_row_index").reset_index(drop=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    if jsonl:
        data = data.drop(columns="_forward_kl_row_index")
        data.to_json(output, orient="records", lines=True, force_ascii=False, double_precision=15)
    else:
        data.to_parquet(output, index=False)


def parquet_num_rows(path: Path) -> int:
    import pyarrow.parquet as pq

    return pq.ParquetFile(path).metadata.num_rows


def run_parallel_evaluation(args: argparse.Namespace, rollout_output: Path, temp_dir: Path) -> None:
    num_rows = parquet_num_rows(args.input)
    if args.limit is not None:
        num_rows = min(num_rows, args.limit)
    if num_rows == 0:
        raise ValueError("Input parquet contains no rows to evaluate.")
    num_workers = min(args.num_gpus, num_rows)
    devices = visible_devices(num_workers) if num_workers > 1 else [None]

    rollout_shards = [temp_dir / f"rollout_rank_{rank}.parquet" for rank in range(num_workers)]
    run_workers(
        run_student_rollout,
        [(args, rollout_shards[rank], rank, num_workers, devices[rank]) for rank in range(num_workers)],
    )
    merge_parquet_shards(rollout_shards, rollout_output, jsonl=False)

    teacher_shards = [temp_dir / f"teacher_rank_{rank}.parquet" for rank in range(num_workers)]
    run_workers(
        run_teacher_scoring,
        [(args, rollout_output, teacher_shards[rank], rank, num_workers, devices[rank]) for rank in range(num_workers)],
    )
    teacher_scoring_output = temp_dir / "teacher_scored.parquet"
    merge_parquet_shards(teacher_shards, teacher_scoring_output, jsonl=False)

    student_shards = [temp_dir / f"student_rank_{rank}.parquet" for rank in range(num_workers)]
    run_workers(
        run_student_scoring,
        [
            (args, teacher_scoring_output, student_shards[rank], rank, num_workers, devices[rank])
            for rank in range(num_workers)
        ],
    )
    merge_parquet_shards(student_shards, args.output, jsonl=True)


def optional_float(value: str) -> float | None:
    if value.lower() in {"none", "null"}:
        return None
    return float(value)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="DAG OPD training parquet.")
    parser.add_argument(
        "--output", required=True, type=Path, help="Output JSONL containing per-token teacher-top-k forward KL."
    )
    parser.add_argument("--student-model", required=True, help="Student Hugging Face model path or name.")
    parser.add_argument("--teacher-model", required=True, help="Teacher Hugging Face model path or name.")
    parser.add_argument("--student-tensor-parallel-size", type=int, default=1)
    parser.add_argument("--student-gpu-memory-utilization", type=float, default=0.95)
    parser.add_argument("--max-model-len", type=int, default=24576, help="Rollout and scoring context limit.")
    parser.add_argument("--max-response-tokens", type=int, default=16384)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--topk", type=int, default=32, help="Teacher-selected support size.")
    parser.add_argument(
        "--detail-topk",
        type=int,
        default=8,
        help="Number of highest-ranked teacher candidates retained in the compact output.",
    )
    parser.add_argument("--kl-temperature", type=float, default=1.0)
    parser.add_argument(
        "--log-prob-min-clamp",
        type=optional_float,
        default=-10.0,
        help="Minimum log probability used by forward_kl_topk; pass 'none' to disable.",
    )
    parser.add_argument(
        "--scoring-token-chunk-size",
        type=int,
        default=64,
        help="Response positions per full-vocabulary scoring chunk.",
    )
    parser.add_argument("--attn-implementation", default="sdpa")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dtype", default="bfloat16", help="vLLM and Hugging Face model dtype.")
    parser.add_argument("--num-gpus", type=int, default=6, help="Number of independent single-node GPU replicas.")
    parser.add_argument("--max-num-seqs", type=int, default=16, help="Maximum active vLLM sequences per replica.")
    parser.add_argument("--enable-prefix-caching", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--limit", type=int, help="Evaluate only the first N rows.")
    parser.add_argument("--batch-size", type=int, default=128, help="Number of vLLM requests submitted at once.")
    parser.add_argument(
        "--rollout-output",
        type=Path,
        help="Optional path at which to retain the intermediate student rollout parquet.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    positive_args = {
        "limit": args.limit,
        "max_response_tokens": args.max_response_tokens,
        "max_model_len": args.max_model_len,
        "topk": args.topk,
        "detail_topk": args.detail_topk,
        "kl_temperature": args.kl_temperature,
        "scoring_token_chunk_size": args.scoring_token_chunk_size,
        "batch_size": args.batch_size,
        "num_gpus": args.num_gpus,
        "max_num_seqs": args.max_num_seqs,
    }
    for name, value in positive_args.items():
        if value is not None and value <= 0:
            raise ValueError(f"--{name.replace('_', '-')} must be positive, got {value}.")
    if args.detail_topk > args.topk:
        raise ValueError(
            f"--detail-topk must not exceed --topk, got detail_topk={args.detail_topk}, topk={args.topk}."
        )
    if args.num_gpus > 1 and args.student_tensor_parallel_size != 1:
        raise ValueError("--num-gpus > 1 uses independent replicas and requires student tensor parallel size 1.")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.rollout_output is not None:
        with tempfile.TemporaryDirectory(prefix="dag_forward_kl_", dir=args.output.parent) as temp_dir:
            run_parallel_evaluation(args, args.rollout_output, Path(temp_dir))
        print(f"Wrote per-token forward KL estimates to {args.output}")
        return

    with tempfile.TemporaryDirectory(prefix="dag_forward_kl_", dir=args.output.parent) as temp_dir:
        rollout_output = Path(temp_dir) / "student_rollouts.parquet"
        run_parallel_evaluation(args, rollout_output, Path(temp_dir))
    print(f"Wrote per-token forward KL estimates to {args.output}")


if __name__ == "__main__":
    main()
