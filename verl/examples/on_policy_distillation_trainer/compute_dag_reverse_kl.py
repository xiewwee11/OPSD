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
"""Compute per-token k1 PG-OPD diagnostics against a DAG-conditioned teacher.

The input must be a parquet file produced by ``prepare_math_dag_opd_data.py``.
For every row, the student samples one response from ``prompt``. The teacher
then scores the student's top-k candidate tokens and selects its own top-k at
every response position under ``teacher_prompt``. The student also scores the
teacher-selected support. Retained log probabilities use the full-vocabulary
normalizer. The primary per-token metric matches k1 policy-gradient OPD::

    token_k1[t] = clamp(log p_student(a_t)) - clamp(log p_teacher(a_t))

The bidirectional top-k fields are diagnostics and do not participate in the
k1 policy-gradient objective.

Student rollout, student scoring, and teacher scoring run in separate spawned
processes so the models do not need to reside in GPU memory at the same time.
The output also retains the student's decoded response.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd
from transformers import AutoTokenizer


def normalize_messages(value: Any, column: str) -> list[dict[str, Any]]:
    """Normalize a parquet cell containing chat messages to a Python list."""
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, Mapping):
        value = [value]
    if not isinstance(value, Sequence) or isinstance(value, str | bytes):
        raise TypeError(f"Column {column!r} must contain a sequence of chat messages, got {type(value).__name__}.")

    messages = []
    for message in value:
        if hasattr(message, "item"):
            message = message.item()
        if not isinstance(message, Mapping):
            raise TypeError(f"Each entry in column {column!r} must be a mapping, got {type(message).__name__}.")
        messages.append(dict(message))
    if not messages:
        raise ValueError(f"Column {column!r} contains an empty chat prompt.")
    return messages


def tokenize_chat(tokenizer: Any, messages: list[dict[str, Any]]) -> list[int]:
    token_ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
    if hasattr(token_ids, "tolist"):
        token_ids = token_ids.tolist()
    if token_ids and isinstance(token_ids[0], list):
        if len(token_ids) != 1:
            raise ValueError(f"Expected one tokenized prompt, got batch size {len(token_ids)}.")
        token_ids = token_ids[0]
    return [int(token_id) for token_id in token_ids]


def tokenizer_fingerprint(tokenizer: Any) -> str:
    """Fingerprint token-id semantics required by fixed-support scoring."""
    serialized = json.dumps(tokenizer.get_vocab(), ensure_ascii=True, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def build_llm(
    args: argparse.Namespace,
    model: str,
    tensor_parallel_size: int,
    gpu_memory_utilization: float,
):
    from vllm import LLM

    kwargs = {
        "model": model,
        "tensor_parallel_size": tensor_parallel_size,
        "gpu_memory_utilization": gpu_memory_utilization,
        "trust_remote_code": args.trust_remote_code,
        "dtype": args.dtype,
        "seed": args.seed,
        "enable_prefix_caching": args.enable_prefix_caching,
        "max_num_seqs": args.max_num_seqs,
        "max_logprobs": args.topk,
    }
    if args.max_model_len is not None:
        kwargs["max_model_len"] = args.max_model_len
    return LLM(**kwargs)


def build_scoring_model(args: argparse.Namespace, model_path: str):
    import torch
    from transformers import AutoModelForCausalLM

    if not torch.cuda.is_available():
        raise RuntimeError("Selected-token scoring requires a CUDA device.")
    torch_dtype = "auto" if args.dtype == "auto" else getattr(torch, args.dtype)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        trust_remote_code=args.trust_remote_code,
        torch_dtype=torch_dtype,
        attn_implementation=args.attn_implementation,
        low_cpu_mem_usage=True,
    )
    return model.eval().to("cuda")


def _prediction_components(
    model: Any,
    sequence_ids: list[int],
    prompt_length: int,
):
    """Return response prediction states and the model output projection."""
    import torch

    if prompt_length <= 0:
        raise ValueError(f"prompt_length must be positive, got {prompt_length}.")
    response_length = len(sequence_ids) - prompt_length
    if response_length <= 0:
        raise ValueError("Cannot score an empty response.")

    device = next(model.parameters()).device
    input_ids = torch.tensor(sequence_ids, dtype=torch.long, device=device).unsqueeze(0)
    attention_mask = torch.ones_like(input_ids)
    base_model_prefix = getattr(model, "base_model_prefix", None)
    backbone = getattr(model, base_model_prefix, None) if base_model_prefix else None
    if backbone is None or backbone is model:
        raise NotImplementedError(
            f"Could not locate the causal-LM backbone for {type(model).__name__}; "
            "the selected-token scorer currently requires a Hugging Face model with base_model_prefix."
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
        hidden_states = outputs.last_hidden_state
        prediction_hidden = hidden_states[0, prompt_length - 1 : prompt_length - 1 + response_length]
        if prediction_hidden.shape[0] != response_length:
            raise RuntimeError(
                f"Expected {response_length} causal prediction states, got {prediction_hidden.shape[0]}."
            )

    return prediction_hidden, output_embeddings


def _full_vocab_logits(prediction_hidden: Any, output_embeddings: Any, temperature: float):
    import torch

    return torch.nn.functional.linear(
        prediction_hidden,
        output_embeddings.weight,
        getattr(output_embeddings, "bias", None),
    ).float() / temperature


def teacher_bidirectional_log_probs(
    model: Any,
    sequence_ids: list[int],
    prompt_length: int,
    student_topk_ids: list[list[int]],
    sampled_token_ids: list[int],
    topk: int,
    temperature: float,
    sampled_temperature: float,
    chunk_size: int,
):
    """Return teacher log-probs on student support plus teacher full-vocab top-k."""
    import torch

    if temperature <= 0:
        raise ValueError(f"temperature must be positive, got {temperature}.")
    if sampled_temperature <= 0:
        raise ValueError(f"sampled_temperature must be positive, got {sampled_temperature}.")
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}.")
    selected = torch.as_tensor(student_topk_ids, dtype=torch.long)
    if selected.ndim != 2 or selected.shape[1] != topk:
        raise ValueError(f"student_topk_ids must have shape [response_length, {topk}], got {tuple(selected.shape)}.")

    prediction_hidden, output_embeddings = _prediction_components(model, sequence_ids, prompt_length)
    vocab_size = output_embeddings.weight.shape[0]
    if not 0 < topk <= vocab_size:
        raise ValueError(f"topk must be in [1, {vocab_size}], got {topk}.")
    if selected.numel() == 0 or selected.min().item() < 0 or selected.max().item() >= vocab_size:
        raise ValueError("student_topk_ids contains an invalid vocabulary ID.")
    sampled = torch.as_tensor(sampled_token_ids, dtype=torch.long)
    if sampled.shape != (selected.shape[0],):
        raise ValueError(f"sampled_token_ids must have shape ({selected.shape[0]},), got {tuple(sampled.shape)}.")
    if sampled.min().item() < 0 or sampled.max().item() >= vocab_size:
        raise ValueError("sampled_token_ids contains an invalid vocabulary ID.")

    teacher_on_student_chunks = []
    teacher_topk_ids_chunks = []
    teacher_topk_log_probs_chunks = []
    teacher_sampled_log_probs_chunks = []
    with torch.inference_mode():
        for start in range(0, selected.shape[0], chunk_size):
            end = min(start + chunk_size, selected.shape[0])
            raw_logits = _full_vocab_logits(prediction_hidden[start:end], output_embeddings, 1.0)
            logits = raw_logits / temperature
            log_z = torch.logsumexp(logits, dim=-1, keepdim=True)
            selected_chunk = selected[start:end].to(logits.device)
            teacher_on_student_chunks.append((torch.gather(logits, -1, selected_chunk) - log_z).cpu())
            topk_logits, topk_ids = torch.topk(logits, k=topk, dim=-1, sorted=True)
            teacher_topk_ids_chunks.append(topk_ids.cpu())
            teacher_topk_log_probs_chunks.append((topk_logits - log_z).cpu())
            sampled_logits = raw_logits / sampled_temperature
            sampled_log_z = torch.logsumexp(sampled_logits, dim=-1, keepdim=True)
            sampled_chunk = sampled[start:end].to(sampled_logits.device).unsqueeze(-1)
            teacher_sampled_log_probs_chunks.append(
                (torch.gather(sampled_logits, -1, sampled_chunk) - sampled_log_z).squeeze(-1).cpu()
            )

    return (
        torch.cat(teacher_on_student_chunks),
        torch.cat(teacher_topk_ids_chunks),
        torch.cat(teacher_topk_log_probs_chunks),
        torch.cat(teacher_sampled_log_probs_chunks),
    )


def student_bidirectional_log_probs(
    model: Any,
    sequence_ids: list[int],
    prompt_length: int,
    student_topk_ids: list[list[int]],
    teacher_topk_ids: list[list[int]],
    sampled_token_ids: list[int],
    temperature: float,
    sampled_temperature: float,
    chunk_size: int,
):
    """Score student- and teacher-selected supports with the full-vocabulary normalizer."""
    import torch

    if temperature <= 0:
        raise ValueError(f"temperature must be positive, got {temperature}.")
    if sampled_temperature <= 0:
        raise ValueError(f"sampled_temperature must be positive, got {sampled_temperature}.")
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}.")
    student_ids = torch.as_tensor(student_topk_ids, dtype=torch.long)
    teacher_ids = torch.as_tensor(teacher_topk_ids, dtype=torch.long)
    if student_ids.shape != teacher_ids.shape or student_ids.ndim != 2:
        raise ValueError(
            "Student and teacher supports must have the same [response_length, K] shape, "
            f"got student={tuple(student_ids.shape)} and teacher={tuple(teacher_ids.shape)}."
        )

    prediction_hidden, output_embeddings = _prediction_components(model, sequence_ids, prompt_length)
    vocab_size = output_embeddings.weight.shape[0]
    for name, ids in (("student_topk_ids", student_ids), ("teacher_topk_ids", teacher_ids)):
        if ids.numel() == 0 or ids.min().item() < 0 or ids.max().item() >= vocab_size:
            raise ValueError(f"{name} contains an invalid vocabulary ID.")
    sampled = torch.as_tensor(sampled_token_ids, dtype=torch.long)
    if sampled.shape != (student_ids.shape[0],):
        raise ValueError(f"sampled_token_ids must have shape ({student_ids.shape[0]},), got {tuple(sampled.shape)}.")
    if sampled.min().item() < 0 or sampled.max().item() >= vocab_size:
        raise ValueError("sampled_token_ids contains an invalid vocabulary ID.")

    student_on_student_chunks = []
    student_on_teacher_chunks = []
    student_sampled_log_probs_chunks = []
    with torch.inference_mode():
        for start in range(0, student_ids.shape[0], chunk_size):
            end = min(start + chunk_size, student_ids.shape[0])
            raw_logits = _full_vocab_logits(prediction_hidden[start:end], output_embeddings, 1.0)
            logits = raw_logits / temperature
            log_z = torch.logsumexp(logits, dim=-1, keepdim=True)
            student_chunk = student_ids[start:end].to(logits.device)
            teacher_chunk = teacher_ids[start:end].to(logits.device)
            student_on_student_chunks.append((torch.gather(logits, -1, student_chunk) - log_z).cpu())
            student_on_teacher_chunks.append((torch.gather(logits, -1, teacher_chunk) - log_z).cpu())
            sampled_logits = raw_logits / sampled_temperature
            sampled_log_z = torch.logsumexp(sampled_logits, dim=-1, keepdim=True)
            sampled_chunk = sampled[start:end].to(sampled_logits.device).unsqueeze(-1)
            student_sampled_log_probs_chunks.append(
                (torch.gather(sampled_logits, -1, sampled_chunk) - sampled_log_z).squeeze(-1).cpu()
            )

    return (
        torch.cat(student_on_student_chunks),
        torch.cat(student_on_teacher_chunks),
        torch.cat(student_sampled_log_probs_chunks),
    )


def compute_token_k1(
    student_sampled_log_probs: Any,
    teacher_sampled_log_probs: Any,
    log_prob_min_clamp: float | None,
):
    """Compute the sampled-token k1 signal used by policy-gradient OPD."""
    import torch

    student = torch.as_tensor(student_sampled_log_probs, dtype=torch.float32)
    teacher = torch.as_tensor(teacher_sampled_log_probs, dtype=torch.float32)
    if student.shape != teacher.shape or student.ndim != 1:
        raise ValueError(
            "Student and teacher sampled-token log probabilities must have the same [response_length] shape, "
            f"got student={tuple(student.shape)} and teacher={tuple(teacher.shape)}."
        )
    if log_prob_min_clamp is not None:
        student = student.clamp_min(log_prob_min_clamp)
        teacher = teacher.clamp_min(log_prob_min_clamp)
    return student - teacher


def problem_from_row(row: pd.Series) -> str:
    if "problem" in row and isinstance(row["problem"], str) and row["problem"].strip():
        return row["problem"]
    if "problem_text" in row and isinstance(row["problem_text"], str) and row["problem_text"].strip():
        return row["problem_text"]

    messages = normalize_messages(row["prompt"], "prompt")
    for message in reversed(messages):
        if message.get("role") == "user" and isinstance(message.get("content"), str):
            return message["content"]
    raise ValueError("Could not derive a problem string from problem, problem_text, or prompt.")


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

    from verl.workers.rollout.utils import extract_ranked_topk_token_ids

    data = pd.read_parquet(args.input)
    missing = {"prompt", "teacher_prompt"} - set(data.columns)
    if missing:
        raise ValueError(f"Input parquet is missing required columns: {sorted(missing)}.")
    if args.limit is not None:
        data = data.iloc[: args.limit].copy()
    if data.empty:
        raise ValueError("Input parquet contains no rows to evaluate.")
    data["_reverse_kl_row_index"] = range(len(data))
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
        logprobs=args.topk,
        seed=args.seed,
    )
    response_ids_column = []
    student_topk_ids_column = []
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
            sample = output.outputs[0]
            response_ids = [int(token_id) for token_id in sample.token_ids]
            if not response_ids:
                raise ValueError(f"Student produced an empty response for row {row_index}.")
            if sample.logprobs is None or len(sample.logprobs) != len(response_ids):
                actual = None if sample.logprobs is None else len(sample.logprobs)
                raise ValueError(f"Expected {len(response_ids)} student top-k entries, got {actual}.")
            response_ids_column.append(response_ids)
            student_topk_ids_column.append(extract_ranked_topk_token_ids(sample.logprobs, args.topk))
            response_tokens_column.append(tokenizer.convert_ids_to_tokens(response_ids))
            response_text_column.append(tokenizer.decode(response_ids, skip_special_tokens=True))

    data["student_response"] = response_text_column
    data["student_prompt_token_ids"] = prompt_token_ids
    data["student_response_token_ids"] = response_ids_column
    data["student_response_tokens"] = response_tokens_column
    data["student_topk_ids"] = student_topk_ids_column
    data["response_num_tokens"] = [len(token_ids) for token_ids in response_ids_column]
    data["student_model"] = args.student_model
    data["student_tokenizer_fingerprint"] = tokenizer_fingerprint(tokenizer)
    data["rollout_temperature"] = args.temperature
    data["rollout_top_p"] = args.top_p
    data["rollout_seed"] = args.seed
    data["reverse_kl_topk"] = args.topk
    rollout_output.parent.mkdir(parents=True, exist_ok=True)
    data.to_parquet(rollout_output, index=False)


def _validate_scoring_tokenizer(data: pd.DataFrame, tokenizer: Any) -> None:
    scoring_fingerprint = tokenizer_fingerprint(tokenizer)
    student_fingerprints = set(data["student_tokenizer_fingerprint"].tolist())
    if student_fingerprints != {scoring_fingerprint}:
        raise ValueError(
            "Student and teacher tokenizers do not have identical token-id semantics; "
            "student-support reverse KL is undefined for this model pair."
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
        "student_topk_ids",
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
    student_topk_ids_column = [
        [[int(token_id) for token_id in row] for row in positions]
        for positions in data["student_topk_ids"].tolist()
    ]

    model = build_scoring_model(args, args.teacher_model)
    teacher_on_student_column = []
    teacher_topk_ids_column = []
    teacher_topk_log_probs_column = []
    teacher_sampled_log_probs_column = []
    for row_index, (prompt_ids, response_ids, student_topk_ids) in enumerate(
        zip(prompt_ids_column, response_ids_column, student_topk_ids_column, strict=True)
    ):
        sequence_ids = prompt_ids + response_ids
        if len(sequence_ids) > args.max_model_len:
            raise ValueError(
                f"Teacher sequence for row {row_index} has {len(sequence_ids)} tokens, "
                f"exceeding --max-model-len={args.max_model_len}."
            )
        if len(student_topk_ids) != len(response_ids):
            raise ValueError(
                f"Student top-k/response length mismatch for row {row_index}: "
                f"{len(student_topk_ids)} versus {len(response_ids)}."
            )
        teacher_on_student, teacher_topk_ids, teacher_topk_log_probs, teacher_sampled_log_probs = (
            teacher_bidirectional_log_probs(
                model=model,
                sequence_ids=sequence_ids,
                prompt_length=len(prompt_ids),
                student_topk_ids=student_topk_ids,
                sampled_token_ids=response_ids,
                topk=args.topk,
                temperature=args.kl_temperature,
                sampled_temperature=1.0,
                chunk_size=args.selected_logit_chunk_size,
            )
        )
        teacher_on_student_column.append(teacher_on_student.tolist())
        teacher_topk_ids_column.append(teacher_topk_ids.tolist())
        teacher_topk_log_probs_column.append(teacher_topk_log_probs.tolist())
        teacher_sampled_log_probs_column.append(teacher_sampled_log_probs.tolist())

    data["teacher_log_probs_on_student_topk"] = teacher_on_student_column
    data["teacher_topk_ids"] = teacher_topk_ids_column
    data["teacher_topk_log_probs"] = teacher_topk_log_probs_column
    data["teacher_sampled_token_log_probs"] = teacher_sampled_log_probs_column
    worker_output.parent.mkdir(parents=True, exist_ok=True)
    data.to_parquet(worker_output, index=False)


def _ids_to_tokens(tokenizer: Any, positions: list[list[int]]) -> list[list[str]]:
    return [tokenizer.convert_ids_to_tokens(candidate_ids) for candidate_ids in positions]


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
        "student_topk_ids",
        "teacher_log_probs_on_student_topk",
        "teacher_topk_ids",
        "teacher_topk_log_probs",
        "teacher_sampled_token_log_probs",
        "student_tokenizer_fingerprint",
    }
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Student scoring parquet is missing required columns: {sorted(missing)}.")
    data = select_worker_rows(data, rank, world_size)

    tokenizer = AutoTokenizer.from_pretrained(args.student_model, trust_remote_code=args.trust_remote_code)
    _validate_scoring_tokenizer(data, tokenizer)
    prompt_ids_column = [
        [int(token_id) for token_id in ids] for ids in data["student_prompt_token_ids"].tolist()
    ]
    response_ids_column = [
        [int(token_id) for token_id in ids] for ids in data["student_response_token_ids"].tolist()
    ]
    student_topk_ids_column = [
        [[int(token_id) for token_id in row] for row in positions]
        for positions in data["student_topk_ids"].tolist()
    ]
    teacher_topk_ids_column = [
        [[int(token_id) for token_id in row] for row in positions]
        for positions in data["teacher_topk_ids"].tolist()
    ]

    model = build_scoring_model(args, args.student_model)
    student_topk_log_probs_column = []
    student_on_teacher_column = []
    student_sampled_log_probs_column = []
    for row_index, (prompt_ids, response_ids, student_topk_ids, teacher_topk_ids) in enumerate(
        zip(
            prompt_ids_column,
            response_ids_column,
            student_topk_ids_column,
            teacher_topk_ids_column,
            strict=True,
        )
    ):
        sequence_ids = prompt_ids + response_ids
        if len(sequence_ids) > args.max_model_len:
            raise ValueError(
                f"Student sequence for row {row_index} has {len(sequence_ids)} tokens, "
                f"exceeding --max-model-len={args.max_model_len}."
            )
        if len(student_topk_ids) != len(response_ids) or len(teacher_topk_ids) != len(response_ids):
            raise ValueError(f"Top-k/response length mismatch for row {row_index}.")
        student_topk_log_probs, student_on_teacher, student_sampled_log_probs = student_bidirectional_log_probs(
            model=model,
            sequence_ids=sequence_ids,
            prompt_length=len(prompt_ids),
            student_topk_ids=student_topk_ids,
            teacher_topk_ids=teacher_topk_ids,
            sampled_token_ids=response_ids,
            temperature=args.kl_temperature,
            sampled_temperature=args.temperature,
            chunk_size=args.selected_logit_chunk_size,
        )
        student_topk_log_probs_column.append(student_topk_log_probs.tolist())
        student_on_teacher_column.append(student_on_teacher.tolist())
        student_sampled_log_probs_column.append(student_sampled_log_probs.tolist())

    token_k1_column = [
        compute_token_k1(student_log_probs, teacher_log_probs, args.log_prob_min_clamp).tolist()
        for student_log_probs, teacher_log_probs in zip(
            student_sampled_log_probs_column,
            data["teacher_sampled_token_log_probs"].tolist(),
            strict=True,
        )
    ]
    final_columns = {
        "_reverse_kl_row_index": data["_reverse_kl_row_index"].tolist(),
        "problem": data["problem"].tolist(),
        "student_response": data["student_response"].tolist(),
        "student_response_tokens": data["student_response_tokens"].tolist(),
        "student_topk_tokens": [_ids_to_tokens(tokenizer, positions) for positions in student_topk_ids_column],
        "student_topk_log_probs": student_topk_log_probs_column,
        "teacher_log_probs_on_student_topk": data["teacher_log_probs_on_student_topk"].tolist(),
        "teacher_topk_tokens": [_ids_to_tokens(tokenizer, positions) for positions in teacher_topk_ids_column],
        "teacher_topk_log_probs": data["teacher_topk_log_probs"].tolist(),
        "student_log_probs_on_teacher_topk": student_on_teacher_column,
        "student_sampled_token_log_probs": student_sampled_log_probs_column,
        "teacher_sampled_token_log_probs": data["teacher_sampled_token_log_probs"].tolist(),
        "token_k1": token_k1_column,
    }
    if "problem_id" in data.columns:
        final_columns = {"problem_id": data["problem_id"].tolist(), **final_columns}
    final_data = pd.DataFrame(final_columns)
    worker_output.parent.mkdir(parents=True, exist_ok=True)
    final_data.to_parquet(worker_output, index=False)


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
    data = data.sort_values("_reverse_kl_row_index").reset_index(drop=True)
    if jsonl:
        data = data.drop(columns="_reverse_kl_row_index")
        output.parent.mkdir(parents=True, exist_ok=True)
        data.to_json(output, orient="records", lines=True, force_ascii=False, double_precision=15)
    else:
        output.parent.mkdir(parents=True, exist_ok=True)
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

    student_shards = [temp_dir / f"student_rank_{rank}.parquet" for rank in range(num_workers)]
    run_workers(
        run_student_rollout,
        [(args, student_shards[rank], rank, num_workers, devices[rank]) for rank in range(num_workers)],
    )
    merge_parquet_shards(student_shards, rollout_output, jsonl=False)

    teacher_shards = [temp_dir / f"teacher_rank_{rank}.parquet" for rank in range(num_workers)]
    run_workers(
        run_teacher_scoring,
        [
            (args, rollout_output, teacher_shards[rank], rank, num_workers, devices[rank])
            for rank in range(num_workers)
        ],
    )
    teacher_scoring_output = temp_dir / "teacher_scored.parquet"
    merge_parquet_shards(teacher_shards, teacher_scoring_output, jsonl=False)

    student_scoring_shards = [temp_dir / f"student_scoring_rank_{rank}.parquet" for rank in range(num_workers)]
    run_workers(
        run_student_scoring,
        [
            (args, teacher_scoring_output, student_scoring_shards[rank], rank, num_workers, devices[rank])
            for rank in range(num_workers)
        ],
    )
    merge_parquet_shards(student_scoring_shards, args.output, jsonl=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="DAG OPD training parquet.")
    parser.add_argument(
        "--output", required=True, type=Path, help="Output JSONL containing compact bidirectional top-k details."
    )
    parser.add_argument("--student-model", required=True, help="Student Hugging Face model path or name.")
    parser.add_argument("--teacher-model", required=True, help="Teacher Hugging Face model path or name.")
    parser.add_argument("--student-tensor-parallel-size", type=int, default=1)
    parser.add_argument("--student-gpu-memory-utilization", type=float, default=0.95)
    parser.add_argument("--max-model-len", type=int, default=24576, help="Rollout and scoring context limit.")
    parser.add_argument("--max-response-tokens", type=int, default=16384)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--topk", type=int, default=32, help="Student-selected support size.")
    parser.add_argument("--kl-temperature", type=float, default=1.0)
    parser.add_argument(
        "--log-prob-min-clamp",
        type=float,
        default=-10.0,
        help="Clamp used by reverse_kl_topk before support renormalization.",
    )
    parser.add_argument("--selected-logit-chunk-size", type=int, default=256)
    parser.add_argument("--attn-implementation", default="sdpa")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dtype", default="bfloat16", help="vLLM model dtype.")
    parser.add_argument("--num-gpus", type=int, default=6, help="Number of independent single-node GPU replicas.")
    parser.add_argument("--max-num-seqs", type=int, default=16, help="Maximum active sequences per GPU replica.")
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
    if args.limit is not None and args.limit <= 0:
        raise ValueError(f"--limit must be positive, got {args.limit}.")
    if args.max_response_tokens <= 0:
        raise ValueError(f"--max-response-tokens must be positive, got {args.max_response_tokens}.")
    if args.max_model_len <= 0:
        raise ValueError(f"--max-model-len must be positive, got {args.max_model_len}.")
    if args.topk <= 0:
        raise ValueError(f"--topk must be positive, got {args.topk}.")
    if args.kl_temperature <= 0:
        raise ValueError(f"--kl-temperature must be positive, got {args.kl_temperature}.")
    if args.selected_logit_chunk_size <= 0:
        raise ValueError(f"--selected-logit-chunk-size must be positive, got {args.selected_logit_chunk_size}.")
    if args.batch_size <= 0:
        raise ValueError(f"--batch-size must be positive, got {args.batch_size}.")
    if args.num_gpus <= 0:
        raise ValueError(f"--num-gpus must be positive, got {args.num_gpus}.")
    if args.max_num_seqs <= 0:
        raise ValueError(f"--max-num-seqs must be positive, got {args.max_num_seqs}.")
    if args.num_gpus > 1 and args.student_tensor_parallel_size != 1:
        raise ValueError("--num-gpus > 1 uses independent replicas and requires student tensor parallel size 1.")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.rollout_output is not None:
        with tempfile.TemporaryDirectory(prefix="dag_reverse_kl_", dir=args.output.parent) as temp_dir:
            run_parallel_evaluation(args, args.rollout_output, Path(temp_dir))
        print(f"Wrote per-problem reverse KL estimates to {args.output}")
        return

    with tempfile.TemporaryDirectory(prefix="dag_reverse_kl_", dir=args.output.parent) as temp_dir:
        rollout_output = Path(temp_dir) / "student_rollouts.parquet"
        run_parallel_evaluation(args, rollout_output, Path(temp_dir))
    print(f"Wrote per-problem reverse KL estimates to {args.output}")


if __name__ == "__main__":
    main()
