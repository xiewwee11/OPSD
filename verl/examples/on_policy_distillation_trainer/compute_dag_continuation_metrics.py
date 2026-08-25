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
"""Collect PG-k1 diagnostics and teacher continuations for DAG-conditioned OPD.

The student first samples a response.  Both models then score every sampled
token with the same probability conventions as k1 PG-OPD: student logits are
divided by the rollout temperature, while teacher logits use temperature 1.
When the unclamped absolute Student/Teacher log-prob gap at ``y_t`` reaches
the configured threshold, the continuation starts with that sampled Student
token ``y_t``.  The Teacher then greedily generates the remaining continuation
tokens from it, and the Student subsequently teacher-forces the same branch.
The recorded ``token_k1`` remains the clamped PG signal, but clamping never
affects continuation triggering.

Teacher and student continuation work uses views of the KV cache produced by
one full response forward pass per row.  This preserves the exact causal
prefix while avoiding a fresh prefill for every event.  Unsupported cache
implementations fall back to an independent Hugging Face prefix forward.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import multiprocessing as mp
import os
import tempfile
import warnings
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd
from transformers import AutoTokenizer


class UnsupportedCacheError(RuntimeError):
    """Raised when a model cache cannot be safely forked with tensor views."""


def normalize_messages(value: Any, column: str) -> list[dict[str, Any]]:
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, Mapping):
        value = [value]
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise TypeError(f"Column {column!r} must contain a sequence of chat messages.")
    messages = []
    for message in value:
        if hasattr(message, "item"):
            message = message.item()
        if not isinstance(message, Mapping):
            raise TypeError(f"Every entry in column {column!r} must be a mapping.")
        messages.append(dict(message))
    if not messages:
        raise ValueError(f"Column {column!r} contains an empty chat prompt.")
    return messages


def tokenize_chat(tokenizer: Any, messages: list[dict[str, Any]]) -> list[int]:
    token_ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
    if isinstance(token_ids, Mapping):
        if "input_ids" not in token_ids:
            raise ValueError("Tokenized chat mapping does not contain input_ids.")
        token_ids = token_ids["input_ids"]
    if hasattr(token_ids, "tolist"):
        token_ids = token_ids.tolist()
    if token_ids and isinstance(token_ids[0], list):
        if len(token_ids) != 1:
            raise ValueError(f"Expected one tokenized prompt, got batch size {len(token_ids)}.")
        token_ids = token_ids[0]
    return [int(token_id) for token_id in token_ids]


def tokenizer_fingerprint(tokenizer: Any) -> str:
    serialized = json.dumps(tokenizer.get_vocab(), ensure_ascii=True, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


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


def problem_from_row(row: pd.Series) -> str:
    for column in ("problem", "problem_text"):
        value = row.get(column)
        if isinstance(value, str) and value.strip():
            return value
    messages = normalize_messages(row["prompt"], "prompt")
    for message in reversed(messages):
        if message.get("role") == "user" and isinstance(message.get("content"), str):
            return message["content"]
    raise ValueError("Could not derive a problem string from the input row.")


def select_worker_rows(data: pd.DataFrame, rank: int, world_size: int) -> pd.DataFrame:
    return data.iloc[rank::world_size].copy()


def visible_devices(num_workers: int) -> list[str]:
    configured = os.environ.get("CUDA_VISIBLE_DEVICES")
    devices = configured.split(",") if configured else [str(index) for index in range(num_workers)]
    if len(devices) < num_workers:
        raise ValueError(f"Requested {num_workers} GPU workers, but only {len(devices)} devices are visible.")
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
    output.parent.mkdir(parents=True, exist_ok=True)
    if jsonl:
        data.drop(columns="_reverse_kl_row_index").to_json(
            output,
            orient="records",
            lines=True,
            force_ascii=False,
            double_precision=15,
        )
    else:
        data.to_parquet(output, index=False)


def parquet_num_rows(path: Path) -> int:
    import pyarrow.parquet as pq

    return pq.ParquetFile(path).metadata.num_rows


def compute_token_k1(
    student_sampled_log_probs: Any,
    teacher_sampled_log_probs: Any,
    log_prob_min_clamp: float | None,
):
    """Compute the clamped sampled-token k1 signal used by PG-OPD."""
    import torch

    student = torch.as_tensor(student_sampled_log_probs, dtype=torch.float32)
    teacher = torch.as_tensor(teacher_sampled_log_probs, dtype=torch.float32)
    if student.shape != teacher.shape or student.ndim != 1:
        raise ValueError(
            "Student and Teacher sampled-token log-probs must have the same one-dimensional shape, "
            f"got student={tuple(student.shape)} and teacher={tuple(teacher.shape)}."
        )
    if log_prob_min_clamp is not None:
        student = student.clamp_min(log_prob_min_clamp)
        teacher = teacher.clamp_min(log_prob_min_clamp)
    return student - teacher


def _python_value(value: Any) -> Any:
    """Recursively convert parquet/numpy containers to JSON-compatible values."""
    # ndarray.item() collapses a one-element array (for example parents=["S1"])
    # into a scalar, so container conversion must happen before scalar conversion.
    if hasattr(value, "tolist") and not isinstance(value, (str, bytes)):
        value = value.tolist()
    if hasattr(value, "item") and not isinstance(value, (str, bytes, Mapping, Sequence)):
        try:
            value = value.item()
        except ValueError:
            pass
    if isinstance(value, Mapping):
        return {str(key): _python_value(item) for key, item in value.items()}
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return [_python_value(item) for item in value]
    return value


def dag_from_row(row: pd.Series) -> list[dict[str, Any]]:
    extra_info = _python_value(row.get("extra_info"))
    if not isinstance(extra_info, Mapping):
        raise TypeError("Input row must contain an extra_info mapping with the Teacher DAG.")
    dag = extra_info.get("dag")
    if not isinstance(dag, list):
        raise TypeError("Input row extra_info.dag must be a list.")
    if any(not isinstance(node, Mapping) for node in dag):
        raise TypeError("Every extra_info.dag entry must be a mapping.")
    return [dict(node) for node in dag]


def _causal_lm_parts(model: Any) -> tuple[Any, Any]:
    base_model_prefix = getattr(model, "base_model_prefix", None)
    backbone = getattr(model, base_model_prefix, None) if base_model_prefix else None
    if backbone is None or backbone is model:
        raise NotImplementedError(
            f"Could not locate the causal-LM backbone for {type(model).__name__}; "
            "a Hugging Face model exposing base_model_prefix is required."
        )
    output_embeddings = model.get_output_embeddings()
    if output_embeddings is None or not hasattr(output_embeddings, "weight"):
        raise NotImplementedError(f"{type(model).__name__} does not expose output embedding weights.")
    return backbone, output_embeddings


def full_cached_forward(model: Any, sequence_ids: list[int]) -> tuple[Any, Any, Any]:
    """Return all hidden states, a full causal cache, and the LM projection."""
    import torch

    if not sequence_ids:
        raise ValueError("Cannot run a cached forward on an empty sequence.")
    backbone, output_embeddings = _causal_lm_parts(model)
    device = next(model.parameters()).device
    input_ids = torch.tensor(sequence_ids, dtype=torch.long, device=device).unsqueeze(0)
    attention_mask = torch.ones_like(input_ids)
    with torch.inference_mode():
        outputs = backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=True,
            return_dict=True,
        )
    cache = getattr(outputs, "past_key_values", None)
    if cache is None:
        raise UnsupportedCacheError(f"{type(model).__name__} did not return a causal KV cache.")
    return outputs.last_hidden_state[0], cache, output_embeddings


def full_hidden_forward(model: Any, sequence_ids: list[int]) -> tuple[Any, Any]:
    """Return hidden states and the LM projection without allocating a KV cache."""
    import torch

    if not sequence_ids:
        raise ValueError("Cannot run a forward on an empty sequence.")
    backbone, output_embeddings = _causal_lm_parts(model)
    device = next(model.parameters()).device
    input_ids = torch.tensor(sequence_ids, dtype=torch.long, device=device).unsqueeze(0)
    attention_mask = torch.ones_like(input_ids)
    with torch.inference_mode():
        outputs = backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
            return_dict=True,
        )
    return outputs.last_hidden_state[0], output_embeddings


def selected_log_probs_from_hidden(
    prediction_hidden: Any,
    output_embeddings: Any,
    selected_token_ids: list[int],
    temperature: float,
    chunk_size: int,
):
    """Score selected tokens with a full-vocabulary normalizer."""
    import torch

    if temperature <= 0:
        raise ValueError(f"temperature must be positive, got {temperature}.")
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}.")
    if prediction_hidden.ndim != 2 or prediction_hidden.shape[0] != len(selected_token_ids):
        raise ValueError(
            "prediction_hidden and selected_token_ids must have equal token lengths, "
            f"got {tuple(prediction_hidden.shape)} and {len(selected_token_ids)}."
        )
    selected = torch.as_tensor(selected_token_ids, dtype=torch.long)
    vocab_size = output_embeddings.weight.shape[0]
    if selected.numel() == 0 or selected.min().item() < 0 or selected.max().item() >= vocab_size:
        raise ValueError("selected_token_ids contains an invalid vocabulary ID.")

    chunks = []
    with torch.inference_mode():
        for start in range(0, len(selected_token_ids), chunk_size):
            end = min(start + chunk_size, len(selected_token_ids))
            logits = torch.nn.functional.linear(
                prediction_hidden[start:end],
                output_embeddings.weight,
                getattr(output_embeddings, "bias", None),
            ).float()
            logits = logits / temperature
            token_ids = selected[start:end].to(logits.device).unsqueeze(-1)
            chunks.append((torch.gather(logits, -1, token_ids) - torch.logsumexp(logits, -1, keepdim=True)).cpu())
    return torch.cat(chunks).squeeze(-1)


def score_response_from_hidden(
    hidden_states: Any,
    output_embeddings: Any,
    prompt_length: int,
    response_ids: list[int],
    temperature: float,
    chunk_size: int,
):
    if prompt_length <= 0:
        raise ValueError(f"prompt_length must be positive, got {prompt_length}.")
    prediction_hidden = hidden_states[prompt_length - 1 : prompt_length - 1 + len(response_ids)]
    return selected_log_probs_from_hidden(
        prediction_hidden,
        output_embeddings,
        response_ids,
        temperature,
        chunk_size,
    )


def score_response_fresh(
    model: Any,
    prompt_ids: list[int],
    response_ids: list[int],
    temperature: float,
    chunk_size: int,
):
    hidden_states, output_embeddings = full_hidden_forward(model, prompt_ids + response_ids)
    return score_response_from_hidden(
        hidden_states,
        output_embeddings,
        len(prompt_ids),
        response_ids,
        temperature,
        chunk_size,
    )


def fork_full_attention_cache(cache: Any, prefix_length: int) -> Any:
    """Create a non-mutating DynamicCache branch backed by tensor views."""
    if type(cache).__name__ != "DynamicCache":
        raise UnsupportedCacheError(f"Unsupported cache type: {type(cache).__name__}.")
    layers = getattr(cache, "layers", None)
    if not layers or prefix_length <= 0:
        raise UnsupportedCacheError("The returned cache has no forkable layers.")
    get_seq_length = getattr(cache, "get_seq_length", None)
    if get_seq_length is None or int(get_seq_length()) < prefix_length:
        raise UnsupportedCacheError("The returned cache is shorter than the requested prefix.")

    branch = copy.copy(cache)
    branch.layers = []
    for layer in layers:
        if type(layer).__name__ != "DynamicLayer" or not getattr(layer, "is_initialized", False):
            raise UnsupportedCacheError(f"Unsupported cache layer type: {type(layer).__name__}.")
        keys = getattr(layer, "keys", None)
        values = getattr(layer, "values", None)
        if keys is None or values is None or keys.shape[-2] < prefix_length or values.shape[-2] < prefix_length:
            raise UnsupportedCacheError("A cache layer does not contain the requested full-attention prefix.")
        branch_layer = copy.copy(layer)
        branch_layer.keys = keys[..., :prefix_length, :]
        branch_layer.values = values[..., :prefix_length, :]
        branch.layers.append(branch_layer)
    return branch


def _eos_token_ids(model: Any, tokenizer: Any) -> set[int]:
    eos = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    if eos is None:
        eos = getattr(tokenizer, "eos_token_id", None)
    if eos is None:
        return set()
    if isinstance(eos, int):
        return {int(eos)}
    return {int(token_id) for token_id in eos}


def _next_hidden_from_token(
    backbone: Any,
    cache: Any,
    token_id: int,
    token_position: int,
):
    import torch

    device = next(backbone.parameters()).device
    input_ids = torch.tensor([[token_id]], dtype=torch.long, device=device)
    attention_mask = torch.ones((1, token_position + 1), dtype=torch.long, device=device)
    cache_position = torch.tensor([token_position], dtype=torch.long, device=device)
    with torch.inference_mode():
        outputs = backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            past_key_values=cache,
            use_cache=True,
            cache_position=cache_position,
            return_dict=True,
        )
    return outputs.last_hidden_state[0, -1], outputs.past_key_values


def greedy_continuation_from_state(
    model: Any,
    tokenizer: Any,
    full_hidden_states: Any,
    full_cache: Any,
    output_embeddings: Any,
    prefix_length: int,
    max_tokens: int,
    forced_first_token_id: int | None = None,
) -> tuple[list[int], list[float]]:
    """Branch from a cached prefix, optionally fixing its first token.

    When ``forced_first_token_id`` is provided, it is included as the first
    continuation token and all remaining tokens are greedily decoded by the
    Teacher.  Its log-prob is still evaluated under the Teacher distribution.
    """
    import torch

    if max_tokens <= 0:
        raise ValueError(f"max_tokens must be positive, got {max_tokens}.")
    branch_cache = fork_full_attention_cache(full_cache, prefix_length)
    backbone, expected_output_embeddings = _causal_lm_parts(model)
    if expected_output_embeddings is not output_embeddings:
        output_embeddings = expected_output_embeddings
    hidden = full_hidden_states[prefix_length - 1]
    eos_ids = _eos_token_ids(model, tokenizer)
    token_ids: list[int] = []
    log_probs: list[float] = []

    with torch.inference_mode():
        for step in range(max_tokens):
            logits = torch.nn.functional.linear(
                hidden,
                output_embeddings.weight,
                getattr(output_embeddings, "bias", None),
            ).float()
            token_id = (
                int(forced_first_token_id)
                if step == 0 and forced_first_token_id is not None
                else int(torch.argmax(logits).item())
            )
            if token_id < 0 or token_id >= logits.shape[-1]:
                raise ValueError(f"Continuation token ID {token_id} is outside the model vocabulary.")
            log_prob = float((logits[token_id] - torch.logsumexp(logits, dim=-1)).item())
            token_ids.append(token_id)
            log_probs.append(log_prob)
            if token_id in eos_ids or step + 1 == max_tokens:
                break
            hidden, branch_cache = _next_hidden_from_token(
                backbone,
                branch_cache,
                token_id,
                token_position=prefix_length + step,
            )
    return token_ids, log_probs


def greedy_continuation_fresh(
    model: Any,
    tokenizer: Any,
    prefix_ids: list[int],
    max_tokens: int,
    forced_first_token_id: int | None = None,
) -> tuple[list[int], list[float]]:
    """Fresh-forward equivalent of :func:`greedy_continuation_from_state`."""
    hidden_states, cache, output_embeddings = full_cached_forward(model, prefix_ids)
    # The freshly-created cache is owned by this branch, so no forking is needed.
    import torch

    backbone, _ = _causal_lm_parts(model)
    hidden = hidden_states[-1]
    eos_ids = _eos_token_ids(model, tokenizer)
    token_ids: list[int] = []
    log_probs: list[float] = []
    with torch.inference_mode():
        for step in range(max_tokens):
            logits = torch.nn.functional.linear(
                hidden,
                output_embeddings.weight,
                getattr(output_embeddings, "bias", None),
            ).float()
            token_id = (
                int(forced_first_token_id)
                if step == 0 and forced_first_token_id is not None
                else int(torch.argmax(logits).item())
            )
            if token_id < 0 or token_id >= logits.shape[-1]:
                raise ValueError(f"Continuation token ID {token_id} is outside the model vocabulary.")
            token_ids.append(token_id)
            log_probs.append(float((logits[token_id] - torch.logsumexp(logits, dim=-1)).item()))
            if token_id in eos_ids or step + 1 == max_tokens:
                break
            hidden, cache = _next_hidden_from_token(
                backbone,
                cache,
                token_id,
                token_position=len(prefix_ids) + step,
            )
    return token_ids, log_probs


def score_continuation_from_state(
    model: Any,
    full_hidden_states: Any,
    full_cache: Any,
    output_embeddings: Any,
    prefix_length: int,
    continuation_ids: list[int],
    temperature: float,
    chunk_size: int,
):
    """Teacher-force a continuation from a cached Student prefix."""
    import torch

    if not continuation_ids:
        raise ValueError("Cannot score an empty continuation.")
    prediction_parts = [full_hidden_states[prefix_length - 1].unsqueeze(0)]
    if len(continuation_ids) > 1:
        branch_cache = fork_full_attention_cache(full_cache, prefix_length)
        backbone, _ = _causal_lm_parts(model)
        device = next(model.parameters()).device
        input_ids = torch.tensor([continuation_ids[:-1]], dtype=torch.long, device=device)
        attention_mask = torch.ones((1, prefix_length + len(continuation_ids) - 1), dtype=torch.long, device=device)
        cache_position = torch.arange(
            prefix_length,
            prefix_length + len(continuation_ids) - 1,
            dtype=torch.long,
            device=device,
        )
        with torch.inference_mode():
            outputs = backbone(
                input_ids=input_ids,
                attention_mask=attention_mask,
                past_key_values=branch_cache,
                use_cache=False,
                cache_position=cache_position,
                return_dict=True,
            )
        prediction_parts.append(outputs.last_hidden_state[0])
    prediction_hidden = torch.cat(prediction_parts, dim=0)
    return selected_log_probs_from_hidden(
        prediction_hidden,
        output_embeddings,
        continuation_ids,
        temperature,
        chunk_size,
    )


def build_continuation_events(
    disagreement_signal: Sequence[float],
    generate_event: Callable[[int], dict[str, Any]],
    raw_disagreement_threshold: float,
) -> list[dict[str, Any]]:
    """Trigger when raw disagreement reaches the threshold; skip each branch span."""
    if raw_disagreement_threshold < 0:
        raise ValueError(f"raw_disagreement_threshold must be non-negative, got {raw_disagreement_threshold}.")
    disagreement = [abs(float(value)) for value in disagreement_signal]
    events: list[dict[str, Any]] = []
    token_index = 0
    while token_index < len(disagreement):
        value = disagreement[token_index]
        if value < raw_disagreement_threshold:
            token_index += 1
            continue

        event = generate_event(token_index)
        continuation_ids = event.get("teacher_continuation_token_ids")
        if not isinstance(continuation_ids, list) or not continuation_ids:
            raise ValueError(f"Continuation at trigger_index={token_index} must contain at least one token.")
        if int(event.get("trigger_index", -1)) != token_index:
            raise ValueError("generate_event returned a mismatched trigger_index.")
        events.append(event)
        token_index += len(continuation_ids)
    return events


def compute_raw_disagreement(
    student_log_probs: Sequence[float],
    teacher_log_probs: Sequence[float],
) -> list[float]:
    """Return the unclamped absolute log-prob gap used by the trigger."""
    if len(student_log_probs) != len(teacher_log_probs):
        raise ValueError(
            "Student and Teacher log-prob sequences must have equal lengths, "
            f"got {len(student_log_probs)} and {len(teacher_log_probs)}."
        )
    return [
        abs(float(student_log_prob) - float(teacher_log_prob))
        for student_log_prob, teacher_log_prob in zip(student_log_probs, teacher_log_probs, strict=True)
    ]


def perplexity_from_log_probs(log_probs: Sequence[float]) -> float:
    """Return token-level perplexity from log-probabilities."""
    if not log_probs:
        raise ValueError("Cannot compute perplexity from an empty log-prob sequence.")
    values = [float(log_prob) for log_prob in log_probs]
    if not all(math.isfinite(value) for value in values):
        raise ValueError("Perplexity requires finite log-probabilities.")
    return math.exp(-math.fsum(values) / len(values))


def _validate_scoring_tokenizer(data: pd.DataFrame, tokenizer: Any) -> None:
    scoring_fingerprint = tokenizer_fingerprint(tokenizer)
    rollout_fingerprints = set(data["student_tokenizer_fingerprint"].tolist())
    if rollout_fingerprints != {scoring_fingerprint}:
        raise ValueError(
            "Student and teacher tokenizers do not have identical token-id semantics; "
            "continuation teacher-forcing is undefined for this model pair."
        )


def _build_rollout_llm(args: argparse.Namespace):
    from vllm import LLM

    kwargs = {
        "model": args.student_model,
        "tensor_parallel_size": args.student_tensor_parallel_size,
        "gpu_memory_utilization": args.student_gpu_memory_utilization,
        "trust_remote_code": args.trust_remote_code,
        "dtype": args.dtype,
        "seed": args.seed,
        "enable_prefix_caching": args.enable_prefix_caching,
        "max_num_seqs": args.max_num_seqs,
        "max_logprobs": 1,
        "max_model_len": args.max_model_len,
    }
    return LLM(**kwargs)


def run_student_rollout(
    args: argparse.Namespace,
    worker_output: Path,
    rank: int = 0,
    world_size: int = 1,
    visible_device: str | None = None,
) -> None:
    if visible_device is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = visible_device
    from vllm import SamplingParams

    data = pd.read_parquet(args.input)
    required = {"problem_id", "prompt", "teacher_prompt", "extra_info"}
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Input parquet is missing required columns: {sorted(missing)}.")
    if args.limit is not None:
        data = data.iloc[: args.limit].copy()
    if data.empty:
        raise ValueError("Input parquet contains no rows to evaluate.")
    data["_reverse_kl_row_index"] = range(len(data))
    data = select_worker_rows(data, rank, world_size)
    data["problem"] = data.apply(problem_from_row, axis=1)
    data["dag"] = data.apply(dag_from_row, axis=1)

    student_tokenizer = AutoTokenizer.from_pretrained(
        args.student_model, trust_remote_code=args.trust_remote_code
    )
    teacher_tokenizer = AutoTokenizer.from_pretrained(
        args.teacher_model, trust_remote_code=args.trust_remote_code
    )
    if tokenizer_fingerprint(student_tokenizer) != tokenizer_fingerprint(teacher_tokenizer):
        raise ValueError("Student and teacher tokenizers must have identical token-id semantics.")
    student_prompt_ids = [
        tokenize_chat(student_tokenizer, normalize_messages(value, "prompt"))
        for value in data["prompt"].tolist()
    ]
    teacher_prompt_ids = [
        tokenize_chat(teacher_tokenizer, normalize_messages(value, "teacher_prompt"))
        for value in data["teacher_prompt"].tolist()
    ]
    response_budgets = [
        min(
            args.max_response_tokens,
            args.max_model_len - len(student_ids),
            args.max_model_len - len(teacher_ids),
        )
        for student_ids, teacher_ids in zip(student_prompt_ids, teacher_prompt_ids, strict=True)
    ]
    invalid = [index for index, budget in enumerate(response_budgets) if budget <= 0]
    if invalid:
        raise ValueError(f"Prompts leave no response context for worker rows {invalid[:10]}.")

    llm = _build_rollout_llm(args)
    response_ids_column = []
    response_tokens_column = []
    response_text_column = []
    for batch_start in range(0, len(student_prompt_ids), args.batch_size):
        batch_prompt_ids = student_prompt_ids[batch_start : batch_start + args.batch_size]
        batch_budgets = response_budgets[batch_start : batch_start + args.batch_size]
        params = [
            SamplingParams(
                max_tokens=budget,
                temperature=args.temperature,
                top_p=args.top_p,
                seed=args.seed,
            )
            for budget in batch_budgets
        ]
        outputs = llm.generate(
            [{"prompt_token_ids": token_ids} for token_ids in batch_prompt_ids],
            sampling_params=params,
        )
        if len(outputs) != len(batch_prompt_ids):
            raise ValueError(f"Expected {len(batch_prompt_ids)} Student outputs, got {len(outputs)}.")
        for offset, output in enumerate(outputs):
            if len(output.outputs) != 1:
                raise ValueError(f"Expected one rollout for batch offset {offset}.")
            response_ids = [int(token_id) for token_id in output.outputs[0].token_ids]
            if not response_ids:
                raise ValueError(f"Student produced an empty response at batch offset {offset}.")
            response_ids_column.append(response_ids)
            response_tokens_column.append(student_tokenizer.convert_ids_to_tokens(response_ids))
            response_text_column.append(student_tokenizer.decode(response_ids, skip_special_tokens=True))

    data["student_response"] = response_text_column
    data["student_response_tokens"] = response_tokens_column
    data["student_prompt_token_ids"] = student_prompt_ids
    data["teacher_prompt_token_ids"] = teacher_prompt_ids
    data["student_response_token_ids"] = response_ids_column
    data["student_tokenizer_fingerprint"] = tokenizer_fingerprint(student_tokenizer)
    worker_output.parent.mkdir(parents=True, exist_ok=True)
    data.to_parquet(worker_output, index=False)


def run_student_response_scoring(
    args: argparse.Namespace,
    scoring_input: Path,
    worker_output: Path,
    rank: int = 0,
    world_size: int = 1,
    visible_device: str | None = None,
) -> None:
    if visible_device is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = visible_device
    data = select_worker_rows(pd.read_parquet(scoring_input), rank, world_size)
    tokenizer = AutoTokenizer.from_pretrained(args.student_model, trust_remote_code=args.trust_remote_code)
    _validate_scoring_tokenizer(data, tokenizer)
    model = build_scoring_model(args, args.student_model)
    scores = []
    for row_number, row in data.iterrows():
        prompt_ids = [int(token_id) for token_id in row["student_prompt_token_ids"]]
        response_ids = [int(token_id) for token_id in row["student_response_token_ids"]]
        if len(prompt_ids) + len(response_ids) > args.max_model_len:
            raise ValueError(f"Student sequence for row {row_number} exceeds --max-model-len.")
        scores.append(
            score_response_fresh(
                model,
                prompt_ids,
                response_ids,
                args.temperature,
                args.selected_logit_chunk_size,
            ).tolist()
        )
    data["student_sampled_token_log_probs"] = scores
    worker_output.parent.mkdir(parents=True, exist_ok=True)
    data.to_parquet(worker_output, index=False)


def run_teacher_scoring_and_continuation(
    args: argparse.Namespace,
    scoring_input: Path,
    worker_output: Path,
    rank: int = 0,
    world_size: int = 1,
    visible_device: str | None = None,
) -> None:
    if visible_device is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = visible_device
    data = select_worker_rows(pd.read_parquet(scoring_input), rank, world_size)
    tokenizer = AutoTokenizer.from_pretrained(args.teacher_model, trust_remote_code=args.trust_remote_code)
    _validate_scoring_tokenizer(data, tokenizer)
    model = build_scoring_model(args, args.teacher_model)
    teacher_scores_column = []
    token_k1_column = []
    events_json_column = []
    fallback_warned = False

    for row_number, row in data.iterrows():
        teacher_prompt_ids = [int(token_id) for token_id in row["teacher_prompt_token_ids"]]
        student_prompt_ids = [int(token_id) for token_id in row["student_prompt_token_ids"]]
        response_ids = [int(token_id) for token_id in row["student_response_token_ids"]]
        sequence_ids = teacher_prompt_ids + response_ids
        if len(sequence_ids) > args.max_model_len:
            raise ValueError(f"Teacher sequence for row {row_number} exceeds --max-model-len.")
        hidden_states, full_cache, output_embeddings = full_cached_forward(model, sequence_ids)
        teacher_scores = score_response_from_hidden(
            hidden_states,
            output_embeddings,
            len(teacher_prompt_ids),
            response_ids,
            temperature=1.0,
            chunk_size=args.selected_logit_chunk_size,
        ).tolist()
        student_scores = [float(value) for value in row["student_sampled_token_log_probs"]]
        token_k1 = compute_token_k1(student_scores, teacher_scores, args.log_prob_min_clamp).tolist()
        disagreement = compute_raw_disagreement(student_scores, teacher_scores)

        def generate_event(trigger_index: int) -> dict[str, Any]:
            nonlocal fallback_warned
            teacher_prefix_length = len(teacher_prompt_ids) + trigger_index
            student_prefix_length = len(student_prompt_ids) + trigger_index
            max_tokens = min(
                args.continuation_max_tokens,
                args.max_model_len - teacher_prefix_length,
                args.max_model_len - student_prefix_length,
            )
            if max_tokens <= 0:
                raise ValueError(
                    f"No continuation context remains at row={row_number}, trigger_index={trigger_index}."
                )
            try:
                continuation_ids, continuation_log_probs = greedy_continuation_from_state(
                    model,
                    tokenizer,
                    hidden_states,
                    full_cache,
                    output_embeddings,
                    teacher_prefix_length,
                    max_tokens,
                    forced_first_token_id=response_ids[trigger_index],
                )
            except UnsupportedCacheError as error:
                if not fallback_warned:
                    warnings.warn(
                        f"Teacher cache branching is unavailable ({error}); using independent HF prefix forwards.",
                        stacklevel=2,
                    )
                    fallback_warned = True
                continuation_ids, continuation_log_probs = greedy_continuation_fresh(
                    model,
                    tokenizer,
                    teacher_prompt_ids + response_ids[:trigger_index],
                    max_tokens,
                    forced_first_token_id=response_ids[trigger_index],
                )
            return {
                "trigger_index": trigger_index,
                "trigger_raw_disagreement": disagreement[trigger_index],
                "teacher_continuation_token_ids": continuation_ids,
                "teacher_continuation_tokens": tokenizer.convert_ids_to_tokens(continuation_ids),
                "teacher_log_probs_on_teacher_continuation": continuation_log_probs,
            }

        events = build_continuation_events(
            disagreement,
            generate_event,
            args.trigger_raw_disagreement_threshold,
        )
        teacher_scores_column.append(teacher_scores)
        token_k1_column.append(token_k1)
        events_json_column.append(json.dumps(events, ensure_ascii=False, separators=(",", ":")))

    data["teacher_sampled_token_log_probs"] = teacher_scores_column
    data["token_k1"] = token_k1_column
    data["_continuation_events_json"] = events_json_column
    worker_output.parent.mkdir(parents=True, exist_ok=True)
    data.to_parquet(worker_output, index=False)


def run_student_continuation_scoring(
    args: argparse.Namespace,
    scoring_input: Path,
    worker_output: Path,
    rank: int = 0,
    world_size: int = 1,
    visible_device: str | None = None,
) -> None:
    if visible_device is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = visible_device
    data = select_worker_rows(pd.read_parquet(scoring_input), rank, world_size)
    tokenizer = AutoTokenizer.from_pretrained(args.student_model, trust_remote_code=args.trust_remote_code)
    _validate_scoring_tokenizer(data, tokenizer)
    model = build_scoring_model(args, args.student_model)
    final_events_column = []
    fallback_warned = False

    for row_number, row in data.iterrows():
        prompt_ids = [int(token_id) for token_id in row["student_prompt_token_ids"]]
        response_ids = [int(token_id) for token_id in row["student_response_token_ids"]]
        events = json.loads(row["_continuation_events_json"])
        if not events:
            final_events_column.append([])
            continue
        hidden_states, full_cache, output_embeddings = full_cached_forward(model, prompt_ids + response_ids)
        final_events = []
        for event in events:
            trigger_index = int(event["trigger_index"])
            continuation_ids = [int(token_id) for token_id in event["teacher_continuation_token_ids"]]
            prefix_length = len(prompt_ids) + trigger_index
            if prefix_length + len(continuation_ids) > args.max_model_len:
                raise ValueError(f"Student continuation for row {row_number} exceeds --max-model-len.")
            try:
                student_scores = score_continuation_from_state(
                    model,
                    hidden_states,
                    full_cache,
                    output_embeddings,
                    prefix_length,
                    continuation_ids,
                    args.temperature,
                    args.selected_logit_chunk_size,
                ).tolist()
            except UnsupportedCacheError as error:
                if not fallback_warned:
                    warnings.warn(
                        f"Student cache branching is unavailable ({error}); using independent HF prefix forwards.",
                        stacklevel=2,
                    )
                    fallback_warned = True
                student_scores = score_response_fresh(
                    model,
                    prompt_ids + response_ids[:trigger_index],
                    continuation_ids,
                    args.temperature,
                    args.selected_logit_chunk_size,
                ).tolist()
            event["student_log_probs_on_teacher_continuation"] = student_scores
            event["student_perplexity_on_teacher_continuation_after_trigger"] = (
                perplexity_from_log_probs(student_scores[1:]) if len(student_scores) > 1 else None
            )
            lengths = {
                len(event["teacher_continuation_token_ids"]),
                len(event["teacher_continuation_tokens"]),
                len(event["teacher_log_probs_on_teacher_continuation"]),
                len(event["student_log_probs_on_teacher_continuation"]),
            }
            if len(lengths) != 1:
                raise ValueError(f"Continuation field length mismatch for row {row_number}: {sorted(lengths)}.")
            final_events.append(event)
        final_events_column.append(final_events)

    final_data = pd.DataFrame(
        {
            "_reverse_kl_row_index": data["_reverse_kl_row_index"].tolist(),
            "problem_id": data["problem_id"].tolist(),
            "problem": data["problem"].tolist(),
            "dag": data["dag"].tolist(),
            "student_response": data["student_response"].tolist(),
            "student_response_tokens": data["student_response_tokens"].tolist(),
            "token_k1": data["token_k1"].tolist(),
            "student_sampled_token_log_probs": data["student_sampled_token_log_probs"].tolist(),
            "teacher_sampled_token_log_probs": data["teacher_sampled_token_log_probs"].tolist(),
            "continuation_events": final_events_column,
        }
    )
    worker_output.parent.mkdir(parents=True, exist_ok=True)
    final_data.to_parquet(worker_output, index=False)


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

    student_shards = [temp_dir / f"student_response_rank_{rank}.parquet" for rank in range(num_workers)]
    run_workers(
        run_student_response_scoring,
        [(args, rollout_output, student_shards[rank], rank, num_workers, devices[rank]) for rank in range(num_workers)],
    )
    student_scored = temp_dir / "student_scored.parquet"
    merge_parquet_shards(student_shards, student_scored, jsonl=False)

    teacher_shards = [temp_dir / f"teacher_rank_{rank}.parquet" for rank in range(num_workers)]
    run_workers(
        run_teacher_scoring_and_continuation,
        [(args, student_scored, teacher_shards[rank], rank, num_workers, devices[rank]) for rank in range(num_workers)],
    )
    teacher_scored = temp_dir / "teacher_scored.parquet"
    merge_parquet_shards(teacher_shards, teacher_scored, jsonl=False)

    final_shards = [temp_dir / f"student_continuation_rank_{rank}.parquet" for rank in range(num_workers)]
    run_workers(
        run_student_continuation_scoring,
        [(args, teacher_scored, final_shards[rank], rank, num_workers, devices[rank]) for rank in range(num_workers)],
    )
    merge_parquet_shards(final_shards, args.output, jsonl=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="DAG OPD training parquet.")
    parser.add_argument("--output", required=True, type=Path, help="Output continuation metrics JSONL.")
    parser.add_argument("--student-model", required=True)
    parser.add_argument("--teacher-model", required=True)
    parser.add_argument("--student-tensor-parallel-size", type=int, default=1)
    parser.add_argument("--student-gpu-memory-utilization", type=float, default=0.95)
    parser.add_argument("--max-model-len", type=int, default=24576)
    parser.add_argument("--max-response-tokens", type=int, default=16384)
    parser.add_argument("--temperature", type=float, default=1.0, help="Student rollout and PG scoring temperature.")
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--log-prob-min-clamp", type=float, default=-10.0)
    parser.add_argument("--selected-logit-chunk-size", type=int, default=256)
    parser.add_argument(
        "--trigger-raw-disagreement-threshold",
        type=float,
        default=2.0,
        help="Trigger when abs(Student log-prob - Teacher log-prob) reaches this unclamped threshold.",
    )
    parser.add_argument(
        "--continuation-max-tokens",
        type=int,
        default=8,
        help="Total continuation length: the trigger token plus Teacher-greedy tokens after it.",
    )
    parser.add_argument("--attn-implementation", default="sdpa")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--num-gpus", type=int, default=6)
    parser.add_argument("--max-num-seqs", type=int, default=16)
    parser.add_argument("--enable-prefix-caching", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--rollout-output", type=Path)
    return parser.parse_args()


def _validate_args(args: argparse.Namespace) -> None:
    positive_int_fields = (
        "max_model_len",
        "max_response_tokens",
        "selected_logit_chunk_size",
        "continuation_max_tokens",
        "num_gpus",
        "max_num_seqs",
        "batch_size",
    )
    for field in positive_int_fields:
        value = getattr(args, field)
        if value <= 0:
            raise ValueError(f"--{field.replace('_', '-')} must be positive, got {value}.")
    if args.limit is not None and args.limit <= 0:
        raise ValueError(f"--limit must be positive, got {args.limit}.")
    if args.temperature <= 0:
        raise ValueError(f"--temperature must be positive, got {args.temperature}.")
    if not 0 < args.top_p <= 1:
        raise ValueError(f"--top-p must be in (0, 1], got {args.top_p}.")
    if args.trigger_raw_disagreement_threshold < 0:
        raise ValueError("--trigger-raw-disagreement-threshold must be non-negative.")
    if not 0 < args.student_gpu_memory_utilization <= 1:
        raise ValueError("--student-gpu-memory-utilization must be in (0, 1].")
    if args.num_gpus > 1 and args.student_tensor_parallel_size != 1:
        raise ValueError("--num-gpus > 1 uses independent replicas and requires Student tensor parallel size 1.")


def main() -> None:
    args = parse_args()
    _validate_args(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.rollout_output is not None:
        with tempfile.TemporaryDirectory(prefix="dag_continuation_", dir=args.output.parent) as temp_dir:
            run_parallel_evaluation(args, args.rollout_output, Path(temp_dir))
    else:
        with tempfile.TemporaryDirectory(prefix="dag_continuation_", dir=args.output.parent) as temp_dir:
            run_parallel_evaluation(args, Path(temp_dir) / "student_rollouts.parquet", Path(temp_dir))
    print(f"Wrote DAG continuation metrics to {args.output}")


if __name__ == "__main__":
    main()
