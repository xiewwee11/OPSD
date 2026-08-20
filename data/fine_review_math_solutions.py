#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""使用 DeepSeek 官方 API 并发精审并清洗数学解答 JSONL。

输入的每一行应至少包含：query、solution、answer。
脚本调用 DeepSeek Chat Completions 接口，对每条解答做一次精细审查；
结果完成一条就立即追加写入，支持中断后继续运行。

默认用法：
    python fine_review_math_solutions.py

指定文件或并发数：
    python fine_review_math_solutions.py \
        --input limo_v2_qsa_691.jsonl \
        --output limo_v2_qsa_691_fine_reviewed.jsonl \
        --workers 8

只需先在“API 配置”区域填写 API_BASE_URL、API_KEY 和 MODEL_NAME。

DeepSeek 官方配置示例：
    API_BASE_URL = "https://api.deepseek.com"
    MODEL_NAME = "deepseek-v4-pro"
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple


# ============================================================================
# API 配置：只需填写这里
# ============================================================================

# API_BASE_URL = "https://api.deepseek.com"
# API_KEY = "sk-240b971fddd4425384844f0a0ab84187"
# MODEL_NAME = "deepseek-v4-flash"

API_BASE_URL = "http://117.50.195.94:8000/v1"
API_KEY = "sk-4efd2241259a70b4523ef2b5ea8fc7d284d0e3eca3f767ef6da95e86fb28ff19"
MODEL_NAME = "glm-5.2-fp8"

DEFAULT_INPUT = r"D:\finquery2data\limo_v2_qsa_15.jsonl"
DEFAULT_OUTPUT = r"D:\Code\limo_v2_qsa_15_fine_reviewed.jsonl"

DEFAULT_WORKERS = 1
MAX_ATTEMPTS = 2
REQUEST_TIMEOUT = 600
MAX_TOKENS = 25000


SYSTEM_PROMPT = r"""## Role

You are a rigorous mathematical solution reviewer and reviser.

## Input

You will be given:

- `MATH_PROBLEM`: the original problem.
- `SOLUTION`: a proposed solution.
- `FINAL_ANSWER`: the stated final answer.

## Task

Carefully determine whether `SOLUTION` and `FINAL_ANSWER` are correct,
complete, and logically justified.

First reason through the problem independently enough to establish the correct
route and final answer. Then compare your reasoning with the provided solution.

- Return `PASS` if the original solution is correct and sufficiently complete.
- Return `REVISED` if an error or important omission can be reliably corrected,
  and provide one complete corrected solution.
- Return `UNRESOLVED` only if a complete solution cannot be reliably established.

## Output Format

Output only one valid JSON object containing exactly these fields:

{
  "status": "PASS | REVISED | UNRESOLVED",
  "original_solution_valid": true,
  "original_answer_correct": true,
  "issue_types": [],
  "critique": "",
  "revised_solution": "",
  "revised_answer": "",
  "confidence": "high | medium | low"
}

Do not wrap the JSON in Markdown fences.

## Review Requirements

Check whether:

1. Every decisive conclusion follows from the conditions or earlier results.
2. All necessary cases are covered, and enumerations are exhaustive without
   double-counting.
3. Domain, sign, parity, divisibility, boundary, and equivalence conditions are
   preserved.
4. Division, cancellation, squaring, roots, or inverse operations do not lose
   or introduce solutions.
5. Bounds, attainability, existence, uniqueness, maximality, and minimality are
   justified when required.
6. Constructed candidates satisfy the original conditions.
7. The final answer follows from the reasoning and answers the problem exactly.

Routine arithmetic, straightforward algebra, and clear standard one-step
implications need not be written out. Do not treat stylistic brevity as an error.

## Revision Rules

When revision is required:

1. Do not change or reinterpret the problem.
2. Preserve valid reasoning from the original solution when possible.
3. Correct invalid steps and supply all reasoning needed for completeness.
4. Remove abandoned attempts, repetition, contradictions, and unused methods.
5. Give one complete, coherent, step-by-step solution.
6. Correct the final answer when necessary and end with `\boxed{}` when
   appropriate.
7. Verify the revised solution before returning it.

Do not preserve an answer merely because it was provided. Do not introduce
unsupported facts or assumptions.

## Status Rules

For `PASS`:

- both correctness fields must be `true`;
- `issue_types` must be empty;
- `critique`, `revised_solution`, and `revised_answer` must be empty;
- `confidence` must be `high`.

For `REVISED`:

- judge the two correctness fields independently;
- list only substantive issue types;
- briefly identify the decisive original problem in `critique`;
- provide the complete corrected solution and final answer;
- `confidence` must be `high`; otherwise return `UNRESOLVED`.

A correct answer with invalid or incomplete reasoning still requires `REVISED`.

For `UNRESOLVED`:

- explain the exact unresolved obstacle in `critique`;
- leave both revision fields empty;
- set `confidence` to `medium` or `low`.

Allowed issue types:

- `incorrect_answer`
- `unsupported_step`
- `incorrect_step`
- `incomplete_cases`
- `non_exhaustive_enumeration`
- `missing_existence`
- `missing_attainment`
- `missing_uniqueness`
- `invalid_domain_operation`
- `unverified_candidate`
- `answer_mismatch`
- `contradictory_reasoning`
- `other`

Judge the mathematics rather than conformity to a preferred method. Agreement
between `SOLUTION` and `FINAL_ANSWER` does not establish correctness. Do not use
external material. Output no text outside the JSON object.
"""


REQUIRED_FIELDS = {
    "status",
    "original_solution_valid",
    "original_answer_correct",
    "issue_types",
    "critique",
    "revised_solution",
    "revised_answer",
    "confidence",
}

ISSUE_TYPES = {
    "incorrect_answer",
    "unsupported_step",
    "incorrect_step",
    "incomplete_cases",
    "non_exhaustive_enumeration",
    "missing_existence",
    "missing_attainment",
    "missing_uniqueness",
    "invalid_domain_operation",
    "unverified_candidate",
    "answer_mismatch",
    "contradictory_reasoning",
    "other",
}


class ReviewError(Exception):
    pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--limit", type=int)
    return parser.parse_args()


def load_jsonl(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    if not path.is_file():
        raise SystemExit(f"输入文件不存在：{path}")

    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise SystemExit(f"输入第 {line_number} 行不是合法 JSON：{exc}")

            if not isinstance(record, dict):
                raise SystemExit(f"输入第 {line_number} 行不是 JSON 对象。")
            for field in ("query", "solution", "answer"):
                if not isinstance(record.get(field), str) or not record[field].strip():
                    raise SystemExit(f"输入第 {line_number} 行的 {field} 缺失或为空。")

            records.append(record)
            if limit is not None and len(records) >= limit:
                break

    return records


def load_completed(
    output_path: Path, records: list[dict[str, Any]]
) -> set[int]:
    if not output_path.exists():
        return set()

    source_indices: dict[tuple[str, str, str], list[int]] = {}
    for index, record in enumerate(records):
        key = record["query"]
        source_indices.setdefault(key, []).append(index)

    used_per_key: dict[tuple[str, str, str], int] = {}
    completed: set[int] = set()
    with output_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                result = json.loads(line)
            except json.JSONDecodeError as exc:
                raise SystemExit(f"已有输出第 {line_number} 行损坏：{exc}")

            if not isinstance(result, dict):
                raise SystemExit(f"已有输出第 {line_number} 行不是 JSON 对象。")
            key = result.get("query", "")
            candidates = source_indices.get(key)
            occurrence = used_per_key.get(key, 0)
            if not candidates or occurrence >= len(candidates):
                print(f"警告：已有输出第 {line_number} 行与当前输入不一致，将跳过该行并重跑。")
                continue
            index = candidates[occurrence]
            used_per_key[key] = occurrence + 1
            completed.add(index)

    return completed


def endpoint_from_base(base_url: str) -> str:
    base_url = base_url.rstrip("/")
    if base_url.endswith("/chat/completions"):
        return base_url
    return base_url + "/chat/completions"


def make_payload(record: dict[str, Any], retry_note: str = "") -> dict[str, Any]:
    input_data = {
        "MATH_PROBLEM": record["query"],
        "SOLUTION": record["solution"],
        "FINAL_ANSWER": record["answer"],
    }
    user_prompt = json.dumps(input_data, ensure_ascii=False)
    if retry_note:
        user_prompt += (
            "\nPrevious output was invalid: "
            + retry_note
            + "\nReturn a valid JSON object using the required schema."
        )

    # return {
    #     "model": MODEL_NAME,
    #     "messages": [
    #         {"role": "system", "content": SYSTEM_PROMPT},
    #         {"role": "user", "content": user_prompt},
    #     ],
    #     "thinking": {"type": "enabled"},
    #     "reasoning_effort": "max",
    #     "response_format": {"type": "json_object"},
    #     "max_tokens": MAX_TOKENS,
    #     "stream": False,
    # }
    return {
        "model": MODEL_NAME,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        "chat_template_kwargs":{"enable_thinking":True},
        "reasoning_effort": "max",
        "response_format": {"type": "json_object"},
        "max_tokens": MAX_TOKENS,
        "stream": False,
    }
    

def call_api(payload: dict[str, Any]) -> str:
    request = urllib.request.Request(
        endpoint_from_base(API_BASE_URL),
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {API_KEY}",
            "Content-Type": "application/json",
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT) as response:
            data = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:1500]
        raise ReviewError(f"HTTP {exc.code}: {detail}") from exc
    except (urllib.error.URLError, TimeoutError) as exc:
        raise ReviewError(f"请求失败：{exc}") from exc
    except json.JSONDecodeError as exc:
        raise ReviewError("API 返回不是合法 JSON。") from exc

    try:
        content = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise ReviewError(f"API 响应缺少 message.content：{str(data)[:1000]}") from exc
    if not isinstance(content, str) or not content.strip():
        raise ReviewError("模型返回了空内容。")
    return content


def parse_json_object(text: str) -> dict[str, Any]:
    text = text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()

    try:
        result = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ReviewError(f"模型输出不是合法 JSON：{exc}") from exc
    if not isinstance(result, dict):
        raise ReviewError("模型输出必须是 JSON 对象。")
    return result


def validate_review(review: dict[str, Any]) -> dict[str, Any]:
    if set(review) != REQUIRED_FIELDS:
        missing = sorted(REQUIRED_FIELDS - set(review))
        extra = sorted(set(review) - REQUIRED_FIELDS)
        raise ReviewError(f"字段不符，缺少 {missing}，多出 {extra}。")

    status = review["status"]
    if status not in {"PASS", "REVISED", "UNRESOLVED"}:
        raise ReviewError("status 无效。")
    if type(review["original_solution_valid"]) is not bool:
        raise ReviewError("original_solution_valid 必须是布尔值。")
    if type(review["original_answer_correct"]) is not bool:
        raise ReviewError("original_answer_correct 必须是布尔值。")
    if not isinstance(review["issue_types"], list) or not all(
        isinstance(x, str) for x in review["issue_types"]
    ):
        raise ReviewError("issue_types 必须是字符串数组。")
    if set(review["issue_types"]) - ISSUE_TYPES:
        raise ReviewError("issue_types 含未定义标签。")
    for field in ("critique", "revised_solution", "revised_answer", "confidence"):
        if not isinstance(review[field], str):
            raise ReviewError(f"{field} 必须是字符串。")

    if status == "PASS":
        if not review["original_solution_valid"] or not review["original_answer_correct"]:
            raise ReviewError("PASS 时两个正确性字段必须为 true。")
        if review["issue_types"] or any(
            review[k].strip() for k in ("critique", "revised_solution", "revised_answer")
        ):
            raise ReviewError("PASS 时问题与修订字段必须为空。")
        if review["confidence"] != "high":
            raise ReviewError("PASS 时 confidence 必须为 high。")

    elif status == "REVISED":
        if not review["issue_types"] or not review["critique"].strip():
            raise ReviewError("REVISED 时必须说明实质问题。")
        if not review["revised_solution"].strip() or not review["revised_answer"].strip():
            raise ReviewError("REVISED 时必须给出完整修订结果。")
        if review["confidence"] != "high":
            raise ReviewError("REVISED 时 confidence 必须为 high。")

    else:
        if not review["critique"].strip():
            raise ReviewError("UNRESOLVED 时必须说明原因。")
        if review["revised_solution"].strip() or review["revised_answer"].strip():
            raise ReviewError("UNRESOLVED 时修订字段必须为空。")
        if review["confidence"] not in {"medium", "low"}:
            raise ReviewError("UNRESOLVED 时 confidence 必须为 medium 或 low。")

    return review


def process_one(index: int, record: dict[str, Any]) -> dict[str, Any]:
    retry_note = ""
    last_error = ""

    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            review = validate_review(parse_json_object(call_api(make_payload(record, retry_note))))
            result = dict(record)
            result["review"] = review
            result["clean_solution"] = (
                record["solution"] if review["status"] == "PASS"
                else review["revised_solution"] if review["status"] == "REVISED"
                else None
            )
            result["clean_answer"] = (
                record["answer"] if review["status"] == "PASS"
                else review["revised_answer"] if review["status"] == "REVISED"
                else None
            )
            return result
        except ReviewError as exc:
            last_error = str(exc)
            retry_note = last_error[:500]
            if attempt < MAX_ATTEMPTS:
                time.sleep(min(2 ** (attempt - 1), 20) + random.random())

    raise ReviewError(last_error or "未知错误")


def append_jsonl(handle: Any, record: dict[str, Any]) -> None:
    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    handle.flush()
    os.fsync(handle.fileno())


def main() -> int:
    args = parse_args()
    if not API_BASE_URL or not API_KEY or not MODEL_NAME:
        raise SystemExit("请先填写 API_BASE_URL、API_KEY 和 MODEL_NAME。")
    if args.workers < 1:
        raise SystemExit("--workers 必须大于等于 1。")

    records = load_jsonl(args.input.resolve(), args.limit)
    output_path = args.output.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    completed = load_completed(output_path, records)
    pending = [(i, r) for i, r in enumerate(records) if i not in completed]
    errors_path = output_path.with_suffix(output_path.suffix + ".errors.jsonl")

    print(
        f"总计 {len(records)}，已完成 {len(completed)}，"
        f"待处理 {len(pending)}，并发 {args.workers}"
    )
    if not pending:
        return 0

    counts = {"PASS": 0, "REVISED": 0, "UNRESOLVED": 0, "FAILED": 0}
    with output_path.open("a", encoding="utf-8") as output_handle, \
        errors_path.open("a", encoding="utf-8") as error_handle, \
        ThreadPoolExecutor(max_workers=args.workers) as executor:

        futures = {
            executor.submit(process_one, index, record): (index, record)
            for index, record in pending
        }
        for done, future in enumerate(as_completed(futures), 1):
            index, record = futures[future]
            try:
                result = future.result()
                append_jsonl(output_handle, result)
                counts[result["review"]["status"]] += 1
            except Exception as exc:
                append_jsonl(
                    error_handle,
                    {
                        "input_index": index,
                        "query": record["query"],
                        "error": str(exc),
                    },
                )
                counts["FAILED"] += 1

            print(
                f"\r本次 {done}/{len(pending)} | "
                f"PASS {counts['PASS']} | REVISED {counts['REVISED']} | "
                f"UNRESOLVED {counts['UNRESOLVED']} | FAILED {counts['FAILED']}",
                end="",
                flush=True,
            )

    print()
    print(f"结果已写入：{output_path}")
    if counts["FAILED"]:
        print(f"失败记录：{errors_path}")
        return 2
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\n已中断；已写入的结果可在下次运行时续跑。", file=sys.stderr)
        raise SystemExit(130)


