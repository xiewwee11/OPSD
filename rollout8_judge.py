#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import concurrent.futures as futures
import json
import os
import re
import time
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from typing import Any, Iterable

import requests


DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")
DEEPSEEK_BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
DEEPSEEK_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-v4-flash")

WORKERS = 32
TIMEOUT = 300
# 包含首次请求在内，最多尝试 3 次。
RETRIES = 2


SYSTEM_PROMPT = r"""
You are a judge for mathematical answers.

Determine whether the candidate answer is mathematically equivalent to the
reference answer for the given problem.

Rules:
1. Accept mathematically equivalent forms, such as equivalent fractions,
   decimals, radicals, expressions, sets, intervals, and reordered solution sets.
2. For a problem with multiple answers, all required answers must be present and
   no extra incorrect answers may be included.
3. Do not repair the problem or silently round a value unless the problem or
   reference answer requires rounding.

Return exactly one JSON object:
{"correct": true}
or
{"correct": false}
""".strip()


def read_jsonl(path: str) -> Iterable[dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue

            try:
                row = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSON at {path}:{line_no}: {e}") from e

            if not isinstance(row, dict):
                raise ValueError(f"Expected JSON object at {path}:{line_no}")

            yield row


def write_jsonl(path: str, rows: Iterable[dict[str, Any]]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def extract_boxed_answers(text: Any) -> list[str]:
    s = str(text or "")
    answers: list[str] = []
    pattern = re.compile(r"\\(?:boxed)\s*\{")

    for match in pattern.finditer(s):
        start = match.end()
        depth = 1
        i = start

        while i < len(s):
            if s[i] == "{" and (i == 0 or s[i - 1] != "\\"):
                depth += 1
            elif s[i] == "}" and (i == 0 or s[i - 1] != "\\"):
                depth -= 1
                if depth == 0:
                    answers.append(s[start:i].strip())
                    break
            i += 1

    return answers


def get_last_boxed_answer(text: Any) -> str | None:
    answers = extract_boxed_answers(text)
    return answers[-1] if answers else None


def normalize_answer(text: Any) -> str:
    s = str(text or "").strip()

    replacements = {
        "−": "-",
        "–": "-",
        "—": "-",
        "×": r"\cdot",
        r"\dfrac": r"\frac",
        r"\tfrac": r"\frac",
        r"\left": "",
        r"\right": "",
        r"\,": "",
        r"\!": "",
        r"\;": "",
        r"\:": "",
    }
    for old, new in replacements.items():
        s = s.replace(old, new)

    s = re.sub(r"\\(?:text|mathrm)\{([^{}]*)\}", r"\1", s)
    s = s.strip().strip("`*$")
    s = re.sub(r"\s+", "", s)
    s = re.sub(r"[。．;；]+$", "", s)
    return s


def call_deepseek(
    problem: str,
    candidate_answer: str,
    reference_answer: str,
    api_key: str,
    base_url: str,
    model: str,
    timeout: int,
) -> bool:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Problem:\n{problem}\n\n"
                    f"Reference answer:\n{reference_answer}\n\n"
                    f"Candidate answer:\n{candidate_answer}"
                ),
            },
        ],
        "thinking": {"type": "disabled"},
        "response_format": {"type": "json_object"},
        "temperature": 0,
        "max_tokens": 128,
        "stream": False,
    }

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    url = base_url.rstrip("/") + "/chat/completions"
    last_error: Exception | None = None

    for attempt in range(RETRIES):
        try:
            result = requests.post(
                url,
                headers=headers,
                json=payload,
                timeout=timeout,
            )

            if result.status_code != 200:
                raise RuntimeError(
                    f"HTTP {result.status_code}: {result.text[:500]}"
                )

            content = result.json()["choices"][0]["message"]["content"]
            parsed = json.loads(content)

            if not isinstance(parsed.get("correct"), bool):
                raise ValueError(f"Invalid judge response: {content}")

            return parsed["correct"]

        except Exception as e:
            last_error = e
            if attempt + 1 < RETRIES:
                time.sleep(2**attempt)

    raise RuntimeError(str(last_error))


def problem_key(row: dict[str, Any]) -> tuple[str, str, str]:
    """避免不同提示类型或模型类型的结果被错误合并。"""
    return (
        str(row.get("problem_id", "")),
        str(row.get("prompt_type", "")),
        str(row.get("model_type", "")),
    )


def judge_one(
    row: dict[str, Any],
    args: argparse.Namespace,
) -> tuple[tuple[str, str, str], bool]:
    problem = str(row.get("problem_text") or row.get("problem") or "")
    gold = str(row.get("final_answer") or row.get("answer") or "")
    response = str(row.get("response") or "")

    if not gold.strip():
        raise ValueError(
            f"Missing final_answer for problem_id={row.get('problem_id')}"
        )

    candidate_answer = get_last_boxed_answer(response)
    reference_answer = get_last_boxed_answer(gold) or gold

    # 没有 boxed 答案时，直接判错。
    if candidate_answer is None:
        correct = False
    # 最后一个 boxed 与参考答案直接相同，不调用 LLM。
    elif normalize_answer(candidate_answer) == normalize_answer(reference_answer):
        correct = True
    # 直接比较不同，再交给 LLM 判断数学等价性。
    else:
        correct = call_deepseek(
            problem=problem,
            candidate_answer=candidate_answer,
            reference_answer=reference_answer,
            api_key=args.api_key,
            base_url=args.base_url,
            model=args.model,
            timeout=args.timeout,
        )

    return problem_key(row), bool(correct)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Judge one model's rollout results and output whether each problem "
            "is solved within the expected number of rollouts."
        )
    )
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--expected_rollouts", type=int, default=8)
    parser.add_argument("--workers", type=int, default=WORKERS)
    parser.add_argument("--timeout", type=int, default=TIMEOUT)
    parser.add_argument("--api_key", default=DEEPSEEK_API_KEY)
    parser.add_argument("--base_url", default=DEEPSEEK_BASE_URL)
    parser.add_argument("--model", default=DEEPSEEK_MODEL)
    args = parser.parse_args()

    if not args.api_key:
        raise ValueError(
            "Missing DeepSeek API key. Set DEEPSEEK_API_KEY or use --api_key."
        )
    if args.expected_rollouts <= 0:
        raise ValueError("--expected_rollouts must be greater than 0")

    rows = list(read_jsonl(args.input))

    source_counts: dict[tuple[str, str, str], int] = {}
    judgments: dict[tuple[str, str, str], list[bool]] = {}
    failed_counts: dict[tuple[str, str, str], int] = {}
    problem_info: dict[tuple[str, str, str], dict[str, str]] = {}

    for row in rows:
        key = problem_key(row)
        source_counts[key] = source_counts.get(key, 0) + 1
        judgments.setdefault(key, [])
        failed_counts.setdefault(key, 0)

        # 同一道题有多条 rollout，只需保存一份题目和参考答案。
        problem_info.setdefault(
            key,
            {
                "problem_text": str(
                    row.get("problem_text") or row.get("problem") or ""
                ),
                "final_answer": str(
                    row.get("final_answer") or row.get("answer") or ""
                ),
            },
        )

    failed = 0
    with futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        future_map = {
            executor.submit(judge_one, row, args): problem_key(row)
            for row in rows
        }

        for finished, future in enumerate(futures.as_completed(future_map), 1):
            key = future_map[future]

            try:
                result_key, correct = future.result()
                judgments[result_key].append(correct)
            except Exception as e:
                failed += 1
                failed_counts[key] += 1
                print(f"failed {key}: {e}")

            if finished % 10 == 0 or finished == len(future_map):
                print(f"finished {finished}/{len(future_map)}, failed={failed}")

    output_rows: list[dict[str, Any]] = []
    solved = 0
    unsolved = 0
    correct_problem_ids: list[str] = []
    wrong_problem_ids: list[str] = []

    for key in sorted(source_counts):
        problem_id, prompt_type, model_type = key
        group_judgments = judgments[key]

        if any(group_judgments):
            # 至少一次答对，即该题在 rollout@K 内解决。
            correct = True
            status = "correct"
            solved += 1
            correct_problem_ids.append(problem_id)
        else:
            # 没有任何一次被判断为正确，统一归入 wrong。
            correct = False
            status = "wrong"
            unsolved += 1
            wrong_problem_ids.append(problem_id)

        info = problem_info[key]
        result: dict[str, Any] = {
            "problem_id": problem_id,
            "problem_text": info["problem_text"],
            "final_answer": info["final_answer"],
            "correct": correct,
            "correct_count": sum(group_judgments),
            "status": status,
        }
        if prompt_type:
            result["prompt_type"] = prompt_type
        if model_type:
            result["model_type"] = model_type

        output_rows.append(result)

    write_jsonl(args.output, output_rows)


if __name__ == "__main__":
    main()
