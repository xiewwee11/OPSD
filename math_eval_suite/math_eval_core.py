#!/usr/bin/env python3
"""Shared OpenAI-compatible evaluator for the local math benchmarks.

Each benchmark directory contains a small configuration entry point.  This
module owns generation, resumable JSONL output, answer extraction and metric
aggregation so the benchmark suite uses exactly the same sampling semantics.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import random
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence


@dataclass(frozen=True)
class Benchmark:
    name: str
    hf_dataset: str
    hf_split: str
    local_filename: str
    question_keys: tuple[str, ...]
    answer_keys: tuple[str, ...] = ("answer", "target", "ground_truth")
    id_keys: tuple[str, ...] = ("id", "problem_id", "problem_idx", "unique_id")
    grader: str = "integer"


def build_parser(benchmark: Benchmark, script_dir: Path) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=f"Evaluate one model on {benchmark.name} with Avg@N and pass@N."
    )
    parser.add_argument("--mode", choices=("all", "generate", "score"), default="all")
    parser.add_argument("--dataset", type=Path, default=script_dir / "data" / benchmark.local_filename)
    parser.add_argument("--hf-dataset", default=benchmark.hf_dataset)
    parser.add_argument("--hf-split", default=benchmark.hf_split)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", help="Served model name; required for generation.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument("--concurrency", type=int, default=32)
    parser.add_argument("--n", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=12288)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=-1)
    parser.add_argument("--min-p", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--thinking", choices=("default", "on", "off"), default="default")
    parser.add_argument("--timeout", type=float, default=900.0)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--retry-backoff", type=float, default=2.0)
    parser.add_argument("--system-prompt", default="")
    parser.add_argument(
        "--user-template",
        default=(
            "{question}\n\nReason step by step. End your response with exactly one final "
            "answer in the form \\boxed{{answer}}. Do not write anything after the box."
        ),
    )
    parser.add_argument(
        "--allow-answer-fallback",
        action="store_true",
        help=(
            "Also accept an unboxed 'final answer' marker or a short final line. "
            "Disabled by default so reported results use strict boxed-answer grading."
        ),
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--allow-hf-fallback",
        action="store_true",
        help="Load from Hugging Face if the local --dataset file is absent.",
    )
    return parser


def first_value(row: dict[str, Any], keys: Iterable[str]) -> Any:
    for key in keys:
        value = row.get(key)
        if value is not None:
            return value
    return None


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"Expected an object at {path}:{line_number}")
            rows.append(value)
    return rows


def load_local(path: Path) -> list[dict[str, Any]]:
    if path.suffix.lower() == ".jsonl":
        return read_jsonl(path)
    with path.open("r", encoding="utf-8-sig") as handle:
        payload = json.load(handle)
    if isinstance(payload, list):
        rows = payload
    elif isinstance(payload, dict):
        rows = next(
            (payload[key] for key in ("data", "test", "train", "items") if isinstance(payload.get(key), list)),
            [payload],
        )
    else:
        raise ValueError(f"Expected JSON list/object in {path}")
    if not all(isinstance(row, dict) for row in rows):
        raise ValueError(f"Every row in {path} must be an object")
    return rows


def load_rows(args: argparse.Namespace, benchmark: Benchmark) -> list[dict[str, Any]]:
    if args.dataset.is_file():
        return load_local(args.dataset)
    if not args.allow_hf_fallback:
        raise FileNotFoundError(
            f"Dataset not found: {args.dataset}. Run this benchmark's prepare_dataset.py first, "
            "or pass --allow-hf-fallback."
        )
    try:
        from datasets import load_dataset  # type: ignore
    except ImportError as exc:
        raise RuntimeError("Hugging Face fallback requires: pip install datasets") from exc
    return [dict(row) for row in load_dataset(args.hf_dataset, split=args.hf_split)]


def last_boxed(text: str) -> str | None:
    found: list[tuple[int, str]] = []
    for marker in ("\\boxed",):
        offset = 0
        while True:
            position = text.find(marker, offset)
            if position < 0:
                break
            start = position + len(marker)
            while start < len(text) and text[start].isspace():
                start += 1
            if start >= len(text) or text[start] != "{":
                offset = start + 1
                continue
            depth = 0
            for end in range(start, len(text)):
                if text[end] == "{":
                    depth += 1
                elif text[end] == "}":
                    depth -= 1
                    if depth == 0:
                        found.append((position, text[start + 1 : end].strip()))
                        offset = end + 1
                        break
            else:
                offset = start + 1
    return max(found, default=(-1, None), key=lambda item: item[0])[1]


def extract_answer(text: str, allow_fallback: bool = False) -> tuple[str | None, str]:
    boxed = last_boxed(text)
    if boxed:
        return boxed, "boxed"
    if not allow_fallback:
        return None, "none"
    marker = re.compile(
        r"(?:final\s+answer|answer|答案)\s*(?:is|=|:|为)?\s*(.+?)\s*$",
        re.IGNORECASE | re.MULTILINE,
    )
    matches = marker.findall(text)
    if matches:
        return matches[-1].strip().strip(".$"), "answer_marker"
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if lines and len(lines[-1]) <= 160:
        return lines[-1].strip().strip(".$"), "last_line"
    return None, "none"


def reference_answer(row: dict[str, Any], benchmark: Benchmark) -> Any:
    answer = first_value(row, benchmark.answer_keys)
    if answer is not None:
        return answer
    solution = row.get("solution")
    if solution is not None:
        answer = last_boxed(str(solution))
    return answer


def normalise_rows(rows: Sequence[dict[str, Any]], benchmark: Benchmark) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index, row in enumerate(rows):
        question = first_value(row, benchmark.question_keys)
        answer = reference_answer(row, benchmark)
        if question is None or answer is None:
            raise ValueError(f"{benchmark.name} row {index} lacks a question or answer")
        item_id = first_value(row, benchmark.id_keys)
        item_id = str(index if item_id is None else item_id)
        if item_id in seen:
            item_id = f"{item_id}-{index}"
        seen.add(item_id)
        result.append({"id": item_id, "question": str(question), "answer": str(answer).strip()})
    if not result:
        raise ValueError("Dataset is empty")
    return result


def integer_value(value: Any) -> int | None:
    text = str(value).strip().replace(",", "").replace("$", "")
    text = re.sub(r"\\(?:text|mathrm)\{([^{}]*)\}", r"\1", text).strip()
    match = re.fullmatch(r"[{}()\s]*([+-]?\d+)[{}()\s]*", text)
    return int(match.group(1)) if match else None


def string_normal_form(value: Any) -> str:
    text = str(value).strip().lower().replace("$", "")
    text = text.replace("\\left", "").replace("\\right", "")
    text = re.sub(r"\s+", "", text)
    return text.rstrip(".,")


def math_verify_input(value: Any) -> str:
    """Normalise a boxed answer before passing it to math_verify.

    MATH-500 contains three currency answers such as ``\\$32,\\!348``. The
    escaped dollar sign is a currency symbol, not a math delimiter, and
    math_verify 0.8.0 otherwise fails even when that answer is compared with
    itself. Removing currency/spacing markup and thousands separators makes
    those references parse as their intended numeric values.
    """
    text = str(value).strip().replace(r"\$", "").replace(r"\!", "")
    # Remove commas only when the entire answer is one thousands-formatted
    # number. This must not rewrite tuple/interval answers such as (12,102).
    if re.fullmatch(r"[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?", text):
        text = text.replace(",", "")
    if len(text) >= 2 and text.startswith("$") and text.endswith("$"):
        text = text[1:-1].strip()
    return f"${text}$"


def math_equal(prediction: str, reference: str) -> tuple[bool, str]:
    """Use math_verify when installed, retaining a conservative fallback."""
    try:
        from math_verify import parse, verify  # type: ignore

        predicted = math_verify_input(prediction)
        expected = math_verify_input(reference)
        verified = bool(
            verify(
                parse(expected, fallback_mode="no_fallback"),
                parse(predicted, fallback_mode="no_fallback"),
                timeout_seconds=5,
            )
        )
        if verified:
            return True, "math_verify"
        method = "normalized_string_after_math_verify_false"
    except ImportError:
        method = "normalized_string_no_math_verify"
    except Exception:
        method = "normalized_string_after_math_verify_error"
    return string_normal_form(prediction) == string_normal_form(reference), method


def grade(prediction: str | None, reference: str, grader: str) -> tuple[bool, str]:
    if prediction is None:
        return False, "no_answer"
    if grader == "integer":
        predicted_int = integer_value(prediction)
        reference_int = integer_value(reference)
        return (
            predicted_int is not None and reference_int is not None and predicted_int == reference_int,
            "integer",
        )
    return math_equal(prediction, reference)


def request_json(url: str, payload: dict[str, Any], api_key: str, timeout: float) -> dict[str, Any]:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            result = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code}: {detail[:1000]}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Cannot reach {url}: {exc.reason}") from exc
    if not isinstance(result, dict) or result.get("error"):
        raise RuntimeError(f"Invalid API response: {str(result)[:1000]}")
    return result


def messages_for(question: str, args: argparse.Namespace) -> list[dict[str, str]]:
    try:
        user = args.user_template.format(question=question)
    except (KeyError, IndexError, ValueError) as exc:
        raise ValueError("--user-template must contain {question}; escape literal braces as {{ and }}") from exc
    messages: list[dict[str, str]] = []
    if args.system_prompt:
        messages.append({"role": "system", "content": args.system_prompt})
    messages.append({"role": "user", "content": user})
    return messages


def sample_seed(base_seed: int, item_id: str, sample_id: int, n: int) -> int:
    digest = hashlib.sha256(item_id.encode("utf-8")).digest()
    return (base_seed + int.from_bytes(digest[:4], "big") * n + sample_id) % 2_147_483_647


def generate_one(item: dict[str, Any], sample_id: int, args: argparse.Namespace) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": args.model,
        "messages": messages_for(item["question"], args),
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "min_p": args.min_p,
        "seed": sample_seed(args.seed, item["id"], sample_id, args.n),
        "n": 1,
    }
    if args.thinking != "default":
        payload["chat_template_kwargs"] = {"enable_thinking": args.thinking == "on"}
    started = time.perf_counter()
    last_error = "unknown error"
    for attempt in range(args.retries + 1):
        try:
            response = request_json(
                args.base_url.rstrip("/") + "/chat/completions", payload, args.api_key, args.timeout
            )
            choice = response["choices"][0]
            content = choice.get("message", {}).get("content", "")
            if isinstance(content, list):
                content = "".join(
                    part.get("text", "") for part in content if isinstance(part, dict)
                )
            return {
                "id": item["id"], "sample_id": sample_id, "status": "ok",
                "question": item["question"], "reference_answer": item["answer"],
                "response": str(content), "finish_reason": choice.get("finish_reason"),
                "usage": response.get("usage"),
                "latency_seconds": round(time.perf_counter() - started, 3),
            }
        except Exception as exc:
            last_error = str(exc)
            if attempt < args.retries:
                time.sleep(min(30.0, args.retry_backoff * (2**attempt)) + random.random())
    return {
        "id": item["id"], "sample_id": sample_id, "status": "error",
        "question": item["question"], "reference_answer": item["answer"],
        "error": last_error, "latency_seconds": round(time.perf_counter() - started, 3),
    }


def latest_generations(path: Path) -> dict[tuple[str, int], dict[str, Any]]:
    if not path.is_file():
        return {}
    result: dict[tuple[str, int], dict[str, Any]] = {}
    for row in read_jsonl(path):
        if "id" in row and "sample_id" in row:
            result[(str(row["id"]), int(row["sample_id"]))] = row
    return result


def generation_config(args: argparse.Namespace, benchmark: Benchmark) -> dict[str, Any]:
    return {
        # JSON-normalise tuples now so a config read from disk compares equal on resume.
        "benchmark": json.loads(json.dumps(asdict(benchmark))),
        "model": args.model, "base_url": args.base_url,
        "n": args.n, "max_tokens": args.max_tokens, "temperature": args.temperature,
        "top_p": args.top_p, "top_k": args.top_k, "min_p": args.min_p,
        "seed": args.seed, "thinking": args.thinking,
        "system_prompt": args.system_prompt, "user_template": args.user_template,
        "allow_answer_fallback": args.allow_answer_fallback,
    }


def validate_resume(args: argparse.Namespace, benchmark: Benchmark, config_path: Path) -> None:
    current = generation_config(args, benchmark)
    if config_path.is_file() and not args.overwrite:
        previous = json.loads(config_path.read_text(encoding="utf-8"))
        if previous != current:
            raise ValueError(
                f"Generation settings differ from {config_path}. Use another --output-dir or --overwrite."
            )
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(json.dumps(current, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def generate(args: argparse.Namespace, benchmark: Benchmark, rows: list[dict[str, Any]], path: Path) -> None:
    if args.n < 1 or args.concurrency < 1 or args.retries < 0:
        raise ValueError("--n/--concurrency must be >= 1 and --retries must be >= 0")
    messages_for(rows[0]["question"], args)
    existing = {} if args.overwrite else latest_generations(path)
    completed_existing = {
        key: row for key, row in existing.items() if row.get("status") == "ok"
    }
    jobs = [
        (item, sample_id) for item in rows for sample_id in range(args.n)
        if (item["id"], sample_id) not in completed_existing
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    completed = len(completed_existing)
    total = len(rows) * args.n
    print(f"generation_total={total} pending={len(jobs)} output={path}", flush=True)
    with path.open("w" if args.overwrite else "a", encoding="utf-8") as handle:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            futures = [pool.submit(generate_one, item, sample_id, args) for item, sample_id in jobs]
            for future in concurrent.futures.as_completed(futures):
                row = future.result()
                with lock:
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                    handle.flush()
                completed += 1
                print(
                    f"progress={completed}/{total} id={row['id']} sample={row['sample_id']} "
                    f"status={row['status']}", flush=True,
                )


def score(
    args: argparse.Namespace,
    benchmark: Benchmark,
    rows: list[dict[str, Any]],
    generations_path: Path,
    comparison_path: Path,
    summary_path: Path,
) -> dict[str, Any]:
    generations = latest_generations(generations_path)
    counts: Counter[str] = Counter()
    correct_samples = 0
    passed_problems = 0
    comparison_path.parent.mkdir(parents=True, exist_ok=True)
    with comparison_path.open("w", encoding="utf-8") as handle:
        for item in rows:
            problem_correct = False
            for sample_id in range(args.n):
                generated = generations.get((item["id"], sample_id))
                result: dict[str, Any] = {
                    "id": item["id"], "sample_id": sample_id,
                    "question": item["question"], "reference_answer": item["answer"],
                }
                if generated is None:
                    status, is_correct = "missing_result", False
                elif generated.get("status") != "ok":
                    status, is_correct = "generation_error", False
                    result["error"] = generated.get("error")
                else:
                    prediction, extraction = extract_answer(
                        str(generated.get("response", "")), args.allow_answer_fallback
                    )
                    is_correct, grading = grade(prediction, item["answer"], benchmark.grader)
                    status = "correct" if is_correct else ("no_answer" if prediction is None else "incorrect")
                    result.update({
                        "predicted_answer": prediction, "extraction_method": extraction,
                        "grading_method": grading, "model_response": generated.get("response", ""),
                    })
                result.update({"status": status, "is_correct": is_correct})
                counts[status] += 1
                correct_samples += int(is_correct)
                problem_correct = problem_correct or is_correct
                handle.write(json.dumps(result, ensure_ascii=False) + "\n")
            passed_problems += int(problem_correct)

    total_problems = len(rows)
    total_samples = total_problems * args.n
    avg_at_n = correct_samples / total_samples if total_samples else 0.0
    pass_at_n = passed_problems / total_problems if total_problems else 0.0
    summary = {
        "dataset": benchmark.name,
        "dataset_source": str(args.dataset),
        "model": args.model,
        "num_problems": total_problems,
        "samples_per_problem": args.n,
        "total_samples": total_samples,
        "correct_samples": correct_samples,
        "passed_problems": passed_problems,
        f"avg_at_{args.n}": avg_at_n,
        f"pass_at_{args.n}": pass_at_n,
        f"avg_at_{args.n}_pct": 100.0 * avg_at_n,
        f"pass_at_{args.n}_pct": 100.0 * pass_at_n,
        "avg_at_n_definition": "correct generations / (problems * n)",
        "pass_at_n_definition": "problems with at least one correct generation / problems",
        "status_counts": dict(sorted(counts.items())),
        "generation": generation_config(args, benchmark),
        "generations_file": str(generations_path),
        "comparison_file": str(comparison_path),
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def run(benchmark: Benchmark, script_dir: Path, argv: Sequence[str] | None = None) -> int:
    args = build_parser(benchmark, script_dir).parse_args(argv)
    if args.mode != "score" and not args.model:
        raise ValueError("--model is required for generation")
    if benchmark.grader == "math" and args.mode in ("all", "score"):
        try:
            import math_verify  # type: ignore  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                "This benchmark requires math_verify for reliable equivalence grading. "
                f"Install it with: pip install -r {script_dir / 'requirements.txt'}"
            ) from exc
    rows = normalise_rows(load_rows(args, benchmark), benchmark)
    output_dir: Path = args.output_dir
    generations_path = output_dir / "generations.jsonl"
    comparison_path = output_dir / "comparison.jsonl"
    summary_path = output_dir / "summary.json"
    if args.mode in ("all", "generate"):
        validate_resume(args, benchmark, output_dir / "run_config.json")
        generate(args, benchmark, rows, generations_path)
    if args.mode in ("all", "score"):
        summary = score(args, benchmark, rows, generations_path, comparison_path, summary_path)
        incomplete = sum(
            summary["status_counts"].get(name, 0)
            for name in ("missing_result", "generation_error")
        )
        if incomplete:
            raise RuntimeError(
                f"Evaluation is incomplete: {incomplete} samples are missing or failed. "
                "Run the same command again to retry them; they were not counted as completed."
            )
    return 0


def prepare(benchmark: Benchmark, output: Path | None = None) -> int:
    parser = argparse.ArgumentParser(description=f"Download {benchmark.name} as JSONL.")
    parser.add_argument("--dataset", default=benchmark.hf_dataset)
    parser.add_argument("--split", default=benchmark.hf_split)
    parser.add_argument("--output", type=Path, default=output)
    args = parser.parse_args()
    if args.output is None:
        raise ValueError("No default output path configured")
    try:
        from datasets import load_dataset  # type: ignore
    except ImportError as exc:
        raise RuntimeError("Install the dataset dependency with: pip install datasets") from exc
    dataset = load_dataset(args.dataset, split=args.split)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for row in dataset:
            handle.write(json.dumps(dict(row), ensure_ascii=False) + "\n")
    print(f"saved={args.output} rows={len(dataset)} source={args.dataset}:{args.split}")
    return 0


def guarded_main(function: Any) -> None:
    try:
        raise SystemExit(function())
    except (FileNotFoundError, KeyError, RuntimeError, ValueError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
