#!/usr/bin/env python3
"""Run and score AIME 2025 against an OpenAI-compatible vLLM server.

The evaluator intentionally uses only Python's standard library for the HTTP
client.  This keeps it usable in the same environment that starts vLLM without
requiring the OpenAI Python SDK.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import random
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable


DEFAULT_HF_DATASET = "test-time-compute/aime_2025"
DEFAULT_HF_SPLIT = "train"
DEFAULT_BASE_URL = "http://127.0.0.1:8000/v1"
DEFAULT_SYSTEM_PROMPT = (
    "You are a rigorous mathematical problem solver. Think through the problem "
    "carefully and give the final answer as an integer from 0 to 999."
)
DEFAULT_USER_TEMPLATE = (
    "Solve the following AIME problem. Reason step by step. End your response "
    "with exactly one final integer answer from 0 to 999 in the form "
    "\\boxed{{answer}}. Do not write anything after the box.\n\nProblem:\n{question}"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate answers from vLLM and score them on AIME 2025."
    )
    parser.add_argument(
        "--mode", choices=("generate", "score", "all"), default="all",
        help="all runs generation then scoring; score only reads an existing JSONL.",
    )
    parser.add_argument(
        "--dataset", type=Path,
        help="Local .jsonl/.json file. If omitted, load --hf-dataset with datasets.",
    )
    parser.add_argument("--hf-dataset", default=DEFAULT_HF_DATASET)
    parser.add_argument("--hf-split", default=DEFAULT_HF_SPLIT)
    parser.add_argument(
        "--output-dir", type=Path,
        help="结果目录；未指定时自动使用 outputs/<model-name>/。",
    )
    parser.add_argument("--generations", type=Path, help="Existing generation JSONL.")
    parser.add_argument("--comparison", type=Path, help="Scored per-sample JSONL path.")
    parser.add_argument("--summary", type=Path, help="Summary JSON path.")

    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument("--model", default=None, help="vLLM served model name.")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=16384)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=-1)
    parser.add_argument("--min-p", type=float, default=0.0)
    parser.add_argument(
        "--thinking", choices=("default", "on", "off"), default="default",
        help=("Set Qwen3 chat-template thinking mode per request; default leaves "
              "the model template behavior unchanged."),
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n", type=int, default=1, help="Samples per problem (for pass@k).")
    parser.add_argument(
        "--pass-k", type=int, default=None,
        help="Calculate pass@k from the first k samples; defaults to n.",
    )
    parser.add_argument("--timeout", type=float, default=900.0)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--retry-backoff", type=float, default=2.0)
    parser.add_argument("--system-prompt", default=DEFAULT_SYSTEM_PROMPT)
    parser.add_argument("--user-template", default=DEFAULT_USER_TEMPLATE)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--allow-fallback",
        action="store_true",
        help=(
            "Also accept an unboxed final-answer marker or short final line. "
            "Disabled by default so reported results use strict boxed-answer grading."
        ),
    )
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_number}: {exc}") from exc
            if not isinstance(value, dict):
                raise ValueError(f"Expected an object at {path}:{line_number}")
            rows.append(value)
    return rows


def load_local_dataset(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    if path.suffix.lower() == ".jsonl":
        return read_jsonl(path)
    with path.open("r", encoding="utf-8-sig") as handle:
        payload = json.load(handle)
    if isinstance(payload, list):
        rows = payload
    elif isinstance(payload, dict):
        for key in ("data", "test", "train", "examples", "items"):
            if isinstance(payload.get(key), list):
                rows = payload[key]
                break
        else:
            rows = [payload]
    else:
        raise ValueError(f"Expected a JSON object or list in {path}")
    if not all(isinstance(row, dict) for row in rows):
        raise ValueError(f"Every dataset row must be an object in {path}")
    return rows


def load_hf_dataset(name: str, split: str) -> list[dict[str, Any]]:
    try:
        from datasets import load_dataset  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "No local dataset was supplied and the 'datasets' package is missing. "
            "Run `pip install -r requirements.txt`, or pass --dataset FILE."
        ) from exc
    dataset = load_dataset(name, split=split)
    return [dict(row) for row in dataset]


def first_value(row: dict[str, Any], keys: Iterable[str]) -> Any:
    for key in keys:
        if row.get(key) is not None:
            return row[key]
    return None


def normalise_dataset(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    normalised: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index, row in enumerate(rows, 1):
        question = first_value(row, ("question", "problem", "prompt", "input"))
        answer = first_value(row, ("answer", "solution", "target", "label", "ground_truth"))
        if question is None or answer is None:
            raise ValueError(
                f"Dataset row {index} must contain a question/problem and "
                "answer/solution/target field."
            )
        item_id = first_value(row, ("id", "problem_id", "problem_idx", "index"))
        if item_id is None:
            item_id = index
        item_id = str(item_id)
        if item_id in seen:
            raise ValueError(f"Duplicate dataset id: {item_id}")
        seen.add(item_id)
        normalised.append({
            "id": item_id,
            "question": str(question),
            "answer": str(answer).strip(),
            "metadata": row.get("metadata", {}),
        })
    if not normalised:
        raise ValueError("The dataset is empty")
    return normalised


def build_messages(question: str, system_prompt: str, user_template: str) -> list[dict[str, str]]:
    try:
        user_prompt = user_template.format(question=question)
    except (IndexError, KeyError, ValueError) as exc:
        raise ValueError(
            "--user-template must use {question}; escape literal braces as {{ and }}"
        ) from exc
    messages: list[dict[str, str]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": user_prompt})
    return messages


def json_request(url: str, payload: dict[str, Any], api_key: str, timeout: float) -> dict[str, Any]:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=body,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} from vLLM: {detail[:1000]}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Cannot reach vLLM at {url}: {exc.reason}") from exc
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"vLLM returned invalid JSON: {raw[:500]}") from exc
    if not isinstance(value, dict):
        raise RuntimeError("vLLM response is not a JSON object")
    if value.get("error"):
        raise RuntimeError(f"vLLM API error: {value['error']}")
    return value


def content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, dict) and isinstance(part.get("text"), str):
                parts.append(part["text"])
        return "".join(parts)
    return str(content or "")


def request_one(item: dict[str, Any], sample_id: int, args: argparse.Namespace) -> dict[str, Any]:
    endpoint = args.base_url.rstrip("/") + "/chat/completions"
    payload: dict[str, Any] = {
        "model": args.model,
        "messages": build_messages(item["question"], args.system_prompt, args.user_template),
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "min_p": args.min_p,
        "seed": args.seed + sample_id,
        "n": 1,
    }
    if args.thinking != "default":
        payload["chat_template_kwargs"] = {
            "enable_thinking": args.thinking == "on",
        }
    started = time.perf_counter()
    last_error = "unknown error"
    for attempt in range(args.retries + 1):
        try:
            response = json_request(endpoint, payload, args.api_key, args.timeout)
            choices = response.get("choices")
            if not isinstance(choices, list) or not choices:
                raise RuntimeError("vLLM response has no choices")
            choice = choices[0]
            message = choice.get("message", {}) if isinstance(choice, dict) else {}
            return {
                "id": item["id"],
                "sample_id": sample_id,
                "status": "ok",
                "question": item["question"],
                "reference_answer": item["answer"],
                "metadata": item.get("metadata", {}),
                "messages": payload["messages"],
                "response": content_to_text(message.get("content")),
                "finish_reason": choice.get("finish_reason") if isinstance(choice, dict) else None,
                "usage": response.get("usage"),
                "latency_seconds": round(time.perf_counter() - started, 3),
            }
        except Exception as exc:  # retry transient server/network failures
            last_error = str(exc)
            if attempt < args.retries:
                time.sleep(min(60.0, args.retry_backoff * (2 ** attempt)) + random.random())
    return {
        "id": item["id"],
        "sample_id": sample_id,
        "status": "error",
        "question": item["question"],
        "reference_answer": item["answer"],
        "metadata": item.get("metadata", {}),
        "error": last_error,
        "latency_seconds": round(time.perf_counter() - started, 3),
    }


def generation_key(row: dict[str, Any]) -> tuple[str, int]:
    return str(row.get("id")), int(row.get("sample_id", 0))


def read_latest_generations(path: Path) -> dict[tuple[str, int], dict[str, Any]]:
    if not path.is_file():
        return {}
    latest: dict[tuple[str, int], dict[str, Any]] = {}
    for row in read_jsonl(path):
        if "id" in row:
            latest[generation_key(row)] = row
    return latest


def generate(args: argparse.Namespace, dataset: list[dict[str, Any]], output: Path) -> None:
    if args.concurrency < 1 or args.n < 1 or args.retries < 0:
        raise ValueError("--concurrency and --n must be >= 1; --retries must be >= 0")
    # Validate formatting once before creating hundreds of worker futures.
    build_messages(dataset[0]["question"], args.system_prompt, args.user_template)
    existing = {} if args.overwrite else read_latest_generations(output)
    completed_existing = {
        key: row for key, row in existing.items() if row.get("status") == "ok"
    }
    jobs = [
        (item, sample_id)
        for item in dataset
        for sample_id in range(args.n)
        if (item["id"], sample_id) not in completed_existing
    ]
    output.parent.mkdir(parents=True, exist_ok=True)
    mode = "w" if args.overwrite else "a"
    lock = threading.Lock()
    total = len(dataset) * args.n
    completed = len(completed_existing)
    print(f"generation_total={total} pending={len(jobs)} output={output}")
    with output.open(mode, encoding="utf-8") as handle:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            futures = [pool.submit(request_one, item, sample_id, args) for item, sample_id in jobs]
            for future in concurrent.futures.as_completed(futures):
                row = future.result()
                with lock:
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                    handle.flush()
                completed += 1
                print(
                    f"progress={completed}/{total} id={row['id']} "
                    f"sample={row['sample_id']} status={row['status']}",
                    flush=True,
                )


_BOX_MARKERS = ("\\boxed",)
_ANSWER_WORDS = r"(?:final\s+answer|answer|答案)"


def boxed_values(text: str) -> list[str]:
    found: list[tuple[int, str]] = []
    for marker in _BOX_MARKERS:
        offset = 0
        while True:
            position = text.find(marker, offset)
            if position < 0:
                break
            start = position + len(marker)
            while start < len(text) and text[start].isspace():
                start += 1
            if start >= len(text) or text[start] != "{":
                offset = start
                continue
            depth = 0
            for end in range(start, len(text)):
                if text[end] == "{":
                    depth += 1
                elif text[end] == "}":
                    depth -= 1
                    if depth == 0:
                        found.append((position, text[start + 1:end]))
                        offset = end + 1
                        break
            else:
                offset = start + 1
    return [value for _, value in sorted(found)]


def extract_answer(text: str, allow_fallback: bool = False) -> tuple[str | None, str]:
    boxed = boxed_values(text)
    if boxed:
        answer = boxed[-1].strip()
        return (answer, "boxed") if answer else (None, "none")
    if allow_fallback:
        pattern = re.compile(
            rf"{_ANSWER_WORDS}\s*(?:is|=|:|为)?\s*(.+?)\s*$",
            re.IGNORECASE | re.MULTILINE,
        )
        matches = pattern.findall(text)
        if matches:
            return matches[-1].strip().strip(".$"), "answer_marker"
        nonempty_lines = [line.strip() for line in text.splitlines() if line.strip()]
        if nonempty_lines and len(nonempty_lines[-1]) <= 160:
            return nonempty_lines[-1].strip().strip(".$"), "last_line"
    return None, "none"


def integer_reference(value: Any) -> int | None:
    match = re.fullmatch(r"\s*([+-]?\d{1,4})\s*", str(value).replace(",", ""))
    if not match:
        return None
    answer = int(match.group(1))
    return answer if 0 <= answer <= 999 else None


def math_verify_input(value: Any) -> str:
    text = str(value).strip()
    if len(text) >= 2 and text.startswith("$") and text.endswith("$"):
        text = text[1:-1].strip()
    return f"${text}$"


def verify_aime_answer(prediction: str | None, reference: Any) -> tuple[bool, str]:
    """Compare a strictly extracted answer with the AIME integer reference."""
    reference_integer = integer_reference(reference)
    if reference_integer is None:
        return False, "invalid_reference"
    if prediction is None:
        return False, "no_answer"
    try:
        from math_verify import parse, verify  # type: ignore

        expected = parse(math_verify_input(reference), fallback_mode="no_fallback")
        predicted = parse(math_verify_input(prediction), fallback_mode="no_fallback")
        if verify(expected, predicted, timeout_seconds=5):
            return True, "math_verify"
        method = "normalized_string_after_math_verify_false"
    except ImportError as exc:
        raise RuntimeError(
            "AIME25 scoring requires math_verify==0.8.0. "
            "Install it with: pip install -r AIME25/requirements.txt"
        ) from exc
    except Exception:
        method = "normalized_string_after_math_verify_error"

    prediction_normalized = re.sub(r"\s+", "", str(prediction).replace("$", ""))
    reference_normalized = re.sub(r"\s+", "", str(reference).replace("$", ""))
    return prediction_normalized == reference_normalized, method


def model_slug(model: str) -> str:
    """Turn a served model name into a safe, readable directory name."""
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", model).strip("._-")
    return slug or "unnamed-model"


def score(args: argparse.Namespace, dataset: list[dict[str, Any]], generations: Path,
          comparison: Path, summary_path: Path) -> dict[str, Any]:
    pass_k = args.pass_k if args.pass_k is not None else max(args.n, 1)
    if pass_k < 1 or pass_k > max(args.n, 1):
        raise ValueError(f"--pass-k must be between 1 and --n ({args.n})")
    latest = read_latest_generations(generations)
    by_id: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in latest.values():
        by_id[str(row.get("id"))].append(row)
    for rows in by_id.values():
        rows.sort(key=lambda row: int(row.get("sample_id", 0)))

    comparison.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    counts: Counter[str] = Counter()
    problem_rows: list[dict[str, Any]] = []
    with comparison.open("w", encoding="utf-8") as handle:
        for item in dataset:
            samples = by_id.get(item["id"], [])
            scored_samples: list[dict[str, Any]] = []
            for sample_id in range(max(args.n, 1)):
                row = next((candidate for candidate in samples
                            if int(candidate.get("sample_id", 0)) == sample_id), None)
                result: dict[str, Any] = {
                    "id": item["id"],
                    "sample_id": sample_id,
                    "question": item["question"],
                    "reference_answer": item["answer"],
                }
                if row is None:
                    status = "missing_result"
                elif row.get("status") != "ok":
                    status = "generation_error"
                    result["error"] = row.get("error")
                else:
                    extracted, method = extract_answer(str(row.get("response", "")), args.allow_fallback)
                    is_correct, grading_method = verify_aime_answer(extracted, item["answer"])
                    result.update({"extracted_answer": extracted, "extraction_method": method,
                                   "grading_method": grading_method,
                                   "model_response": row.get("response", "")})
                    status = (
                        "correct" if is_correct else
                        "no_answer" if extracted is None else
                        "invalid_reference" if grading_method == "invalid_reference" else
                        "incorrect"
                    )
                result["status"] = status
                result["is_correct"] = status == "correct"
                counts[status] += 1
                scored_samples.append(result)
                handle.write(json.dumps(result, ensure_ascii=False) + "\n")
            problem_correct = any(row["is_correct"] for row in scored_samples)
            correct_count = sum(row["is_correct"] for row in scored_samples)
            problem_rows.append({
                "id": item["id"],
                "is_correct": problem_correct,
                "correct_count": correct_count,
                "sample_count": len(scored_samples),
                "samples": scored_samples,
            })

    total = len(dataset)
    correct_problems = sum(row["is_correct"] for row in problem_rows)
    # Unbiased pass@1 estimate from n samples per problem:
    #   1 - C(n - c, 1) / C(n, 1) = c / n.
    # Missing/error samples are already included in scored_samples as incorrect,
    # so every problem retains the requested denominator n.
    pass_at_1 = (
        sum(row["correct_count"] / row["sample_count"] for row in problem_rows) / total
        if total else 0.0
    )
    pass_at_k = (
        sum(any(sample["is_correct"] for sample in row["samples"][:pass_k])
            for row in problem_rows) / total
        if total else 0.0
    )
    summary = {
        "dataset": "AIME25",
        "dataset_source": str(args.dataset) if args.dataset else f"{args.hf_dataset}:{args.hf_split}",
        "total_problems": total,
        "num_samples": max(args.n, 1),
        "correct_problems": correct_problems,
        "accuracy": correct_problems / total if total else 0.0,
        "pass_at_1": pass_at_1,
        "pass_at_1_definition": "mean_i(correct_samples_i / num_samples_i)",
        f"avg_at_{max(args.n, 1)}": pass_at_1,
        f"avg_at_{max(args.n, 1)}_pct": 100.0 * pass_at_1,
        "avg_at_n_definition": "correct generations / (problems * n)",
        "pass_k": pass_k,
        "pass_at_k": pass_at_k,
        f"pass_at_{pass_k}": pass_at_k,
        "model": args.model,
        "base_url": args.base_url,
        "generation": {
            "temperature": args.temperature,
            "top_p": args.top_p,
            "top_k": args.top_k,
            "min_p": args.min_p,
            "thinking": args.thinking,
            "max_tokens": args.max_tokens,
            "seed": args.seed,
        },
        "status_counts": dict(sorted(counts.items())),
        "generations": str(generations),
        "comparison": str(comparison),
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"comparison={comparison}\nsummary={summary_path}")
    return summary


def main() -> int:
    args = parse_args()
    if args.mode != "score" and not args.model:
        raise SystemExit("--model is required for --mode generate/all")
    if args.mode in ("score", "all"):
        try:
            import math_verify  # type: ignore  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                "AIME25 scoring requires math_verify==0.8.0. "
                "Install it with: pip install -r AIME25/requirements.txt"
            ) from exc
    if args.dataset:
        dataset_rows = load_local_dataset(args.dataset)
    else:
        dataset_rows = load_hf_dataset(args.hf_dataset, args.hf_split)
    dataset = normalise_dataset(dataset_rows)
    output_dir = args.output_dir
    if output_dir is None:
        base_output_dir = Path(__file__).resolve().parent / "outputs"
        output_dir = base_output_dir / model_slug(args.model) if args.model else base_output_dir
    generations = args.generations or output_dir / "generations.jsonl"
    comparison = args.comparison or output_dir / "comparison.jsonl"
    summary = args.summary or output_dir / "summary.json"
    if args.mode in ("generate", "all"):
        generate(args, dataset, generations)
    if args.mode in ("score", "all"):
        result = score(args, dataset, generations, comparison, summary)
        incomplete = sum(
            result["status_counts"].get(name, 0)
            for name in ("missing_result", "generation_error")
        )
        if incomplete:
            raise RuntimeError(
                f"Evaluation is incomplete: {incomplete} samples are missing or failed. "
                "Run the same command again to retry them."
            )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
