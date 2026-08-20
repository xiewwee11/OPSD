from __future__ import annotations

import argparse
import concurrent.futures as futures
import hashlib
import json
import os
import re
import time
from typing import Any, Dict, Iterable, Iterator, Tuple

import requests


API_URL = "http://127.0.0.1:8000/v1/chat/completions"
MODEL_NAME = "Qwen3-8B"
MAX_TOKENS = 8192
TEMPERATURE = 0.6
TOP_P = 0.95
TIMEOUT = 500
WORKERS = 240
ROLLOUTS = 8
RETRIES = 1


PROMPT_WITH_DENSE_DAG = """
You are a careful mathematical problem solver.

You will be given DAG. The DAG is a verified private reasoning graph that represents a detailed correct solution route to the problem. It contains detailed reasoning steps leading to the final answer.

Each node in the DAG has exactly four fields:
- step: the node id.
- parents: the direct prerequisite steps.
- edge: the reasoning transition.
- node: the key mathematical state.

Here is the DAG:
{{DAG}}

Use the DAG as the trusted private solution route when solving the problem. You can draw on its detailed reasoning steps and mathematical states to produce a natural solution derived from the problem conditions.

Do not question, critique, reject, or replace the route. Do not mention the DAG or expose its structure, including the fields. Avoid phrases such as "according to the DAG" or "from node D1".

Solve the problem step by step, and put your final answer within \\boxed{}.

Problem:
{{PROBLEM}}
""".strip()

PROMPT_WITH_SPARSE_DAG = """
You are a careful mathematical problem solver.

You will be given DAG. The DAG is a verified private reasoning graph that represents a correct solution route to the problem. It captures the key reasoning steps leading to the final answer.

Each node in the DAG has exactly four fields:
- step: the node id.
- parents: the direct prerequisite steps.
- edge: the reasoning transition.
- node: the key mathematical state.

Here is the DAG:
{{DAG}}

Use the DAG as the trusted private solution route when solving the problem. Follow it consistently and turn its mathematical states into a natural solution derived from the problem conditions.

Do not question, critique, reject, or replace the route. Do not mention the DAG or expose its structure, including the fields. Avoid phrases such as "according to the DAG" or "from node S1".

Solve the problem step by step, and put your final answer within \\boxed{}.

Problem:
{{PROBLEM}}
""".strip()

PROMPT_WITH_SOLUTION = """
You are a careful mathematical problem solver.

You will be given a solution. The solution is a verified private reasoning
process for the problem.

Here is the solution:
{{SOLUTION}}

Use the solution as a trusted private reference when solving the problem. Draw on its reasoning as needed to produce a clear, natural solution based on the problem conditions.

Do not question, critique, reject, or replace the route. Do not mention the solution or refer to it as a source in your response. 

Solve the problem step by step, and put your final answer within \\boxed{}.

Problem:
{{PROBLEM}}
""".strip()

PROMPT_NO_DAG = """
Solve the problem step by step, and put your final answer within \\boxed{}. If there are multiple answers, include all answers together inside one box.

Problem:
{{PROBLEM}}
""".strip()


def read_jsonl(path: str) -> Iterable[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSON at line {line_no}: {e}") from e


def get_problem(row: Dict[str, Any]) -> str:
    for key in ("query", "problem_text", "problem", "question"):
        value = row.get(key)
        if value not in (None, ""):
            return str(value)
    raise ValueError(f"Missing problem field: {list(row.keys())}")


def get_id(row: Dict[str, Any], index: int) -> str:
    value = row.get("problem_id")
    if value in (None, ""):
        value = row.get("id")
    return str(index if value in (None, "") else value)


def extract_last_boxed(text: Any) -> str:
    """Extract the last complete \\boxed{...}; otherwise return stripped text."""
    s = str(text or "").strip()
    pattern = re.compile(r"\\boxed\s*\{")

    results: list[str] = []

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
                    results.append(
                        rf"\boxed{{{s[start:i].strip()}}}"
                    )
                    break
            i += 1

    return results[-1] if results else s


def build_prompt(row: Dict[str, Any], mode: str) -> str:
    problem = get_problem(row)

    if mode == "dense_dag":
        if row.get("dense_dag") is None:
            raise ValueError("Missing dense_dag")
        dag = json.dumps(row["dense_dag"], ensure_ascii=False, indent=2)
        return (
            PROMPT_WITH_DENSE_DAG
            .replace("{{DAG}}", dag)
            .replace("{{PROBLEM}}", problem)
        )

    if mode in ("sparse_dag", "sparse_dag_1/3", "sparse_dag_2/3"):
        if row.get(mode) is None:
            raise ValueError(f"Missing {mode}")
        dag = json.dumps(row[mode], ensure_ascii=False, indent=2)
        return (
            PROMPT_WITH_SPARSE_DAG
            .replace("{{DAG}}", dag)
            .replace("{{PROBLEM}}", problem)
        )

    if mode == "solution":
        if row.get("solution") in (None, ""):
            raise ValueError("Missing solution")
        solution = str(row["solution"])
        return (
            PROMPT_WITH_SOLUTION
            .replace("{{SOLUTION}}", solution)
            .replace("{{PROBLEM}}", problem)
        )

    return PROMPT_NO_DAG.replace("{{PROBLEM}}", problem)


def call_vllm(
    prompt: str,
    api_url: str,
    model: str,
    model_type: str,
    max_tokens: int,
    temperature: float,
    top_p: float,
    timeout: int,
    seed: int,
) -> Dict[str, Any]:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens,
        "seed": seed,
        "stream": False,
    }

    if model_type == "thinking":
        payload["chat_template_kwargs"] = {"enable_thinking": True}
    else:
        payload["chat_template_kwargs"] = {"enable_thinking": False}

    last_error: Exception | None = None

    for attempt in range(RETRIES):
        start = time.time()
        try:
            response = requests.post(api_url, json=payload, timeout=timeout)
            if response.status_code != 200:
                raise RuntimeError(
                    f"HTTP {response.status_code}: {response.text[:500]}"
                )

            data = response.json()
            choice = data["choices"][0]

            return {
                "response": choice["message"]["content"] or "",
                "finish_reason": choice.get("finish_reason"),
                "usage": data.get("usage", {}),
                "latency": round(time.time() - start, 4),
            }

        except Exception as e:
            last_error = e
            if attempt + 1 < RETRIES:
                time.sleep(2 ** attempt)

    raise RuntimeError(str(last_error))


def infer_one(task: tuple) -> Dict[str, Any]:
    (
        row,
        index,
        mode,
        rollout_id,
        args,
    ) = task

    problem_id = get_id(row, index)

    try:
        result: Dict[str, Any] = {
            "problem_id": problem_id,
            "rollout_id": rollout_id,
            "prompt_type": mode,
            "model_type": args.model_type,
            "problem_text": get_problem(row),
        }

        if row.get("final_answer") not in (None, ""):
            result["final_answer"] = extract_last_boxed(row["final_answer"])
        elif row.get("answer") not in (None, ""):
            result["final_answer"] = extract_last_boxed(row["answer"])

        seed = args.seed + index * 1000 + rollout_id
        if mode == "dense_dag":
            seed += 10_000_000
        elif mode == "sparse_dag":
            seed += 20_000_000
        elif mode == "sparse_dag_1/3":
            seed += 40_000_000
        elif mode == "sparse_dag_2/3":
            seed += 50_000_000
        elif mode == "solution":
            seed += 30_000_000

        result.update(
            call_vllm(
                prompt=build_prompt(row, mode),
                api_url=args.api_url,
                model=args.model,
                model_type=args.model_type,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                timeout=args.timeout,
                seed=seed,
            )
        )
        result["ok"] = True
        return result

    except Exception as e:
        return {
            "problem_id": problem_id,
            "rollout_id": rollout_id,
            "prompt_type": mode,
            "model_type": args.model_type,
            "ok": False,
            "error": str(e),
        }


def load_completed(path: str) -> set[tuple[str, str, int]]:
    completed: set[tuple[str, str, int]] = set()

    if not os.path.exists(path):
        return completed

    for row in read_jsonl(path):
        if row.get("ok") is not True:
            continue
        completed.add(
            (
                str(row.get("problem_id", "")),
                str(row.get("prompt_type", "")),
                int(row.get("rollout_id", 0)),
            )
        )

    return completed


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        default="/mnt/data/user_workspace/xieweiwei/OPD/dag_with_solution.jsonl",
    )
    parser.add_argument(
        "--output",
        default="/mnt/data/user_workspace/xieweiwei/OPD/qwen3-4b_PI_ablation/qwen3-8b-base@8.jsonl",
    )
    parser.add_argument(
        "--mode",
        choices=(
            "no_dag",
            "dense_dag",
            "sparse_dag",
            "sparse_dag_1/3",
            "sparse_dag_2/3",
            "solution",
            "all",
        ),
        default="no_dag",
    )
    parser.add_argument(
        "--model_type",
        choices=("instruct", "thinking"),
        default="thinking",
    )
    parser.add_argument("--rollouts", type=int, default=ROLLOUTS)
    parser.add_argument("--workers", type=int, default=WORKERS)
    parser.add_argument("--api_url", default=API_URL)
    parser.add_argument("--model", default=MODEL_NAME)
    parser.add_argument("--max_tokens", type=int, default=MAX_TOKENS)
    parser.add_argument("--temperature", type=float, default=TEMPERATURE)
    parser.add_argument("--top_p", type=float, default=TOP_P)
    parser.add_argument("--timeout", type=int, default=TIMEOUT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")

    args = parser.parse_args()

    if args.rollouts <= 0:
        raise ValueError("--rollouts must be positive")
    if args.workers <= 0:
        raise ValueError("--workers must be positive")

    rows = list(read_jsonl(args.input))
    modes = (
        (
            "no_dag",
            "dense_dag",
            "sparse_dag",
            "sparse_dag_1/3",
            "sparse_dag_2/3",
            "solution",
        )
        if args.mode == "all"
        else (args.mode,)
    )

    completed = load_completed(args.output) if args.resume else set()

    tasks = []
    for index, row in enumerate(rows):
        problem_id = get_id(row, index)
        for mode in modes:
            for rollout_id in range(args.rollouts):
                key = (problem_id, mode, rollout_id)
                if key not in completed:
                    tasks.append((row, index, mode, rollout_id, args))

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    file_mode = "a" if args.resume else "w"

    with futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        submitted = [executor.submit(infer_one, task) for task in tasks]

        with open(args.output, file_mode, encoding="utf-8") as f:
            for finished, future in enumerate(
                futures.as_completed(submitted),
                start=1,
            ):
                result = future.result()
                f.write(json.dumps(result, ensure_ascii=False) + "\n")
                f.flush()

                if finished % 10 == 0 or finished == len(tasks):
                    print(f"finished {finished}/{len(tasks)}")

    print("done")


if __name__ == "__main__":
    main()
