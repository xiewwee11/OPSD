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
"""Convert math DAG examples to verl OPD parquet format.

The student prompt uses only the problem text. By default, the teacher prompt
adds a private sparse or dense DAG used only for teacher logprob scoring. When
``sparse_dag_1/3`` and ``sparse_dag_2/3`` are present, the output also contains
teacher prompts for those curriculum stages. Pass ``--omit-teacher-prompt`` to
make the teacher reuse the student prompt instead. Pass ``--omit-reward-model``
when no rule-based reward is needed.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path
from typing import Any

import pandas as pd

NUMBER_RE = re.compile(r"[-+]?(?:\d+(?:,\d{3})*|\d+)(?:\.\d+)?")

PROMPT_WITH_SPARSE_DAG = """
You are a careful mathematical problem solver.

You will be given a problem together with a verified private reasoning DAG. The DAG provides trusted mathematical checkpoints for a correct solution. It captures the key states and reasoning transitions that characterize a correct solution, but it is not a step-by-step solution script.

Each node in the DAG has four fields:

* `step`: the node id.
* `parents`: the prerequisite nodes.
* `edge`: the reasoning transition.
* `node`: the key mathematical state.

Problem:
{{PROBLEM}}

Private reasoning DAG:
{{DAG}}

Use the DAG as trusted guidance for understanding the key mathematical states and reasoning direction of a correct solution. Reason through the problem naturally from its conditions.

Trust the mathematical information in the DAG, but do not mechanically reproduce its wording or structure. Do not mention the DAG, its nodes, or its fields in the solution.

Solve the problem step by step in a clear and natural way, and put the final answer within \\boxed{}.

""".strip()

PROMPT_WITH_DENSE_DAG = """
You are a careful mathematical problem solver.

You will be given a DAG. The DAG is a verified private reasoning graph that represents a detailed correct solution route to the problem. It contains detailed reasoning steps leading to the final answer.

Each node in the DAG has exactly four fields:
- step: the node id.
- parents: the direct prerequisite steps.
- edge: the reasoning transition.
- node: the key mathematical state.

Here is the DAG:
{{DAG}}

Use the DAG as a private reference when solving the problem. You can draw on its detailed reasoning steps and mathematical states to produce a natural solution derived from the problem conditions.

Do not question, critique, reject, or replace the route. Do not mention the DAG or expose its structure, including the fields. Avoid phrases such as "according to the DAG" or "from node D1".

Solve the problem step by step, and put your final answer within \\boxed{}.

Problem:
{{PROBLEM}}
""".strip()

DAG_PROMPTS = {
    "sparse": PROMPT_WITH_SPARSE_DAG,
    "dense": PROMPT_WITH_DENSE_DAG,
}

PROMPT_NO_DAG = """
Solve the problem step by step, and put your final answer within \\boxed{}.

Problem:
{{PROBLEM}}
""".strip()


def load_records(path: Path) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []

    if path.suffix.lower() == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()]

    data = json.loads(text)
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        return [data]
    raise TypeError(f"Expected a JSON object, JSON array, or JSONL records, got {type(data).__name__}.")


def format_dag(dag: list[dict[str, Any]]) -> str:
    return json.dumps(dag, ensure_ascii=False, indent=2)


def normalize_ground_truth(value: Any) -> str:
    text = str(value).strip()
    if not text.startswith("\\boxed{") or not text.endswith("}"):
        return text

    num_left_braces_open = 0
    for i, char in enumerate(text[len("\\boxed") :], start=len("\\boxed")):
        if char == "{":
            num_left_braces_open += 1
        elif char == "}":
            num_left_braces_open -= 1
            if num_left_braces_open == 0:
                if i == len(text) - 1:
                    return text[len("\\boxed{") : -1].strip()
                return text
    return text


def extract_ground_truth(record: dict[str, Any], dag: list[dict[str, Any]] | None = None) -> str | None:
    if record.get("final_answer") is not None:
        return normalize_ground_truth(record["final_answer"])
    if record.get("clean_answer") is not None:
        return normalize_ground_truth(record["clean_answer"])
    if record.get("answer") is not None:
        return normalize_ground_truth(record["answer"])
    if record.get("ground_truth") is not None:
        return normalize_ground_truth(record["ground_truth"])

    if dag is None:
        dag = record.get("dag") or []
    final_text = ""
    if dag:
        final = dag[-1]
        final_text = " ".join(str(final.get(key, "")) for key in ("edge", "node"))
    matches = NUMBER_RE.findall(final_text)
    if not matches:
        return None
    return matches[-1].replace(",", "")


def build_prompt(problem_text: str) -> list[dict[str, str]]:
    return [{"role": "user", "content": PROMPT_NO_DAG.replace("{{PROBLEM}}", problem_text)}]


def extract_dag_field(record: dict[str, Any], field_name: str) -> list[dict[str, Any]]:
    dag_value = record.get(field_name)
    if dag_value is None:
        return []
    if isinstance(dag_value, dict):
        dag_value = dag_value.get("dag") or []
    if not isinstance(dag_value, list):
        raise TypeError(
            f"Expected `{field_name}` to be a list or an object containing `dag`, "
            f"got {type(dag_value).__name__}."
        )
    return dag_value


def extract_dag(record: dict[str, Any], dag_type: str) -> list[dict[str, Any]]:
    field_name = f"{dag_type}_dag"
    if record.get(field_name) is not None:
        return extract_dag_field(record, field_name)
    return extract_dag_field(record, "dag")


def build_teacher_prompt(
    problem_text: str, dag: list[dict[str, Any]], dag_type: str = "sparse"
) -> list[dict[str, str]]:
    dag_text = format_dag(dag)
    prompt_template = DAG_PROMPTS[dag_type]
    return [
        {
            "role": "user",
            "content": prompt_template.replace("{{DAG}}", dag_text).replace("{{PROBLEM}}", problem_text),
        }
    ]


def convert_record(
    record: dict[str, Any],
    index: int,
    data_source: str,
    allow_missing_ground_truth: bool,
    include_teacher_prompt: bool,
    include_reward_model: bool,
    dag_type: str = "sparse",
) -> dict:
    problem_text = record.get("problem_text", record.get("query"))
    if problem_text is None:
        raise KeyError("Expected a `problem_text` or `query` field.")
    dag = extract_dag(record, dag_type)
    ground_truth = extract_ground_truth(record, dag) if include_reward_model else None
    problem_id = record.get("problem_id", record.get("source_line_number", index))
    if include_reward_model and ground_truth is None and not allow_missing_ground_truth:
        raise ValueError(
            f"Could not extract ground truth for problem_id={problem_id}. "
            "Add a `clean_answer`, `final_answer`, `answer`, or `ground_truth` field, "
            "or pass --allow-missing-ground-truth."
        )

    problem_id = str(problem_id)
    row = {
        "data_source": data_source,
        "ability": "math",
        "problem_id": problem_id,
        "problem_text": problem_text,
        "prompt": build_prompt(problem_text),
        "dag_text": format_dag(dag),
        "extra_info": {
            "index": index,
            "problem_id": problem_id,
            "dag": dag,
        },
    }
    if include_teacher_prompt:
        row["teacher_prompt"] = build_teacher_prompt(problem_text, dag, dag_type)
        if dag_type == "sparse":
            curriculum_fields = {
                "sparse_dag_1/3": "teacher_prompt_1_3",
                "sparse_dag_2/3": "teacher_prompt_2_3",
            }
            present_fields = [field_name for field_name in curriculum_fields if field_name in record]
            if present_fields and len(present_fields) != len(curriculum_fields):
                missing_fields = sorted(set(curriculum_fields) - set(present_fields))
                raise KeyError(
                    "Sparse DAG curriculum requires both `sparse_dag_1/3` and `sparse_dag_2/3`; "
                    f"missing {', '.join(missing_fields)} for problem_id={problem_id}."
                )
            for field_name, prompt_key in curriculum_fields.items():
                if field_name in record:
                    curriculum_dag = extract_dag_field(record, field_name)
                    row[prompt_key] = build_teacher_prompt(problem_text, curriculum_dag, dag_type="sparse")
    if ground_truth is not None:
        row["reward_model"] = {"style": "rule", "ground_truth": ground_truth}
    return row


def write_parquet(records: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_parquet(path, index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        required=True,
        type=Path,
        help="Input JSON or JSONL with query, clean_answer, and sparse_dag/dense_dag fields.",
    )
    parser.add_argument("--train-output", required=True, type=Path, help="Output train parquet path.")
    parser.add_argument("--val-output", type=Path, help="Optional validation parquet path.")
    parser.add_argument("--val-ratio", type=float, default=0, help="Validation split ratio when --val-output is set.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for train/validation split.")
    parser.add_argument("--data-source", default="lighteval/MATH", help="Reward function routing key.")
    parser.add_argument(
        "--dag-type",
        choices=("sparse", "dense"),
        default="sparse",
        help="DAG prompt type used for teacher scoring.",
    )
    parser.add_argument(
        "--allow-missing-ground-truth",
        action="store_true",
        help="Allow rows without reward_model.ground_truth.",
    )
    parser.add_argument(
        "--omit-teacher-prompt",
        action="store_true",
        help="Omit teacher_prompt so the teacher reuses the student prompt IDs.",
    )
    parser.add_argument(
        "--omit-reward-model",
        action="store_true",
        help="Omit reward_model when training without rule-based rewards.",
    )
    args = parser.parse_args()

    raw_records = load_records(args.input)
    records = [
        convert_record(
            record,
            i,
            args.data_source,
            args.allow_missing_ground_truth,
            include_teacher_prompt=not args.omit_teacher_prompt,
            include_reward_model=not args.omit_reward_model,
            dag_type=args.dag_type,
        )
        for i, record in enumerate(raw_records)
    ]

    if args.val_output is None:
        write_parquet(records, args.train_output)
        print(f"Wrote {len(records)} records to {args.train_output}")
        return

    if not 0 <= args.val_ratio < 1:
        raise ValueError(f"--val-ratio must be in [0, 1), got {args.val_ratio}.")
    indices = list(range(len(records)))
    random.Random(args.seed).shuffle(indices)
    val_size = int(round(len(records) * args.val_ratio))
    val_indices = set(indices[:val_size])
    train_records = [record for i, record in enumerate(records) if i not in val_indices]
    val_records = [record for i, record in enumerate(records) if i in val_indices]

    write_parquet(train_records, args.train_output)
    write_parquet(val_records, args.val_output)
    print(f"Wrote {len(train_records)} train records to {args.train_output}")
    print(f"Wrote {len(val_records)} validation records to {args.val_output}")


if __name__ == "__main__":
    main()
