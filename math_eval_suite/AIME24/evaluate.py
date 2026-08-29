#!/usr/bin/env python3
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from math_eval_core import Benchmark, guarded_main, run  # noqa: E402

BENCHMARK = Benchmark(
    name="AIME24",
    hf_dataset="HuggingFaceH4/aime_2024",
    hf_split="train",
    local_filename="aime_2024.jsonl",
    question_keys=("problem", "question", "prompt"),
    grader="math",
)

if __name__ == "__main__":
    guarded_main(lambda: run(BENCHMARK, Path(__file__).resolve().parent))
