#!/usr/bin/env python3
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from math_eval_core import guarded_main, prepare  # noqa: E402
from evaluate import BENCHMARK  # noqa: E402

if __name__ == "__main__":
    guarded_main(lambda: prepare(BENCHMARK, Path(__file__).parent / "data" / "aime_2024.jsonl"))
