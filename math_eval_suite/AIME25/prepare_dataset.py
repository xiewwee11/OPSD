#!/usr/bin/env python3
"""Materialise the public AIME 2025 Hugging Face dataset as JSONL."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="test-time-compute/aime_2025")
    parser.add_argument("--split", default="train")
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "data/aime_2025.jsonl")
    args = parser.parse_args()
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise SystemExit("请先安装依赖：pip install -r requirements.txt") from exc
    rows = load_dataset(args.dataset, split=args.split)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(dict(row), ensure_ascii=False) + "\n")
    print(f"saved={args.output} rows={len(rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
