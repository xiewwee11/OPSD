#!/usr/bin/env python3
"""Summarize rollout@8 judge results."""

from __future__ import annotations

import argparse
import json


def sort_ids(ids: list[str]) -> list[str]:
    """Use numeric order when IDs are numeric; otherwise use string order."""
    if all(item.lstrip("-").isdigit() for item in ids):
        return sorted(ids, key=int)
    return sorted(ids)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", help="rollout8_judge.py 生成的 JSONL 文件")
    args = parser.parse_args()

    solved: list[str] = []
    unsolved: list[str] = []

    with open(args.input, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue

            try:
                row = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSON at line {line_no}: {e}") from e

            problem_id = str(row.get("problem_id", ""))
            if row.get("correct") is True:
                solved.append(problem_id)
            elif row.get("correct") is False:
                unsolved.append(problem_id)

    print("8次内答对的题号:")
    print(" ".join(sort_ids(solved)))
    print(f"数量: {len(solved)}")
    print()
    print("8次内未答对的题号:")
    print(" ".join(sort_ids(unsolved)))
    print(f"数量: {len(unsolved)}")
    print()
    print(f"总题数: {len(solved) + len(unsolved)}")


if __name__ == "__main__":
    main()
