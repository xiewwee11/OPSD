#!/usr/bin/env python3
"""Compact forward-KL JSONL records without changing the stored top-32 KL.

The teacher candidate details are sorted by rank in the source files. This
tool retains the first N candidates (eight by default), removes bulky source
metadata, and writes new JSONL or JSONL.GZ files in a separate directory.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, TextIO


REPO_ROOT = Path(__file__).resolve().parent
IDENTITY_FIELDS = (
    "problem_id",
    "problem",
)
RESPONSE_FIELDS = (
    "student_response",
    "student_response_token_ids",
    "student_response_tokens",
)
SAMPLED_TOKEN_FIELDS = (
    "teacher_sampled_token_logp",
    "student_sampled_token_logp",
)
KL32_FIELD_MAP = {
    "token_forward_kl_topk": "token_forward_kl_top32",
    "forward_kl_topk_raw_sum": "forward_kl_top32_raw_sum",
    "forward_kl_topk_raw_mean": "forward_kl_top32_raw_mean",
    "forward_kl_topk_sum": "forward_kl_top32_sum",
    "forward_kl_topk_mean": "forward_kl_top32_mean",
}
DETAIL_FIELDS = (
    "teacher_topk_token_ids",
    "teacher_topk_log_probs",
    "student_log_probs_on_teacher_topk",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=REPO_ROOT / "forward_kl_analysis_4xh100",
        help="Directory containing source .jsonl files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "forward_kl_analysis_4xh100_compact_top8_kl32",
        help="Separate directory for compacted output files.",
    )
    parser.add_argument("--detail-topk", type=int, default=8, help="Number of teacher candidates to retain.")
    parser.add_argument(
        "--compression",
        choices=("gzip", "none"),
        default="gzip",
        help="Output compression; gzip produces .jsonl.gz files.",
    )
    parser.add_argument("--gzip-level", type=int, default=6, choices=range(1, 10))
    parser.add_argument("--workers", type=int, default=1, help="Files converted concurrently.")
    parser.add_argument("--overwrite", action="store_true", help="Allow replacing compacted output files.")
    return parser.parse_args()


def require_fields(row: dict[str, Any], fields: tuple[str, ...], source: Path, line_number: int) -> None:
    missing = [field for field in fields if field not in row]
    if missing:
        raise ValueError(f"{source}:{line_number} is missing required fields: {missing}")


def compact_row(row: dict[str, Any], detail_topk: int, source: Path, line_number: int) -> dict[str, Any]:
    require_fields(
        row,
        IDENTITY_FIELDS + RESPONSE_FIELDS + SAMPLED_TOKEN_FIELDS + DETAIL_FIELDS + tuple(KL32_FIELD_MAP),
        source,
        line_number,
    )

    response_ids = row["student_response_token_ids"]
    response_length = len(response_ids)
    token_aligned_fields = (
        "student_response_tokens",
        "teacher_sampled_token_logp",
        "student_sampled_token_logp",
        "teacher_topk_token_ids",
        "teacher_topk_log_probs",
        "student_log_probs_on_teacher_topk",
        "token_forward_kl_topk",
    )
    for field in token_aligned_fields:
        if len(row[field]) != response_length:
            raise ValueError(
                f"{source}:{line_number} field {field!r} has length {len(row[field])}, "
                f"expected {response_length}."
            )

    detail_rows: dict[str, list[list[Any]]] = {}
    for field in DETAIL_FIELDS:
        rows = row[field]
        for position, candidates in enumerate(rows):
            if len(candidates) < detail_topk:
                raise ValueError(
                    f"{source}:{line_number} field {field!r} position {position} has only "
                    f"{len(candidates)} candidates; cannot retain top-{detail_topk}."
                )
        detail_rows[field] = [candidates[:detail_topk] for candidates in rows]

    compact = {field: row[field] for field in IDENTITY_FIELDS + RESPONSE_FIELDS + SAMPLED_TOKEN_FIELDS}
    compact["sampled_token_in_teacher_top8"] = [
        sampled_id in top_ids
        for sampled_id, top_ids in zip(response_ids, detail_rows["teacher_topk_token_ids"], strict=True)
    ]
    compact["teacher_top8_token_ids"] = detail_rows["teacher_topk_token_ids"]
    compact["teacher_top8_log_probs"] = detail_rows["teacher_topk_log_probs"]
    compact["student_log_probs_on_teacher_top8"] = detail_rows["student_log_probs_on_teacher_topk"]
    for old_name, new_name in KL32_FIELD_MAP.items():
        compact[new_name] = row[old_name]
    return compact


def open_source(path: Path) -> TextIO:
    if path.suffix == ".gz":
        return gzip.open(path, mode="rt", encoding="utf-8")
    return path.open(mode="r", encoding="utf-8")


def output_path_for(
    source: Path,
    input_dir: Path,
    output_dir: Path,
    compression: str,
    detail_topk: int,
) -> Path:
    relative = source.relative_to(input_dir)
    if relative.name.endswith(".jsonl.gz"):
        stem = relative.name.removesuffix(".jsonl.gz")
    else:
        stem = relative.name.removesuffix(".jsonl")
    suffix = ".jsonl.gz" if compression == "gzip" else ".jsonl"
    return output_dir / relative.parent / f"{stem}_details_top{detail_topk}_kl32{suffix}"


def convert_file(
    source: Path,
    destination: Path,
    detail_topk: int,
    compression: str,
    gzip_level: int,
    overwrite: bool,
) -> tuple[str, str, int, int, int]:
    if destination.exists() and not overwrite:
        raise FileExistsError(f"Output already exists: {destination}. Pass --overwrite to replace it.")

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.{os.getpid()}.tmp")
    if temporary.exists():
        raise FileExistsError(f"Temporary output already exists: {temporary}")

    row_count = 0
    try:
        with open_source(source) as reader:
            if compression == "gzip":
                writer_context = gzip.open(
                    temporary,
                    mode="wt",
                    encoding="utf-8",
                    compresslevel=gzip_level,
                )
            else:
                writer_context = temporary.open(mode="w", encoding="utf-8")

            with writer_context as writer:
                for line_number, line in enumerate(reader, start=1):
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    compact = compact_row(row, detail_topk, source, line_number)
                    json.dump(compact, writer, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
                    writer.write("\n")
                    row_count += 1

        os.replace(temporary, destination)
    except BaseException:
        if temporary.exists():
            temporary.unlink()
        raise

    return str(source), str(destination), row_count, source.stat().st_size, destination.stat().st_size


def main() -> None:
    args = parse_args()
    if args.detail_topk <= 0:
        raise ValueError(f"--detail-topk must be positive, got {args.detail_topk}.")
    if args.workers <= 0:
        raise ValueError(f"--workers must be positive, got {args.workers}.")

    input_dir = args.input_dir.resolve()
    output_dir = args.output_dir.resolve()
    if not input_dir.is_dir():
        raise NotADirectoryError(f"Input directory does not exist: {input_dir}")
    if input_dir == output_dir or input_dir in output_dir.parents:
        raise ValueError("--output-dir must be separate from and outside --input-dir.")

    sources = sorted(path for path in input_dir.rglob("*.jsonl") if path.is_file())
    sources.extend(sorted(path for path in input_dir.rglob("*.jsonl.gz") if path.is_file()))
    if not sources:
        raise FileNotFoundError(f"No .jsonl or .jsonl.gz files found under {input_dir}")

    jobs = [
        (
            source,
            output_path_for(source, input_dir, output_dir, args.compression, args.detail_topk),
            args.detail_topk,
            args.compression,
            args.gzip_level,
            args.overwrite,
        )
        for source in sources
    ]
    print(f"Converting {len(jobs)} files with {args.workers} worker(s). Source files are not modified.")

    results = []
    if args.workers == 1:
        for job in jobs:
            result = convert_file(*job)
            results.append(result)
            source, destination, rows, old_size, new_size = result
            print(f"[{rows} rows] {source} -> {destination} ({old_size / 1e9:.2f} GB -> {new_size / 1e9:.2f} GB)")
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            futures = [executor.submit(convert_file, *job) for job in jobs]
            for future in as_completed(futures):
                result = future.result()
                results.append(result)
                source, destination, rows, old_size, new_size = result
                print(
                    f"[{rows} rows] {source} -> {destination} "
                    f"({old_size / 1e9:.2f} GB -> {new_size / 1e9:.2f} GB)"
                )

    old_total = sum(result[3] for result in results)
    new_total = sum(result[4] for result in results)
    ratio = new_total / old_total if old_total else 0.0
    print(f"Done: {old_total / 1e9:.2f} GB -> {new_total / 1e9:.2f} GB ({ratio:.1%} retained).")


if __name__ == "__main__":
    main()
