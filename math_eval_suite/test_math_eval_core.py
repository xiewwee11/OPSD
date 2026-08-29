import argparse
import json
import tempfile
import unittest
from pathlib import Path

import math_eval_core as core
from math_eval_core import (
    Benchmark,
    extract_answer,
    grade,
    generation_config,
    math_verify_input,
    score,
)


class EvalCoreTests(unittest.TestCase):
    def test_nested_box_and_integer_leading_zero(self):
        answer, method = extract_answer(r"work... \boxed{\frac{1}{2}}")
        self.assertEqual((answer, method), (r"\frac{1}{2}", "boxed"))
        self.assertEqual(grade("25", "025", "integer"), (True, "integer"))

    def test_strict_boxed_is_default(self):
        self.assertEqual(extract_answer("Final answer: 25"), (None, "none"))
        self.assertEqual(extract_answer("reasoning\n25"), (None, "none"))
        self.assertEqual(
            extract_answer("Final answer: 25", allow_fallback=True),
            ("25", "answer_marker"),
        )

    def test_currency_reference_normalization(self):
        self.assertEqual(math_verify_input(r"\$32,\!348"), "$32348$")
        self.assertEqual(math_verify_input(r"\$18.90"), "$18.90$")
        self.assertEqual(
            math_verify_input(r"(2,12) \cup (12,102)"),
            r"$(2,12) \cup (12,102)$",
        )

    def test_avg8_and_pass8(self):
        benchmark = Benchmark("tiny", "unused", "test", "tiny.jsonl", ("problem",))
        args = argparse.Namespace(
            n=8, dataset=Path("tiny.jsonl"), model="model", base_url="http://localhost/v1",
            max_tokens=10, temperature=0.6, top_p=1.0, top_k=-1, min_p=0.0,
            seed=42, thinking="default", system_prompt="", user_template="{question}",
            allow_answer_fallback=False,
        )
        rows = [
            {"id": "a", "question": "a", "answer": "1"},
            {"id": "b", "question": "b", "answer": "2"},
        ]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with (root / "generations.jsonl").open("w", encoding="utf-8") as handle:
                for item in rows:
                    for sample_id in range(8):
                        # Problem a has 2/8 correct; problem b has 0/8.
                        response = r"\boxed{1}" if item["id"] == "a" and sample_id < 2 else r"\boxed{9}"
                        handle.write(json.dumps({
                            "id": item["id"], "sample_id": sample_id,
                            "status": "ok", "response": response,
                        }) + "\n")
            summary = score(
                args, benchmark, rows, root / "generations.jsonl",
                root / "comparison.jsonl", root / "summary.json",
            )
            self.assertEqual(summary["avg_at_8"], 2 / 16)
            self.assertEqual(summary["pass_at_8"], 1 / 2)

    def test_resume_config_is_json_stable(self):
        benchmark = Benchmark("tiny", "unused", "test", "tiny.jsonl", ("problem",))
        args = argparse.Namespace(
            model="m", base_url="u", n=8, max_tokens=10, temperature=0.6,
            top_p=1.0, top_k=-1, min_p=0.0, seed=42, thinking="default",
            system_prompt="", user_template="{question}",
            allow_answer_fallback=False,
        )
        config = generation_config(args, benchmark)
        self.assertEqual(config, json.loads(json.dumps(config)))

    def test_resume_retries_generation_errors(self):
        benchmark = Benchmark("tiny", "unused", "test", "tiny.jsonl", ("problem",))
        args = argparse.Namespace(
            n=2, concurrency=1, retries=0, overwrite=False,
            system_prompt="", user_template="{question}", model="m", base_url="u",
            max_tokens=1, temperature=0.6, top_p=1.0, top_k=-1, min_p=0.0,
            seed=42, thinking="default", api_key="EMPTY", timeout=1.0,
            retry_backoff=0.0, allow_answer_fallback=False,
        )
        rows = [{"id": "a", "question": "q", "answer": "1"}]
        original = core.generate_one
        try:
            core.generate_one = lambda item, sample_id, args: {
                "id": item["id"], "sample_id": sample_id,
                "status": "error", "error": "mock",
            }
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "generations.jsonl"
                core.generate(args, benchmark, rows, path)
                core.generate_one = lambda item, sample_id, args: {
                    "id": item["id"], "sample_id": sample_id,
                    "status": "ok", "response": r"\boxed{1}",
                }
                core.generate(args, benchmark, rows, path)
                latest = core.latest_generations(path)
                self.assertEqual({row["status"] for row in latest.values()}, {"ok"})
                self.assertEqual(len(latest), 2)
        finally:
            core.generate_one = original


if __name__ == "__main__":
    unittest.main()
