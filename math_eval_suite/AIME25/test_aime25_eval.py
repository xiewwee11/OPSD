import importlib.util
import unittest

from AIME25.aime25_eval import extract_answer, verify_aime_answer


class Aime25ParserTests(unittest.TestCase):
    def test_strict_boxed_default_and_nested_latex(self):
        self.assertEqual(
            extract_answer(r"reasoning \boxed{\frac{50}{2}}"),
            (r"\frac{50}{2}", "boxed"),
        )
        self.assertEqual(extract_answer("Final answer: 25"), (None, "none"))
        self.assertEqual(extract_answer("reasoning\n25"), (None, "none"))

    def test_last_box_wins(self):
        self.assertEqual(
            extract_answer(r"first \boxed{24}, corrected \boxed{25}"),
            ("25", "boxed"),
        )

    def test_explicit_lenient_mode(self):
        self.assertEqual(
            extract_answer("Final answer: 25", allow_fallback=True),
            ("25", "answer_marker"),
        )

    @unittest.skipUnless(importlib.util.find_spec("math_verify"), "math_verify is not installed")
    def test_math_equivalence_edges(self):
        for prediction in ("25", "025", "25.0", r"\frac{50}{2}"):
            with self.subTest(prediction=prediction):
                self.assertEqual(verify_aime_answer(prediction, "025"), (True, "math_verify"))
        self.assertFalse(verify_aime_answer("26", "025")[0])


if __name__ == "__main__":
    unittest.main()
