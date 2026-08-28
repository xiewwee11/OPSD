# Copyright 2024 Bytedance Ltd. and/or its affiliates
# Copyright 2022 EleutherAI and the HuggingFace Inc. team. All rights reserved.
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
# Adapted from https://github.com/EleutherAI/lm-evaluation-harness/blob/main/lm_eval/tasks/hendrycks_math/utils.py

import ast
import re
from decimal import Decimal, InvalidOperation
from fractions import Fraction


_ANSWER_SEPARATOR = "\x1f"
_FINAL_ANSWER_RE = re.compile(
    r"(?:final\s+answer|the\s+answer|answer)(?:\s+is)?\s*[:：]?\s*(.*)$",
    flags=re.IGNORECASE,
)
_CONCLUSION_RE = re.compile(r"(?:therefore|thus|hence|答案)", flags=re.IGNORECASE)
_UNCERTAIN_ANSWER_RE = re.compile(
    r"\b(?:maybe|perhaps|possibly|probably|guess|i\s+think|might\s+be|could\s+be)\b"
    r"|(?:可能|也许|或许|猜测|不确定)",
    flags=re.IGNORECASE,
)
_ALLOWED_CONCLUSION_PREFIX_WORDS = {"so", "therefore", "thus", "hence"}
_FINISH_REASON_UNSET = object()


def compute_score(solution_str, ground_truth, finish_reason=_FINISH_REASON_UNSET) -> float:
    r"""Judge the final answer without scanning arbitrary intermediate reasoning.

    The primary answer is the last ``\boxed{}``/``\fbox{}`` expression.  If no
    box exists, only the final three non-empty lines are considered, and a
    conclusion marker such as ``Final answer`` or ``Therefore`` is required.

    Besides the historical MATH string normalization, the judge accepts exact
    decimal equivalents (for example, ``14.0`` and ``14``), harmless assignment
    prefixes (``a=1 or a=2``), and equivalent unordered multi-value formatting
    (comma versus ``and``/``or``).  It still rejects incomplete answer sets and
    earlier correct boxes followed by a wrong final box.

    When ``finish_reason`` is supplied by a rollout, only a normal ``stop``
    containing a complete final box is eligible for reward. Direct/offline
    calls that omit it retain the conservative unboxed-tail fallback.
    """
    try:
        if solution_str is None or ground_truth is None:
            return 0.0
        is_rollout = finish_reason is not _FINISH_REASON_UNSET
        if is_rollout and finish_reason != "stop":
            return 0.0

        solution_str = str(solution_str)
        answer = extract_final_answer(solution_str, require_boxed=is_rollout)
        if answer is None:
            return 0.0

        ground_truth = normalize_ground_truth(_clean_candidate(str(ground_truth)))
        ground_truth = _clean_candidate(ground_truth)
        if answers_equivalent(answer, ground_truth):
            return 1.0

        rhs = _safe_single_rhs(answer, ground_truth)
        if rhs is not None and answers_equivalent(rhs, ground_truth):
            return 1.0

        if _unordered_multi_value_equivalent(answer, ground_truth):
            return 1.0
    except Exception as e:
        print(e)

    return 0.0


def _boxed_items(text):
    """Return balanced braced boxes as ``(start, end, content)`` tuples."""
    found = []
    for token in ("\\boxed{", "\\fbox{"):
        position = 0
        while True:
            start = text.find(token, position)
            if start < 0:
                break

            left_brace = start + len(token) - 1
            depth = 0
            for end in range(left_brace, len(text)):
                if text[end] == "{":
                    depth += 1
                elif text[end] == "}":
                    depth -= 1
                    if depth == 0:
                        found.append((start, end + 1, text[left_brace + 1 : end].strip()))
                        position = end + 1
                        break
            else:
                position = start + len(token)

    return sorted(found)


def normalize_ground_truth(ground_truth):
    """Remove one outer box only when it encloses the complete ground truth."""
    text = ground_truth.strip()
    boxes = _boxed_items(text)
    if len(boxes) == 1 and boxes[0][0] == 0 and boxes[0][1] == len(text):
        return boxes[0][2]
    return text


def _clean_candidate(candidate):
    candidate = candidate.strip().strip("$").strip()
    if candidate.startswith("\\(") and candidate.endswith("\\)"):
        candidate = candidate[2:-2].strip()
    return re.sub(r"[\s。.,，;；]+$", "", candidate)


def _has_explicit_conclusion_prefix(line, marker_start):
    """Reject prose before a tail marker unless it is a conclusion connective."""
    prefix_words = re.findall(r"[A-Za-z]+", line[:marker_start].lower())
    return all(word in _ALLOWED_CONCLUSION_PREFIX_WORDS for word in prefix_words)


def extract_final_answer(solution_str, require_boxed=False):
    """Extract the final boxed answer or a conservative unboxed tail answer."""
    last_box_marker = max(solution_str.rfind("\\boxed"), solution_str.rfind("\\fbox"))
    boxes = _boxed_items(solution_str)
    if last_box_marker >= 0:
        # The latest box occurrence is authoritative. In particular, do not
        # fall back to an earlier complete box when generation ends in an
        # unclosed ``\boxed{`` after repeating the answer until truncation.
        for start, _, content in reversed(boxes):
            if start == last_box_marker:
                return _clean_candidate(content) or None

        # Preserve support for the historical unbraced ``\boxed answer`` form
        # only for offline compatibility. Rollout reward requires balanced
        # braces around the submitted answer.
        if not require_boxed and solution_str.startswith("\\boxed ", last_box_marker):
            old_style_box = last_boxed_only_string(solution_str)
            if old_style_box is not None:
                return _clean_candidate(remove_boxed(old_style_box)) or None
        return None

    if require_boxed:
        return None

    lines = [line.strip() for line in solution_str.splitlines() if line.strip()]
    tail = lines[-3:]
    for index in range(len(tail) - 1, -1, -1):
        line = tail[index]
        if _UNCERTAIN_ANSWER_RE.search(line):
            continue

        match = _FINAL_ANSWER_RE.search(line)
        if match and _has_explicit_conclusion_prefix(line, match.start()):
            candidate = _clean_candidate(match.group(1))
            if candidate:
                return candidate
            if index + 1 < len(tail):
                next_line = tail[index + 1]
                candidate = _clean_candidate(next_line)
                if candidate and _UNCERTAIN_ANSWER_RE.search(next_line) is None:
                    return candidate
        conclusion = _CONCLUSION_RE.search(line)
        if conclusion and _has_explicit_conclusion_prefix(line, conclusion.start()):
            return _clean_candidate(line)

    return None


def _numeric_equal(answer, ground_truth):
    number = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)"
    if re.fullmatch(number, answer.strip()) is None or re.fullmatch(number, ground_truth.strip()) is None:
        return False
    try:
        return Decimal(answer.strip()) == Decimal(ground_truth.strip())
    except InvalidOperation:
        return False


def answers_equivalent(answer, ground_truth):
    return is_equiv(answer, ground_truth) or _numeric_equal(answer, ground_truth)


def _top_level_equal_parts(text):
    depth = 0
    cuts = []
    for index, char in enumerate(text):
        if char in "{[(":
            depth += 1
        elif char in "}])":
            depth = max(0, depth - 1)
        elif char == "=" and depth == 0:
            cuts.append(index)

    if not cuts:
        return [text]

    parts = []
    start = 0
    for cut in cuts:
        parts.append(_clean_candidate(text[start:cut]))
        start = cut + 1
    parts.append(_clean_candidate(text[start:]))
    return parts


def _safe_numeric_expression(expression):
    """Evaluate a small arithmetic-only expression without using ``eval``."""
    if len(expression) > 80 or re.fullmatch(r"[\d\s.+\-*/()]+", expression) is None:
        raise ValueError("not a small numeric expression")

    tree = ast.parse(expression, mode="eval")

    def visit(node):
        if isinstance(node, ast.Expression):
            return visit(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return Fraction(str(node.value))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = visit(node.operand)
            return value if isinstance(node.op, ast.UAdd) else -value
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
            left = visit(node.left)
            right = visit(node.right)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            return left / right
        raise ValueError("unsupported numeric expression")

    return visit(tree)


def _ground_truth_is_value(ground_truth):
    return re.search(r"=|<|>|\\(?:le|ge|in)\b|\\begin\{cases\}", ground_truth) is None


def _safe_single_rhs(answer, ground_truth):
    """Strip one assignment prefix while rejecting a false numeric equality."""
    if not _ground_truth_is_value(ground_truth):
        return None

    parts = _top_level_equal_parts(answer)
    if len(parts) < 2:
        return None

    lhs, rhs = parts[-2], parts[-1]
    if re.search(r"[A-Za-z]", lhs):
        return rhs

    try:
        if _safe_numeric_expression(lhs) == _safe_numeric_expression(rhs):
            return rhs
    except (SyntaxError, ValueError, ZeroDivisionError):
        pass
    return None


def _split_answer_items(answer):
    answer = re.sub(
        r"\\(?:text|mathrm)\s*\{\s*(?:or|and)\s*\}",
        _ANSWER_SEPARATOR,
        answer,
        flags=re.IGNORECASE,
    )
    answer = re.sub(
        r"(?<![A-Za-z])(?:or|and)(?![A-Za-z])",
        _ANSWER_SEPARATOR,
        answer,
        flags=re.IGNORECASE,
    )
    answer = answer.replace("\\quad", " ").replace("\\;", " ")

    items = []
    start = 0
    depth = 0
    for index, char in enumerate(answer):
        if char in "{[(":
            depth += 1
        elif char in "}])":
            depth = max(0, depth - 1)
        elif depth == 0 and (char == _ANSWER_SEPARATOR or char in ",，"):
            item = _clean_candidate(answer[start:index])
            if item:
                items.append(item)
            start = index + 1

    item = _clean_candidate(answer[start:])
    if item:
        items.append(item)
    return items


def _strip_assignment_prefix(answer_item):
    parts = _top_level_equal_parts(answer_item)
    return parts[-1] if len(parts) > 1 else answer_item


def _unordered_multi_value_equivalent(answer, ground_truth):
    if "=" in ground_truth:
        return False

    answer_items = [_strip_assignment_prefix(item) for item in _split_answer_items(answer)]
    ground_truth_items = _split_answer_items(ground_truth)
    if len(answer_items) < 2 or len(answer_items) != len(ground_truth_items):
        return False

    used_ground_truth_items = set()
    for answer_item in answer_items:
        for index, ground_truth_item in enumerate(ground_truth_items):
            if index not in used_ground_truth_items and answers_equivalent(answer_item, ground_truth_item):
                used_ground_truth_items.add(index)
                break
        else:
            return False
    return True


# string normalization from https://github.com/EleutherAI/lm-evaluation-harness/blob/master/lm_eval/tasks/hendrycks_math.py
def is_equiv(str1, str2, verbose=False):
    if str1 is None and str2 is None:
        print("WARNING: Both None")
        return True
    if str1 is None or str2 is None:
        return False

    try:
        ss1 = strip_string(str1)
        ss2 = strip_string(str2)
        if verbose:
            print(ss1, ss2)
        return ss1 == ss2
    except Exception:
        return str1 == str2


def remove_boxed(s):
    if "\\boxed " in s:
        left = "\\boxed "
        assert s[: len(left)] == left
        return s[len(left) :]

    left = "\\boxed{"

    assert s[: len(left)] == left
    assert s[-1] == "}"

    return s[len(left) : -1]


def last_boxed_only_string(string):
    idx = string.rfind("\\boxed")
    if "\\boxed " in string:
        return "\\boxed " + string.split("\\boxed ")[-1].split("$")[0]
    if idx < 0:
        idx = string.rfind("\\fbox")
        if idx < 0:
            return None

    i = idx
    right_brace_idx = None
    num_left_braces_open = 0
    while i < len(string):
        if string[i] == "{":
            num_left_braces_open += 1
        if string[i] == "}":
            num_left_braces_open -= 1
            if num_left_braces_open == 0:
                right_brace_idx = i
                break
        i += 1

    retval = None if right_brace_idx is None else string[idx : right_brace_idx + 1]

    return retval


def fix_fracs(string):
    substrs = string.split("\\frac")
    new_str = substrs[0]
    if len(substrs) > 1:
        substrs = substrs[1:]
        for substr in substrs:
            new_str += "\\frac"
            if substr[0] == "{":
                new_str += substr
            else:
                try:
                    assert len(substr) >= 2
                except Exception:
                    return string
                a = substr[0]
                b = substr[1]
                if b != "{":
                    if len(substr) > 2:
                        post_substr = substr[2:]
                        new_str += "{" + a + "}{" + b + "}" + post_substr
                    else:
                        new_str += "{" + a + "}{" + b + "}"
                else:
                    if len(substr) > 2:
                        post_substr = substr[2:]
                        new_str += "{" + a + "}" + b + post_substr
                    else:
                        new_str += "{" + a + "}" + b
    string = new_str
    return string


def fix_a_slash_b(string):
    if len(string.split("/")) != 2:
        return string
    a = string.split("/")[0]
    b = string.split("/")[1]
    try:
        a = int(a)
        b = int(b)
        assert string == "{}/{}".format(a, b)
        new_string = "\\frac{" + str(a) + "}{" + str(b) + "}"
        return new_string
    except Exception:
        return string


def remove_right_units(string):
    # "\\text{ " only ever occurs (at least in the val set) when describing units
    if "\\text{ " in string:
        splits = string.split("\\text{ ")
        assert len(splits) == 2
        return splits[0]
    else:
        return string


def fix_sqrt(string):
    if "\\sqrt" not in string:
        return string
    splits = string.split("\\sqrt")
    new_string = splits[0]
    for split in splits[1:]:
        if split[0] != "{":
            a = split[0]
            new_substr = "\\sqrt{" + a + "}" + split[1:]
        else:
            new_substr = "\\sqrt" + split
        new_string += new_substr
    return new_string


def strip_string(string):
    # linebreaks
    string = string.replace("\n", "")

    # remove inverse spaces
    string = string.replace("\\!", "")

    # replace \\ with \
    string = string.replace("\\\\", "\\")

    # replace tfrac and dfrac with frac
    string = string.replace("tfrac", "frac")
    string = string.replace("dfrac", "frac")

    # remove \left and \right
    string = string.replace("\\left", "")
    string = string.replace("\\right", "")

    # Remove circ (degrees)
    string = string.replace("^{\\circ}", "")
    string = string.replace("^\\circ", "")

    # remove dollar signs
    string = string.replace("\\$", "")

    # remove units (on the right)
    string = remove_right_units(string)

    # remove percentage
    string = string.replace("\\\\%", "")
    string = string.replace("\\%", "")

    # " 0." equivalent to " ." and "{0." equivalent to "{." Alternatively, add "0" if "." is the start of the string
    string = string.replace(" .", " 0.")
    string = string.replace("{.", "{0.")
    # if empty, return empty string
    if len(string) == 0:
        return string
    if string[0] == ".":
        string = "0" + string

    # to consider: get rid of e.g. "k = " or "q = " at beginning
    if len(string.split("=")) == 2 and len(string.split("=")[0]) <= 2:
        string = string.split("=")[1]

    # fix sqrt3 --> sqrt{3}
    string = fix_sqrt(string)

    # remove spaces
    string = string.replace(" ", "")

    # \frac1b or \frac12 --> \frac{1}{b} and \frac{1}{2}, etc. Even works with \frac1{72} (but not \frac{72}1).
    # Also does a/b --> \\frac{a}{b}
    string = fix_fracs(string)

    # manually change 0.5 --> \frac{1}{2}
    if string == "0.5":
        string = "\\frac{1}{2}"

    # NOTE: X/Y changed to \frac{X}{Y} in dataset, but in simple cases fix in case the model output is X/Y
    string = fix_a_slash_b(string)

    return string
