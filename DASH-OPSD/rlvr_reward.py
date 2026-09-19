"""RLVR correctness reward — aligned with grpo_train.py::reward_correctness.

Thinking-aware boxed extraction (only after </think>) + math_verify parse/verify
+ MCQ string-match fallback. Kept identical to the original OPSD GRPO reward so the
JSD+GRPO hybrid uses the exact same correctness signal.
"""
import re

try:
    from math_verify import parse, verify
except Exception:  # pragma: no cover
    parse = verify = None


def extract_boxed_answer(text):
    """Extract \\boxed{...} answer; for thinking models only search after </think>."""
    think_end = text.rfind("</think>")
    search_text = text[think_end + len("</think>"):] if think_end != -1 else text
    idx = search_text.find(r"\boxed{")
    if idx == -1:
        return None
    start = idx + len(r"\boxed{")
    depth = 1
    i = start
    while i < len(search_text) and depth > 0:
        if search_text[i] == "{":
            depth += 1
        elif search_text[i] == "}":
            depth -= 1
        i += 1
    if depth == 0:
        return search_text[start:i - 1].strip()
    return None


def _preprocess_for_parse(answer):
    """Convert ratio a:b -> \\frac{a}{b} so math_verify can parse it."""
    if answer is None:
        return None
    m = re.fullmatch(r"\s*(-?\d+(?:\.\d+)?)\s*:\s*(-?\d+(?:\.\d+)?)\s*", answer)
    if m:
        return rf"\frac{{{m.group(1)}}}{{{m.group(2)}}}"
    return answer


def reward_correctness(completions, ground_truths):
    """completions/ground_truths: list[str] -> list[float] in {0,1}."""
    rewards = []
    for completion, gt in zip(completions, ground_truths):
        pred = extract_boxed_answer(completion)
        r = 0.0
        if parse is not None:
            gold_parsed = parse(gt)
            pred_parsed = parse(_preprocess_for_parse(pred))
            if gold_parsed is not None and pred_parsed is not None:
                try:
                    r = 1.0 if verify(gold_parsed, pred_parsed) else 0.0
                except Exception:
                    pass
        if r == 0.0:  # MCQ / exact string fallback
            pn = re.sub(r"\s+", "", pred or "").lower()
            gn = re.sub(r"\s+", "", gt or "").lower()
            if pn and pn == gn:
                r = 1.0
        rewards.append(r)
    return rewards
