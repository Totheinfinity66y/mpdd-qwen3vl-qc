#!/usr/bin/env python3
"""Rule-based rewards for the MPDD VQA task (pure stdlib, CPU friendly).

Used by ``best_of_g.py`` and by the GRPO page's teaching demo.  These are
*heuristics*: they reward parseable formats, the label, keyword-level reasoning
and brevity.  They are deliberately simple so that a reviewer can see exactly
where a policy could game them.
"""
from __future__ import annotations

import re

OPTION_RE = re.compile(r"Answer:\s*([A-E])\.", re.I)
WHOLE_ANSWER_RE = re.compile(r"\s*(?:Answer:\s*)?([A-E])\.?\s*", re.I)
FINAL_ANSWER_RE = re.compile(r"Answer:\s*[A-E]\.\s*$")
STANDALONE_RE = re.compile(r"\b([A-E])\b")

# Concrete defect cues used by the teaching reward.  This is not a semantic
# judge; it only checks whether the answer talks about a plausible defect.
DEFECT_CUE = re.compile(
    r"\b(bend|bends|bending|screw|screws|hole|holes|scratch|scratches|"
    r"drip|drips|uneven|misalign|misaligned|missing|extra|defect|defects)\b",
    re.I,
)
NO_DEFECT = re.compile(
    r"no (clear |visible )?defect|no defects|appears identical|no visible|structurally intact",
    re.I,
)


def parse_answer(text: str, options=("A", "B")):
    """Return the option letter, or None.

    Priority: ``Answer: X.`` -> whole-string letter -> last standalone A-E.
    The last rule mirrors the evaluation script but still requires X to be one
    of the actual options.
    """
    if not text:
        return None
    match = OPTION_RE.search(text)
    if match and match.group(1).upper() in options:
        return match.group(1).upper()
    match = WHOLE_ANSWER_RE.fullmatch(text)
    if match and match.group(1).upper() in options:
        return match.group(1).upper()
    hits = STANDALONE_RE.findall(text)
    if hits and hits[-1].upper() in options:
        return hits[-1].upper()
    return None


def format_reward(text: str, prompt_style: str, options=("A", "B")) -> float:
    """1 if the response is fully parseable in the requested format, else 0."""
    answer = parse_answer(text, options)
    if answer is None:
        return 0.0
    if prompt_style == "direct":
        return 1.0 if WHOLE_ANSWER_RE.fullmatch(text) else 0.0
    return 1.0 if FINAL_ANSWER_RE.search(text) else 0.0


def correctness_reward(text: str, label: str, options=("A", "B")) -> float:
    """+1 correct, -1 wrong or unparseable."""
    return 1.0 if parse_answer(text, options) == label else -1.0


def reason_reward(text: str, label: str, answer=None) -> float:
    """Keyword-level reasoning score in [-1.5, +1.0] before weighting.

    * a concrete defect cue: +1
    * "no clear defect" consistent with a normal label: +1
    * "no clear defect" while the label is defective: -1.5
    """
    answer = answer or parse_answer(text)
    score = 0.0
    if DEFECT_CUE.search(text or ""):
        score += 1.0
    if NO_DEFECT.search(text or ""):
        score += 1.0 if (label == "B" and answer == "B") else -1.5
    return score


def approx_tokens(text: str) -> int:
    """Cheap token estimate: one token per ~4 characters, at least 1."""
    return max(1, round(len((text or "").strip()) / 4))


def length_reward(text: str, free_tokens: int = 128, per_token: float = -0.001) -> float:
    """Penalise only the tokens beyond ``free_tokens``."""
    return per_token * max(0, approx_tokens(text) - free_tokens)


def score(
    text: str,
    label: str,
    prompt_style: str = "direct",
    options=("A", "B"),
    w_format: float = 0.2,
    w_correct: float = 1.0,
    w_reason: float = 0.2,
    w_length: float = -0.001,
) -> dict:
    """Return the total and its components for one response."""
    answer = parse_answer(text, options)
    parts = {
        "format": w_format * format_reward(text, prompt_style, options),
        "correct": w_correct * correctness_reward(text, label, options),
        "reason": w_reason * reason_reward(text, label, answer) if prompt_style != "direct" else 0.0,
        "length": length_reward(text, per_token=w_length),
    }
    parts["total"] = sum(parts.values())
    parts["answer"] = answer
    parts["correct_flag"] = answer == label
    return parts


if __name__ == "__main__":
    # Tiny self-check with the responses shown on the GRPO page.
    label = "A"
    samples = {
        "direct-short": ("A", "direct", 1.0),
        "direct-answer": ("Answer: A.", "direct", 1.0),
        "cot-correct": ("Compare with the reference. The bracket has a missing screw. Answer: A.", "reasoning", 1.0),
        "cot-wrong": ("No clear defect is apparent in the comparison. Answer: B.", "reasoning", -1.0),
    }
    for name, (text, style, expected_correct) in samples.items():
        result = score(text, label, style)
        assert result["correct_flag"] is (expected_correct > 0), name
        assert format_reward(text, style) == 1.0, name
        print(f"{name:14s} answer={result['answer']} total={result['total']:+.3f} parts={ {k: round(v, 3) for k, v in result.items() if isinstance(v, float)} }")
    assert parse_answer("The answer is B", ("A", "B")) == "B"
    assert parse_answer("C", ("A", "B")) is None
    assert length_reward("A") == 0.0
    print("reward.py self-check: OK")
