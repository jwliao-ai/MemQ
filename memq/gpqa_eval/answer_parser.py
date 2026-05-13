"""Answer extraction and correctness checking for GPQA multiple-choice questions."""

from __future__ import annotations

import re
from typing import Optional

LETTER_TO_INDEX = {"A": 0, "B": 1, "C": 2, "D": 3}

# Regex patterns tried in order (first match wins).
# Adapted from 3rdparty/gpqa/baselines/run_baseline.py:AnswerPredictor.parse_sampled_answer
_ANSWER_PATTERNS = [
    re.compile(r"answer is \((.)\)"),
    re.compile(r"Answer: \((.)\)"),
    re.compile(r"answer: \((.)\)"),
    re.compile(r"answer \((.)\)"),
    re.compile(r"\((.)\)"),
]


def parse_answer(text: str) -> Optional[str]:
    """Extract answer letter (A/B/C/D) from model response text.

    Returns:
        The letter string ('A', 'B', 'C', or 'D'), or None if not found.
    """
    if not text:
        return None
    for pattern in _ANSWER_PATTERNS:
        match = pattern.search(text)
        if match and match.group(1) in LETTER_TO_INDEX:
            return match.group(1)
    return None


def check_correct(parsed_letter: Optional[str], correct_index: int) -> bool:
    """Check whether the parsed answer letter matches the correct index."""
    if parsed_letter is None:
        return False
    return LETTER_TO_INDEX.get(parsed_letter, -1) == correct_index
