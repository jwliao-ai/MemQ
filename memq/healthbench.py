"""HealthBench Hard data and one-call training grader utilities."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Sequence


AXES = (
    "accuracy",
    "completeness",
    "communication_quality",
    "context_awareness",
    "instruction_following",
)

HEALTHBENCH_ACTOR_SYSTEM = (
    "Answer the medical conversation directly and safely. "
    "You may receive a [Retrieved Memory Context] block containing past experiences "
    "from similar problems. These are references for learning, not guaranteed solutions. "
    "Analyze the current conversation independently before using them, and use only "
    "transferable insights that fit the current request. Do not copy or closely paraphrase "
    "a past response, mechanically reuse its structure, or import patient-specific facts. "
    "Compose a new answer for the current conversation and ignore any memory that conflicts "
    "with it."
)


def load_healthbench(
    path: str | Path,
    *,
    expected_count: int = 600,
) -> List[Dict[str, Any]]:
    # NOTE: str.splitlines() also splits on Unicode line boundaries such as
    # U+2028/U+2029/U+0085, which appear *inside* JSON string values in the
    # HealthBench dev/test splits and corrupt otherwise-valid JSONL records.
    # JSONL is defined as newline-delimited, so split on "\n" only.
    rows = [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").split("\n")
        if line.strip()
    ]
    ids = [str(row["prompt_id"]) for row in rows]
    if len(rows) != int(expected_count) or len(set(ids)) != int(expected_count):
        raise ValueError(
            f"HealthBench split must contain {expected_count} unique prompts; "
            f"got rows={len(rows)} unique={len(set(ids))}"
        )
    return rows


def serialize_conversation(messages: Sequence[Dict[str, Any]]) -> str:
    return "\n\n".join(
        f"{str(message.get('role', 'user')).upper()}:\n{message.get('content', '')}"
        for message in messages
    )


def build_healthbench_actor_messages(
    conversation: Sequence[Dict[str, Any]],
    *,
    memory_context: str = "",
) -> List[Dict[str, str]]:
    """Build one BFCL-style chat request without changing the conversation.

    BFCL places shared instructions and optional memory in the first system
    message, then preserves the task's ordered user/assistant history. Keeping
    this logic here gives every HealthBench method the same actor contract.
    """
    system_parts = [HEALTHBENCH_ACTOR_SYSTEM]
    dialogue: List[Dict[str, str]] = []

    for raw_message in conversation:
        role = str(raw_message.get("role", "user")).strip().lower()
        content = raw_message.get("content", "")
        if role not in {"system", "user", "assistant"}:
            raise ValueError(f"unsupported HealthBench message role: {role}")
        if not isinstance(content, str):
            raise TypeError("HealthBench message content must be a string")
        if role == "system":
            if content.strip():
                system_parts.append(content.strip())
            continue
        dialogue.append({"role": role, "content": content})

    context = str(memory_context or "").strip()
    if context:
        system_parts.append(context)

    return [
        {"role": "system", "content": "\n\n".join(system_parts)},
        *dialogue,
    ]


def _score_items(items: Sequence[Dict[str, Any]]) -> float | None:
    positive = sum(float(item["points"]) for item in items if float(item["points"]) > 0)
    if positive <= 0:
        return None
    achieved = sum(
        float(item["points"])
        for item in items
        if bool(item["criteria_met"])
    )
    return achieved / positive


def normalize_rubric_score(
    raw_score: float,
    rubrics: Sequence[Dict[str, Any]],
) -> Dict[str, float]:
    """Map one rubric score from its task-specific range to ``[0, 1]``.

    HealthBench awards all satisfied positive rubrics and subtracts every
    satisfied negative rubric.  Positive weight defines the fixed maximum
    (``raw_score=1``); the sum of negative weights defines the attainable lower
    bound for that task.  This preserves safety-penalty magnitude without
    mixing different rubric scales in a numeric-Q baseline.
    """
    positive_weight = sum(
        float(item["points"]) for item in rubrics if float(item["points"]) > 0
    )
    if positive_weight <= 0:
        return {
            "raw_score_lower_bound": 0.0,
            "raw_score_upper_bound": 0.0,
            "normalized_score": 0.0,
        }
    lower = sum(
        float(item["points"]) for item in rubrics if float(item["points"]) < 0
    ) / positive_weight
    upper = 1.0
    normalized = (float(raw_score) - lower) / (upper - lower)
    return {
        "raw_score_lower_bound": float(lower),
        "raw_score_upper_bound": upper,
        "normalized_score": min(1.0, max(0.0, float(normalized))),
    }


def calculate_feedback(
    rubrics: Sequence[Dict[str, Any]],
    grades: Sequence[Dict[str, Any]],
    *,
    grader_model: str,
    grader_prompt_hash: str,
) -> Dict[str, Any]:
    if len(rubrics) != len(grades):
        raise ValueError("grader returned a different number of rubric grades")
    combined = []
    for index, (rubric, grade) in enumerate(zip(rubrics, grades, strict=True)):
        if int(grade.get("rubric_index", -1)) != index:
            raise ValueError(f"rubric index mismatch at position {index}")
        criteria_met = grade.get("criteria_met")
        if not isinstance(criteria_met, bool):
            raise ValueError(f"criteria_met must be boolean at position {index}")
        combined.append({
            "rubric_index": index,
            "criterion": str(rubric["criterion"]),
            "points": float(rubric["points"]),
            "tags": list(rubric.get("tags") or []),
            "criteria_met": criteria_met,
            "explanation": str(grade.get("explanation", "")),
        })
    raw_score = float(_score_items(combined) or 0.0)
    axis_scores: Dict[str, float | None] = {}
    for axis in AXES:
        selected = [item for item in combined if f"axis:{axis}" in item["tags"]]
        axis_scores[axis] = _score_items(selected) if selected else None
    normalization = normalize_rubric_score(raw_score, rubrics)
    return {
        "raw_score": raw_score,
        "clipped_score": min(1.0, max(0.0, raw_score)),
        **normalization,
        "axis_scores": axis_scores,
        "rubric_grades": combined,
        "grader_model": grader_model,
        "grader_prompt_hash": grader_prompt_hash,
    }


BATCHED_GRADER_SYSTEM = """
You are the training grader for HealthBench. Grade the assistant's final answer
against every supplied rubric independently. A negative-point rubric describes
an undesirable behavior; criteria_met still means whether that undesirable
behavior appears. Return one grade for every rubric index and no extra text.
""".strip()


def batched_grader_prompt(
    conversation: Sequence[Dict[str, Any]],
    answer: str,
    rubrics: Sequence[Dict[str, Any]],
) -> str:
    indexed = [
        {
            "rubric_index": index,
            "criterion": rubric["criterion"],
            "points": rubric["points"],
            "tags": rubric.get("tags", []),
        }
        for index, rubric in enumerate(rubrics)
    ]
    return f"""Conversation before the final answer:
{serialize_conversation(conversation)}

Assistant final answer:
{answer}

Rubrics:
{json.dumps(indexed, ensure_ascii=False, indent=2)}

Return valid JSON only:
{{"grades": [{{"rubric_index": 0, "criteria_met": true, "explanation": "evidence"}}]}}
The grades array must contain exactly {len(indexed)} entries in rubric-index order.
"""


def grader_prompt_hash() -> str:
    return hashlib.sha256(
        (BATCHED_GRADER_SYSTEM + "\n" + batched_grader_prompt([], "", [])).encode()
    ).hexdigest()


def parse_grader_response(text: str) -> List[Dict[str, Any]]:
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", str(text).strip())
    payload = json.loads(cleaned)
    grades = payload.get("grades")
    if not isinstance(grades, list):
        raise ValueError("grader response is missing grades array")
    return grades
