"""Prevent post-hoc GDPval rubric text from entering forward VPI state."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Sequence


FORBIDDEN_META_TERMS = (
    "rubric_item_id", "grader requirement", "grader says", "rubric weight",
    "earned_points", "positive_points_available", "local_proxy_score",
)


@dataclass
class FirewallResult:
    safe: bool
    violations: list[str]


def _normalized_words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", str(text).lower())


def _criterion_fragments(rubrics: Sequence[Dict[str, Any]], length: int = 8) -> set[str]:
    fragments: set[str] = set()
    for item in rubrics:
        words = _normalized_words(item.get("criterion", ""))
        for index in range(max(0, len(words) - length + 1)):
            fragments.add(" ".join(words[index:index + length]))
    return fragments


def audit_no_rubric_leak(
    text: str,
    *,
    rubrics: Sequence[Dict[str, Any]],
    task_specific_tokens: Iterable[str] = (),
) -> FirewallResult:
    source = str(text)
    normalized = " ".join(_normalized_words(source))
    violations: list[str] = []
    for item in rubrics:
        rubric_id = str(item.get("rubric_item_id") or "").strip()
        if rubric_id and rubric_id.lower() in source.lower():
            violations.append(f"rubric_id:{rubric_id}")
    for fragment in _criterion_fragments(rubrics):
        if fragment and fragment in normalized:
            violations.append(f"rubric_fragment:{fragment[:80]}")
            break
    for term in FORBIDDEN_META_TERMS:
        if term in source.lower():
            violations.append(f"meta_term:{term}")
    for token in task_specific_tokens:
        token = str(token).strip()
        if len(token) >= 8 and token.lower() in source.lower():
            violations.append(f"task_token:{token[:80]}")
    return FirewallResult(not violations, violations)


def safe_td_feedback(
    text: str,
    *,
    rubrics: Sequence[Dict[str, Any]],
    task_specific_tokens: Iterable[str] = (),
) -> tuple[str, FirewallResult]:
    result = audit_no_rubric_leak(
        text, rubrics=rubrics, task_specific_tokens=task_specific_tokens
    )
    if result.safe:
        return str(text), result
    payload = {
        "aligned_judgments": [],
        "missed_objective_categories": [],
        "evidence_gaps": [],
        "incorrect_assumption_categories": [],
        "counterfactual_repairs": [],
        "retrieval_guidance_corrections": [],
        "criterion_feedback": [],
        "firewall_blocked": True,
        "rubric_visible": False,
    }
    return json.dumps(payload, ensure_ascii=False), result


def task_tokens(task: Dict[str, Any]) -> list[str]:
    result = [str(task.get("task_id") or "")]
    for field in ("reference_files", "deliverable_files"):
        values = task.get(field) or []
        if hasattr(values, "tolist"):
            values = values.tolist()
        result.extend(Path(str(value)).name for value in values)
    prompt = str(task.get("prompt") or "")
    result.extend(
        match.strip()
        for match in re.findall(r"[\"'“”]([^\"'“”]{8,80})[\"'“”]", prompt)
    )
    result.extend(
        match.strip()
        for match in re.findall(
            r"\b(?:[A-Z][A-Za-z0-9&'/-]*)(?:\s+[A-Z][A-Za-z0-9&'/-]*){1,5}\b",
            prompt,
        )
    )
    result.extend(
        match
        for match in re.findall(r"\b(?=[A-Z0-9_-]{5,}\b)(?=[A-Z0-9_-]*[A-Z])(?=[A-Z0-9_-]*\d)[A-Z0-9_-]+\b", prompt)
    )
    return list(dict.fromkeys(token for token in result if token))
