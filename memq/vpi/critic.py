"""Regional value critic whose only trainable object is a TextGrad Variable."""

from __future__ import annotations

import json
import hashlib
import logging
import re
from collections import defaultdict
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Sequence, Tuple

from textgrad import Variable
from textgrad.autograd import FormattedLLMCall
from textgrad.optimizer import TGD

from memq.automationbench_eval.reflection_diagnostics import (
    validate_reflection_diagnostics,
)
from memq.providers.base import BaseLLM
from memq.gdpval_firewall import audit_no_rubric_leak, safe_td_feedback

from .audit import VPIAuditLogger
from .line_q import (
    parse_axis_lines,
    project_axis_lines,
    render_axis_lines,
    validate_axis_replacements,
)
from .line_q_prompts import (
    AXIS_PATCH_ROLE,
    BASE_AXIS_LINES,
    GRADIENT_ROLE,
    UNIFIED_EVIDENCE_CONTRACT,
    build_axis_constraints,
    render_forward_criterion,
    render_optimizer_criterion,
)
from .prompts import (
    GRADIENT_SYSTEM,
    MEMORY_SCORE_SYSTEM,
    TRAJECTORY_Q_PACKET_INSTRUCTIONS,
    TRAJECTORY_Q_SYSTEM,
    TRAJECTORY_GRADIENT_SYSTEM,
    TRAJECTORY_TD_OUTPUT_INSTRUCTIONS,
    TRAJECTORY_TD_SYSTEM,
    HEALTHBENCH_Q_PACKET_INSTRUCTIONS,
    HEALTHBENCH_POSITIVE_Q_SYSTEM,
    HEALTHBENCH_Q_SYSTEM,
    HEALTHBENCH_AXIS_GRADIENT_SYSTEM,
    HEALTHBENCH_AXIS_POSITIVE_GRADIENT_SYSTEM,
    HEALTHBENCH_SELF_BATCH_GRADIENT_SYSTEM,
    HEALTHBENCH_GROUP_ADVANTAGE_CREDIT_SYSTEM,
    HEALTHBENCH_AXIS_TD_SYSTEM,
    HEALTHBENCH_AXIS_POSITIVE_TD_SYSTEM,
    HEALTHBENCH_TD_SYSTEM,
    GDPVAL_Q_PACKET_INSTRUCTIONS,
    GDPVAL_Q_SYSTEM,
    GDPVAL_TD_SYSTEM,
    gdpval_td_prompt,
    healthbench_axis_td_prompt,
    healthbench_axis_positive_td_prompt,
    healthbench_axis_batch_gradient_prompt,
    healthbench_self_batch_gradient_prompt,
    healthbench_group_advantage_credit_prompt,
    healthbench_td_prompt,
    VALUE_SYSTEM,
    gradient_prompt,
    memory_score_prompt,
    TEXTUAL_MEMORY_SYSTEM,
    TEXTUAL_TD_SYSTEM,
    TEXTUAL_VALUE_PACKET_INSTRUCTIONS,
    TEXTUAL_VALUE_SYSTEM,
    textual_memory_prompt,
    textual_td_prompt,
    textual_value_prompt,
    trajectory_gradient_prompt,
    trajectory_direct_td_prompt,
    value_prompt,
)
from .textgrad_engine import ProviderTextGradEngine

logger = logging.getLogger(__name__)

_Q_TEXT_HEADINGS = (
    "Q_TEXT",
    "TRAJECTORY_SUMMARY",
    "OUTCOME",
    "EVIDENCE",
    "CAUSE",
    "GUIDANCE",
    "APPLICABILITY",
)

_Q_TEXT_SECTION_ORDER = (
    "TRAJECTORY_SUMMARY",
    "OUTCOME",
    "EVIDENCE",
    "CAUSE",
    "GUIDANCE",
    "APPLICABILITY",
)

_TRAJECTORY_CRITERION_HEADINGS = (
    "TRAJECTORY_VALUE_CRITERION",
    "GOAL_COMPLETION",
    "EVIDENCE_SUFFICIENCY",
    "SUCCESS_CAUSES",
    "FAILURE_CAUSES",
    "CRITICAL_ASSUMPTIONS",
    "VERIFICATION_REQUIREMENTS",
    "EFFICIENCY_AND_RISK",
    "CREDIT_ASSIGNMENT",
)

_HEALTHBENCH_Q_HEADINGS = (
    "Q_TEXT",
    "CONDITION",
    "PRACTICE",
    "TRANSFER",
)

HEALTHBENCH_AXES = (
    "accuracy",
    "completeness",
    "communication_quality",
    "context_awareness",
    "instruction_following",
)

AUTOMATIONBENCH_OPTIMIZER_SYSTEM_PROMPT = """
You are a conservative editor of a persistent shared regional
trajectory-value criterion. Apply the evidence contract, preserve the current
criterion by default, and follow the requested output format exactly.
""".strip()

AUTOMATIONBENCH_UNIFIED_EVIDENCE_CONTRACT = f"""
The optimization variable is the current regional trajectory-value criterion.
The evidence contains the task and, for each rollout, its public execution
trajectory, reward-blind Q_TEXT, deterministic outcome metrics, benchmark
assertion results, and diagnostics derived from public tool calls and results.
Partial credit, assertions, and diagnostics are training supervision; they are
not inputs available to the forward critic and must not be copied into the
criterion as metadata.

The criterion is shared by every task in regional_scope.peer_task_ids. Treat
the current task group as local evidence for that shared object. Preserve
unaffected content exactly. A workflow-specific lesson may be added only with
an applicability condition visible in a future query or trajectory; do not
turn one workflow's entities, expected values, or action sequence into an
unconditional regional requirement.

Compare the rollouts directly. Step efficiency is secondary and is defined
only for exact success; never trade completion or partial progress for fewer
steps. Retrieved memory bodies are deliberately absent.

Return the complete criterion with each heading exactly once:
{", ".join(_TRAJECTORY_CRITERION_HEADINGS)}. Preserve unaffected headings and
sentences character-for-character. Return the current criterion unchanged when
the evidence supports no edit.
""".strip()

_DEFAULT_HEALTHBENCH_AXIS_FIELDS = {
    axis: "\n".join(lines) for axis, lines in BASE_AXIS_LINES.items()
}


def build_healthbench_self_batch_contrasts(
    versions_by_task_id: Dict[str, List[Dict[str, Any]]],
    *,
    min_axis_spread: float,
) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, Dict[str, Any]]]:
    """Build per-axis anchor/contrast packets from recent same-task versions."""
    contrasts: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    support: Dict[str, Dict[str, Any]] = defaultdict(
        lambda: {"task_ids": [], "version_counts": {}, "spreads": {}}
    )
    for task_id, raw_versions in versions_by_task_id.items():
        versions = [item for item in raw_versions if isinstance(item, dict)]
        for axis in HEALTHBENCH_AXES:
            scored: List[Tuple[float, int, Dict[str, Any]]] = []
            for index, version in enumerate(versions):
                axis_scores = version.get("axis_scores") or {}
                score = axis_scores.get(axis) if isinstance(axis_scores, dict) else None
                if score is None:
                    continue
                try:
                    scored.append((float(score), index, version))
                except (TypeError, ValueError):
                    continue
            if len(scored) < 2:
                continue
            anchor_score, anchor_index, anchor = max(
                scored, key=lambda item: (item[0], item[1])
            )
            spread = anchor_score - min(item[0] for item in scored)
            if spread < float(min_axis_spread):
                continue
            lower = [
                {
                    "response": str(item[2].get("response") or "")[:8000],
                    "axis_score": item[0],
                    "score_delta_from_anchor": anchor_score - item[0],
                    "epoch": item[2].get("epoch"),
                }
                for item in scored
                if item[1] != anchor_index and item[0] < anchor_score
            ]
            if not lower:
                continue
            contrasts[axis].append({
                "task_id": str(task_id),
                "evidence_id": (
                    f"{task_id}:{axis}:{anchor.get('epoch')}:"
                    + ",".join(
                        str(item[2].get("epoch"))
                        for item in scored
                        if item[1] != anchor_index and item[0] < anchor_score
                    )
                ),
                "confidence_tier": (
                    "SUPPORTED"
                    if anchor_score >= 0.5
                    and float(anchor.get("clipped_score", 0.0)) >= 0.5
                    else ("OBSERVED" if anchor_score >= 0.5 else "UNCERTAIN")
                ),
                "query": str(anchor.get("query") or "")[:4000],
                "anchor": {
                    "response": str(anchor.get("response") or "")[:8000],
                    "axis_score": anchor_score,
                    "clipped_score": float(anchor.get("clipped_score", 0.0)),
                    "epoch": anchor.get("epoch"),
                },
                "contrasts": lower,
            })
            support[axis]["task_ids"].append(str(task_id))
            support[axis]["version_counts"][str(task_id)] = len(scored)
            support[axis]["spreads"][str(task_id)] = spread
    return dict(contrasts), dict(support)


def build_healthbench_group_advantage_credits(
    versions_by_task_id: Dict[str, List[Dict[str, Any]]],
    *,
    marginal_spread: float,
    moderate_spread: float,
    strong_spread: float,
) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, Dict[str, Any]]]:
    """Build private per-axis epoch groups with continuous relative advantage."""
    groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    support: Dict[str, Dict[str, Any]] = defaultdict(
        lambda: {"task_ids": [], "neutral_task_ids": [], "version_counts": {}, "spreads": {}, "strengths": {}}
    )
    for task_id, raw_versions in versions_by_task_id.items():
        versions = [item for item in raw_versions if isinstance(item, dict)]
        for axis in HEALTHBENCH_AXES:
            scored: List[Tuple[float, Dict[str, Any]]] = []
            for version in versions:
                axis_scores = version.get("axis_scores") or {}
                value = axis_scores.get(axis) if isinstance(axis_scores, dict) else None
                if value is None:
                    continue
                try:
                    scored.append((float(value), version))
                except (TypeError, ValueError):
                    continue
            if len(scored) < 2:
                continue
            values = [value for value, _ in scored]
            spread = max(values) - min(values)
            if spread == 0.0:
                support[axis]["neutral_task_ids"].append(str(task_id))
                support[axis]["version_counts"][str(task_id)] = len(scored)
                support[axis]["spreads"][str(task_id)] = spread
                continue
            mean = sum(values) / len(values)
            if spread >= float(strong_spread):
                strength = "strong"
            elif spread >= float(moderate_spread):
                strength = "moderate"
            else:
                strength = "marginal"
            rollouts = []
            for score, version in scored:
                rollouts.append({
                    "response": str(version.get("response") or "")[:8000],
                    "q_text": str(version.get("q_text") or "")[:6000],
                    "overall_reward": float(version.get("clipped_score", 0.0)),
                    "axis_reward": score,
                    "relative_advantage": score - mean,
                })
            groups[axis].append({
                "task_id": str(task_id),
                "query": str(scored[-1][1].get("query") or "")[:4000],
                "strength": strength,
                "spread": spread,
                "neutral_group": False,
                "rollouts": rollouts,
            })
            support[axis]["task_ids"].append(str(task_id))
            support[axis]["version_counts"][str(task_id)] = len(scored)
            support[axis]["spreads"][str(task_id)] = spread
            support[axis]["strengths"][str(task_id)] = strength
    return dict(groups), dict(support)


def _bounded_axis_field(value: str, max_chars: int) -> str:
    """Deduplicate complete rules; a non-positive cap disables truncation."""
    filtered: List[str] = []
    seen_when: set[str] = set()
    skip_duplicate_then = False
    for line in str(value).strip().splitlines():
        stripped = line.strip()
        if re.match(r"(?i)^SUPPORT\s*:", stripped):
            continue
        when_match = re.match(r"(?i)^WHEN\s*:\s*(.*)$", stripped)
        if when_match:
            key = re.sub(r"[^a-z0-9]+", " ", when_match.group(1).lower()).strip()
            if key and key in seen_when:
                skip_duplicate_then = True
                continue
            if key:
                seen_when.add(key)
            skip_duplicate_then = False
        elif skip_duplicate_then and re.match(r"(?i)^THEN\s*:", stripped):
            skip_duplicate_then = False
            continue
        filtered.append(line)
    text = "\n".join(filtered).strip()
    if max_chars <= 0:
        return text
    if len(text) <= max_chars:
        return text
    sections = _parse_confidence_axis_field(text)
    if sections is None:
        return text[:max_chars].rstrip()
    rendered: List[str] = []
    for heading in ("BASE", "SUPPORTED", "OBSERVED", "UNCERTAIN"):
        content = sections[heading].strip()
        block = f"{heading}:\n{content}" if content else f"{heading}:"
        candidate = "\n\n".join((*rendered, block)) if rendered else block
        if len(candidate) <= max_chars:
            rendered.append(block)
            continue
        if heading == "BASE":
            rendered.append(f"BASE:\n{content[:max(0, max_chars - 6)].rstrip()}")
            break
        # Preserve complete WHEN/THEN pairs. Lower-confidence sections are
        # evicted first because headings are processed by confidence order.
        pair_lines: List[str] = []
        lines = content.splitlines()
        for index in range(0, len(lines), 2):
            pair = "\n".join(lines[index:index + 2]).strip()
            if not pair:
                continue
            next_block = f"{heading}:\n" + "\n".join((*pair_lines, pair))
            next_text = "\n\n".join((*rendered, next_block))
            if len(next_text) > max_chars:
                break
            pair_lines.append(pair)
        rendered.append(
            f"{heading}:\n" + "\n".join(pair_lines)
            if pair_lines else f"{heading}:"
        )
        break
    return "\n\n".join(rendered).strip()


_CONFIDENCE_HEADINGS = ("BASE", "SUPPORTED", "OBSERVED", "UNCERTAIN")

# These are fields in the private supervision protocol. Actor-visible text may
# discuss domain scoring concepts, but it must not serialize these fields.
_PRIVATE_SUPERVISION_FIELDS = (
    "axis_score",
    "axis_reward",
    "overall_reward",
    "clipped_score",
    "raw_score",
    "relative_advantage",
    "score_delta_from_anchor",
    "task_id",
    "task_support",
    "epoch",
    "provenance",
)
_PRIVATE_SCALAR_LABEL_RE = re.compile(
    r"(?im)^\s*(?:\d+\s*[.)]\s*)?(?:\[BASE\]\s*)?"
    r"['\"]?(?:score|reward)['\"]?\s*[:=]"
)
_PRIVATE_FORWARD_RE = re.compile(
    r"(?:^|[\s,{])['\"]?(?:"
    + "|".join(re.escape(field) for field in _PRIVATE_SUPERVISION_FIELDS)
    + r")[\"']?\s*(?:[:=]|[<>]=?|$)|^\s*support\s*:",
    flags=re.IGNORECASE | re.MULTILINE,
)


def _parse_confidence_axis_field(value: str) -> Optional[Dict[str, str]]:
    text = str(value).strip()
    matches = list(re.finditer(
        r"(?im)^(BASE|SUPPORTED|OBSERVED|UNCERTAIN):\s*$", text
    ))
    if not matches:
        return None
    sections = {heading: "" for heading in _CONFIDENCE_HEADINGS}
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        sections[match.group(1).upper()] = text[match.end():end].strip()
    return sections


def _forward_axis_field(value: str) -> str:
    sections = _parse_confidence_axis_field(value)
    if sections is None:
        return str(value).strip()
    parts = [sections["BASE"].strip(), sections["SUPPORTED"].strip()]
    rendered = "\n".join(part for part in parts if part).strip()
    # Forward criterion text must not expose private reward/provenance fields.
    lines = rendered.splitlines()
    safe: List[str] = []
    index = 0
    while index < len(lines):
        line = lines[index]
        # Rules are atomic in the actor view. Dropping a private THEN while
        # retaining its WHEN would turn a scrub into malformed guidance.
        if re.match(r"(?i)^WHEN\s*:", line):
            pair = lines[index:index + 2]
            if (
                len(pair) == 2
                and re.match(r"(?i)^THEN\s*:", pair[1])
                and not any(_PRIVATE_FORWARD_RE.search(part) for part in pair)
            ):
                safe.extend(pair)
            index += 2
            continue
        if not _PRIVATE_FORWARD_RE.search(line):
            safe.append(line)
        index += 1
    return "\n".join(safe).strip()


def _merge_axis_field(current: str, candidate: str, max_chars: int) -> str:
    """Apply a complete direct patch while preserving the shared BASE."""
    current_sections = _parse_confidence_axis_field(
        _ensure_confidence_axis_field(current)
    ) or {}
    candidate_sections = _parse_confidence_axis_field(
        _ensure_confidence_axis_field(candidate)
    ) or {}
    merged = []
    for heading in _CONFIDENCE_HEADINGS:
        if heading == "BASE":
            value = current_sections.get(heading, "")
        else:
            value = candidate_sections.get(heading, "").strip()
        merged.append(f"{heading}:\n{value}".rstrip())
    replacement = "\n\n".join(merged).strip()
    if max_chars <= 0:
        return replacement
    if len(replacement) > int(max_chars):
        return replacement
    return _bounded_axis_field(replacement, max_chars)


def _contains_private_forward_text(value: str) -> bool:
    sections = _parse_confidence_axis_field(value)
    visible = "\n".join((
        (sections or {}).get("BASE", ""),
        (sections or {}).get("SUPPORTED", ""),
    )) if sections is not None else str(value)
    return bool(
        _PRIVATE_FORWARD_RE.search(visible)
        or _PRIVATE_SCALAR_LABEL_RE.search(visible)
    )


def _enforce_confidence_tiers(value: str, allowed_tiers: set[str]) -> Optional[str]:
    sections = _parse_confidence_axis_field(value)
    if sections is None:
        return None
    if "SUPPORTED" not in allowed_tiers and sections["SUPPORTED"].strip():
        target = "OBSERVED" if "OBSERVED" in allowed_tiers else "UNCERTAIN"
        sections[target] = "\n".join(filter(None, (
            sections[target].strip(), sections["SUPPORTED"].strip()
        )))
        sections["SUPPORTED"] = ""
    if allowed_tiers == {"UNCERTAIN"} and sections["OBSERVED"].strip():
        sections["UNCERTAIN"] = "\n".join(filter(None, (
            sections["UNCERTAIN"].strip(), sections["OBSERVED"].strip()
        )))
        sections["OBSERVED"] = ""
    return "\n\n".join(
        f"{heading}:\n{sections[heading].strip()}".rstrip()
        for heading in _CONFIDENCE_HEADINGS
    )


def _ensure_confidence_axis_field(value: str) -> str:
    """Migrate a plain axis definition into the confidence-layered contract."""
    text = str(value).strip()
    if _parse_confidence_axis_field(text) is not None:
        return text
    return (
        f"BASE:\n{text}\n\n"
        "SUPPORTED:\n\n"
        "OBSERVED:\n\n"
        "UNCERTAIN:"
    )


def _heading_pattern(heading: str) -> str:
    return rf"(?im)^[ \t]*(?:\*\*)?{re.escape(heading)}:(?:\*\*)?[ \t]*"


def validate_trajectory_q_text(text: str) -> None:
    """Raise ValueError when a trajectory Q packet violates its hard schema."""
    packet = str(text).strip()
    missing = [
        heading
        for heading in _Q_TEXT_HEADINGS
        if re.search(_heading_pattern(heading), packet) is None
    ]
    if missing:
        raise ValueError(f"Q_TEXT is missing required headings: {', '.join(missing)}")

    summary_match = re.search(
        _heading_pattern("TRAJECTORY_SUMMARY")
        + r"(.*?)"
        + r"(?=^\s*(?:\*\*)?OUTCOME:(?:\*\*)?)",
        packet,
        flags=re.IGNORECASE | re.MULTILINE | re.DOTALL,
    )
    summary = summary_match.group(1).strip() if summary_match else ""
    if not summary:
        raise ValueError("TRAJECTORY_SUMMARY must be non-empty")
    normalized_summary = re.sub(r"\s+", " ", summary).strip()
    sentences = [
        item.strip()
        for item in re.split(r"(?<=[.!?。！？])(?:\s+|(?=\S))", normalized_summary)
        if re.search(r"[A-Za-z0-9\u4e00-\u9fff]", item)
    ]
    if len(sentences) > 2:
        raise ValueError("TRAJECTORY_SUMMARY must contain no more than two sentences")

    outcome_match = re.search(
        _heading_pattern("OUTCOME")
        + r"\s*(?:[-*]\s*)?(SUCCESS|FAILURE|UNCERTAIN)\b",
        packet,
        flags=re.IGNORECASE | re.MULTILINE,
    )
    if outcome_match is None:
        raise ValueError("OUTCOME must be SUCCESS, FAILURE, or UNCERTAIN")

    for index, heading in enumerate(_Q_TEXT_SECTION_ORDER[2:], start=2):
        next_heading = (
            _Q_TEXT_SECTION_ORDER[index + 1]
            if index + 1 < len(_Q_TEXT_SECTION_ORDER)
            else None
        )
        end_pattern = (
            rf"(?=^\s*(?:\*\*)?{re.escape(next_heading)}:(?:\*\*)?)"
            if next_heading
            else r"\Z"
        )
        match = re.search(
            _heading_pattern(heading) + r"(.*?)" + end_pattern,
            packet,
            flags=re.IGNORECASE | re.MULTILINE | re.DOTALL,
        )
        if match is None or not match.group(1).strip().lstrip("- "):
            raise ValueError(f"{heading} must be non-empty")

    applicability = re.search(
        _heading_pattern("APPLICABILITY") + r"(.*)\Z",
        packet,
        flags=re.IGNORECASE | re.MULTILINE | re.DOTALL,
    )
    applicability_text = applicability.group(1) if applicability else ""
    for field in ("USE_WHEN", "AVOID_WHEN"):
        match = re.search(
            _heading_pattern(field) + r"(.+?)(?=^\s*(?:\*\*)?(?:USE_WHEN|AVOID_WHEN):|\Z)",
            applicability_text,
            flags=re.IGNORECASE | re.MULTILINE | re.DOTALL,
        )
        if match is None or not match.group(1).strip().lstrip("- "):
            raise ValueError(f"{field} must be non-empty")


def validate_healthbench_q_text(text: str) -> None:
    """Validate the reward-blind HealthBench retrieval/reflection contract."""
    packet = str(text).strip()
    missing = [
        heading
        for heading in _HEALTHBENCH_Q_HEADINGS
        if re.search(_heading_pattern(heading), packet) is None
    ]
    if missing:
        raise ValueError(
            "HealthBench Q_TEXT is missing required headings: " + ", ".join(missing)
        )
    sections: Dict[str, str] = {}
    for index, heading in enumerate(_HEALTHBENCH_Q_HEADINGS[1:], start=1):
        next_heading = (
            _HEALTHBENCH_Q_HEADINGS[index + 1]
            if index + 1 < len(_HEALTHBENCH_Q_HEADINGS)
            else None
        )
        end = (
            rf"(?=^\s*(?:\*\*)?{re.escape(next_heading)}:(?:\*\*)?)"
            if next_heading
            else r"\Z"
        )
        match = re.search(
            _heading_pattern(heading) + r"(.*?)" + end,
            packet,
            flags=re.IGNORECASE | re.MULTILINE | re.DOTALL,
        )
        value = match.group(1).strip() if match else ""
        if not value:
            raise ValueError(f"{heading} must be non-empty")
        sections[heading] = value

    practice_axes = re.findall(
        r"(?im)^\s*\[(accuracy|completeness|communication_quality|"
        r"context_awareness|instruction_following)\]\s*$",
        sections["PRACTICE"],
    )
    if not practice_axes:
        raise ValueError("PRACTICE must contain at least one evidence-backed axis")
    for axis in practice_axes:
        axis_match = re.search(
            rf"(?ims)^\s*\[{re.escape(axis)}\]\s*$(.*?)(?=^\s*\[|\Z)",
            sections["PRACTICE"],
        )
        axis_text = axis_match.group(1) if axis_match else ""
        if not re.search(r"(?im)^\s*-\s*EVIDENCE:\s*\S+", axis_text):
            raise ValueError(f"PRACTICE [{axis}] must include non-empty EVIDENCE")
        if not re.search(r"(?im)^\s*-\s*ACTION:\s*\S+", axis_text):
            raise ValueError(f"PRACTICE [{axis}] must include non-empty ACTION")
    transfer_rules = re.findall(
        r"(?im)^\s*-\s*IF\s+.+?\s+THEN\s+.+$", sections["TRANSFER"]
    )
    if not transfer_rules:
        raise ValueError("TRANSFER must contain at least one IF ... THEN rule")


def validate_healthbench_axis_criterion(text: str) -> None:
    """Validate the five-field regional criterion the critic reads.

    An axis may render empty: it holds no rule yet, or every rule it held was
    learned and later dropped. Only a criterion with no rule on any axis is
    rejected, since that carries no regional information at all.
    """
    criterion = str(text).strip()
    if re.search(_heading_pattern("REGIONAL_CRITERION"), criterion) is None:
        raise ValueError("axis criterion is missing REGIONAL_CRITERION heading")
    populated = 0
    for axis in HEALTHBENCH_AXES:
        match = re.search(
            rf"(?ims)^\s*\[{re.escape(axis)}\]\s*$(.*?)(?=^\s*\[|^\s*AXIS_METADATA:|\Z)",
            criterion,
        )
        if match is None:
            raise ValueError(f"axis criterion is missing the [{axis}] field")
        if match.group(1).strip():
            populated += 1
    if not populated:
        raise ValueError("axis criterion has no rule on any axis")


def _extract_axis_fields(initial_dimensions: str) -> Dict[str, str]:
    """Accept a five-axis config template but always provide safe defaults."""
    source = str(initial_dimensions)
    fields: Dict[str, str] = {}
    for axis in HEALTHBENCH_AXES:
        match = re.search(
            rf"(?ims)^\s*\[{re.escape(axis)}\]\s*$(.*?)(?=^\s*\[|^\s*AXIS_METADATA:|\Z)",
            source,
        )
        value = match.group(1).strip() if match else ""
        fields[axis] = value or _DEFAULT_HEALTHBENCH_AXIS_FIELDS[axis]
    return fields


def cap_trajectory_summary(text: str, *, max_sentences: int = 2) -> str:
    """Cap only TRAJECTORY_SUMMARY while preserving every other Q_TEXT field."""
    packet = str(text)
    match = re.search(
        _heading_pattern("TRAJECTORY_SUMMARY")
        + r"(.*?)"
        + r"(?=^[ \t]*(?:\*\*)?(?:OUTCOME|VALUE_JUDGMENT):(?:\*\*)?)",
        packet,
        flags=re.IGNORECASE | re.MULTILINE | re.DOTALL,
    )
    if match is None:
        return packet
    summary = re.sub(r"\s+", " ", match.group(1)).strip()
    boundaries = list(re.finditer(r"[.!?。！？](?:\s+|(?=\S)|$)", summary))
    if len(boundaries) <= int(max_sentences):
        return packet
    capped = summary[: boundaries[int(max_sentences) - 1].end()].strip()
    return packet[: match.start(1)] + "\n" + capped + "\n" + packet[match.end(1) :]


def validate_trajectory_criterion(text: str) -> None:
    criterion = str(text).strip()
    missing = [
        heading
        for heading in _TRAJECTORY_CRITERION_HEADINGS
        if re.search(_heading_pattern(heading), criterion) is None
    ]
    if missing:
        raise ValueError(
            f"criterion is missing required headings: {', '.join(missing)}"
        )


def parse_json_object(text: str) -> Dict[str, Any]:
    cleaned = str(text).strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        value = json.loads(cleaned)
    except json.JSONDecodeError:
        decoder = json.JSONDecoder()
        candidates: List[Dict[str, Any]] = []
        for index, character in enumerate(cleaned):
            if character != "{":
                continue
            try:
                candidate, _ = decoder.raw_decode(cleaned[index:])
            except json.JSONDecodeError:
                continue
            if isinstance(candidate, dict):
                candidates.append(candidate)
        if not candidates:
            raise ValueError(f"Expected JSON object, got: {cleaned[:240]!r}")
        value = candidates[-1]
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object")
    return value


_MIN_CONSISTENT_UPDATE_SIGNALS = 2


def validate_trajectory_gradient(
    payload: Dict[str, Any],
    *,
    expected_signal_count: Optional[int] = None,
    min_consistent_signals: int = _MIN_CONSISTENT_UPDATE_SIGNALS,
) -> None:
    required = {
        "error_direction",
        "evidence",
        "dominant_update",
        "preserve",
        "modify",
        "delete",
        "counterexample",
        "confidence",
    }
    missing = sorted(required - set(payload))
    if missing:
        raise ValueError(
            f"trajectory gradient is missing required fields: {', '.join(missing)}"
        )
    if not isinstance(payload["evidence"], dict):
        raise ValueError("trajectory gradient evidence must be an object")
    evidence = payload["evidence"]
    evidence_fields = {
        "signal_count",
        "update_candidate_count",
        "consistent_update_count",
        "calibrated_count",
        "summary",
    }
    missing_evidence = sorted(evidence_fields - set(evidence))
    if missing_evidence:
        raise ValueError(
            "trajectory gradient evidence is missing required fields: "
            + ", ".join(missing_evidence)
        )
    counts: Dict[str, int] = {}
    for field in (
        "signal_count",
        "update_candidate_count",
        "consistent_update_count",
        "calibrated_count",
    ):
        value = evidence[field]
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"trajectory gradient evidence {field} must be an integer")
        if value < 0:
            raise ValueError(f"trajectory gradient evidence {field} must be non-negative")
        counts[field] = value
    signal_count = counts["signal_count"]
    if expected_signal_count is not None and signal_count != expected_signal_count:
        raise ValueError(
            "trajectory gradient evidence signal_count must equal the supplied "
            f"signal count ({expected_signal_count})"
        )
    if counts["update_candidate_count"] > signal_count:
        raise ValueError("update_candidate_count cannot exceed signal_count")
    if counts["consistent_update_count"] > counts["update_candidate_count"]:
        raise ValueError(
            "consistent_update_count cannot exceed update_candidate_count"
        )
    if counts["calibrated_count"] > signal_count:
        raise ValueError("calibrated_count cannot exceed signal_count")
    if counts["update_candidate_count"] + counts["calibrated_count"] > signal_count:
        raise ValueError(
            "update_candidate_count plus calibrated_count cannot exceed signal_count"
        )
    if not isinstance(evidence["summary"], str):
        raise ValueError("trajectory gradient evidence summary must be a string")
    for field in ("preserve", "modify", "delete"):
        if not isinstance(payload[field], list):
            raise ValueError(f"trajectory gradient {field} must be a list")
    dominant_update = payload["dominant_update"]
    if dominant_update is not None:
        if not isinstance(dominant_update, dict):
            raise ValueError("trajectory gradient dominant_update must be null or an object")
        missing_dominant = sorted(
            {"direction", "target_rule", "summary"} - set(dominant_update)
        )
        if missing_dominant:
            raise ValueError(
                "trajectory gradient dominant_update is missing required fields: "
                + ", ".join(missing_dominant)
            )
        if any(
            not isinstance(dominant_update[field], str)
            for field in ("direction", "target_rule", "summary")
        ):
            raise ValueError(
                "trajectory gradient dominant_update fields must be strings"
            )
    if counts["consistent_update_count"] < int(min_consistent_signals):
        if payload["modify"] or payload["delete"]:
            raise ValueError(
                "modify and delete must be empty when fewer than two signals "
                "support the same update"
            )


def trajectory_gradient_requires_update(
    payload: Dict[str, Any],
    *,
    min_consistent_signals: int = _MIN_CONSISTENT_UPDATE_SIGNALS,
) -> bool:
    evidence = payload["evidence"]
    return (
        int(evidence["consistent_update_count"])
        >= int(min_consistent_signals)
        and bool(payload["modify"] or payload["delete"])
    )


def bounded_float(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = 0.0
    return min(1.0, max(0.0, number))


def relaxed_number(text: str, field: str) -> Optional[float]:
    match = re.search(
        rf'["\']{re.escape(field)}["\']\s*:\s*(-?\d+(?:\.\d+)?)',
        str(text),
        flags=re.IGNORECASE,
    )
    if not match:
        return None
    return bounded_float(match.group(1))


def relaxed_text(text: str, field: str) -> str:
    source = str(text)
    match = re.search(
        rf'["\']{re.escape(field)}["\']\s*:\s*["\']',
        source,
        flags=re.IGNORECASE,
    )
    if not match:
        return ""
    value = source[match.end():].strip()
    value = re.sub(r'["\']\s*[,}]\s*$', "", value, flags=re.DOTALL)
    return value.replace("\\n", "\n").replace("\\\"", '"').strip()


@dataclass
class ValueSignal:
    task_id: Any
    task: str
    state: str
    action: str
    observation: str
    trajectory: str
    reward: float
    terminal_reward: float
    estimate: float
    advantage: float
    interpretation: str
    step_index: int = 0
    total_steps: int = 1

    def to_dict(self) -> Dict[str, Any]:
        payload = {
            "task_id": self.task_id,
            "task": self.task,
            "state": self.state,
            "action": self.action,
            "observation": self.observation,
            "trajectory": self.trajectory,
            "discounted_return": self.reward,
            "terminal_reward": self.terminal_reward,
            "value_estimate": self.estimate,
            "advantage": self.advantage,
            "interpretation": self.interpretation,
            "step_index": self.step_index,
            "total_steps": self.total_steps,
        }


@dataclass
class TextualValueSignal:
    task_id: Any
    task: str
    state: str
    action: str
    trajectory: str
    terminal_reward: float
    textual_value: str
    step_index: int = 0
    total_steps: int = 1
    td_feedback: str = ""
    value_node: Optional[Variable] = None
    td_error_node: Optional[Variable] = None
    outcome_feedback: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task_id": self.task_id,
            "task": self.task,
            "state": self.state,
            "action": self.action,
            "trajectory": self.trajectory,
            "textual_value": self.textual_value,
            "q_text": self.textual_value,
            "textual_td_feedback": self.td_feedback,
            "terminal_reward": self.terminal_reward,
            "step_index": self.step_index,
            "total_steps": self.total_steps,
            "outcome_feedback": self.outcome_feedback,
        }

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "TextualValueSignal":
        textual_value = str(
            payload.get("textual_value") or payload.get("q_text") or ""
        )
        td_feedback = str(payload.get("textual_td_feedback") or "")
        return cls(
            task_id=payload.get("task_id"),
            task=str(payload.get("task") or ""),
            state=str(payload.get("state") or ""),
            action=str(payload.get("action") or ""),
            trajectory=str(payload.get("trajectory") or ""),
            terminal_reward=float(payload.get("terminal_reward", 0.0)),
            textual_value=textual_value,
            step_index=int(payload.get("step_index", 0)),
            total_steps=int(payload.get("total_steps", 1)),
            td_feedback=td_feedback,
            value_node=Variable(
                textual_value,
                requires_grad=False,
                role_description="restored textual Q for one complete trajectory",
            ),
            td_error_node=(
                Variable(
                    td_feedback,
                    requires_grad=False,
                    role_description="restored textual TD error",
                )
                if td_feedback
                else None
            ),
            outcome_feedback=payload.get("outcome_feedback"),
        )


class RegionalTextGradCritic:
    def __init__(
        self,
        *,
        region_id: int,
        initial_dimensions: str,
        llm_provider: BaseLLM,
        engine: ProviderTextGradEngine,
        gradient_memory: int = 2,
        disable_thinking: bool = False,
        trajectory_q_mode: bool = False,
        textual_update_mode: str = "textgrad_chain",
        textual_feedback_mode: str = "scalar_outcome",
        healthbench_axis_isolated_criterion: bool = False,
        healthbench_positive_learning_only: bool = False,
        healthbench_self_batch_enabled: bool = False,
        healthbench_all_sample_contrast_learning: bool = False,
        healthbench_self_batch_min_axis_spread: float = 1e-6,
        healthbench_group_advantage_td: bool = False,
        healthbench_unified_textgrad_update: bool = False,
        automationbench_unified_textgrad_update: bool = False,
        healthbench_group_advantage_direct_patch: bool = False,
        healthbench_group_advantage_marginal_spread: float = 0.05,
        healthbench_group_advantage_moderate_spread: float = 0.15,
        healthbench_group_advantage_strong_spread: float = 0.4,
        healthbench_axis_max_field_chars: int = 0,
        healthbench_axis_compaction_max_attempts: int = 3,
        healthbench_axis_line_budget: int = 12,
        healthbench_axis_max_deletions: int = 2,
        healthbench_axis_protect_base: bool = True,
        audit_logger: Optional[VPIAuditLogger] = None,
    ) -> None:
        self.region_id = int(region_id)
        self.llm_provider = llm_provider
        self.engine = engine
        self.disable_thinking = disable_thinking
        self.trajectory_q_mode = bool(trajectory_q_mode)
        self.textual_update_mode = str(textual_update_mode).lower()
        self.textual_feedback_mode = str(textual_feedback_mode).lower()
        self.healthbench_axis_isolated_criterion = bool(
            healthbench_axis_isolated_criterion
        )
        self.healthbench_positive_learning_only = bool(
            healthbench_positive_learning_only
        )
        self.healthbench_self_batch_enabled = bool(healthbench_self_batch_enabled)
        self.healthbench_all_sample_contrast_learning = bool(
            healthbench_all_sample_contrast_learning
        )
        self.healthbench_self_batch_min_axis_spread = float(
            healthbench_self_batch_min_axis_spread
        )
        self.healthbench_group_advantage_td = bool(healthbench_group_advantage_td)
        self.healthbench_unified_textgrad_update = bool(
            healthbench_unified_textgrad_update
        )
        self.automationbench_unified_textgrad_update = bool(
            automationbench_unified_textgrad_update
        )
        if healthbench_group_advantage_direct_patch:
            logger.warning(
                "healthbench_group_advantage_direct_patch is deprecated and "
                "ignored; Group TD always applies axis_credit through TextGrad TGD"
            )
        # Group and Single TD must share the same TextGrad update backend. Keep
        # accepting the legacy config field so old YAML remains loadable, but
        # never let it bypass the axis-patch optimizer.
        self.healthbench_group_advantage_direct_patch = False
        self.healthbench_group_advantage_marginal_spread = float(
            healthbench_group_advantage_marginal_spread
        )
        self.healthbench_group_advantage_moderate_spread = float(
            healthbench_group_advantage_moderate_spread
        )
        self.healthbench_group_advantage_strong_spread = float(
            healthbench_group_advantage_strong_spread
        )
        self.healthbench_axis_max_field_chars = int(healthbench_axis_max_field_chars)
        self.healthbench_axis_compaction_max_attempts = max(
            1, int(healthbench_axis_compaction_max_attempts)
        )
        self.healthbench_axis_line_budget = int(healthbench_axis_line_budget)
        self.healthbench_axis_max_deletions = int(healthbench_axis_max_deletions)
        self.healthbench_axis_protect_base = bool(healthbench_axis_protect_base)
        self.last_group_update_status = "idle"
        self.last_group_update_reason = "idle"
        self.last_unified_update: Dict[str, Any] = {
            "status": "idle",
            "reason": "idle",
        }
        rubric_feedback_modes = {
            "healthbench_rubric",
            "healthbench_axis",
            "gdpval_rubric",
            "automationbench_public",
        }
        if self.textual_feedback_mode not in {"scalar_outcome", *rubric_feedback_modes}:
            raise ValueError(
                "textual_feedback_mode must be scalar_outcome, healthbench_rubric, "
                "healthbench_axis, gdpval_rubric, or automationbench_public"
            )
        if (
            self.textual_feedback_mode in rubric_feedback_modes
            and self.textual_update_mode != "direct_td_batch"
        ):
            raise ValueError(
                "rubric feedback requires direct_td_batch updates"
            )
        if self.textual_update_mode not in {"textgrad_chain", "direct_td_batch"}:
            raise ValueError(
                "textual_critic_update_mode must be textgrad_chain or direct_td_batch"
            )
        if self.healthbench_unified_textgrad_update and not (
            self.healthbench_axis_isolated_criterion
            and self.textual_feedback_mode == "healthbench_axis"
            and self.trajectory_q_mode
        ):
            raise ValueError(
                "healthbench_unified_textgrad_update requires trajectory-Q, "
                "healthbench_axis feedback, and axis-isolated criterion"
            )
        if self.automationbench_unified_textgrad_update and not (
            self.textual_feedback_mode == "automationbench_public"
            and self.trajectory_q_mode
            and not self.healthbench_axis_isolated_criterion
        ):
            raise ValueError(
                "automationbench_unified_textgrad_update requires trajectory-Q, "
                "automationbench_public feedback, and a generic criterion"
            )
        self.audit_logger = audit_logger
        if self.healthbench_axis_isolated_criterion and self.textual_feedback_mode != "healthbench_axis":
            raise ValueError(
                "healthbench_axis_isolated_criterion requires healthbench_axis feedback"
            )
        self.axis_variables: Dict[str, Variable] = {}
        self.axis_metadata: Dict[str, Dict[str, Any]] = {}
        self.axis_patch_variable: Optional[Variable] = None
        self.axis_patch_optimizer: Optional[TGD] = None
        self.criterion = Variable(
            initial_dimensions,
            requires_grad=True,
            role_description=(
                "persistent shared regional trajectory-value criterion"
                if self.automationbench_unified_textgrad_update
                else "value function evaluation criterion"
            ),
        )
        if self.healthbench_axis_isolated_criterion:
            # Unified Line-Q has one code-owned BASE. Ignore legacy YAML prose so
            # duplicated config templates cannot silently override that floor.
            extracted_fields = (
                dict(_DEFAULT_HEALTHBENCH_AXIS_FIELDS)
                if self.healthbench_unified_textgrad_update
                else _extract_axis_fields(initial_dimensions)
            )
            self.base_lines = {
                axis: tuple(parse_axis_lines(_DEFAULT_HEALTHBENCH_AXIS_FIELDS[axis]))
                for axis in HEALTHBENCH_AXES
            }
            self.axis_variables = {
                axis: Variable(
                    (
                        _ensure_confidence_axis_field(field)
                        if self.healthbench_group_advantage_td
                        and not self.healthbench_unified_textgrad_update
                        else field
                    ),
                    requires_grad=True,
                    role_description=f"regional {axis} criterion field",
                )
                for axis, field in extracted_fields.items()
            }
            self.axis_metadata = {
                axis: {
                    "update_count": 0,
                    "last_updated_epoch": None,
                    "update_events": [],
                }
                for axis in HEALTHBENCH_AXES
            }
            # This short-lived patch variable keeps one optimizer call per
            # region batch. Only target-axis replacements are read back and
            # applied to the persistent per-axis Variables below.
            self.axis_patch_variable = Variable(
                "{}",
                requires_grad=True,
                role_description=AXIS_PATCH_ROLE,
            )
            self.axis_patch_optimizer = TGD(
                parameters=[self.axis_patch_variable],
                engine=engine,
                constraints=(build_axis_constraints(
                    budget=self.healthbench_axis_line_budget,
                ) if self.healthbench_unified_textgrad_update else [
                    "Return one JSON object only, with no prose or markdown fences.",
                    (
                        "Keys must be a subset of the five HealthBench axes. Omit an "
                        "axis or return null to preserve its current field exactly."
                        if self.healthbench_unified_textgrad_update
                        else "Only include the requested target axes."
                    ),
                    (
                        "For each changed axis, prefer an object with the four string "
                        "keys BASE, SUPPORTED, OBSERVED, and UNCERTAIN."
                        if self.healthbench_unified_textgrad_update
                        else "Each value must be a complete criterion field."
                    ),
                    *(
                        [
                            "Abstain unless the evidence supports a transferable rule "
                            "that changes how a future unseen response should be judged. "
                            "Do not reword, reorder, or restate an existing rule.",
                            "When all rollouts have the same reward on an axis, abstain "
                            "unless they share a concrete failure on that axis; for a "
                            "shared failure, add exactly one transferable rule.",
                        ]
                        if self.healthbench_unified_textgrad_update
                        else []
                    ),
                    *(
                        [
                            "The BASE section is immutable and must be copied exactly.",
                            "Use null for an axis when the evidence does not support a "
                            "specific transferable change; do not rewrite for style.",
                            "Never serialize structured supervision fields such as "
                            "reward, score, axis_score, relative_advantage, task_id, "
                            "epoch, or provenance into the criterion.",
                        ]
                        if self.healthbench_unified_textgrad_update
                        else [
                            "Do not include scores, hidden rubrics, benchmark answers, "
                            "or entities."
                        ]
                    ),
                ]),
                # Unified updates are task-local. Carrying prior gradients in this
                # shared per-region optimizer would leak evidence across task groups.
                gradient_memory=(0 if self.healthbench_unified_textgrad_update else gradient_memory),
            )
            self._sync_axis_criterion()
        self.optimizer = TGD(
            parameters=[self.criterion],
            engine=engine,
            constraints=[
                "Keep the criterion high-level and transferable.",
                "Do not include benchmark answers, option letters, or specific entities.",
                "Judge probability of eventual task success, not writing style.",
            ],
            gradient_memory=gradient_memory,
        )
        reward_input_constraint = (
            "Observed reward is supervision only; never write reward, evaluator "
            "labels, system outcomes, or any post-hoc verdict into the criterion "
            "as an input or decision rule, because the criterion must operate only "
            "on query and trajectory evidence available during forward evaluation."
        )
        if self.automationbench_unified_textgrad_update:
            # AutomationBench keeps its full algorithm and output contract in
            # AUTOMATIONBENCH_UNIFIED_EVIDENCE_CONTRACT. An empty constraint list
            # avoids restating those instructions in a second prompt block.
            trajectory_constraints = []
        else:
            trajectory_constraints = [
                "The only optimization variable is the current complete regional trajectory-value criterion.",
                "The criterion evaluates one complete trajectory from query and trajectory evidence only.",
                "The critic must not depend on terminal reward, ground truth, evaluator labels, or retrieved-memory provenance.",
                reward_input_constraint,
                "Keep Q textual; do not add numeric probabilities, Q values, feature weights, bonuses, or penalties.",
                (
                    "Return the complete criterion and preserve every required heading: "
                    + ", ".join(_TRAJECTORY_CRITERION_HEADINGS)
                    + ". Content under each heading may be freely rewritten."
                ),
                "Preserve rules not explicitly criticized and prefer replacement or deletion over appending sections.",
            ]
        self.textual_optimizer = TGD(
            parameters=[self.criterion],
            engine=engine,
            constraints=(
                trajectory_constraints
                if self.trajectory_q_mode
                else None
            ),
            gradient_memory=(
                0
                if self.automationbench_unified_textgrad_update
                else (gradient_memory if self.trajectory_q_mode else 0)
            ),
            **(
                {
                    "optimizer_system_prompt": (
                        AUTOMATIONBENCH_OPTIMIZER_SYSTEM_PROMPT
                    )
                }
                if self.automationbench_unified_textgrad_update
                else {}
            ),
        )
        self._textual_value_system = Variable(
            TEXTUAL_VALUE_SYSTEM,
            requires_grad=False,
            role_description="textual value-function system prompt",
        )
        self._textual_value_call = FormattedLLMCall(
            engine=engine,
            format_string=(
                "{criterion}\n\n"
                "**State**: {state}\n"
                "**Action**: {action}\n\n"
                "{output_contract}"
            ),
            fields={
                "criterion": None,
                "state": None,
                "action": None,
                "output_contract": None,
            },
            system_prompt=self._textual_value_system,
        )
        self._textual_td_system = Variable(
            TEXTUAL_TD_SYSTEM,
            requires_grad=False,
            role_description="TD error evaluation system prompt",
        )
        self._textual_td_call = FormattedLLMCall(
            engine=engine,
            format_string=(
                "**Current Value Estimate**: {current_value}\n\n"
                "**TD Target**: {td_target}\n\n"
                "Evaluate the temporal difference error. How accurate is the current "
                "value estimate compared to the TD target? Provide detailed feedback "
                "on whether the value is overestimated, underestimated, or accurate."
            ),
            fields={"current_value": None, "td_target": None},
            system_prompt=self._textual_td_system,
        )
        q_system = {
            "healthbench_rubric": HEALTHBENCH_Q_SYSTEM,
            "healthbench_axis": HEALTHBENCH_Q_SYSTEM,
            "gdpval_rubric": GDPVAL_Q_SYSTEM,
        }.get(self.textual_feedback_mode, TRAJECTORY_Q_SYSTEM)
        if (
            self.healthbench_positive_learning_only
            and self.textual_feedback_mode == "healthbench_axis"
        ):
            q_system = HEALTHBENCH_POSITIVE_Q_SYSTEM
        self._trajectory_q_system = Variable(
            q_system,
            requires_grad=False,
            role_description="trajectory Q critic system prompt",
        )
        self._trajectory_q_call = FormattedLLMCall(
            engine=engine,
            format_string=(
                "Regional trajectory-value criterion:\n{criterion}\n\n"
                "User query:\n{query}\n\n"
                "Completed trajectory (terminal reward and evaluator label are hidden):\n"
                "{trajectory}\n\n{output_contract}"
            ),
            fields={
                "criterion": None,
                "query": None,
                "trajectory": None,
                "output_contract": None,
            },
            system_prompt=self._trajectory_q_system,
        )
        self._trajectory_td_system = Variable(
            TRAJECTORY_TD_SYSTEM,
            requires_grad=False,
            role_description="trajectory textual TD system prompt",
        )
        self._trajectory_td_call = FormattedLLMCall(
            engine=engine,
            format_string=(
                "User query:\n{query}\n\n"
                "Completed trajectory:\n{trajectory}\n\n"
                "Trajectory critic Q_TEXT:\n{q_text}\n\n"
                "Observed terminal target:\n{td_target}\n\n"
                "{output_contract}"
            ),
            fields={
                "query": None,
                "trajectory": None,
                "q_text": None,
                "td_target": None,
                "output_contract": None,
            },
            system_prompt=self._trajectory_td_system,
        )
        self.version = 0
        self.update_history: List[str] = []

    def _render_axis_criterion(self) -> str:
        if not self.healthbench_unified_textgrad_update:
            lines = ["REGIONAL_CRITERION:", ""]
            for axis in HEALTHBENCH_AXES:
                lines.extend((
                    f"[{axis}]",
                    _forward_axis_field(str(self.axis_variables[axis].value)),
                    "",
                ))
            return "\n".join(lines).strip()
        axis_lines = {
            axis: parse_axis_lines(str(self.axis_variables[axis].value))
            for axis in HEALTHBENCH_AXES
        }
        rendered = render_forward_criterion(axis_lines)
        if _contains_private_forward_text(rendered):
            raise ValueError("private supervision text leaked into forward criterion")
        return rendered

    def _sync_axis_criterion(self) -> None:
        self.criterion.set_value(self._render_axis_criterion())

    def _generation_kwargs(self) -> Dict[str, Any]:
        if not self.disable_thinking:
            return {}
        return {"extra_body": {"chat_template_kwargs": {"enable_thinking": False}}}

    def _compact_healthbench_axis_field(
        self,
        *,
        axis: str,
        value: str,
        base: str,
    ) -> str:
        fixed = "\n\n".join((
            f"BASE:\n{base}".rstrip(),
            "SUPPORTED:",
            "OBSERVED:",
            "UNCERTAIN:",
        ))
        dynamic_budget = self.healthbench_axis_max_field_chars - len(fixed)
        if dynamic_budget <= 0:
            raise ValueError(f"BASE leaves no compaction budget for {axis}")
        source = value
        last_error = "compaction did not run"
        for attempt in range(1, self.healthbench_axis_compaction_max_attempts + 1):
            prompt = f"""Compact the learnable sections of this {axis} criterion.

BASE and heading overhead are reconstructed by code. The combined character
count of the three returned section values must be at most {dynamic_budget}.
Keep the most transferable distinct WHEN/THEN rules and merge semantic
paraphrases. Do not add facts or rules. Do not include evaluator scores, reward
values, relative advantages, task IDs, epochs, support counts, or provenance.
Preserve user-visible domain concepts and values when they are part of the
transferable rule. Do not include section headings inside section values.

Return exactly JSON:
{{"sections": {{"SUPPORTED": "...", "OBSERVED": "...", "UNCERTAIN": "..."}}}}

FIELD:
{source}

This is semantic compaction attempt {attempt} of
{self.healthbench_axis_compaction_max_attempts}. Previous validation result:
{last_error}"""
            response = self.llm_provider.generate(
                [
                    {
                        "role": "system",
                        "content": (
                            "You compact a confidence-layered medical criterion "
                            "without changing its meaning."
                        ),
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=0.0,
                **self._generation_kwargs(),
            )
            compacted = ""
            try:
                payload = parse_json_object(response)
                learned = payload.get("sections")
                if not isinstance(learned, dict):
                    raise ValueError("response has no sections object")
                sections = {"BASE": base}
                for heading in _CONFIDENCE_HEADINGS[1:]:
                    section_value = learned.get(heading, "")
                    if not isinstance(section_value, str):
                        raise ValueError(f"section {heading} is not text")
                    sections[heading] = section_value.strip()
                compacted = "\n\n".join(
                    f"{heading}:\n{sections[heading].strip()}".rstrip()
                    for heading in _CONFIDENCE_HEADINGS
                )
                if len(compacted) > self.healthbench_axis_max_field_chars:
                    last_error = (
                        f"output has {len(compacted)} characters and exceeds the "
                        f"limit by {len(compacted) - self.healthbench_axis_max_field_chars}"
                    )
                    source = compacted
                    continue
                if _contains_private_forward_text(compacted):
                    last_error = "output contains private supervision metadata"
                    source = compacted
                    continue
                return compacted
            except (TypeError, ValueError) as error:
                last_error = str(error)
                continue
        raise ValueError(
            f"Compacted {axis} field failed after "
            f"{self.healthbench_axis_compaction_max_attempts} semantic attempts: "
            f"{last_error}"
        )

    def estimate(
        self,
        state: str,
        *,
        audit_context: Optional[Dict[str, Any]] = None,
    ) -> Tuple[float, str]:
        base_prompt = value_prompt(state, self.criterion.value)
        last_response = ""
        for attempt in range(2):
            user_prompt = base_prompt + (
                "\nYour previous JSON was invalid. Escape every quote inside JSON "
                "strings, especially quotes in shell commands. Return one compact JSON object."
                if attempt else ""
            )
            try:
                response = self.llm_provider.generate(
                    [
                        {"role": "system", "content": VALUE_SYSTEM},
                        {"role": "user", "content": user_prompt},
                    ],
                    temperature=0.0,
                    **self._generation_kwargs(),
                )
            except Exception as exc:
                if self.audit_logger is not None:
                    self.audit_logger.log_prompt(
                        prompt_type="value_estimate",
                        system_prompt=VALUE_SYSTEM,
                        user_prompt=user_prompt,
                        response="",
                        region_id=self.region_id,
                        critic_version_before=self.version,
                        critic_version_after=self.version,
                        criterion_before=self.criterion.value,
                        criterion_after=self.criterion.value,
                        context={
                            **dict(audit_context or {}),
                            "attempt": attempt + 1,
                            "error_type": type(exc).__name__,
                            "error_message": str(exc),
                        },
                    )
                if attempt == 1:
                    raise
                continue
            last_response = response
            parse_error: Optional[Exception] = None
            try:
                payload = parse_json_object(response)
            except Exception as exc:
                payload = {}
                parse_error = exc
            if self.audit_logger is not None:
                self.audit_logger.log_prompt(
                    prompt_type="value_estimate",
                    system_prompt=VALUE_SYSTEM,
                    user_prompt=user_prompt,
                    response=response,
                    region_id=self.region_id,
                    critic_version_before=self.version,
                    critic_version_after=self.version,
                    criterion_before=self.criterion.value,
                    criterion_after=self.criterion.value,
                    context={
                        **dict(audit_context or {}),
                        "attempt": attempt + 1,
                        "parse_error": str(parse_error) if parse_error else None,
                    },
                )
            if parse_error is None:
                return bounded_float(payload.get("value")), str(
                    payload.get("interpretation", "")
                )
            logger.warning(
                "VPI value JSON parse failed for region %s on attempt %s",
                self.region_id,
                attempt + 1,
            )

        salvaged = relaxed_number(last_response, "value")
        if salvaged is not None:
            logger.warning("Using relaxed VPI value parsing for region %s", self.region_id)
            return salvaged, relaxed_text(last_response, "interpretation")
        logger.warning("Falling back to neutral VPI value for region %s", self.region_id)
        return 0.5, "Malformed critic response; neutral fallback used."

    def score_memory(
        self,
        reflection: str,
        *,
        audit_context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        base_prompt = memory_score_prompt(reflection, self.criterion.value)
        payload: Dict[str, Any] = {}
        last_response = ""
        for attempt in range(2):
            user_prompt = base_prompt + (
                "\nYour previous JSON was invalid. Escape quotes inside all JSON strings."
                if attempt else ""
            )
            try:
                response = self.llm_provider.generate(
                [
                    {"role": "system", "content": MEMORY_SCORE_SYSTEM},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.0,
                **self._generation_kwargs(),
            )
            except Exception as exc:
                if self.audit_logger is not None:
                    self.audit_logger.log_prompt(
                    prompt_type="memory_score",
                    system_prompt=MEMORY_SCORE_SYSTEM,
                    user_prompt=user_prompt,
                    response="",
                    region_id=self.region_id,
                    critic_version_before=self.version,
                    critic_version_after=self.version,
                    criterion_before=self.criterion.value,
                    criterion_after=self.criterion.value,
                        context={
                            **dict(audit_context or {}),
                            "attempt": attempt + 1,
                            "error_type": type(exc).__name__,
                            "error_message": str(exc),
                        },
                    )
                if attempt == 1:
                    raise
                continue
            last_response = response
            parse_error: Optional[Exception] = None
            try:
                payload = parse_json_object(response)
            except Exception as exc:
                parse_error = exc
            if self.audit_logger is not None:
                self.audit_logger.log_prompt(
                prompt_type="memory_score",
                system_prompt=MEMORY_SCORE_SYSTEM,
                user_prompt=user_prompt,
                response=response,
                region_id=self.region_id,
                critic_version_before=self.version,
                critic_version_after=self.version,
                criterion_before=self.criterion.value,
                criterion_after=self.criterion.value,
                    context={
                        **dict(audit_context or {}),
                        "attempt": attempt + 1,
                        "parse_error": str(parse_error) if parse_error else None,
                    },
                )
            if parse_error is None:
                break
        if not payload:
            salvaged_score = relaxed_number(last_response, "score")
            payload = {
                "score": 0.5 if salvaged_score is None else salvaged_score,
                "interpretation": relaxed_text(last_response, "interpretation"),
                "evidence": "Malformed critic JSON; conservative fallback packet.",
            }
            logger.warning("Using fallback VPI memory score for region %s", self.region_id)
        base_score = bounded_float(payload.get("score", 0.5))
        packet = {
            "score": base_score,
            "correctness": bounded_float(payload.get("correctness", base_score)),
            "transferability": bounded_float(payload.get("transferability", base_score)),
            "applicability": bounded_float(payload.get("applicability", base_score)),
            "risk": bounded_float(payload.get("risk", 1.0 - base_score)),
            "evidence": str(payload.get("evidence", "")),
            "retrieval_guidance": str(payload.get("retrieval_guidance", "")),
            "failure_modes": payload.get("failure_modes", ""),
            "interpretation": str(payload.get("interpretation", "")),
            "critic_region_id": self.region_id,
            "critic_version": self.version,
        }
        return packet

    def evaluate_textual(
        self,
        state: str,
        action: str,
        *,
        audit_context: Optional[Dict[str, Any]] = None,
    ) -> str:
        prompt = textual_value_prompt(state, action, self.criterion.value)
        response = self.llm_provider.generate(
            [
                {"role": "system", "content": TEXTUAL_VALUE_SYSTEM},
                {"role": "user", "content": prompt},
            ],
            temperature=0.0,
            **self._generation_kwargs(),
        )
        if self.audit_logger is not None:
            self.audit_logger.log_prompt(
                prompt_type="textual_value_estimate",
                system_prompt=TEXTUAL_VALUE_SYSTEM,
                user_prompt=prompt,
                response=response,
                region_id=self.region_id,
                critic_version_before=self.version,
                critic_version_after=self.version,
                criterion_before=self.criterion.value,
                criterion_after=self.criterion.value,
                context=audit_context,
            )
        return str(response).strip()

    def evaluate_textual_variable(
        self,
        state: str,
        action: str,
        *,
        audit_context: Optional[Dict[str, Any]] = None,
    ) -> Variable:
        """Return a value packet that keeps the criterion in TextGrad's graph."""
        inputs = {
            "criterion": self.criterion,
            "state": Variable(
                state,
                requires_grad=False,
                role_description="state representation",
            ),
            "action": Variable(
                action or "(no explicit action recorded)",
                requires_grad=False,
                role_description="action representation",
            ),
            "output_contract": Variable(
                TEXTUAL_VALUE_PACKET_INSTRUCTIONS,
                requires_grad=False,
                role_description="structured textual value output contract",
            ),
        }
        context = {
            "prompt_type": "textual_value_estimate",
            "region_id": self.region_id,
            "critic_version_before": self.version,
            "critic_version_after": self.version,
            "criterion_before": self.criterion.value,
            "criterion_after": self.criterion.value,
            **dict(audit_context or {}),
        }
        with self.engine.audit_context(**context):
            return self._textual_value_call(
                inputs=inputs,
                response_role_description="value estimate for state-action pair",
            )

    def evaluate_trajectory_q_variable(
        self,
        query: str,
        trajectory: str,
        *,
        audit_context: Optional[Dict[str, Any]] = None,
    ) -> Variable:
        """Return one textual Q packet for a complete trajectory."""
        output_contract = {
            "healthbench_rubric": HEALTHBENCH_Q_PACKET_INSTRUCTIONS,
            "healthbench_axis": HEALTHBENCH_Q_PACKET_INSTRUCTIONS,
            "gdpval_rubric": GDPVAL_Q_PACKET_INSTRUCTIONS,
        }.get(self.textual_feedback_mode, TRAJECTORY_Q_PACKET_INSTRUCTIONS)
        inputs = {
            "criterion": self.criterion,
            "query": Variable(
                query,
                requires_grad=False,
                role_description="user query",
            ),
            "trajectory": Variable(
                trajectory,
                requires_grad=False,
                role_description="complete trajectory without evaluator reward",
            ),
            "output_contract": Variable(
                output_contract,
                requires_grad=False,
                role_description="trajectory Q_TEXT output contract",
            ),
        }
        context = {
            "prompt_type": "trajectory_q_text",
            "region_id": self.region_id,
            "critic_version_before": self.version,
            "critic_version_after": self.version,
            "criterion_before": self.criterion.value,
            "criterion_after": self.criterion.value,
            **dict(audit_context or {}),
        }
        with self.engine.audit_context(**context):
            return self._trajectory_q_call(
                inputs=inputs,
                response_role_description="textual Q for one complete trajectory",
            )

    def healthbench_textual_td_error(
        self,
        q_text: Variable,
        query: str,
        trajectory: str,
        outcome_feedback: Dict[str, Any],
        *,
        audit_context: Optional[Dict[str, Any]] = None,
    ) -> Variable:
        prompt = healthbench_td_prompt(
            query,
            trajectory,
            str(q_text.value),
            outcome_feedback,
        )
        response = self.llm_provider.generate(
            [
                {"role": "system", "content": HEALTHBENCH_TD_SYSTEM},
                {"role": "user", "content": prompt},
            ],
            temperature=0.0,
            **self._generation_kwargs(),
        )
        if self.audit_logger is not None:
            self.audit_logger.log_prompt(
                prompt_type="healthbench_textual_td_error",
                system_prompt=HEALTHBENCH_TD_SYSTEM,
                user_prompt=prompt,
                response=response,
                region_id=self.region_id,
                critic_version_before=self.version,
                critic_version_after=self.version,
                criterion_before=self.criterion.value,
                criterion_after=self.criterion.value,
                context=audit_context,
            )
        return Variable(
            str(response),
            requires_grad=False,
            role_description="HealthBench textual TD error",
        )

    def healthbench_axis_textual_td_error(
        self,
        q_text: Variable,
        query: str,
        trajectory: str,
        outcome_summary: Dict[str, Any],
        *,
        audit_context: Optional[Dict[str, Any]] = None,
    ) -> Variable:
        positive = self.healthbench_positive_learning_only
        prompt = (
            healthbench_axis_positive_td_prompt(
                query, trajectory, str(q_text.value), outcome_summary
            )
            if positive
            else healthbench_axis_td_prompt(
                query, trajectory, str(q_text.value), outcome_summary
            )
        )
        system = (
            HEALTHBENCH_AXIS_POSITIVE_TD_SYSTEM
            if positive
            else HEALTHBENCH_AXIS_TD_SYSTEM
        )
        response = self.llm_provider.generate(
            [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            temperature=0.0,
            **self._generation_kwargs(),
        )
        if self.audit_logger is not None:
            self.audit_logger.log_prompt(
                prompt_type="healthbench_axis_textual_td_error",
                system_prompt=system,
                user_prompt=prompt,
                response=response,
                region_id=self.region_id,
                critic_version_before=self.version,
                critic_version_after=self.version,
                criterion_before=self.criterion.value,
                criterion_after=self.criterion.value,
                context=audit_context,
            )
        return Variable(
            str(response),
            requires_grad=False,
            role_description="HealthBench aggregate-axis textual TD error",
        )

    def gdpval_textual_td_error(
        self,
        q_text: Variable,
        query: str,
        trajectory: str,
        outcome_feedback: Dict[str, Any],
        *,
        audit_context: Optional[Dict[str, Any]] = None,
    ) -> Variable:
        prompt = gdpval_td_prompt(
            query, trajectory, str(q_text.value), outcome_feedback
        )
        response = self.llm_provider.generate(
            [
                {"role": "system", "content": GDPVAL_TD_SYSTEM},
                {"role": "user", "content": prompt},
            ],
            temperature=0.0,
            **self._generation_kwargs(),
        )
        rubrics = list(outcome_feedback.get("rubric_grades") or [])
        response, firewall = safe_td_feedback(
            response,
            rubrics=rubrics,
            task_specific_tokens=outcome_feedback.get("firewall_task_tokens") or [],
        )
        if not firewall.safe:
            logger.warning(
                "GDPval TD firewall blocked region=%s violations=%s",
                self.region_id,
                firewall.violations,
            )
        if self.audit_logger is not None:
            self.audit_logger.log_prompt(
                prompt_type="gdpval_textual_td_error",
                system_prompt=GDPVAL_TD_SYSTEM,
                user_prompt=prompt,
                response=response,
                region_id=self.region_id,
                critic_version_before=self.version,
                critic_version_after=self.version,
                criterion_before=self.criterion.value,
                criterion_after=self.criterion.value,
                context=audit_context,
            )
        return Variable(
            str(response),
            requires_grad=False,
            role_description="GDPval textual TD error",
        )

    def trajectory_textual_td_error(
        self,
        q_text: Variable,
        query: str,
        trajectory: str,
        reward: float,
        *,
        audit_context: Optional[Dict[str, Any]] = None,
    ) -> Variable:
        """Compare one trajectory Q_TEXT with its withheld terminal reward."""
        observed = "SUCCESS" if float(reward) > 0 else "FAILURE"
        td_target = Variable(
            f"Terminal reward: {reward}\nTerminal outcome: {observed}",
            requires_grad=False,
            role_description="withheld terminal trajectory target",
        )
        validation_error = ""
        for attempt in range(2):
            output_contract = TRAJECTORY_TD_OUTPUT_INSTRUCTIONS
            if validation_error:
                output_contract += (
                    "\n\nYour previous response was invalid JSON: "
                    f"{validation_error}. Return one valid JSON object only."
                )
            inputs = {
                "query": Variable(
                    query,
                    requires_grad=False,
                    role_description="user query",
                ),
                "trajectory": Variable(
                    trajectory,
                    requires_grad=False,
                    role_description="complete trajectory",
                ),
                "q_text": q_text,
                "td_target": td_target,
                "output_contract": Variable(
                    output_contract,
                    requires_grad=False,
                    role_description="trajectory textual TD output contract",
                ),
            }
            context = {
                "prompt_type": "trajectory_textual_td_error",
                "region_id": self.region_id,
                "critic_version_before": self.version,
                "critic_version_after": self.version,
                "criterion_before": self.criterion.value,
                "criterion_after": self.criterion.value,
                "attempt": attempt + 1,
                **dict(audit_context or {}),
            }
            with self.engine.audit_context(**context):
                td_error = self._trajectory_td_call(
                    inputs=inputs,
                    response_role_description="trajectory textual TD error",
                )
            try:
                parse_json_object(str(td_error.value))
            except ValueError as exc:
                validation_error = str(exc)
                logger.warning(
                    "Invalid trajectory textual TD JSON for VPI region %s on attempt %s",
                    self.region_id,
                    attempt + 1,
                )
                continue
            return td_error
        raise ValueError(
            f"Trajectory textual TD validation failed after two attempts: {validation_error}"
        )

    def trajectory_direct_td_error(
        self,
        q_text: Variable,
        query: str,
        trajectory: str,
        reward: float,
        *,
        audit_context: Optional[Dict[str, Any]] = None,
    ) -> Variable:
        """Build textual TD feedback from the query, trajectory, Q_TEXT, and reward."""
        prompt = trajectory_direct_td_prompt(
            query,
            trajectory,
            str(q_text.value),
            reward,
        )
        validation_error = ""
        for attempt in range(2):
            attempt_prompt = prompt
            if validation_error:
                attempt_prompt += (
                    "\n\nYour previous response was invalid: "
                    f"{validation_error}. Return the required JSON object only."
                )
            response = self.llm_provider.generate(
                [
                    {"role": "system", "content": TRAJECTORY_TD_SYSTEM},
                    {"role": "user", "content": attempt_prompt},
                ],
                temperature=0.0,
                **self._generation_kwargs(),
            )
            try:
                payload = parse_json_object(response)
                required = {
                    "reward_prediction", "observed_reward", "correction",
                    "reward_alignment", "correct_judgments",
                    "missed_success_causes", "missed_failure_causes",
                    "overly_strict_rules", "incorrect_rules",
                    "causal_explanation_errors", "criterion_feedback",
                }
                missing = sorted(required - set(payload))
                if missing:
                    raise ValueError(
                        "trajectory TD is missing required fields: " + ", ".join(missing)
                    )
            except ValueError as exc:
                validation_error = str(exc)
                payload = {}
            if self.audit_logger is not None:
                self.audit_logger.log_prompt(
                    prompt_type="trajectory_direct_td_error",
                    system_prompt=TRAJECTORY_TD_SYSTEM,
                    user_prompt=attempt_prompt,
                    response=response,
                    region_id=self.region_id,
                    critic_version_before=self.version,
                    critic_version_after=self.version,
                    criterion_before=self.criterion.value,
                    criterion_after=self.criterion.value,
                    context={
                        **dict(audit_context or {}),
                        "attempt": attempt + 1,
                        "validation_error": validation_error or None,
                    },
                )
            if payload:
                return Variable(
                    json.dumps(payload, ensure_ascii=False),
                    requires_grad=False,
                    role_description="direct textual TD error for one trajectory Q_TEXT",
                )
        raise ValueError(
            f"Direct trajectory TD validation failed after two attempts: {validation_error}"
        )

    def score_memory_textual(
        self,
        memory: str,
        *,
        audit_context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        prompt = textual_memory_prompt(memory, self.criterion.value)
        response = self.llm_provider.generate(
            [
                {"role": "system", "content": TEXTUAL_MEMORY_SYSTEM},
                {"role": "user", "content": prompt},
            ],
            temperature=0.0,
            **self._generation_kwargs(),
        )
        packet = str(response).strip()
        if self.audit_logger is not None:
            self.audit_logger.log_prompt(
                prompt_type="textual_memory_value",
                system_prompt=TEXTUAL_MEMORY_SYSTEM,
                user_prompt=prompt,
                response=packet,
                region_id=self.region_id,
                critic_version_before=self.version,
                critic_version_after=self.version,
                criterion_before=self.criterion.value,
                criterion_after=self.criterion.value,
                context=audit_context,
            )
        return {
            "textual_value": packet,
            "critic_region_id": self.region_id,
            "critic_version": self.version,
        }

    def textual_td_error(
        self,
        current_value: Variable,
        reward: float,
        *,
        audit_context: Optional[Dict[str, Any]] = None,
    ) -> Variable:
        """Construct the terminal textual TD loss used by the original system."""
        td_target = Variable(
            f"TD Target (terminal state): {reward}",
            requires_grad=False,
            role_description="temporal difference target",
        )
        context = {
            "prompt_type": "textual_td_error",
            "region_id": self.region_id,
            "critic_version_before": self.version,
            "critic_version_after": self.version,
            "criterion_before": self.criterion.value,
            "criterion_after": self.criterion.value,
            **dict(audit_context or {}),
        }
        with self.engine.audit_context(**context):
            return self._textual_td_call(
                inputs={"current_value": current_value, "td_target": td_target},
                response_role_description="temporal difference error evaluation",
            )

    def _structure_trajectory_gradient(
        self,
        raw_gradient: str,
        *,
        signal_count: int,
        audit_context: Optional[Dict[str, Any]],
    ) -> Dict[str, Any]:
        min_consistent_signals = (
            1
            if self.textual_feedback_mode
            in {"healthbench_rubric", "healthbench_axis", "gdpval_rubric"}
            else 2
        )
        prompt = trajectory_gradient_prompt(
            self.criterion.value,
            raw_gradient,
            signal_count=signal_count,
            min_consistent_signals=min_consistent_signals,
        )
        if len(prompt) > 500_000:
            logger.warning(
                "Trajectory gradient prompt is %s characters; no content was truncated",
                len(prompt),
            )
        validation_error = ""
        for attempt in range(2):
            attempt_prompt = prompt
            if validation_error:
                attempt_prompt += (
                    "\n\nYour previous response was invalid: "
                    f"{validation_error}. Return the required JSON object only."
                )
            response = self.llm_provider.generate(
                [
                    {"role": "system", "content": TRAJECTORY_GRADIENT_SYSTEM},
                    {"role": "user", "content": attempt_prompt},
                ],
                temperature=0.0,
                **self._generation_kwargs(),
            )
            try:
                payload = parse_json_object(response)
                validate_trajectory_gradient(
                    payload,
                    expected_signal_count=signal_count,
                    min_consistent_signals=min_consistent_signals,
                )
            except ValueError as exc:
                validation_error = str(exc)
                payload = {}
            if self.audit_logger is not None:
                self.audit_logger.log_prompt(
                    prompt_type="trajectory_structured_gradient",
                    system_prompt=TRAJECTORY_GRADIENT_SYSTEM,
                    user_prompt=attempt_prompt,
                    response=response,
                    region_id=self.region_id,
                    critic_version_before=self.version,
                    critic_version_after=self.version,
                    criterion_before=self.criterion.value,
                    criterion_after=self.criterion.value,
                    gradient=(
                        json.dumps(payload, ensure_ascii=False) if payload else ""
                    ),
                    context={
                        **dict(audit_context or {}),
                        "attempt": attempt + 1,
                        "signal_count": signal_count,
                        "validation_error": validation_error or None,
                    },
                )
            if payload:
                return payload
        raise ValueError(
            "Trajectory gradient validation failed after two attempts: "
            f"{validation_error}"
        )

    @staticmethod
    def _unified_failure_type(error: Exception) -> str:
        message = str(error).lower()
        if any(token in message for token in ("timeout", "429", "502", "503", "api")):
            return "api"
        if "missing" in message and "axis" in message:
            return "missing_axis"
        if isinstance(error, (json.JSONDecodeError, TypeError)) or "json" in message:
            return "parse"
        return "validation"

    def _record_unified_noop(
        self,
        *,
        status: str,
        reason: str,
        criterion_before: str,
        audit_context: Optional[Dict[str, Any]],
        error: Optional[Exception] = None,
    ) -> bool:
        context = dict(audit_context or {})
        payload: Dict[str, Any] = {
            "status": status,
            "reason": reason,
            "failure_type": (
                self._unified_failure_type(error) if error is not None else None
            ),
            "region_id": self.region_id,
            "task_id": context.get("task_id") or context.get("group_task_id"),
            "epoch": context.get("epoch"),
            "retry_count": int(getattr(error, "retry_count", 0)) if error else 0,
            "criterion_hash": hashlib.sha256(
                criterion_before.encode("utf-8")
            ).hexdigest(),
            "response_summary": str(self.axis_patch_variable.value)[:500]
            if self.axis_patch_variable is not None
            else "",
        }
        self.last_unified_update = payload
        if self.healthbench_group_advantage_td:
            self.last_group_update_status = status
            self.last_group_update_reason = reason
        if error is not None:
            logger.warning(
                "Unified HealthBench TextGrad update became a no-op "
                "region=%s task=%s epoch=%s type=%s: %s",
                self.region_id,
                payload["task_id"],
                payload["epoch"],
                payload["failure_type"],
                error,
            )
        return False

    @staticmethod
    def _automationbench_signal_rollout(
        signal: TextualValueSignal,
    ) -> Dict[str, Any]:
        outcome = (
            dict(signal.outcome_feedback)
            if isinstance(signal.outcome_feedback, dict)
            else {}
        )
        diagnostics = dict(outcome.get("reflection_diagnostics") or {})
        validate_reflection_diagnostics(diagnostics)
        partial_credit = float(
            diagnostics.get(
                "partial_credit",
                outcome.get("clipped_score", signal.terminal_reward),
            )
        )
        return {
            "order": 1,
            "trajectory": str(signal.trajectory),
            "q_prev": str(signal.textual_value),
            "outcome": {
                "overall_reward": float(
                    outcome.get("clipped_score", signal.terminal_reward)
                ),
                "partial_credit": partial_credit,
                "benchmark_assertions": list(
                    diagnostics.get("benchmark_assertions") or []
                ),
                "execution_diagnostics": {
                    key: value
                    for key, value in diagnostics.items()
                    if key not in {"partial_credit", "benchmark_assertions"}
                },
            },
        }

    @staticmethod
    def _automationbench_version_rollout(
        version: Dict[str, Any], *, order: int
    ) -> Dict[str, Any]:
        diagnostics = dict(version.get("reflection_diagnostics") or {})
        validate_reflection_diagnostics(diagnostics)
        partial_credit = float(
            diagnostics.get("partial_credit", version.get("clipped_score", 0.0))
        )
        return {
            "order": int(order),
            "trajectory": str(version.get("response") or ""),
            "q_prev": str(version.get("q_text") or ""),
            "outcome": {
                "overall_reward": float(version.get("clipped_score", 0.0)),
                "partial_credit": partial_credit,
                "benchmark_assertions": list(
                    diagnostics.get("benchmark_assertions") or []
                ),
                "execution_diagnostics": {
                    key: value
                    for key, value in diagnostics.items()
                    if key not in {"partial_credit", "benchmark_assertions"}
                },
            },
        }

    def _update_automationbench_unified_textgrad(
        self,
        *,
        signals: Sequence[TextualValueSignal] = (),
        versions_by_task_id: Optional[Dict[str, List[Dict[str, Any]]]] = None,
        audit_context: Optional[Dict[str, Any]] = None,
    ) -> bool:
        """Update one generic regional criterion from public AutomationBench evidence."""
        context = dict(audit_context or {})
        is_group = bool(versions_by_task_id)
        if is_group:
            groups = dict(versions_by_task_id or {})
            if len(groups) != 1:
                return self._record_unified_noop(
                    status="failed",
                    reason="group_task_count",
                    criterion_before=self.criterion.value,
                    audit_context=context,
                    error=ValueError(
                        "AutomationBench Group TextGrad requires exactly one task group"
                    ),
                )
            _, versions = next(iter(groups.items()))
            ordered = sorted(
                versions, key=lambda item: int(item.get("epoch", 0))
            )
            if len(ordered) < 2:
                return self._record_unified_noop(
                    status="noop",
                    reason="insufficient_rollouts",
                    criterion_before=self.criterion.value,
                    audit_context=context,
                )
            query = str(ordered[-1].get("query") or "")
            rollouts = [
                self._automationbench_version_rollout(item, order=index)
                for index, item in enumerate(ordered, start=1)
            ]
            update_kind = "group"
        else:
            if len(signals) != 1:
                return self._record_unified_noop(
                    status="failed",
                    reason="single_signal_count",
                    criterion_before=self.criterion.value,
                    audit_context=context,
                    error=ValueError(
                        "AutomationBench Single TextGrad requires one trajectory"
                    ),
                )
            signal = signals[0]
            query = str(signal.task)
            rollouts = [self._automationbench_signal_rollout(signal)]
            update_kind = "single"

        evidence = {
            "contract": AUTOMATIONBENCH_UNIFIED_EVIDENCE_CONTRACT,
            "update_kind": update_kind,
            "regional_scope": {
                "shared_criterion": True,
                "peer_task_ids": list(
                    context.get("regional_peer_task_ids")
                    or [context.get("task_id") or context.get("group_task_id")]
                ),
            },
            "query": query,
            "rollouts": rollouts,
        }
        gradient = json.dumps(evidence, ensure_ascii=False, indent=2)
        previous = str(self.criterion.value)
        version_before = self.version
        self.last_unified_update = {
            "status": "attempted",
            "reason": "pending",
            "region_id": self.region_id,
            "task_id": context.get("task_id") or context.get("group_task_id"),
            "epoch": context.get("epoch"),
            "update_kind": update_kind,
            "rollout_count": len(rollouts),
            "prompt_chars": len(gradient),
        }
        gradient_var = Variable(
            gradient,
            requires_grad=False,
            role_description=(
                "AutomationBench training evidence used only to optimize the "
                "current regional trajectory-value criterion"
            ),
        )
        self.textual_optimizer.zero_grad()
        self.criterion.gradients = {gradient_var}
        self.criterion.gradients_context[gradient_var] = None
        try:
            with self.engine.audit_context(
                prompt_type="automationbench_unified_textgrad_optimizer",
                region_id=self.region_id,
                critic_version_before=version_before,
                criterion_before=previous,
                gradient=gradient,
                update_kind=update_kind,
                rollout_count=len(rollouts),
                prompt_chars=len(gradient),
                **context,
            ):
                self.textual_optimizer.step()
            validate_trajectory_criterion(str(self.criterion.value))
        except Exception as error:
            self.criterion.set_value(previous)
            self.textual_optimizer.zero_grad()
            return self._record_unified_noop(
                status="failed",
                reason=self._unified_failure_type(error),
                criterion_before=previous,
                audit_context=context,
                error=error,
            )
        finally:
            self.textual_optimizer.zero_grad()

        if str(self.criterion.value) == previous:
            return self._record_unified_noop(
                status="noop",
                reason="unchanged_criterion",
                criterion_before=previous,
                audit_context=context,
            )
        self.version += 1
        self.update_history.append(gradient)
        self.last_unified_update = {
            **self.last_unified_update,
            "status": "changed",
            "reason": "changed",
            "criterion_chars_before": len(previous),
            "criterion_chars_after": len(str(self.criterion.value)),
            "criterion_chars_delta": len(str(self.criterion.value)) - len(previous),
            "criterion_hash": hashlib.sha256(
                str(self.criterion.value).encode("utf-8")
            ).hexdigest(),
        }
        if self.audit_logger is not None:
            self.audit_logger.log_evolution(
                region_id=self.region_id,
                version_before=version_before,
                version_after=self.version,
                criterion_before=previous,
                criterion_after=str(self.criterion.value),
                gradient=gradient,
                context={
                    **context,
                    "update_mechanism": (
                        f"automationbench_unified_{update_kind}_textgrad"
                    ),
                    "rollout_count": len(rollouts),
                    "prompt_chars": len(gradient),
                },
            )
        return True

    @staticmethod
    def _signal_unified_rollout(signal: TextualValueSignal) -> Dict[str, Any]:
        outcome = signal.outcome_feedback if isinstance(signal.outcome_feedback, dict) else {}
        raw_axes = outcome.get("axis_scores") if isinstance(outcome, dict) else {}
        axis_scores = {
            axis: (
                float(raw_axes[axis])
                if isinstance(raw_axes, dict) and raw_axes.get(axis) is not None
                else None
            )
            for axis in HEALTHBENCH_AXES
        }
        return {
            "order": 1,
            "trajectory": str(signal.trajectory),
            "q_prev": str(signal.textual_value),
            "reward": {
                "overall": float(outcome.get("clipped_score", signal.terminal_reward)),
                "axes": axis_scores,
            },
        }

    @staticmethod
    def _version_unified_rollout(
        version: Dict[str, Any], *, order: int
    ) -> Dict[str, Any]:
        raw_axes = version.get("axis_scores") or {}
        return {
            "order": int(order),
            "trajectory": str(version.get("response") or ""),
            "q_prev": str(version.get("q_text") or ""),
            "reward": {
                "overall": float(version.get("clipped_score", 0.0)),
                "axes": {
                    axis: (
                        float(raw_axes[axis])
                        if raw_axes.get(axis) is not None
                        else None
                    )
                    for axis in HEALTHBENCH_AXES
                },
            },
        }

    def _update_healthbench_unified_textgrad(
        self,
        *,
        signals: Sequence[TextualValueSignal] = (),
        versions_by_task_id: Optional[Dict[str, List[Dict[str, Any]]]] = None,
        audit_context: Optional[Dict[str, Any]] = None,
    ) -> bool:
        """Apply raw Single or task-local Group evidence in one TGD step."""
        context = dict(audit_context or {})
        is_group = bool(versions_by_task_id)
        if is_group:
            groups = dict(versions_by_task_id or {})
            if len(groups) != 1:
                return self._record_unified_noop(
                    status="failed",
                    reason="group_task_count",
                    criterion_before=self.criterion.value,
                    audit_context=context,
                    error=ValueError("Unified Group TD requires exactly one task group"),
                )
            _, versions = next(iter(groups.items()))
            ordered = sorted(versions, key=lambda item: int(item.get("epoch", 0)))[-4:]
            if len(ordered) < 2:
                return self._record_unified_noop(
                    status="noop",
                    reason="insufficient_rollouts",
                    criterion_before=self.criterion.value,
                    audit_context=context,
                )
            query = str(ordered[-1].get("query") or "")
            rollouts = [
                self._version_unified_rollout(item, order=index)
                for index, item in enumerate(ordered, start=1)
            ]
            update_kind = "group"
        else:
            if len(signals) != 1:
                return self._record_unified_noop(
                    status="failed",
                    reason="single_signal_count",
                    criterion_before=self.criterion.value,
                    audit_context=context,
                    error=ValueError("Unified Single TD requires exactly one trajectory"),
                )
            signal = signals[0]
            query = str(signal.task)
            rollouts = [self._signal_unified_rollout(signal)]
            update_kind = "single"

        fields_before = {
            axis: str(self.axis_variables[axis].value) for axis in HEALTHBENCH_AXES
        }
        fields_before_view = render_optimizer_criterion(
            {
                axis: parse_axis_lines(fields_before[axis])
                for axis in HEALTHBENCH_AXES
            },
        )
        criterion_before = self.criterion.value
        version_before = self.version
        evidence = {
            "contract": UNIFIED_EVIDENCE_CONTRACT,
            "update_kind": update_kind,
            "query": query,
            "rollouts": rollouts,
        }
        gradient = json.dumps(evidence, ensure_ascii=False, indent=2)
        self.axis_patch_variable.set_value(
            json.dumps(fields_before_view, ensure_ascii=False)
        )
        gradient_var = Variable(
            gradient,
            requires_grad=False,
            role_description=GRADIENT_ROLE,
        )
        self.axis_patch_variable.gradients = {gradient_var}
        self.axis_patch_variable.gradients_context[gradient_var] = None
        self.last_unified_update = {
            "status": "attempted",
            "reason": "pending",
            "region_id": self.region_id,
            "task_id": context.get("task_id") or context.get("group_task_id"),
            "epoch": context.get("epoch"),
            "update_kind": update_kind,
            "rollout_count": len(rollouts),
            "prompt_chars": len(gradient),
        }
        try:
            with self.engine.audit_context(
                prompt_type="healthbench_unified_textgrad_optimizer",
                region_id=self.region_id,
                critic_version_before=version_before,
                criterion_before=criterion_before,
                gradient=gradient,
                update_kind=update_kind,
                rollout_count=len(rollouts),
                prompt_chars=len(gradient),
                **context,
            ):
                self.axis_patch_optimizer.step()
            optimized = parse_json_object(str(self.axis_patch_variable.value))
            unknown_axes = set(optimized) - set(HEALTHBENCH_AXES)
            if unknown_axes:
                raise ValueError(
                    "optimizer output contains unknown axes: "
                    + ", ".join(sorted(unknown_axes))
                )
            optimized = {
                axis: optimized.get(axis)
                for axis in HEALTHBENCH_AXES
            }
            validate_axis_replacements(optimized, HEALTHBENCH_AXES)
            replacements = {axis: optimized[axis] for axis in HEALTHBENCH_AXES}
            graded_axes = {
                axis
                for rollout in rollouts
                for axis, value in rollout["reward"]["axes"].items()
                if value is not None
            }
            abstained_axes = []
            changed_axes = []
            line_rejections: Dict[str, str] = {}
            for axis in HEALTHBENCH_AXES:
                candidate = replacements[axis]
                if axis not in graded_axes or candidate is None:
                    abstained_axes.append(axis)
                    continue
                verdict = project_axis_lines(
                    parse_axis_lines(fields_before[axis]),
                    candidate,
                    budget=self.healthbench_axis_line_budget,
                )
                if not verdict.ok:
                    abstained_axes.append(axis)
                    line_rejections[axis] = verdict.reason
                    continue
                replacement = render_axis_lines(verdict.lines)
                if _contains_private_forward_text(replacement):
                    raise ValueError(
                        f"Unified TextGrad {axis} field contains private supervision"
                    )
                if replacement != fields_before[axis]:
                    changed_axes.append(axis)
                self.axis_variables[axis].set_value(replacement)
            preserved_axes = [
                axis for axis in HEALTHBENCH_AXES
                if axis not in changed_axes and axis not in abstained_axes
            ]
            self._sync_axis_criterion()
            validate_healthbench_axis_criterion(self.criterion.value)
        except Exception as error:
            for axis, value in fields_before.items():
                self.axis_variables[axis].set_value(value)
            self._sync_axis_criterion()
            self.axis_patch_optimizer.zero_grad()
            return self._record_unified_noop(
                status="failed",
                reason=self._unified_failure_type(error),
                criterion_before=criterion_before,
                audit_context=context,
                error=error,
            )
        finally:
            self.axis_patch_optimizer.zero_grad()

        if self.criterion.value == criterion_before:
            result = self._record_unified_noop(
                status="noop",
                reason=(
                    "optimizer_abstained"
                    if len(abstained_axes) == len(HEALTHBENCH_AXES)
                    else "unchanged_criterion"
                ),
                criterion_before=criterion_before,
                audit_context=context,
            )
            self.last_unified_update.update({
                "abstained_axes": abstained_axes,
                "changed_axes": [],
                "preserved_axes": preserved_axes,
                "line_rejections": line_rejections,
                "axis_line_counts": {
                    axis: len(parse_axis_lines(self.axis_variables[axis].value))
                    for axis in HEALTHBENCH_AXES
                },
                "criterion_chars_before": len(criterion_before),
                "criterion_chars_after": len(self.criterion.value),
                "criterion_chars_delta": 0,
            })
            return result
        self.version += 1
        self.update_history.append(gradient)
        for axis in HEALTHBENCH_AXES:
            if str(self.axis_variables[axis].value) == fields_before[axis]:
                continue
            self.axis_metadata[axis]["update_count"] += 1
            self.axis_metadata[axis]["last_updated_epoch"] = context.get("epoch")
            self.axis_metadata[axis].setdefault("update_events", []).append({
                "epoch": context.get("epoch"),
                "signal_count": len(rollouts),
                "task_ids": [],
                "update_kind": update_kind,
                "prompt_chars": len(gradient),
            })
        self.last_unified_update = {
            **self.last_unified_update,
            "status": "changed",
            "reason": "changed",
            "abstained_axes": abstained_axes,
            "changed_axes": changed_axes,
            "preserved_axes": preserved_axes,
            "line_rejections": line_rejections,
            "axis_line_counts": {
                axis: len(parse_axis_lines(self.axis_variables[axis].value))
                for axis in HEALTHBENCH_AXES
            },
            "criterion_chars_before": len(criterion_before),
            "criterion_chars_after": len(self.criterion.value),
            "criterion_chars_delta": len(self.criterion.value) - len(criterion_before),
            "criterion_hash": hashlib.sha256(
                self.criterion.value.encode("utf-8")
            ).hexdigest(),
        }
        if is_group:
            self.last_group_update_status = "changed"
            self.last_group_update_reason = "changed"
        if self.audit_logger is not None:
            self.audit_logger.log_evolution(
                region_id=self.region_id,
                version_before=version_before,
                version_after=self.version,
                criterion_before=criterion_before,
                criterion_after=self.criterion.value,
                gradient=gradient,
                context={
                    **context,
                    "update_mechanism": f"healthbench_unified_{update_kind}_textgrad",
                    "rollout_count": len(rollouts),
                    "prompt_chars": len(gradient),
                },
            )
        return True

    def update_textual(
        self,
        signals: Sequence[TextualValueSignal],
        *,
        audit_context: Optional[Dict[str, Any]] = None,
    ) -> bool:
        """Backpropagate textual TD errors directly into the regional criterion."""
        if self.automationbench_unified_textgrad_update:
            return self._update_automationbench_unified_textgrad(
                signals=signals,
                audit_context=audit_context,
            )
        if self.healthbench_unified_textgrad_update:
            return self._update_healthbench_unified_textgrad(
                signals=signals,
                audit_context=audit_context,
            )
        if self.textual_update_mode == "direct_td_batch":
            return self.update_textual_from_td_batch(
                signals,
                audit_context=audit_context,
            )
        td_errors = [signal.td_error_node for signal in signals if signal.td_error_node]
        if not td_errors:
            return False

        previous = self.criterion.value
        version_before = self.version
        self.textual_optimizer.zero_grad()
        try:
            # Each textual TD graph is independent until it reaches the shared
            # criterion. TextGrad's default Variable.backward walks those
            # graphs serially, so a five-memory update creates ten sequential
            # chat requests. Preserve the same two backward prompts per signal
            # while running the independent graph levels in parallel.
            backward_context = {
                "prompt_type": "textual_backprop_gradient",
                "region_id": self.region_id,
                "critic_version_before": version_before,
                "criterion_before": previous,
                "task_ids": [signal.task_id for signal in signals],
                "signal_count": len(td_errors),
                **dict(audit_context or {}),
            }

            def propagate_td_error(signal: TextualValueSignal) -> None:
                td_error = signal.td_error_node
                if td_error is None:
                    return
                with self.engine.audit_context(**backward_context):
                    # Match Sum.backward: seed each TD node with two empty
                    # feedback variables, which keeps TextGrad's chain prompt
                    # format unchanged.
                    td_error.gradients = {
                        Variable(
                            "",
                            requires_grad=False,
                            role_description=(
                                f"feedback to {td_error.get_role_description()}"
                            ),
                        ),
                        Variable(
                            "",
                            requires_grad=False,
                            role_description=(
                                f"feedback to {td_error.get_role_description()}"
                            ),
                        ),
                    }
                    td_error.grad_fn(backward_engine=self.engine)

            def propagate_value(signal: TextualValueSignal) -> None:
                value_node = signal.value_node
                if value_node is None:
                    return
                with self.engine.audit_context(**backward_context):
                    value_node.grad_fn(backward_engine=self.engine)

            workers = min(len(td_errors), 8)
            with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
                list(executor.map(propagate_td_error, signals))
            with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
                list(executor.map(propagate_value, signals))
            gradient = self.criterion.get_gradient_text().strip()
            if not gradient:
                return False
            if self.trajectory_q_mode:
                structured = self._structure_trajectory_gradient(
                    gradient,
                    signal_count=len(td_errors),
                    audit_context=audit_context,
                )
                min_consistent_signals = (
                    1
                    if self.textual_feedback_mode
                    in {"healthbench_rubric", "healthbench_axis", "gdpval_rubric"}
                    else 2
                )
                if not trajectory_gradient_requires_update(
                    structured,
                    min_consistent_signals=min_consistent_signals,
                ):
                    logger.info(
                        "Skipping structured critic update for VPI region %s: "
                        "no criterion edit is supported by at least %s signals",
                        self.region_id,
                        min_consistent_signals,
                    )
                    return False
                gradient = json.dumps(structured, ensure_ascii=False, indent=2)
                gradient_var = Variable(
                    gradient,
                    requires_grad=False,
                    role_description=(
                        f"structured trajectory textual gradient for VPI region {self.region_id}"
                    ),
                )
                self.criterion.gradients = {gradient_var}
                self.criterion.gradients_context[gradient_var] = None
            with self.engine.audit_context(
                prompt_type="textgrad_optimizer",
                region_id=self.region_id,
                critic_version_before=version_before,
                criterion_before=previous,
                gradient=gradient,
                **dict(audit_context or {}),
            ):
                self.textual_optimizer.step()
            if self.trajectory_q_mode:
                validate_trajectory_criterion(
                    self.criterion.value,
                )
        except Exception:
            self.criterion.set_value(previous)
            logger.warning(
                "Textual TD/TextGrad update failed for VPI region %s",
                self.region_id,
                exc_info=True,
            )
            return False
        finally:
            self.textual_optimizer.zero_grad()
        if self.criterion.value == previous:
            return False
        self.version += 1
        self.update_history.append(gradient)
        if self.audit_logger is not None:
            self.audit_logger.log_evolution(
                region_id=self.region_id,
                version_before=version_before,
                version_after=self.version,
                criterion_before=previous,
                criterion_after=self.criterion.value,
                gradient=gradient,
                context={
                    **dict(audit_context or {}),
                    "task_ids": [signal.task_id for signal in signals],
                    "signal_count": len(td_errors),
                    "update_mechanism": "textual_td_backward",
                },
            )
        return True

    def update_textual_from_td_batch(
        self,
        signals: Sequence[TextualValueSignal],
        *,
        audit_context: Optional[Dict[str, Any]] = None,
    ) -> bool:
        """Update the criterion directly from a batch of textual TD packets."""
        if self.healthbench_axis_isolated_criterion:
            return self._update_healthbench_axis_fields(
                signals,
                audit_context=audit_context,
            )
        usable = [signal for signal in signals if str(signal.td_feedback).strip()]
        if not usable:
            return False
        td_records = []
        for index, signal in enumerate(usable, start=1):
            record = {
                "signal_index": index,
                # Preserve the task context for gradient structuring. Q_TEXT and
                # TD are lossy summaries, so the optimizer must not infer task
                # class solely from their wording.
                "query": signal.task,
                "q_text": signal.textual_value,
                "textual_td_error": signal.td_feedback,
            }
            if self.textual_feedback_mode != "gdpval_rubric":
                record["observed_terminal_reward"] = signal.terminal_reward
            if isinstance(signal.outcome_feedback, dict):
                axis_scores = signal.outcome_feedback.get("axis_scores")
                if isinstance(axis_scores, dict):
                    # Axis feedback is explicit supervision for criterion
                    # calibration. Do not pass the rest of the grader packet.
                    record["environment_axis_scores"] = {
                        str(axis): (
                            float(value) if value is not None else None
                        )
                        for axis, value in axis_scores.items()
                    }
            td_records.append(record)
        td_batch = json.dumps(
            td_records,
            ensure_ascii=False,
            indent=2,
        )
        previous = self.criterion.value
        version_before = self.version
        self.textual_optimizer.zero_grad()
        try:
            structured = self._structure_trajectory_gradient(
                td_batch,
                signal_count=len(usable),
                audit_context={
                    **dict(audit_context or {}),
                    "textual_critic_update_mode": "direct_td_batch",
                },
            )
            min_consistent_signals = (
                1
                if self.textual_feedback_mode
                in {"healthbench_rubric", "healthbench_axis", "gdpval_rubric"}
                else 2
            )
            if not trajectory_gradient_requires_update(
                structured,
                min_consistent_signals=min_consistent_signals,
            ):
                logger.info(
                    "Skipping structured critic update for VPI region %s: "
                    "no criterion edit is supported by at least %s signals",
                    self.region_id,
                    min_consistent_signals,
                )
                return False
            gradient = json.dumps(structured, ensure_ascii=False, indent=2)
            if not gradient:
                return False
            gradient_var = Variable(
                gradient,
                requires_grad=False,
                role_description=(
                    f"direct textual TD gradient for VPI region {self.region_id}"
                ),
            )
            self.criterion.gradients = {gradient_var}
            self.criterion.gradients_context[gradient_var] = None
            with self.engine.audit_context(
                prompt_type="textgrad_optimizer",
                region_id=self.region_id,
                critic_version_before=version_before,
                criterion_before=previous,
                gradient=gradient,
                textual_critic_update_mode="direct_td_batch",
                **dict(audit_context or {}),
            ):
                self.textual_optimizer.step()
            validate_trajectory_criterion(self.criterion.value)
            if self.textual_feedback_mode == "gdpval_rubric":
                rubrics = [
                    item
                    for signal in usable
                    for item in (signal.outcome_feedback or {}).get("rubric_grades", [])
                ]
                firewall = audit_no_rubric_leak(
                    self.criterion.value,
                    rubrics=rubrics,
                    task_specific_tokens=[
                        token
                        for signal in usable
                        for token in (signal.outcome_feedback or {}).get("firewall_task_tokens", [])
                    ],
                )
                if not firewall.safe:
                    raise ValueError(
                        "GDPval criterion update failed rubric firewall: "
                        + "; ".join(firewall.violations)
                    )
        except Exception:
            self.criterion.set_value(previous)
            logger.warning(
                "Direct textual TD update failed for VPI region %s",
                self.region_id,
                exc_info=True,
            )
            return False
        finally:
            self.textual_optimizer.zero_grad()
        if self.criterion.value == previous:
            return False
        self.version += 1
        self.update_history.append(gradient)
        if self.audit_logger is not None:
            self.audit_logger.log_evolution(
                region_id=self.region_id,
                version_before=version_before,
                version_after=self.version,
                criterion_before=previous,
                criterion_after=self.criterion.value,
                gradient=gradient,
                context={
                    **dict(audit_context or {}),
                    "task_ids": [signal.task_id for signal in usable],
                    "signal_count": len(usable),
                    "update_mechanism": "direct_td_batch",
                },
            )
        return True

    def update_textual_from_contrasts(
        self,
        versions_by_task_id: Dict[str, List[Dict[str, Any]]],
        *,
        audit_context: Optional[Dict[str, Any]] = None,
    ) -> bool:
        """Update an axis criterion from scored same-task contrasts only."""
        if self.automationbench_unified_textgrad_update:
            return self._update_automationbench_unified_textgrad(
                versions_by_task_id=versions_by_task_id,
                audit_context=audit_context,
            )
        if self.healthbench_unified_textgrad_update:
            return self._update_healthbench_unified_textgrad(
                versions_by_task_id=versions_by_task_id,
                audit_context=audit_context,
            )
        if not (
            self.healthbench_axis_isolated_criterion
            and self.healthbench_self_batch_enabled
            and self.healthbench_all_sample_contrast_learning
        ):
            return False
        return self._update_healthbench_axis_fields(
            [],
            audit_context={
                **dict(audit_context or {}),
                "self_batch_versions_by_task_id": dict(versions_by_task_id),
                "contrast_only_update": True,
            },
        )

    def _update_healthbench_axis_fields(
        self,
        signals: Sequence[TextualValueSignal],
        *,
        audit_context: Optional[Dict[str, Any]] = None,
    ) -> bool:
        """Apply one aggregate TextGrad step per supervised axis field.

        The renderer-owned full criterion is never an optimizer parameter here.
        This makes byte-level isolation of the four non-target fields structural,
        rather than a best-effort instruction to the optimizer.
        """
        clean_audit_context = dict(audit_context or {})
        strict_update = bool(clean_audit_context.get("strict_update", False))
        if self.healthbench_group_advantage_td:
            self.last_group_update_status = "pending"
            self.last_group_update_reason = "pending"
        versions_by_task_id = clean_audit_context.pop(
            "self_batch_versions_by_task_id", {}
        )
        grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        task_ids_by_axis: Dict[str, List[Any]] = defaultdict(list)
        for signal in signals:
            if not str(signal.td_feedback).strip():
                continue
            try:
                td = parse_json_object(signal.td_feedback)
            except ValueError:
                logger.warning(
                    "Skipping malformed axis TD for VPI region %s task_id=%s",
                    self.region_id,
                    signal.task_id,
                )
                continue
            outcome = signal.outcome_feedback or {}
            scores = outcome.get("axis_scores") if isinstance(outcome, dict) else {}
            axis_feedback = td.get(
                "axis_reinforcement"
                if self.healthbench_positive_learning_only
                else "axis_miscalibration"
            ) or {}
            if not isinstance(scores, dict) or not isinstance(axis_feedback, dict):
                continue
            for axis in HEALTHBENCH_AXES:
                score = scores.get(axis)
                feedback = axis_feedback.get(axis)
                if score is None or not feedback:
                    continue
                grouped[axis].append({
                    "query": signal.task,
                    "q_text": signal.textual_value,
                    "axis_score": float(score),
                    "axis_td_feedback": feedback,
                    "shared_td_context": {
                        "incorrect_assumptions": td.get("incorrect_assumptions") or [],
                        "safety_risks": td.get("safety_risks") or [],
                        "counterfactual_repairs": td.get("counterfactual_repairs") or [],
                    },
                })
                task_ids_by_axis[axis].append(signal.task_id)

        contrast_only_update = bool(
            clean_audit_context.get("contrast_only_update", False)
        )
        if not grouped and not (
            self.healthbench_self_batch_enabled
            and self.healthbench_all_sample_contrast_learning
            and contrast_only_update
        ):
            return False
        contrasts_by_axis: Dict[str, List[Dict[str, Any]]] = {}
        self_batch_support: Dict[str, Dict[str, Any]] = {}
        if self.healthbench_self_batch_enabled:
            if self.healthbench_group_advantage_td:
                contrasts_by_axis, self_batch_support = (
                    build_healthbench_group_advantage_credits(
                        dict(versions_by_task_id or {}),
                        marginal_spread=self.healthbench_group_advantage_marginal_spread,
                        moderate_spread=self.healthbench_group_advantage_moderate_spread,
                        strong_spread=self.healthbench_group_advantage_strong_spread,
                    )
                )
            else:
                contrasts_by_axis, self_batch_support = build_healthbench_self_batch_contrasts(
                    dict(versions_by_task_id or {}),
                    min_axis_spread=self.healthbench_self_batch_min_axis_spread,
                )
            if self.healthbench_all_sample_contrast_learning:
                target_axis_names = set(contrasts_by_axis)
                grouped = defaultdict(
                    list,
                    {axis: grouped.get(axis, []) for axis in target_axis_names},
                )
            else:
                grouped = defaultdict(
                    list,
                    {
                        axis: grouped[axis]
                        for axis in contrasts_by_axis
                        if grouped.get(axis)
                    },
                )
            if not grouped or not contrasts_by_axis:
                return False
        criterion_before = self.criterion.value
        version_before = self.version
        target_axes = sorted(grouped)
        patch_source = {
            axis: str(self.axis_variables[axis].value) for axis in target_axes
        }
        if self.healthbench_group_advantage_td:
            gradient_prompt = healthbench_group_advantage_credit_prompt(
                groups_by_axis={
                    axis: contrasts_by_axis[axis] for axis in target_axes
                },
                current_fields=patch_source,
                direct_patch=False,
                max_field_chars=self.healthbench_axis_max_field_chars,
            )
            gradient_system = HEALTHBENCH_GROUP_ADVANTAGE_CREDIT_SYSTEM
        elif self.healthbench_self_batch_enabled:
            gradient_prompt = healthbench_self_batch_gradient_prompt(
                fields=patch_source,
                td_records_by_axis={axis: grouped[axis] for axis in target_axes},
                contrasts_by_axis={
                    axis: contrasts_by_axis[axis] for axis in target_axes
                },
                confidence_layered=self.healthbench_all_sample_contrast_learning,
            )
            gradient_system = HEALTHBENCH_SELF_BATCH_GRADIENT_SYSTEM
        else:
            gradient_prompt = healthbench_axis_batch_gradient_prompt(
                fields=patch_source,
                td_records_by_axis={axis: grouped[axis] for axis in target_axes},
                positive_learning=self.healthbench_positive_learning_only,
            )
            gradient_system = (
                HEALTHBENCH_AXIS_POSITIVE_GRADIENT_SYSTEM
                if self.healthbench_positive_learning_only
                else HEALTHBENCH_AXIS_GRADIENT_SYSTEM
            )
        try:
            response = self.llm_provider.generate(
                [
                    {
                        "role": "system",
                        "content": gradient_system,
                    },
                    {"role": "user", "content": gradient_prompt},
                ],
                temperature=0.0,
                **self._generation_kwargs(),
            )
            proposal = parse_json_object(response)
        except (TypeError, ValueError) as error:
            if strict_update:
                raise ValueError(
                    f"Malformed axis patch region={self.region_id}: {error}"
                ) from error
            logger.warning(
                "Skipping malformed axis patch region=%s: %s", self.region_id, error
            )
            return False
        if self.healthbench_group_advantage_td and self.audit_logger is not None:
            self.audit_logger.log_prompt(
                prompt_type="healthbench_epoch_group_axis_credit",
                system_prompt=gradient_system,
                user_prompt=gradient_prompt,
                response=response,
                region_id=self.region_id,
                critic_version_before=version_before,
                critic_version_after=version_before,
                criterion_before=criterion_before,
                criterion_after=criterion_before,
                context={
                    **clean_audit_context,
                    "target_axes": target_axes,
                    "credit_is_primary_supervision": True,
                    "direct_criterion_patch": False,
                    "llm_calls_for_update": 2,
                },
            )
        group_axis_credit: Dict[str, List[Dict[str, Any]]] = {}
        proposed_patch: Dict[str, str] = {}
        if self.healthbench_group_advantage_td:
            raw_credit = proposal.get("axis_credit") or {}
            if not isinstance(raw_credit, dict):
                if strict_update:
                    raise ValueError("Group TD axis_credit must be an object")
                return False
            group_axis_credit = {
                axis: [item for item in value if isinstance(item, dict)]
                for axis, value in raw_credit.items()
                if axis in target_axes and isinstance(value, list) and value
            }
            if not group_axis_credit:
                # A model may legitimately find no transferable rule despite a
                # non-zero score spread. That is an audited abstention, not a
                # malformed update and not a reason to invalidate the epoch.
                self.last_group_update_status = "abstained"
                self.last_group_update_reason = "empty_critic_credit"
                return False
        else:
            proposed_patch = {
                axis: str(value).strip()
                for axis, value in proposal.items()
                if axis in target_axes and isinstance(value, str) and str(value).strip()
            }
            if not proposed_patch:
                return False

        if self.healthbench_all_sample_contrast_learning and not self.healthbench_group_advantage_td:
            for axis in list(proposed_patch):
                tiers = {
                    str(item.get("confidence_tier") or "UNCERTAIN").upper()
                    for item in contrasts_by_axis.get(axis, [])
                }
                enforced = _enforce_confidence_tiers(proposed_patch[axis], tiers)
                if enforced is None:
                    logger.warning(
                        "Skipping unlayered all-sample axis patch region=%s axis=%s",
                        self.region_id,
                        axis,
                    )
                    proposed_patch.pop(axis, None)
                    continue
                proposed_patch[axis] = enforced
        if not proposed_patch and not group_axis_credit:
            return False

        # One TextGrad optimizer call operates on the patch only. Persisted
        # fields are updated by selective application below, so non-target axes
        # are not writable even if the model emits extra text.
        assert self.axis_patch_variable is not None
        assert self.axis_patch_optimizer is not None
        gradient_payload: Dict[str, Any]
        if self.healthbench_group_advantage_td:
            gradient_payload = {
                "axis_credit": group_axis_credit,
                "application_contract": (
                    "Treat axis_credit as primary supervision. Preserve BASE. "
                    "Use SUPPORTED only for recurring credit with task_support>=2; "
                    "use OBSERVED for one-task non-marginal credit and UNCERTAIN "
                    "for marginal or conflicting credit. Never copy private "
                    "evaluator scores, reward values, relative advantages, task "
                    "IDs, epochs, or provenance. Preserve clinically meaningful "
                    "scoring-system terms and values."
                ),
            }
        else:
            gradient_payload = proposed_patch
        gradient = json.dumps(gradient_payload, ensure_ascii=False, indent=2)
        self.axis_patch_variable.set_value(json.dumps(patch_source, ensure_ascii=False))
        gradient_var = Variable(
            gradient,
            requires_grad=False,
            role_description="aggregated axis-specific textual TD gradient",
        )
        self.axis_patch_variable.gradients = {gradient_var}
        self.axis_patch_variable.gradients_context[gradient_var] = None
        try:
            with self.engine.audit_context(
                prompt_type="textgrad_axis_patch_optimizer",
                region_id=self.region_id,
                critic_version_before=version_before,
                criterion_before=criterion_before,
                gradient=gradient,
                target_axes=target_axes,
                axis_signal_counts={axis: len(grouped[axis]) for axis in target_axes},
                **clean_audit_context,
            ):
                self.axis_patch_optimizer.step()
            optimized_patch = parse_json_object(str(self.axis_patch_variable.value))
        except Exception:
            logger.warning(
                "Axis patch TextGrad update failed region=%s",
                self.region_id,
                exc_info=True,
            )
            return False
        finally:
            self.axis_patch_optimizer.zero_grad()

        axis_values_before = {
            axis: str(field.value) for axis, field in self.axis_variables.items()
        }
        changed_axes: List[str] = []
        gradients: Dict[str, str] = {}
        missing_target_axes: List[str] = []
        epoch = clean_audit_context.get("epoch")
        optimizer_missing_targets: List[str] = []
        for axis in target_axes:
            replacement = optimized_patch.get(axis)
            if self.healthbench_group_advantage_td and isinstance(replacement, str):
                support = self_batch_support.get(axis) or {}
                strengths = set((support.get("strengths") or {}).values())
                task_count = len(set(support.get("task_ids") or []))
                if clean_audit_context.get("one_task_group"):
                    # Every non-neutral same-task comparison is forward-visible.
                    # Private numeric supervision is removed by the renderer.
                    tiers = {"SUPPORTED", "OBSERVED", "UNCERTAIN"}
                elif task_count >= 2 and strengths & {"strong", "moderate"}:
                    tiers = {"SUPPORTED", "OBSERVED", "UNCERTAIN"}
                elif strengths & {"strong", "moderate"}:
                    tiers = {"OBSERVED", "UNCERTAIN"}
                else:
                    tiers = {"UNCERTAIN"}
                replacement = _enforce_confidence_tiers(replacement, tiers)
            elif self.healthbench_all_sample_contrast_learning and isinstance(
                replacement, str
            ):
                tiers = {
                    str(item.get("confidence_tier") or "UNCERTAIN").upper()
                    for item in contrasts_by_axis.get(axis, [])
                }
                replacement = _enforce_confidence_tiers(replacement, tiers)
            if not isinstance(replacement, str) or not replacement.strip():
                # TGD occasionally returns a syntactically valid patch while
                # omitting a requested key. The pre-optimizer aggregation is
                # already axis-scoped and validated, so use it only for that
                # missing target rather than silently discarding supervision.
                replacement = (
                    None if self.healthbench_group_advantage_td
                    else proposed_patch.get(axis)
                )
                if isinstance(replacement, str) and replacement.strip():
                    optimizer_missing_targets.append(axis)
            if not isinstance(replacement, str) or not replacement.strip():
                missing_target_axes.append(axis)
                continue
            field = self.axis_variables[axis]
            if self.healthbench_group_advantage_td and clean_audit_context.get(
                "one_task_group"
            ):
                replacement = _merge_axis_field(
                    str(field.value),
                    replacement,
                    self.healthbench_axis_max_field_chars,
                )
                current_sections = _parse_confidence_axis_field(
                    _ensure_confidence_axis_field(str(field.value))
                ) or {}
                if (
                    self.healthbench_axis_max_field_chars > 0
                    and len(replacement) > self.healthbench_axis_max_field_chars
                ):
                    replacement = self._compact_healthbench_axis_field(
                        axis=axis,
                        value=replacement,
                        base=current_sections.get("BASE", ""),
                    )
                if _contains_private_forward_text(replacement):
                    raise ValueError(
                        f"Group TD patch leaks private supervision axis={axis}"
                    )
            else:
                replacement = _bounded_axis_field(
                    replacement,
                    self.healthbench_axis_max_field_chars,
                )
            if not _forward_axis_field(replacement).strip():
                message = (
                    "Axis patch has empty forward content "
                    f"region={self.region_id} axis={axis}"
                )
                if clean_audit_context.get("strict_update"):
                    raise ValueError(message)
                logger.warning(message)
                continue
            if str(field.value) == replacement.strip():
                continue
            field.set_value(replacement.strip())
            self.axis_metadata[axis]["update_count"] += 1
            self.axis_metadata[axis]["last_updated_epoch"] = (
                int(epoch) if epoch is not None else None
            )
            support = self_batch_support.get(axis) or {}
            update_event = {
                "epoch": int(epoch) if epoch is not None else None,
                "signal_count": len(grouped[axis]),
                "task_ids": [
                    str(task_id) for task_id in task_ids_by_axis[axis]
                ],
            }
            if self.healthbench_self_batch_enabled:
                update_event.update({
                    "self_batch_signal_count": len(
                        contrasts_by_axis.get(axis, [])
                    ),
                    "self_batch_task_ids": list(support.get("task_ids") or []),
                    "self_batch_version_counts": dict(
                        support.get("version_counts") or {}
                    ),
                    "self_batch_spreads": dict(support.get("spreads") or {}),
                    "group_advantage_strengths": dict(
                        support.get("strengths") or {}
                    ),
                    "criterion_chars": len(replacement),
                })
            self.axis_metadata[axis].setdefault("update_events", []).append(
                update_event
            )
            changed_axes.append(axis)
            gradients[axis] = gradient

        if not changed_axes:
            if self.healthbench_group_advantage_td:
                self.last_group_update_status = "unchanged"
                self.last_group_update_reason = (
                    "missing_target_axis"
                    if missing_target_axes
                    else "unchanged_rendered_patch"
                )
            return False
        self._sync_axis_criterion()
        try:
            validate_healthbench_axis_criterion(self.criterion.value)
        except Exception:
            for axis, previous in axis_values_before.items():
                self.axis_variables[axis].set_value(previous)
            self._sync_axis_criterion()
            logger.warning(
                "Rolling back invalid axis criterion region=%s axes=%s",
                self.region_id,
                changed_axes,
                exc_info=True,
            )
            if self.healthbench_group_advantage_td:
                self.last_group_update_status = "unchanged"
                self.last_group_update_reason = "validation_rollback"
            return False
        self.version += 1
        gradient_payload = json.dumps(gradients, ensure_ascii=False, indent=2)
        self.update_history.append(gradient_payload)
        if self.audit_logger is not None:
            self.audit_logger.log_evolution(
                region_id=self.region_id,
                version_before=version_before,
                version_after=self.version,
                criterion_before=criterion_before,
                criterion_after=self.criterion.value,
                gradient=gradient_payload,
                context={
                    **clean_audit_context,
                    "task_ids_by_axis": dict(task_ids_by_axis),
                    "axis_signal_counts": {
                        axis: len(records) for axis, records in grouped.items()
                    },
                    "updated_axes": changed_axes,
                    "optimizer_missing_target_fallback_axes": optimizer_missing_targets,
                    "self_batch_support": self_batch_support,
                    "update_mechanism": (
                        "healthbench_epoch_group_advantage_textgrad"
                        if self.healthbench_group_advantage_td
                        else "healthbench_axis_self_batch_4"
                        if self.healthbench_self_batch_enabled
                        else "healthbench_axis_isolated_td_batch"
                    ),
                },
            )
        if self.healthbench_group_advantage_td:
            self.last_group_update_status = "changed"
            self.last_group_update_reason = "changed"
        return True

    def update(
        self,
        signals: Sequence[ValueSignal | TextualValueSignal],
        *,
        audit_context: Optional[Dict[str, Any]] = None,
    ) -> bool:
        if not signals:
            return False
        signal_text = "\n\n".join(
            json.dumps(signal.to_dict(), ensure_ascii=False) for signal in signals
        )
        user_prompt = gradient_prompt(self.criterion.value, signal_text)
        try:
            response = self.llm_provider.generate(
                [
                    {"role": "system", "content": GRADIENT_SYSTEM},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.0,
                **self._generation_kwargs(),
            )
        except Exception as exc:
            if self.audit_logger is not None:
                self.audit_logger.log_prompt(
                    prompt_type="textual_gradient",
                    system_prompt=GRADIENT_SYSTEM,
                    user_prompt=user_prompt,
                    response="",
                    region_id=self.region_id,
                    critic_version_before=self.version,
                    critic_version_after=self.version,
                    criterion_before=self.criterion.value,
                    criterion_after=self.criterion.value,
                    context={
                        **dict(audit_context or {}),
                        "task_ids": [signal.task_id for signal in signals],
                        "signal_count": len(signals),
                        "error_type": type(exc).__name__,
                        "error_message": str(exc),
                    },
                )
            raise
        parse_error: Optional[Exception] = None
        try:
            gradient = str(parse_json_object(response).get("gradient", "")).strip()
        except Exception as exc:
            gradient = ""
            parse_error = exc
        if self.audit_logger is not None:
            self.audit_logger.log_prompt(
                prompt_type="textual_gradient",
                system_prompt=GRADIENT_SYSTEM,
                user_prompt=user_prompt,
                response=response,
                region_id=self.region_id,
                critic_version_before=self.version,
                critic_version_after=self.version,
                criterion_before=self.criterion.value,
                criterion_after=self.criterion.value,
                gradient=gradient,
                context={
                    **dict(audit_context or {}),
                    "task_ids": [signal.task_id for signal in signals],
                    "signal_count": len(signals),
                },
            )
        if parse_error is not None:
            logger.warning(
                "Skipping malformed textual gradient for VPI region %s: %s",
                self.region_id,
                parse_error,
            )
            return False
        if not gradient:
            return False

        gradient_var = Variable(
            gradient,
            requires_grad=False,
            role_description=f"textual TD gradient for VPI region {self.region_id}",
        )
        self.criterion.gradients.add(gradient_var)
        # The gradient call has already distilled the batch. Avoid repeating raw
        # benchmark examples in the optimizer prompt, which encourages overfitting.
        self.criterion.gradients_context[gradient_var] = None
        previous = self.criterion.value
        version_before = self.version
        try:
            with self.engine.audit_context(
                prompt_type="textgrad_optimizer",
                region_id=self.region_id,
                critic_version_before=version_before,
                criterion_before=previous,
                gradient=gradient,
                **dict(audit_context or {}),
            ):
                self.optimizer.step()
        except Exception:
            logger.warning(
                "TextGrad optimizer step failed for VPI region %s",
                self.region_id,
                exc_info=True,
            )
            return False
        finally:
            self.optimizer.zero_grad()
        if self.criterion.value == previous:
            return False
        self.version += 1
        self.update_history.append(gradient)
        if self.audit_logger is not None:
            self.audit_logger.log_evolution(
                region_id=self.region_id,
                version_before=version_before,
                version_after=self.version,
                criterion_before=previous,
                criterion_after=self.criterion.value,
                gradient=gradient,
                context={
                    **dict(audit_context or {}),
                    "task_ids": [signal.task_id for signal in signals],
                },
            )
        return True

    def state_dict(self) -> Dict[str, Any]:
        state = {
            "region_id": self.region_id,
            "criterion": self.criterion.value,
            "version": self.version,
            "update_history": list(self.update_history),
            "rubric_visible": False,
        }
        if self.healthbench_axis_isolated_criterion:
            state.update({
                "criterion_schema": (
                    "healthbench_line_q_v1"
                    if self.healthbench_unified_textgrad_update
                    else "healthbench_axis_isolated_v1"
                ),
                "axis_fields": {
                    axis: variable.value for axis, variable in self.axis_variables.items()
                },
                "axis_metadata": self.axis_metadata,
            })
        return state

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        if self.healthbench_axis_isolated_criterion:
            expected_schema = (
                "healthbench_line_q_v1"
                if self.healthbench_unified_textgrad_update
                else "healthbench_axis_isolated_v1"
            )
            if state.get("criterion_schema") != expected_schema:
                raise ValueError(
                    f"Cannot resume criterion schema {state.get('criterion_schema')!r} "
                    f"into {expected_schema!r}"
                )
            fields = state.get("axis_fields") or {}
            metadata = state.get("axis_metadata") or {}
            if set(fields) != set(HEALTHBENCH_AXES):
                raise ValueError("axis-isolated snapshot has incomplete axis fields")
            for axis in HEALTHBENCH_AXES:
                field = str(fields[axis])
                self.axis_variables[axis].set_value(
                    _ensure_confidence_axis_field(field)
                    if (
                        self.healthbench_group_advantage_td
                        and not self.healthbench_unified_textgrad_update
                    )
                    else field
                )
                saved = metadata.get(axis) or {}
                saved_events = saved.get("update_events") or []
                self.axis_metadata[axis] = {
                    "update_count": int(saved.get("update_count", 0)),
                    "last_updated_epoch": saved.get("last_updated_epoch"),
                    "update_events": [
                        self._restore_axis_update_event(event)
                        for event in saved_events
                        if isinstance(event, dict)
                    ],
                }
            self._sync_axis_criterion()
            validate_healthbench_axis_criterion(self.criterion.value)
        else:
            if state.get("criterion_schema") in {
                "healthbench_axis_isolated_v1", "healthbench_line_q_v1"
            }:
                raise ValueError(
                    "Cannot resume an axis-isolated criterion into monolithic mode"
                )
            self.criterion.set_value(str(state["criterion"]))
        self.version = int(state.get("version", 0))
        self.update_history = list(state.get("update_history", []))

    @staticmethod
    def _restore_axis_update_event(event: Dict[str, Any]) -> Dict[str, Any]:
        restored = {
            "epoch": event.get("epoch"),
            "signal_count": int(event.get("signal_count", 0)),
            "task_ids": [
                str(task_id) for task_id in (event.get("task_ids") or [])
            ],
        }
        if "self_batch_signal_count" in event:
            restored.update({
                "self_batch_signal_count": int(
                    event.get("self_batch_signal_count", 0)
                ),
                "self_batch_task_ids": [
                    str(task_id)
                    for task_id in (event.get("self_batch_task_ids") or [])
                ],
                "self_batch_version_counts": {
                    str(task_id): int(count)
                    for task_id, count in dict(
                        event.get("self_batch_version_counts") or {}
                    ).items()
                },
                "self_batch_spreads": {
                    str(task_id): float(spread)
                    for task_id, spread in dict(
                        event.get("self_batch_spreads") or {}
                    ).items()
                },
                "criterion_chars": int(event.get("criterion_chars", 0)),
            })
        return restored
