"""Regional value critic whose only trainable object is a TextGrad Variable."""

from __future__ import annotations

import hashlib
import json
import logging
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from mrl_tg.automationbench_eval.reflection_diagnostics import (
    validate_reflection_diagnostics,
)
from mrl_tg.gdpval_eval.firewall import audit_no_rubric_leak, safe_td_feedback
from mrl_tg.providers.base import BaseLLM
from textgrad import Variable
from textgrad.autograd import FormattedLLMCall
from textgrad.optimizer import TGD

from .audit import VPIAuditLogger
from .prompts import (
    GDPVAL_Q_PACKET_INSTRUCTIONS,
    GDPVAL_Q_SYSTEM,
    GDPVAL_TD_SYSTEM,
    GRADIENT_SYSTEM,
    MEMORY_SCORE_SYSTEM,
    TEXTUAL_MEMORY_SYSTEM,
    TEXTUAL_TD_SYSTEM,
    TEXTUAL_VALUE_PACKET_INSTRUCTIONS,
    TEXTUAL_VALUE_SYSTEM,
    TRAJECTORY_GRADIENT_SYSTEM,
    TRAJECTORY_Q_PACKET_INSTRUCTIONS,
    TRAJECTORY_Q_SYSTEM,
    TRAJECTORY_TD_OUTPUT_INSTRUCTIONS,
    TRAJECTORY_TD_SYSTEM,
    VALUE_SYSTEM,
    gdpval_td_prompt,
    gradient_prompt,
    memory_score_prompt,
    textual_memory_prompt,
    textual_value_prompt,
    trajectory_direct_td_prompt,
    trajectory_gradient_prompt,
    value_prompt,
)
from .textgrad_engine import ProviderTextGradEngine

logger = logging.getLogger(__name__)

_LEGACY_TRAJECTORY_CRITERION_HEADINGS = (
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



AUTOMATIONBENCH_OPTIMIZER_SYSTEM_PROMPT = """
You continuously update a persistent task-local trajectory-value criterion.
Learn conservatively from repeated attempts of the same task: compare their
trajectories, Q_TEXT reasoning, scores, and the complete previous criterion
before deciding what the criterion has learned. Exact success and partial credit
are the authoritative training supervision: exact success determines complete
task completion, while partial credit diagnoses useful progress and remaining
gaps. Q_TEXT and the previous criterion are hypotheses, not labels. When they
conflict, follow the observed outcomes and use the trajectories to explain the
behavioral difference. Use a low learning rate: retain stable knowledge, avoid
reacting to incidental details, and follow the requested output format exactly.
""".strip()

AUTOMATIONBENCH_UNIFIED_EVIDENCE_CONTRACT = """
Update the current task-local criterion from same-task attempts listed oldest
to newest. Each attempt provides its public trajectory, a reward-supervised
Q_TEXT evaluated by the current pre-update criterion, exact success, and partial
credit. Historical collection-time Q_TEXT is retained for audit but is not an
optimizer input. Compare current Q_TEXT judgments and outcomes with the complete
previous criterion. Exact success determines whether an attempt completed the
whole task; partial credit identifies progress and remaining gaps. A
high-partial-credit exact failure is not a complete success. These outcomes are
the authoritative training supervision and must not be copied into Q_TEXT.
Q_TEXT and the previous criterion are hypotheses:
if either conflicts with observed outcomes, follow the outcomes and use the
trajectories only to explain why.
Retrieved memory bodies are absent.

For multiple attempts, establish their score ordering before editing. Learn
only clear, causal, reusable signals: what a higher-scoring attempt did better,
what a lower-scoring attempt did that higher-scoring attempts avoided, or which
prior assumption repeated evidence supports or contradicts. Never promote a
behavior solely because Q_TEXT calls it successful. Equal scores may still
provide evidence, but equality alone is not a reason to edit. Preserve stable
knowledge, use a low learning rate, and do not rewrite the criterion as a task
checklist. Completion and partial progress outweigh step count.

Return the complete concise criterion as plain text, without headings or
meta-commentary. Return it unchanged when no clear learning signal exists.
""".strip()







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
    "exact_success",
    "partial_credit",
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
    return (
        rf"(?im)^[ \t]*(?:\d+\.\s*)?(?:\*\*)?"
        rf"{re.escape(heading)}:(?:\*\*)?[ \t]*"
    )


def validate_trajectory_criterion(text: str) -> None:
    """Validate the legacy structured criterion used outside AutomationBench."""
    criterion = str(text).strip()
    missing = [
        heading
        for heading in _LEGACY_TRAJECTORY_CRITERION_HEADINGS
        if re.search(_heading_pattern(heading), criterion) is None
    ]
    if missing:
        raise ValueError(
            f"criterion is missing required headings: {', '.join(missing)}"
        )


def validate_automationbench_criterion(text: str) -> None:
    """AutomationBench criteria are deliberately unstructured; reject only emptiness."""
    if not str(text).strip():
        raise ValueError("AutomationBench criteria must not be empty")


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
        automationbench_unified_textgrad_update: bool = False,
        audit_logger: Optional[VPIAuditLogger] = None,
    ) -> None:
        self.region_id = int(region_id)
        self.llm_provider = llm_provider
        self.engine = engine
        self.disable_thinking = disable_thinking
        self.trajectory_q_mode = bool(trajectory_q_mode)
        self.textual_update_mode = str(textual_update_mode).lower()
        self.textual_feedback_mode = str(textual_feedback_mode).lower()
        self.automationbench_unified_textgrad_update = bool(
            automationbench_unified_textgrad_update
        )
        self.last_group_update_status = "idle"
        self.last_group_update_reason = "idle"
        self.last_unified_update: Dict[str, Any] = {
            "status": "idle",
            "reason": "idle",
        }
        rubric_feedback_modes = {
            "gdpval_rubric",
            "automationbench_public",
        }
        if self.textual_feedback_mode not in {"scalar_outcome", *rubric_feedback_modes}:
            raise ValueError(
                "textual_feedback_mode must be scalar_outcome, gdpval_rubric, "
                "or automationbench_public"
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
        if self.automationbench_unified_textgrad_update and not (
            self.textual_feedback_mode == "automationbench_public"
            and self.trajectory_q_mode
        ):
            raise ValueError(
                "automationbench_unified_textgrad_update requires trajectory-Q, "
                "and automationbench_public feedback"
            )
        self.audit_logger = audit_logger
        self.criterion = Variable(
            initial_dimensions,
            requires_grad=True,
            role_description=(
                "persistent task-local trajectory-value criterion"
                if self.automationbench_unified_textgrad_update
                else "value function evaluation criterion"
            ),
        )
        self.optimizer = None
        if not self.automationbench_unified_textgrad_update:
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
                    + ", ".join(_LEGACY_TRAJECTORY_CRITERION_HEADINGS)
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
            use_full_variable=self.automationbench_unified_textgrad_update,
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
        if not self.automationbench_unified_textgrad_update:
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
        q_system = (
            GDPVAL_Q_SYSTEM
            if self.textual_feedback_mode == "gdpval_rubric"
            else TRAJECTORY_Q_SYSTEM
        )
        self._trajectory_q_system = Variable(
            q_system,
            requires_grad=False,
            role_description="trajectory Q critic system prompt",
        )
        self._trajectory_q_call = FormattedLLMCall(
            engine=engine,
            format_string=(
                "User query:\n{query}\n\n"
                "Completed trajectory (post-hoc evaluator details are hidden):\n"
                "{trajectory}\n\n"
                "Exact completion label (authoritative training supervision; "
                "blank only when unavailable):\n{exact_success}\n\n"
                "Partial-credit score (authoritative training supervision; "
                "blank only when unavailable):\n{observed_reward}\n\n"
                "Previous Q_TEXT (blank for the first estimate):\n"
                "{previous_q_text}\n\n"
                "Task-local trajectory-value criterion:\n{criterion}\n\n"
                "{output_contract}"
            ),
            fields={
                "criterion": None,
                "previous_q_text": None,
                "exact_success": None,
                "observed_reward": None,
                "query": None,
                "trajectory": None,
                "output_contract": None,
            },
            system_prompt=self._trajectory_q_system,
        )
        if not self.automationbench_unified_textgrad_update:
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

    def _generation_kwargs(self) -> Dict[str, Any]:
        if not self.disable_thinking:
            return {}
        return {"extra_body": {"chat_template_kwargs": {"enable_thinking": False}}}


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
        previous_q_text: str = "",
        exact_success: Optional[bool] = None,
        observed_reward: Optional[float] = None,
        audit_context: Optional[Dict[str, Any]] = None,
    ) -> Variable:
        """Return one textual Q packet for a complete trajectory."""
        output_contract = (
            GDPVAL_Q_PACKET_INSTRUCTIONS
            if self.textual_feedback_mode == "gdpval_rubric"
            else TRAJECTORY_Q_PACKET_INSTRUCTIONS
        )
        inputs = {
            "criterion": self.criterion,
            "previous_q_text": Variable(
                str(previous_q_text or "").strip(),
                requires_grad=False,
                role_description=(
                    "previous trajectory Q_TEXT; blank on first estimate"
                ),
            ),
            "exact_success": Variable(
                "" if exact_success is None else str(bool(exact_success)).lower(),
                requires_grad=False,
                role_description=(
                    "exact task-completion label used as authoritative "
                    "training supervision"
                ),
            ),
            "observed_reward": Variable(
                "" if observed_reward is None else str(float(observed_reward)),
                requires_grad=False,
                role_description=(
                    "partial-credit score used as authoritative training supervision"
                ),
            ),
            "query": Variable(
                query,
                requires_grad=False,
                role_description="user query",
            ),
            "trajectory": Variable(
                trajectory,
                requires_grad=False,
                role_description="complete trajectory without post-hoc evaluator details",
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
            "exact_success_visible_to_critic": exact_success is not None,
            "partial_credit_visible_to_critic": observed_reward is not None,
            **dict(audit_context or {}),
        }
        with self.engine.audit_context(**context):
            return self._trajectory_q_call(
                inputs=inputs,
                response_role_description="textual Q for one complete trajectory",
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
            1 if self.textual_feedback_mode == "gdpval_rubric" else 2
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
            "response_summary": "",
        }
        self.last_unified_update = payload
        if error is not None:
            logger.warning(
                "Unified TextGrad update became a no-op "
                "region=%s task=%s epoch=%s type=%s: %s",
                self.region_id,
                payload["task_id"],
                payload["epoch"],
                payload["failure_type"],
                error,
            )
        return False

    def _automationbench_signal_rollout(
        self,
        signal: TextualValueSignal,
    ) -> Dict[str, Any]:
        outcome = (
            dict(signal.outcome_feedback)
            if isinstance(signal.outcome_feedback, dict)
            else {}
        )
        diagnostics = dict(outcome.get("reflection_diagnostics") or {})
        partial_credit = float(
            diagnostics.get(
                "partial_credit",
                outcome.get("clipped_score", signal.terminal_reward),
            )
        )
        exact_success = bool(
            outcome.get(
                "exact_success",
                diagnostics.get("exact_success", partial_credit >= 1.0),
            )
        )
        return {
            "trajectory": str(signal.trajectory),
            "q_text": str(signal.textual_value),
            "outcome": {
                "exact_success": exact_success,
                "partial_credit": partial_credit,
            },
        }

    def _automationbench_version_rollout(
        self,
        version: Dict[str, Any],
    ) -> Dict[str, Any]:
        q_current = str(version.get("q_current") or "").strip()
        q_version = int(version.get("q_current_critic_version", -1))
        if not q_current or q_version != self.version:
            raise ValueError(
                "Group TextGrad received a Q_TEXT that was not evaluated by "
                f"the current critic version (q={q_version}, critic={self.version})"
            )
        diagnostics = dict(version.get("reflection_diagnostics") or {})
        partial_credit = float(
            diagnostics.get("partial_credit", version.get("clipped_score", 0.0))
        )
        exact_success = bool(
            version.get(
                "exact_success",
                diagnostics.get("exact_success", partial_credit >= 1.0),
            )
        )
        return {
            "trajectory": str(version.get("response") or ""),
            "q_text": q_current,
            "outcome": {
                "exact_success": exact_success,
                "partial_credit": partial_credit,
            },
        }

    def _refresh_automationbench_group_q(
        self,
        version: Dict[str, Any],
        *,
        audit_context: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Evaluate a replayed trajectory Q under the current criterion version."""
        normalized = dict(version)
        legacy_q = str(normalized.get("q_text") or "").strip()
        collection_q = str(
            normalized.get("q_at_collection") or legacy_q
        ).strip()
        current_q = str(normalized.get("q_current") or collection_q).strip()
        collection_version = int(
            normalized.get("q_at_collection_critic_version", -1)
        )
        current_version = int(
            normalized.get("q_current_critic_version", collection_version)
        )
        normalized.update({
            "q_at_collection": collection_q,
            "q_at_collection_critic_version": collection_version,
            "q_current": current_q,
            "q_current_critic_version": current_version,
        })
        normalized.pop("q_text", None)
        if current_q and current_version == self.version:
            version.clear()
            version.update(normalized)
            return normalized

        packet = self.evaluate_trajectory_q_variable(
            str(normalized.get("query") or ""),
            str(normalized.get("response") or ""),
            previous_q_text=current_q or collection_q,
            exact_success=bool(
                normalized.get(
                    "exact_success",
                    dict(normalized.get("reflection_diagnostics") or {}).get(
                        "exact_success",
                        float(normalized.get("clipped_score", 0.0)) >= 1.0,
                    ),
                )
            ),
            observed_reward=float(normalized.get("clipped_score", 0.0)),
            audit_context={
                **audit_context,
                "phase": "group_replay_q_refresh",
                "trajectory_epoch": int(normalized.get("epoch", -1)),
                "q_at_collection_critic_version": collection_version,
                "previous_q_current_critic_version": current_version,
                "reward_visible_to_critic": True,
                "retrieved_memories_visible_to_critic": False,
            },
        )
        normalized.update({
            "q_current": str(packet.value).strip(),
            "q_current_critic_version": int(self.version),
        })
        version.clear()
        version.update(normalized)
        return normalized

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
        group_q_refresh_count = 0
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
            group_q_refresh_count = sum(
                not str(item.get("q_current") or "").strip()
                or int(item.get("q_current_critic_version", -1)) != self.version
                for item in ordered
            )
            ordered = [
                self._refresh_automationbench_group_q(
                    item,
                    audit_context=context,
                )
                for item in ordered
            ]
            query = str(ordered[-1].get("query") or "")
            rollouts = [
                self._automationbench_version_rollout(item)
                for item in ordered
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
            "group_q_refresh_count": group_q_refresh_count,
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
                group_q_refresh_count=group_q_refresh_count,
                **context,
            ):
                self.textual_optimizer.step()
            validate_automationbench_criterion(str(self.criterion.value))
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
                    "group_q_refresh_count": group_q_refresh_count,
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
                    1 if self.textual_feedback_mode == "gdpval_rubric" else 2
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
                1 if self.textual_feedback_mode == "gdpval_rubric" else 2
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
        return False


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
        return state

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self.criterion.set_value(str(state["criterion"]))
        self.version = int(state.get("version", 0))
        self.update_history = list(state.get("update_history", []))
