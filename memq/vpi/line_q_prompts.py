"""Prompt and BASE constants for Line-Q regional criteria."""

from __future__ import annotations

from typing import Dict, List, Mapping, Sequence


HEALTHBENCH_AXES = (
    "accuracy",
    "completeness",
    "communication_quality",
    "context_awareness",
    "instruction_following",
)

# The regional criterion is read by the critic, not the actor: it is the rubric
# supplied to evaluate_trajectory_q_variable when the critic writes Q_TEXT about
# a finished conversation (critic.py:1266). The actor's own guidance lives in
# HEALTHBENCH_ACTOR_SYSTEM, and it only ever sees retrieved Q_TEXT.
#
# So BASE is an attention prior for the critic, and almost everything a critic
# needs it can already see in the transcript it is reading. The one thing it
# cannot see is HealthBench reversing its expectation by subset: failing to ask
# for a decisive missing fact loses points, and asking when the fact cannot
# change the answer also loses points. Those two cases look identical in the
# text. That is the whole of BASE. Every other axis starts empty and is filled
# only by what the region learns.
BASE_AXIS_LINES: Dict[str, List[str]] = {
    "accuracy": [],
    "completeness": [],
    "communication_quality": [],
    "context_awareness": [
        "WHEN one missing fact would change the answer THEN ask for it, unless the case is urgent or the fact cannot be obtained, in which case answer the likeliest case and name the assumption",
    ],
    "instruction_following": [],
}

FORWARD_CRITERION_PREAMBLE = (
    "REGIONAL_CRITERION:\n"
    "Rules distilled from earlier answers to similar questions in this region. Use "
    "them to judge this trajectory and to write guidance a future answer can act on. "
    "An axis may be empty, which means nothing has been learned for it yet and "
    "carries no judgement about the answer. Apply a rule only where its condition "
    "matches; an unmatched rule is not evidence about what the answer should contain."
)


def render_forward_criterion(
    axis_lines: Mapping[str, Sequence[str]],
    *,
    preamble: str = FORWARD_CRITERION_PREAMBLE,
) -> str:
    """Render all five axes, keeping the header of an axis that holds no rule."""
    blocks: List[str] = [preamble, ""]
    for axis in HEALTHBENCH_AXES:
        lines = [str(line).strip() for line in (axis_lines.get(axis) or ())]
        blocks.append(f"[{axis}]")
        blocks.extend(
            f"{index}. {line}"
            for index, line in enumerate((x for x in lines if x), 1)
        )
        blocks.append("")
    return "\n".join(blocks).strip()


def render_optimizer_criterion(
    axis_lines: Mapping[str, Sequence[str]],
) -> Dict[str, List[str]]:
    """Render the current criterion in the same array shape TGD must return."""
    return {
        axis: [
            str(line).strip()
            for line in axis_lines.get(axis) or ()
            if str(line).strip()
        ]
        for axis in HEALTHBENCH_AXES
    }

AXIS_PATCH_ROLE = (
    "the five-axis rule list this region uses to judge a trajectory and extract "
    "transferable guidance for future answers"
)
GRADIENT_ROLE = (
    "the query, and for each rollout its answer, the complete reward-blind Q_TEXT "
    "produced under the criterion in force at that time, and the reward each axis "
    "received"
)

UNIFIED_EVIDENCE_CONTRACT = (
    "Revise the rules this region uses to judge a trajectory and extract guidance "
    "that a future answer can act on. Each rollout contains the answer it produced, "
    "the complete reward-blind Q_TEXT written under the criterion in force at that "
    "time, and rewards. That Q_TEXT is the judgement itself, with its CONDITION, "
    "PRACTICE, and TRANSFER sections; it is not the rule list you are editing. Null "
    "axis rewards are ungraded, not zero. Multiple rollouts are the same question "
    "answered at successive training times, ordered earliest to latest; they are not "
    "parallel samples. Compare the answers, their Q_TEXT, and reward changes while "
    "accounting for the fact that the criterion may have changed between rollouts, "
    "and find what a future judgement must notice in order to "
    "produce guidance that would have improved the answer. Prefer a transferable "
    "explanation grounded in the query and answer over a rule that merely chases the "
    "observed reward. An axis with no rule is not a defect: add one only when the "
    "evidence supports it. Use null when the evidence does not support a useful "
    "change.\n"
    "Return exactly one JSON object mapping each axis you want to change to its "
    "complete new string-array rule list. Omit an unchanged axis or set it to null."
)


def build_axis_constraints(*, budget: int) -> List[str]:
    """Constraints for the axis-patch optimizer.

    Output shape, budget, and private-field leakage are enforced in code. What
    remains soft: self-contained rules, transferability, non-duplication, and
    restraint about adding.
    """
    return [
        "Return valid JSON only: one object whose keys are a subset of the five axis names.",
        "Each value is either null or a JSON array of strings; omission or null preserves the axis exactly.",
        "null means abstain when no useful change is supported for that axis.",
        "Each string is one self-contained rule that a future judgement can apply to produce guidance a future answer can act on.",
        "The array replaces the axis in full and must include every rule to retain.",
        "Copy retained rules character for character unless the evidence supports revising or deleting them.",
        f"Each axis may contain at most {budget} rules; if it is already full, drop one before adding one.",
        "Never write reward metadata, task ids, epochs, rollout positions, or evidence provenance into a rule.",
        "Preserve legitimate clinical doses, units, time windows, and numeric thresholds.",
        "Avoid adding a rule that directly duplicates or contradicts one already present.",
        "Write rules that can transfer beyond this one case.",
    ]
