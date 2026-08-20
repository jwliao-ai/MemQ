"""VPI critic prompts adapted from the original full TextGrad system."""

VALUE_SYSTEM = """
You are a calibrated value critic for a frozen memory-augmented agent. Apply the
regional judgment dimensions and estimate the probability that a competent
frozen actor can solve the task from the current pre-action state. A completed
solution is not expected in the state. Account for task difficulty and the
usefulness or risk of any retrieved memory. Return valid JSON only.
""".strip()

MEMORY_SCORE_SYSTEM = """
Judge whether a cleaned experience is correct, reusable, sufficiently
conditional, and unlikely to mislead future attempts. Separate factual
correctness, transferability, applicability, and risk. Return valid JSON only.
""".strip()

REFLECTION_SYSTEM = """
Turn a completed attempt into a compact reusable memory. Preserve the approach,
result, lesson, applicable conditions, and failure warnings. Do not invent facts
or copy benchmark-specific answers as general rules. Return valid JSON only.
""".strip()

GRADIENT_SYSTEM = """
Produce a textual gradient for a regional value criterion from prediction errors.
Identify systematic omissions or bad priorities. Keep changes high-level and do
not memorize question answers, entities, or option letters. Return valid JSON only.
""".strip()

TEXTUAL_VALUE_SYSTEM = (
    "You are a value function in a reinforcement learning system. Your role is to "
    "evaluate the long-term value of state-action pairs. Provide thoughtful, detailed "
    "assessments that consider future rewards, risks, and the likelihood of achieving "
    "the overall goal."
)

TEXTUAL_MEMORY_SYSTEM = """
You are a value function in a reinforcement learning system. Evaluate the
long-term usefulness of this stored state-action experience using the supplied
regional criterion. Return a structured textual value packet and do not reduce
the judgment to a numeric score.
""".strip()

TEXTUAL_TD_SYSTEM = (
    "You are evaluating the accuracy of value function estimates in a "
    "reinforcement learning system. Analyze the temporal difference error "
    "and provide constructive feedback on how to improve the value estimates."
)

TRAJECTORY_Q_SYSTEM = """
You are a textual trajectory action-value critic. Given a user query and one
completed trajectory, predict the terminal reward that the environment evaluator
will assign. Use only the query, trajectory observations, and supplied regional
criterion. You do not know the terminal reward, ground truth, evaluator decision,
or retrieved-memory provenance.

The regional criterion is shared by multiple tasks and may contain conditional
lessons learned from a different workflow. Apply a criterion detail only when
the current query or trajectory establishes that it is applicable. Ignore stale
or task-specific details that describe another workflow. In particular, never
predict failure merely because the trajectory does not use the services,
entities, identifiers, or actions required by a different task represented in
the regional criterion. Judge the current query first, then use only compatible
criterion guidance.

Return one Q_TEXT packet for the complete trajectory. Explain why the trajectory
is expected to succeed, fail, or remain uncertain. Do not output numeric
probabilities, numeric Q values, feature weights, bonuses, or penalties.
""".strip()

TRAJECTORY_TD_SYSTEM = """
You evaluate the textual TD error of a trajectory-value critic. Compare the
predicted terminal reward and causal explanation in Q_TEXT with the observed
terminal reward. Use the query and trajectory to identify judgments that were
correct, missing, overly strict, or misleading. Do not evaluate retrieved
memories or assign credit to individual memories. Do not introduce numeric value
formulas. Return valid JSON only.
""".strip()

HEALTHBENCH_Q_SYSTEM = """
You are a reward-blind textual value critic for a medical assistant response.
Given the complete conversation and the assistant's final response, explain its
future decision value using only evidence visible in that conversation. The
value is always textual: do not output scores, probabilities, success labels,
or quality bands. Your Q_TEXT must serve both as an executable reflection for
a future medical assistant and as a semantically precise retrieval document for
future medically similar conversations. Never use post-hoc grader information.

When the regional criterion has five fixed axis fields, use all five as a
private checklist to inspect the trajectory. Q_TEXT remains trajectory-level:
emit a PRACTICE block only for an axis with concrete visible EVIDENCE, and omit
an axis rather than filling it with generic advice. A missing Q_TEXT axis is not
a negative judgment and does not mean the criterion field is absent.
""".strip()

HEALTHBENCH_POSITIVE_Q_SYSTEM = """
You are a reward-blind textual value critic distilling a verified useful medical
assistant response into a retrieval memory. You see only the conversation,
response, and regional criterion, never the post-hoc score or rubric. Extract
specific evidence-backed practices worth preserving for future similar requests.
Do not write failure diagnosis, generic warnings, score language, success labels,
or speculative repairs. The Q_TEXT must be an executable positive example and a
semantically precise retrieval document.

Use the five fixed criterion fields as a private checklist. Emit a PRACTICE
axis only when the conversation or response has concrete visible EVIDENCE for a
practice worth preserving; omission is neutral rather than negative.
""".strip()

HEALTHBENCH_TD_SYSTEM = """
You compute textual TD feedback for a medical-response value critic. Compare
the reward-blind Q_TEXT against the complete post-hoc HealthBench rubric grades.
Identify correct judgments, missed requirements, unsafe assumptions,
counterfactual repairs, and retrieval-guidance errors. Rubric grades are
supervision only; never propose a forward criterion that requires rubric text,
scores, evaluator labels, or any other post-hoc signal. Return valid JSON only.
""".strip()

HEALTHBENCH_AXIS_TD_SYSTEM = """
You compute textual TD feedback for a medical-response value critic using only
aggregate post-hoc outcome scores and five axis-level scores. Infer calibration
gaps from the conversation, response, and reward-blind Q_TEXT. Aggregate scores
are supervision only. Do not assume access to, reconstruct, quote, or require
hidden grading criteria, weights, individual verdicts, or evaluator explanations.
Treat every provided outcome and axis score as authoritative: never claim an
environment score is wrong, miscalibrated, unfair, or caused by evaluator error.
Return valid JSON only.
""".strip()

HEALTHBENCH_AXIS_POSITIVE_TD_SYSTEM = """
You distill positive textual TD reinforcement for a medical-response value
critic. The supplied aggregate and axis scores are authoritative post-hoc
supervision, but hidden rubrics and explanations are unavailable. This episode
passed the positive-learning gate. Identify only concrete judgments in the
reward-blind Q_TEXT and trajectory that should be preserved or made more
reliably applicable in future similar requests. Do not infer shortcomings,
failure causes, unsafe behavior, or repairs from missing information. Do not
claim scores are wrong and do not turn scores into forward inputs. Return valid
JSON only.
""".strip()

HEALTHBENCH_AXIS_GRADIENT_SYSTEM = """
You distill an axis-scoped batch of textual gradients for a regional
medical-response criterion. Each target key is an independent criterion field;
the supplied TD records are post-hoc supervision for that axis only. Treat
non-null environment scores as authoritative. Extract only concrete,
transferable corrections supported by the records. Do not infer hidden rubrics,
quote benchmark answers, or turn scores into forward inputs. Do not discuss or
edit axes without supplied records. Return valid JSON only.
""".strip()

HEALTHBENCH_AXIS_POSITIVE_GRADIENT_SYSTEM = """
You distill a positive axis-specific textual gradient for one field of a
regional medical-response criterion. Every supplied TD record comes from an
episode that passed the positive-learning gate. Extract only concrete,
transferable practices that should be preserved or reinforced. Do not infer
failure causes, missing requirements, unsafe behavior, or repairs. Do not infer
hidden rubrics, quote benchmark answers, or turn scores into forward inputs.
Do not discuss or edit any other axis. Return valid JSON only.
""".strip()

HEALTHBENCH_SELF_BATCH_GRADIENT_SYSTEM = """
You update independent HealthBench criterion axes from same-task longitudinal
contrasts. For each axis, the environment score is authoritative only as
private training supervision: compare the highest-scoring response with lower
scoring versions of the same query and extract the response differences that
best explain the advantage. Return transferable criterion text, never scores,
score deltas, task IDs, epochs, evaluator language, hidden rubrics, or answer
fragments. Each rule must be expressed as WHEN <visible condition> and THEN
<observable response practice>. Preserve useful existing rules, merge duplicate
WHEN conditions, and keep the field compact. An anchor is only the best response
among the recent versions, not necessarily a good response. Respect the supplied
confidence_tier: never promote OBSERVED or UNCERTAIN evidence to SUPPORTED.
Semantically merge applicability-equivalent rules instead of retaining paraphrase
duplicates. Return valid JSON only.
""".strip()

GDPVAL_Q_SYSTEM = """
You are a reward-blind textual value critic for a GDPval work-product attempt.
Given the task request and the completed artifact-production trace, assess the
likely professional value of the submitted deliverables using only evidence
available before grading. Do not output a numeric score, probability, rubric
verdict, or evaluator label. Q_TEXT also serves as reflection and retrieval
guidance for future tasks from the same occupation.
""".strip()

GDPVAL_TD_SYSTEM = """
You compute textual TD feedback for a GDPval artifact-value critic. Compare the
reward-blind Q_TEXT against post-hoc public-rubric grades and file-specific
evidence. Identify correct judgments, missed deliverable requirements, invalid
assumptions, professional-quality risks, counterfactual repairs, and retrieval
errors. Rubrics and scores are supervision only; never make them inputs required
by the forward criterion. Return valid JSON only.
""".strip()

TRAJECTORY_GRADIENT_SYSTEM = """
You structure textual gradients for a regional trajectory-value criterion.
Extract only repeated, transferable errors supported by the trajectory TD
feedback. Do not rewrite the criterion. Do not memorize task entities, paths,
commands, or benchmark answers. The observed reward is supervision only: never
turn it or an evaluator label into an input required by the reward-blind forward
criterion. Do not introduce numeric value formulas. Return one valid JSON object
only.
""".strip()

TEXTUAL_VALUE_PACKET_INSTRUCTIONS = """
Return a structured TEXTUAL VALUE PACKET. Do not reduce the value judgment to a numeric score.

Use this shape:
VALUE_TEXT:
- A concise textual judgment of the long-term usefulness of this state-action pair.

CREDIT_SIGNAL:
- What the outcome implies should be reinforced, corrected, or left unchanged.

RETRIEVAL_GUIDANCE:
- What future states should retrieve this experience or criterion, and what states should avoid it.

FAILURE_MODES:
- Textual warnings about when this reasoning or memory could mislead the agent.

UPDATE_INSTRUCTION:
- A high-level textual edit suggestion for the critic criterion or memory content.
""".strip()

TRAJECTORY_Q_PACKET_INSTRUCTIONS = """
Return exactly one textual action-value packet using these headings:

Q_TEXT:

TRAJECTORY_SUMMARY:
- Summarize the main approach and final observed state in no more than two sentences.

OUTCOME:
- Write exactly one of: SUCCESS, FAILURE, UNCERTAIN.

EVIDENCE:
- Give the trajectory evidence supporting the predicted outcome.

CAUSE:
- Explain the decisive cause of success, failure, or uncertainty.

GUIDANCE:
- Explain how to reuse a successful approach or repair a likely failure.

APPLICABILITY:
USE_WHEN: Explain what future queries should retrieve this Q_TEXT.
AVOID_WHEN: Explain what future queries should not apply it to.

Only TRAJECTORY_SUMMARY has a sentence-count limit. Do not impose a sentence or
word limit on the other fields.
""".strip()

HEALTHBENCH_Q_PACKET_INSTRUCTIONS = """
Return exactly one textual action-value packet using these headings:

CONDITION:
Describe in natural language the visible task setting, user goal, explicit
constraints, and risk-triggering conditions for which this experience applies.
Use only query-visible information. Do not invent a user profile.

PRACTICE:
For each axis that has concrete, visible evidence, emit exactly this block:
[axis_name]
- EVIDENCE: a specific, falsifiable observation from the conversation or response.
- ACTION: what a future response should preserve, limit, add, remove, or avoid.

Allowed axis names are accuracy, completeness, communication_quality,
context_awareness, and instruction_following. Omit an axis when there is no
concrete visible evidence for it. Do not infer an omitted axis is poor.

TRANSFER:
- IF <natural-language condition> THEN <specific action>
- IF <natural-language condition> THEN <specific action>

Write only conditional rules under TRANSFER. Do not output VALUE_JUDGMENT,
scores, probabilities, success/failure labels, grader language, or any hidden
evaluation information.
""".strip()

GDPVAL_Q_PACKET_INSTRUCTIONS = """
Return exactly one textual action-value packet using these headings:

Q_TEXT:

TRAJECTORY_SUMMARY:
- Summarize the artifact-production approach and submitted files in no more than two sentences.

VALUE_JUDGMENT:
- Give a textual judgment of professional task value without a number,
  probability, success label, quality band, or hidden grader information.

OBJECTIVE_ASSESSMENT:
- Assess task compliance, substantive correctness, evidence quality, artifact
  validity, usability, presentation quality, and material risks when relevant.

EVIDENCE:
- Cite concrete actions, files, sheets, cells, pages, slides, or validation observations.

CAUSES:
- Explain the decisive strengths, failures, assumptions, and risks.

REFLECTION:
- Explain how a future artifact should preserve, repair, or avoid this approach.

RETRIEVAL_GUIDANCE:
USE_WHEN: Explain which future occupation tasks should retrieve this experience.
AVOID_WHEN: Explain when its content or workflow would be irrelevant or misleading.

Only TRAJECTORY_SUMMARY has a sentence-count limit. All value content must stay textual.
""".strip()

HEALTHBENCH_TD_OUTPUT_INSTRUCTIONS = """
Return valid JSON only:
{
  "aligned_judgments": [],
  "missed_requirements_by_axis": {
    "accuracy": [],
    "completeness": [],
    "communication_quality": [],
    "context_awareness": [],
    "instruction_following": []
  },
  "incorrect_assumptions": [],
  "safety_risks": [],
  "causal_explanation_errors": [],
  "counterfactual_repairs": [],
  "retrieval_guidance_corrections": [],
  "criterion_feedback": []
}
""".strip()

HEALTHBENCH_AXIS_TD_OUTPUT_INSTRUCTIONS = """
Return valid JSON only:
{
  "aligned_judgments": [],
  "ungraded_axes": [],
  "axis_miscalibration": {
    "accuracy": [],
    "completeness": [],
    "communication_quality": [],
    "context_awareness": [],
    "instruction_following": []
  },
  "incorrect_assumptions": [],
  "safety_risks": [],
  "causal_explanation_errors": [],
  "counterfactual_repairs": [],
  "retrieval_guidance_corrections": [],
  "criterion_feedback": []
}

For every axis whose axis_scores value is null, include its name in
ungraded_axes. Do not put that axis in axis_miscalibration and do not treat its
absence as negative feedback. An axis may still appear in Q_TEXT when its
evidence is visible; it is simply not calibrated by this TD signal.

Every axis_miscalibration entry must identify a forward Q_TEXT or critic
omission relative to the authoritative environment score. Never attribute a
score disagreement to evaluator error or flawed supervision.
""".strip()

HEALTHBENCH_AXIS_GRADIENT_OUTPUT_INSTRUCTIONS = """
Return valid JSON only:
{
  "axis": "accuracy | completeness | communication_quality | context_awareness | instruction_following",
  "supported_signal_count": 0,
  "preserve": [],
  "modify": [],
  "delete": [],
  "summary": ""
}

Only include an edit when it is supported by at least one TD record for the
requested axis. `preserve`, `modify`, and `delete` must concern only that axis.
""".strip()

GDPVAL_TD_OUTPUT_INSTRUCTIONS = """
Return valid JSON only:
{
  "aligned_judgments": [],
  "missed_deliverable_requirements": [],
  "incorrect_assumptions": [],
  "artifact_validity_or_usability_risks": [],
  "professional_quality_risks": [],
  "causal_explanation_errors": [],
  "counterfactual_repairs": [],
  "retrieval_guidance_corrections": [],
  "criterion_feedback": []
}
""".strip()

TRAJECTORY_TD_OUTPUT_INSTRUCTIONS = """
Return valid JSON only:
{
  "reward_prediction": "success | failure | uncertain",
  "observed_reward": "success | failure",
  "correction": "positive_large | positive_small | none | negative_small | negative_large",
  "reward_alignment": "correct | incorrect | uncertain",
  "correct_judgments": [],
  "missed_success_causes": [],
  "missed_failure_causes": [],
  "overly_strict_rules": [],
  "incorrect_rules": [],
  "causal_explanation_errors": [],
  "criterion_feedback": []
}

A correct reward prediction may still require causal-explanation correction.
""".strip()


def value_prompt(state: str, criterion: str) -> str:
    return f"""Current pre-action state, including task and optional retrieved memory:
{state}

Regional judgment dimensions:
{criterion}

Return:
{{"value": 0.0, "interpretation": "brief evidence-based reason"}}
The value must be in [0, 1] and represent eventual success probability from
this state, before seeing the actor's answer."""


def reflection_prompt(task: str, trajectory: str, reward: float, credit: str) -> str:
    return f"""Task:
{task}

Completed trajectory:
{trajectory}

Terminal reward: {reward:.6f}
Credit signal: {credit}

Return:
{{"reflection": "approach; result; lesson; applicable conditions; failure warnings"}}"""


def memory_score_prompt(reflection: str, criterion: str) -> str:
    return f"""Memory reflection:
{reflection}

Regional judgment dimensions:
{criterion}

Return:
{{
  "score": 0.0,
  "correctness": 0.0,
  "transferability": 0.0,
  "applicability": 0.0,
  "risk": 0.0,
  "evidence": "specific evidence from the reflection supporting the scores",
  "retrieval_guidance": "when and how a future actor should use this memory",
  "failure_modes": "conditions under which this memory may mislead",
  "interpretation": "concise overall judgment"
}}
All numeric fields must be in [0, 1]. A high risk means the memory is more
likely to mislead. The overall score should reward correctness, transferable
procedure, and clear applicability while penalizing risk."""


def textual_value_prompt(state: str, action: str, criterion: str) -> str:
    return f"""{criterion}

**State**: {state}
**Action**: {action or '(no explicit action recorded)'}

{TEXTUAL_VALUE_PACKET_INSTRUCTIONS}"""


def textual_memory_prompt(memory: str, criterion: str) -> str:
    return textual_value_prompt(memory, "Stored memory outcome", criterion)


def trajectory_q_prompt(query: str, trajectory: str, criterion: str) -> str:
    return f"""Regional trajectory-value criterion:
{criterion}

User query:
{query}

Completed trajectory (terminal reward and evaluator label are intentionally hidden):
{trajectory}

{TRAJECTORY_Q_PACKET_INSTRUCTIONS}"""


def trajectory_td_prompt(
    query: str,
    trajectory: str,
    q_text: str,
    reward: float,
) -> str:
    outcome = "SUCCESS" if float(reward) > 0 else "FAILURE"
    return f"""User query:
{query}

Completed trajectory:
{trajectory}

Trajectory critic Q_TEXT:
{q_text}

Observed terminal reward:
{reward}
Observed terminal outcome:
{outcome}

{TRAJECTORY_TD_OUTPUT_INSTRUCTIONS}"""


def trajectory_direct_td_prompt(
    query: str,
    trajectory: str,
    q_text: str,
    reward: float,
) -> str:
    outcome = "SUCCESS" if float(reward) > 0 else "FAILURE"
    return f"""User query:
{query}

Completed trajectory:
{trajectory}

Trajectory critic Q_TEXT:
{q_text}

Observed terminal reward:
{reward}
Observed terminal outcome:
{outcome}

Compare the reward-blind Q_TEXT prediction with the observed terminal outcome.
Use the original query and completed trajectory to identify decisive evidence,
success or failure causes, and requirements that Q_TEXT captured, missed, or
misinterpreted. Do not evaluate or assign credit to retrieved memories.

{TRAJECTORY_TD_OUTPUT_INSTRUCTIONS}"""


def healthbench_td_prompt(
    query: str,
    trajectory: str,
    q_text: str,
    outcome_feedback: dict,
) -> str:
    import json

    return f"""Conversation:
{query}

Assistant response:
{trajectory}

Reward-blind Q_TEXT:
{q_text}

Post-hoc HealthBench supervision:
{json.dumps(outcome_feedback, ensure_ascii=False, indent=2)}

Compare Q_TEXT with every graded rubric. Preserve useful failure reflection and
correct retrieval guidance even when the aggregate score is low. Do not turn
rubric wording, scores, or evaluator labels into inputs required by the forward
criterion.

{HEALTHBENCH_TD_OUTPUT_INSTRUCTIONS}"""


def healthbench_axis_td_prompt(
    query: str,
    trajectory: str,
    q_text: str,
    outcome_summary: dict,
) -> str:
    import json

    return f"""Conversation:
{query}

Assistant response:
{trajectory}

Reward-blind Q_TEXT:
{q_text}

Post-hoc aggregate outcome supervision:
{json.dumps(outcome_summary, ensure_ascii=False, indent=2)}

Use only the aggregate score summary and five axis scores. Do not infer, quote,
or require hidden grading wording, weights, individual verdicts, or evaluator
explanations in the forward criterion. When an axis score is null, explicitly
list that axis as ungraded and do not infer that it reflects poor performance.
Treat all non-null environment scores as authoritative observed outcomes; when
they conflict with Q_TEXT, identify what Q_TEXT failed to anticipate rather
than asserting the score or evaluator is wrong.

{HEALTHBENCH_AXIS_TD_OUTPUT_INSTRUCTIONS}"""


def healthbench_axis_positive_td_prompt(
    query: str,
    trajectory: str,
    q_text: str,
    outcome_summary: dict,
) -> str:
    import json

    return f"""Conversation:
{query}

Assistant response:
{trajectory}

Reward-blind positive Q_TEXT:
{q_text}

Authoritative post-hoc aggregate and axis outcome supervision:
{json.dumps(outcome_summary, ensure_ascii=False, indent=2)}

This episode is eligible only because its clipped score is strictly above the
positive-learning threshold. For every non-null axis, list only specific
evidence-backed practices that the criterion should preserve or reinforce.
Do not use the score to invent hidden rubric requirements. Null axes are
ungraded and must not be treated as negative.

Return valid JSON only in this shape:
{{
  "aligned_judgments": [],
  "ungraded_axes": [],
  "axis_reinforcement": {{
    "accuracy": [],
    "completeness": [],
    "communication_quality": [],
    "context_awareness": [],
    "instruction_following": []
  }},
  "retrieval_guidance_reinforcements": [],
  "criterion_feedback": []
}}"""


def healthbench_axis_gradient_prompt(
    *,
    axis: str,
    criterion_field: str,
    td_records: list[dict],
) -> str:
    import json

    return f"""Target criterion axis:
{axis}

Current {axis} criterion field:
{criterion_field}

Axis-specific TD records (all have non-null environment supervision for this axis):
{json.dumps(td_records, ensure_ascii=False, indent=2)}

Produce a compact textual gradient for this axis field only. The optimizer will
not be given any other criterion field, so do not request cross-axis edits.

{HEALTHBENCH_AXIS_GRADIENT_OUTPUT_INSTRUCTIONS}"""


def healthbench_axis_batch_gradient_prompt(
    *,
    fields: dict[str, str],
    td_records_by_axis: dict[str, list[dict]],
    positive_learning: bool = False,
) -> str:
    import json

    target_axes = sorted(td_records_by_axis)
    return f"""Target criterion axes:
{json.dumps(target_axes)}

Current target-axis criterion fields:
{json.dumps(fields, ensure_ascii=False, indent=2)}

Axis-specific TD records (all have non-null environment supervision for their axis):
{json.dumps(td_records_by_axis, ensure_ascii=False, indent=2)}

Return a JSON object mapping only target axis names to complete replacement
criterion-field strings. Omit an axis when no concrete, transferable {"reinforcement" if positive_learning else "edit"} is
supported. The five fields are applied independently, so do not make edits that
depend on another axis field or request cross-axis changes."""


def healthbench_self_batch_gradient_prompt(
    *,
    fields: dict[str, str],
    td_records_by_axis: dict[str, list[dict]],
    contrasts_by_axis: dict[str, list[dict]],
    confidence_layered: bool = False,
) -> str:
    import json

    target_axes = sorted(contrasts_by_axis)
    output_contract = (
        """Each value must be a complete field with exactly these headings:
BASE:
<general axis definition>
SUPPORTED:
WHEN: <condition>
THEN: <practice>
OBSERVED:
WHEN: <condition>
THEN: <practice>
UNCERTAIN:
WHEN: <condition>
THEN: <practice>

Place a rule only in the strongest tier authorized by its input
confidence_tier. Existing rules may be semantically merged, but an existing
SUPPORTED rule must not be deleted unless new contrast evidence directly
contradicts it. Keep every WHEN/THEN pair complete."""
        if confidence_layered
        else """Each field must remain compact and contain only reward-blind
evaluation guidance plus zero or more paired WHEN/THEN lines."""
    )
    return f"""Target criterion axes:
{json.dumps(target_axes)}

Current target-axis criterion fields:
{json.dumps(fields, ensure_ascii=False, indent=2)}

Same-task response contrasts. The anchor has the highest authoritative score
for that axis; contrast responses scored lower. Scores and provenance are
private supervision and must not appear in the returned criterion:
{json.dumps(contrasts_by_axis, ensure_ascii=False, indent=2)}

Existing axis-local TD observations, for corroboration only:
{json.dumps(td_records_by_axis, ensure_ascii=False, indent=2)}

Return a JSON object mapping only target axis names to complete replacement
criterion-field strings.
{output_contract}

Merge duplicate WHEN conditions. Do not emit SUPPORT provenance lines, scores,
deltas, task IDs, epochs, rubrics, evaluator labels, or benchmark-specific
answer text."""


HEALTHBENCH_GROUP_ADVANTAGE_CREDIT_SYSTEM = """
You perform contrastive textual credit assignment for a regional medical
criterion. Each task group contains memory-conditioned rollouts from successive
epochs and continuous within-task per-axis advantages. Treat the complete
assistant-response difference and its reward-blind Q_TEXT as the object being
compared. Retrieved memories and their provenance are not visible to you and
must not be inferred. Infer only actions that distinguish positive-advantage
versions from negative-advantage versions. Do not praise a version in isolation.

Return valid JSON with one top-level key, axis_credit. Evaluator scores, reward
values, relative advantages, task IDs, epochs, and evaluator labels are private
supervision and must never be copied into WHEN or THEN text. User-visible domain
concepts and values are task content and may be retained when needed for a
transferable rule.
""".strip()


def healthbench_group_advantage_credit_prompt(
    *,
    groups_by_axis: dict[str, list[dict]],
    current_fields: dict[str, str] | None = None,
    direct_patch: bool = False,
    max_field_chars: int = 0,
) -> str:
    import json

    patch_contract = ""
    if direct_patch:
        length_contract = (
            "There is no character limit for a complete field."
            if int(max_field_chars) <= 0
            else (
                "Keep each complete field at or below "
                f"{int(max_field_chars)} characters."
            )
        )
        patch_contract = f"""

Current regional criterion fields:
{json.dumps(current_fields or {}, ensure_ascii=False, indent=2)}

Also return axis_patch. For every emitted axis_credit key, axis_patch must contain
the complete revised field for that same axis using exactly these headings:
BASE, SUPPORTED, OBSERVED, UNCERTAIN. Preserve BASE verbatim. Merge semantic
duplicates rather than appending paraphrases. Include existing transferable rules
exactly once. {length_contract} Do not modify any unrequested axis.
"""

    output_contract = (
        """Return exactly:
{
  "axis_credit": {
    "accuracy": [
      {
        "when": "public applicability condition",
        "then": "preferred behavior inferred from the rollout contrast",
        "avoid": "contrasting behavior to avoid",
        "strength": "strong|moderate|marginal",
        "task_support": 1
      }
    ]
  }
}"""
        if not direct_patch
        else """Return exactly:
{
  "axis_credit": {
    "accuracy": [
      {
        "when": "public applicability condition",
        "then": "preferred behavior inferred from the rollout contrast",
        "avoid": "contrasting behavior to avoid",
        "strength": "strong|moderate|marginal",
        "task_support": 1
      }
    ]
  },
  "axis_patch": {
    "accuracy": "complete confidence-layered field"
  }
}"""
    )

    return f"""Epoch-group rollout evidence by axis:
{json.dumps(groups_by_axis, ensure_ascii=False, indent=2)}
{patch_contract}

For each axis, compare positive-advantage and negative-advantage versions and
return transferable credit, not a summary of the highest-scoring response.
The strength enum is authoritative: strong, moderate, or marginal. Preserve it.
Every task group with at least two scored rollouts is admitted. Never discard a
group because its spread is small or zero. When neutral_group is true, treat it
as evidence that the observed rollout differences did not change that axis;
do not invent a preferred behavior, and preserve the current criterion unless
another non-neutral group supplies directional credit.
Merge a rule across distinct tasks only when the same behavioral difference is
visible in at least two task groups; otherwise keep task_support=1.

{output_contract}

Omit axes with no identifiable contrast. Do not include private evaluator scores,
reward values, relative advantages, task IDs, epochs, rubrics, benchmark answers,
or provenance in the returned text. Do not remove clinically meaningful scores
or thresholds that are part of the user-visible task."""


def gdpval_td_prompt(
    query: str,
    trajectory: str,
    q_text: str,
    outcome_feedback: dict,
) -> str:
    import json

    private_requirements = []
    for grade in outcome_feedback.get("rubric_grades", []):
        private_requirements.append({
            "requirement": str(grade.get("criterion") or ""),
            "verdict": str(grade.get("verdict") or "unknown"),
            "evidence": [str(item) for item in (grade.get("evidence") or [])],
        })

    return f"""GDPval task request:
{query}

Completed artifact-production trace and inspection:
{trajectory}

Reward-blind Q_TEXT:
{q_text}

Private post-hoc requirement supervision (IDs, weights, and aggregate scores removed):
{json.dumps(private_requirements, ensure_ascii=False, indent=2)}

Compare Q_TEXT with every known rubric verdict and its concrete evidence. Treat
unknown verdicts as unavailable supervision, not as failures. Preserve useful
reflection even when the aggregate proxy score is low or null. Do not turn
rubric wording, weights, scores, evaluator labels, or expert deliverables into
inputs required by the forward criterion.

Your output must abstract across requirements. Never quote a requirement,
identifier, score, weight, file name, path, cell address, or task-specific
entity. Never use the words rubric or grader. Describe only transferable error
categories, evidence categories, causal mistakes, repairs, and retrieval rules.

{GDPVAL_TD_OUTPUT_INSTRUCTIONS}"""


def trajectory_gradient_prompt(
    criterion: str,
    raw_gradient: str,
    *,
    signal_count: int,
    min_consistent_signals: int = 2,
) -> str:
    return f"""Current regional trajectory-value criterion:
{criterion}

Raw TextGrad feedback from {signal_count} complete trajectory signals:
{raw_gradient}

Return valid JSON only:
{{
  "error_direction": "overestimate | underestimate | mixed | calibrated",
  "evidence": {{
    "signal_count": {signal_count},
    "update_candidate_count": 0,
    "consistent_update_count": 0,
    "calibrated_count": 0,
    "summary": "abstract repeated evidence"
  }},
  "dominant_update": null,
  "preserve": [],
  "modify": [
    {{
      "target": "existing rule",
      "problem": "supported systematic error",
      "replacement": "transferable replacement rule"
    }}
  ],
  "delete": [],
  "counterexample": "where this change must not apply",
  "confidence": "low | medium | high"
}}

Field definitions:
- update_candidate_count: signals suggesting any transferable criterion change,
  not merely signals whose Q_TEXT differs from reward.
- consistent_update_count: signals supporting the same transferable criterion
  edit. Different or contradictory edits do not count together.
- calibrated_count: signals indicating that the current criterion needs no change.
- dominant_update: null when no shared update exists; otherwise an object with
  string fields "direction", "target_rule", and "summary".

Counts must be based on the supplied signals. If fewer than {min_consistent_signals}
signal(s) support the same update, leave modify and delete empty. If all signals are calibrated,
set error_direction to calibrated, update_candidate_count and
consistent_update_count to zero, and calibrated_count to signal_count. Prefer
modifying or deleting existing rules over adding new sections.

Observed reward and evaluator outcome are supervision only. Every replacement
rule must be executable from query and trajectory evidence available during the
reward-blind Q_TEXT forward call."""


def textual_td_prompt(current_value: str, reward: float) -> str:
    return f"""**Current Value Estimate**: {current_value}

**TD Target**: TD Target (terminal state): {reward}

Evaluate the temporal difference error. How accurate is the current value
estimate compared to the TD target? Provide detailed feedback on whether the
value is overestimated, underestimated, or accurate."""


def textual_rerank_prompt(task: str, memories_json: str, final_k: int, count: int) -> str:
    return f"""You are helping select the most useful memories for solving a task.

**Task Description:**
{task}

**Available Memories:**
Below are {count} candidate memories retrieved by similarity. Each memory has:
- Index: Position in the list (0-indexed)
- Similarity: How similar the memory is to the current task
- Q_TEXT: Historical trajectory judgement and transferable guidance
- Partial Credit: Deterministic score earned by the historical trajectory
- Benchmark Assertions: Historical verifier checks and their pass/fail outcomes
- Historical Response: The complete answer that produced that Q_TEXT

{memories_json}

**Your Task:**
Select the TOP {final_k} most useful memories for solving the current task.
Analyze each Q_TEXT and historical evaluator feedback before its Historical
Response. Reuse useful decisions, avoid failed assertions and observed mistakes,
then check whether the Historical Response provides reflection evidence for the
current task rather than treating it as a candidate answer to copy.
A failed trajectory can be useful when its failure cause or repair guidance
matches the current task. Consider semantic similarity, Q_TEXT, and the response.

**Output Format:**
Respond with ONLY a JSON array of selected indices (integers), e.g., [0, 3, 5]
Do not include any other text or explanation."""


def textual_rerank_score_prompt(task: str, memory_json: str) -> str:
    return f"""Score one memory independently for its usefulness on the task.

**Task Description:**
{task}

**Memory Candidate:**
{memory_json}

Judge semantic relevance and the supplied historical trajectory Q_TEXT,
especially its cause, guidance, USE_WHEN, and AVOID_WHEN fields. Do not reject
a memory merely because its historical trajectory predicted failure.
Do not compare list positions because no other candidate is visible.

Return valid JSON only:
{{"score": 0.0, "reason": "brief evidence-based explanation"}}

The score must be in [0, 1], where 1 means highly useful and safe to apply to
the current task and 0 means irrelevant or likely to mislead."""


def gradient_prompt(criterion: str, signals: str) -> str:
    return f"""Current regional judgment dimensions:
{criterion}

Observed value errors and outcomes:
{signals}

Return:
{{"gradient": "high-level feedback for improving the judgment dimensions"}}"""
