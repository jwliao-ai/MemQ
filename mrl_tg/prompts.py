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
