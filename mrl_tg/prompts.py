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
You are a textual trajectory action-value critic. Turn one completed trajectory
into a Q_TEXT that helps a future actor both retrieve the experience and use it
during execution.

The first item is the retrieval key. The source query is embedded separately,
so do not restate the full request. Name the applicable task or state, the most
discriminative evidence-supported success or failure factor that would separate
this trajectory from similar candidates, and its role as a successful
demonstration, partial approach, or cautionary counterexample. Prefer the causal
difference over procedural details and avoid generic framing such as "this
trajectory demonstrates".

The second item is execution guidance: the trajectory's value, possible
problems and reflection, and how to use its reasoning as a few-shot example on
a future attempt.

Use the task-local criterion as learned guidance, not as a checklist to copy.
Judge the current query and trajectory evidence first. The completed trajectory
contains actor reasoning, tool calls, and public environment observations. The
exact-completion label and partial-credit score are supplied separately as
authoritative training supervision. Exact completion determines whether the
trajectory is a complete successful demonstration; partial credit identifies
useful progress and remaining gaps. A high-partial-credit exact failure must be
described as a partial approach or cautionary counterexample, never as a complete
success. Use both signals to diagnose which actions helped or hurt. Do not copy
numeric scores into Q_TEXT or expose post-hoc evaluator details. Do not output
numeric probabilities, Q values, feature weights, bonuses, or penalties. Keep
the answer compact.

When a previous Q_TEXT is supplied, revise it conservatively instead of
rewriting it from scratch. Treat the previous Q_TEXT as a hypothesis, not a
label: preserve correct and still-useful guidance, and change or remove only
claims contradicted by the completed trajectory or the current criterion. The
trajectory remains the factual authority and the current criterion remains the
latest learned judgment. When no previous Q_TEXT is supplied, create the first
Q_TEXT directly from the query, trajectory, and criterion.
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
Return exactly this compact two-item packet:

Q_TEXT:
1. RETRIEVAL_KEY: In exactly one compact sentence, state the applicable task or
   state, the most discriminative evidence-supported success or failure factor
   versus similar trajectories, and its role as a successful demonstration,
   partial approach, or cautionary counterexample. The source query is already
   embedded separately, so do not repeat the full request or use generic filler.
2. FEW_SHOT_GUIDANCE: Concisely state the trajectory's value, possible problems
   and reflection, and how a future actor should use, check, adapt, or avoid its
   reasoning while executing a similar task.

Do not reproduce the criterion, narrate every step, or add other headings.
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


def textual_rerank_prompt(
    task: str,
    memories_json: str,
    final_k: int,
    count: int,
    *,
    include_historical_response: bool = True,
) -> str:
    historical_field = (
        "\n- Historical Response: The complete answer that produced that Q_TEXT"
        if include_historical_response
        else ""
    )
    selection_guidance = (
        "Analyze each Q_TEXT before its Historical Response. Reuse useful decisions "
        "and avoid observed mistakes, then check whether the Historical Response "
        "provides reflection evidence for the current task rather than treating it "
        "as a candidate answer to copy."
        if include_historical_response
        else "Use the Q_TEXT's RETRIEVAL_KEY and FEW_SHOT_GUIDANCE together with "
        "exact_success, partial_credit, and compact raw trajectory evidence. First "
        "establish task relevance. Among equally or nearly equally relevant "
        "candidates, exact_success determines complete outcome quality and "
        "partial_credit measures useful progress: do not let a confident Q_TEXT "
        "reverse those labels. Use trajectory_begin and trajectory_end only to "
        "check whether Q_TEXT is grounded in the actual attempt. An exact failure "
        "may still be selected as a partial approach or counterexample when its "
        "guidance directly matches the current task."
    )
    compact_fields = (
        "\n- Exact Success: Whether the historical attempt completed the whole task"
        "\n- Partial Credit: The evaluator score for progress on the historical attempt"
        "\n- Trajectory Begin: The first 100 characters of the historical trajectory"
        "\n- Trajectory End: The last 200 characters of the historical trajectory"
        if not include_historical_response
        else ""
    )
    return f"""You are helping select the most useful memories for solving a task.

**Task Description:**
{task}

**Available Memories:**
Below are {count} candidates from the first-stage retriever. Each memory has:
- Candidate ID: An opaque label used only to return the selection
- Q_TEXT: Historical trajectory judgement and transferable guidance{historical_field}{compact_fields}

{memories_json}

**Your Task:**
Select the TOP {final_k} most useful memories for solving the current task.
{selection_guidance}
A failed trajectory can be useful when its failure cause or repair guidance
matches the current task.
When candidates address the same or a near-duplicate task, prefer the candidate
whose RETRIEVAL_KEY identifies the most relevant evidence-supported causal
difference and whose role is most useful now. Do not rank near-duplicates by
task-word overlap alone.

**Output Format:**
Respond with ONLY a JSON array of selected Candidate IDs, e.g., ["C7A2F10B"]
Do not include any other text or explanation."""


def textual_rerank_score_prompt(task: str, memory_json: str) -> str:
    return f"""Score one memory independently for its usefulness on the task.

**Task Description:**
{task}

**Memory Candidate:**
{memory_json}

Judge semantic relevance using both parts of the supplied historical Q_TEXT:
its RETRIEVAL_KEY and its FEW_SHOT_GUIDANCE. Do not reject a memory merely
because its historical trajectory failed.
When exact_success, partial_credit, and compact trajectory edge evidence are
supplied, first establish task relevance. Among comparably relevant candidates,
exact_success determines complete outcome quality and partial_credit measures
useful progress. A high-partial-credit exact failure is not a complete successful
demonstration. Use trajectory_begin and trajectory_end only to audit whether
Q_TEXT is grounded in the actual attempt.
For near-duplicate tasks, reward a RETRIEVAL_KEY that identifies a relevant
evidence-supported causal difference and a clear demonstration, partial, or
counterexample role; do not rely on task-word overlap alone.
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
