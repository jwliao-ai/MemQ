from __future__ import annotations

import json
from types import SimpleNamespace

from mrl_tg.automationbench_eval.reflection_diagnostics import (
    build_reflection_diagnostics,
    validate_public_diagnostics,
    validate_reflection_diagnostics,
)
from mrl_tg.critic import (
    AUTOMATIONBENCH_UNIFIED_EVIDENCE_CONTRACT,
    RegionalTextGradCritic,
    TextualValueSignal,
)
from mrl_tg.controller import VPIController
from mrl_tg.prompts import (
    TRAJECTORY_Q_PACKET_INSTRUCTIONS,
    TRAJECTORY_Q_SYSTEM,
    textual_rerank_prompt,
)
from mrl_tg.textgrad_engine import ProviderTextGradEngine


INITIAL_CRITERION = (
    "Judge how useful a completed trajectory is for solving the current task. "
    "Prefer trajectories that reach the requested end state with observable tool "
    "evidence. Treat omitted requirements and failed calls as risks. Preserve "
    "reusable guidance about what a future attempt should do, check, adapt, or avoid."
)


class NoCallLLM:
    model = "fake"

    @staticmethod
    def generate(*_args, **_kwargs):
        raise AssertionError("unified AutomationBench update must use one TGD step")


class CaptureQTextLLM:
    model = "fake"

    def __init__(self):
        self.messages = []

    def generate(self, messages, **_kwargs):
        self.messages = list(messages)
        return (
            "Q_TEXT:\n"
            "1. RETRIEVAL_KEY: Use this account-processing attempt as a partial "
            "example for similar tasks.\n"
            "2. EXECUTION_GUIDANCE: Preserve verified actions and correct the "
            "failed mutation before reuse."
        )


class CaptureRerankLLM:
    model = "fake"

    def __init__(self, response="[]"):
        self.response = response
        self.prompts = []

    def generate(self, messages, **_kwargs):
        self.prompts.append(str(messages[-1]["content"]))
        return self.response


class NoOpAuditLogger:
    @staticmethod
    def log_prompt(**_kwargs):
        return None


class FixedRouter:
    @staticmethod
    def route(_task):
        return 0


class CaptureOptimizer:
    def __init__(self, variable, *, replacement=None):
        self.variable = variable
        self.replacement = replacement
        self.calls = 0
        self.evidence = None

    def step(self):
        self.calls += 1
        gradient = next(iter(self.variable.gradients))
        self.evidence = json.loads(str(gradient.value))
        self.variable.set_value(
            self.replacement
            or str(self.variable.value).replace(
                "Treat omitted requirements and failed calls as risks.",
                "Detect omitted requirements, failed calls, and invalid arguments.",
            )
        )

    @staticmethod
    def zero_grad():
        return None


def diagnostics(score=0.25, *, with_assertions=False):
    value = {
        "schema_version": "automationbench_public_reflection_v2",
        "evidence_scope": "public_trajectory_and_aggregate_reward_only",
        "exact_success": score == 1.0,
        "partial_credit": score,
        "steps": 3,
        "max_steps": 50,
        "step_limit_hit": False,
        "success_conditioned_step_efficiency": (
            0.94 if score == 1.0 else None
        ),
        "aborted": False,
        "tool_error_summary": [],
        "action_summary": {
            "attempted": 2,
            "succeeded": 1,
            "failed": 1,
            "methods": {"POST": 2},
            "services": {"gmail": 2},
        },
        "mutation_summary": {
            "attempted": 2,
            "succeeded": 1,
            "failed": 1,
            "methods": {"POST": 2},
        },
    }
    if with_assertions:
        value["schema_version"] = "automationbench_verifier_reflection_v1"
        value["evidence_scope"] = (
            "public_trajectory_aggregate_reward_and_benchmark_assertions"
        )
        value["benchmark_assertions"] = [{
            "type": "record_updated",
            "passed": score >= 0.5,
            "excluded": False,
            "params": {"field": "status", "value": "qualified"},
        }]
        validate_reflection_diagnostics(value)
    else:
        validate_public_diagnostics(value)
    return value


def make_critic():
    llm = NoCallLLM()
    return RegionalTextGradCritic(
        region_id=3,
        initial_dimensions=INITIAL_CRITERION,
        llm_provider=llm,
        engine=ProviderTextGradEngine(llm, max_tokens=256),
        trajectory_q_mode=True,
        textual_update_mode="direct_td_batch",
        textual_feedback_mode="automationbench_public",
        automationbench_unified_textgrad_update=True,
    )


def test_automationbench_optimizer_prompt_is_minimal_and_conservative():
    critic = make_critic()
    system_prompt = critic.textual_optimizer.optimizer_system_prompt
    constraints = critic.textual_optimizer.constraints
    normalized_system_prompt = " ".join(system_prompt.split())

    assert "persistent task-local" in normalized_system_prompt
    assert "low learning rate" in normalized_system_prompt
    assert "authoritative training supervision" in normalized_system_prompt
    assert "hypotheses, not labels" in normalized_system_prompt
    assert (
        "exact success determines complete task completion"
        in normalized_system_prompt
    )
    assert "partial credit diagnoses useful progress" in normalized_system_prompt
    assert "follow the observed outcomes" in normalized_system_prompt
    assert "creatively and critically improve" not in system_prompt
    assert "Glossary of tags" not in system_prompt
    assert "<IMPROVED_VARIABLE>" not in system_prompt
    assert "</IMPROVED_VARIABLE>" not in system_prompt
    assert constraints == []

    contract = AUTOMATIONBENCH_UNIFIED_EVIDENCE_CONTRACT
    normalized_contract = " ".join(contract.split())
    assert "authoritative training supervision" in normalized_contract
    assert "Exact success determines" in normalized_contract
    assert (
        "high-partial-credit exact failure is not a complete success"
        in normalized_contract
    )
    assert "follow the outcomes" in normalized_contract
    assert "establish their score ordering before editing" in normalized_contract
    assert "Never promote a behavior solely because Q_TEXT" in normalized_contract
    assert "Equal scores may still provide evidence" in normalized_contract
    assert "current pre-update criterion" in normalized_contract
    assert "not an optimizer input" in normalized_contract
    assert "do not rewrite the criterion as a task checklist" in normalized_contract
    assert "Return it unchanged" in normalized_contract
    assert "complete concise criterion as plain text, without headings" in normalized_contract


def test_trajectory_q_prompt_conservatively_revises_previous_q():
    normalized = " ".join(TRAJECTORY_Q_SYSTEM.split())

    assert "previous Q_TEXT" in normalized
    assert "revisable hypothesis" in normalized
    assert "preserve supported guidance" in normalized
    assert "completed trajectory is the factual authority" in normalized
    assert "authoritative training supervision" in normalized
    assert "Do not expose numeric scores" in normalized
    assert "Do not restate the full request" in normalized
    assert "most discriminative evidence-supported" in normalized
    assert "use generic filler" in normalized

    packet = " ".join(TRAJECTORY_Q_PACKET_INSTRUCTIONS.split())
    assert "when to retrieve this experience" in packet
    assert "decisive success or failure factor" in packet
    assert "demonstration, partial approach, or counterexample" in packet
    assert "EXECUTION_GUIDANCE" in packet
    assert "apply, check, adapt, or avoid" in packet


def test_textual_reranker_prefers_discriminative_near_duplicate_key():
    prompt = textual_rerank_prompt(
        "Update an employee reorganization",
        "[]",
        final_k=1,
        count=2,
        include_historical_response=False,
    )
    normalized = " ".join(prompt.split())

    assert "same or a near-duplicate task" in normalized
    assert "evidence-supported causal difference" in normalized
    assert "Do not rank near-duplicates by task-word overlap alone" in normalized
    assert "Historical Response" not in prompt
    assert "Exact Success" in prompt
    assert "Partial Credit" in prompt
    assert "first 100 characters" in prompt
    assert "last 200 characters" in prompt
    assert "exact_success determines complete outcome quality" in normalized
    assert "partial_credit measures useful progress" in normalized


def make_rerank_controller(*, mode, llm):
    controller = object.__new__(VPIController)
    controller.source_benchmark = "automationbench"
    controller.config = SimpleNamespace(
        textual_rerank_k=1,
        textual_rerank_mode=mode,
        textual_rerank_temperature=0.0,
        textual_rerank_score_workers=1,
        textual_rerank_softmax_temperature=0.3,
    )
    controller.llm_provider = llm
    controller.audit_logger = NoOpAuditLogger()
    controller.router = FixedRouter()
    return controller


def rerank_memories():
    trajectory_a = (
        "BEGIN_A" + "a" * 120 + "MIDDLE_SECRET_A" + "m" * 260 + "z" * 210 + "END_A"
    )
    trajectory_b = (
        "BEGIN_B" + "b" * 120 + "MIDDLE_SECRET_B" + "n" * 260 + "y" * 210 + "END_B"
    )
    return [
        {
            "memory_id": "memory-a",
            "content": "fallback content a",
            "similarity": 0.9,
            "metadata": {
                "textual_value": "Q_TEXT A",
                "terminal_reward": 0.9,
                "reflection_diagnostics": {
                    "exact_success": False,
                    "partial_credit": 0.9,
                },
                "vpi_actor_response": trajectory_a,
            },
        },
        {
            "memory_id": "memory-b",
            "content": "fallback content b",
            "similarity": 0.8,
            "metadata": {
                "textual_value": "Q_TEXT B",
                "terminal_reward": 0.1,
                "reflection_diagnostics": {
                    "exact_success": False,
                    "partial_credit": 0.1,
                },
                "vpi_actor_response": trajectory_b,
            },
        },
    ]


def test_automationbench_llm_topk_reranker_receives_compact_scored_evidence():
    llm = CaptureRerankLLM()
    controller = make_rerank_controller(mode="llm_topk", llm=llm)

    controller.rerank_textual_memories("current task", rerank_memories())

    prompt = llm.prompts[-1]
    assert "Q_TEXT A" in prompt
    assert "Q_TEXT B" in prompt
    assert '"exact_success": false' in prompt
    assert '"partial_credit": 0.9' in prompt
    assert '"partial_credit": 0.1' in prompt
    assert "BEGIN_A" in prompt
    assert "BEGIN_B" in prompt
    assert "END_A" in prompt
    assert "END_B" in prompt
    assert "MIDDLE_SECRET" not in prompt
    assert "historical_response" not in prompt


def test_automationbench_softmax_reranker_receives_compact_scored_evidence():
    llm = CaptureRerankLLM('{"score": 0.5, "reason": "relevant"}')
    controller = make_rerank_controller(mode="independent_softmax", llm=llm)

    controller.rerank_textual_memories("current task", rerank_memories())

    assert len(llm.prompts) == 2
    assert all("Q_TEXT" in prompt for prompt in llm.prompts)
    assert all('"exact_success": false' in prompt for prompt in llm.prompts)
    assert any('"partial_credit": 0.9' in prompt for prompt in llm.prompts)
    assert any('"partial_credit": 0.1' in prompt for prompt in llm.prompts)
    assert all("MIDDLE_SECRET" not in prompt for prompt in llm.prompts)
    assert all("historical_response" not in prompt for prompt in llm.prompts)


def test_trajectory_embedding_uses_raw_query_and_trajectory_edges_not_q_key():
    trajectory = "BEGIN" + "a" * 120 + "MIDDLE_SHOULD_NOT_APPEAR" + "m" * 260 + "z" * 210 + "END"

    embedding_text = VPIController._trajectory_retrieval_text(
        "Process the historical account",
        trajectory,
    )

    assert "Process the historical account" in embedding_text
    assert "Trajectory begin (first 100 chars)" in embedding_text
    assert "Trajectory end (last 200 chars)" in embedding_text
    assert "BEGIN" in embedding_text
    assert "END" in embedding_text
    assert "MIDDLE_SHOULD_NOT_APPEAR" not in embedding_text
    assert "RETRIEVAL_KEY" not in embedding_text


def test_trajectory_q_call_receives_previous_q_and_observed_reward():
    llm = CaptureQTextLLM()
    critic = RegionalTextGradCritic(
        region_id=3,
        initial_dimensions=INITIAL_CRITERION,
        llm_provider=llm,
        engine=ProviderTextGradEngine(llm, max_tokens=256),
        trajectory_q_mode=True,
        textual_update_mode="direct_td_batch",
        textual_feedback_mode="automationbench_public",
        automationbench_unified_textgrad_update=True,
    )

    critic.evaluate_trajectory_q_variable(
        "Process the account",
        "ASSISTANT: inspect\nTOOL: ok",
        previous_q_text="Q_TEXT: previous guidance",
        exact_success=False,
        observed_reward=0.75,
    )

    user_prompt = str(llm.messages[-1]["content"])
    assert "Previous Q_TEXT" in user_prompt
    assert "Q_TEXT: previous guidance" in user_prompt
    assert "Exact completion label" in user_prompt
    assert "false" in user_prompt
    assert "Partial-credit score" in user_prompt
    assert "0.75" in user_prompt
    assert user_prompt.index("User query") < user_prompt.index("Completed trajectory")
    assert user_prompt.index("Completed trajectory") < user_prompt.index(
        "Exact completion label"
    )
    assert user_prompt.index("Exact completion label") < user_prompt.index(
        "Partial-credit score"
    )
    assert user_prompt.index("Partial-credit score") < user_prompt.index(
        "Previous Q_TEXT"
    )
    assert user_prompt.index("Previous Q_TEXT") < user_prompt.index(
        "Task-local trajectory-value criterion"
    )


def test_public_diagnostics_ignore_hidden_verifier_payload():
    output = {
        "reward": 0.25,
        "metrics": {"task_completed_correctly": 0.0},
        "_assertion_results": [{"expected_value": "DO_NOT_LEAK"}],
        "_end_state": {"target_state": "DO_NOT_LEAK"},
        "completion": [
            {
                "role": "assistant",
                "tool_calls": [{
                    "id": "c1",
                    "function": {
                        "name": "api_fetch",
                        "arguments": json.dumps({
                            "method": "POST",
                            "url": "https://gmail.example/messages/1/modify",
                            "body": {"removeLabelIds": ["UNREAD"]},
                        }),
                    },
                }],
            },
            {
                "role": "tool",
                "tool_call_id": "c1",
                "content": json.dumps({"ok": True}),
            },
        ],
    }
    result = build_reflection_diagnostics(output=output, max_steps=50)
    serialized = json.dumps(result)
    assert result["partial_credit"] == 0.25
    assert result["success_conditioned_step_efficiency"] is None
    assert result["mutation_summary"]["gmail_messages_marked_read"] == 1
    assert "DO_NOT_LEAK" not in serialized
    assert "assertion" not in serialized
    assert "target_state" not in serialized


def test_verifier_diagnostics_include_partial_credit_and_assertion_results():
    output = {
        "reward": 0.25,
        "metrics": {"task_completed_correctly": 0.0},
        "_assertion_results": [{
            "type": "record_updated",
            "passed": False,
            "excluded": False,
            "params": {"field": "status", "value": "qualified"},
        }],
        "_end_state": {"secret": "DO_NOT_COPY_THE_WORLD"},
        "completion": [],
    }
    result = build_reflection_diagnostics(
        output=output,
        max_steps=50,
        include_benchmark_assertions=True,
    )
    assert result["partial_credit"] == 0.25
    assert result["benchmark_assertions"] == [{
        "type": "record_updated",
        "passed": False,
        "excluded": False,
        "params": {"field": "status", "value": "qualified"},
    }]
    assert "DO_NOT_COPY_THE_WORLD" not in json.dumps(result)


def test_step_efficiency_is_defined_only_after_exact_success():
    output = {
        "reward": 1.0,
        "metrics": {"task_completed_correctly": 1.0},
        "_perf": {"model_calls": 10},
        "completion": [],
    }
    result = build_reflection_diagnostics(output=output, max_steps=50)
    assert result["success_conditioned_step_efficiency"] == 0.8


def test_automationbench_single_uses_one_raw_public_evidence_tgd_step():
    critic = make_critic()
    optimizer = CaptureOptimizer(critic.criterion)
    critic.textual_optimizer = optimizer
    signal = TextualValueSignal(
        task_id="sales.example",
        task="Process the account safely",
        state="Process the account safely",
        action="tool trace",
        trajectory="PUBLIC TRAJECTORY",
        terminal_reward=0.25,
        textual_value="REWARD-BLIND Q_PREV",
        step_index=2,
        total_steps=3,
        outcome_feedback={
            "clipped_score": 0.25,
            "reflection_diagnostics": diagnostics(),
        },
    )
    assert critic.update_textual([signal], audit_context={"epoch": 1})
    assert optimizer.calls == 1
    assert optimizer.evidence["update_kind"] == "single"
    assert len(optimizer.evidence["rollouts"]) == 1
    assert optimizer.evidence["rollouts"][0]["q_text"] == "REWARD-BLIND Q_PREV"


def test_automationbench_epoch_end_single_uses_unified_path_without_td_prepass():
    class Critic:
        def __init__(self):
            self.last_unified_update = {}

        def update_textual(self, signals, audit_context):
            assert len(signals) == 1
            assert audit_context["single_trajectory_update"] is True
            self.last_unified_update = {
                "status": "changed",
                "changed_axes": [],
                "abstained_axes": [],
                "preserved_axes": [],
            }
            return True

    controller = VPIController.__new__(VPIController)
    controller.config = SimpleNamespace(
        automationbench_unified_textgrad_update=True,
        max_workers=1,
    )
    controller.textual_signal_buffers = {
        0: [
            TextualValueSignal(
                task_id="sales.example",
                task="Process the account safely",
                state="Process the account safely",
                action="tool trace",
                trajectory="PUBLIC TRAJECTORY",
                terminal_reward=0.25,
                textual_value="REWARD-BLIND Q_PREV",
                step_index=2,
                total_steps=3,
                outcome_feedback={
                    "clipped_score": 0.25,
                    "reflection_diagnostics": diagnostics(),
                },
            )
        ]
    }
    controller.critics = {0: Critic()}
    controller.batch_count = 0
    controller.update_count = 0
    controller.last_single_textgrad_stats = {}
    controller._compute_textual_td = lambda *_args, **_kwargs: (_ for _ in ()).throw(
        AssertionError("unified AutomationBench Single must not run a TD pre-pass")
    )
    controller._record_critic_update = lambda *_args, **_kwargs: None

    changed, consumed = controller._update_epoch_end_single_td_critics(epoch=1)

    assert (changed, consumed) == (1, 1)
    assert controller.last_single_textgrad_stats["critic_attempted"] == 1
    assert controller.last_single_textgrad_stats["critic_changed"] == 1


def test_automationbench_group_uses_latest_task_local_public_window_only():
    critic = make_critic()
    optimizer = CaptureOptimizer(critic.criterion)
    critic.textual_optimizer = optimizer
    versions = [{
        "epoch": epoch,
        "query": "same public task",
        "response": f"trajectory-{epoch}",
        "q_at_collection": f"q-at-collection-{epoch}",
        "q_at_collection_critic_version": 0,
        "q_current": f"q-current-{epoch}",
        "q_current_critic_version": 0,
        "clipped_score": 0.25 * epoch,
        "reflection_diagnostics": diagnostics(0.25 * epoch),
        "retrieved_memories": [{"content": "SECRET MEMORY BODY"}],
    } for epoch in range(1, 5)]
    assert critic.update_textual_from_contrasts(
        {"sales.example": versions},
        audit_context={
            "epoch": 4,
            "group_task_id": "sales.example",
            "regional_peer_task_ids": ["sales.example", "sales.peer"],
        },
    )
    assert optimizer.calls == 1
    assert optimizer.evidence["update_kind"] == "group"
    assert [
        item["trajectory"] for item in optimizer.evidence["rollouts"]
    ] == ["trajectory-1", "trajectory-2", "trajectory-3", "trajectory-4"]
    assert [
        item["q_text"] for item in optimizer.evidence["rollouts"]
    ] == ["q-current-1", "q-current-2", "q-current-3", "q-current-4"]
    assert "q-at-collection" not in json.dumps(optimizer.evidence)
    assert "criterion_scope" not in optimizer.evidence
    serialized = json.dumps(optimizer.evidence)
    assert "SECRET MEMORY BODY" not in serialized
    assert "retrieved_memories" not in serialized
    assert critic.last_unified_update["group_q_refresh_count"] == 0


def test_automationbench_group_exposes_only_scores_not_diagnostics_to_tgd():
    critic = make_critic()
    optimizer = CaptureOptimizer(critic.criterion)
    critic.textual_optimizer = optimizer
    versions = [{
        "epoch": epoch,
        "query": "same task",
        "response": f"trajectory-{epoch}",
        "q_at_collection": f"q-at-collection-{epoch}",
        "q_at_collection_critic_version": 0,
        "q_current": f"q-current-{epoch}",
        "q_current_critic_version": 0,
        "clipped_score": 0.25 * epoch,
        "reflection_diagnostics": diagnostics(
            0.25 * epoch, with_assertions=True
        ),
    } for epoch in range(1, 3)]
    assert critic.update_textual_from_contrasts(
        {"sales.example": versions},
        audit_context={"epoch": 2, "group_task_id": "sales.example"},
    )
    first = optimizer.evidence["rollouts"][0]["outcome"]
    assert first["exact_success"] is False
    assert first["partial_credit"] == 0.25
    assert "overall_reward" not in first
    assert "benchmark_assertions" not in first
    assert "execution_diagnostics" not in first
    assert "current task-local criterion" in optimizer.evidence["contract"]
    assert critic.criterion.role_description == (
        "persistent task-local trajectory-value criterion"
    )


def test_automationbench_tgd_prompt_contains_complete_previous_criterion():
    critic = make_critic()
    gradient = TextualValueSignal(
        task_id="sales.example",
        task="task",
        state="task",
        action="trajectory",
        trajectory="trajectory",
        terminal_reward=0.5,
        textual_value="Q_TEXT",
        step_index=0,
        total_steps=1,
    )
    evidence = critic._automationbench_signal_rollout(gradient)
    gradient_var = critic.criterion.__class__(
        json.dumps(evidence),
        requires_grad=False,
        role_description="training evidence",
    )
    critic.criterion.gradients = {gradient_var}
    critic.criterion.gradients_context[gradient_var] = None

    prompt = critic.textual_optimizer._update_prompt(critic.criterion)

    assert INITIAL_CRITERION in prompt
    assert critic.textual_optimizer.use_full_variable is True


def test_task_specific_optimizer_output_is_not_hard_blocked():
    critic = make_critic()
    before = str(critic.criterion.value)
    optimizer = CaptureOptimizer(
        critic.criterion,
        replacement=before.replace(
            "Treat omitted requirements and failed calls as risks.",
            "Use partial_credit as the forward decision input.",
        ),
    )
    critic.textual_optimizer = optimizer
    signal = TextualValueSignal(
        task_id="sales.example",
        task="task",
        state="task",
        action="trace",
        trajectory="trace",
        terminal_reward=0.25,
        textual_value="q",
        step_index=0,
        total_steps=1,
        outcome_feedback={
            "clipped_score": 0.25,
            "reflection_diagnostics": diagnostics(),
        },
    )
    assert critic.update_textual([signal], audit_context={"epoch": 1})
    outcome = optimizer.evidence["rollouts"][0]["outcome"]
    assert outcome == {"exact_success": False, "partial_credit": 0.25}
    assert "partial_credit" in str(critic.criterion.value)
    assert critic.last_unified_update["status"] == "changed"


def test_automationbench_group_history_progresses_to_recent_four():
    controller = VPIController.__new__(VPIController)
    controller.config = SimpleNamespace(
        automationbench_unified_textgrad_update=True,
        automationbench_task_group_textgrad=True,
        automationbench_group_size=4,
    )
    controller.trajectory_versions_by_task_id = {}
    lengths = []
    for epoch in range(1, 6):
        controller._record_trajectory_version({
            "sample_index": "sales.example",
            "task_description": "same task",
            "actor_response": f"trajectory-{epoch}",
            "vpi_q_text": f"q-{epoch}",
            "vpi_critic_version": 2,
            "vpi_memory_id": f"own-memory-{epoch}",
            "vpi_region_id": 7,
            "retrieved_mems": {
                "automationbench": [{"memory_id": f"m-{epoch}"}]
            },
            "vpi_outcome_feedback": {
                "clipped_score": epoch / 10,
                "reflection_diagnostics": diagnostics(epoch / 10),
            },
        }, epoch=epoch)
        lengths.append(len(
            controller.trajectory_versions_by_task_id["sales.example"]
        ))
    assert lengths == [1, 2, 3, 4, 4]
    assert [
        item["epoch"]
        for item in controller.trajectory_versions_by_task_id["sales.example"]
    ] == [2, 3, 4, 5]
    latest = controller.trajectory_versions_by_task_id["sales.example"][-1]
    assert latest["q_at_collection"] == "q-5"
    assert latest["q_current"] == "q-5"
    assert latest["q_current_critic_version"] == 2
    assert latest["exact_success"] is False
    assert latest["memory_id"] == "own-memory-5"
    assert "q_text" not in latest


def test_automationbench_random_group_keeps_history_and_always_includes_current():
    controller = VPIController.__new__(VPIController)
    controller.seed = 42
    controller.config = SimpleNamespace(
        automationbench_unified_textgrad_update=True,
        automationbench_task_group_textgrad=True,
        automationbench_group_size=4,
        automationbench_group_sampling="current_plus_uniform_history",
        automationbench_group_history_size=0,
    )
    controller.trajectory_versions_by_task_id = {}
    for epoch in range(1, 9):
        controller._record_trajectory_version({
            "sample_index": "sales.example",
            "task_description": "same task",
            "actor_response": f"trajectory-{epoch}",
            "vpi_q_text": f"q-{epoch}",
            "vpi_critic_version": 0,
            "vpi_region_id": 7,
            "retrieved_mems": {
                "automationbench": [{"memory_id": f"m-{epoch}"}]
            },
            "vpi_outcome_feedback": {
                "clipped_score": epoch / 10,
                "reflection_diagnostics": diagnostics(epoch / 10),
            },
        }, epoch=epoch)

    history = controller.trajectory_versions_by_task_id["sales.example"]
    first = controller._sample_automationbench_group_versions(
        task_id="sales.example", versions=history, epoch=8
    )
    second = controller._sample_automationbench_group_versions(
        task_id="sales.example", versions=history, epoch=8
    )

    assert len(history) == 8
    assert [item["epoch"] for item in first] == [item["epoch"] for item in second]
    assert len(first) == 4
    assert first[-1]["epoch"] == 8
    assert len({item["epoch"] for item in first}) == 4


def test_automationbench_group_refreshes_stale_q_before_optimizer():
    critic = make_critic()
    critic.version = 3
    refreshed = []

    def evaluate(_query, _trajectory, **kwargs):
        refreshed.append(kwargs)
        return SimpleNamespace(value="CURRENT Q")

    critic.evaluate_trajectory_q_variable = evaluate
    optimizer = CaptureOptimizer(critic.criterion)
    critic.textual_optimizer = optimizer
    versions = [{
        "epoch": epoch,
        "query": "same task",
        "response": f"trajectory-{epoch}",
        "q_at_collection": f"OLD Q {epoch}",
        "q_at_collection_critic_version": 0,
        "q_current": f"STALE Q {epoch}",
        "q_current_critic_version": 1,
        "clipped_score": 0.25 * epoch,
        "reflection_diagnostics": diagnostics(0.25 * epoch),
    } for epoch in (1, 2)]

    assert critic.update_textual_from_contrasts(
        {"sales.example": versions},
        audit_context={"epoch": 2, "group_task_id": "sales.example"},
    )

    assert len(refreshed) == 2
    assert [item["exact_success"] for item in refreshed] == [False, False]
    assert [item["observed_reward"] for item in refreshed] == [0.25, 0.5]
    assert all(item["previous_q_text"].startswith("STALE Q") for item in refreshed)
    assert [
        item["q_text"] for item in optimizer.evidence["rollouts"]
    ] == ["CURRENT Q", "CURRENT Q"]
    assert all(item["q_current_critic_version"] == 3 for item in versions)
    assert critic.last_unified_update["group_q_refresh_count"] == 2


def test_automationbench_same_region_task_groups_apply_serially():
    calls = []

    class Critic:
        last_unified_update = {}

        def update_textual_from_contrasts(self, groups, *, audit_context):
            task_id = next(iter(groups))
            calls.append((task_id, audit_context["regional_peer_task_ids"]))
            self.last_unified_update = {"status": "changed"}
            return True

    controller = VPIController.__new__(VPIController)
    controller.config = SimpleNamespace(
        automationbench_group_size=4,
        max_workers=4,
    )
    controller.trajectory_versions_by_task_id = {
        task_id: [{
            "epoch": epoch,
            "query": task_id,
            "response": f"trajectory-{epoch}",
            "q_at_collection": f"q-{epoch}",
            "q_at_collection_critic_version": 0,
            "q_current": f"q-{epoch}",
            "q_current_critic_version": 0,
            "clipped_score": 0.5,
            "reflection_diagnostics": diagnostics(0.5),
            "region_id": 3,
            "retrieved_memory_ids": [],
        } for epoch in (1, 2)]
        for task_id in ("sales.b", "sales.a")
    }
    controller.contrast_fingerprint_by_task_id = {}
    controller.last_group_advantage_stats = {}
    controller.memory_service = SimpleNamespace(
        _store=SimpleNamespace(get_all=lambda: [])
    )
    controller.critics = {3: Critic()}
    controller.batch_count = 1
    controller.update_count = 0
    recorded = []
    controller._record_critic_update = (
        lambda region_id, mechanism: recorded.append((region_id, mechanism))
    )

    changed, failed = controller._flush_automationbench_task_groups(epoch=2)
    assert changed == 2
    assert failed == []
    assert calls == [
        ("sales.a", ["sales.a", "sales.b"]),
        ("sales.b", ["sales.a", "sales.b"]),
    ]
    assert recorded == [(3, "automationbench_task_group_textgrad")]


def test_trajectory_q_prompt_serves_retrieval_and_execution_compactly():
    normalized = " ".join(TRAJECTORY_Q_SYSTEM.split())

    assert "retrieve this experience and use it to solve a similar task" in normalized
    assert "Use the task-local criterion as learned guidance" in normalized
    assert "not as a checklist" in normalized


def test_automationbench_group_change_marks_region_for_epoch_end_q_refresh():
    controller = VPIController.__new__(VPIController)
    controller.critic_update_events = 0
    controller.critic_update_events_by_region = {}
    controller.critic_update_events_by_mechanism = {
        "automationbench_task_group_textgrad": 0
    }
    controller.textual_regions_updated_this_epoch = set()

    controller._record_critic_update(7, "automationbench_task_group_textgrad")

    assert controller.textual_regions_updated_this_epoch == {7}


def test_automationbench_textgrad_memory_q_text_is_refreshable():
    payload = {
        "id": "m1",
        "memory": "old q",
        "metadata": {
            "source_algorithm": "memrl_textgrad_rerank",
            "value_format": "trajectory_q_text",
            "task_id": "sales.example",
            "vpi_region_id": 3,
            "vpi_critic_version": 1,
            "vpi_created_epoch": 0,
            "vpi_source_query": "Process the account",
            "vpi_source_trajectory": "ASSISTANT: inspect\nTOOL: ok",
        },
    }

    class Store:
        def __init__(self):
            self.payload = payload
            self.added = []

        def get_all(self):
            return [self.payload]

        def get(self, memory_id):
            return self.payload if memory_id == "m1" else None

        def update(self, memory_id, update):
            assert memory_id == "m1"
            self.payload.update(update)

        def add(self, memory_id, vector, value):
            self.added.append((memory_id, vector, value))

    critic = SimpleNamespace(
        version=2,
        evaluate_trajectory_q_variable=lambda *_args, **_kwargs: SimpleNamespace(
            value="Q_TEXT:\nAPPLICABILITY:\nUSE_WHEN: account mutation\nAVOID_WHEN: read-only task"
        ),
    )
    controller = VPIController.__new__(VPIController)
    controller.memory_service = SimpleNamespace(
        _store=Store(),
        latest_memory_per_query=False,
        dict_memory={},
        query_embeddings={},
        _update_q_max=lambda: None,
    )
    controller.embedding_provider = SimpleNamespace(
        embed_single=lambda _text: [0.2]
    )
    controller.config = SimpleNamespace(max_workers=1, reeval_recent_limit=0)
    controller.critics = {3: critic}
    controller._last_reevaluation_stats = {}
    controller.trajectory_versions_by_task_id = {
        "sales.example": [{
            "task_id": "sales.example",
            "epoch": 0,
            "query": "Process the account",
            "response": "ASSISTANT: inspect\nTOOL: ok",
            # Exercise migration from a pre-refactor checkpoint.
            "q_text": "old q",
            "clipped_score": 0.0,
            "region_id": 3,
        }]
    }

    changed = controller.reestimate_stale_memories(
        region_ids=[3],
        recent_limit=0,
        phase="test_epoch_end",
    )

    assert changed == 1
    metadata = controller.memory_service._store.payload["metadata"]
    assert metadata["textual_guidance"].startswith("Q_TEXT:")
    assert metadata["vpi_critic_version"] == 2
    assert "Process the account" in metadata["vpi_retrieval_embedding_text"]
    assert "ASSISTANT: inspect" in metadata["vpi_retrieval_embedding_text"]
    assert "account mutation" not in metadata["vpi_retrieval_embedding_text"]
    assert controller.memory_service._store.added[0][0] == "m1"
    replay = controller.trajectory_versions_by_task_id["sales.example"][0]
    assert replay["memory_id"] == "m1"
    assert replay["q_at_collection"] == "old q"
    assert replay["q_current"].startswith("Q_TEXT:")
    assert replay["q_current_critic_version"] == 2
    assert "q_text" not in replay
