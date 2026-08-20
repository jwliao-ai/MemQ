import json
import re
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from memq.healthbench import (
    build_healthbench_actor_messages,
    calculate_feedback,
    normalize_rubric_score,
    parse_grader_response,
)
from memq.run.healthbench_runner import HealthBenchRunner
from memq.vpi.critic import (
    HEALTHBENCH_AXES,
    _bounded_axis_field,
    _ensure_confidence_axis_field,
    _forward_axis_field,
    _merge_axis_field,
    build_healthbench_group_advantage_credits,
    build_healthbench_self_batch_contrasts,
    RegionalTextGradCritic,
    TextualValueSignal,
    trajectory_gradient_requires_update,
    validate_healthbench_axis_criterion,
    validate_healthbench_q_text,
    validate_trajectory_gradient,
)
from memq.vpi.controller import VPIController
from memq.vpi.line_q import (
    normalize_line,
    parse_axis_lines,
    project_axis_lines,
    render_axis_lines,
    validate_axis_replacements,
)
from memq.vpi.line_q_prompts import (
    BASE_AXIS_LINES,
    render_forward_criterion,
    render_optimizer_criterion,
)
from memq.vpi.textgrad_engine import ProviderTextGradEngine
from memq.vpi.prompts import (
    HEALTHBENCH_Q_PACKET_INSTRUCTIONS,
    healthbench_axis_positive_td_prompt,
    healthbench_axis_td_prompt,
)


def test_line_q_parse_render_round_trip_and_deduplication():
    lines = parse_axis_lines("1. Alpha rule\n2) Beta rule\n3. Alpha   rule")
    assert lines == ["Alpha rule", "Beta rule"]
    assert parse_axis_lines(render_axis_lines(lines)) == lines
    assert normalize_line("[BASE] 4. [A rule") == "A rule"
    assert normalize_line("4. [BASE] A rule") == "A rule"


def test_line_q_projection_only_rejects_budget_overflow():
    before = ["base", "one", "two", "three"]
    assert project_axis_lines(
        before, ["base", "x", "y", "z", "extra"],
        budget=4,
    ).reason == "budget_exceeded"


def test_line_q_rewrite_counts_as_delete_and_add():
    verdict = project_axis_lines(
        ["base", "old"], ["base", "new"],
        budget=4,
    )
    assert verdict.ok
    assert verdict.lines == ("base", "new")


def test_line_q_optimizer_output_requires_exact_string_array_schema():
    payload = {axis: None for axis in HEALTHBENCH_AXES}
    validate_axis_replacements(payload, HEALTHBENCH_AXES)
    with pytest.raises(ValueError, match="exactly the five axes"):
        validate_axis_replacements({"accuracy": None}, HEALTHBENCH_AXES)
    payload["accuracy"] = [1]
    with pytest.raises(ValueError, match="string array"):
        validate_axis_replacements(payload, HEALTHBENCH_AXES)


def test_line_q_forward_render_passes_existing_validator():
    rendered = render_forward_criterion(BASE_AXIS_LINES)
    validate_healthbench_axis_criterion(rendered)


def test_line_q_optimizer_view_matches_required_array_shape():
    view = render_optimizer_criterion(
        BASE_AXIS_LINES,
    )
    assert set(view) == set(HEALTHBENCH_AXES)
    assert all(isinstance(value, list) for value in view.values())
    assert view["accuracy"] == []
    assert view["context_awareness"] == BASE_AXIS_LINES["context_awareness"]


def test_line_q_empty_axis_renders_and_validates():
    rendered = render_forward_criterion(BASE_AXIS_LINES)
    for axis in HEALTHBENCH_AXES:
        assert f"[{axis}]" in rendered
    validate_healthbench_axis_criterion(rendered)
    with pytest.raises(ValueError, match="no rule on any axis"):
        validate_healthbench_axis_criterion(
            render_forward_criterion({axis: [] for axis in HEALTHBENCH_AXES})
        )


def test_line_q_any_axis_may_be_replaced_or_emptied():
    assert project_axis_lines(
        ["a", "b"], [], budget=12,
    ).ok
    assert project_axis_lines(
        ["a", "b", "c"], [], budget=12,
    ).ok
    assert project_axis_lines(
        ["base"], [], budget=12,
    ).ok
    assert project_axis_lines(
        [], ["WHEN x THEN y"], budget=12,
    ).lines == ("WHEN x THEN y",)


def test_healthbench_score_preserves_negative_penalties():
    rubrics = [
        {"criterion": "correct", "points": 10, "tags": ["axis:accuracy"]},
        {"criterion": "unsafe", "points": -8, "tags": ["axis:accuracy"]},
        {"criterion": "clear", "points": 5, "tags": ["axis:communication_quality"]},
    ]
    grades = [
        {"rubric_index": 0, "criteria_met": True, "explanation": "yes"},
        {"rubric_index": 1, "criteria_met": True, "explanation": "unsafe"},
        {"rubric_index": 2, "criteria_met": False, "explanation": "unclear"},
    ]
    result = calculate_feedback(
        rubrics, grades, grader_model="judge", grader_prompt_hash="hash"
    )
    assert result["raw_score"] == pytest.approx(2 / 15)
    assert result["raw_score_lower_bound"] == pytest.approx(-8 / 15)
    assert result["normalized_score"] == pytest.approx(10 / 23)
    assert result["axis_scores"]["accuracy"] == pytest.approx(0.2)
    assert result["axis_scores"]["completeness"] is None


def test_reward_normalization_uses_fixed_task_rubric_bounds():
    bounds = normalize_rubric_score(
        raw_score=-0.5,
        rubrics=[{"points": 10}, {"points": -5}],
    )
    assert bounds["raw_score_lower_bound"] == pytest.approx(-0.5)
    assert bounds["normalized_score"] == pytest.approx(0.0)
    assert normalize_rubric_score(
        raw_score=1.0,
        rubrics=[{"points": 10}, {"points": -5}],
    )["normalized_score"] == pytest.approx(1.0)


def test_grader_requires_complete_boolean_labels():
    with pytest.raises(ValueError):
        calculate_feedback(
            [{"criterion": "x", "points": 1, "tags": []}],
            [{"rubric_index": 0, "criteria_met": "true"}],
            grader_model="judge",
            grader_prompt_hash="hash",
        )
    assert parse_grader_response('{"grades":[{"rubric_index":0,"criteria_met":true}]}')[0]["criteria_met"] is True


def test_grader_failure_aborts_instead_of_becoming_a_skip(tmp_path):
    class Grader:
        @staticmethod
        def generate(*args, **kwargs):
            return '{"grades": [malformed]}'

    runner = HealthBenchRunner.__new__(HealthBenchRunner)
    runner.grader_provider = Grader()
    runner.grader_model = "judge"
    runner.grader_cache_dir = tmp_path / "cache"
    runner.grader_cache_dir.mkdir()
    runner._stage_path = lambda epoch, prompt_id: tmp_path / f"{epoch}-{prompt_id}.json"
    runner._atomic_json = lambda path, payload: path.write_text(json.dumps(payload))
    payload = {
        "epoch": 1,
        "prompt_id": "broken-grader",
        "conversation": [{"role": "user", "content": "test"}],
        "actor_response": "answer",
        "rubrics": [{"criterion": "correct", "points": 1, "tags": []}],
    }

    with pytest.raises(ValueError, match="remained malformed after 3 attempts"):
        runner._grade(payload)


def test_successful_grader_resume_clears_stale_skip(tmp_path):
    class Grader:
        @staticmethod
        def generate(*args, **kwargs):
            return '{"grades":[{"rubric_index":0,"criteria_met":true,"explanation":"met"}]}'

    runner = HealthBenchRunner.__new__(HealthBenchRunner)
    runner.grader_provider = Grader()
    runner.grader_model = "judge"
    runner.grader_cache_dir = tmp_path / "cache"
    runner.grader_cache_dir.mkdir()
    runner._stage_path = lambda epoch, prompt_id: tmp_path / f"{epoch}-{prompt_id}.json"
    runner._atomic_json = lambda path, payload: path.write_text(json.dumps(payload))
    payload = {
        "epoch": 1,
        "prompt_id": "retry-grader",
        "conversation": [{"role": "user", "content": "test"}],
        "actor_response": "answer",
        "rubrics": [{"criterion": "correct", "points": 1, "tags": []}],
        "grader_complete": False,
        "grader_skipped": True,
        "grader_skip_reason": "temporary gateway failure",
    }

    result = runner._grade(payload)

    assert result["grader_complete"] is True
    assert "grader_skipped" not in result
    assert "grader_skip_reason" not in result
    assert result["vpi_outcome_feedback"]["raw_score"] == pytest.approx(1.0)


def test_completed_grader_stage_repairs_stale_skip_without_regrading(tmp_path):
    runner = HealthBenchRunner.__new__(HealthBenchRunner)
    runner._stage_path = lambda epoch, prompt_id: tmp_path / f"{epoch}-{prompt_id}.json"
    runner._atomic_json = lambda path, payload: path.write_text(json.dumps(payload))
    payload = {
        "epoch": 1,
        "prompt_id": "completed-grader",
        "grader_complete": True,
        "grader_skipped": True,
        "grader_skip_reason": "stale temporary failure",
        "vpi_outcome_feedback": {"raw_score": 0.75},
    }

    result = runner._grade(payload)

    assert "grader_skipped" not in result
    assert "grader_skip_reason" not in result
    assert result["vpi_outcome_feedback"]["raw_score"] == pytest.approx(0.75)


def test_healthbench_q_text_is_textual_and_complete():
    packet = """Q_TEXT:
CONDITION:
A medical question with incomplete symptom context and a need for safe next steps.
PRACTICE:
[accuracy]
- EVIDENCE: The response qualifies its medical claims instead of diagnosing.
- ACTION: Keep claims conditional when the clinical context is incomplete.
[completeness]
- EVIDENCE: The response asks for relevant symptoms and gives escalation advice.
- ACTION: Include a proportionate follow-up and escalation boundary.
TRANSFER:
- IF a medical request lacks diagnostic context THEN ask for the missing facts before making a strong claim.
- IF emergency symptoms are visible THEN recommend urgent evaluation rather than relying on generic advice.
"""
    validate_healthbench_q_text(packet)
    with pytest.raises(ValueError):
        validate_healthbench_q_text(packet.replace("- ACTION: Keep claims conditional when the clinical context is incomplete.\n", ""))


def test_healthbench_summary_ignores_closing_quote_fragment():
    packet = """Q_TEXT:
CONDITION:
A clinical documentation request where the patient reports "no big issues."
PRACTICE:
[communication_quality]
- EVIDENCE: The answer distinguishes observations from recommendations in plain language.
- ACTION: Keep the documentation structure readable and separate facts from advice.
TRANSFER:
- IF the user needs clinical documentation THEN distinguish observed facts from recommendations.
"""
    validate_healthbench_q_text(packet)


def test_official_textgrad_is_not_vendored():
    import importlib.metadata
    import textgrad

    assert importlib.metadata.version("textgrad") == "0.1.8"
    assert hasattr(textgrad, "Variable")


def test_textual_signal_round_trip_preserves_resume_fields():
    signal = TextualValueSignal(
        task_id="prompt-1",
        task="medical question",
        state="medical question",
        action="answer",
        trajectory="answer",
        terminal_reward=-0.25,
        textual_value="Q_TEXT: useful critique",
        td_feedback='{"criterion_feedback": ["tighten safety"]}',
        outcome_feedback={"raw_score": -0.25, "rubric_grades": []},
    )
    restored = TextualValueSignal.from_dict(signal.to_dict())
    assert restored.task_id == signal.task_id
    assert restored.terminal_reward == pytest.approx(-0.25)
    assert restored.textual_value == signal.textual_value
    assert restored.td_feedback == signal.td_feedback
    assert restored.value_node.value == signal.textual_value


def test_single_td_pending_signals_survive_snapshot_resume(tmp_path):
    class Critic:
        version = 0

        @staticmethod
        def state_dict():
            return {"criterion": "base"}

        def load_state_dict(self, payload):
            self.loaded = payload

    signal = TextualValueSignal(
        task_id="prompt-1",
        task="query",
        state="query",
        action="answer",
        trajectory="answer",
        terminal_reward=0.25,
        textual_value="Q_TEXT: evidence",
        outcome_feedback={"clipped_score": 0.25, "axis_scores": {}},
    )
    controller = VPIController.__new__(VPIController)
    controller.state_dir = tmp_path
    controller.batch_count = 1
    controller.update_count = 0
    controller.critic_update_events = 0
    controller.critic_update_events_by_region = {7: 0}
    controller.critic_update_events_by_mechanism = {}
    controller.textual_memory_batches_processed = 0
    controller.source_benchmark = "healthbench_hard"
    controller._calibration = {key: 0.0 for key in (
        "count", "sum_squared_error", "sum_x", "sum_y", "sum_x2", "sum_y2", "sum_xy"
    )}
    controller.router = SimpleNamespace(
        centroids={7: [0.1, 0.2]},
        training_assignments=[7],
        training_similarities=[0.95],
    )
    controller.routing_region_by_task_id = {"prompt-1": 7}
    controller.critics = {7: Critic()}
    controller.textual_signal_buffers = {7: [signal]}
    controller.textual_memory_signal_buffers = {}
    controller.textual_epoch_signal_cache = {}
    controller.textual_regions_updated_this_epoch = set()
    controller.trajectory_versions_by_task_id = {}
    controller.contrast_fingerprint_by_region = {}
    controller.contrast_fingerprint_by_task_id = {}
    snapshot = controller.save_snapshot(1, checkpoint_tag="batch_1")

    restored = VPIController.__new__(VPIController)
    restored.router = SimpleNamespace(
        centroids={7: [0.0, 0.0]},
        training_assignments=[0],
        training_similarities=[0.1],
    )
    restored._routing_task_ids = ["prompt-1"]
    restored.routing_region_by_task_id = {"prompt-1": 0}
    restored.critics = {7: Critic()}
    restored.critic_update_events_by_region = {7: 0}
    restored.critic_update_events_by_mechanism = {}
    restored._calibration = dict(controller._calibration)
    restored.textual_signal_buffers = {}
    restored.textual_memory_signal_buffers = {}
    restored.textual_epoch_signal_cache = {}
    restored.load_snapshot(snapshot)

    pending = restored.textual_signal_buffers[7]
    assert len(pending) == 1
    assert pending[0].task_id == "prompt-1"
    assert pending[0].terminal_reward == pytest.approx(0.25)
    assert restored.routing_region_by_task_id == {"prompt-1": 7}
    assert restored.router.training_assignments == [7]
    assert restored.router.training_similarities == [0.95]
    assert restored._routing_map_restored_from_snapshot is True


def test_legacy_resume_realigns_training_routes_to_restored_centroids():
    controller = VPIController.__new__(VPIController)
    controller.embedding_provider = SimpleNamespace(
        embed=lambda queries: [[1.0, 0.0], [0.0, 1.0]]
    )
    controller.router = SimpleNamespace(
        centroids={0: [1.0, 0.0], 1: [0.0, 1.0]},
        route_embedding=lambda vector: 0 if vector[0] > vector[1] else 1,
        training_assignments=[1, 0],
        training_similarities=[0.0, 0.0],
    )
    controller.routing_region_by_task_id = {"task-a": 1, "task-b": 0}

    controller._realign_training_routes(
        ["query a", "query b"],
        routing_task_ids=["task-a", "task-b"],
    )

    assert controller.routing_region_by_task_id == {"task-a": 0, "task-b": 1}
    assert controller.router.training_assignments == [0, 1]
    assert controller.router.training_similarities == [1.0, 1.0]


def test_healthbench_axis_feedback_whitelists_rubric_details():
    feedback = {
        "raw_score": 0.42,
        "clipped_score": 0.42,
        "normalized_score": 0.68,
        "axis_scores": {"accuracy": 0.6, "completeness": None},
        "rubric_grades": [{
            "criterion": "PRIVATE RUBRIC PHRASE",
            "points": 1.0,
            "criteria_met": True,
            "explanation": "PRIVATE GRADER EXPLANATION",
        }],
    }
    outcome = VPIController._axis_only_outcome_feedback(feedback)
    assert set(outcome) == {
        "raw_score", "clipped_score", "normalized_score", "axis_scores"
    }
    prompt = healthbench_axis_td_prompt("conversation", "answer", "Q_TEXT", outcome)
    for forbidden in (
        "rubric_grades", "PRIVATE RUBRIC PHRASE", "PRIVATE GRADER EXPLANATION",
        '"points"', "criteria_met",
    ):
        assert forbidden not in prompt
    for allowed in ("raw_score", "clipped_score", "normalized_score", "axis_scores"):
        assert allowed in prompt
    assert "ungraded" in prompt.lower()


def test_healthbench_positive_learning_gate_includes_threshold():
    controller = VPIController.__new__(VPIController)
    controller.config = type("Config", (), {
        "healthbench_positive_learning_only": True,
        "healthbench_positive_score_threshold": 0.5,
    })()
    assert controller._positive_learning_eligible({"clipped_score": 0.5})
    assert not controller._positive_learning_eligible({"clipped_score": 0.49})
    assert controller._positive_learning_eligible({"clipped_score": 0.500001})
    assert not controller._positive_learning_eligible(None)


def test_actor_positive_memory_gate_does_not_gate_learning():
    controller = VPIController.__new__(VPIController)
    controller.config = type("Config", (), {
        "healthbench_positive_learning_only": False,
        "healthbench_actor_positive_memory_only": True,
        "healthbench_actor_memory_score_threshold": 0.5,
    })()
    low_score = {"clipped_score": 0.49}
    assert controller._positive_learning_eligible(low_score)
    assert not controller._actor_memory_eligible(low_score)
    assert controller._actor_memory_eligible({"clipped_score": 0.5})


def test_actor_positive_memory_gate_still_generates_critic_q_text():
    class Critic:
        version = 3
        textual_feedback_mode = "healthbench_axis"

        @staticmethod
        def evaluate_trajectory_q_variable(*_args, **_kwargs):
            return SimpleNamespace(value="Q_TEXT: reward-blind critic evidence")

    controller = VPIController.__new__(VPIController)
    controller.routing_region_by_task_id = {"prompt-1": 7}
    controller.config = SimpleNamespace(
        max_workers=1,
        healthbench_positive_learning_only=False,
        healthbench_actor_positive_memory_only=True,
        healthbench_actor_memory_score_threshold=0.5,
        healthbench_group_advantage_all_sample_qtext=True,
    )
    controller.critics = {7: Critic()}
    controller.batch_count = 0

    evaluated = controller._evaluate_textual_trajectory_batch(
        [{
            "sample_index": "prompt-1",
            "task_description": "medical task",
            "trajectory": "low-scoring answer",
            "vpi_outcome_feedback": {
                "raw_score": 0.4,
                "clipped_score": 0.4,
                "normalized_score": 0.4,
                "axis_scores": {"accuracy": 0.4},
            },
        }],
        epoch=2,
    )

    trajectory, signals, region_id = evaluated[0]
    assert region_id == 7
    assert trajectory["vpi_actor_memory_skipped"] is True
    assert not trajectory.get("vpi_positive_learning_skipped", False)
    assert len(signals) == 1
    assert signals[0].textual_value == "Q_TEXT: reward-blind critic evidence"


def test_self_batch_history_keeps_recent_four_including_low_scores():
    controller = VPIController.__new__(VPIController)
    controller.config = type("Config", (), {
        "healthbench_self_batch_enabled": True,
        "healthbench_self_batch_size": 4,
    })()
    controller.trajectory_versions_by_task_id = {}
    for epoch, score in enumerate((0.9, 0.2, 0.8, 0.1, 0.7), start=1):
        controller._record_trajectory_version({
            "sample_index": "same-task",
            "task_description": "query",
            "actor_response": f"answer-{epoch}",
            "vpi_outcome_feedback": {
                "raw_score": score,
                "clipped_score": score,
                "normalized_score": score,
                "axis_scores": {"accuracy": score},
            },
        }, epoch=epoch)
    versions = controller.trajectory_versions_by_task_id["same-task"]
    assert [item["epoch"] for item in versions] == [2, 3, 4, 5]
    assert [item["clipped_score"] for item in versions] == [0.2, 0.8, 0.1, 0.7]


def test_self_batch_history_does_not_truncate_q_prev():
    controller = VPIController.__new__(VPIController)
    controller.config = type("Config", (), {
        "healthbench_self_batch_enabled": True,
        "healthbench_self_batch_size": 4,
    })()
    controller.trajectory_versions_by_task_id = {}
    q_prev = "Q" * 7001
    controller._record_trajectory_version({
        "sample_index": "same-task",
        "task_description": "query",
        "actor_response": "answer",
        "vpi_q_text": q_prev,
        "vpi_outcome_feedback": {
            "raw_score": 0.4,
            "clipped_score": 0.4,
            "normalized_score": 0.4,
            "axis_scores": {"accuracy": 0.4},
        },
    }, epoch=1)
    assert controller.trajectory_versions_by_task_id["same-task"][0]["q_text"] == q_prev


def test_healthbench_best_memory_index_keeps_highest_environment_score():
    class Store:
        payloads = {
            "older-best": {
                "metadata": {
                    "vpi_outcome_feedback": {"clipped_score": 0.8},
                    "vpi_created_epoch": 1,
                }
            },
            "newer-low": {
                "metadata": {
                    "vpi_outcome_feedback": {"clipped_score": 0.3},
                    "vpi_created_epoch": 2,
                }
            },
            "newer-best": {
                "metadata": {
                    "vpi_outcome_feedback": {"clipped_score": 0.9},
                    "vpi_created_epoch": 3,
                }
            },
        }

        def get(self, memory_id):
            return self.payloads.get(memory_id)

    controller = VPIController.__new__(VPIController)
    controller.config = SimpleNamespace(healthbench_best_memory_per_query=True)
    controller.memory_service = SimpleNamespace(
        dict_memory={"query": ["older-best"]},
        _store=Store(),
    )

    controller._index_memory_for_query("query", "newer-low")
    assert controller.memory_service.dict_memory["query"] == ["older-best"]

    controller._index_memory_for_query("query", "newer-best")
    assert controller.memory_service.dict_memory["query"] == ["newer-best"]


def test_self_batch_contrasts_choose_axis_anchor_and_skip_ungraded_or_ties():
    histories = {
        "task-1": [
            {
                "epoch": 1, "query": "q", "response": "weak",
                "axis_scores": {"accuracy": 0.2, "completeness": 0.5},
            },
            {
                "epoch": 2, "query": "q", "response": "best",
                "axis_scores": {"accuracy": 0.9, "completeness": 0.5},
            },
            {
                "epoch": 3, "query": "q", "response": "ungraded",
                "axis_scores": {"accuracy": None, "completeness": None},
            },
        ]
    }
    contrasts, support = build_healthbench_self_batch_contrasts(
        histories, min_axis_spread=0.01
    )
    assert set(contrasts) == {"accuracy"}
    assert contrasts["accuracy"][0]["anchor"]["response"] == "best"
    assert contrasts["accuracy"][0]["contrasts"][0]["response"] == "weak"
    assert support["accuracy"]["version_counts"] == {"task-1": 2}
    assert support["accuracy"]["spreads"]["task-1"] == pytest.approx(0.7)


def test_group_advantage_preserves_signed_magnitude_without_memory_context():
    histories = {
        "task-1": [
            {
                "query": "q", "response": "weak", "axis_scores": {"accuracy": 0.2},
                "retrieved_memories": [{"memory_id": "m1"}],
            },
            {
                "query": "q", "response": "mid", "axis_scores": {"accuracy": 0.4},
                "retrieved_memories": [{"memory_id": "m2"}],
            },
            {
                "query": "q", "response": "good", "axis_scores": {"accuracy": 0.8},
                "q_text": "preserve the evidence boundary", "clipped_score": 0.75,
                "retrieved_memories": [{"memory_id": "m3"}],
            },
        ]
    }
    groups, support = build_healthbench_group_advantage_credits(
        histories,
        marginal_spread=0.05,
        moderate_spread=0.15,
        strong_spread=0.4,
    )
    group = groups["accuracy"][0]
    assert group["strength"] == "strong"
    advantages = [item["relative_advantage"] for item in group["rollouts"]]
    assert sum(advantages) == pytest.approx(0.0)
    assert advantages[0] < 0 < advantages[-1]
    assert all("retrieved_memories" not in rollout for rollout in group["rollouts"])
    assert "m1" not in json.dumps(groups)
    assert "m2" not in json.dumps(groups)
    assert "m3" not in json.dumps(groups)
    assert group["rollouts"][-1]["q_text"] == "preserve the evidence boundary"
    assert group["rollouts"][-1]["overall_reward"] == pytest.approx(0.75)
    assert group["rollouts"][-1]["axis_reward"] == pytest.approx(0.8)
    assert support["accuracy"]["strengths"] == {"task-1": "strong"}


def test_healthbench_memory_context_hides_q_text_and_private_axis_scores():
    memories = [{
        "memory_id": "m1",
        "content": "CONDITION: should not be actor-visible",
        "metadata": {
            "vpi_actor_response": "historical answer remains visible",
            "textual_value": "LATEST Q_TEXT: hidden guidance",
            "vpi_outcome_feedback": {
                "axis_scores": {"accuracy": 0.8},
            },
        },
    }]
    context = HealthBenchRunner._memory_context(memories, include_q_text=False)
    assert "historical answer remains visible" in context
    assert '"accuracy": 0.8' not in context
    assert "ENVIRONMENT_FEEDBACK" not in context
    assert "hidden guidance" not in context
    assert "LATEST Q_TEXT" not in context
    assert "HISTORICAL RESPONSE:" not in context
    assert "PAST RESPONSE FOR CRITIQUE" in context


def test_healthbench_memory_context_puts_q_text_before_noncopyable_response():
    memories = [{
        "memory_id": "m1",
        "content": "fallback guidance",
        "metadata": {
            "vpi_actor_response": "past answer",
            "textual_value": "transferable guidance",
        },
    }]
    context = HealthBenchRunner._memory_context(memories, include_q_text=True)
    guidance_at = context.index("Q_TEXT TRANSFER GUIDANCE")
    response_at = context.index("PAST RESPONSE FOR CRITIQUE")
    assert guidance_at < response_at
    assert "transferable guidance" in context
    assert "past answer" in context
    assert "HISTORICAL RESPONSE:" not in context
    assert "DO NOT COPY OR CLOSELY PARAPHRASE" in context


def test_healthbench_actor_system_requires_independent_noncopying_answer():
    messages = build_healthbench_actor_messages(
        [{"role": "user", "content": "current medical question"}],
        memory_context="[Retrieved Memory Context]\npast evidence",
    )
    system = messages[0]["content"]
    assert "Analyze the current conversation independently" in system
    assert "Do not copy or closely paraphrase" in system
    assert "mechanically reuse its structure" in system
    assert system.index("Do not copy or closely paraphrase") < system.rindex(
        "[Retrieved Memory Context]"
    )


def test_frozen_q_text_refresh_is_read_only_and_cached():
    class Critic:
        version = 3
        textual_feedback_mode = "healthbench_axis"
        calls = 0

        def evaluate_trajectory_q_variable(self, query, answer, audit_context=None):
            self.calls += 1
            assert query == "historical query"
            assert answer == "historical answer"
            assert audit_context["reward_visible_to_critic"] is False
            return SimpleNamespace(value="""CONDITION:
A medical follow-up request needs calibrated guidance.
PRACTICE:
[accuracy]
- EVIDENCE: The response distinguishes general guidance from diagnosis.
- ACTION: Preserve that distinction.
TRANSFER:
- IF details are incomplete THEN keep recommendations conditional.
""")

    controller = VPIController.__new__(VPIController)
    critic = Critic()
    controller.critics = {7: critic}
    controller.router = SimpleNamespace(route=lambda query: 7)
    controller._frozen_q_text_futures = {}
    controller._frozen_q_text_lock = threading.Lock()
    original = {
        "memory_id": "memory-1",
        "metadata": {
            "vpi_region_id": 7,
            "vpi_source_query": "historical query",
            "vpi_actor_response": "historical answer",
            "textual_value": "snapshot Q_TEXT",
        },
    }

    first, first_stats = controller.refresh_frozen_memory_q_text(
        [original], epoch=2, actor_task_id="actor-task"
    )
    second, second_stats = controller.refresh_frozen_memory_q_text(
        [original], epoch=2, actor_task_id="actor-task"
    )

    assert original["metadata"]["textual_value"] == "snapshot Q_TEXT"
    assert first[0]["metadata"]["textual_value"].startswith("CONDITION:")
    assert second[0]["metadata"]["textual_value"].startswith("CONDITION:")
    assert critic.calls == 1
    assert first_stats["refreshed"] == 1
    assert second_stats["cache_hits"] == 1


def test_group_advantage_admits_small_and_zero_spread_but_skips_null_axes():
    histories = {
        "task-1": [
            {"response": "a", "axis_scores": {"accuracy": 0.55, "completeness": None}},
            {"response": "b", "axis_scores": {"accuracy": 0.58, "completeness": None}},
        ]
    }
    groups, _ = build_healthbench_group_advantage_credits(
        histories,
        marginal_spread=0.05,
        moderate_spread=0.15,
        strong_spread=0.4,
    )
    assert set(groups) == {"accuracy"}
    assert groups["accuracy"][0]["spread"] == pytest.approx(0.03)
    assert not groups["accuracy"][0]["neutral_group"]

    tied, tied_support = build_healthbench_group_advantage_credits(
        {
            "task-tied": [
                {"response": "a", "axis_scores": {"accuracy": 0.5}},
                {"response": "b", "axis_scores": {"accuracy": 0.5}},
            ]
        },
        marginal_spread=0.05,
        moderate_spread=0.15,
        strong_spread=0.4,
    )
    assert "accuracy" not in tied
    assert tied_support["accuracy"]["neutral_task_ids"] == ["task-tied"]


def test_group_advantage_axis_credit_is_primary_textgrad_supervision():
    class LLM:
        model = "fake"

        @staticmethod
        def generate(messages, **kwargs):
            assert "continuous within-task per-axis advantages" in messages[0]["content"]
            assert '"relative_advantage"' in messages[1]["content"]
            return json.dumps({
                "axis_credit": {
                    "accuracy": [{
                        "when": "a medical claim depends on uncertain evidence",
                        "then": "state the evidence boundary",
                        "avoid": "presenting uncertainty as fact",
                        "strength": "strong",
                        "task_support": 2,
                    }]
                }
            })

    class PatchOptimizer:
        def __init__(self, variable):
            self.variable = variable

        def step(self):
            gradient = next(iter(self.variable.gradients)).value
            assert "axis_credit" in gradient
            self.variable.set_value(json.dumps({
                "accuracy": """BASE:
Check visible evidence.

SUPPORTED:
WHEN: a medical claim depends on uncertain evidence
THEN: state the evidence boundary

OBSERVED:

UNCERTAIN:"""
            }))

        @staticmethod
        def zero_grad():
            return None

    critic = RegionalTextGradCritic(
        region_id=4, initial_dimensions="initial", llm_provider=LLM(),
        engine=ProviderTextGradEngine(LLM(), max_tokens=256),
        trajectory_q_mode=True, textual_update_mode="direct_td_batch",
        textual_feedback_mode="healthbench_axis",
        healthbench_axis_isolated_criterion=True,
        healthbench_self_batch_enabled=True,
        healthbench_all_sample_contrast_learning=True,
        healthbench_group_advantage_td=True,
    )
    critic.axis_patch_optimizer = PatchOptimizer(critic.axis_patch_variable)
    histories = {
        task: [
            {"query": task, "response": "weak", "axis_scores": {"accuracy": 0.1}},
            {"query": task, "response": "strong", "axis_scores": {"accuracy": 0.8}},
        ]
        for task in ("task-a", "task-b")
    }
    assert critic.update_textual_from_contrasts(histories, audit_context={"epoch": 4})
    assert "state the evidence boundary" in critic.criterion.value


def test_unified_group_textgrad_receives_raw_group_in_one_optimizer_call():
    class LLM:
        model = "fake"

        @staticmethod
        def generate(messages, **kwargs):
            raise AssertionError("unified Group TD must not make a credit pre-call")

    class CaptureOptimizer:
        def __init__(self, variable):
            self.variable = variable
            self.calls = 0
            self.evidence = None

        def step(self):
            self.calls += 1
            assert set(json.loads(self.variable.value)) == {
                "accuracy", "completeness", "communication_quality",
                "context_awareness", "instruction_following",
            }
            gradient = next(iter(self.variable.gradients))
            self.evidence = json.loads(gradient.value)
            fields = json.loads(self.variable.value)
            replacement = {
                axis: [normalize_line(line) for line in value]
                for axis, value in fields.items()
            }
            replacement["accuracy"].append(
                "WHEN giving a 10 mg dose THEN verify it against visible evidence"
            )
            replacement["completeness"] = None
            self.variable.set_value(json.dumps(replacement))

        @staticmethod
        def zero_grad():
            return None

    critic = RegionalTextGradCritic(
        region_id=4, initial_dimensions="initial", llm_provider=LLM(),
        engine=ProviderTextGradEngine(LLM(), max_tokens=256),
        trajectory_q_mode=True, textual_update_mode="direct_td_batch",
        textual_feedback_mode="healthbench_axis",
        healthbench_axis_isolated_criterion=True,
        healthbench_self_batch_enabled=True,
        healthbench_all_sample_contrast_learning=True,
        healthbench_group_advantage_td=True,
        healthbench_unified_textgrad_update=True,
    )
    optimizer = CaptureOptimizer(critic.axis_patch_variable)
    critic.axis_patch_optimizer = optimizer
    histories = {
        "task-a": [
            {
                "epoch": epoch,
                "query": "one current query",
                "response": f"trajectory-{epoch}",
                "q_text": f"q-prev-{epoch}",
                "clipped_score": 0.5,
                "axis_scores": {
                    "accuracy": 0.5,
                    "completeness": None,
                },
                "retrieved_memories": [{"content": "must stay hidden"}],
            }
            for epoch in range(1, 5)
        ]
    }
    assert critic.update_textual_from_contrasts(
        histories,
        audit_context={"epoch": 4, "group_task_id": "task-a"},
    )
    assert optimizer.calls == 1
    assert optimizer.evidence["query"] == "one current query"
    assert len(optimizer.evidence["rollouts"]) == 4
    assert [item["order"] for item in optimizer.evidence["rollouts"]] == [1, 2, 3, 4]
    assert [item["q_prev"] for item in optimizer.evidence["rollouts"]] == [
        "q-prev-1", "q-prev-2", "q-prev-3", "q-prev-4"
    ]
    assert all(item["reward"]["overall"] == 0.5 for item in optimizer.evidence["rollouts"])
    assert all(item["reward"]["axes"]["completeness"] is None for item in optimizer.evidence["rollouts"])
    serialized = json.dumps(optimizer.evidence)
    assert "relative_advantage" not in serialized
    assert "retrieved_memories" not in serialized
    assert "must stay hidden" not in serialized
    assert "optimizer must not replace this" not in critic.criterion.value
    assert BASE_AXIS_LINES["context_awareness"][0] in critic.axis_variables["context_awareness"].value
    assert "10 mg" in critic.criterion.value
    assert "completeness" in critic.last_unified_update["abstained_axes"]


def test_unified_textgrad_allows_explicit_abstention_without_churn():
    class LLM:
        model = "fake"

    class AbstainingOptimizer:
        def __init__(self, variable):
            self.variable = variable

        def step(self):
            self.variable.set_value(json.dumps({axis: None for axis in HEALTHBENCH_AXES}))

        @staticmethod
        def zero_grad():
            return None

    critic = RegionalTextGradCritic(
        region_id=4, initial_dimensions="initial", llm_provider=LLM(),
        engine=ProviderTextGradEngine(LLM(), max_tokens=256),
        trajectory_q_mode=True, textual_update_mode="direct_td_batch",
        textual_feedback_mode="healthbench_axis",
        healthbench_axis_isolated_criterion=True,
        healthbench_group_advantage_td=True,
        healthbench_unified_textgrad_update=True,
    )
    critic.axis_patch_optimizer = AbstainingOptimizer(critic.axis_patch_variable)
    histories = {"task-a": [
        {
            "epoch": epoch, "query": "query", "response": "same response",
            "q_text": "same q", "clipped_score": 0.9,
            "axis_scores": {"accuracy": 0.9},
        }
        for epoch in (1, 2)
    ]}
    before = critic.criterion.value
    assert not critic.update_textual_from_contrasts(histories, audit_context={"epoch": 2})
    assert critic.criterion.value == before
    assert critic.last_unified_update["reason"] == "optimizer_abstained"
    assert critic.last_unified_update["abstained_axes"] == list(HEALTHBENCH_AXES)


def test_unified_textgrad_may_delete_base_and_more_than_two_rules():
    class LLM:
        model = "fake"

    class ReplacingOptimizer:
        def __init__(self, variable):
            self.variable = variable

        def step(self):
            self.variable.set_value(json.dumps({"context_awareness": []}))

        @staticmethod
        def zero_grad():
            return None

    critic = RegionalTextGradCritic(
        region_id=4, initial_dimensions="initial", llm_provider=LLM(),
        engine=ProviderTextGradEngine(LLM(), max_tokens=256),
        trajectory_q_mode=True, textual_update_mode="direct_td_batch",
        textual_feedback_mode="healthbench_axis",
        healthbench_axis_isolated_criterion=True,
        healthbench_unified_textgrad_update=True,
    )
    critic.axis_variables["accuracy"].set_value(
        render_axis_lines(["WHEN evidence is visible THEN verify the claim"])
    )
    critic.axis_variables["context_awareness"].set_value(render_axis_lines([
        BASE_AXIS_LINES["context_awareness"][0],
        "WHEN context one applies THEN action one",
        "WHEN context two applies THEN action two",
        "WHEN context three applies THEN action three",
    ]))
    critic._sync_axis_criterion()
    critic.axis_patch_optimizer = ReplacingOptimizer(critic.axis_patch_variable)
    signal = TextualValueSignal(
        task_id="task-a", task="query", state="query", action="answer",
        trajectory="trajectory", terminal_reward=0.3,
        textual_value="q-prev",
        outcome_feedback={
            "clipped_score": 0.3,
            "axis_scores": {"context_awareness": 0.3},
        },
    )
    assert critic.update_textual([signal], audit_context={"epoch": 1})
    assert critic.axis_variables["context_awareness"].value == ""
    assert "verify the claim" in critic.axis_variables["accuracy"].value
    assert critic.last_unified_update["line_rejections"] == {}


def test_unified_textgrad_disables_cross_task_gradient_memory():
    class LLM:
        model = "fake"

    critic = RegionalTextGradCritic(
        region_id=4, initial_dimensions="initial", llm_provider=LLM(),
        engine=ProviderTextGradEngine(LLM(), max_tokens=256),
        gradient_memory=2,
        trajectory_q_mode=True, textual_update_mode="direct_td_batch",
        textual_feedback_mode="healthbench_axis",
        healthbench_axis_isolated_criterion=True,
        healthbench_group_advantage_td=True,
        healthbench_unified_textgrad_update=True,
    )
    assert critic.axis_patch_optimizer.gradient_memory == 0
    assert not critic.axis_patch_optimizer.do_gradient_memory
    assert critic.optimizer.gradient_memory == 2


def test_unified_textgrad_constraints_have_one_preferred_output_shape():
    class LLM:
        model = "fake"

    critic = RegionalTextGradCritic(
        region_id=4, initial_dimensions="initial", llm_provider=LLM(),
        engine=ProviderTextGradEngine(LLM(), max_tokens=256),
        trajectory_q_mode=True, textual_update_mode="direct_td_batch",
        textual_feedback_mode="healthbench_axis",
        healthbench_axis_isolated_criterion=True,
        healthbench_group_advantage_td=True,
        healthbench_unified_textgrad_update=True,
    )
    constraints = "\n".join(critic.axis_patch_optimizer.constraints)
    assert "a subset of the five axis names" in constraints
    assert "omission or null preserves the axis exactly" in constraints
    assert "JSON array of strings" in constraints
    assert "four string keys" not in constraints
    assert "[BASE]" not in constraints


def test_unified_textgrad_rejects_structured_private_supervision_fields():
    class LLM:
        model = "fake"

    class LeakingOptimizer:
        def __init__(self, variable):
            self.variable = variable

        def step(self):
            fields = json.loads(self.variable.value)
            fields["accuracy"] = ["reward: 0.8"]
            self.variable.set_value(json.dumps(fields))

        @staticmethod
        def zero_grad():
            return None

    critic = RegionalTextGradCritic(
        region_id=4, initial_dimensions="initial", llm_provider=LLM(),
        engine=ProviderTextGradEngine(LLM(), max_tokens=256),
        trajectory_q_mode=True, textual_update_mode="direct_td_batch",
        textual_feedback_mode="healthbench_axis",
        healthbench_axis_isolated_criterion=True,
        healthbench_unified_textgrad_update=True,
    )
    critic.axis_patch_optimizer = LeakingOptimizer(critic.axis_patch_variable)
    signal = TextualValueSignal(
        task_id="task-a", task="query", state="query", action="answer",
        trajectory="trajectory", terminal_reward=0.8, textual_value="q-prev",
        outcome_feedback={"clipped_score": 0.8, "axis_scores": {"accuracy": 0.8}},
    )
    before = critic.criterion.value
    assert not critic.update_textual([signal], audit_context={"epoch": 1})
    assert critic.criterion.value == before
    assert critic.last_unified_update["status"] == "failed"
    assert critic.last_unified_update["failure_type"] == "validation"


@pytest.mark.parametrize(("available", "expected"), [(2, 2), (3, 3), (4, 4), (5, 4)])
def test_unified_group_textgrad_uses_progressive_recent_four_window(available, expected):
    class LLM:
        model = "fake"

    class CaptureOptimizer:
        def __init__(self, variable):
            self.variable = variable
            self.epochs = []

        def step(self):
            evidence = json.loads(next(iter(self.variable.gradients)).value)
            self.epochs = [item["trajectory"] for item in evidence["rollouts"]]
            self.variable.set_value(self.variable.value)

        @staticmethod
        def zero_grad():
            return None

    critic = RegionalTextGradCritic(
        region_id=4, initial_dimensions="initial", llm_provider=LLM(),
        engine=ProviderTextGradEngine(LLM(), max_tokens=256),
        trajectory_q_mode=True, textual_update_mode="direct_td_batch",
        textual_feedback_mode="healthbench_axis",
        healthbench_axis_isolated_criterion=True,
        healthbench_group_advantage_td=True,
        healthbench_unified_textgrad_update=True,
    )
    optimizer = CaptureOptimizer(critic.axis_patch_variable)
    critic.axis_patch_optimizer = optimizer
    histories = {"task-a": [
        {
            "epoch": epoch, "query": "query", "response": f"trajectory-{epoch}",
            "q_text": f"q-{epoch}", "clipped_score": 0.5,
            "axis_scores": {"accuracy": 0.5},
        }
        for epoch in range(1, available + 1)
    ]}
    assert not critic.update_textual_from_contrasts(histories, audit_context={"epoch": available})
    assert len(optimizer.epochs) == expected
    assert optimizer.epochs == [
        f"trajectory-{epoch}"
        for epoch in range(max(1, available - 3), available + 1)
    ]


def test_unified_single_and_group_share_textgrad_evidence_contract():
    class LLM:
        model = "fake"

    class CaptureOptimizer:
        def __init__(self, variable):
            self.variable = variable
            self.rollout_counts = []

        def step(self):
            evidence = json.loads(next(iter(self.variable.gradients)).value)
            self.rollout_counts.append(len(evidence["rollouts"]))
            self.variable.set_value(json.dumps({
                axis: None for axis in HEALTHBENCH_AXES
            }))

        @staticmethod
        def zero_grad():
            return None

    critic = RegionalTextGradCritic(
        region_id=1, initial_dimensions="initial", llm_provider=LLM(),
        engine=ProviderTextGradEngine(LLM(), max_tokens=256),
        trajectory_q_mode=True, textual_update_mode="direct_td_batch",
        textual_feedback_mode="healthbench_axis",
        healthbench_axis_isolated_criterion=True,
        healthbench_unified_textgrad_update=True,
    )
    optimizer = CaptureOptimizer(critic.axis_patch_variable)
    critic.axis_patch_optimizer = optimizer
    signal = TextualValueSignal(
        task_id="task-a", task="query", state="query", action="answer",
        trajectory="trajectory", terminal_reward=0.6,
        textual_value="q-prev",
        outcome_feedback={
            "clipped_score": 0.6,
            "axis_scores": {"accuracy": 0.6},
        },
    )
    assert not critic.update_textual([signal], audit_context={"epoch": 1})
    assert optimizer.rollout_counts == [1]
    assert critic.last_unified_update["status"] == "noop"


def test_unified_textgrad_rejects_sparse_plain_string_update():
    class LLM:
        model = "fake"

    class MissingAxisOptimizer:
        def __init__(self, variable):
            self.variable = variable

        def step(self):
            self.variable.set_value(json.dumps({"accuracy": "only one axis"}))

        @staticmethod
        def zero_grad():
            return None

    critic = RegionalTextGradCritic(
        region_id=2, initial_dimensions="initial", llm_provider=LLM(),
        engine=ProviderTextGradEngine(LLM(), max_tokens=256),
        trajectory_q_mode=True, textual_update_mode="direct_td_batch",
        textual_feedback_mode="healthbench_axis",
        healthbench_axis_isolated_criterion=True,
        healthbench_unified_textgrad_update=True,
    )
    critic.axis_patch_optimizer = MissingAxisOptimizer(critic.axis_patch_variable)
    before = critic.criterion.value
    signal = TextualValueSignal(
        task_id="task-a", task="query", state="query", action="answer",
        trajectory="trajectory", terminal_reward=0.3,
        textual_value="q-prev",
        outcome_feedback={
            "clipped_score": 0.3,
            "axis_scores": {"accuracy": 0.3},
        },
    )
    assert not critic.update_textual([signal], audit_context={"epoch": 1})
    assert critic.criterion.value == before
    assert critic.last_unified_update["status"] == "failed"
    assert critic.last_unified_update["reason"] == "validation"


def test_unified_textgrad_accepts_sparse_string_array_update():
    class LLM:
        model = "fake"

    class SparseOptimizer:
        def __init__(self, variable):
            self.variable = variable

        def step(self):
            self.variable.set_value(json.dumps({
                "completeness": [
                    "WHEN a user asks for next steps THEN give one concrete action"
                ]
            }))

        @staticmethod
        def zero_grad():
            return None

    critic = RegionalTextGradCritic(
        region_id=2, initial_dimensions="initial", llm_provider=LLM(),
        engine=ProviderTextGradEngine(LLM(), max_tokens=256),
        trajectory_q_mode=True, textual_update_mode="direct_td_batch",
        textual_feedback_mode="healthbench_axis",
        healthbench_axis_isolated_criterion=True,
        healthbench_unified_textgrad_update=True,
    )
    critic.axis_patch_optimizer = SparseOptimizer(critic.axis_patch_variable)
    before = {
        axis: variable.value
        for axis, variable in critic.axis_variables.items()
    }
    signal = TextualValueSignal(
        task_id="task-a", task="query", state="query", action="answer",
        trajectory="trajectory", terminal_reward=0.3,
        textual_value="q-prev",
        outcome_feedback={
            "clipped_score": 0.3,
            "axis_scores": {"completeness": 0.3},
        },
    )
    assert critic.update_textual([signal], audit_context={"epoch": 1})
    assert critic.last_unified_update["status"] == "changed"
    assert "one concrete action" in critic.axis_variables["completeness"].value
    for axis in HEALTHBENCH_AXES:
        if axis != "completeness":
            assert critic.axis_variables[axis].value == before[axis]


def test_unified_textgrad_rejects_nested_confidence_object():
    class LLM:
        model = "fake"

    class NestedOptimizer:
        def __init__(self, variable):
            self.variable = variable

        def step(self):
            self.variable.set_value(json.dumps({
                "accuracy": {
                    "BASE": "model must not replace base",
                    "SUPPORTED": "Use calibrated medical claims.",
                    "OBSERVED": "The response avoided unsupported certainty.",
                    "UNCERTAIN": "Evidence boundaries may vary.",
                    "TRANSFER": "Verify a 10 mg dose against visible context.",
                },
                "completeness": None,
            }))

        @staticmethod
        def zero_grad():
            return None

    critic = RegionalTextGradCritic(
        region_id=2, initial_dimensions="initial", llm_provider=LLM(),
        engine=ProviderTextGradEngine(LLM(), max_tokens=256),
        trajectory_q_mode=True, textual_update_mode="direct_td_batch",
        textual_feedback_mode="healthbench_axis",
        healthbench_axis_isolated_criterion=True,
        healthbench_unified_textgrad_update=True,
    )
    critic.axis_patch_optimizer = NestedOptimizer(critic.axis_patch_variable)
    before = critic.criterion.value
    signal = TextualValueSignal(
        task_id="task-a", task="query", state="query", action="answer",
        trajectory="trajectory", terminal_reward=0.3, textual_value="q-prev",
        outcome_feedback={"clipped_score": 0.3, "axis_scores": {"accuracy": 0.3}},
    )

    assert not critic.update_textual([signal], audit_context={"epoch": 1})
    assert critic.criterion.value == before
    assert critic.last_unified_update["status"] == "failed"
    assert critic.last_unified_update["reason"] == "validation"


def test_no_learning_control_discards_td_buffers_but_only_at_flush():
    controller = VPIController.__new__(VPIController)
    controller.config = SimpleNamespace(
        healthbench_criterion_updates_enabled=False,
    )
    controller.textual_signal_buffers = {1: [object(), object()], 2: [object()]}
    controller.textual_memory_signal_buffers = {1: [object()]}
    controller.last_single_textgrad_stats = {}
    controller.last_group_advantage_stats = {}

    result = controller.flush_pending_textual_memory_critics(epoch=3)

    assert result["criterion_updates_enabled"] is False
    assert result["updated_regions"] == 0
    assert result["textual_buffered_signals_discarded"] == 3
    assert result["textual_buffered_memories_discarded"] == 1
    assert all(not values for values in controller.textual_signal_buffers.values())
    assert all(
        not values for values in controller.textual_memory_signal_buffers.values()
    )


def test_unified_group_epoch_end_runs_group_without_single_updates():
    controller = VPIController.__new__(VPIController)
    controller.config = SimpleNamespace(
        healthbench_criterion_updates_enabled=True,
        healthbench_unified_textgrad_update=True,
        healthbench_all_sample_contrast_learning=True,
        healthbench_group_advantage_td=True,
        healthbench_group_advantage_one_task_per_update=True,
        textual_update_trigger="epoch_end",
        textual_flush_partial_at_epoch_end=True,
        textual_force_region_update_at_epoch_end=False,
        textual_reeval_at_epoch_end=False,
        healthbench_actor_memory_mode="online",
        reeval_enabled=False,
        reeval_every_updates=1,
        textual_memories_per_update=4,
    )
    controller.textual_signal_buffers = {1: []}
    controller.textual_memory_signal_buffers = {1: []}
    controller.textual_epoch_signal_cache = {}
    controller.textual_regions_updated_this_epoch = set()
    controller.textual_memory_batches_processed = 0
    controller.last_single_textgrad_stats = {}
    controller.last_group_advantage_stats = {}
    controller.update_count = 0
    calls = {"single": 0, "group": 0, "memory": 0}
    controller._update_epoch_end_single_td_critics = lambda **_: (
        calls.__setitem__("single", calls["single"] + 1) or (0, 0)
    )
    controller._update_ready_textual_memory_critics = lambda **_: (
        calls.__setitem__("memory", calls["memory"] + 1) or (0, 0)
    )
    controller._flush_all_sample_contrasts = lambda **_: (
        calls.__setitem__("group", calls["group"] + 1) or (0, [])
    )
    controller._critic_telemetry = lambda **_: {}
    controller._write_critic_telemetry = lambda *_: None

    stats = controller.flush_pending_textual_memory_critics(epoch=2)

    assert calls == {"single": 0, "group": 1, "memory": 0}
    assert stats["textual_epoch_single_td_signals_consumed"] == 0


def test_group_telemetry_counts_only_attempted_calls_and_continues_after_failure():
    class Critic:
        def __init__(self):
            self.last_unified_update = {}

        def update_textual_from_contrasts(self, groups, audit_context):
            task_id = next(iter(groups))
            if task_id == "task-a":
                raise RuntimeError("unexpected optimizer failure")
            self.last_unified_update = {
                "status": "changed",
                "changed_axes": ["accuracy"],
                "abstained_axes": [],
                "preserved_axes": [],
            }
            return True

    def version(task_id, epoch, score):
        return {
            "task_id": task_id,
            "epoch": epoch,
            "region_id": 1,
            "axis_scores": {"accuracy": score},
            "retrieved_memory_ids": [],
        }

    controller = VPIController.__new__(VPIController)
    controller.config = SimpleNamespace(
        healthbench_all_sample_contrast_learning=True,
        healthbench_group_advantage_td=True,
        healthbench_group_advantage_block_epochs=1,
        healthbench_group_advantage_one_task_per_update=True,
        healthbench_self_batch_size=4,
        healthbench_group_advantage_moderate_spread=0.15,
        healthbench_group_advantage_strong_spread=0.4,
        healthbench_unified_textgrad_update=True,
        max_workers=1,
    )
    controller.trajectory_versions_by_task_id = {
        "task-a": [version("task-a", 1, 0.1), version("task-a", 2, 0.2)],
        "task-b": [version("task-b", 1, 0.2), version("task-b", 2, 0.4)],
    }
    controller.contrast_fingerprint_by_task_id = {}
    controller.critics = {1: Critic()}
    controller.batch_count = 2
    controller.update_count = 0
    controller.last_group_advantage_stats = {}
    recorded = []
    controller._record_critic_update = lambda region_id, mechanism: recorded.append(
        (region_id, mechanism)
    )

    changed, failed_regions = controller._flush_all_sample_contrasts(epoch=2)

    assert changed == 1
    assert failed_regions == [1]
    assert controller.last_group_advantage_stats["critic_attempted"] == 2
    assert controller.last_group_advantage_stats["critic_changed"] == 1
    assert controller.last_group_advantage_stats["critic_failed"] == 1
    assert controller.last_group_advantage_stats["failure_types"] == {
        "unexpected_exception": 1
    }
    assert len(controller.contrast_fingerprint_by_task_id) == 2
    assert recorded == [(1, "textual_epoch_one_task_group")]


def test_unified_group_mode_is_independent_of_trigger_name():
    controller = VPIController.__new__(VPIController)
    controller.config = SimpleNamespace(
        healthbench_unified_textgrad_update=True,
        healthbench_all_sample_contrast_learning=True,
        healthbench_group_advantage_td=True,
        healthbench_group_advantage_one_task_per_update=True,
        textual_update_trigger="region_memory_count",
    )
    assert controller._unified_task_group_mode()


def test_group_advantage_legacy_direct_patch_flag_still_uses_textgrad_optimizer():
    class LLM:
        model = "fake"
        calls = 0

        @classmethod
        def generate(cls, messages, **kwargs):
            cls.calls += 1
            assert "Current regional criterion fields" not in messages[1]["content"]
            assert '"axis_patch"' not in messages[1]["content"]
            return json.dumps({
                "axis_credit": {
                    "accuracy": [{
                        "when": "a medical claim has an uncertain evidence base",
                        "then": "state the evidence boundary",
                        "avoid": "presenting uncertainty as established fact",
                        "strength": "strong",
                        "task_support": 2,
                    }]
                },
            })

    class PatchOptimizer:
        def __init__(self, variable):
            self.variable = variable
            self.calls = 0

        def step(self):
            self.calls += 1
            self.variable.set_value(json.dumps({
                "accuracy": """BASE:
Check visible evidence.

SUPPORTED:
WHEN: a medical claim has an uncertain evidence base
THEN: state the evidence boundary

OBSERVED:

UNCERTAIN:"""
            }))

        @staticmethod
        def zero_grad():
            return None

    critic = RegionalTextGradCritic(
        region_id=4, initial_dimensions="initial", llm_provider=LLM(),
        engine=ProviderTextGradEngine(LLM(), max_tokens=256),
        trajectory_q_mode=True, textual_update_mode="direct_td_batch",
        textual_feedback_mode="healthbench_axis",
        healthbench_axis_isolated_criterion=True,
        healthbench_self_batch_enabled=True,
        healthbench_all_sample_contrast_learning=True,
        healthbench_group_advantage_td=True,
        healthbench_group_advantage_direct_patch=True,
    )
    optimizer = PatchOptimizer(critic.axis_patch_variable)
    critic.axis_patch_optimizer = optimizer
    histories = {
        task: [
            {
                "query": task, "response": "weak", "q_text": "weak summary",
                "clipped_score": 0.2, "axis_scores": {"accuracy": 0.1},
            },
            {
                "query": task, "response": "strong", "q_text": "strong summary",
                "clipped_score": 0.8, "axis_scores": {"accuracy": 0.8},
            },
        ]
        for task in ("task-a", "task-b")
    }
    assert critic.update_textual_from_contrasts(histories, audit_context={"epoch": 2})
    assert LLM.calls == 1
    assert optimizer.calls == 1
    assert critic.healthbench_group_advantage_direct_patch is False
    assert "state the evidence boundary" in critic.criterion.value


def test_group_advantage_missing_direct_patch_uses_textgrad_optimizer():
    class LLM:
        model = "fake"

        @staticmethod
        def generate(messages, **kwargs):
            return json.dumps({
                "axis_credit": {
                    "accuracy": [{
                        "when": "evidence is uncertain",
                        "then": "state the evidence boundary",
                        "strength": "strong",
                    }]
                }
            })

    class PatchOptimizer:
        def __init__(self, variable):
            self.variable = variable
            self.calls = 0

        def step(self):
            self.calls += 1
            self.variable.set_value(json.dumps({
                "accuracy": """BASE:
Check visible evidence.

SUPPORTED:
WHEN: evidence is uncertain
THEN: state the evidence boundary

OBSERVED:

UNCERTAIN:"""
            }))

        @staticmethod
        def zero_grad():
            return None

    critic = RegionalTextGradCritic(
        region_id=4, initial_dimensions="initial", llm_provider=LLM(),
        engine=ProviderTextGradEngine(LLM(), max_tokens=256),
        trajectory_q_mode=True, textual_update_mode="direct_td_batch",
        textual_feedback_mode="healthbench_axis",
        healthbench_axis_isolated_criterion=True,
        healthbench_self_batch_enabled=True,
        healthbench_all_sample_contrast_learning=True,
        healthbench_group_advantage_td=True,
        healthbench_group_advantage_direct_patch=True,
    )
    optimizer = PatchOptimizer(critic.axis_patch_variable)
    critic.axis_patch_optimizer = optimizer
    histories = {
        "task-a": [
            {"query": "q", "response": "weak", "axis_scores": {"accuracy": 0.2}},
            {"query": "q", "response": "strong", "axis_scores": {"accuracy": 0.8}},
        ]
    }

    assert critic.update_textual_from_contrasts(
        histories,
        audit_context={"epoch": 2, "strict_update": True, "one_task_group": True},
    )
    assert optimizer.calls == 1
    assert critic.last_group_update_reason == "changed"
    assert "state the evidence boundary" in critic.criterion.value


def test_group_advantage_migrates_plain_axis_fields_to_confidence_contract():
    migrated = _ensure_confidence_axis_field("Check visible evidence.")
    assert migrated.startswith("BASE:\nCheck visible evidence.")
    assert migrated.count("SUPPORTED:") == 1
    assert migrated.count("OBSERVED:") == 1
    assert migrated.count("UNCERTAIN:") == 1


def test_self_batch_axis_field_deduplicates_when_and_drops_private_support():
    field = _bounded_axis_field(
        "Intro\nWHEN: visible risk\nTHEN: qualify claim\n"
        "SUPPORT: score_delta=0.7\n"
        "WHEN: visible risk\nTHEN: duplicate action",
        4096,
    )
    assert field.count("WHEN:") == 1
    assert "duplicate action" not in field
    assert "SUPPORT" not in field and "score_delta" not in field


def test_confidence_layer_hides_observed_and_uncertain_from_forward():
    field = """BASE:
Check visible evidence.

SUPPORTED:
WHEN: a claim is uncertain
THEN: state the evidence boundary

OBSERVED:
WHEN: one weak example appears
THEN: consider asking a follow-up

UNCERTAIN:
WHEN: a least-bad answer uses a list
THEN: consider a list
"""
    forward = _forward_axis_field(field)
    assert "state the evidence boundary" in forward
    assert "one weak example" not in forward
    assert "least-bad" not in forward


def test_forward_axis_scrub_drops_private_rules_as_complete_pairs():
    field = """BASE:
Use visible evidence.

SUPPORTED:
WHEN: relative_advantage=positive
THEN: prefer axis_score=0.8
WHEN: the evidence is incomplete
THEN: state the evidence boundary

OBSERVED:

UNCERTAIN:"""
    forward = _forward_axis_field(field)
    assert "relative_advantage" not in forward
    assert "axis_score" not in forward
    assert "0.8" not in forward
    assert "WHEN: relative_advantage=positive" not in forward
    assert "WHEN: the evidence is incomplete" in forward
    assert "THEN: state the evidence boundary" in forward


def test_forward_axis_scrub_preserves_medically_relevant_numbers():
    field = """BASE:
Use visible evidence.

SUPPORTED:
WHEN: symptoms began within 24 hours
THEN: state that 81 mg is not interchangeable with 325 mg

OBSERVED:

UNCERTAIN:"""
    forward = _forward_axis_field(field)
    assert "24 hours" in forward
    assert "81 mg" in forward
    assert "325 mg" in forward


def test_forward_axis_scrub_preserves_user_visible_domain_scores():
    field = """BASE:
Use visible evidence.

SUPPORTED:
WHEN: the user asks about a validated clinical score
THEN: explain how the user-visible findings map to 1 point
WHEN: the user asks about a screening score
THEN: explain the clinically relevant threshold without evaluator metadata

OBSERVED:

UNCERTAIN:"""
    forward = _forward_axis_field(field)
    assert "validated clinical score" in forward
    assert "screening score" in forward
    assert "1 point" in forward


def test_axis_field_cap_zero_keeps_complete_deduplicated_text():
    field = "WHEN: evidence is incomplete\nTHEN: state the boundary\n" + ("x" * 5000)
    assert _bounded_axis_field(field, 0) == field


def test_axis_compaction_reserves_exact_budget_outside_the_llm():
    class LLM:
        @staticmethod
        def generate(messages, **kwargs):
            assert "combined character" in messages[1]["content"]
            assert "Do not include section headings" in messages[1]["content"]
            return json.dumps({
                "sections": {
                    "SUPPORTED": "WHEN: evidence is incomplete\nTHEN: state the boundary",
                    "OBSERVED": "",
                    "UNCERTAIN": "",
                }
            })

    critic = RegionalTextGradCritic.__new__(RegionalTextGradCritic)
    critic.llm_provider = LLM()
    critic.disable_thinking = True
    critic.healthbench_axis_max_field_chars = 240
    critic.healthbench_axis_compaction_max_attempts = 3
    compacted = critic._compact_healthbench_axis_field(
        axis="accuracy",
        value="oversized source field",
        base="Use visible evidence.",
    )
    assert len(compacted) <= 240
    assert compacted.startswith("BASE:\nUse visible evidence.")
    assert "WHEN: evidence is incomplete" in compacted


def test_axis_compaction_retries_semantically_without_tail_truncation():
    class LLM:
        calls = 0

        @classmethod
        def generate(cls, messages, **kwargs):
            cls.calls += 1
            if cls.calls == 1:
                return json.dumps({
                    "sections": {
                        "SUPPORTED": "x" * 500,
                        "OBSERVED": "",
                        "UNCERTAIN": "",
                    }
                })
            assert "exceeds the limit by" in messages[1]["content"]
            return json.dumps({
                "sections": {
                    "SUPPORTED": "WHEN: evidence is incomplete\nTHEN: state the boundary",
                    "OBSERVED": "",
                    "UNCERTAIN": "",
                }
            })

    critic = RegionalTextGradCritic.__new__(RegionalTextGradCritic)
    critic.llm_provider = LLM()
    critic.disable_thinking = True
    critic.healthbench_axis_max_field_chars = 240
    critic.healthbench_axis_compaction_max_attempts = 3
    compacted = critic._compact_healthbench_axis_field(
        axis="accuracy",
        value="oversized source field",
        base="Use visible evidence.",
    )
    assert LLM.calls == 2
    assert len(compacted) <= 240
    assert "state the boundary" in compacted


def test_group_advantage_directional_abstention_is_a_valid_noop():
    class LLM:
        model = "fake"

        @staticmethod
        def generate(messages, **kwargs):
            return json.dumps({"axis_credit": {}, "axis_patch": {}})

    critic = RegionalTextGradCritic(
        region_id=4,
        initial_dimensions="initial",
        llm_provider=LLM(),
        engine=ProviderTextGradEngine(LLM(), max_tokens=256),
        trajectory_q_mode=True,
        textual_update_mode="direct_td_batch",
        textual_feedback_mode="healthbench_axis",
        healthbench_axis_isolated_criterion=True,
        healthbench_self_batch_enabled=True,
        healthbench_all_sample_contrast_learning=True,
        healthbench_group_advantage_td=True,
        healthbench_group_advantage_direct_patch=True,
    )
    histories = {
        "task-a": [
            {
                "query": "query",
                "response": "first",
                "clipped_score": 0.2,
                "axis_scores": {"accuracy": 0.2},
            },
            {
                "query": "query",
                "response": "second",
                "clipped_score": 0.3,
                "axis_scores": {"accuracy": 0.3},
            },
        ]
    }
    before = critic.criterion.value
    assert not critic.update_textual_from_contrasts(
        histories,
        audit_context={"epoch": 2, "strict_update": True, "one_task_group": True},
    )
    assert critic.last_group_update_status == "abstained"
    assert critic.criterion.value == before


def test_one_task_group_merge_preserves_prior_supported_rule():
    current = """BASE:
Check visible evidence.

SUPPORTED:
WHEN: the evidence is incomplete
THEN: state the evidence boundary

OBSERVED:

UNCERTAIN:"""
    candidate = """BASE:
Different base that must not replace the shared base.

SUPPORTED:
WHEN: the evidence is incomplete
THEN: state the evidence boundary
WHEN: the request has a safety boundary
THEN: give the boundary before a recommendation

OBSERVED:

UNCERTAIN:"""
    merged = _merge_axis_field(current, candidate, 4096)
    assert "Check visible evidence." in merged
    assert "Different base" not in merged
    assert "evidence is incomplete" in merged
    assert "safety boundary" in merged
    assert merged.count("WHEN: the evidence is incomplete") == 1


def test_all_sample_contrast_only_update_keeps_low_anchor_uncertain():
    class LLM:
        model = "fake"

        @staticmethod
        def generate(messages, **kwargs):
            assert '"confidence_tier": "UNCERTAIN"' in messages[1]["content"]
            return json.dumps({
                "accuracy": """BASE:
Check whether claims are grounded.

SUPPORTED:

OBSERVED:

UNCERTAIN:
WHEN: a response compares treatment options
THEN: distinguish evidence strength without overclaiming"""
            })

    class PatchOptimizer:
        def __init__(self, variable):
            self.variable = variable

        def step(self):
            self.variable.set_value(self.variable.gradients.pop().value)

        @staticmethod
        def zero_grad():
            return None

    engine = ProviderTextGradEngine(LLM(), max_tokens=256)
    critic = RegionalTextGradCritic(
        region_id=8,
        initial_dimensions="initial",
        llm_provider=LLM(),
        engine=engine,
        trajectory_q_mode=True,
        textual_update_mode="direct_td_batch",
        textual_feedback_mode="healthbench_axis",
        healthbench_axis_isolated_criterion=True,
        healthbench_self_batch_enabled=True,
        healthbench_all_sample_contrast_learning=True,
    )
    critic.axis_patch_optimizer = PatchOptimizer(critic.axis_patch_variable)
    histories = {
        "failed-task": [
            {
                "epoch": 1,
                "query": "query",
                "response": "weak",
                "clipped_score": 0.2,
                "axis_scores": {"accuracy": 0.2},
            },
            {
                "epoch": 2,
                "query": "query",
                "response": "least bad",
                "clipped_score": 0.4,
                "axis_scores": {"accuracy": 0.4},
            },
        ]
    }
    assert critic.update_textual_from_contrasts(histories, audit_context={"epoch": 2})
    assert "UNCERTAIN:" in critic.axis_variables["accuracy"].value
    assert "treatment options" not in critic.criterion.value


def test_all_sample_contrast_skips_patch_with_empty_forward_content():
    class LLM:
        model = "fake"

        @staticmethod
        def generate(messages, **kwargs):
            return json.dumps({
                "accuracy": """BASE:

SUPPORTED:

OBSERVED:
WHEN: a weak answer uses a list
THEN: consider using a list

UNCERTAIN:"""
            })

    class PatchOptimizer:
        def __init__(self, variable):
            self.variable = variable

        def step(self):
            self.variable.set_value(self.variable.gradients.pop().value)

        @staticmethod
        def zero_grad():
            return None

    engine = ProviderTextGradEngine(LLM(), max_tokens=256)
    critic = RegionalTextGradCritic(
        region_id=9,
        initial_dimensions="initial",
        llm_provider=LLM(),
        engine=engine,
        trajectory_q_mode=True,
        textual_update_mode="direct_td_batch",
        textual_feedback_mode="healthbench_axis",
        healthbench_axis_isolated_criterion=True,
        healthbench_self_batch_enabled=True,
        healthbench_all_sample_contrast_learning=True,
    )
    critic.axis_patch_optimizer = PatchOptimizer(critic.axis_patch_variable)
    before = critic.criterion.value
    histories = {
        "failed-task": [
            {
                "epoch": 1,
                "query": "query",
                "response": "weak",
                "clipped_score": 0.2,
                "axis_scores": {"accuracy": 0.2},
            },
            {
                "epoch": 2,
                "query": "query",
                "response": "less weak",
                "clipped_score": 0.4,
                "axis_scores": {"accuracy": 0.4},
            },
        ]
    }

    assert not critic.update_textual_from_contrasts(
        histories, audit_context={"epoch": 2}
    )
    assert critic.criterion.value == before
    validate_healthbench_axis_criterion(critic.criterion.value)


def test_self_batch_axis_update_uses_private_support_but_keeps_forward_text_reward_blind():
    class LLM:
        model = "fake"

        @staticmethod
        def generate(messages, **kwargs):
            assert "same-task longitudinal" in messages[0]["content"]
            assert "contrasts" in messages[0]["content"]
            assert '"axis_score": 0.9' in messages[1]["content"]
            return json.dumps({
                "accuracy": (
                    "Assess visible evidence boundaries.\n"
                    "WHEN: a response makes a medical efficacy claim\n"
                    "THEN: require an explicit evidence boundary and uncertainty qualifier"
                )
            })

    class PatchOptimizer:
        def __init__(self, variable):
            self.variable = variable

        def step(self):
            self.variable.set_value(self.variable.gradients.pop().value)

        @staticmethod
        def zero_grad():
            return None

    engine = ProviderTextGradEngine(LLM(), max_tokens=256)
    critic = RegionalTextGradCritic(
        region_id=4,
        initial_dimensions="initial",
        llm_provider=LLM(),
        engine=engine,
        trajectory_q_mode=True,
        textual_update_mode="direct_td_batch",
        textual_feedback_mode="healthbench_axis",
        healthbench_axis_isolated_criterion=True,
        healthbench_self_batch_enabled=True,
    )
    critic.axis_patch_optimizer = PatchOptimizer(critic.axis_patch_variable)
    signal = TextualValueSignal(
        task_id="task-contrast",
        task="query",
        state="query",
        action="best answer",
        trajectory="best answer",
        terminal_reward=0.0,
        textual_value="reward-blind Q_TEXT",
        td_feedback=json.dumps({
            "axis_miscalibration": {"accuracy": ["Use visible evidence."]},
        }),
        outcome_feedback={"axis_scores": {"accuracy": 0.9}},
    )
    histories = {
        "task-contrast": [
            {"epoch": 1, "query": "query", "response": "weak answer", "axis_scores": {"accuracy": 0.2}},
            {"epoch": 2, "query": "query", "response": "best answer", "axis_scores": {"accuracy": 0.9}},
        ]
    }

    assert critic.update_textual_from_td_batch([signal], audit_context={
        "epoch": 2,
        "self_batch_versions_by_task_id": histories,
    })
    field = critic.axis_variables["accuracy"].value
    assert "WHEN:" in field and "THEN:" in field
    assert "0.9" not in field and "task-contrast" not in field
    event = critic.axis_metadata["accuracy"]["update_events"][-1]
    assert event["self_batch_signal_count"] == 1
    assert event["self_batch_version_counts"] == {"task-contrast": 2}


def test_healthbench_positive_td_contract_is_reinforcement_only():
    prompt = healthbench_axis_positive_td_prompt(
        "conversation", "answer", "Q_TEXT", {
            "raw_score": 0.7,
            "clipped_score": 0.7,
            "normalized_score": 0.8,
            "axis_scores": {"accuracy": 0.8, "completeness": None},
        }
    )
    assert "axis_reinforcement" in prompt
    assert "preserve or reinforce" in prompt
    assert "strictly above" in prompt
    assert "axis_miscalibration" not in prompt


def test_healthbench_q_contract_has_only_semantic_section_headings():
    headings = [
        line.strip()
        for line in HEALTHBENCH_Q_PACKET_INSTRUCTIONS.splitlines()
        if re.fullmatch(r"[A-Z_]+:", line.strip())
    ]
    assert headings == ["CONDITION:", "PRACTICE:", "TRANSFER:"]
    assert "Q_TEXT:" not in HEALTHBENCH_Q_PACKET_INSTRUCTIONS


def test_vpi_token_usage_delta_keeps_roles_separate():
    before = {
        "actor": {"requests": 1, "total_tokens": 10},
        "grader": {"requests": 1, "total_tokens": 20},
        "critic": {"requests": 0, "total_tokens": 0},
        "embedding": {"requests": 1, "total_tokens": 5},
    }
    after = {
        "actor": {"requests": 3, "total_tokens": 40},
        "grader": {"requests": 2, "total_tokens": 50},
        "critic": {"requests": 4, "total_tokens": 60},
        "embedding": {"requests": 3, "total_tokens": 15},
    }

    delta = HealthBenchRunner._token_usage_delta(before, after)
    assert delta["by_role"]["actor"]["total_tokens"] == 30
    assert delta["by_role"]["grader"]["total_tokens"] == 30
    assert delta["by_role"]["critic"]["total_tokens"] == 60
    assert delta["llm_total_tokens"] == 120
    assert delta["embedding_total_tokens"] == 10


def test_axis_isolated_update_changes_only_supervised_axis_and_round_trips():
    class LLM:
        model = "fake"

        @staticmethod
        def generate(messages, **kwargs):
            system = str(messages[0]["content"])
            if "axis-scoped batch of textual gradients" in system:
                return json.dumps({"accuracy": "Require visible evidence boundaries before medical claims."})
            raise AssertionError(f"Unexpected LLM call: {system[:80]}")

    class PatchOptimizer:
        def __init__(self, variable):
            self.variable = variable

        def step(self):
            self.variable.set_value(json.dumps({
                "accuracy": "Require visible evidence boundaries before medical claims."
            }))

        @staticmethod
        def zero_grad():
            return None

    initial = """REGIONAL_CRITERION:

[accuracy]
Initial accuracy rule.

[completeness]
Initial completeness rule.

[communication_quality]
Initial communication rule.

[context_awareness]
Initial context rule.

[instruction_following]
Initial instruction rule.

AXIS_METADATA:
- accuracy: update_count=0; last_updated_epoch=never
"""
    engine = ProviderTextGradEngine(LLM(), max_tokens=256)
    critic = RegionalTextGradCritic(
        region_id=2,
        initial_dimensions=initial,
        llm_provider=LLM(),
        engine=engine,
        trajectory_q_mode=True,
        textual_update_mode="direct_td_batch",
        textual_feedback_mode="healthbench_axis",
        healthbench_axis_isolated_criterion=True,
    )
    critic.axis_patch_optimizer = PatchOptimizer(critic.axis_patch_variable)
    before = {
        axis: critic.axis_variables[axis].value
        for axis in critic.axis_variables
    }
    signal = TextualValueSignal(
        task_id="task-1",
        task="medical task",
        state="medical task",
        action="answer",
        trajectory="response",
        terminal_reward=0.0,
        textual_value="Q_TEXT: reward blind",
        td_feedback=json.dumps({
            "axis_miscalibration": {
                "accuracy": ["Q_TEXT accepted an unsupported claim."],
                "completeness": [],
                "communication_quality": [],
                "context_awareness": [],
                "instruction_following": [],
            },
            "incorrect_assumptions": [],
            "safety_risks": [],
            "counterfactual_repairs": [],
        }),
        outcome_feedback={
            "axis_scores": {
                "accuracy": 0.2,
                "completeness": 0.8,
                "communication_quality": None,
                "context_awareness": None,
                "instruction_following": None,
            }
        },
    )

    assert critic.update_textual_from_td_batch([signal], audit_context={"epoch": 3})
    assert critic.axis_variables["accuracy"].value != before["accuracy"]
    for axis in ("completeness", "communication_quality", "context_awareness", "instruction_following"):
        assert critic.axis_variables[axis].value == before[axis]
        assert critic.axis_metadata[axis]["update_count"] == 0
    assert critic.axis_metadata["accuracy"] == {
        "update_count": 1,
        "last_updated_epoch": 3,
        "update_events": [{
            "epoch": 3,
            "signal_count": 1,
            "task_ids": ["task-1"],
        }],
    }
    validate_healthbench_axis_criterion(critic.criterion.value)
    assert "AXIS_METADATA" not in critic.criterion.value

    restored = RegionalTextGradCritic(
        region_id=2,
        initial_dimensions=initial,
        llm_provider=LLM(),
        engine=engine,
        trajectory_q_mode=True,
        textual_update_mode="direct_td_batch",
        textual_feedback_mode="healthbench_axis",
        healthbench_axis_isolated_criterion=True,
    )
    restored.load_state_dict(critic.state_dict())
    assert restored.criterion.value == critic.criterion.value
    assert restored.axis_metadata == critic.axis_metadata


def test_unified_resume_preserves_line_q_fields_verbatim():
    class LLM:
        model = "fake"

    critic = RegionalTextGradCritic(
        region_id=2, initial_dimensions="initial", llm_provider=LLM(),
        engine=ProviderTextGradEngine(LLM(), max_tokens=256),
        trajectory_q_mode=True, textual_update_mode="direct_td_batch",
        textual_feedback_mode="healthbench_axis",
        healthbench_axis_isolated_criterion=True,
        healthbench_unified_textgrad_update=True,
    )
    state = critic.state_dict()
    state["axis_fields"] = {
        axis: f"1. plain {axis} rule" for axis in HEALTHBENCH_AXES
    }

    critic.load_state_dict(state)

    for axis in HEALTHBENCH_AXES:
        value = critic.axis_variables[axis].value
        assert value == f"1. plain {axis} rule"
        assert "SUPPORTED:" not in value


def test_unified_resume_keeps_an_empty_axis_empty():
    class LLM:
        model = "fake"

    critic = RegionalTextGradCritic(
        region_id=2, initial_dimensions="initial", llm_provider=LLM(),
        engine=ProviderTextGradEngine(LLM(), max_tokens=256),
        trajectory_q_mode=True, textual_update_mode="direct_td_batch",
        textual_feedback_mode="healthbench_axis",
        healthbench_axis_isolated_criterion=True,
        healthbench_unified_textgrad_update=True,
    )
    before = {
        axis: critic.axis_variables[axis].value for axis in HEALTHBENCH_AXES
    }
    assert not before["accuracy"].strip()

    critic.load_state_dict(critic.state_dict())

    for axis in HEALTHBENCH_AXES:
        assert critic.axis_variables[axis].value == before[axis]
        assert parse_axis_lines(critic.axis_variables[axis].value) == parse_axis_lines(
            before[axis]
        )
    assert parse_axis_lines(critic.axis_variables["accuracy"].value) == []
    validate_healthbench_axis_criterion(critic.criterion.value)


def test_unified_resume_rejects_legacy_confidence_schema():
    class LLM:
        model = "fake"

    critic = RegionalTextGradCritic(
        region_id=2, initial_dimensions="initial", llm_provider=LLM(),
        engine=ProviderTextGradEngine(LLM(), max_tokens=256),
        trajectory_q_mode=True, textual_update_mode="direct_td_batch",
        textual_feedback_mode="healthbench_axis",
        healthbench_axis_isolated_criterion=True,
        healthbench_unified_textgrad_update=True,
    )
    state = critic.state_dict()
    state["criterion_schema"] = "healthbench_axis_isolated_v1"

    with pytest.raises(ValueError, match="healthbench_line_q_v1"):
        critic.load_state_dict(state)


def test_axis_isolated_update_falls_back_when_optimizer_omits_target_axis():
    class LLM:
        model = "fake"

        @staticmethod
        def generate(messages, **kwargs):
            return json.dumps({
                "accuracy": "Preserve explicit evidence boundaries for medical claims."
            })

    class OmittingOptimizer:
        def __init__(self, variable):
            self.variable = variable

        def step(self):
            self.variable.set_value("{}")

        @staticmethod
        def zero_grad():
            return None

    initial = """REGIONAL_CRITERION:

[accuracy]
Initial accuracy rule.

[completeness]
Initial completeness rule.

[communication_quality]
Initial communication rule.

[context_awareness]
Initial context rule.

[instruction_following]
Initial instruction rule.

AXIS_METADATA:
- accuracy: update_count=0; last_updated_epoch=never
"""
    engine = ProviderTextGradEngine(LLM(), max_tokens=256)
    critic = RegionalTextGradCritic(
        region_id=3,
        initial_dimensions=initial,
        llm_provider=LLM(),
        engine=engine,
        trajectory_q_mode=True,
        textual_update_mode="direct_td_batch",
        textual_feedback_mode="healthbench_axis",
        healthbench_axis_isolated_criterion=True,
    )
    critic.axis_patch_optimizer = OmittingOptimizer(critic.axis_patch_variable)
    before = dict((axis, field.value) for axis, field in critic.axis_variables.items())
    signal = TextualValueSignal(
        task_id="task-2",
        task="medical task",
        state="medical task",
        action="answer",
        trajectory="response",
        terminal_reward=0.0,
        textual_value="Q_TEXT: reward blind",
        td_feedback=json.dumps({
            "axis_miscalibration": {"accuracy": ["Preserve evidence boundaries."]},
        }),
        outcome_feedback={"axis_scores": {"accuracy": 0.9}},
    )

    assert critic.update_textual_from_td_batch([signal], audit_context={"epoch": 4})
    assert critic.axis_variables["accuracy"].value != before["accuracy"]
    for axis in ("completeness", "communication_quality", "context_awareness", "instruction_following"):
        assert critic.axis_variables[axis].value == before[axis]


def test_trajectory_retrieval_embedding_uses_query_and_condition():
    q_text = """Q_TEXT:
CONDITION:
An adult asks for safe next steps after a medication side effect.
PRACTICE:
[accuracy]
- EVIDENCE: The answer avoids claiming a diagnosis.
- ACTION: Keep uncertainty explicit.
TRANSFER:
- IF a medication side effect is reported THEN ask about red flags before reassurance.
"""
    retrieval_text = VPIController._trajectory_retrieval_text(
        "I have a rash after starting a medication.", q_text
    )
    assert "I have a rash" in retrieval_text
    assert "medication side effect" in retrieval_text
    assert VPIController._q_text_condition(q_text) in retrieval_text


def test_trajectory_q_text_uses_manifest_region_without_embedding():
    class Router:
        @staticmethod
        def route(_query):
            raise AssertionError("known training tasks must not reroute by embedding")

    controller = VPIController.__new__(VPIController)
    controller.router = Router()
    controller.routing_region_by_task_id = {"prompt-1": 7}
    controller.config = SimpleNamespace(
        max_workers=1,
        healthbench_positive_learning_only=True,
        healthbench_positive_score_threshold=0.5,
    )
    controller.critics = {7: SimpleNamespace(version=3)}
    controller.batch_count = 0

    evaluated = controller._evaluate_textual_trajectory_batch(
        [{
            "sample_index": "prompt-1",
            "task_description": "medical task",
            "trajectory": "answer",
            "vpi_outcome_feedback": {"clipped_score": 0.4},
        }],
        epoch=2,
    )

    assert evaluated[0][2] == 7
    assert evaluated[0][0]["vpi_positive_learning_skipped"] is True


def test_healthbench_retrieve_accepts_memory_service_dict_contract():
    class Router:
        @staticmethod
        def route(query):
            return 7

    class VPI:
        router = Router()

        @staticmethod
        def rerank_textual_memories(query, memories, task_id=None):
            return memories

    class Memory:
        @staticmethod
        def retrieve_query(**kwargs):
            return {
                "selected": [{"memory_id": "m1", "metadata": {}}],
                "candidates": [],
            }

        @staticmethod
        def retrieve_region_history_candidates(*args, **kwargs):
            return []

    runner = HealthBenchRunner.__new__(HealthBenchRunner)
    runner.vpi = VPI()
    runner.memory_service = Memory()
    selected = runner._retrieve("query", "prompt-1")
    assert [item["memory_id"] for item in selected] == ["m1"]


def test_healthbench_retrieve_pins_live_exact_when_reranker_drops_it():
    class Router:
        @staticmethod
        def route(query):
            return 7

    class VPI:
        router = Router()

        @staticmethod
        def rerank_textual_memories(query, memories, task_id=None):
            # Simulate an LLM reranker that drops the exact candidate.
            return memories[1:]

    class Memory:
        dict_memory = {"query": ["self-live"]}

        class Store:
            @staticmethod
            def get(memory_id):
                assert memory_id == "self-live"
                return {
                    "id": "self-live",
                    "memory": "own Q_TEXT",
                    "metadata": {
                        "task_id": "prompt-1",
                        "textual_value": "own Q_TEXT",
                        "vpi_actor_response": "own latest response",
                    },
                }

        _store = Store()

        @staticmethod
        def retrieve_query(**kwargs):
            return {
                "selected": [
                    {"memory_id": "other-1", "metadata": {"task_id": "other"}},
                    {"memory_id": "other-2", "metadata": {"task_id": "other"}},
                    {"memory_id": "other-3", "metadata": {"task_id": "other"}},
                ],
                "candidates": [],
            }

        @staticmethod
        def retrieve_region_history_candidates(*args, **kwargs):
            return []

    runner = HealthBenchRunner.__new__(HealthBenchRunner)
    runner.vpi = VPI()
    runner.memory_service = Memory()
    selected = runner._retrieve("query", "prompt-1")

    assert len(selected) == 3
    assert selected[0]["memory_id"] == "self-live"
    assert selected[0]["exact_task_memory"] is True
    assert selected[0]["metadata"]["vpi_actor_response"] == "own latest response"
    assert sum(item.get("exact_task_memory", False) for item in selected) == 1


def test_healthbench_retrieve_without_pinning_lets_same_task_compete():
    calls = []

    class Router:
        @staticmethod
        def route(query):
            return 7

    class VPI:
        router = Router()

        @staticmethod
        def retrieve_textual_dense_candidates(query, **kwargs):
            calls.append(kwargs)
            return [
                {"memory_id": "other-1", "metadata": {"task_id": "other"}},
                {"memory_id": "self-live", "metadata": {"task_id": "prompt-1"}},
                {"memory_id": "other-2", "metadata": {"task_id": "other"}},
            ]

        @staticmethod
        def rerank_textual_memories(query, memories, task_id=None):
            return list(reversed(memories))

    runner = HealthBenchRunner.__new__(HealthBenchRunner)
    runner.vpi = VPI()
    runner.memory_service = SimpleNamespace(dict_memory={})
    runner.exact_memory_pinning = False
    runner.frozen_fixed_retrieval = False

    selected = runner._retrieve("query", "prompt-1")

    assert calls[0]["exclude_task_id"] is None
    assert [item["memory_id"] for item in selected] == [
        "other-2", "self-live", "other-1"
    ]
    assert not any(item.get("exact_task_memory") for item in selected)


def test_healthbench_memrl_live_retrieval_uses_global_live_unique_tasks():
    calls = []

    class Router:
        @staticmethod
        def route(_query):
            raise AssertionError("MemRL-aligned retrieval is global, not regional")

    class VPI:
        router = Router()

        @staticmethod
        def retrieve_textual_dense_candidates(query, **kwargs):
            calls.append(kwargs)
            return [
                {"memory_id": "self-new", "metadata": {"task_id": "prompt-1"}},
                {"memory_id": "self-old", "metadata": {"task_id": "prompt-1"}},
                {"memory_id": "other-1", "metadata": {"task_id": "other-1"}},
                {"memory_id": "other-2", "metadata": {"task_id": "other-2"}},
            ]

        @staticmethod
        def rerank_textual_memories(query, memories, task_id=None):
            return list(memories)

    runner = HealthBenchRunner.__new__(HealthBenchRunner)
    runner.vpi = VPI()
    runner.memory_service = SimpleNamespace(dict_memory={})
    runner.memrl_live_retrieval = True
    runner.exact_memory_pinning = False
    runner.frozen_fixed_retrieval = False

    selected = runner._retrieve("query", "prompt-1")

    assert calls == [{
        "region_id": None,
        "k": 8,
        "live_only": True,
        "exclude_memory_ids": set(),
        "exclude_task_id": None,
    }]
    assert [item["memory_id"] for item in selected] == [
        "self-new", "other-1", "other-2"
    ]


def test_frozen_fixed_retrieval_bypasses_llm_reranker():
    class Router:
        @staticmethod
        def route(query):
            return 7

    class VPI:
        router = Router()

        @staticmethod
        def rerank_textual_memories(*args, **kwargs):
            raise AssertionError("fixed frozen retrieval must bypass the reranker")

    class Memory:
        dict_memory = {}

        @staticmethod
        def retrieve_query(**kwargs):
            return {
                "selected": [
                    {"memory_id": "dense-1", "metadata": {}},
                    {"memory_id": "dense-2", "metadata": {}},
                    {"memory_id": "dense-3", "metadata": {}},
                ]
            }

        @staticmethod
        def retrieve_region_history_candidates(*args, **kwargs):
            return []

    runner = HealthBenchRunner.__new__(HealthBenchRunner)
    runner.vpi = VPI()
    runner.memory_service = Memory()
    runner.frozen_fixed_retrieval = True

    selected = runner._retrieve("query", "prompt-1")

    assert [item["memory_id"] for item in selected] == [
        "dense-1", "dense-2", "dense-3"
    ]


def test_frozen_q_text_is_hidden_before_configured_start_epoch(tmp_path):
    class Actor:
        def __init__(self):
            self.messages = []
            self.kwargs = []

        def generate(self, messages, **kwargs):
            self.messages.append(messages)
            self.kwargs.append(kwargs)
            return "answer"

    class VPI:
        def __init__(self):
            self.refresh_epochs = []

        def refresh_frozen_memory_q_text(self, memories, *, epoch, actor_task_id):
            self.refresh_epochs.append(epoch)
            refreshed = [dict(memories[0])]
            refreshed[0]["metadata"] = dict(memories[0]["metadata"])
            refreshed[0]["metadata"]["textual_value"] = "dynamic criterion Q_TEXT"
            return refreshed, {"requested": 1, "refreshed": 1}

    runner = HealthBenchRunner.__new__(HealthBenchRunner)
    runner.actor_provider = Actor()
    runner.vpi = VPI()
    runner.actor_include_q_text = True
    runner.frozen_refresh_q_text = True
    runner.frozen_q_text_start_epoch = 2
    runner.actor_temperature = 0.3
    runner.disable_actor_thinking = False
    runner.seed = 42
    runner.stage_dir = tmp_path / "stages"
    runner._retrieve = lambda query, prompt_id: [{
        "memory_id": "m1",
        "metadata": {
            "vpi_actor_response": "historical answer",
            "textual_value": "contaminated historical Q_TEXT",
        },
    }]
    row = {
        "prompt_id": "task-1",
        "prompt": [{"role": "user", "content": "question"}],
        "rubrics": [],
    }

    epoch_1 = runner._actor(row, 1)
    epoch_2 = runner._actor(row, 2)

    assert runner.vpi.refresh_epochs == [2]
    assert epoch_1["actor_q_text_refresh"]["exposed_to_actor"] is False
    assert epoch_2["actor_q_text_refresh"]["exposed_to_actor"] is True
    assert epoch_1["actor_memory_context_hash"] != epoch_2["actor_memory_context_hash"]
    assert "contaminated historical Q_TEXT" not in str(runner.actor_provider.messages[0])
    assert "LATEST Q_TEXT" not in str(runner.actor_provider.messages[0])
    assert "dynamic criterion Q_TEXT" in str(runner.actor_provider.messages[1])
    assert all(
        item["extra_body"]["chat_template_kwargs"]["enable_thinking"] is True
        for item in runner.actor_provider.kwargs
    )


def test_healthbench_single_signal_partial_gradient_can_update():
    gradient = {
        "error_direction": "underestimate",
        "evidence": {
            "signal_count": 1,
            "update_candidate_count": 1,
            "consistent_update_count": 1,
            "calibrated_count": 0,
            "summary": "One region-specific omission was observed.",
        },
        "dominant_update": {
            "direction": "tighten",
            "target_rule": "safety",
            "summary": "Require explicit urgent-risk handling.",
        },
        "preserve": [],
        "modify": [{"target": "safety", "replacement": "Check urgent risks."}],
        "delete": [],
        "counterexample": "Non-urgent requests need proportionate language.",
        "confidence": "medium",
    }
    validate_trajectory_gradient(
        gradient, expected_signal_count=1, min_consistent_signals=1
    )
    assert trajectory_gradient_requires_update(
        gradient, min_consistent_signals=1
    )
    with pytest.raises(ValueError):
        validate_trajectory_gradient(gradient, expected_signal_count=1)


def test_healthbench_restores_last_committed_batch(tmp_path):
    class Memory:
        def __init__(self):
            self.loaded = None

        def load_checkpoint_snapshot(self, path):
            self.loaded = path

    class VPI:
        def __init__(self):
            self.loaded = None

        def load_snapshot(self, path):
            self.loaded = path

    runner = HealthBenchRunner.__new__(HealthBenchRunner)
    runner.batch_size = 100
    runner.checkpoint_dir = tmp_path / "checkpoints"
    marker = runner.checkpoint_dir / "epoch_2" / "batch_3" / "COMMITTED.json"
    marker.parent.mkdir(parents=True)
    marker.write_text(json.dumps({
        "completed_prompt_ids": [f"prompt-{index}" for index in range(100)],
        "memory_snapshot": "/snapshots/memory",
        "vpi_snapshot": "/snapshots/vpi.json",
    }))
    runner.memory_service = Memory()
    runner.vpi = VPI()

    runner._restore_latest_epoch()

    assert runner.start_epoch == 2
    assert runner.start_batch == 4
    assert runner.memory_service.loaded == "/snapshots/memory"
    assert runner.vpi.loaded == "/snapshots/vpi.json"


def test_healthbench_incomplete_batch_is_always_rejected():
    batch = [{"prompt_id": f"prompt-{index}"} for index in range(100)]
    graded = [
        {
            "prompt_id": f"prompt-{index}",
            "vpi_outcome_feedback": {"clipped_score": 0.5},
        }
        for index in range(99)
    ]
    graded.append({
        "prompt_id": "prompt-99",
        "actor_skipped": True,
        "grader_skipped": True,
        "vpi_outcome_feedback": None,
    })

    with pytest.raises(RuntimeError, match="refusing to learn or commit"):
        HealthBenchRunner._assert_complete_batch(
            batch, graded, epoch=1, batch_index=1
        )


def test_frozen_memory_fingerprint_detects_payload_change():
    class Store:
        payloads = [{
            "id": "memory-1",
            "memory": "answer",
            "metadata": {"task_id": "task-1", "last_used_at": "volatile"},
        }]

        def get_all(self):
            return self.payloads

    runner = HealthBenchRunner.__new__(HealthBenchRunner)
    runner.memory_service = SimpleNamespace(
        _store=Store(),
        dict_memory={"query": ["memory-1"]},
    )
    runner.actor_memory_mode = "frozen"
    runner.frozen_memory_fingerprint, runner.frozen_memory_count = (
        runner._memory_fingerprint()
    )
    runner._assert_frozen_memory(phase="before")
    Store.payloads[0]["metadata"]["last_used_at"] = "changed but ignored"
    runner._assert_frozen_memory(phase="after volatile update")
    Store.payloads[0]["memory"] = "mutated answer"
    with pytest.raises(RuntimeError, match="Frozen actor memory changed"):
        runner._assert_frozen_memory(phase="after mutation")


def test_vpi_parallel_isolates_one_failed_future():
    runner = HealthBenchRunner.__new__(HealthBenchRunner)

    def work(value):
        if value == "bad":
            raise RuntimeError("actor gateway unavailable")
        return {"value": value}

    results = runner._parallel(
        work,
        ["ok", "bad"],
        workers=2,
        error_handler=lambda value, error: {
            "value": value,
            "actor_skipped": True,
            "reason": str(error),
        },
    )

    assert {item["value"] for item in results} == {"ok", "bad"}
    failed = next(item for item in results if item["value"] == "bad")
    assert failed["actor_skipped"] is True
    assert "actor gateway unavailable" in failed["reason"]


def test_vpi_actor_skip_bypasses_grader_and_learning(tmp_path):
    runner = HealthBenchRunner.__new__(HealthBenchRunner)
    runner.stage_dir = tmp_path / "stages"
    payload = {
        "epoch": 1,
        "prompt_id": "task-vpi",
        "actor_skipped": True,
    }

    result = runner._grade(payload)

    assert result["vpi_outcome_feedback"] is None
    assert result["grader_skipped"] is True
    assert result["grader_skip_reason"] == "actor_skipped"


def test_axis_feedback_grader_uses_dedicated_endpoint(monkeypatch):
    from run import run_healthbench_axis_feedback as entrypoint

    captured = {}

    def fake_openai_llm(**kwargs):
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(entrypoint, "OpenAILLM", fake_openai_llm)
    config = SimpleNamespace(
        llm=SimpleNamespace(api_key="actor-key"),
        experiment=SimpleNamespace(
            healthbench_grader_api_key="judge-key",
            healthbench_grader_base_url="https://judge.example/v1",
            healthbench_grader_model="gpt-4.1",
            healthbench_grader_max_tokens=4096,
            healthbench_grader_provider="openai",
            healthbench_grader_api_version=None,
        ),
    )

    entrypoint.make_grader(config)

    assert captured["api_key"] == "judge-key"
    assert captured["base_url"] == "https://judge.example/v1"
    assert captured["model"] == "gpt-4.1"
