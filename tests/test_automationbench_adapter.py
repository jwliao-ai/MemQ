from __future__ import annotations

import json
from collections import OrderedDict
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from mrl_tg.automationbench_eval.adapter import (
    AsyncRequestRateLimiter,
    MEMORY_REFERENCE_POLICY,
    MemQRetryingOpenAIChatClient,
    build_task_description,
    compose_prompt_with_memory,
    deduplicate_memories_by_task_id,
    format_memory_context,
    is_aborted_output,
    load_public_split_manifest,
    retry_delay,
    split_public_datasets,
)
from mrl_tg.configs.config import ExperimentConfig
from mrl_tg.run.automationbench_runner import AutomationBenchRunner
from mrl_tg.run.memory_quality import MemoryQualityTracker
from mrl_tg.run.selfrag_utils import SelfRAGRetrievalPlan
from mrl_tg.service.builders import ProceduralizationBuilder
from mrl_tg.service.memory_service import MemoryService
from mrl_tg.service.updater import _learner_diagnostic_context, _with_textual_guidance


def test_retry_delay_is_exponential_and_capped():
    values = [retry_delay(i, 30.0) for i in range(7)]
    bases = [1, 2, 4, 8, 16, 30, 30]
    assert all(base * 0.75 <= value <= base for value, base in zip(values, bases))


def test_memory_prompt_matches_lcb_role_structure():
    original = [
        {"role": "system", "content": "Original benchmark policy."},
        {"role": "user", "content": "Current task."},
    ]
    context = format_memory_context(
        [{"content": "SCRIPT:\nReusable procedure", "metadata": {"success": True}}],
        strip_trajectory=True,
    )
    composed = compose_prompt_with_memory(original, context)

    assert [message["role"] for message in composed] == ["system", "user", "user"]
    assert composed[0]["content"] == (
        "Original benchmark policy.\n\n" + MEMORY_REFERENCE_POLICY
    )
    assert composed[1]["content"].startswith("[Reference Memories]")
    assert composed[2]["content"] == "Current task."
    assert "names" not in MEMORY_REFERENCE_POLICY
    assert "IDs" not in MEMORY_REFERENCE_POLICY
    assert "Do not copy" in MEMORY_REFERENCE_POLICY
    assert "reflection evidence" in MEMORY_REFERENCE_POLICY


def test_vpi_q_text_memory_is_neutral_guidance_not_a_failure_label():
    context = format_memory_context(
        [{
            "content": "Q_TEXT:\nUse verified tool evidence.",
            "metadata": {"source_algorithm": "vpi_trajectory_q_text"},
        }],
        strip_trajectory=False,
    )
    assert "[TEXTUAL MEMORY 1]" in context
    assert "[FAILURE 1]" not in context


def test_textgrad_memory_renders_q_text_before_complete_historical_trajectory():
    historical = "ASSISTANT: inspect\nTOOL: ok\nASSISTANT: mutate\nTOOL: done"
    context = format_memory_context(
        [{
            "content": "procedure text that must not replace the trajectory",
            "metadata": {
                "source_algorithm": "memrl_textgrad_rerank",
                "textual_guidance": "Q_TEXT:\nCAUSE:\nVerified live state.",
                "vpi_source_trajectory": historical,
                "reflection_diagnostics": {
                    "exact_success": False,
                    "partial_credit": 0.75,
                    "benchmark_assertions": [{
                        "type": "record_updated",
                        "passed": True,
                        "excluded": False,
                        "params": {"field": "status"},
                    }],
                },
            },
        }],
        strip_trajectory=True,
        include_benchmark_assertions=True,
    )

    assert context.index("Q_TEXT:") < context.index("HISTORICAL RESPONSE:")
    assert historical in context
    assert "HISTORICAL EVALUATOR FEEDBACK:" in context
    assert '"exact_success": false' in context
    assert '"partial_credit": 0.75' in context
    assert '"type": "record_updated"' in context
    assert "procedure text that must not replace the trajectory" not in context


def test_formal_textgrad_actor_context_is_q_only_with_public_feedback():
    context = format_memory_context(
        [{
            "metadata": {
                "source_algorithm": "vpi_trajectory_q_text",
                "textual_guidance": "Q_TEXT:\nVerify the live state first.",
                "vpi_source_trajectory": "DO NOT SHOW THIS TRAJECTORY",
                "reflection_diagnostics": {
                    "exact_success": False,
                    "partial_credit": 0.25,
                },
            },
        }],
        strip_trajectory=False,
        include_textgrad_trajectory=False,
    )

    assert "Q_TEXT:" in context
    assert '"exact_success": false' in context
    assert '"partial_credit": 0.25' in context
    assert "HISTORICAL RESPONSE:" not in context
    assert "DO NOT SHOW THIS TRAJECTORY" not in context


def test_verifier_assertions_can_be_hidden_from_actor_memory():
    memory = {
        "content": "Reusable reflection",
        "metadata": {
            "source_algorithm": "memrl_q_guide",
            "reflection_diagnostics": {
                "exact_success": False,
                "partial_credit": 0.5,
                "benchmark_assertions": [
                    {
                        "type": "record_updated",
                        "passed": False,
                        "excluded": False,
                        "params": {"field": "status"},
                    }
                ],
            },
        },
    }

    learner_only = format_memory_context(
        [memory],
        strip_trajectory=False,
        include_benchmark_assertions=False,
    )
    actor_oracle = format_memory_context(
        [memory],
        strip_trajectory=False,
        include_benchmark_assertions=True,
    )

    assert '"partial_credit": 0.5' in learner_only
    assert '"exact_success": false' in learner_only
    assert "benchmark_assertions" not in learner_only
    assert "record_updated" not in learner_only
    assert "benchmark_assertions" in actor_oracle
    assert "record_updated" in actor_oracle


def test_partial_credit_can_be_hidden_from_actor_memory():
    memory = {
        "content": "Reusable reflection",
        "metadata": {
            "source_algorithm": "memrl_q_guide",
            "reflection_diagnostics": {
                "exact_success": False,
                "partial_credit": 0.5,
            },
            "partial_credit_diagnostic": 0.5,
        },
    }

    context = format_memory_context(
        [memory],
        strip_trajectory=False,
        include_partial_credit=False,
        include_benchmark_assertions=False,
    )

    assert "Reusable reflection" in context
    assert "exact_success" not in context
    assert "partial_credit" not in context
    assert "HISTORICAL EVALUATOR FEEDBACK:" not in context


@pytest.mark.parametrize(
    ("configured", "q_guide", "expected"),
    [(False, True, False), (True, False, True), (None, True, True), (None, False, False)],
)
def test_partial_credit_q_can_be_decoupled_from_q_guide(
    configured, q_guide, expected
):
    runner = object.__new__(AutomationBenchRunner)
    runner.ab = SimpleNamespace(
        memrl_partial_credit_q_enabled=configured,
        memrl_q_guide_enabled=q_guide,
    )

    assert runner._uses_partial_credit_q() is expected


def test_success_proceduralization_uses_assertions_without_storing_them_verbatim():
    class CaptureLLM:
        def __init__(self):
            self.prompt = ""

        def generate_script(self, trajectory, images=None):
            self.prompt = trajectory
            return "Verify the requested mutation before reporting completion."

    diagnostics = {
        "reflection_diagnostics": {
            "partial_credit": 1.0,
            "benchmark_assertions": [
                {
                    "type": "record_updated",
                    "passed": True,
                    "excluded": False,
                    "params": {"field": "status"},
                }
            ],
        }
    }
    llm = CaptureLLM()
    builder = ProceduralizationBuilder(llm)
    memory = builder.build(
        "Update the record",
        "ORIGINAL TRAJECTORY",
        learning_context=_learner_diagnostic_context(diagnostics),
    )

    assert "OUTCOME EVIDENCE FOR PROCEDURALIZATION" in llm.prompt
    assert "record_updated" in llm.prompt
    assert "ORIGINAL TRAJECTORY" in memory
    assert "record_updated" not in memory


def test_memrl_q_guide_renders_reflection_and_feedback_without_numeric_q():
    context = format_memory_context(
        [{
            "content": "SCRIPT:\nVerify state, then mutate.",
            "metadata": {
                "source_algorithm": "memrl_q_guide",
                "q_value": 0.91,
                "reflection_diagnostics": {
                    "exact_success": False,
                    "partial_credit": 0.75,
                    "benchmark_assertions": [{
                        "type": "record_updated",
                        "passed": True,
                        "excluded": False,
                        "params": {"field": "status"},
                    }],
                },
            },
        }],
        strip_trajectory=False,
    )

    assert "[MEMRL MEMORY 1]" in context
    assert "Verify state, then mutate." in context
    assert '"exact_success": false' in context
    assert '"partial_credit": 0.75' in context
    assert "benchmark_assertions" not in context
    assert "record_updated" not in context
    assert "0.91" not in context


def test_memrl_public_memory_exposes_partial_credit_without_assertions():
    context = format_memory_context(
        [{
            "content": "SCRIPT:\nVerify state, then mutate.",
            "metadata": {
                "source_algorithm": "memrl",
                "reflection_diagnostics": {
                    "exact_success": False,
                    "partial_credit": 0.25,
                },
            },
        }],
        strip_trajectory=False,
    )

    assert "[MEMRL MEMORY 1]" in context
    assert '"exact_success": false' in context
    assert '"partial_credit": 0.25' in context
    assert "benchmark_assertions" not in context


def test_textual_candidates_deduplicate_by_task_after_dense_ranking():
    memories = [
        {"memory_id": "m1", "metadata": {"task_id": "sales.same"}},
        {"memory_id": "m2", "metadata": {"task_id": "sales.same"}},
        {"memory_id": "m3", "metadata": {"task_id": "sales.other"}},
    ]

    selected = deduplicate_memories_by_task_id(memories)

    assert [item["memory_id"] for item in selected] == ["m1", "m3"]


def test_task_description_excludes_assertions_and_expected_state():
    state = {
        "prompt": [{"role": "user", "content": "Update the correct lead"}],
        "info": {
            "task_name": "sales.example",
            "initial_state": {"hubspot": {}, "slack": {}},
            "assertions": [{"type": "secret_check", "value": "LEAK_ME"}],
        },
    }
    description = build_task_description(state)
    assert "Update the correct lead" in description
    assert "hubspot" in description
    assert "LEAK_ME" not in description
    assert "secret_check" not in description


def test_stratified_split_is_deterministic_and_70_30():
    train_a, eval_a, manifest_a = split_public_datasets(["sales"], 0.7, 42)
    train_b, eval_b, manifest_b = split_public_datasets(["sales"], 0.7, 42)
    assert len(train_a) == 70
    assert len(eval_a) == 30
    assert manifest_a == manifest_b
    assert (
        json.loads(train_a[0]["info"])["task_name"]
        == json.loads(train_b[0]["info"])["task_name"]
    )
    assert (
        json.loads(eval_a[0]["info"])["task_name"]
        == json.loads(eval_b[0]["info"])["task_name"]
    )


def test_fixed_manifest_round_trips_exact_task_sets(tmp_path):
    train, heldout, manifest = split_public_datasets(["sales"], 0.7, 42)
    path = tmp_path / "split.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    loaded_train, loaded_heldout, loaded_manifest = load_public_split_manifest(
        ["sales"], path
    )
    def task(row):
        return json.loads(row["info"])["task_name"]

    assert {task(row) for row in loaded_train} == {task(row) for row in train}
    assert {task(row) for row in loaded_heldout} == {task(row) for row in heldout}
    assert loaded_manifest["selected_train"] == 70
    assert loaded_manifest["selected_eval"] == 30


def test_provenance_checkpoint_round_trip(tmp_path):
    snapshot = tmp_path / "snapshot" / "4"
    snapshot.mkdir(parents=True)
    (snapshot / "snapshot_meta.json").write_text("{}", encoding="utf-8")
    (snapshot / "memid_pair.json").write_text(
        json.dumps({"child": ["parent"], "parent": []}), encoding="utf-8"
    )
    runner = object.__new__(AutomationBenchRunner)
    runner.memory_service = MagicMock()
    runner.memory_service._store.get_all.return_value = [
        {"id": "parent"},
        {"id": "child"},
    ]
    runner.memid_pair = OrderedDict()
    runner._restore_provenance(snapshot)
    assert runner.memid_pair == OrderedDict(
        [("child", ["parent"]), ("parent", [])]
    )


def test_balanced_smoke_caps_across_domains():
    train, heldout, _ = split_public_datasets(
        ["sales", "marketing", "operations", "support", "finance", "hr"],
        0.7,
        42,
        max_train_tasks=6,
        max_eval_tasks=6,
    )
    assert len(train) == 6
    assert len(heldout) == 6
    train_domains = {
        json.loads(row["info"])["task_name"].split(".", 1)[0] for row in train
    }
    eval_domains = {
        json.loads(row["info"])["task_name"].split(".", 1)[0] for row in heldout
    }
    assert len(train_domains) == 6
    assert len(eval_domains) == 6


def test_balanced_96_24_split_records_exact_domain_contract():
    _, _, manifest = split_public_datasets(
        ["sales", "marketing", "operations", "support", "finance", "hr"],
        0.8,
        42,
        max_train_tasks=96,
        max_eval_tasks=24,
    )
    assert manifest["selected_train"] == 96
    assert manifest["selected_eval"] == 24
    assert set(manifest["selected_train_domain_counts"].values()) == {16}
    assert set(manifest["selected_eval_domain_counts"].values()) == {4}


def test_output_contract_rejects_missing_or_duplicate_tasks():
    runner = object.__new__(AutomationBenchRunner)
    dataset = MagicMock()
    dataset.__iter__ = MagicMock(return_value=iter([
        {"info": {"task_name": "sales.a"}},
        {"info": {"task_name": "hr.b"}},
    ]))
    outputs = [
        {"info": {"task_name": "sales.a"}},
        {"info": {"task_name": "sales.a"}},
    ]
    try:
        runner._validate_complete_outputs(outputs, dataset, phase="test")
    except RuntimeError as error:
        message = str(error)
    else:
        raise AssertionError("incomplete output contract must fail")
    assert "hr.b" in message
    assert "sales.a" in message


@pytest.mark.asyncio
async def test_aborted_retry_uses_task_identity_when_outputs_are_reordered():
    class TinyDataset:
        def __init__(self, rows):
            self.rows = list(rows)

        def __len__(self):
            return len(self.rows)

        def __iter__(self):
            return iter(self.rows)

        def select(self, indices):
            return TinyDataset([self.rows[index] for index in indices])

    def output(task_name, *, aborted):
        return {
            "info": {"task_name": task_name},
            "completion": (
                []
                if aborted
                else [{"role": "assistant", "content": "done"}]
            ),
            "_debug": {},
        }

    runner = object.__new__(AutomationBenchRunner)
    runner.ab = SimpleNamespace(max_task_retries=1, task_retry_backoff=0.0)
    runner.exp = SimpleNamespace(max_steps=50)
    calls = []

    async def evaluate_once(dataset):
        task_names = [runner._task_name(dict(row)) for row in dataset]
        calls.append(task_names)
        if len(task_names) == 2:
            # Deliberately reverse the concurrent result order. The first output
            # belongs to dataset row 1, not output-list index 0.
            return [output("hr.b", aborted=True), output("sales.a", aborted=False)]
        assert task_names == ["hr.b"]
        return [output("hr.b", aborted=False)]

    runner._evaluate_once = evaluate_once
    dataset = TinyDataset(
        [
            {"info": {"task_name": "sales.a"}},
            {"info": {"task_name": "hr.b"}},
        ]
    )

    outputs = await runner._evaluate_with_retries(dataset)

    assert calls == [["sales.a", "hr.b"], ["hr.b"]]
    assert [runner._task_name(item) for item in outputs] == ["hr.b", "sales.a"]
    assert all(item["_memq_aborted"] is False for item in outputs)
    runner._validate_complete_outputs(outputs, dataset, phase="test")


def test_memrl_textgrad_memory_combines_guidance_and_experience_once():
    content = _with_textual_guidance(
        "Task: sales.example\n\nReusable procedure",
        {"textual_guidance": "Verify the mutation before reporting success."},
    )
    assert content.count("TEXTUAL GUIDANCE (reward-blind):") == 1
    assert content.count("MEMRL EXPERIENCE:") == 1
    assert "Reusable procedure" in content


def test_memrl_q_textgrad_writes_q_directly_without_memrl_reflection():
    class FakeVPI:
        @staticmethod
        def process_batch(trajectories, *, epoch):
            assert epoch == 0
            for trajectory in trajectories:
                trajectory["vpi_q_text"] = "Reward-blind transferable guidance"
            return [("Current task", "hybrid-memory")], {"written": 1}

    runner = object.__new__(AutomationBenchRunner)
    runner.algorithm = "memrl_textgrad"
    runner.uses_memrl = True
    runner.uses_numeric_q = True
    runner.uses_textgrad = True
    runner.vpi = FakeVPI()
    runner._vpi_batch_stats = []
    runner.memory_service = MagicMock()
    runner.memory_service._store.get.return_value = {
        "id": "hybrid-memory",
        "memory": "Reward-blind transferable guidance",
        "metadata": {"source_algorithm": "vpi_trajectory_q_text"},
    }
    runner.memory_service.update_values.return_value = {
        "reference-memory": 0.75
    }
    runner.memid_pair = OrderedDict()
    runner.rl = MagicMock(q_init_pos=0.5, q_init_neg=0.5)
    runner.ab = MagicMock(
        reflection_diagnostics_mode="public",
        memrl_q_guide_enabled=True,
    )
    runner.exp = MagicMock(max_steps=50)
    runner.config = SimpleNamespace(vpi=SimpleNamespace(
        automationbench_write_qtext_memory=True
    ))
    output = {
        "_memq_aborted": False,
        "_memq_task_description": "Current task",
        "_memq_retrieved_ids": ["reference-memory"],
        "metrics": {"task_completed_correctly": 1.0},
        "reward": 1.0,
        "info": {"task_name": "sales.example"},
        "prompt": [{"role": "user", "content": "Do the task"}],
        "completion": [{"role": "assistant", "content": "Done"}],
    }

    edges = runner._learn_batch([output], epoch=0)

    runner.memory_service.update_values.assert_called_once_with(
        [1.0], [["reference-memory"]], rewards_are_raw=True
    )
    runner.memory_service.add_memories.assert_not_called()
    updated_metadata = runner.memory_service._store.update.call_args.args[1][
        "metadata"
    ]
    assert updated_metadata["automationbench_contract"] == "memrl_textgrad"
    assert updated_metadata["q_value"] == 0.5
    assert updated_metadata["actor_memory_partial_credit"] == 1.0
    assert edges == []


def test_textgrad_rerank_writes_every_q_directly_without_memrl_reflection():
    seen = []

    class FakeVPI:
        @staticmethod
        def process_batch(trajectories, *, epoch):
            seen.extend(trajectories)
            for index, trajectory in enumerate(trajectories):
                trajectory.update({
                    "vpi_q_text": f"Q_TEXT:\nGUIDANCE:\nq-{index}",
                    "vpi_region_id": 4,
                    "vpi_critic_version": 2,
                })
            return [
                (trajectory["task_description"], f"q-memory-{index}")
                for index, trajectory in enumerate(trajectories)
            ], {"evaluated": len(trajectories)}

        @staticmethod
        def _q_text_condition(_q_text):
            return "matching task"

        @staticmethod
        def _trajectory_retrieval_text(query, _q_text):
            return f"Historical query:\n{query}\n\nScope:\nmatching task"

        @staticmethod
        def _remember_raw_query_embedding(_query):
            return None

    runner = object.__new__(AutomationBenchRunner)
    runner.algorithm = "memrl_textgrad_rerank"
    runner.uses_memrl = True
    runner.uses_numeric_q = False
    runner.uses_textgrad = True
    runner.vpi = FakeVPI()
    runner._vpi_batch_stats = []
    runner.memory_service = MagicMock()
    runner.memory_service._store.get.return_value = {
        "metadata": {"source_algorithm": "vpi_trajectory_q_text"}
    }
    runner.memory_service.embedding_provider.embed_single.return_value = [0.1]
    runner.memid_pair = OrderedDict()
    runner.rl = MagicMock(q_init_pos=0.66, q_init_neg=0.34)
    runner.ab = MagicMock(reflection_diagnostics_mode="public")
    runner.exp = MagicMock(max_steps=50)
    runner.config = SimpleNamespace(vpi=SimpleNamespace(
        automationbench_write_qtext_memory=True
    ))

    def output(task, reward):
        return {
            "_memq_aborted": False,
            "_memq_task_description": f"Task {task}",
            "_memq_retrieved_ids": [],
            "metrics": {"task_completed_correctly": float(reward == 1.0)},
            "reward": reward,
            "info": {"task_name": task},
            "prompt": [{"role": "user", "content": "Do the task"}],
            "completion": [{"role": "assistant", "content": "Done"}],
        }

    runner._learn_batch(
        [output("sales.low", 0.25), output("sales.high", 0.75)],
        epoch=0,
    )

    assert len(seen) == 2
    runner.memory_service.add_memories.assert_not_called()
    assert runner.memory_service._store.update.call_count == 2
    written = [
        call.args[1]["metadata"]["actor_memory_partial_credit"]
        for call in runner.memory_service._store.update.call_args_list
    ]
    assert written == [0.25, 0.75]
    runner.memory_service.update_values.assert_not_called()


def test_textgrad_rerank_fallback_embedding_uses_raw_trajectory_not_q_text():
    retrieval_inputs = []

    class FakeVPI:
        @staticmethod
        def process_batch(trajectories, *, epoch):
            assert epoch == 0
            for trajectory in trajectories:
                trajectory.update({
                    "vpi_q_text": "Q_TEXT:\nGUIDANCE:\nQ_ONLY_MARKER",
                    "vpi_region_id": 4,
                    "vpi_critic_version": 2,
                })
            return [("Task sales.example", None)], {"evaluated": 1}

        @staticmethod
        def _q_text_condition(_q_text):
            return "matching task"

        @staticmethod
        def _trajectory_retrieval_text(query, trajectory):
            retrieval_inputs.append((query, trajectory))
            return f"Historical query:\n{query}\n\n{trajectory}"

        @staticmethod
        def _remember_raw_query_embedding(_query):
            return None

    runner = object.__new__(AutomationBenchRunner)
    runner.algorithm = "memrl_textgrad_rerank"
    runner.uses_memrl = True
    runner.uses_numeric_q = False
    runner.uses_textgrad = True
    runner.vpi = FakeVPI()
    runner._vpi_batch_stats = []
    runner.memory_service = MagicMock()
    runner.memory_service.add_memories.return_value = [(None, "fallback-memory")]
    runner.memory_service._store.get.return_value = None
    runner.memid_pair = OrderedDict()
    runner.rl = MagicMock(q_init_pos=0.66, q_init_neg=0.34)
    runner.ab = MagicMock(reflection_diagnostics_mode="public")
    runner.exp = MagicMock(max_steps=50)
    runner.config = SimpleNamespace(vpi=SimpleNamespace(
        automationbench_write_qtext_memory=False
    ))
    output = {
        "_memq_aborted": False,
        "_memq_task_description": "Task sales.example",
        "_memq_retrieved_ids": [],
        "metrics": {"task_completed_correctly": 0.0},
        "reward": 0.25,
        "info": {"task_name": "sales.example"},
        "prompt": [{"role": "user", "content": "Do the task"}],
        "completion": [{
            "role": "assistant",
            "content": "RAW_TRAJECTORY_ACTION",
        }],
    }

    runner._learn_batch([output], epoch=0)

    assert len(retrieval_inputs) == 1
    query, trajectory = retrieval_inputs[0]
    assert query == "Task sales.example"
    assert "RAW_TRAJECTORY_ACTION" in trajectory
    assert "Q_ONLY_MARKER" not in trajectory
    metadata = runner.memory_service.add_memories.call_args.kwargs["metadatas"][0]
    assert "RAW_TRAJECTORY_ACTION" in metadata["vpi_retrieval_embedding_text"]
    assert "Q_ONLY_MARKER" not in metadata["vpi_retrieval_embedding_text"]


def test_memrl_q_guide_updates_q_and_writes_all_actor_memories():
    runner = object.__new__(AutomationBenchRunner)
    runner.algorithm = "memrl"
    runner.uses_memrl = True
    runner.uses_numeric_q = True
    runner.uses_textgrad = False
    runner.memory_service = MagicMock()
    runner.memory_service.update_values.return_value = {
        "low-reference": 0.4,
        "high-reference": 0.6,
    }
    runner.memory_service.add_memories.return_value = [
        (None, "low-memory"),
        (None, "high-memory"),
    ]
    runner.memid_pair = OrderedDict()
    runner._memrl_q_updates_epoch = 0
    runner.rl = MagicMock(q_init_pos=0.5, q_init_neg=0.5)
    runner.ab = SimpleNamespace(
        memrl_q_guide_enabled=True,
        memrl_actor_positive_memory_only=False,
        memrl_actor_memory_score_threshold=0.5,
        reflection_diagnostics_mode="public",
    )
    runner.exp = SimpleNamespace(max_steps=50)

    def output(task, reward, memory_id):
        return {
            "_memq_aborted": False,
            "_memq_task_description": f"Task {task}",
            "_memq_retrieved_ids": [memory_id],
            "metrics": {"task_completed_correctly": float(reward == 1.0)},
            "reward": reward,
            "info": {"task_name": task},
            "prompt": [{"role": "user", "content": "Do the task"}],
            "completion": [{"role": "assistant", "content": "Done"}],
        }

    runner._learn_batch(
        [
            output("sales.low", 0.25, "low-reference"),
            output("sales.high", 0.75, "high-reference"),
        ],
        epoch=0,
    )

    runner.memory_service.update_values.assert_called_once_with(
        [0.25, 0.75],
        [["low-reference"], ["high-reference"]],
        rewards_are_raw=True,
    )
    assert runner._memrl_q_updates_epoch == 2
    kwargs = runner.memory_service.add_memories.call_args.kwargs
    assert kwargs["task_descriptions"] == [
        "Task sales.low",
        "Task sales.high",
    ]
    assert all(
        metadata["source_algorithm"] == "memrl_q_guide"
        for metadata in kwargs["metadatas"]
    )
    assert [
        metadata["partial_credit_diagnostic"]
        for metadata in kwargs["metadatas"]
    ] == [0.25, 0.75]
    assert [metadata["q_value"] for metadata in kwargs["metadatas"]] == [0.5, 0.5]


def test_only_dangling_tool_call_or_infra_error_is_aborted():
    ordinary_failure = {
        "_debug": {},
        "completion": [{"role": "assistant", "content": "done"}],
    }
    dangling = {
        "_debug": {},
        "completion": [
            {"role": "assistant", "tool_calls": [{"id": "call_1", "name": "x"}]}
        ],
    }
    timeout = {
        "_debug": {"errors": [{"type": "connection timeout"}]},
        "completion": [],
    }
    refusal = {
        "_debug": {"errors": [{"type": "safety_classifier", "message": "refusal"}]},
        "completion": [{"role": "assistant", "content": "cannot comply"}],
    }
    empty = {"_debug": {}, "completion": []}
    assert not is_aborted_output(ordinary_failure, 50)
    assert is_aborted_output(dangling, 50)
    assert is_aborted_output(timeout, 50)
    assert not is_aborted_output(refusal, 50)
    assert is_aborted_output(empty, 50)


def test_pure_rag_adds_raw_memory_without_q_or_provenance_updates():
    runner = object.__new__(AutomationBenchRunner)
    runner.algorithm = "rag"
    runner.memory_service = MagicMock()
    runner.memory_service.add_memories.return_value = [(None, "new-memory")]
    runner.memid_pair = OrderedDict()
    output = {
        "_memq_aborted": False,
        "_memq_task_description": "Current task",
        "_memq_retrieved_ids": ["reference-memory"],
        "metrics": {"task_completed_correctly": 1.0},
        "reward": 1.0,
        "info": {"task_name": "sales.example"},
        "prompt": [{"role": "user", "content": "Do the task"}],
        "completion": [{"role": "assistant", "content": "Done"}],
    }

    edges = runner._learn_batch([output], epoch=0)

    assert edges == []
    assert runner.memid_pair == OrderedDict()
    runner.memory_service.update_values.assert_not_called()
    kwargs = runner.memory_service.add_memories.call_args.kwargs
    assert "q_value" not in kwargs["metadatas"][0]
    assert "q_visits" not in kwargs["metadatas"][0]


def test_memp_adds_procedural_memory_without_q_updates():
    runner = object.__new__(AutomationBenchRunner)
    runner.algorithm = "memp"
    runner.memory_service = MagicMock()
    runner.memory_service.add_memories.return_value = [(None, "new-memory")]
    runner.memid_pair = OrderedDict()
    output = {
        "_memq_aborted": False,
        "_memq_task_description": "Current task",
        "_memq_retrieved_ids": ["reference-memory"],
        "metrics": {"task_completed_correctly": 0.0},
        "reward": 0.5,
        "info": {"task_name": "sales.example"},
        "prompt": [{"role": "user", "content": "Do the task"}],
        "completion": [{"role": "assistant", "content": "Tried"}],
    }

    edges = runner._learn_batch([output], epoch=0)

    assert edges == []
    assert runner.memid_pair == OrderedDict(
        [("new-memory", ["reference-memory"])]
    )
    runner.memory_service.update_values.assert_not_called()
    kwargs = runner.memory_service.add_memories.call_args.kwargs
    assert "q_value" not in kwargs["metadatas"][0]
    assert "q_visits" not in kwargs["metadatas"][0]


def test_analysis_metrics_match_dsbench_macro_definition(tmp_path):
    runner = object.__new__(AutomationBenchRunner)
    outputs = [
        {
            "metrics": {"task_completed_correctly": 1.0},
            "reward": 1.0,
            "info": {"task_name": "sales.a"},
            "_perf": {"model_calls": 2},
            "completion": [{"role": "assistant", "content": "done"}],
        },
        {
            "metrics": {"task_completed_correctly": 0.0},
            "reward": 0.0,
            "info": {"task_name": "sales.b"},
            "_perf": {"model_calls": 4},
            "completion": [{"role": "assistant", "content": "done"}],
        },
        {
            "metrics": {"task_completed_correctly": 1.0},
            "reward": 1.0,
            "info": {"task_name": "hr.a"},
            "_perf": {"model_calls": 6},
            "completion": [{"role": "assistant", "content": "done"}],
        },
    ]

    metrics = runner._write_outputs(
        tmp_path / "trajectories.jsonl", outputs, phase="train", epoch=0
    )

    assert metrics["question_accuracy"] == 2 / 3
    assert metrics["competition_accuracy"] == 0.75
    assert metrics["domain_accuracy"] == {"hr": 1.0, "sales": 0.5}
    assert metrics["average_steps"] == 4.0


def test_memory_quality_metrics_measure_incremental_q_value(tmp_path):
    tracker = MemoryQualityTracker(tmp_path / "memory_quality_state.json")
    outputs = [
        {
            "metrics": {"task_completed_correctly": 1.0},
            "_memq_retrieval_records": [
                {
                    "memory_id": "good",
                    "q_estimate": 0.9,
                    "similarity": 0.2,
                    "combined_score": 0.8,
                }
            ],
        },
        {
            "metrics": {"task_completed_correctly": 0.0},
            "_memq_retrieval_records": [
                {
                    "memory_id": "bad",
                    "q_estimate": 0.1,
                    "similarity": 0.8,
                    "combined_score": 0.2,
                }
            ],
        },
    ]

    metrics = tracker.update(
        outputs, epoch=1, success_reward=1.0, failure_reward=0.0
    )

    assert metrics["QOutcome"]["QSeparation"] == 0.8
    assert metrics["QOutcome"]["TopBottomRewardLift"] == 1.0
    assert metrics["Incremental"]["AUC_SimOnly"] == 0.0
    assert metrics["Incremental"]["AUC_SimPlusQ"] == 1.0
    assert metrics["Incremental"]["DeltaAUC"] == 1.0
    assert metrics["PerMemory"]["EvaluableCount"] == 2
    assert metrics["PerMemory"]["MeanFutureReward"] == 0.5
    assert metrics["PerMemory"]["Spearman"] == 1.0
    assert metrics["PerMemory"]["Pearson"] == 1.0

    tracker.save()
    restored = MemoryQualityTracker(tmp_path / "memory_quality_state.json")
    assert restored.metrics() == metrics


def test_memory_quality_metrics_use_dsbench_swanlab_names():
    runner = object.__new__(AutomationBenchRunner)
    runner.writer = MagicMock()
    runner._log_metrics(
        "train",
        {
            "memory_quality": {
                "QOutcome": {"QSeparation": 0.4},
                "Incremental": {"DeltaAUC": 0.2},
                "PerMemory": {"EvaluableCount": 12},
            }
        },
        step=3,
    )
    payload, step = runner.writer.add_scalars.call_args.args
    assert step == 3
    assert payload["Train/MemoryQuality/QOutcome/QSeparation"] == 0.4
    assert payload["Train/MemoryQuality/Incremental/DeltaAUC"] == 0.2
    assert payload["Train/MemoryQuality/PerMemory/EvaluableCount"] == 12


def test_raw_partial_credit_q_update_does_not_collapse_nonzero_reward():
    service = object.__new__(MemoryService)
    service.enable_value_driven = True
    service.rl_config = SimpleNamespace(success_reward=1.0, failure_reward=0.0)
    observed = []

    def apply(memory_id, reward, _next_max_q):
        observed.append((memory_id, reward))
        return reward

    service._apply_q_update = apply
    result = service.update_values(
        [0.25, 0.75],
        [["m1"], ["m2"]],
        rewards_are_raw=True,
    )

    assert sorted(observed) == [("m1", 0.25), ("m2", 0.75)]
    assert result == {"m1": 0.25, "m2": 0.75}


def test_self_rag_client_records_controller_and_rerank_diagnostics(monkeypatch):
    client = object.__new__(MemQRetryingOpenAIChatClient)
    client.algorithm = "self_rag"
    client.memory_service = MagicMock()
    client.memory_service.retrieve_query.return_value = {
        "selected": [{"id": "m1", "content": "memory", "metadata": {}}]
    }
    client.retrieve_k = 3
    client.sim_threshold = 0.0
    client.strip_success_trajectory = False
    client.self_rag_llm_provider = MagicMock()
    client.self_rag_threshold = 0.5
    client.self_rag_planner_max_tokens = 4096
    client.self_rag_reranker_max_tokens = 8192
    client.self_rag_max_retries = 1
    monkeypatch.setattr(
        "mrl_tg.automationbench_eval.adapter.plan_self_rag_retrieval",
        lambda **_: SelfRAGRetrievalPlan(True, "refined query", 1, 0.9, "use it"),
    )
    monkeypatch.setattr(
        "mrl_tg.automationbench_eval.adapter.rerank_self_rag_memories",
        lambda **kwargs: (kwargs["retrieved_mems"], [{"memory_id": "m1"}]),
    )
    state = {
        "example_id": "sales.example",
        "prompt": [{"role": "user", "content": "Do the task"}],
        "info": {"task_name": "sales.example", "initial_state": {}},
    }

    client._ensure_retrieval(state)

    assert state["_memq_retrieved_ids"] == ["m1"]
    assert state["_self_rag"]["use_retrieval"] is True
    assert state["_self_rag"]["retrieved_before_rerank"] == 1
    assert state["_self_rag"]["selected_after_rerank"] == 1


@pytest.mark.parametrize("algorithm", ["vpi", "memrl_textgrad_rerank"])
def test_textgrad_client_uses_global_live_dense_dedup_then_rerank(algorithm):
    dense = [
        {"memory_id": "m1", "metadata": {"task_id": "sales.same"}},
        {"memory_id": "m2", "metadata": {"task_id": "sales.same"}},
        {"memory_id": "m3", "metadata": {"task_id": "sales.other"}},
    ]
    vpi = MagicMock()
    vpi.retrieve_textual_dense_candidates.return_value = dense
    vpi.rerank_textual_memories.side_effect = (
        lambda _query, memories, **_kwargs: list(reversed(memories))
    )
    client = object.__new__(MemQRetryingOpenAIChatClient)
    client.algorithm = algorithm
    client.memory_service = MagicMock()
    client.retrieve_k = 3
    client.sim_threshold = 0.0
    client.strip_success_trajectory = False
    client.self_rag_llm_provider = MagicMock()
    client.vpi_controller = vpi
    client.textual_rerank_candidate_k = 8
    client.textual_rerank_k = 3
    client.textual_task_dedup = True
    state = {
        "example_id": "sales.current",
        "prompt": [{"role": "user", "content": "Do the task"}],
        "info": {"task_name": "sales.current", "initial_state": {}},
    }

    client._ensure_retrieval(state)

    vpi.retrieve_textual_dense_candidates.assert_called_once_with(
        state["_memq_task_description"],
        region_id=None,
        k=8,
        live_only=True,
    )
    rerank_candidates = vpi.rerank_textual_memories.call_args.args[1]
    assert [item["memory_id"] for item in rerank_candidates] == ["m1", "m3"]
    assert state["_memq_retrieved_ids"] == ["m3", "m1"]
    assert state["_textual_q_rerank"] == {
        "candidate_source": "textual_dense",
        "raw_candidates": 3,
        "after_task_dedup": 2,
        "selected": 2,
        "selected_ids": ["m3", "m1"],
    }
    assert "q_estimate" not in state["_memq_retrieval_records"][0]


def test_hybrid_textgrad_uses_memrl_q_retrieval_without_textual_rerank():
    ranked = [
        {"memory_id": "m1", "metadata": {"task_id": "sales.same"}},
        {"memory_id": "m2", "metadata": {"task_id": "sales.same"}},
        {"memory_id": "m3", "metadata": {"task_id": "sales.other"}},
    ]
    vpi = MagicMock()
    client = object.__new__(MemQRetryingOpenAIChatClient)
    client.algorithm = "memrl_textgrad"
    client.memory_service = MagicMock()
    client.memory_service.retrieve_query.return_value = {"selected": ranked}
    client.retrieve_k = 3
    client.sim_threshold = 0.0
    client.strip_success_trajectory = False
    client.self_rag_llm_provider = None
    client.vpi_controller = vpi
    client.textual_rerank_candidate_k = 8
    client.textual_rerank_k = 3
    client.textual_task_dedup = True
    client.memrl_q_guide_enabled = True
    client.memrl_q_guide_candidate_k = 8
    client.memrl_q_guide_topk = 3
    client.memrl_q_guide_task_dedup = True
    state = {
        "example_id": "sales.current",
        "prompt": [{"role": "user", "content": "Do the task"}],
        "info": {"task_name": "sales.current", "initial_state": {}},
    }

    client._ensure_retrieval(state)

    client.memory_service.retrieve_query.assert_called_once_with(
        task_description=state["_memq_task_description"],
        k=8,
        threshold=0.0,
    )
    vpi.retrieve_textual_dense_candidates.assert_not_called()
    vpi.rerank_textual_memories.assert_not_called()
    assert state["_memq_retrieved_ids"] == ["m1", "m3"]
    assert state["_textual_q_rerank"] is None


def test_memrl_q_guide_uses_value_ranked_candidates_without_llm_rerank():
    ranked = [
        {"memory_id": "m1", "metadata": {"task_id": "sales.same"}},
        {"memory_id": "m2", "metadata": {"task_id": "sales.same"}},
        {"memory_id": "m3", "metadata": {"task_id": "sales.other"}},
        {"memory_id": "m4", "metadata": {"task_id": "sales.third"}},
    ]
    client = object.__new__(MemQRetryingOpenAIChatClient)
    client.algorithm = "memrl"
    client.memory_service = MagicMock()
    client.memory_service.retrieve_query.return_value = {"selected": ranked}
    client.retrieve_k = 3
    client.sim_threshold = 0.0
    client.strip_success_trajectory = False
    client.self_rag_llm_provider = None
    client.vpi_controller = None
    client.memrl_q_guide_enabled = True
    client.memrl_q_guide_candidate_k = 8
    client.memrl_q_guide_topk = 3
    client.memrl_q_guide_task_dedup = True
    state = {
        "example_id": "sales.current",
        "prompt": [{"role": "user", "content": "Do the task"}],
        "info": {"task_name": "sales.current", "initial_state": {}},
    }

    client._ensure_retrieval(state)

    client.memory_service.retrieve_query.assert_called_once_with(
        task_description=state["_memq_task_description"],
        k=8,
        threshold=0.0,
    )
    assert state["_memq_retrieved_ids"] == ["m1", "m3", "m4"]


def test_continuation_epoch_window_is_configurable():
    config = ExperimentConfig(
        experiment_name="continuation-test", start_epoch=5, num_epochs=5
    )
    assert list(range(config.start_epoch, config.start_epoch + config.num_epochs)) == [
        5,
        6,
        7,
        8,
        9,
    ]


def test_automationbench_main_forwards_failed_trajectory_setting(
    monkeypatch, tmp_path
):
    import run.run_automationbench as run_automationbench

    config = SimpleNamespace(
        llm=SimpleNamespace(
            api_key="test-key",
            base_url="http://llm.invalid/v1",
            model="test-model",
            temperature=0.0,
            memory_max_tokens=256,
            max_tokens=512,
            provider="openai",
            api_version=None,
        ),
        embedding=SimpleNamespace(
            api_key="test-key",
            base_url="http://embedding.invalid/v1",
            model="test-embedding",
            max_text_len=1024,
            max_token_len=1024,
            provider="openai",
            api_version=None,
        ),
        memory=SimpleNamespace(
            build_strategy="proceduralization",
            retrieve_strategy="query",
            update_strategy="adjustment",
            max_keywords=8,
            add_similarity_threshold=0.9,
            sim_norm_mean=0.0,
            sim_norm_std=1.0,
            adjustment_include_failed_trajectory=True,
            load_from_checkpoint=False,
            checkpoint_path=None,
        ),
        automationbench=SimpleNamespace(
            actor_api_key_env="AUTOMATIONBENCH_TEST_API_KEY",
            call_timeout=30.0,
            max_concurrent=2,
        ),
        experiment=SimpleNamespace(
            experiment_name="failed-trajectory-forwarding-test",
            algorithm="memrl",
            output_dir=str(tmp_path / "results"),
            enable_value_driven=True,
            batch_size=2,
            normalize_sim=False,
            normalize_q=True,
        ),
        rl_config=SimpleNamespace(),
    )
    captured = {}

    class FakeEmbedder:
        def __init__(self, **_kwargs):
            pass

        @staticmethod
        def embed_single(_text):
            return [0.0, 0.0]

    def fake_memory_service(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace()

    class FakeRunner:
        def __init__(self, **_kwargs):
            pass

        @staticmethod
        def run():
            return None

    monkeypatch.setattr(
        run_automationbench,
        "parse_args",
        lambda: SimpleNamespace(config="unused.yaml"),
    )
    monkeypatch.setattr(
        run_automationbench.MempConfig,
        "from_yaml",
        staticmethod(lambda _path: config),
    )
    monkeypatch.setattr(
        run_automationbench,
        "setup_logging",
        lambda _name: tmp_path / "run.log",
    )
    monkeypatch.setattr(
        run_automationbench,
        "sanitized_config",
        lambda _config: {},
    )
    monkeypatch.setattr(
        run_automationbench,
        "OpenAILLM",
        lambda **_kwargs: SimpleNamespace(),
    )
    monkeypatch.setattr(run_automationbench, "OpenAIEmbedder", FakeEmbedder)
    monkeypatch.setattr(run_automationbench, "MemoryService", fake_memory_service)
    monkeypatch.setattr(run_automationbench, "AutomationBenchRunner", FakeRunner)
    monkeypatch.delenv("AUTOMATIONBENCH_TEST_API_KEY", raising=False)

    run_automationbench.main()

    assert captured["adjustment_include_failed_trajectory"] is True
