import json
from pathlib import Path

import pytest

from memq.healthbench import build_healthbench_actor_messages
from memq.configs.config import ExperimentConfig
from memq.run.healthbench_memrl_runner import HealthBenchMemRLRunner
from memq.service.memory_service import MemoryService
from memq.run.healthbench_rag_runner import (
    HealthBenchRAGOutcomeRunner,
    HealthBenchRAGRunner,
    rag_outcome_reflection_prompt,
)


def test_healthbench_memrl_keeps_all_query_memories_by_default():
    config = ExperimentConfig(experiment_name="test")
    assert config.healthbench_memrl_latest_memory_per_query is False


def test_add_memories_honors_all_history_query_index():
    service = MemoryService.__new__(MemoryService)
    service.dict_memory = {}
    service.query_embeddings = {}
    service.add_similarity_threshold = 1.01
    service.latest_memory_per_query = False
    service.rl_config = None
    service.embedding_provider = None
    service.update_memories = lambda **kwargs: [
        (query, f"memory-{index}")
        for index, query in enumerate(kwargs["task_descriptions"])
    ]

    result = service.add_memories(
        task_descriptions=["same query", "same query"],
        trajectories=["answer one", "answer two"],
        successes=[False, True],
    )

    assert len(result) == 2
    assert service.dict_memory["same query"] == ["memory-0", "memory-1"]


def test_add_memories_honors_latest_only_query_index():
    service = MemoryService.__new__(MemoryService)
    service.dict_memory = {}
    service.query_embeddings = {}
    service.add_similarity_threshold = 1.01
    service.latest_memory_per_query = True
    service.rl_config = None
    service.embedding_provider = None
    service.update_memories = lambda **kwargs: [
        (query, f"memory-{index}")
        for index, query in enumerate(kwargs["task_descriptions"])
    ]

    service.add_memories(
        task_descriptions=["same query", "same query"],
        trajectories=["answer one", "answer two"],
        successes=[False, True],
    )

    assert service.dict_memory["same query"] == ["memory-1"]


def test_healthbench_actor_messages_use_one_bfcl_style_system_message():
    conversation = [
        {"role": "user", "content": "first question"},
        {"role": "assistant", "content": "prior answer"},
        {"role": "user", "content": "follow-up"},
    ]

    messages = build_healthbench_actor_messages(
        conversation,
        memory_context="[Retrieved Memory Context]\nexample",
    )

    assert [message["role"] for message in messages] == [
        "system", "user", "assistant", "user"
    ]
    assert "[Retrieved Memory Context]" in messages[0]["content"]
    assert "[Current Regional Criterion]" not in messages[0]["content"]
    assert messages[1:] == conversation
    assert conversation[0]["role"] == "user"


def test_healthbench_actor_messages_merge_existing_system_and_validate_roles():
    messages = build_healthbench_actor_messages([
        {"role": "system", "content": "dataset instruction"},
        {"role": "user", "content": "question"},
    ])

    assert [message["role"] for message in messages] == ["system", "user"]
    assert "dataset instruction" in messages[0]["content"]
    with pytest.raises(ValueError, match="unsupported HealthBench message role"):
        build_healthbench_actor_messages([{"role": "tool", "content": "result"}])


def test_rag_retrieval_uses_dense_top3_without_reranking():
    class Memory:
        @staticmethod
        def retrieve_query(**kwargs):
            assert kwargs["k"] == 3
            return {"selected": [{"memory_id": str(index)} for index in range(5)]}

    runner = HealthBenchRAGRunner.__new__(HealthBenchRAGRunner)
    runner.memory_service = Memory()
    assert [item["memory_id"] for item in runner._retrieve("question")] == ["0", "1", "2"]


def test_rag_actor_honors_temperature_and_thinking_config(tmp_path):
    class Actor:
        def __init__(self):
            self.kwargs = None

        def generate(self, messages, **kwargs):
            self.kwargs = kwargs
            return "fresh answer"

    runner = HealthBenchRAGRunner.__new__(HealthBenchRAGRunner)
    runner.actor_provider = Actor()
    runner.actor_temperature = 0.3
    runner.disable_actor_thinking = False
    runner.seed = 42
    runner.stage_dir = tmp_path / "stages"
    runner._retrieve = lambda query: [{
        "memory_id": "memory-1",
        "content": "complete historical answer",
        "metadata": {},
    }]
    payload = runner._actor({
        "prompt_id": "task-1",
        "prompt": [{"role": "user", "content": "question"}],
        "rubrics": [],
    }, 2)

    assert payload["actor_response"] == "fresh answer"
    assert payload["actor_seed"] is not None
    assert 0 <= payload["actor_seed"] < 2_147_483_647
    assert runner.actor_provider.kwargs["temperature"] == 0.3
    assert runner.actor_provider.kwargs["seed"] == payload["actor_seed"]
    assert (
        runner.actor_provider.kwargs["extra_body"]["chat_template_kwargs"]
        ["enable_thinking"] is True
    )


def test_rag_writes_only_validation_successes_and_maps_result_order():
    class Memory:
        def __init__(self):
            self.calls = []

        def add_memories(self, **kwargs):
            self.calls.append(kwargs)
            return [(query, f"memory-{index}") for index, query in enumerate(kwargs["task_descriptions"])]

    runner = HealthBenchRAGRunner.__new__(HealthBenchRAGRunner)
    runner.memory_service = Memory()
    runner.success_threshold = 0.5
    payloads = [
        {
            "prompt_id": "pass",
            "query": "passed query",
            "actor_response": "passed answer",
            "feedback": {
                "raw_score": 0.6,
                "clipped_score": 0.6,
                "normalized_score": 0.7,
                "axis_scores": {},
            },
            "retrieved_memory_ids": [],
        },
        {
            "prompt_id": "boundary",
            "query": "boundary query",
            "actor_response": "boundary answer",
            "feedback": {
                "raw_score": 0.5,
                "clipped_score": 0.5,
                "normalized_score": 0.5,
                "axis_scores": {},
            },
            "retrieved_memory_ids": [],
        },
        {
            "prompt_id": "fail",
            "query": "failed query",
            "actor_response": "failed answer",
            "feedback": {
                "raw_score": 0.4,
                "clipped_score": 0.4,
                "normalized_score": 0.5,
                "axis_scores": {},
            },
            "retrieved_memory_ids": [],
        },
    ]
    mapping = runner._write_success_memories(payloads, epoch=1)
    assert mapping == {
        "pass": "memory-0",
        "boundary": "memory-1",
        "fail": None,
    }
    assert runner.memory_service.calls[0]["successes"] == [True, True]
    assert runner.memory_service.calls[0]["metadatas"][0]["normalized_reward"] == 0.7


def test_outcome_rag_context_exposes_scores_and_optional_reflection():
    memory = {
        "content": "fallback",
        "metadata": {
            "full_content": "historical answer",
            "clipped_score": 0.7,
            "axis_scores": {"accuracy": 0.8, "completeness": None},
            "outcome_reflection": "WHAT_WORKED:\nGrounded claim.",
        },
    }
    runner = HealthBenchRAGOutcomeRunner.__new__(HealthBenchRAGOutcomeRunner)
    runner.actor_memory_mode = "scores_only"
    scores = runner._memory_context([memory])
    assert '"clipped_score": 0.7' in scores
    assert "historical answer" in scores
    assert "OUTCOME_CONDITIONED_SELF_REFLECTION" not in scores
    runner.actor_memory_mode = "scores_reflection"
    reflected = runner._memory_context([memory])
    assert "OUTCOME_CONDITIONED_SELF_REFLECTION" in reflected
    assert "Grounded claim" in reflected


def test_outcome_reflection_prompt_has_scores_but_no_rubric_payload():
    prompt = rag_outcome_reflection_prompt({
        "query": "medical query",
        "actor_response": "medical response",
        "feedback": {
            "clipped_score": 0.6,
            "axis_scores": {"accuracy": 0.4},
            "rubric_grades": [{"criterion": "secret criterion"}],
        },
    })
    assert '"clipped_score": 0.6' in prompt
    assert '"accuracy": 0.4' in prompt
    assert "secret criterion" not in prompt


def test_outcome_rag_keeps_positive_memory_gate_for_reflection_mode(tmp_path):
    class Memory:
        def __init__(self):
            self.calls = []

        def add_memories(self, **kwargs):
            self.calls.append(kwargs)
            return [(query, "memory-0") for query in kwargs["task_descriptions"]]

    runner = HealthBenchRAGOutcomeRunner.__new__(HealthBenchRAGOutcomeRunner)
    runner.memory_service = Memory()
    runner.success_threshold = 0.5
    runner.actor_memory_mode = "scores_reflection"
    runner.reflection_provider = object()
    runner.reflection_workers = 1
    runner.stage_dir = tmp_path
    runner._generate_outcome_reflection = lambda payload: "WHAT_WORKED:\nA\nWHAT_TO_IMPROVE:\nB\nTRANSFER:\nIF X THEN Y"
    payloads = [
        {
            "prompt_id": "pass",
            "query": "passed query",
            "actor_response": "passed answer",
            "feedback": {
                "raw_score": 0.5,
                "clipped_score": 0.5,
                "normalized_score": 0.6,
                "axis_scores": {"accuracy": 0.5},
            },
            "retrieved_memory_ids": [],
        },
        {
            "prompt_id": "fail",
            "query": "failed query",
            "actor_response": "failed answer",
            "feedback": {
                "raw_score": 0.4,
                "clipped_score": 0.4,
                "normalized_score": 0.5,
                "axis_scores": {"accuracy": 0.4},
            },
            "retrieved_memory_ids": [],
        },
    ]
    mapping = runner._write_success_memories(payloads, epoch=1)
    assert mapping == {"pass": "memory-0", "fail": None}
    assert runner.memory_service.calls[0]["task_descriptions"] == ["passed query"]
    metadata = runner.memory_service.calls[0]["metadatas"][0]
    assert metadata["rubric_visible_to_reflection"] is False
    assert "WHAT_WORKED" in metadata["outcome_reflection"]


def test_memrl_updates_retrieved_memory_with_continuous_normalized_reward():
    class Memory:
        def __init__(self):
            self.updates = []
            self.max_updates = 0

        def update_value(self, memory_id, reward):
            self.updates.append((memory_id, reward))
            return reward

        def _update_q_max(self):
            self.max_updates += 1

    runner = HealthBenchMemRLRunner.__new__(HealthBenchMemRLRunner)
    runner.memory_service = Memory()
    runner.actor_workers = 2
    count = runner._update_retrieved_values([
        {
            "retrieved_memory_ids": ["m1", "m2"],
            "feedback": {"normalized_score": 10 / 23},
        }
    ])
    assert count == 2
    assert runner.memory_service.updates == [("m1", 10 / 23), ("m2", 10 / 23)]
    assert runner.memory_service.max_updates == 1


def test_memrl_writes_successes_and_failure_reflections():
    class Memory:
        def __init__(self):
            self.calls = []

        def add_memories(self, **kwargs):
            self.calls.append(kwargs)
            return [
                (query, f"memory-{index}")
                for index, query in enumerate(kwargs["task_descriptions"])
            ]

    runner = HealthBenchMemRLRunner.__new__(HealthBenchMemRLRunner)
    runner.memory_service = Memory()
    runner.success_threshold = 0.5
    payloads = [
        {
            "prompt_id": "pass",
            "query": "passed query",
            "actor_response": "passed answer",
            "feedback": {
                "raw_score": 0.6,
                "clipped_score": 0.6,
                "normalized_score": 0.7,
                "axis_scores": {},
            },
            "retrieved_memory_ids": ["old-pass"],
        },
        {
            "prompt_id": "fail",
            "query": "failed query",
            "actor_response": "failed answer",
            "feedback": {
                "raw_score": 0.4,
                "clipped_score": 0.4,
                "normalized_score": 0.5,
                "axis_scores": {},
            },
            "retrieved_memory_ids": ["old-fail"],
        },
    ]
    mapping = runner._write_memories(payloads, epoch=1)
    assert mapping == {"pass": "memory-0", "fail": "memory-1"}
    call = runner.memory_service.calls[0]
    assert call["successes"] == [True, False]
    assert call["metadatas"][0]["memory_kind"] == "raw_successful_trajectory"
    assert call["metadatas"][1]["memory_kind"] == "failure_reflection"


def test_memrl_answer_only_writes_and_renders_raw_answers():
    class Memory:
        def __init__(self):
            self.calls = []

        def add_memories(self, **kwargs):
            self.calls.append(kwargs)
            return [
                (query, f"memory-{index}")
                for index, query in enumerate(kwargs["task_descriptions"])
            ]

    runner = HealthBenchMemRLRunner.__new__(HealthBenchMemRLRunner)
    runner.memory_service = Memory()
    runner.success_threshold = 0.5
    runner.answer_only_memory = True
    payloads = [
        {
            "prompt_id": "fail",
            "query": "failed query",
            "actor_response": "complete failed answer",
            "feedback": {
                "raw_score": 0.4,
                "clipped_score": 0.4,
                "normalized_score": 0.5,
                "axis_scores": {},
            },
            "retrieved_memory_ids": [],
        }
    ]

    mapping = runner._write_memories(payloads, epoch=1)
    assert mapping == {"fail": "memory-0"}
    call = runner.memory_service.calls[0]
    assert call["successes"] == [False]
    assert call["trajectories"] == ["complete failed answer"]
    assert call["metadatas"][0]["memory_kind"] == "raw_answer"
    assert call["metadatas"][0]["raw_answer"] == "complete failed answer"

    context = runner._memory_context([
        {
            "metadata": {
                "raw_answer": "complete failed answer",
                "full_content": "Task: failed query\n\ncomplete failed answer",
                "memory_kind": "raw_answer",
            }
        }
    ])
    assert "[HISTORICAL RESPONSE 1]" in context
    assert "complete failed answer" in context
    assert "Task: failed query" not in context
    assert "FAILURE REFLECTION" not in context


def test_token_usage_delta_keeps_roles_and_totals_separate():
    before = {
        "actor": {"requests": 1, "prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        "grader": {"requests": 1, "prompt_tokens": 20, "completion_tokens": 3, "total_tokens": 23},
        "memory": {"requests": 0, "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        "embedding": {"requests": 1, "total_tokens": 7},
    }
    after = {
        "actor": {"requests": 3, "prompt_tokens": 40, "completion_tokens": 15, "total_tokens": 55},
        "grader": {"requests": 3, "prompt_tokens": 70, "completion_tokens": 13, "total_tokens": 83},
        "memory": {"requests": 1, "prompt_tokens": 8, "completion_tokens": 4, "total_tokens": 12},
        "embedding": {"requests": 4, "total_tokens": 27},
    }
    delta = HealthBenchRAGRunner._token_usage_delta(before, after)
    assert delta["by_role"]["actor"]["total_tokens"] == 40
    assert delta["by_role"]["grader"]["total_tokens"] == 60
    assert delta["by_role"]["memory"]["total_tokens"] == 12
    assert delta["embedding_total_tokens"] == 20
    assert delta["llm_total_tokens"] == 112


def test_rag_restores_latest_committed_batch(tmp_path):
    class Memory:
        def __init__(self):
            self.loaded = []

        def load_checkpoint_snapshot(self, path):
            self.loaded.append(path)

    runner = HealthBenchRAGRunner.__new__(HealthBenchRAGRunner)
    runner.batch_size = 100
    runner.checkpoint_dir = tmp_path / "checkpoints"
    runner.memory_service = Memory()
    marker = runner.checkpoint_dir / "epoch_2" / "batch_3" / "COMMITTED.json"
    marker.parent.mkdir(parents=True)
    marker.write_text(json.dumps({
        "epoch": 2,
        "batch": 3,
        "completed_prompt_ids": [str(index) for index in range(100)],
        "memory_snapshot": "/snapshot/2003",
        "stats": {},
    }))

    runner._restore_latest_epoch()

    assert (runner.start_epoch, runner.start_batch) == (2, 4)
    assert runner.memory_service.loaded == ["/snapshot/2003"]


def test_batch_token_usage_merges_across_resume_boundaries():
    merged = HealthBenchRAGRunner._merge_token_usage([
        {
            "token_usage": {
                "by_role": {
                    "actor": {"requests": 2, "total_tokens": 20},
                    "embedding": {"requests": 1, "total_tokens": 5},
                }
            }
        },
        {
            "token_usage": {
                "by_role": {
                    "actor": {"requests": 3, "total_tokens": 30},
                    "grader": {"requests": 5, "total_tokens": 40},
                    "embedding": {"requests": 2, "total_tokens": 7},
                }
            }
        },
    ])

    assert merged["by_role"]["actor"]["total_tokens"] == 50
    assert merged["by_role"]["grader"]["total_tokens"] == 40
    assert merged["llm_total_tokens"] == 90
    assert merged["embedding_total_tokens"] == 12


def test_rag_parallel_isolates_one_failed_future():
    def work(value):
        if value == "bad":
            raise RuntimeError("transient actor failure")
        return {"value": value}

    results = HealthBenchRAGRunner._parallel(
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
    assert "transient actor failure" in failed["reason"]


def test_rag_actor_failure_is_persisted_as_retryable_skip(tmp_path):
    runner = HealthBenchRAGRunner.__new__(HealthBenchRAGRunner)
    runner.stage_dir = tmp_path / "stages"
    row = {
        "prompt_id": "task-1",
        "prompt": [{"role": "user", "content": "question"}],
        "rubrics": [],
    }

    payload = runner._actor_failure(row, 3, RuntimeError("API unavailable"))
    persisted = json.loads(runner._stage_path(3, "task-1").read_text())

    assert payload["actor_skipped"] is True
    assert payload["actor_complete"] is False
    assert persisted["actor_skip_reason"] == "API unavailable"


def test_rag_actor_skip_bypasses_grader_and_learning(tmp_path):
    runner = HealthBenchRAGRunner.__new__(HealthBenchRAGRunner)
    runner.stage_dir = tmp_path / "stages"
    payload = {
        "epoch": 1,
        "prompt_id": "task-2",
        "actor_skipped": True,
    }

    result = runner._grade(payload)

    assert result["feedback"] is None
    assert result["grader_skipped"] is True
    assert result["grader_skip_reason"] == "actor_skipped"


def test_token_usage_is_restored_from_existing_logs(tmp_path):
    from memq.providers.embedding import OpenAIEmbedder
    from memq.providers.llm import OpenAILLM

    llm_log = tmp_path / "actor.jsonl"
    llm_log.write_text(
        "\n".join([
            json.dumps({"usage": {
                "prompt_tokens": 11,
                "completion_tokens": 7,
                "total_tokens": 18,
            }}),
            json.dumps({"error": "retryable failure"}),
            "malformed",
        ]) + "\n"
    )
    embedding_log = tmp_path / "embedding.jsonl"
    embedding_log.write_text(
        json.dumps({"usage": {"prompt_tokens": 13, "total_tokens": 13}}) + "\n"
    )

    llm = OpenAILLM(
        api_key="test",
        model="test-model",
        token_log_path=str(llm_log),
    )
    embedding = OpenAIEmbedder(
        api_key="test",
        model="test-embedding",
        token_log_path=str(embedding_log),
    )

    assert llm.usage_snapshot() == {
        "requests": 1,
        "prompt_tokens": 11,
        "completion_tokens": 7,
        "total_tokens": 18,
    }
    assert embedding.usage_snapshot() == {
        "requests": 1,
        "total_tokens": 13,
    }


def test_healthbench_grader_can_override_actor_provider(monkeypatch, tmp_path):
    from types import SimpleNamespace
    import run.run_healthbench_rag as launcher

    monkeypatch.setattr(launcher, "OpenAILLM", lambda **kwargs: kwargs)
    actor_config = SimpleNamespace(
        api_key="actor-key",
        model="actor-model",
        max_tokens=8192,
        provider="openai",
        api_version=None,
    )
    grader = launcher.make_llm(
        actor_config,
        "https://api.openai.com/v1",
        api_key="grader-key",
        model="gpt-4.1",
        provider="openai",
        max_tokens=4096,
        token_log_path=tmp_path / "grader.jsonl",
    )

    assert grader["api_key"] == "grader-key"
    assert grader["base_url"] == "https://api.openai.com/v1"
    assert grader["model"] == "gpt-4.1"
    assert grader["default_max_tokens"] == 4096
    assert grader["token_log_path"].endswith("grader.jsonl")


def test_rag_all_trajectory_mode_keeps_only_best_live_query_memory():
    class Store:
        def __init__(self):
            self.payloads = {
                "old": {"metadata": {"clipped_score": 0.8, "epoch": 1}},
            }

        def get(self, memory_id):
            return self.payloads.get(memory_id)

    class Memory:
        def __init__(self):
            self.dict_memory = {"same query": ["old"]}
            self._store = Store()
            self.calls = []

        def add_memories(self, **kwargs):
            self.calls.append(kwargs)
            result = []
            for index, (query, metadata) in enumerate(
                zip(kwargs["task_descriptions"], kwargs["metadatas"], strict=True)
            ):
                memory_id = f"new-{len(self.calls)}-{index}"
                self._store.payloads[memory_id] = {"metadata": metadata}
                self.dict_memory[query] = [memory_id]
                result.append((query, memory_id))
            return result

    def payload(prompt_id, score):
        return {
            "prompt_id": prompt_id,
            "query": "same query",
            "actor_response": f"answer {prompt_id}",
            "feedback": {
                "raw_score": score,
                "clipped_score": score,
                "normalized_score": score,
                "axis_scores": {},
            },
            "retrieved_memory_ids": [],
        }

    runner = HealthBenchRAGRunner.__new__(HealthBenchRAGRunner)
    runner.memory_service = Memory()
    runner.success_threshold = 0.5
    runner.store_all_trajectories = True
    runner.best_memory_per_query = True

    runner._write_success_memories([payload("low", 0.2)], epoch=2)
    assert runner.memory_service.dict_memory["same query"] == ["old"]
    assert runner.memory_service.calls[0]["metadatas"][0]["success"] is False

    runner._write_success_memories([payload("high", 0.9)], epoch=3)
    assert runner.memory_service.dict_memory["same query"] == ["new-2-0"]
