import json

from memq.healthbench import load_healthbench
from memq.run.healthbench_heldout_runner import HealthBenchFrozenEvaluator


def _row(prompt_id):
    return {
        "prompt_id": str(prompt_id),
        "prompt": [{"role": "user", "content": f"question {prompt_id}"}],
        "rubrics": [{"criterion": "correct", "points": 1, "tags": ["axis:accuracy"]}],
    }


def test_healthbench_loader_accepts_explicit_heldout_count(tmp_path):
    path = tmp_path / "heldout.jsonl"
    path.write_text(
        "\n".join(json.dumps(_row(index)) for index in range(200)),
        encoding="utf-8",
    )
    assert len(load_healthbench(path, expected_count=200)) == 200


def test_heldout_rejects_training_overlap(tmp_path):
    path = tmp_path / "heldout.jsonl"
    path.write_text(
        "\n".join(json.dumps(_row(index)) for index in range(200)),
        encoding="utf-8",
    )

    class Source:
        rows = [_row(0)]

        @staticmethod
        def _committed_epochs():
            return [20]

    try:
        HealthBenchFrozenEvaluator(
            source_runner=Source(),
            actor_provider=object(),
            grader_provider=object(),
            data_path=str(path),
            split="dev",
            run_dir=tmp_path / "eval",
            batch_size=100,
            actor_max_inflight=1,
            grader_max_inflight=1,
            grader_model="judge",
        )
    except ValueError as exc:
        assert "overlaps training prompts" in str(exc)
    else:
        raise AssertionError("training/held-out overlap was not rejected")


def test_frozen_fingerprint_covers_memory_q_and_critic_state():
    class Store:
        payloads = [{
            "id": "m1",
            "memory": "answer",
            "metadata": {"q_value": 0.7, "last_used_at": "volatile"},
        }]

        def get_all(self):
            return self.payloads

    class Memory:
        _store = Store()
        dict_memory = {"query": ["m1"]}

    class Critic:
        version = 2

        def state_dict(self):
            return {"version": self.version, "criterion": "criterion"}

    class VPI:
        critics = {0: Critic()}

    class Source:
        memory_service = Memory()
        vpi = VPI()

    evaluator = HealthBenchFrozenEvaluator.__new__(HealthBenchFrozenEvaluator)
    evaluator.source_runner = Source()
    before = evaluator._frozen_state_fingerprint()
    Source.memory_service._store.payloads[0]["metadata"]["last_used_at"] = "changed"
    assert evaluator._frozen_state_fingerprint() == before
    Source.memory_service._store.payloads[0]["metadata"]["q_value"] = 0.8
    assert evaluator._frozen_state_fingerprint() != before


def test_train_replay_can_hide_q_text_without_hiding_response(tmp_path):
    path = tmp_path / "train.jsonl"
    path.write_text(json.dumps(_row("same")), encoding="utf-8")

    class Source:
        rows = [_row("same")]
        vpi = object()

        @staticmethod
        def _committed_epochs():
            return [10]

        @staticmethod
        def _retrieve(query, prompt_id):
            return [{"memory_id": "m1"}]

        @staticmethod
        def _memory_context(memories, *, include_q_text=True):
            return "ANSWER" + (" Q_TEXT" if include_q_text else "")

    class Actor:
        @staticmethod
        def generate(messages, **kwargs):
            assert "ANSWER" in messages[0]["content"]
            assert "Q_TEXT" not in messages[0]["content"]
            return "response"

    evaluator = HealthBenchFrozenEvaluator(
        source_runner=Source(), actor_provider=Actor(), grader_provider=object(),
        data_path=str(path), split="train_replay", run_dir=tmp_path / "eval",
        batch_size=100, actor_max_inflight=1, grader_max_inflight=1,
        grader_model="judge", expected_count=1, allow_training_overlap=True,
        include_q_text=False,
    )
    payload = evaluator._actor(_row("same"))
    assert payload["q_text_visible_to_actor"] is False


def test_frozen_actor_failure_becomes_task_level_skip(tmp_path):
    path = tmp_path / "train.jsonl"
    path.write_text(json.dumps(_row("blocked")), encoding="utf-8")

    class Source:
        rows = [_row("blocked")]
        vpi = object()

        @staticmethod
        def _committed_epochs():
            return [20]

        @staticmethod
        def _retrieve(query, prompt_id):
            return []

        @staticmethod
        def _memory_context(memories, *, include_q_text=True):
            return ""

    class Actor:
        @staticmethod
        def generate(messages, **kwargs):
            raise RuntimeError("content inspection rejected output")

    evaluator = HealthBenchFrozenEvaluator(
        source_runner=Source(), actor_provider=Actor(), grader_provider=object(),
        data_path=str(path), split="train_replay", run_dir=tmp_path / "eval",
        batch_size=100, actor_max_inflight=1, grader_max_inflight=1,
        grader_model="judge", expected_count=1, allow_training_overlap=True,
        include_q_text=False,
    )

    actor = evaluator._actor(_row("blocked"))
    graded = evaluator._grade(actor)

    assert actor["actor_skipped"] is True
    assert graded["grader_skipped"] is True
    assert graded["feedback"] is None
