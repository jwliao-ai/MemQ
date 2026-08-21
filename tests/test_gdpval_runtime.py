import base64
import json
from pathlib import Path
from types import SimpleNamespace

from PIL import Image

from mrl_tg.controller import VPIController
from mrl_tg.gdpval_eval.actor import (
    ACTOR_SYSTEM,
    GDPvalArtifactActor,
    RoundRobinActorProvider,
    parse_actor_action,
)
from mrl_tg.gdpval_eval.artifacts import ArtifactInspector
from mrl_tg.gdpval_eval.firewall import (
    audit_no_rubric_leak,
    safe_td_feedback,
    task_tokens,
)
from mrl_tg.gdpval_eval.grader import GDPvalLocalRubricGrader
from mrl_tg.prompts import gdpval_td_prompt
from mrl_tg.run.gdpval_runner import GDPvalRunner


def test_actor_parser_supports_json_and_qwen_text_tools():
    assert parse_actor_action('{"tool":"list_files","arguments":{}}')["tool"] == "list_files"
    action = parse_actor_action(
        "<tool_call><function=read_file><parameter=path>references/a.txt"
        "</parameter></function></tool_call>"
    )
    assert action == {"tool": "read_file", "arguments": {"path": "references/a.txt"}}

    class Function:
        name = "validate_artifacts"
        arguments = "{}"

    class ToolCall:
        function = Function()

    assert parse_actor_action("", [ToolCall()]) == {
        "tool": "validate_artifacts",
        "arguments": {},
    }


def test_actor_forward_contract_has_no_grader_inputs():
    lowered = ACTOR_SYSTEM.lower()
    assert "cannot see evaluation rubrics" in lowered
    assert "grader feedback" in lowered
    assert "expert deliverables" in lowered


def test_round_robin_actor_provider_rotates_endpoints():
    calls = []

    class Completions:
        def __init__(self, name):
            self.name = name

        def create(self, *, model, **kwargs):
            calls.append((self.name, model, kwargs["messages"]))
            return self.name

    def provider(name):
        return SimpleNamespace(
            model=f"model-{name}",
            client=SimpleNamespace(
                chat=SimpleNamespace(completions=Completions(name)),
            ),
        )

    routed = RoundRobinActorProvider([provider("a"), provider("b"), provider("c")])
    assert [routed.create_chat_completion(messages=[]) for _ in range(4)] == ["a", "b", "c", "a"]
    assert [name for name, _, _ in calls] == ["a", "b", "c", "a"]


def test_finish_requires_declared_nonempty_deliverables():
    class Worker:
        @staticmethod
        def exec(command, *, timeout=180):
            return 0, "missing"

    actor = object.__new__(GDPvalArtifactActor)
    result = actor._run_tool(Worker(), {
        "tool": "finish",
        "arguments": {"deliverables": ["deliverables/report.md"]},
    })
    assert result["exit_code"] == 1
    assert result["missing_deliverables"] == ["deliverables/report.md"]


def test_multimodal_grader_attaches_rendered_images(tmp_path):
    class Provider:
        model = "judge"

    image = tmp_path / "page.png"
    Image.new("RGB", (16, 16), "red").save(image)
    grader = GDPvalLocalRubricGrader(Provider(), inspector=ArtifactInspector())
    content = grader._multimodal_content(
        "prompt",
        {"files": [{"rendered_files": [str(image)]}]},
        {"files": []},
    )
    assert content[0] == {"type": "text", "text": "prompt"}
    assert content[1]["type"] == "image_url"
    assert content[1]["image_url"]["url"].startswith("data:image/jpeg;base64,")


def test_multimodal_grader_respects_compressed_payload_budget(tmp_path):
    class Provider:
        model = "judge"

    images = []
    for index in range(3):
        path = tmp_path / f"page-{index}.png"
        Image.new("RGB", (1024, 1024), (index * 50, 20, 30)).save(path)
        images.append(str(path))
    grader = GDPvalLocalRubricGrader(
        Provider(),
        inspector=ArtifactInspector(),
        max_visuals_per_call=3,
        max_visual_payload_bytes=20_000,
        max_visual_edge=256,
    )
    content = grader._multimodal_content(
        "prompt",
        {"files": [{"rendered_files": images}]},
        {"files": []},
    )
    encoded_bytes = sum(
        len(base64.b64decode(item["image_url"]["url"].split(",", 1)[1]))
        for item in content[1:]
    )
    assert len(content) > 1
    assert encoded_bytes <= 20_000


def test_rubric_canary_is_blocked_from_td_and_criterion():
    canary = "CANARY_RUBRIC_LEAK_7F91"
    rubrics = [{
        "rubric_item_id": "rid-1",
        "criterion": f"The artifact must include {canary} and a signed approval section",
        "score": 2,
    }]
    result = audit_no_rubric_leak(
        f"Add {canary} to the regional criterion", rubrics=rubrics,
        task_specific_tokens=[canary],
    )
    assert result.safe is False
    safe, result = safe_td_feedback(
        f'The grader requirement says to include {canary}',
        rubrics=rubrics,
        task_specific_tokens=[canary],
    )
    assert result.safe is False
    assert canary not in safe
    assert json.loads(safe)["firewall_blocked"] is True

    prompt = gdpval_td_prompt(
        "task", "trajectory", "qtext",
        {"local_proxy_score": 0.75, "rubric_grades": [{
            **rubrics[0], "verdict": "not_met", "evidence": ["missing section"],
        }]},
    )
    assert "rid-1" not in prompt
    assert '"score": 2' not in prompt
    assert "0.75" not in prompt


def test_firewall_extracts_task_specific_entities_and_file_names():
    tokens = task_tokens({
        "task_id": "task-1",
        "prompt": "Prepare the Aurisic Holdings report for account GL-2048.",
        "reference_files": ["reference_files/input/Trial Balance.xlsx"],
        "deliverable_files": [],
    })
    assert "Aurisic Holdings" in tokens
    assert "GL-2048" in tokens
    assert "Trial Balance.xlsx" in tokens


def test_public_trajectory_removes_private_paths_and_score():
    payload = {
        "task_id": "task",
        "attempt": {
            "trace": [],
            "artifact_paths": ["/private/run/answer.xlsx"],
            "artifact_sha256": {"/private/run/answer.xlsx": "abc"},
        },
        "artifact_inspection": {
            "artifact_sha256": "private",
            "files": [{"path": "/private/run/answer.xlsx", "name": "answer.xlsx", "rendered_files": ["/private/page.png"]}],
        },
        "feedback": {"local_proxy_score": 0.25},
    }
    forward = GDPvalRunner._trajectory(payload)
    assert "/private/" not in forward
    assert "0.25" not in forward
    failed = GDPvalRunner._trajectory(payload, include_score=True)
    assert '"observed_final_score": 0.25' in failed


def test_vpi_actor_memory_contains_source_trajectory_and_latest_q_text():
    memories = GDPvalRunner._actor_memory([{
        "memory_id": "m1",
        "metadata": {
            "full_content": "Q_TEXT: reusable guidance",
            "vpi_source_trajectory": "created and validated answer.xlsx",
            "gdpval_artifact_bundle_path": "/audit/artifacts",
        },
    }])
    assert memories[0]["text"] == (
        "SOURCE TRAJECTORY:\ncreated and validated answer.xlsx\n\n"
        "LATEST Q_TEXT:\nQ_TEXT: reusable guidance"
    )
    assert memories[0]["artifact_bundle_path"] == "/audit/artifacts"


def test_gdpval_reranker_sees_only_query_and_q_text():
    class Provider:
        def __init__(self):
            self.messages = None

        def generate(self, messages, **kwargs):
            self.messages = messages
            return "[0, 1, 2]"

    class Audit:
        def log_prompt(self, **kwargs):
            pass

    provider = Provider()
    controller = object.__new__(VPIController)
    controller.source_benchmark = "gdpval_gold"
    controller.config = SimpleNamespace(
        textual_rerank_k=3,
        textual_rerank_mode="llm_topk",
        textual_rerank_temperature=0.0,
    )
    controller.llm_provider = provider
    controller.audit_logger = Audit()
    controller.router = SimpleNamespace(route=lambda query: 0)
    memories = [{
        "memory_id": f"private-{index}",
        "similarity": 0.987,
        "content": "SECRET SOURCE TRAJECTORY",
        "metadata": {"textual_value": f"Q_TEXT {index}"},
    } for index in range(4)]

    selected = controller.rerank_textual_memories("task query", memories)
    prompt = provider.messages[1]["content"]

    assert len(selected) == 3
    assert "task query" in prompt
    assert "Q_TEXT 0" in prompt
    assert "0.987" not in prompt
    assert "private-0" not in prompt
    assert "SECRET SOURCE TRAJECTORY" not in prompt


def test_single_td_failure_is_skipped_without_aborting_region_flush():
    class Critic:
        def __init__(self):
            self.signals = None

        def update_textual(self, signals, **kwargs):
            self.signals = signals
            return False

    signal = SimpleNamespace(
        task_id="task-1",
        task="query",
        td_error_node="old",
        td_feedback="old",
        step_index=0,
    )
    critic = Critic()
    controller = object.__new__(VPIController)
    controller.config = SimpleNamespace(max_workers=2, textual_memories_per_update=4)
    controller.textual_memory_signal_buffers = {0: [("memory-1", signal)]}
    controller.critics = {0: critic}
    controller.router = SimpleNamespace(route=lambda query: 0)
    controller.batch_count = 1
    controller.update_count = 0
    controller.last_textual_td_by_task_id = {}
    controller._compute_textual_td = lambda *args, **kwargs: (_ for _ in ()).throw(
        RuntimeError("synthetic TD failure")
    )

    updated, batches = controller._update_ready_textual_memory_critics(
        epoch=1,
        flush_partial=True,
    )

    assert (updated, batches) == (0, 1)
    assert signal.td_error_node is None
    assert signal.td_feedback == ""
    assert critic.signals == [signal]


def test_gdpval_does_not_write_retrieval_scores_into_memory_metadata():
    class Store:
        def __init__(self):
            self.updated = []

        def get_all(self):
            return [{"id": "m1", "metadata": {"rubric_visible": False}}]

        def update(self, *args):
            self.updated.append(args)

    store = Store()
    controller = object.__new__(VPIController)
    controller.source_benchmark = "gdpval_gold"
    controller.memory_service = SimpleNamespace(_store=store)

    controller._record_retrieval_outcomes([{
        "vpi_outcome_feedback": {"raw_score": 0.9},
        "retrieved_mems": {"all": [{"memory_id": "m1"}]},
    }], epoch=1)

    assert store.updated == []


def test_resume_uses_numeric_epoch_and_batch_order(tmp_path):
    class Memory:
        def __init__(self):
            self.loaded = []

        def load_checkpoint_snapshot(self, path):
            self.loaded.append(path)

    checkpoint_dir = tmp_path / "checkpoints"
    for epoch in (9, 10):
        target = checkpoint_dir / f"epoch_{epoch}"
        target.mkdir(parents=True)
        (target / "COMMITTED.json").write_text(json.dumps({
            "epoch": epoch,
            "batch": None,
            "memory_snapshot": f"epoch-{epoch}",
        }))
    for batch in (9, 10, 11):
        target = checkpoint_dir / "epoch_11" / f"batch_{batch}"
        target.mkdir(parents=True)
        (target / "COMMITTED.json").write_text(json.dumps({
            "epoch": 11,
            "batch": batch,
            "memory_snapshot": f"batch-{batch}",
        }))

    runner = object.__new__(GDPvalRunner)
    runner.checkpoint_dir = checkpoint_dir
    runner.memory_service = Memory()
    runner.vpi = None

    assert runner._restore() == (11, 12)
    assert runner.memory_service.loaded == ["epoch-10", "batch-11"]


def test_memrl_uses_continuous_q_and_score_only_failure_trajectory(tmp_path):
    class Memory:
        def __init__(self):
            self.q = []
            self.added = None

        def update_value(self, memory_id, reward):
            self.q.append((memory_id, reward))
            return reward

        def add_memories(self, **kwargs):
            self.added = kwargs
            return [
                (task, f"m-{index}")
                for index, task in enumerate(kwargs["task_descriptions"])
            ]

        def _update_q_max(self):
            pass

    memory = Memory()
    runner = object.__new__(GDPvalRunner)
    runner.memory_service = memory
    runner.success_threshold = 0.5
    base = {
        "epoch": 1,
        "occupation": "O",
        "query": "task",
        "reference_paths": [],
        "attempt": {
            "trace": [],
            "artifact_paths": [str(tmp_path / "a.xlsx")],
            "artifact_sha256": {},
        },
        "artifact_inspection": {},
        "retrieved_memory_ids": ["old"],
    }
    high = {
        **base,
        "task_id": "high",
        "feedback": {"gradable": True, "local_proxy_score": 0.75},
    }
    low = {
        **base,
        "task_id": "low",
        "feedback": {"gradable": True, "local_proxy_score": 0.25},
    }
    stats = GDPvalRunner._learn_memrl(runner, [high, low], 1)
    assert memory.q == [("old", 0.75), ("old", 0.25)]
    assert memory.added["successes"] == [True, False]
    assert "observed_final_score" not in memory.added["trajectories"][0]
    assert '"observed_final_score": 0.25' in memory.added["trajectories"][1]
    assert "rubric" not in memory.added["trajectories"][1].lower()
    assert stats["success_scripts"] == 1
    assert stats["failure_reflections"] == 1
