import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from mrl_tg.run.automationbench_runner import AutomationBenchRunner


@pytest.mark.asyncio
async def test_periodic_frozen_eval_precedes_commit_and_is_reused_as_final(tmp_path):
    runner = AutomationBenchRunner.__new__(AutomationBenchRunner)
    runner.output_dir = tmp_path
    (tmp_path / "eval").mkdir()
    runner.algorithm = "rag"
    runner.logger_destination = "offline"
    runner.train_dataset = [{"info": {"task_name": "sales.train"}}]
    runner.eval_dataset = [{"info": {"task_name": "sales.heldout"}}]
    runner.memid_pair = {}
    runner.exp = SimpleNamespace(
        start_epoch=0,
        num_epochs=1,
        valid_interval=1,
        val_before_train=False,
        max_steps=50,
        logger="offline",
        batch_size=50,
    )
    runner.ab = SimpleNamespace(max_concurrent=50, strict_assertions=True)
    runner.ab.actor_include_partial_credit = False
    runner.rl = SimpleNamespace(
        topk=5,
        epsilon=0.0,
        weight_sim=1.0,
        weight_q=0.0,
        normalize_dq=False,
        q_init_adaptive=False,
    )

    class MemoryService:
        _store = {}

        def set_epoch_info(self, *_args):
            pass

        def save_checkpoint_snapshot(self, root, checkpoint_id):
            Path(root, "snapshot", checkpoint_id).mkdir(parents=True)

    runner.memory_service = MemoryService()
    runner.config = SimpleNamespace(
        llm=SimpleNamespace(model="test"),
        memory=SimpleNamespace(
            load_from_checkpoint=False,
            checkpoint_path=None,
            k_retrieve=10,
        ),
    )
    runner._run_dataset = lambda dataset: _async_value([
        {
            "reward": 1.0,
            "info": {"task_name": dataset[0]["info"]["task_name"]},
        }
    ])
    runner._learn_batch = lambda *_args: []
    runner._write_outputs = lambda *_args, **_kwargs: {
        "total": 1,
        "question_accuracy": 1.0,
    }
    runner._provider_usage_metrics = lambda: {}
    runner._save_provenance = lambda _epoch: None
    runner._log_metrics = lambda *_args: None

    eval_calls = []

    async def frozen_eval(label, epoch):
        assert not (tmp_path / "epochs" / "epoch_000" / "COMMITTED.json").exists()
        eval_calls.append((label, epoch))
        (tmp_path / "eval" / f"{label}.jsonl").write_text("{}\n")
        return {"total": 1, "state_fingerprint": "stable"}

    runner._frozen_eval = frozen_eval
    await runner._run_async_impl()

    assert eval_calls == [("epoch_000", 0)]
    assert (tmp_path / "epochs" / "epoch_000" / "COMMITTED.json").exists()
    assert (tmp_path / "eval" / "after_train.jsonl").read_text() == "{}\n"
    metrics = json.loads((tmp_path / "eval" / "after_train_metrics.json").read_text())
    assert metrics["state_fingerprint"] == "stable"


async def _async_value(value):
    return value
