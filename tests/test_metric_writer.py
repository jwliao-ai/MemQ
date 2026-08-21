from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

from mrl_tg.run.tb_utils import init_metric_writer


def test_swanlab_writer_uses_runtime_parameter_names_and_explicit_step(
    monkeypatch, tmp_path: Path
):
    calls = {}

    class FakeRun:
        def log(self, payload, step=None):
            calls["log"] = (dict(payload), step)

        def finish(self):
            calls["finished"] = True

    def fake_init(**kwargs):
        calls["init"] = dict(kwargs)
        return FakeRun()

    monkeypatch.setitem(sys.modules, "swanlab", SimpleNamespace(init=fake_init))
    writer, destination, backend = init_metric_writer(
        tmp_path / "metrics",
        backend="swanlab",
        experiment_name="controlled-q-guide",
        config={"api_key": "***REDACTED***", "epochs": 5},
        swanlab_project="AutomationBench-Memory",
        swanlab_workspace="workspace",
        swanlab_mode="online",
    )

    writer.add_scalars({"train/reward": 0.75, "ignored": "text"}, step=3)
    writer.close()

    assert backend == "swanlab"
    assert destination == tmp_path / "metrics" / "swanlab"
    assert calls["init"]["name"] == "controlled-q-guide"
    assert calls["init"]["log_dir"] == str(destination)
    assert "experiment_name" not in calls["init"]
    assert "logdir" not in calls["init"]
    assert calls["log"] == ({"train/reward": 0.75}, 3)
    assert calls["finished"] is True
