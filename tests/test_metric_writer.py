from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

from mrl_tg.run.tb_utils import init_metric_writer, sanitize_metric_config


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
    assert calls["init"]["workspace"] == "workspace"
    assert "experiment_name" not in calls["init"]
    assert "logdir" not in calls["init"]
    assert calls["log"] == ({"train/reward": 0.75}, 3)
    assert calls["finished"] is True


def test_swanlab_writer_supports_new_init_parameter_names(
    monkeypatch, tmp_path: Path
):
    calls = {}

    class FakeRun:
        def log(self, payload, step=None):
            return None

        def finish(self):
            return None

    def fake_init(
        *, project=None, experiment_name=None, config=None, logdir=None,
        mode=None, **kwargs
    ):
        calls["init"] = {
            "project": project,
            "experiment_name": experiment_name,
            "config": config,
            "logdir": logdir,
            "mode": mode,
            **kwargs,
        }
        return FakeRun()

    monkeypatch.setitem(sys.modules, "swanlab", SimpleNamespace(init=fake_init))
    _, destination, _ = init_metric_writer(
        tmp_path / "metrics",
        backend="swanlab",
        experiment_name="future-sdk-run",
        config={},
    )

    assert calls["init"]["experiment_name"] == "future-sdk-run"
    assert calls["init"]["logdir"] == str(destination)
    assert "name" not in calls["init"]
    assert "log_dir" not in calls["init"]


def test_swanlab_writer_omits_empty_workspace_and_finishes_once(
    monkeypatch, tmp_path: Path
):
    calls = {"finished": 0}

    class FakeRun:
        def log(self, payload, step=None):
            calls["log"] = (dict(payload), step)

        def finish(self):
            calls["finished"] += 1

    def fake_init(**kwargs):
        calls["init"] = dict(kwargs)
        return FakeRun()

    monkeypatch.setitem(sys.modules, "swanlab", SimpleNamespace(init=fake_init))
    writer, _, backend = init_metric_writer(
        tmp_path / "metrics",
        backend="swanlab",
        experiment_name="bfcl-group",
        config={},
        swanlab_project="BFCL-Memory",
        swanlab_workspace=None,
        swanlab_mode="offline",
    )

    writer.add_scalar("Train/Epoch_Success_Rate", 0.5, step=2)
    writer.close()
    writer.close()

    assert backend == "swanlab"
    assert "workspace" not in calls["init"]
    assert calls["init"]["project"] == "BFCL-Memory"
    assert calls["finished"] == 1


def test_metric_config_redacts_credentials_without_hiding_token_limits():
    sanitized = sanitize_metric_config(
        {
            "llm": {"api_key": "secret", "max_tokens": 4096},
            "service": {"access_token": "secret", "endpoint": "local"},
        }
    )

    assert sanitized["llm"]["api_key"] == "***REDACTED***"
    assert sanitized["llm"]["max_tokens"] == 4096
    assert sanitized["service"]["access_token"] == "***REDACTED***"
