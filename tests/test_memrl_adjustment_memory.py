from __future__ import annotations

from mrl_tg.service.memory_store import MemoryStore
from mrl_tg.service.strategies import StrategyConfiguration
from mrl_tg.service.updater import AdjustmentConfig, AdjustmentUpdater


class FakeLLM:
    def generate(self, messages, temperature=0.3):
        return "The command changed the wrong path; verify the requested path."


def make_updater(*, include_failed_trajectory: bool) -> AdjustmentUpdater:
    return AdjustmentUpdater(
        MemoryStore(vector_dim=4),
        num_workers=1,
        user_id="test",
        strategies=StrategyConfiguration.main_combination(),
        llm=FakeLLM(),
        embedder=None,
        adjustment_config=AdjustmentConfig(
            include_failed_trajectory=include_failed_trajectory
        ),
    )


def test_adjustment_can_include_complete_failed_trajectory():
    trajectory = "assistant: rm /wrong/path\nuser: operation failed"
    op = make_updater(include_failed_trajectory=True).prepare_update_op(
        "repair the requested path",
        trajectory,
        success=False,
    )
    metadata = op["payload"]["metadata"]
    content = metadata["full_content"]

    assert "Failed trajectory:" in content
    assert trajectory in content
    assert "What went wrong:" in content
    assert "verify the requested path" in content
    assert metadata["failed_trajectory_included"] is True
    assert metadata["failed_trajectory_omitted"] is False
    assert metadata["failed_trajectory_chars"] == len(trajectory)


def test_adjustment_omits_failed_trajectory_by_default():
    trajectory = "assistant: rm /wrong/path\nuser: operation failed"
    op = make_updater(include_failed_trajectory=False).prepare_update_op(
        "repair the requested path",
        trajectory,
        success=False,
    )
    metadata = op["payload"]["metadata"]
    content = metadata["full_content"]

    assert trajectory not in content
    assert "Failed approach: omitted from memory" in content
    assert metadata["failed_trajectory_included"] is False
    assert metadata["failed_trajectory_omitted"] is True
