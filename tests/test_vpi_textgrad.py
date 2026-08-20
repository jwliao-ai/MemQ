from __future__ import annotations

import hashlib
import json
import re
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from textgrad import Variable

from memq.service.memory_store import MemoryStore
from memq.service.memory_service import MemoryService
from memq.vpi import VPIController
from memq.vpi.critic import (
    TextualValueSignal,
    cap_trajectory_summary,
    validate_trajectory_q_text,
)
from memq.vpi.prompts import trajectory_direct_td_prompt


class FakeLLM:
    model = "fake-vpi"

    def generate(self, messages, **kwargs):
        system = str(messages[0]["content"])
        user = str(messages[-1]["content"])
        if "calibrated value critic" in system:
            return json.dumps({"value": 0.25, "interpretation": "uncertain but solvable"})
        if "compact reusable memory" in system:
            return json.dumps({
                "reflection": {
                    "approach": "Check prerequisites and compare evidence.",
                    "conditions": "Reuse only for similar science questions.",
                }
            })
        if "Produce a textual gradient" in system:
            return json.dumps({
                "gradient": "Give more weight to whether evidence entails the selected answer."
            })
        if "structure textual gradients" in system:
            match = re.search(r"feedback from (\d+)", user)
            signal_count = int(match.group(1)) if match else 2
            return json.dumps({
                "error_direction": "overestimate",
                "evidence": {
                    "signal_count": signal_count,
                    "update_candidate_count": signal_count,
                    "consistent_update_count": signal_count,
                    "calibrated_count": 0,
                    "summary": "Repeated missing end-state verification.",
                },
                "dominant_update": {
                    "direction": "tighten",
                    "target_rule": "verification",
                    "summary": "Require observable end-state verification.",
                },
                "preserve": [],
                "modify": [{
                    "target": "verification",
                    "problem": "Completion was inferred without final evidence.",
                    "replacement": "Use query and trajectory evidence to verify the requested end state.",
                }],
                "delete": [],
                "counterexample": "Purely syntactic tasks need no environment check.",
                "confidence": "high",
            })
        if "textual TD error" in system:
            return json.dumps({
                "reward_prediction": "failure",
                "observed_reward": "failure",
                "correction": "none",
                "reward_alignment": "correct",
                "correct_judgments": ["The predicted outcome matched."],
                "missed_success_causes": [],
                "missed_failure_causes": [],
                "overly_strict_rules": [],
                "incorrect_rules": [],
                "causal_explanation_errors": [],
                "criterion_feedback": ["Preserve outcome verification."],
            })
        if "Judge whether a cleaned experience" in system:
            return json.dumps({"score": 0.8, "interpretation": "conditional and reusable"})
        if "textual gradient descent" in system.lower() or "improved variable" in system.lower():
            return """<IMPROVED_VARIABLE>TRAJECTORY_VALUE_CRITERION:
GOAL_COMPLETION: Judge the requested final state from trajectory evidence.
EVIDENCE_SUFFICIENCY: Require observable evidence for completion.
SUCCESS_CAUSES: Identify actions that causally establish the final state.
FAILURE_CAUSES: Identify missing requirements and failed operations.
CRITICAL_ASSUMPTIONS: Expose assumptions unsupported by the trajectory.
VERIFICATION_REQUIREMENTS: Require verification appropriate to the query.
EFFICIENCY_AND_RISK: Notice destructive or unnecessary actions.
CREDIT_ASSIGNMENT: Identify the decisive observable action or omission.
</IMPROVED_VARIABLE>"""
        return (
            "<IMPROVED_VARIABLE>Prioritize entailment, prerequisite correctness, "
            "and calibrated uncertainty.</IMPROVED_VARIABLE>"
        )


class FakeEmbedder:
    def embed(self, texts):
        return [self.embed_single(text) for text in texts]

    def embed_single(self, text):
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        return [float(digest[index]) / 255.0 for index in range(8)]


class FakeMemoryService:
    def __init__(self, *, latest_memory_per_query=False):
        self._store = MemoryStore(vector_dim=8)
        self.dict_memory = {}
        self.query_embeddings = {}
        self._q_max = 0.0
        self.latest_memory_per_query = latest_memory_per_query

    def index_memory_for_query(self, query, memory_id):
        if self.latest_memory_per_query:
            self.dict_memory[str(query)] = [str(memory_id)]
        else:
            self.dict_memory.setdefault(str(query), []).append(str(memory_id))

    def _update_q_max(self):
        values = [
            float((payload.get("metadata") or {}).get("q_value", 0.0))
            for payload in self._store.get_all()
        ]
        self._q_max = max(values, default=0.0)


class VPITextGradTest(unittest.TestCase):
    @staticmethod
    def _valid_q_text(outcome: str, cause: str) -> str:
        return f"""Q_TEXT:
TRAJECTORY_SUMMARY:
The actor attempted the requested configuration. The final state was inspected.
OUTCOME:
{outcome}
EVIDENCE:
- The completed trajectory contains direct environment observations.
CAUSE:
{cause}
GUIDANCE:
Verify every requested end-state condition before finishing.
APPLICABILITY:
USE_WHEN: Similar stateful system tasks require end-state verification.
AVOID_WHEN: The task has no persistent environment state."""

    def test_direct_td_prompt_includes_query_and_complete_trajectory(self):
        prompt = trajectory_direct_td_prompt(
            "configure the service for alice",
            "root configured it, but alice could not use it",
            "Q_TEXT predicts success",
            0.0,
        )
        self.assertIn("User query:\nconfigure the service for alice", prompt)
        self.assertIn(
            "Completed trajectory:\nroot configured it, but alice could not use it",
            prompt,
        )
        self.assertIn("Trajectory critic Q_TEXT:\nQ_TEXT predicts success", prompt)
        self.assertIn("Observed terminal reward:\n0.0", prompt)

    def test_latest_index_rebuild_groups_trajectory_q_history_by_source_query(self):
        service = MemoryService.__new__(MemoryService)
        service.dict_memory = {}
        service.query_embeddings = {}
        service.embedding_provider = None
        service.latest_memory_per_query = True
        added = service._rebuild_local_memory_index([{
            "memories": [
                {
                    "id": "old",
                    "memory": "Q_TEXT from epoch 1",
                    "metadata": {"vpi_source_query": "same task"},
                },
                {
                    "id": "latest",
                    "memory": "Q_TEXT from epoch 2",
                    "metadata": {"vpi_source_query": "same task"},
                },
            ],
        }])
        self.assertEqual(added, 2)
        self.assertEqual(service.dict_memory, {"same task": ["latest"]})

    def test_direct_td_batch_skips_two_level_backward(self):
        config = SimpleNamespace(
            n_regions=1,
            kmeans_iterations=5,
            textgrad_max_tokens=1024,
            disable_thinking=False,
            gradient_memory=1,
            initial_dimensions="Judge complete trajectory outcomes.",
            value_mode="textual_dynamic",
            textual_value_granularity="trajectory",
            textual_gradient_mode="structured",
            textual_critic_update_mode="direct_td_batch",
            textual_criterion_max_chars=256,
            max_workers=1,
            critic_update_every_batches=1,
            reeval_enabled=False,
        )
        with tempfile.TemporaryDirectory() as tmp_dir:
            controller = VPIController(
                memory_service=FakeMemoryService(),
                llm_provider=FakeLLM(),
                embedding_provider=FakeEmbedder(),
                routing_queries=["configure and verify a service"],
                config=config,
                state_dir=tmp_dir,
            )
            critic = controller.critics[0]
            self.assertEqual(critic.textual_update_mode, "direct_td_batch")
            q_text = Variable(
                "Q_TEXT predicts failure with missing verification.",
                requires_grad=False,
                role_description="trajectory Q_TEXT",
            )
            td_error = critic.trajectory_direct_td_error(
                q_text,
                "configure service",
                "the command ran but user-level verification was missing",
                0.0,
            )
            signal = TextualValueSignal(
                task_id="task-1",
                task="configure service",
                state="configure service",
                action="",
                trajectory="unused by direct gradient",
                terminal_reward=0.0,
                textual_value=str(q_text.value),
                step_index=0,
                total_steps=1,
                value_node=q_text,
                td_error_node=td_error,
                td_feedback=str(td_error.value),
            )
            with patch.object(
                q_text,
                "grad_fn",
                side_effect=AssertionError("direct mode must not backpropagate Q_TEXT"),
            ):
                self.assertTrue(critic.update_textual([signal, signal]))
            self.assertEqual(critic.version, 1)

    def test_trajectory_q_memory_is_reevaluated_from_saved_source(self):
        config = SimpleNamespace(
            n_regions=1,
            kmeans_iterations=5,
            textgrad_max_tokens=1024,
            disable_thinking=False,
            gradient_memory=1,
            initial_dimensions="Judge complete trajectory outcomes.",
            value_mode="textual_dynamic",
            textual_value_granularity="trajectory",
            textual_gradient_mode="structured",
            textual_critic_update_mode="direct_td_batch",
            max_workers=2,
            reeval_recent_limit=0,
        )
        old_q = self._valid_q_text("UNCERTAIN", "Verification was incomplete.")
        new_q = self._valid_q_text("FAILURE", "The target user could not use the service.")
        with tempfile.TemporaryDirectory() as tmp_dir:
            service = FakeMemoryService()
            controller = VPIController(
                memory_service=service,
                llm_provider=FakeLLM(),
                embedding_provider=FakeEmbedder(),
                routing_queries=["configure a service for alice"],
                config=config,
                state_dir=tmp_dir,
            )
            region_id = next(iter(controller.critics))
            signal = TextualValueSignal(
                task_id="task-1",
                task="configure a service for alice",
                state="configure a service for alice",
                action="complete trajectory",
                trajectory="root configured it, but alice could not use it",
                terminal_reward=0.0,
                textual_value=old_q,
                value_node=Variable(
                    old_q,
                    requires_grad=False,
                    role_description="trajectory Q_TEXT",
                ),
            )
            memory_id = controller._write_textual_trajectory_memory(
                trajectory={
                    "sample_index": "task-1",
                    "task_description": "configure a service for alice",
                    "success": False,
                },
                signal=signal,
                region_id=region_id,
                epoch=1,
            )
            stored = service._store.get(memory_id)
            self.assertEqual(
                stored["metadata"]["vpi_source_trajectory"],
                signal.trajectory,
            )
            self.assertEqual(stored["metadata"]["observed_outcome"], "failure")

            critic = controller.critics[region_id]
            critic.version = 1
            with patch.object(
                critic,
                "evaluate_trajectory_q_variable",
                return_value=Variable(
                    new_q,
                    requires_grad=False,
                    role_description="updated trajectory Q_TEXT",
                ),
            ) as evaluate_mock:
                updated = controller.reestimate_stale_memories(
                    region_ids=[region_id],
                    recent_limit=0,
                    phase="test_epoch_end_reevaluation",
                )

            self.assertEqual(updated, 1)
            evaluate_mock.assert_called_once()
            self.assertEqual(evaluate_mock.call_args.args, (
                "configure a service for alice",
                "root configured it, but alice could not use it",
            ))
            refreshed = service._store.get(memory_id)
            self.assertEqual(refreshed["memory"], new_q)
            self.assertEqual(refreshed["metadata"]["full_content"], new_q)
            self.assertEqual(refreshed["metadata"]["textual_value"], new_q)
            self.assertEqual(refreshed["metadata"]["vpi_critic_version"], 1)
            self.assertEqual(refreshed["metadata"]["vpi_reevaluation_count"], 1)
            self.assertEqual(controller._last_reevaluation_stats["failed"], 0)

    def test_failed_trajectory_q_reevaluation_preserves_previous_value(self):
        config = SimpleNamespace(
            n_regions=1,
            kmeans_iterations=5,
            textgrad_max_tokens=1024,
            disable_thinking=False,
            gradient_memory=1,
            initial_dimensions="Judge complete trajectory outcomes.",
            value_mode="textual_dynamic",
            textual_value_granularity="trajectory",
            textual_gradient_mode="structured",
            textual_critic_update_mode="direct_td_batch",
            max_workers=1,
            reeval_recent_limit=0,
        )
        old_q = self._valid_q_text("UNCERTAIN", "Verification was incomplete.")
        with tempfile.TemporaryDirectory() as tmp_dir:
            service = FakeMemoryService()
            controller = VPIController(
                memory_service=service,
                llm_provider=FakeLLM(),
                embedding_provider=FakeEmbedder(),
                routing_queries=["configure a service"],
                config=config,
                state_dir=tmp_dir,
            )
            region_id = next(iter(controller.critics))
            signal = TextualValueSignal(
                task_id="task-1",
                task="configure a service",
                state="configure a service",
                action="complete trajectory",
                trajectory="configuration attempt",
                terminal_reward=0.0,
                textual_value=old_q,
                value_node=Variable(
                    old_q,
                    requires_grad=False,
                    role_description="trajectory Q_TEXT",
                ),
            )
            memory_id = controller._write_textual_trajectory_memory(
                trajectory={
                    "sample_index": "task-1",
                    "task_description": "configure a service",
                    "success": False,
                },
                signal=signal,
                region_id=region_id,
                epoch=1,
            )
            critic = controller.critics[region_id]
            critic.version = 1
            with patch.object(
                critic,
                "evaluate_trajectory_q_variable",
                side_effect=RuntimeError("API unavailable"),
            ):
                updated = controller.reestimate_stale_memories(
                    region_ids=[region_id],
                    recent_limit=0,
                    phase="test_failed_reevaluation",
                )

            self.assertEqual(updated, 0)
            preserved = service._store.get(memory_id)
            self.assertEqual(preserved["memory"], old_q)
            self.assertEqual(preserved["metadata"]["full_content"], old_q)
            self.assertEqual(preserved["metadata"]["vpi_critic_version"], 0)
            self.assertEqual(controller._last_reevaluation_stats["attempted"], 1)
            self.assertEqual(controller._last_reevaluation_stats["failed"], 1)
            self.assertEqual(
                controller._last_reevaluation_stats["failed_memory_ids"],
                [memory_id],
            )

    def test_latest_per_query_revalues_only_live_trajectory_q_memory(self):
        config = SimpleNamespace(
            n_regions=1,
            kmeans_iterations=5,
            textgrad_max_tokens=1024,
            disable_thinking=False,
            gradient_memory=1,
            initial_dimensions="Judge complete trajectory outcomes.",
            value_mode="textual_dynamic",
            textual_value_granularity="trajectory",
            textual_gradient_mode="structured",
            textual_critic_update_mode="direct_td_batch",
            max_workers=2,
            reeval_recent_limit=0,
        )
        query = "configure a service for alice"
        old_q = self._valid_q_text("UNCERTAIN", "Verification was incomplete.")
        new_q = self._valid_q_text("FAILURE", "The target user could not use it.")

        with tempfile.TemporaryDirectory() as tmp_dir:
            service = FakeMemoryService(latest_memory_per_query=True)
            controller = VPIController(
                memory_service=service,
                llm_provider=FakeLLM(),
                embedding_provider=FakeEmbedder(),
                routing_queries=[query],
                config=config,
                state_dir=tmp_dir,
            )
            region_id = next(iter(controller.critics))

            def write(epoch):
                signal = TextualValueSignal(
                    task_id="task-1",
                    task=query,
                    state=query,
                    action="complete trajectory",
                    trajectory=f"attempt from epoch {epoch}",
                    terminal_reward=0.0,
                    textual_value=old_q,
                    value_node=Variable(
                        old_q,
                        requires_grad=False,
                        role_description="trajectory Q_TEXT",
                    ),
                )
                return controller._write_textual_trajectory_memory(
                    trajectory={
                        "sample_index": "task-1",
                        "task_description": query,
                        "success": False,
                    },
                    signal=signal,
                    region_id=region_id,
                    epoch=epoch,
                )

            old_id = write(1)
            live_id = write(2)
            self.assertEqual(len(service._store.get_all()), 2)
            self.assertEqual(service.dict_memory[query], [live_id])

            critic = controller.critics[region_id]
            critic.version = 1
            with patch.object(
                critic,
                "evaluate_trajectory_q_variable",
                return_value=Variable(
                    new_q,
                    requires_grad=False,
                    role_description="updated trajectory Q_TEXT",
                ),
            ) as evaluate_mock:
                updated = controller.reestimate_stale_memories(
                    region_ids=[region_id],
                    recent_limit=0,
                    phase="test_latest_live_only",
                )

            self.assertEqual(updated, 1)
            evaluate_mock.assert_called_once()
            self.assertEqual(
                service._store.get(old_id)["metadata"]["vpi_critic_version"],
                0,
            )
            self.assertEqual(
                service._store.get(live_id)["metadata"]["vpi_critic_version"],
                1,
            )

    def test_epoch_end_flush_reevaluates_all_updated_regions_once(self):
        config = SimpleNamespace(
            n_regions=1,
            kmeans_iterations=5,
            textgrad_max_tokens=1024,
            disable_thinking=False,
            gradient_memory=1,
            initial_dimensions="Judge complete trajectory outcomes.",
            value_mode="textual_dynamic",
            textual_value_granularity="trajectory",
            textual_gradient_mode="structured",
            textual_critic_update_mode="direct_td_batch",
            textual_update_trigger="region_memory_count",
            textual_memories_per_update=4,
            textual_flush_partial_at_epoch_end=False,
            textual_force_region_update_at_epoch_end=False,
            textual_reeval_at_epoch_end=True,
            max_workers=1,
            reeval_enabled=False,
            reeval_every_updates=1,
        )
        with tempfile.TemporaryDirectory() as tmp_dir:
            controller = VPIController(
                memory_service=FakeMemoryService(),
                llm_provider=FakeLLM(),
                embedding_provider=FakeEmbedder(),
                routing_queries=["configure a service"],
                config=config,
                state_dir=tmp_dir,
            )
            region_id = next(iter(controller.critics))
            controller.textual_regions_updated_this_epoch.add(region_id)

            def fake_reevaluate(**kwargs):
                controller._last_reevaluation_stats = {
                    "attempted": 3,
                    "succeeded": 2,
                    "failed": 1,
                    "failed_memory_ids": ["memory-failed"],
                }
                return 2

            with patch.object(
                controller,
                "reestimate_stale_memories",
                side_effect=fake_reevaluate,
            ) as reeval_mock:
                stats = controller.flush_pending_textual_memory_critics(epoch=1)

            reeval_mock.assert_called_once_with(
                region_ids=[region_id],
                recent_limit=0,
                phase="epoch_end_trajectory_q_reevaluation",
            )
            self.assertEqual(stats["textual_epoch_memories_reevaluated"], 2)
            self.assertEqual(stats["textual_epoch_reevaluation_attempted"], 3)
            self.assertEqual(stats["textual_epoch_reevaluation_failed"], 1)
            self.assertEqual(
                stats["textual_epoch_reevaluation_failed_memory_ids"],
                ["memory-failed"],
            )

    def test_trajectory_q_schema_only_limits_summary_sentence_count(self):
        valid = """Q_TEXT:
TRAJECTORY_SUMMARY:
The actor configured the target. The final observation showed the new state.
OUTCOME:
SUCCESS
EVIDENCE:
- Evidence may be arbitrarily detailed.
CAUSE:
The causal explanation has no sentence-count restriction. It may continue.
GUIDANCE:
Use the verified pattern. Add further detail when needed. Keep going if useful.
APPLICABILITY:
USE_WHEN: Similar stateful tasks.
AVOID_WHEN: Different task semantics."""
        validate_trajectory_q_text(valid)

        invalid = valid.replace(
            "The actor configured the target. The final observation showed the new state.",
            "The actor configured the target. The state changed. Verification passed.",
        )
        with self.assertRaisesRegex(ValueError, "no more than two sentences"):
            validate_trajectory_q_text(invalid)

        invalid_chinese = valid.replace(
            "The actor configured the target. The final observation showed the new state.",
            "执行了配置。状态发生变化。验证已经通过。",
        )
        with self.assertRaisesRegex(ValueError, "no more than two sentences"):
            validate_trajectory_q_text(invalid_chinese)
        normalized = cap_trajectory_summary(invalid_chinese)
        validate_trajectory_q_text(normalized)
        self.assertIn("执行了配置。状态发生变化。", normalized)
        self.assertNotIn("验证已经通过。", normalized)
        self.assertIn(
            "GUIDANCE:\nUse the verified pattern. Add further detail when needed. Keep going if useful.",
            normalized,
        )

        invalid_empty_guidance = valid.replace(
            "GUIDANCE:\nUse the verified pattern. Add further detail when needed. Keep going if useful.",
            "GUIDANCE:\n",
        )
        with self.assertRaisesRegex(ValueError, "GUIDANCE must be non-empty"):
            validate_trajectory_q_text(invalid_empty_guidance)

    def test_batch_updates_textgrad_criterion_and_memory_values(self):
        config = SimpleNamespace(
            n_regions=2,
            kmeans_iterations=10,
            textgrad_max_tokens=1024,
            disable_thinking=False,
            disable_actor_thinking=False,
            gradient_memory=1,
            initial_dimensions="Judge scientific correctness and evidence.",
            write_threshold=0.1,
            memory_candidate_mode="reflection",
            max_workers=2,
            critic_update_every_batches=1,
            reeval_every_updates=1,
            max_signals_per_update=8,
            td_threshold=0.1,
        )
        trajectories = [
            {
                "sample_index": "a",
                "task_description": "physics question",
                "trajectory": "reasoning A",
                "retrieved_mems": {},
                "success": True,
                "domain": "physics",
            },
            {
                "sample_index": "b",
                "task_description": "chemistry question",
                "trajectory": "reasoning B",
                "retrieved_mems": {},
                "success": False,
                "domain": "chemistry",
            },
        ]

        with tempfile.TemporaryDirectory() as tmp_dir:
            service = FakeMemoryService()
            controller = VPIController(
                memory_service=service,
                llm_provider=FakeLLM(),
                embedding_provider=FakeEmbedder(),
                routing_queries=[item["task_description"] for item in trajectories],
                config=config,
                state_dir=Path(tmp_dir),
            )
            result_vis, stats = controller.process_batch(trajectories, epoch=1)

            self.assertEqual(len(result_vis), 2)
            self.assertEqual(stats["written"], 2)
            self.assertEqual(len(service._store.get_all()), 2)
            self.assertGreaterEqual(sum(critic.version for critic in controller.critics.values()), 1)
            self.assertTrue(all(
                payload["metadata"]["q_value"] == 0.8
                for payload in service._store.get_all()
            ))
            self.assertTrue(all(
                payload["metadata"]["source_algorithm"] == "vpi"
                for payload in service._store.get_all()
            ))
            self.assertTrue(all(
                payload["metadata"]["full_content"].startswith("approach:")
                for payload in service._store.get_all()
            ))
            self.assertGreaterEqual(stats["critic_update_events"], 1)
            self.assertEqual(
                stats["critic_update_events"],
                sum(stats["critic_update_events_by_region"].values()),
            )
            snapshot = controller.save_snapshot(1)
            self.assertTrue(snapshot.exists())
            restored = VPIController(
                memory_service=FakeMemoryService(),
                llm_provider=FakeLLM(),
                embedding_provider=FakeEmbedder(),
                routing_queries=[item["task_description"] for item in trajectories],
                config=config,
                state_dir=Path(tmp_dir) / "restored",
                resume_path=snapshot,
            )
            self.assertEqual(
                {region_id: critic.version for region_id, critic in restored.critics.items()},
                {region_id: critic.version for region_id, critic in controller.critics.items()},
            )
            self.assertEqual(
                restored.critic_update_events,
                controller.critic_update_events,
            )

    def test_epoch_end_flush_updates_partial_region_memory_batch(self):
        config = SimpleNamespace(
            n_regions=1,
            kmeans_iterations=10,
            textgrad_max_tokens=1024,
            disable_thinking=False,
            gradient_memory=1,
            initial_dimensions="Judge OS command correctness.",
            max_workers=2,
            textual_update_trigger="region_memory_count",
            textual_memories_per_update=5,
            textual_flush_partial_at_epoch_end=True,
            reeval_enabled=False,
            reeval_every_updates=1,
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            state_dir = Path(tmp_dir)
            controller = VPIController(
                memory_service=FakeMemoryService(),
                llm_provider=FakeLLM(),
                embedding_provider=FakeEmbedder(),
                routing_queries=["create an OS file"],
                config=config,
                state_dir=state_dir,
            )
            region_id = next(iter(controller.critics))
            for index in range(3):
                signal = TextualValueSignal(
                    task_id=f"task-{index}",
                    task="create an OS file",
                    state="file missing",
                    action="touch /tmp/example",
                    trajectory="touch then verify",
                    terminal_reward=1.0,
                    textual_value="likely success",
                    value_node=Variable(
                        "likely success",
                        requires_grad=False,
                        role_description="current textual value",
                    ),
                )
                controller.textual_memory_signal_buffers[region_id].append(
                    (f"memory-{index}", signal)
                )

            critic = controller.critics[region_id]
            td_error = Variable(
                "terminal outcome supports the action",
                requires_grad=False,
                role_description="textual TD error",
            )
            with patch.object(
                critic, "textual_td_error", return_value=td_error
            ) as td_mock, patch.object(
                critic, "update_textual", return_value=True
            ) as update_mock:
                stats = controller.flush_pending_textual_memory_critics(epoch=1)

            self.assertTrue(stats["textual_partial_flush"])
            self.assertEqual(stats["updated_regions"], 1)
            self.assertEqual(stats["textual_memory_batches_this_batch"], 1)
            self.assertEqual(stats["textual_pending_memories"], 0)
            self.assertEqual(
                stats["critic_update_events_by_mechanism"],
                {"textual_region_memory_partial_flush": 1},
            )
            self.assertEqual(td_mock.call_count, 3)
            self.assertEqual(update_mock.call_count, 1)
            for call in td_mock.call_args_list:
                context = call.kwargs["audit_context"]
                self.assertEqual(context["memory_batch_size"], 3)
                self.assertTrue(context["partial_memory_batch"])

            telemetry = json.loads(
                (state_dir / "critic_telemetry.json").read_text(encoding="utf-8")
            )
            self.assertTrue(telemetry["latest_batch"]["textual_partial_flush"])


if __name__ == "__main__":
    unittest.main()
