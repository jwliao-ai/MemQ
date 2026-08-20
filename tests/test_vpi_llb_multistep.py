from __future__ import annotations

import hashlib
import json
import re
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from memq.service.memory_store import MemoryStore
from memq.vpi import VPIController
from memq.vpi.critic import (
    trajectory_gradient_requires_update,
    validate_trajectory_gradient,
)


TRAJECTORY_CRITERION = """TRAJECTORY_VALUE_CRITERION:

GOAL_COMPLETION:
Judge whether the complete requested state is achieved.

EVIDENCE_SUFFICIENCY:
Require trajectory observations that support the judgment.

SUCCESS_CAUSES:
Identify causal evidence of completion.

FAILURE_CAUSES:
Identify missing requirements and failed operations.

CRITICAL_ASSUMPTIONS:
Expose assumptions not established by the trajectory.

VERIFICATION_REQUIREMENTS:
Require verification appropriate to the task.

EFFICIENCY_AND_RISK:
Notice redundant, destructive, or irreversible actions.

CREDIT_ASSIGNMENT:
Identify the decisive trajectory action or omission."""


Q_TEXT_PACKET = """Q_TEXT:

TRAJECTORY_SUMMARY:
The trajectory creates the requested file and checks its final state.

OUTCOME:
SUCCESS

EVIDENCE:
- The creation command completed and the file check passed.

CAUSE:
The trajectory implements and verifies the requested final state.

GUIDANCE:
Reuse the configure-then-verify pattern for similar tasks.

APPLICABILITY:
USE_WHEN: A task requires an observable filesystem state change.
AVOID_WHEN: The task has different identity or ownership requirements."""


class FakeLLM:
    model = "fake-vpi-llb"

    def __init__(self):
        self.system_prompts = []
        self.user_prompts = []
        self.generate_kwargs = []

    def generate(self, messages, **kwargs):
        system = str(messages[0]["content"])
        user = str(messages[-1]["content"])
        self.system_prompts.append(system)
        self.user_prompts.append(user)
        self.generate_kwargs.append(dict(kwargs))
        if "selects the most relevant memories" in system:
            return "[1]"
        if "textual trajectory action-value critic" in system:
            return Q_TEXT_PACKET
        if "textual TD error of a trajectory-value critic" in system:
            return json.dumps({
                "reward_prediction": "success",
                "observed_reward": "success",
                "correction": "none",
                "reward_alignment": "correct",
                "correct_judgments": ["The final state was verified."],
                "missed_success_causes": [],
                "missed_failure_causes": [],
                "overly_strict_rules": [],
                "incorrect_rules": [],
                "causal_explanation_errors": [],
                "criterion_feedback": ["Preserve final-state verification."],
            })
        if "structure textual gradients" in system:
            match = re.search(
                r"Raw TextGrad feedback from (\d+) complete trajectory signals",
                user,
            )
            signal_count = int(match.group(1)) if match else 1
            should_update = signal_count >= 2
            return json.dumps({
                "error_direction": "overestimate" if should_update else "mixed",
                "evidence": {
                    "signal_count": signal_count,
                    "update_candidate_count": signal_count if should_update else 1,
                    "consistent_update_count": signal_count if should_update else 1,
                    "calibrated_count": 0,
                    "summary": "Multiple signals support direct final-state verification."
                    if should_update else "Only one signal suggests an update.",
                },
                "dominant_update": {
                    "direction": "overestimate",
                    "target_rule": "VERIFICATION_REQUIREMENTS",
                    "summary": "Require direct task-appropriate verification.",
                } if should_update else None,
                "preserve": ["Require final-state verification."],
                "modify": [{
                    "target": "Verification requirements",
                    "problem": "The rule is not explicit about direct evidence.",
                    "replacement": "Require direct task-appropriate verification.",
                }] if should_update else [],
                "delete": [],
                "counterexample": "Tasks whose evaluator requires no state change.",
                "confidence": "high",
            })
        if "temporal difference error" in system:
            return "The value packet should distinguish verified completion from uncertain progress."
        if "value function in a reinforcement learning system" in system:
            return (
                "VALUE_TEXT:\n- Verified progress is useful when commands are checked.\n\n"
                "CREDIT_SIGNAL:\n- Reinforce verification before claiming completion.\n\n"
                "RETRIEVAL_GUIDANCE:\n- Use for stateful shell tasks with explicit checks.\n\n"
                "FAILURE_MODES:\n- Do not reuse paths without inspection.\n\n"
                "UPDATE_INSTRUCTION:\n- Prioritize observable verification."
            )
        if "calibrated value critic" in system:
            return json.dumps({"value": 0.25, "interpretation": "state is uncertain"})
        if "compact reusable memory" in system:
            return json.dumps({"reflection": "verify state; act minimally; verify result"})
        if "Produce a textual gradient" in system:
            return json.dumps({"gradient": "Prioritize verified environment progress."})
        if "Judge whether a cleaned experience" in system:
            return json.dumps({
                "score": 0.8,
                "correctness": 0.9,
                "transferability": 0.8,
                "applicability": 0.75,
                "risk": 0.1,
                "evidence": "The reflection requires verification.",
                "retrieval_guidance": "Use for stateful shell tasks.",
                "failure_modes": "Do not reuse paths or identities blindly.",
                "interpretation": "Useful conditional procedure.",
            })
        if "TRAJECTORY_VALUE_CRITERION" in user:
            improved = TRAJECTORY_CRITERION.replace(
                "Require verification appropriate to the task.",
                "Require direct verification appropriate to the task.",
            )
            return f"<IMPROVED_VARIABLE>{improved}</IMPROVED_VARIABLE>"
        return "<IMPROVED_VARIABLE>Judge verified progress and irreversible risk.</IMPROVED_VARIABLE>"


class IndependentScoreLLM(FakeLLM):
    def generate(self, messages, **kwargs):
        system = str(messages[0]["content"])
        user = str(messages[-1]["content"])
        if "independently score one memory" in system:
            return json.dumps({
                "score": 0.9 if '"memory_id": "b"' in user else 0.1,
                "reason": "b has the more applicable verified procedure",
            })
        return super().generate(messages, **kwargs)


class FakeEmbedder:
    def embed(self, texts):
        return [self.embed_single(text) for text in texts]

    def embed_single(self, text):
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        return [float(digest[index]) / 255.0 for index in range(8)]


class FakeMemoryService:
    def __init__(self):
        self._store = MemoryStore(vector_dim=8)
        self.dict_memory = {}
        self.query_embeddings = {}
        self._q_max = 0.0
        self.prepare_candidate_calls = 0

    def _update_q_max(self):
        self._q_max = max(
            (
                float((payload.get("metadata") or {}).get("q_value", 0.0))
                for payload in self._store.get_all()
            ),
            default=0.0,
        )

    def prepare_memory_candidates(
        self,
        task_descriptions,
        trajectories,
        successes,
        retrieved_ids_list,
        metadatas=None,
        images_list=None,
    ):
        self.prepare_candidate_calls += 1
        candidates = []
        for index, (task, trajectory, success) in enumerate(
            zip(task_descriptions, trajectories, successes)
        ):
            memory_id = f"candidate-{index}-{len(self._store.get_all())}"
            if success:
                full_content = f"Task: {task}\n\n{trajectory}"
                memory_type = "procedure"
            else:
                full_content = (
                    f"TASK REFLECTION:\nTask: {task}\n\n"
                    f"What went wrong:\nshared adjustment reflection\n\n"
                    f"Failed approach:\n{trajectory}\n"
                )
                memory_type = "adjustment"
            metadata = dict((metadatas or [{}])[index])
            metadata.update({
                "full_content": full_content,
                "type": memory_type,
                "related_memory_ids": retrieved_ids_list[index],
            })
            candidates.append({
                "op": "add",
                "mem_id": memory_id,
                "task_description": task,
                "payload": {
                    "id": memory_id,
                    "memory": task,
                    "metadata": metadata,
                },
            })
        return candidates


class VPILLBMultistepTest(unittest.TestCase):
    def test_structured_gradient_counts_gate_shared_critic_updates(self):
        one_candidate = {
            "error_direction": "overestimate",
            "evidence": {
                "signal_count": 4,
                "update_candidate_count": 1,
                "consistent_update_count": 1,
                "calibrated_count": 3,
                "summary": "One signal suggests a transferable update.",
            },
            "dominant_update": None,
            "preserve": [],
            "modify": [],
            "delete": [],
            "counterexample": "A single environment-specific failure.",
            "confidence": "low",
        }
        validate_trajectory_gradient(one_candidate, expected_signal_count=4)
        self.assertFalse(trajectory_gradient_requires_update(one_candidate))

        repeated_update = {
            **one_candidate,
            "evidence": {
                **one_candidate["evidence"],
                "update_candidate_count": 2,
                "consistent_update_count": 2,
                "calibrated_count": 2,
                "summary": "Two signals support the same verification update.",
            },
            "dominant_update": {
                "direction": "overestimate",
                "target_rule": "VERIFICATION_REQUIREMENTS",
                "summary": "Require target-user verification.",
            },
            "modify": [{
                "target": "VERIFICATION_REQUIREMENTS",
                "problem": "Target-user verification is missing.",
                "replacement": "Verify the final state as the target user.",
            }],
        }
        validate_trajectory_gradient(repeated_update, expected_signal_count=4)
        self.assertTrue(trajectory_gradient_requires_update(repeated_update))

        invalid_singleton = {
            **one_candidate,
            "modify": [{
                "target": "VERIFICATION_REQUIREMENTS",
                "problem": "Only one signal supports this.",
                "replacement": "Do not apply this shared edit.",
            }],
        }
        with self.assertRaisesRegex(ValueError, "fewer than two signals"):
            validate_trajectory_gradient(
                invalid_singleton,
                expected_signal_count=4,
            )

    def test_multistep_credit_audit_value_packet_and_retrieval_outcome(self):
        config = SimpleNamespace(
            n_regions=1,
            kmeans_iterations=5,
            textgrad_max_tokens=1024,
            disable_thinking=False,
            disable_actor_thinking=False,
            gradient_memory=1,
            initial_dimensions="Judge verified progress.",
            write_threshold=0.0,
            memory_candidate_mode="adjustment",
            memory_value_threshold=0.5,
            max_workers=2,
            critic_update_every_batches=1,
            reeval_every_updates=1,
            reeval_recent_limit=8,
            max_signals_per_update=8,
            td_threshold=0.0,
            credit_gamma=0.5,
        )
        first = {
            "sample_index": "os-1",
            "task_description": "Create and verify a file.",
            "trajectory": "assistant: touch /tmp/x\nuser: ok",
            "retrieved_mems": {},
            "success": True,
            "vpi_steps": [
                {
                    "state_text": "Need inspect filesystem.",
                    "action_text": "ls /tmp",
                    "observation_text": "empty",
                },
                {
                    "state_text": "Directory is empty.",
                    "action_text": "touch /tmp/x && test -f /tmp/x",
                    "observation_text": "exit 0",
                },
            ],
        }

        with tempfile.TemporaryDirectory() as tmp_dir:
            service = FakeMemoryService()
            llm = FakeLLM()
            controller = VPIController(
                memory_service=service,
                llm_provider=llm,
                embedding_provider=FakeEmbedder(),
                routing_queries=[first["task_description"]],
                config=config,
                state_dir=tmp_dir,
                source_benchmark="llb_os",
            )
            result_vis, stats = controller.process_batch([first], epoch=1)
            self.assertEqual(stats["value_signals"], 2)
            self.assertEqual(stats["critic_update_rounds"], 1)
            self.assertEqual(stats["critic_update_events"], 1)
            self.assertEqual(stats["critic_updates_this_batch"], 1)
            self.assertEqual(stats["critic_update_events_by_region"], {"0": 1})
            telemetry = json.loads(
                (Path(tmp_dir) / "critic_telemetry.json").read_text(encoding="utf-8")
            )
            self.assertEqual(telemetry["critic_update_events"], 1)
            self.assertEqual(telemetry["latest_batch"]["value_mode"], "numeric_dynamic")
            self.assertEqual(first["vpi_step_returns"], [0.5, 1.0])
            memory_id = result_vis[0][1]
            self.assertIsNotNone(memory_id)
            payload = next(
                item for item in service._store.get_all() if item["id"] == memory_id
            )
            packet = payload["metadata"]["vpi_value_packet"]
            self.assertEqual(
                payload["metadata"]["full_content"],
                "Task: Create and verify a file.\n\n"
                "assistant: touch /tmp/x\nuser: ok",
            )
            self.assertEqual(payload["memory"], first["task_description"])
            for key in (
                "score", "correctness", "transferability", "applicability",
                "risk", "evidence", "retrieval_guidance", "failure_modes",
                "interpretation",
            ):
                self.assertIn(key, packet)

            events = [
                json.loads(line)
                for line in (Path(tmp_dir) / "critic_prompts.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ]
            prompt_types = {event["prompt_type"] for event in events}
            self.assertTrue({
                "value_estimate", "memory_score",
                "textual_gradient", "textgrad_optimizer",
            }.issubset(prompt_types))
            self.assertNotIn("reflection", prompt_types)
            self.assertFalse(any("compact reusable memory" in p for p in llm.system_prompts))
            self.assertTrue((Path(tmp_dir) / "critic_evolution.jsonl").read_text())

            second = {
                "sample_index": "os-2",
                "task_description": "Create and verify another file.",
                "trajectory": "assistant: false",
                "retrieved_mems": {"successful": [{"memory_id": memory_id}]},
                "success": False,
                "vpi_steps": [{"state_text": "Memory retrieved."}],
            }
            controller.process_batch([second], epoch=2)
            updated = next(
                item for item in service._store.get_all() if item["id"] == memory_id
            )["metadata"]
            self.assertEqual(updated["vpi_retrieval_failure_count"], 1)
            self.assertEqual(updated["vpi_empirical_success_rate"], 0.0)
            self.assertEqual(controller._calibration_summary()["count"], 1)
            adjustment = next(
                item
                for item in service._store.get_all()
                if item["id"] != memory_id
            )
            self.assertEqual(
                adjustment["metadata"]["full_content"],
                "TASK REFLECTION:\n"
                "Task: Create and verify another file.\n\n"
                "What went wrong:\nshared adjustment reflection\n\n"
                "Failed approach:\nassistant: false\n",
            )

    def test_value_filter_rejects_candidate_without_mutating_store(self):
        config = SimpleNamespace(
            n_regions=1,
            kmeans_iterations=5,
            textgrad_max_tokens=1024,
            disable_thinking=False,
            disable_actor_thinking=False,
            gradient_memory=1,
            initial_dimensions="Judge verified progress.",
            write_threshold=0.0,
            memory_candidate_mode="adjustment",
            memory_value_threshold=0.9,
            max_workers=1,
            critic_update_every_batches=10,
            reeval_every_updates=1,
            reeval_recent_limit=8,
            max_signals_per_update=8,
            td_threshold=0.0,
            credit_gamma=1.0,
        )
        trajectory = {
            "sample_index": "os-reject",
            "task_description": "Reject this candidate.",
            "trajectory": "assistant: true",
            "retrieved_mems": {},
            "success": True,
        }
        with tempfile.TemporaryDirectory() as tmp_dir:
            service = FakeMemoryService()
            llm = FakeLLM()
            controller = VPIController(
                memory_service=service,
                llm_provider=llm,
                embedding_provider=FakeEmbedder(),
                routing_queries=[trajectory["task_description"]],
                config=config,
                state_dir=tmp_dir,
                source_benchmark="llb_os",
            )
            result_vis, stats = controller.process_batch([trajectory], epoch=1)
            self.assertIsNone(result_vis[0][1])
            self.assertEqual(stats["memory_candidates"], 1)
            self.assertEqual(stats["rejected_by_value"], 1)
            self.assertEqual(service._store.get_all(), [])

    def test_trajectory_q_mode_writes_one_reward_blind_q_text_and_reranks(self):
        config = SimpleNamespace(
            n_regions=1,
            kmeans_iterations=5,
            textgrad_max_tokens=1024,
            disable_thinking=False,
            disable_actor_thinking=False,
            gradient_memory=1,
            initial_dimensions=TRAJECTORY_CRITERION,
            memory_candidate_mode="adjustment",
            value_mode="textual_dynamic",
            textual_value_granularity="trajectory",
            textual_criterion_max_chars=6000,
            textual_rerank_k=1,
            textual_rerank_candidate_k=2,
            max_workers=2,
            critic_update_every_batches=1,
            reeval_every_updates=1,
            reeval_recent_limit=0,
            reeval_enabled=True,
            max_signals_per_update=8,
            td_threshold=0.0,
            credit_gamma=1.0,
        )
        trajectory = {
            "sample_index": "textual-1",
            "task_description": "Create and verify a file.",
            "trajectory": (
                "system: RETRIEVED_M3_SENTINEL\n"
                "assistant: touch /tmp/x\nuser: ok"
            ),
            "trajectory_for_critic": "assistant: touch /tmp/x\nuser: ok",
            "retrieved_mems": {
                "successful": [{
                    "memory_id": "hidden-memory",
                    "content": "RETRIEVED_M3_SENTINEL",
                }]
            },
            "success": True,
            "vpi_steps": [{
                "state_text": "Directory is empty.",
                "action_text": "touch /tmp/x && test -f /tmp/x",
            }],
        }
        with tempfile.TemporaryDirectory() as tmp_dir:
            service = FakeMemoryService()
            llm = FakeLLM()
            controller = VPIController(
                memory_service=service,
                llm_provider=llm,
                embedding_provider=FakeEmbedder(),
                routing_queries=[trajectory["task_description"]],
                config=config,
                state_dir=tmp_dir,
                source_benchmark="llb_os",
            )
            result_vis, stats = controller.process_batch([trajectory], epoch=1)
            self.assertEqual(stats["value_mode"], "textual_dynamic")
            self.assertEqual(stats["critic_update_events"], 0)
            self.assertEqual(
                stats["critic_update_events_by_mechanism"],
                {},
            )
            self.assertEqual(stats["written"], 1)
            payload = next(
                item for item in service._store.get_all() if item["id"] == result_vis[0][1]
            )
            metadata = payload["metadata"]
            self.assertEqual(metadata["value_format"], "trajectory_q_text")
            self.assertEqual(metadata["source_algorithm"], "vpi_trajectory_q_text")
            self.assertIn("Q_TEXT:", metadata["textual_value"])
            self.assertIn("TRAJECTORY_SUMMARY:", metadata["textual_value"])
            self.assertNotIn("vpi_value_packet", metadata)
            self.assertEqual(metadata["vpi_value_granularity"], "trajectory")
            self.assertEqual(payload["memory"], metadata["textual_value"])
            self.assertEqual(metadata["vpi_value_state"], trajectory["task_description"])
            self.assertEqual(metadata["vpi_value_action"], "complete trajectory")
            self.assertEqual(service.prepare_candidate_calls, 0)
            self.assertFalse(
                any("compact reusable memory" in prompt for prompt in llm.system_prompts)
            )

            q_prompts = [
                prompt for prompt in llm.user_prompts
                if "terminal reward and evaluator label are hidden" in prompt
            ]
            self.assertTrue(q_prompts)
            self.assertTrue(all("Terminal reward" not in prompt for prompt in q_prompts))
            self.assertTrue(all("Terminal outcome" not in prompt for prompt in q_prompts))
            self.assertTrue(all(
                "RETRIEVED_M3_SENTINEL" not in prompt for prompt in q_prompts
            ))
            self.assertIn("assistant: touch /tmp/x", q_prompts[0])

            candidates = [
                {"memory_id": "a", "content": "a", "similarity": 0.9,
                 "metadata": {"textual_value": "Q_TEXT:\nOUTCOME:\nFAILURE"}},
                {"memory_id": "b", "content": "b", "similarity": 0.8,
                 "metadata": {"textual_value": "Q_TEXT:\nOUTCOME:\nSUCCESS"}},
            ]
            selected = controller.rerank_textual_memories("choose b", candidates)
            self.assertEqual([item["memory_id"] for item in selected], ["b"])
            rerank_kwargs = llm.generate_kwargs[-1]
            self.assertEqual(rerank_kwargs["max_tokens"], 64)
            self.assertEqual(
                rerank_kwargs["extra_body"],
                {"chat_template_kwargs": {"enable_thinking": False}},
            )
            self.assertIn("Do not output reasoning", llm.system_prompts[-1])
            rerank_prompt = llm.user_prompts[-1]
            self.assertIn('"q_text": "Q_TEXT:\\nOUTCOME:\\nFAILURE"', rerank_prompt)
            self.assertIn('"historical_response": "a"', rerank_prompt)
            self.assertNotIn("content_preview", rerank_prompt)
            self.assertEqual(rerank_prompt.count("Q_TEXT:\\nOUTCOME:\\nFAILURE"), 1)

            prompt_types = {
                json.loads(line)["prompt_type"]
                for line in (Path(tmp_dir) / "critic_prompts.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            }
            self.assertTrue({
                "trajectory_q_text", "trajectory_textual_td_error",
                "textual_backprop_gradient", "trajectory_structured_gradient",
                "textual_memory_rerank",
            }.issubset(prompt_types))
            self.assertNotIn("textgrad_optimizer", prompt_types)
            q_forward_events = [
                json.loads(line)
                for line in (Path(tmp_dir) / "critic_prompts.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
                if json.loads(line)["prompt_type"] == "trajectory_q_text"
            ]
            self.assertEqual(len(q_forward_events), 1)
            self.assertNotIn("textual_gradient", prompt_types)

    def test_independent_numeric_scores_use_softmax_before_topk(self):
        config = SimpleNamespace(
            n_regions=1,
            kmeans_iterations=5,
            textgrad_max_tokens=1024,
            disable_thinking=False,
            gradient_memory=1,
            initial_dimensions="Judge verified progress.",
            textual_rerank_k=1,
            textual_rerank_mode="independent_softmax",
            textual_rerank_softmax_temperature=0.2,
            textual_rerank_score_workers=2,
            max_workers=2,
        )
        candidates = [
            {"memory_id": "a", "content": "risky shortcut", "similarity": 0.99,
             "metadata": {"textual_value": "VALUE_TEXT:\n- uncertain"}},
            {"memory_id": "b", "content": "verified procedure", "similarity": 0.80,
             "metadata": {"textual_value": "VALUE_TEXT:\n- strong"}},
        ]
        with tempfile.TemporaryDirectory() as tmp_dir:
            controller = VPIController(
                memory_service=FakeMemoryService(),
                llm_provider=IndependentScoreLLM(),
                embedding_provider=FakeEmbedder(),
                routing_queries=["choose a verified procedure"],
                config=config,
                state_dir=tmp_dir,
                source_benchmark="llb_os",
            )
            selected = controller.rerank_textual_memories(
                "choose a verified procedure",
                candidates,
            )
            self.assertEqual([item["memory_id"] for item in selected], ["b"])
            self.assertEqual(selected[0]["textual_rerank_mode"], "independent_softmax")
            self.assertGreater(selected[0]["textual_rerank_probability"], 0.5)
            prompt_types = {
                json.loads(line)["prompt_type"]
                for line in (Path(tmp_dir) / "critic_prompts.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            }
            self.assertIn("textual_memory_softmax_score", prompt_types)

    def test_textual_region_updates_after_written_memory_threshold(self):
        config = SimpleNamespace(
            n_regions=1,
            kmeans_iterations=5,
            textgrad_max_tokens=1024,
            disable_thinking=False,
            disable_actor_thinking=False,
            gradient_memory=1,
            initial_dimensions="Judge verified progress.",
            memory_candidate_mode="adjustment",
            value_mode="textual_dynamic",
            textual_rerank_k=1,
            textual_rerank_candidate_k=2,
            textual_update_trigger="region_memory_count",
            textual_memories_per_update=2,
            max_workers=4,
            critic_update_every_batches=99,
            reeval_every_updates=1,
            reeval_recent_limit=0,
            reeval_enabled=False,
            max_signals_per_update=8,
            td_threshold=0.0,
            credit_gamma=1.0,
        )

        def trajectory(sample_id):
            return {
                "sample_index": sample_id,
                "task_description": f"Create and verify file {sample_id}.",
                "trajectory": f"assistant: touch /tmp/{sample_id}",
                "retrieved_mems": {},
                "success": True,
                "vpi_steps": [
                    {
                        "state_text": "Inspect the target directory.",
                        "action_text": "ls /tmp",
                    },
                    {
                        "state_text": "Create and verify the target.",
                        "action_text": f"touch /tmp/{sample_id}",
                    },
                ],
            }

        first = trajectory("first")
        second = trajectory("second")
        with tempfile.TemporaryDirectory() as tmp_dir:
            controller = VPIController(
                memory_service=FakeMemoryService(),
                llm_provider=FakeLLM(),
                embedding_provider=FakeEmbedder(),
                routing_queries=[
                    first["task_description"],
                    second["task_description"],
                ],
                config=config,
                state_dir=tmp_dir,
                source_benchmark="llb_os",
            )

            _, first_stats = controller.process_batch([first], epoch=1)
            self.assertEqual(first_stats["written"], 1)
            self.assertEqual(first_stats["critic_update_events"], 0)
            self.assertEqual(first_stats["textual_pending_memories"], 1)
            self.assertEqual(first_stats["textual_memory_batches_processed"], 0)

            _, second_stats = controller.process_batch([second], epoch=1)
            self.assertEqual(second_stats["written"], 1)
            self.assertEqual(second_stats["critic_update_events"], 1)
            self.assertEqual(second_stats["updated_regions"], 1)
            self.assertEqual(second_stats["textual_pending_memories"], 0)
            self.assertEqual(second_stats["textual_memory_batches_this_batch"], 1)
            self.assertEqual(second_stats["textual_memory_batches_processed"], 1)
            self.assertEqual(
                second_stats["critic_update_events_by_mechanism"],
                {"textual_region_memory_batch": 1},
            )

            events = [
                json.loads(line)
                for line in (Path(tmp_dir) / "critic_prompts.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ]
            backward = [
                event
                for event in events
                if event["prompt_type"] == "textual_backprop_gradient"
            ]
            self.assertTrue(backward)
            self.assertEqual(backward[-1]["context"]["signal_count"], 2)
            self.assertEqual(
                backward[-1]["context"]["textual_update_trigger"],
                "region_memory_count",
            )

    def test_epoch_end_force_without_trajectory_q_reevaluation(self):
        config = SimpleNamespace(
            n_regions=1,
            kmeans_iterations=5,
            textgrad_max_tokens=1024,
            disable_thinking=False,
            gradient_memory=1,
            initial_dimensions=TRAJECTORY_CRITERION,
            memory_candidate_mode="adjustment",
            value_mode="textual_dynamic",
            textual_value_granularity="trajectory",
            textual_criterion_max_chars=6000,
            textual_update_trigger="region_memory_count",
            textual_memories_per_update=6,
            textual_flush_partial_at_epoch_end=False,
            textual_force_region_update_at_epoch_end=True,
            textual_reeval_at_epoch_end=False,
            max_workers=4,
            critic_update_every_batches=99,
            reeval_enabled=False,
        )
        trajectory = {
            "sample_index": "force-1",
            "task_description": "Create and verify one file.",
            "trajectory": "assistant: touch /tmp/force-1\nuser: verified",
            "retrieved_mems": {},
            "success": True,
            "vpi_steps": [{
                "state_text": "Inspect target.",
                "action_text": "touch /tmp/force-1",
            }],
        }
        with tempfile.TemporaryDirectory() as tmp_dir:
            service = FakeMemoryService()
            llm = FakeLLM()
            controller = VPIController(
                memory_service=service,
                llm_provider=llm,
                embedding_provider=FakeEmbedder(),
                routing_queries=[trajectory["task_description"]],
                config=config,
                state_dir=tmp_dir,
                source_benchmark="llb_os",
            )
            controller.process_batch([trajectory], epoch=1)
            flush_stats = controller.flush_pending_textual_memory_critics(epoch=1)
            self.assertEqual(flush_stats["textual_forced_updates"], 0)
            self.assertEqual(flush_stats["textual_forced_failed_regions"], [0])
            self.assertEqual(flush_stats["textual_epoch_updated_regions"], [])
            self.assertEqual(flush_stats["textual_epoch_memories_reevaluated"], 0)
            q_prompts = [
                prompt for prompt in llm.user_prompts
                if "terminal reward and evaluator label are hidden" in prompt
            ]
            self.assertTrue(q_prompts)
            q_forward_events = [
                json.loads(line)
                for line in (Path(tmp_dir) / "critic_prompts.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
                if json.loads(line)["prompt_type"] == "trajectory_q_text"
            ]
            self.assertEqual(len(q_forward_events), 1)
            memory = service._store.get_all()[0]
            self.assertEqual(
                memory["metadata"]["vpi_critic_version"],
                controller.critics[0].version,
            )


if __name__ == "__main__":
    unittest.main()
