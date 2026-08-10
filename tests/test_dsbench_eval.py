from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from memq.dsbench_eval.agent import judge_answer, run_data_analysis_agent
from memq.dsbench_eval.dataset import DSBenchTask
from memq.dsbench_eval.docker_executor import ExecutionResult
from memq.run.dsbench_runner import DSBenchRunner
from memq.run.selfrag_utils import (
    SelfRAGRetrievalPlan,
    plan_self_rag_retrieval,
    rerank_self_rag_memories,
)


class _FakeLLM:
    def __init__(self, responses: list[str]):
        self.responses = iter(responses)
        self.calls = 0
        self.messages = []
        self.kwargs = []

    def generate(self, messages, **kwargs):
        self.calls += 1
        self.messages.append(messages)
        self.kwargs.append(kwargs)
        return next(self.responses)


class _FakeExecutor:
    def execute(self, **kwargs):
        return ExecutionResult(
            exit_code=0,
            stdout=f"step={kwargs['step']}",
            stderr="",
            timed_out=False,
            script_path=f"step_{kwargs['step']}.py",
        )


class DSBenchAgentTest(unittest.TestCase):
    def test_forces_final_answer_after_last_code_step(self):
        with tempfile.TemporaryDirectory() as tmp:
            task = DSBenchTask(
                challenge_id="00000001",
                challenge_name="example",
                year=2026,
                question_id="question1",
                question="Compute the answer.",
                answer=42,
                introduction="Use the data.",
                data_dir=Path(tmp),
                data_files=("data.xlsx",),
            )
            llm = _FakeLLM(
                [
                    "```python\nprint(1)\n```",
                    "```python\nprint(42)\n```",
                    "FINAL_ANSWER: 42",
                ]
            )
            result = run_data_analysis_agent(
                task=task,
                llm_provider=llm,
                executor=_FakeExecutor(),
                work_dir=tmp,
                max_steps=2,
            )

        self.assertEqual(result.predicted_answer, "42")
        self.assertTrue(result.terminated)
        self.assertEqual(result.steps, 3)
        self.assertEqual(llm.calls, 3)
        self.assertTrue(result.turns[-1]["finalization"])
        self.assertEqual(len(llm.messages[-1]), 2)
        self.assertIn("final-answer extractor", llm.messages[-1][0]["content"])

    def test_failed_finalizer_returns_unknown_not_code(self):
        with tempfile.TemporaryDirectory() as tmp:
            task = DSBenchTask(
                challenge_id="00000001",
                challenge_name="example",
                year=2026,
                question_id="question1",
                question="Compute the answer.",
                answer=42,
                introduction="Use the data.",
                data_dir=Path(tmp),
                data_files=("data.xlsx",),
            )
            llm = _FakeLLM(
                [
                    "```python\nprint(1)\n```",
                    "```python\nprint('more analysis')\n```",
                ]
            )
            result = run_data_analysis_agent(
                task=task,
                llm_provider=llm,
                executor=_FakeExecutor(),
                work_dir=tmp,
                max_steps=1,
            )

        self.assertEqual(result.predicted_answer, "UNKNOWN")
        self.assertFalse(result.terminated)
        self.assertTrue(result.turns[-1]["finalization_failed"])

    def test_choice_mismatch_does_not_call_llm_judge(self):
        llm = _FakeLLM([])
        success, method = judge_answer(
            predicted="A",
            reference="C",
            llm_provider=llm,
        )
        self.assertFalse(success)
        self.assertEqual(method, "choice_exact")
        self.assertEqual(llm.calls, 0)

    def test_llm_judge_uses_configured_token_limit(self):
        llm = _FakeLLM(["CORRECT"])
        success, method = judge_answer(
            predicted="approximately three quarters",
            reference="about 75 percent",
            llm_provider=llm,
            max_tokens=2048,
        )
        self.assertTrue(success)
        self.assertEqual(method, "llm")
        self.assertEqual(llm.kwargs[-1]["max_tokens"], 2048)


class _FakeMemoryService:
    def __init__(self):
        self.calls = []

    def retrieve_query(self, query, *, k, threshold):
        self.calls.append((query, k, threshold))
        selected = [
            {"memory_id": "m1", "content": "one", "score": 0.8},
            {"memory_id": "m2", "content": "two", "score": 0.7},
        ]
        return {"selected": selected}, [(query, 0.8)]


class DSBenchSelfRAGTest(unittest.TestCase):
    @staticmethod
    def _runner() -> DSBenchRunner:
        runner = DSBenchRunner.__new__(DSBenchRunner)
        runner.algorithm = "self_rag"
        runner.retrieve_k = 3
        runner.rl_config = SimpleNamespace(tau=0.5, sim_threshold=0.0)
        runner.llm_provider = object()
        runner.memory_service = _FakeMemoryService()
        runner.self_rag_planner_max_tokens = 4096
        runner.self_rag_reranker_max_tokens = 8192
        runner.self_rag_max_retries = 1
        return runner

    def test_self_rag_can_skip_retrieval(self):
        runner = self._runner()
        task = SimpleNamespace(task_description="question", sample_id="sample")
        plan = SelfRAGRetrievalPlan(False, "refined", 2, 0.7, "not needed")

        with patch(
            "memq.run.dsbench_runner.plan_self_rag_retrieval",
            return_value=plan,
        ):
            selected, queries, diagnostics = runner._retrieve(task)

        self.assertEqual(selected, [])
        self.assertEqual(queries, [])
        self.assertEqual(runner.memory_service.calls, [])
        self.assertFalse(diagnostics["self_rag_use_retrieval"])

    def test_self_rag_refines_query_and_reranks(self):
        runner = self._runner()
        task = SimpleNamespace(task_description="question", sample_id="sample")
        plan = SelfRAGRetrievalPlan(True, "refined", 2, 0.9, "use memory")
        reranked = [{"memory_id": "m2", "content": "two", "score": 0.7}]
        rerank_diagnostics = [{"memory_id": "m2", "final_score": 1.5}]

        with (
            patch(
                "memq.run.dsbench_runner.plan_self_rag_retrieval",
                return_value=plan,
            ),
            patch(
                "memq.run.dsbench_runner.rerank_self_rag_memories",
                return_value=(reranked, rerank_diagnostics),
            ),
        ):
            selected, queries, diagnostics = runner._retrieve(task)

        self.assertEqual(runner.memory_service.calls, [("refined", 2, 0.0)])
        self.assertEqual(selected, reranked)
        self.assertEqual(queries, [("refined", 0.8)])
        self.assertEqual(diagnostics["self_rag_retrieved_before_rerank"], 2)
        self.assertEqual(diagnostics["self_rag_selected_after_rerank"], 1)
        self.assertEqual(diagnostics["self_rag_rerank"], rerank_diagnostics)

    def test_planner_retries_truncated_json_then_returns_real_decision(self):
        llm = _FakeLLM(
            [
                '{"use_retrieval": true, "retrieval_score":',
                (
                    '{"use_retrieval":false,"retrieval_score":0.8,'
                    '"query":"refined query","top_k":2,'
                    '"rationale":"already known"}'
                ),
            ]
        )

        plan = plan_self_rag_retrieval(
            llm_provider=llm,
            task_description="question",
            default_k=3,
            threshold=0.5,
            max_tokens=4096,
            max_retries=1,
        )

        self.assertFalse(plan.fallback)
        self.assertEqual(plan.attempts, 2)
        self.assertFalse(plan.use_retrieval)
        self.assertEqual(plan.query, "refined query")
        self.assertEqual(
            [kwargs["max_tokens"] for kwargs in llm.kwargs],
            [4096, 8192],
        )

    def test_reranker_retries_truncation_then_uses_critique_scores(self):
        llm = _FakeLLM(
            [
                '{"scores":[',
                (
                    '{"scores":['
                    '{"memory_id":"m1","relevance":0.2,'
                    '"support":0.1,"utility":2,"reason":"weak"},'
                    '{"memory_id":"m2","relevance":0.9,'
                    '"support":0.8,"utility":5,"reason":"strong"}'
                    ']}'
                ),
            ]
        )
        memories = [
            {"memory_id": "m1", "content": "one", "score": 0.9},
            {"memory_id": "m2", "content": "two", "score": 0.1},
        ]

        selected, diagnostics = rerank_self_rag_memories(
            llm_provider=llm,
            task_description="question",
            retrieved_mems=memories,
            top_k=1,
            max_tokens=8192,
            max_retries=1,
        )

        self.assertEqual(selected[0]["memory_id"], "m2")
        self.assertTrue(all(not row["fallback"] for row in diagnostics))
        self.assertTrue(all(row["attempts"] == 2 for row in diagnostics))
        self.assertEqual(
            [kwargs["max_tokens"] for kwargs in llm.kwargs],
            [8192, 16384],
        )

    def test_transient_task_error_is_retried(self):
        runner = DSBenchRunner.__new__(DSBenchRunner)
        runner.batch_size = 1
        runner.task_max_retries = 2
        runner.task_retry_backoff = 0.0
        task = SimpleNamespace(
            sample_id="challenge/question",
            challenge_id="challenge",
            challenge_name="name",
            question_id="question",
            task_description="description",
            question="question",
            answer="answer",
        )
        success_result = {"sample_index": task.sample_id, "success": True}
        runner._sample_task = MagicMock(
            side_effect=[
                RuntimeError("Backend buffer overflow"),
                success_result,
            ]
        )

        trajectories = runner._sample_tasks([task], "eval_epoch_1")

        self.assertEqual(len(trajectories), 1)
        self.assertFalse(trajectories[0]["task_error"])
        self.assertEqual(trajectories[0]["task_error_attempts"], 2)
        self.assertEqual(runner._sample_task.call_count, 2)

    def test_exhausted_task_remains_in_denominator(self):
        runner = DSBenchRunner.__new__(DSBenchRunner)
        runner.batch_size = 1
        runner.task_max_retries = 1
        runner.task_retry_backoff = 0.0
        task = SimpleNamespace(
            sample_id="challenge/question",
            challenge_id="challenge",
            challenge_name="name",
            question_id="question",
            task_description="description",
            question="question",
            answer="answer",
        )
        runner._sample_task = MagicMock(
            side_effect=RuntimeError("inference abort")
        )

        trajectories = runner._sample_tasks([task], "eval_epoch_1")

        self.assertEqual(len(trajectories), 1)
        self.assertTrue(trajectories[0]["task_error"])
        self.assertFalse(trajectories[0]["success"])
        self.assertTrue(trajectories[0]["exclude_from_memory"])
        self.assertEqual(trajectories[0]["task_error_attempts"], 2)


if __name__ == "__main__":
    unittest.main()
