from __future__ import annotations

import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock
from unittest.mock import patch

from memq.providers.circuit_breaker import (
    CircuitBreakerState,
    LLMCircuitBreaker,
    LLMCircuitBreakerFatalError,
    build_shared_llm_circuit_breaker,
    classify_breaker_failure,
)
from memq.providers.llm import OpenAILLM
from memq.run.dsbench_runner import DSBenchRunner


class FakeHTTPError(RuntimeError):
    def __init__(self, message: str, status: int, headers=None) -> None:
        super().__init__(message)
        self.response = SimpleNamespace(status_code=status, headers=headers or {})


def make_task(index: int):
    return SimpleNamespace(
        sample_id=f"challenge/question-{index}",
        challenge_id="challenge",
        challenge_name="name",
        question_id=f"question-{index}",
        task_description="description",
        question="question",
        answer="answer",
    )


class CircuitBreakerTests(unittest.TestCase):
    def test_three_503_failures_open_without_success_reset(self):
        breaker = LLMCircuitBreaker(probe_interval=30)
        error = FakeHTTPError("unavailable", 503)
        breaker.record_failure(error)
        breaker.record_success()
        breaker.record_failure(error)
        breaker.record_success()
        breaker.record_failure(error)
        self.assertEqual(breaker.state, CircuitBreakerState.OPEN)
        self.assertEqual(breaker.snapshot()["recent_failures"], 3)

    def test_429_never_opens_breaker(self):
        breaker = LLMCircuitBreaker(failure_threshold=1)
        error = FakeHTTPError("rate limited", 429, {"Retry-After": "3"})
        for _ in range(5):
            self.assertIsNone(breaker.record_failure(error))
        self.assertEqual(breaker.state, CircuitBreakerState.CLOSED)

    def test_model_not_found_opens_at_threshold(self):
        breaker = LLMCircuitBreaker(failure_threshold=3)
        error = FakeHTTPError(
            "model_not_found: No available channel for model", 400
        )
        self.assertEqual(classify_breaker_failure(error), "model_not_found")
        for _ in range(3):
            breaker.record_failure(error)
        self.assertEqual(breaker.state, CircuitBreakerState.OPEN)

    def test_eight_waiters_allow_one_probe_at_a_time_and_two_close(self):
        breaker = LLMCircuitBreaker(
            failure_threshold=1,
            probe_interval=0,
            confirm_interval=0.02,
            probe_successes=2,
            max_pause=2,
        )
        breaker.record_failure(FakeHTTPError("unavailable", 503))

        probe_started = threading.Event()
        release_first_probe = threading.Event()
        lock = threading.Lock()
        probe_calls = 0
        active_probes = 0
        max_active_probes = 0
        business_calls = 0

        def health_probe() -> bool:
            nonlocal probe_calls, active_probes, max_active_probes
            with lock:
                probe_calls += 1
                call_number = probe_calls
                active_probes += 1
                max_active_probes = max(max_active_probes, active_probes)
            probe_started.set()
            if call_number == 1:
                release_first_probe.wait(timeout=1)
            with lock:
                active_probes -= 1
            return True

        def worker() -> None:
            nonlocal business_calls
            breaker.wait_until_available(health_probe)
            with lock:
                business_calls += 1

        threads = [threading.Thread(target=worker) for _ in range(8)]
        for thread in threads:
            thread.start()
        self.assertTrue(probe_started.wait(timeout=1))
        time.sleep(0.02)
        with lock:
            self.assertEqual(probe_calls, 1)
            self.assertEqual(business_calls, 0)
        release_first_probe.set()
        for thread in threads:
            thread.join(timeout=2)

        self.assertTrue(all(not thread.is_alive() for thread in threads))
        self.assertEqual(probe_calls, 2)
        self.assertEqual(max_active_probes, 1)
        self.assertEqual(business_calls, 8)
        self.assertEqual(breaker.state, CircuitBreakerState.CLOSED)

    def test_max_pause_raises_fatal_with_fake_clock(self):
        now = [0.0]
        breaker = LLMCircuitBreaker(
            failure_threshold=1,
            probe_interval=300,
            max_pause=3600,
            clock=lambda: now[0],
        )
        breaker.record_failure(FakeHTTPError("unavailable", 503))
        now[0] = 3600.0
        with self.assertRaises(LLMCircuitBreakerFatalError):
            breaker.wait_until_available(lambda: True)

    def test_openai_client_disables_sdk_retries(self):
        with patch("memq.providers.llm.OpenAI") as client_cls:
            OpenAILLM(api_key="test-key", base_url="https://example.invalid/v1")
        self.assertEqual(client_cls.call_args.kwargs["max_retries"], 0)

    def test_health_probe_is_raw_minimal_request(self):
        provider = OpenAILLM.__new__(OpenAILLM)
        provider.model = "test-model"
        create = MagicMock(return_value=SimpleNamespace())
        provider.client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=create))
        )
        self.assertTrue(provider._health_probe())
        kwargs = create.call_args.kwargs
        self.assertEqual(kwargs["max_tokens"], 8)
        self.assertFalse(kwargs["stream"])

    def test_retry_after_is_honored_and_429_not_counted(self):
        provider = OpenAILLM.__new__(OpenAILLM)
        provider.circuit_breaker = LLMCircuitBreaker(failure_threshold=1)
        error = FakeHTTPError("rate limited", 429, {"Retry-After": "13.4"})
        self.assertEqual(provider._retry_delay(error, 1), 13.4)
        provider.circuit_breaker.record_failure(error)
        self.assertEqual(
            provider.circuit_breaker.state, CircuitBreakerState.CLOSED
        )

    def test_shared_breaker_factory_maps_launcher_config(self):
        config = SimpleNamespace(
            enabled=False,
            failure_threshold=7,
            failure_window=11,
            probe_interval=13,
            confirm_interval=17,
            probe_successes=4,
            max_pause=19,
            retry_delays=[0.1, 0.2],
        )
        breaker = build_shared_llm_circuit_breaker(config)
        self.assertFalse(breaker.enabled)
        self.assertEqual(breaker.failure_threshold, 7)
        self.assertEqual(breaker.failure_window, 11)
        self.assertEqual(breaker.probe_interval, 13)
        self.assertEqual(breaker.confirm_interval, 17)
        self.assertEqual(breaker.probe_successes, 4)
        self.assertEqual(breaker.max_pause, 19)
        self.assertEqual(breaker.retry_delays, (0.1, 0.2))


class DSBenchCircuitBreakerTests(unittest.TestCase):
    @staticmethod
    def _runner(batch_size: int = 8) -> DSBenchRunner:
        runner = DSBenchRunner.__new__(DSBenchRunner)
        runner.batch_size = batch_size
        runner.task_max_retries = 2
        runner.task_retry_backoff = 0.0
        return runner

    def test_recovered_current_batch_keeps_all_eight_trajectories(self):
        runner = self._runner()
        tasks = [make_task(index) for index in range(8)]
        attempts: dict[str, int] = {}
        lock = threading.Lock()

        def sample(task, phase):
            del phase
            with lock:
                count = attempts.get(task.sample_id, 0) + 1
                attempts[task.sample_id] = count
            if count == 1:
                raise RuntimeError("inference abort")
            return {"sample_index": task.sample_id, "success": True}

        runner._sample_task = sample
        trajectories = runner._sample_tasks(tasks, "train_epoch_1")

        self.assertEqual(len(trajectories), 8)
        self.assertEqual({row["sample_index"] for row in trajectories}, {
            task.sample_id for task in tasks
        })
        self.assertTrue(all(not row["task_error"] for row in trajectories))
        self.assertTrue(all(row["task_error_attempts"] == 2 for row in trajectories))

    def test_fatal_is_propagated_instead_of_becoming_denominator_placeholder(self):
        runner = self._runner(batch_size=1)
        task = make_task(0)
        runner._sample_task = MagicMock(
            side_effect=LLMCircuitBreakerFatalError(3600, 3600)
        )
        with self.assertRaises(LLMCircuitBreakerFatalError):
            runner._sample_tasks([task], "train_epoch_1")


if __name__ == "__main__":
    unittest.main()
