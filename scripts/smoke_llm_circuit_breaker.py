"""Deterministic concurrent fault-injection smoke for the LLM breaker."""

from __future__ import annotations

import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from memq.providers.circuit_breaker import LLMCircuitBreaker
from memq.providers.llm import OpenAILLM


class ServiceUnavailable(RuntimeError):
    def __init__(self) -> None:
        super().__init__("503 model_not_found: No available channel")
        self.response = SimpleNamespace(status_code=503, headers={})


class RecoveringCompletions:
    def __init__(self, outage_seconds: float) -> None:
        self.started_at = time.monotonic()
        self.outage_seconds = outage_seconds
        self.lock = threading.Lock()
        self.real_200 = 0
        self.real_503 = 0
        self.probe_200 = 0
        self.probe_503 = 0
        self.probe_active = 0
        self.max_probe_active = 0

    def create(self, **kwargs):
        is_probe = kwargs.get("max_tokens") == 8 and kwargs.get("stream") is False
        with self.lock:
            if is_probe:
                self.probe_active += 1
                self.max_probe_active = max(
                    self.max_probe_active, self.probe_active
                )
        try:
            unavailable = time.monotonic() - self.started_at < self.outage_seconds
            if unavailable:
                with self.lock:
                    if is_probe:
                        self.probe_503 += 1
                    else:
                        self.real_503 += 1
                raise ServiceUnavailable()
            with self.lock:
                if is_probe:
                    self.probe_200 += 1
                else:
                    self.real_200 += 1
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(content="OK"),
                        finish_reason="stop",
                    )
                ],
                usage=None,
                model="fault-injection-model",
            )
        finally:
            if is_probe:
                with self.lock:
                    self.probe_active -= 1


def main() -> None:
    completions = RecoveringCompletions(outage_seconds=0.12)
    breaker = LLMCircuitBreaker(
        failure_threshold=3,
        failure_window=0.5,
        probe_interval=0.04,
        confirm_interval=0.02,
        probe_successes=2,
        max_pause=2.0,
        retry_delays=(0.01, 0.02, 0.03, 0.04),
    )
    provider = OpenAILLM.__new__(OpenAILLM)
    provider.model = "fault-injection-model"
    provider.base_url = "fake://service"
    provider.default_temperature = 0.0
    provider.default_max_tokens = 32
    provider.stream = False
    provider.circuit_breaker = breaker
    provider.client = SimpleNamespace(
        chat=SimpleNamespace(completions=completions)
    )
    provider._token_log_lock = threading.Lock()
    provider._token_log_path = None
    provider.total_prompt_tokens = 0
    provider.total_completion_tokens = 0

    started_at = time.monotonic()
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(
            pool.map(
                lambda index: provider.generate(
                    [{"role": "user", "content": f"task-{index}"}]
                ),
                range(8),
            )
        )
    elapsed = time.monotonic() - started_at
    report = {
        "elapsed_seconds": round(elapsed, 3),
        "trajectory_count": len(results),
        "trajectory_complete": len(results) == 8 and all(results),
        "real_http_200": completions.real_200,
        "real_http_503": completions.real_503,
        "probe_http_200": completions.probe_200,
        "probe_http_503": completions.probe_503,
        "max_concurrent_probes": completions.max_probe_active,
        "breaker": breaker.snapshot(),
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    if not report["trajectory_complete"]:
        raise SystemExit("fault-injection smoke lost trajectories")
    if completions.max_probe_active != 1:
        raise SystemExit("more than one health probe ran concurrently")


if __name__ == "__main__":
    main()
