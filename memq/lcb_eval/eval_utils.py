# memrl/lcb_eval/eval_utils.py
"""LiveCodeBench code evaluation via subprocess isolation.

Uses LCB's own ``check_correctness`` from the vendored 3rdparty repo.
Each evaluation runs in a separate process so that ``signal.alarm``
(used internally by LCB's testing_util) works correctly even when the
caller is running inside a ThreadPoolExecutor.
"""

import json
import logging
import multiprocessing
import os
import sys
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

# Path to vendored LiveCodeBench
_LCB_ROOT = os.path.join(
    os.path.dirname(__file__), os.pardir, os.pardir, "3rdparty", "LiveCodeBench"
)
_LCB_ROOT = os.path.abspath(_LCB_ROOT)


def _ensure_lcb_on_path() -> None:
    """Add vendored LiveCodeBench to sys.path if not already present."""
    if _LCB_ROOT not in sys.path:
        sys.path.insert(0, _LCB_ROOT)


def _run_evaluation(
    sample: Dict[str, Any],
    code: str,
    timeout: int,
    result_list: Any,
) -> None:
    """Worker function executed in a child process."""
    _ensure_lcb_on_path()
    try:
        sys.set_int_max_str_digits(50000)
    except AttributeError:
        pass

    try:
        from lcb_runner.evaluation.testing_util import run_test  # type: ignore

        results, metadata = run_test(sample, test=code, debug=False, timeout=timeout)
        result_list.append({"results": results, "metadata": metadata})
    except Exception as e:
        result_list.append({"results": None, "metadata": {"error": str(e)}})


def evaluate_code(
    problem: Dict[str, Any],
    code: str,
    timeout: int = 6,
    global_timeout_factor: int = 3,
) -> Dict[str, Any]:
    """Evaluate generated code against test cases.

    Args:
        problem: Problem dict from ``load_lcb_problems``.
        code: Generated Python code (already extracted from LLM output).
        timeout: Per-test-case timeout in seconds.
        global_timeout_factor: Multiplier for global process timeout.

    Returns:
        Dict with keys: passed (bool), num_passed (int), num_total (int),
        error (Optional[str]), details (list).
    """
    if not code.strip():
        n_tests = problem.get("num_tests", 0)
        return {
            "passed": False,
            "num_passed": 0,
            "num_total": n_tests,
            "error": "empty_code",
            "details": [],
        }

    # Build the sample dict in the format expected by LCB's run_test
    input_output = {
        "inputs": problem["all_test_inputs"],
        "outputs": problem["all_test_outputs"],
        "fn_name": problem.get("fn_name"),
    }
    sample = {"input_output": json.dumps(input_output)}
    n_tests = len(problem["all_test_inputs"])

    # Run in subprocess for signal.alarm safety
    manager = multiprocessing.Manager()
    result_list = manager.list()

    proc = multiprocessing.Process(
        target=_run_evaluation,
        args=(sample, code, timeout, result_list),
    )
    # Global timeout: per-test * num_tests * factor + buffer
    global_timeout = (timeout + 1) * n_tests * global_timeout_factor + 10
    proc.start()
    proc.join(timeout=global_timeout)

    if proc.is_alive():
        proc.kill()
        proc.join(timeout=5)
        return {
            "passed": False,
            "num_passed": 0,
            "num_total": n_tests,
            "error": "global_timeout",
            "details": [],
        }

    if not result_list:
        return {
            "passed": False,
            "num_passed": 0,
            "num_total": n_tests,
            "error": "no_result",
            "details": [],
        }

    eval_result = result_list[0]
    results = eval_result.get("results")
    metadata = eval_result.get("metadata", {})

    if results is None:
        return {
            "passed": False,
            "num_passed": 0,
            "num_total": n_tests,
            "error": metadata.get("error", "evaluation_failed"),
            "details": [],
        }

    # Count passed tests: True / 1 means passed
    num_passed = sum(1 for r in results if r is True or r == 1)
    all_passed = num_passed == n_tests and n_tests > 0

    return {
        "passed": all_passed,
        "num_passed": num_passed,
        "num_total": n_tests,
        "error": metadata.get("error_message") if not all_passed else None,
        "details": [
            {"test_idx": i, "result": r} for i, r in enumerate(results)
        ],
    }
