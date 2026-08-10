from __future__ import annotations

import ast
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
LAUNCHERS = (
    "run/run_bfcl.py",
    "run/run_dsbench.py",
    "run/run_erqa.py",
    "run/run_gpqa.py",
    "run/run_lcb.py",
    "run/run_llb.py",
    "run/run_mmmu.py",
)


def openai_llm_calls(relative_path: str) -> list[ast.Call]:
    tree = ast.parse((PROJECT_ROOT / relative_path).read_text(encoding="utf-8"))
    return [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "OpenAILLM"
    ]


class LauncherCircuitBreakerTests(unittest.TestCase):
    def test_every_launcher_injects_a_circuit_breaker(self):
        for relative_path in LAUNCHERS:
            with self.subTest(launcher=relative_path):
                calls = openai_llm_calls(relative_path)
                self.assertTrue(calls, "launcher has no OpenAILLM construction")
                for call in calls:
                    keywords = {keyword.arg for keyword in call.keywords}
                    self.assertIn("circuit_breaker", keywords)

    def test_multi_provider_launchers_reuse_one_variable(self):
        for relative_path in ("run/run_dsbench.py",):
            with self.subTest(launcher=relative_path):
                values = []
                for call in openai_llm_calls(relative_path):
                    keyword = next(
                        item
                        for item in call.keywords
                        if item.arg == "circuit_breaker"
                    )
                    self.assertIsInstance(keyword.value, ast.Name)
                    values.append(keyword.value.id)
                self.assertEqual(set(values), {"circuit_breaker"})

    def test_bfcl_official_handler_uses_the_shared_gate(self):
        runner_tree = ast.parse(
            (PROJECT_ROOT / "memq/run/bfcl_rl_runner.py").read_text(
                encoding="utf-8"
            )
        )
        handler_calls = [
            node
            for node in ast.walk(runner_tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "_get_handler"
        ]
        self.assertEqual(len(handler_calls), 1)
        self.assertIn(
            "circuit_breaker",
            {keyword.arg for keyword in handler_calls[0].keywords},
        )

        executor_tree = ast.parse(
            (PROJECT_ROOT / "memq/bfcl_eval/executor.py").read_text(
                encoding="utf-8"
            )
        )
        called_methods = {
            node.func.attr
            for node in ast.walk(executor_tree)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
        }
        self.assertIn("wait_until_available", called_methods)
        self.assertIn("record_failure", called_methods)


if __name__ == "__main__":
    unittest.main()
