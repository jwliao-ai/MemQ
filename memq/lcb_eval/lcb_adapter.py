# memrl/lcb_eval/lcb_adapter.py
"""LiveCodeBench adapter: problem loading, prompt formatting, code extraction."""

import base64
import json
import logging
import pickle
import re
import zlib
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

LCB_SYSTEM_PROMPT = (
    "You are an expert Python programmer. You will be given a question "
    "(problem specification) and will generate a correct Python program "
    "that matches the specification and passes all tests."
)

LCB_MEMORY_SYSTEM_PROMPT = (
    "You are an expert Python programmer. You will be given a question "
    "(problem specification) and will generate a correct Python program "
    "that matches the specification and passes all tests.\n"
    "If reference memories are provided, they show solution approaches from "
    "past similar coding problems. Use them to learn patterns and avoid past "
    "mistakes, but always reason about the current problem independently."
)

FORMATTING_WITH_STARTER = (
    "You will use the following starter code to write the solution to the "
    "problem and enclose your code within delimiters."
)

FORMATTING_WITHOUT_STARTER = (
    "Read the inputs from stdin solve the problem and write the answer to "
    "stdout (do not directly test on the sample inputs). Enclose your code "
    "within delimiters as follows. Ensure that when the python program runs, "
    "it reads the inputs, runs the algorithm and writes output to STDOUT."
)

# ---------------------------------------------------------------------------
# Problem loading
# ---------------------------------------------------------------------------


def _decode_test_cases(raw: str) -> List[Dict[str, str]]:
    """Decode test cases from JSON string or base64+gzip+pickle."""
    try:
        return json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        pass
    # Fallback: base64 → zlib → pickle → JSON
    try:
        decoded = pickle.loads(zlib.decompress(base64.b64decode(raw.encode("utf-8"))))
        return json.loads(decoded)
    except Exception as e:
        logger.warning(f"Failed to decode test cases: {e}")
        return []


def load_lcb_problems(jsonl_path: str) -> List[Dict[str, Any]]:
    """Load LiveCodeBench problems from a JSONL file.

    Returns a list of dicts with parsed test cases and metadata.
    """
    problems: List[Dict[str, Any]] = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                raw = json.loads(line)
            except json.JSONDecodeError as e:
                logger.warning(f"Skipping line {line_num}: {e}")
                continue

            public_tc = _decode_test_cases(raw.get("public_test_cases", "[]"))
            private_tc = _decode_test_cases(raw.get("private_test_cases", "[]"))
            metadata = json.loads(raw.get("metadata", "{}")) if isinstance(
                raw.get("metadata"), str
            ) else raw.get("metadata", {})

            problem: Dict[str, Any] = {
                "question_id": str(raw["question_id"]),
                "question_title": raw.get("question_title", ""),
                "question_content": raw.get("question_content", ""),
                "platform": raw.get("platform", ""),
                "contest_id": raw.get("contest_id", ""),
                "contest_date": raw.get("contest_date", ""),
                "starter_code": raw.get("starter_code", ""),
                "difficulty": raw.get("difficulty", ""),
                "public_test_cases": public_tc,
                "private_test_cases": private_tc,
                "metadata": metadata,
                # Pre-compute evaluation fields
                "fn_name": metadata.get("func_name", None),
                "all_test_inputs": [t["input"] for t in public_tc + private_tc],
                "all_test_outputs": [t["output"] for t in public_tc + private_tc],
                "num_tests": len(public_tc) + len(private_tc),
            }
            problems.append(problem)

    logger.info(f"Loaded {len(problems)} LiveCodeBench problems from {jsonl_path}")
    return problems


# ---------------------------------------------------------------------------
# Prompt formatting
# ---------------------------------------------------------------------------


def format_lcb_prompt(problem: Dict[str, Any]) -> str:
    """Format a LiveCodeBench problem into a user prompt.

    Follows the generic template from lcb_runner/prompts/code_generation.py.
    """
    prompt = f"### Question:\n{problem['question_content']}\n\n"

    starter_code = problem.get("starter_code", "").strip()
    if starter_code:
        prompt += f"### Format: {FORMATTING_WITH_STARTER}\n"
        prompt += f"```python\n{starter_code}\n```\n\n"
    else:
        prompt += f"### Format: {FORMATTING_WITHOUT_STARTER}\n"
        prompt += "```python\n# YOUR CODE HERE\n```\n\n"

    prompt += "### Answer: (use the provided format with backticks)\n\n"
    return prompt


# ---------------------------------------------------------------------------
# Code extraction
# ---------------------------------------------------------------------------


def extract_code(llm_output: str) -> str:
    """Extract Python code from LLM output.

    Looks for the last fenced code block (```python ... ``` or ``` ... ```).
    Falls back to empty string if no code block found.
    """
    if not llm_output:
        return ""

    output_lines = llm_output.split("\n")
    # Find all lines with ``` markers
    fence_indices = [i for i, line in enumerate(output_lines) if "```" in line]

    if len(fence_indices) < 2:
        return ""

    # Use the last pair of fences (handles thinking + code pattern)
    start = fence_indices[-2]
    end = fence_indices[-1]
    code = "\n".join(output_lines[start + 1 : end])
    return code.strip()
