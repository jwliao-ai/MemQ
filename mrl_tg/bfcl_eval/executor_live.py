"""Execute a single BFCL live (single-turn) task using the official BFCL handler.

Uses inference_single_turn_FC (one API call) and ast_checker for evaluation.
Reuses _get_handler and _inject_memory_into_entry from executor.py.
"""

from __future__ import annotations

import json
import logging
import os
import sys
from typing import Any, Dict, List, Optional

from mrl_tg.bfcl_eval.executor import (
    _get_handler,
    _inject_memory_into_entry,
    _capture_tl,
)

logger = logging.getLogger(__name__)

# Ensure BFCL vendored code is importable
from pathlib import Path

_BFCL_ROOT = str(
    Path(__file__).resolve().parents[2]
    / "3rdparty"
    / "gorilla"
    / "berkeley-function-call-leaderboard"
)
if _BFCL_ROOT not in sys.path:
    sys.path.insert(0, _BFCL_ROOT)


def execute_bfcl_live_task(
    handler: Any,
    entry: Dict[str, Any],
    memory_context: Optional[str] = None,
) -> Dict[str, Any]:
    """Execute a single BFCL live (single-turn) task.

    Args:
        handler: BFCL OpenAICompletionsHandler instance.
        entry: Live test entry with question, function, ground_truth.
        memory_context: Optional formatted memory context string.

    Returns:
        Dict with id, success, trajectory, calls_total, error_type, etc.
    """
    from bfcl_eval.eval_checker.ast_eval.ast_checker import ast_checker

    entry_id = entry["id"]
    ground_truth = entry.get("ground_truth", [])
    category = entry.get("category", "live_multiple")

    # Inject memory context
    modified_entry = _inject_memory_into_entry(entry, memory_context)

    # Register per-task collector for capturing model response
    step_prompts: List[Dict[str, Any]] = []
    _capture_tl.collector = step_prompts

    # Single-turn inference (one API call)
    try:
        import io
        import contextlib
        with contextlib.redirect_stdout(io.StringIO()):
            model_responses, metadata = handler.inference_single_turn_FC(
                test_entry=modified_entry,
                include_input_log=False,
            )
    except Exception as e:
        _capture_tl.collector = None
        logger.error(f"Inference failed for {entry_id}: {e}")
        return {
            "id": entry_id,
            "success": False,
            "trajectory": f"Inference error: {e}",
            "calls_total": 0,
            "error_type": "inference_exception",
            "error_message": str(e),
        }
    finally:
        _capture_tl.collector = None

    # Build trajectory from captured step data
    trajectory, total_calls = _build_live_trajectory(step_prompts, model_responses)

    # Decode AST from model response
    try:
        decoded = handler.decode_ast(model_responses, "Python", has_tool_call_tag=False)
    except Exception as e:
        logger.warning(f"decode_ast failed for {entry_id}: {e}")
        return {
            "id": entry_id,
            "success": False,
            "trajectory": trajectory,
            "calls_total": total_calls,
            "error_type": "decode_error",
            "error_message": str(e),
        }

    # Validate format
    from bfcl_eval.eval_checker.eval_runner import is_function_calling_format_output
    if not is_function_calling_format_output(decoded):
        return {
            "id": entry_id,
            "success": False,
            "trajectory": trajectory,
            "calls_total": total_calls,
            "error_type": "format_error",
            "error_message": f"Invalid FC format: {str(decoded)[:200]}",
        }

    # Evaluate with ast_checker
    try:
        func_description = modified_entry.get("function", [])
        checker_result = ast_checker(
            func_description,
            decoded,
            ground_truth,
            "Python",
            category,
            handler.model_name_underline_replaced,
        )
        success = checker_result.get("valid", False)
        error_type = None if success else checker_result.get("error_type", "ast_check_failed")
        error_message = None if success else checker_result.get("error", checker_result.get("error_message"))
    except Exception as e:
        logger.error(f"Evaluation error for {entry_id}: {e}")
        success = False
        error_type = "evaluation_exception"
        error_message = str(e)

    # Token usage
    input_tokens = metadata.get("input_token_count", 0)
    output_tokens = metadata.get("output_token_count", 0)
    if isinstance(input_tokens, list):
        input_tokens = sum(input_tokens)
    if isinstance(output_tokens, list):
        output_tokens = sum(output_tokens)

    # System prompt from captured step
    actual_system_prompt = ""
    try:
        if step_prompts:
            for msg in step_prompts[0].get("messages", []):
                if msg.get("role") == "system":
                    actual_system_prompt = msg.get("content", "")
                    break
    except Exception:
        pass

    return {
        "id": entry_id,
        "success": success,
        "trajectory": trajectory,
        "turns": 1,
        "calls_total": total_calls,
        "error_type": error_type,
        "error_message": error_message,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "system_prompt_length": len(actual_system_prompt),
        "system_prompt": actual_system_prompt,
        "step_prompts": step_prompts,
    }


def _build_live_trajectory(
    step_prompts: List[Dict[str, Any]],
    model_responses: Any,
) -> tuple[str, int]:
    """Build trajectory for a single-turn live task.

    Returns:
        (trajectory_string, total_function_calls)
    """
    parts = []
    total_calls = 0

    # From captured step data (should be exactly 1 step for single-turn)
    for step_data in step_prompts:
        reasoning = step_data.get("response_content", "")
        tool_calls = step_data.get("response_tool_calls", [])

        # User message
        messages = step_data.get("messages", [])
        for msg in messages:
            if msg.get("role") == "user":
                content = msg.get("content", "")
                truncated = content[:500] + ("..." if len(content) > 500 else "")
                parts.append(f"user: {truncated}")
                break

        if reasoning:
            parts.append(f"assistant (thinking): {reasoning}")

        if tool_calls:
            calls_str = ", ".join(
                f"{tc['name']}({tc['arguments']})" for tc in tool_calls
            )
            parts.append(f"assistant (action): {calls_str}")
            total_calls += len(tool_calls)

    # Fallback: count from model_responses if step_prompts didn't capture
    if total_calls == 0 and model_responses:
        if isinstance(model_responses, list):
            total_calls = len(model_responses)
        elif isinstance(model_responses, str) and "(" in model_responses:
            total_calls = 1

    # Fallback trajectory
    if not parts and model_responses:
        parts.append(f"assistant (action): {model_responses}")

    return "\n".join(parts), total_calls
