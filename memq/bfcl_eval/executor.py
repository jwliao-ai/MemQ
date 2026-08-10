"""Execute a single BFCL multi-turn task using the official BFCL handler.

Uses the vendored BFCL model_handler for inference (same prompt, same decode,
same execution feedback loop as official BFCL evaluation). The only addition
is optional memory context injection into the system prompt.
"""

from __future__ import annotations

import logging
import os
import sys
import threading
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

# Ensure BFCL vendored code is importable
_BFCL_ROOT = str(
    Path(__file__).resolve().parents[2]
    / "3rdparty"
    / "gorilla"
    / "berkeley-function-call-leaderboard"
)
if _BFCL_ROOT not in sys.path:
    sys.path.insert(0, _BFCL_ROOT)

# Thread-local storage: each task thread registers its own step_prompts collector.
_capture_tl = threading.local()


def _install_capturing_interceptor() -> None:
    """Install a class-level _query_FC interceptor on OpenAICompletionsHandler (once).

    Uses _capture_tl.collector (threading.local) so each task thread captures
    its own steps without touching any shared state.

    Captures both the INPUT messages and the model's OUTPUT (reasoning + tool calls)
    so we can build a full trajectory that includes the model's thinking process.
    """
    from bfcl_eval.model_handler.api_inference.openai_completion import (
        OpenAICompletionsHandler,
    )

    _real_query_FC = OpenAICompletionsHandler._query_FC

    def _intercepted(self, inference_data: dict):
        collector = getattr(_capture_tl, "collector", None)

        # The official BFCL handler bypasses OpenAILLM.generate. Gate it with
        # the same process-wide breaker used by BFCL memory operations.
        breaker = getattr(self, "_memq_circuit_breaker", None)
        health_probe = getattr(self, "_memq_health_probe", None)
        while True:
            if breaker is not None and callable(health_probe):
                breaker.wait_until_available(health_probe)
            try:
                api_response = _real_query_FC(self, inference_data)
            except Exception as exc:
                if breaker is not None:
                    breaker.record_failure(exc)
                    if breaker.is_blocking and callable(health_probe):
                        continue
                raise
            else:
                if breaker is not None:
                    breaker.record_success()
                break

        if collector is not None:
            def _ser(m):
                # Pydantic objects (ChatCompletionMessage) → use model_dump for completeness
                if hasattr(m, "model_dump"):
                    try:
                        return m.model_dump(exclude_none=True)
                    except Exception:
                        pass
                # Plain dict → return as-is (already serializable)
                if isinstance(m, dict):
                    return m
                # Fallback: manual extraction
                role = getattr(m, "role", "")
                content = getattr(m, "content", "")
                out = {"role": role, "content": content if isinstance(content, str) else str(content or "")}
                raw_tc = getattr(m, "tool_calls", None)
                if raw_tc:
                    out["tool_calls"] = [
                        {"id": tc.id, "type": tc.type,
                         "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                        for tc in raw_tc
                    ]
                return out

            messages = inference_data.get("message", [])
            tools = inference_data.get("tools", [])

            # Extract model's response: reasoning content + tool calls
            # NOTE: _query_FC returns (ChatCompletion, latency) tuple from generate_with_backoff
            response_content = ""
            response_tool_calls = []
            try:
                raw_response = api_response
                if isinstance(raw_response, tuple):
                    raw_response = raw_response[0]
                assistant_msg = raw_response.choices[0].message
                response_content = assistant_msg.content or ""
                # Gemini/DeepSeek thinking models put reasoning in reasoning_content, not content
                reasoning = getattr(assistant_msg, "reasoning_content", None) or ""
                if reasoning and not response_content:
                    response_content = reasoning
                elif reasoning and response_content:
                    response_content = f"[Thinking]\n{reasoning}\n\n[Response]\n{response_content}"
                if assistant_msg.tool_calls:
                    response_tool_calls = [
                        {"name": tc.function.name, "arguments": tc.function.arguments}
                        for tc in assistant_msg.tool_calls
                    ]
            except Exception as e:
                logger.debug(f"[Interceptor] Failed to capture response: {e} (type={type(api_response).__name__})")

            collector.append({
                "step": len(collector),
                "messages": [_ser(m) for m in messages],
                "n_messages": len(messages),
                "n_tools": len(tools),
                # Model's output for this step
                "response_content": response_content,
                "response_tool_calls": response_tool_calls,
            })

        return api_response

    OpenAICompletionsHandler._query_FC = _intercepted


_install_capturing_interceptor()


def _get_handler(
    model_name: str,
    api_key: str,
    base_url: str,
    temperature: float = 0.0,
    max_tokens: Optional[int] = None,
    circuit_breaker: Any = None,
    health_probe: Any = None,
):
    """Create an official BFCL OpenAI handler (FC mode, native function calling).

    Sets environment variables for the OpenAI client, then instantiates
    the handler. This matches what BFCL's CLI does internally.
    """
    os.environ["OPENAI_API_KEY"] = api_key
    os.environ["OPENAI_BASE_URL"] = base_url

    from bfcl_eval.model_handler.api_inference.openai_completion import (
        OpenAICompletionsHandler,
    )

    handler = OpenAICompletionsHandler(
        model_name=model_name,
        temperature=temperature,
        registry_name=f"memrl_{model_name.replace('/', '_').replace('-', '_')}",
        is_fc_model=True,  # Use native function calling (FC mode)
        max_tokens=max_tokens,
    )
    handler._memq_circuit_breaker = circuit_breaker
    handler._memq_health_probe = health_probe
    return handler


def _inject_memory_into_entry(
    entry: Dict[str, Any],
    memory_context: Optional[str],
    transfer_mode: bool = False,
) -> Dict[str, Any]:
    """Inject memory context into the test entry's first turn system/user message.

    Inserts a memory context block into the question's first turn messages,
    BEFORE the official system prompt processing adds function docs.

    Args:
        entry: BFCL test entry dict.
        memory_context: Optional formatted memory context string.
        transfer_mode: If True, use transfer-aware prompt that tells the model
            memories come from different tasks. If False, use the training prompt.
    """
    _TRAIN_SYSTEM_PROMPT = """
You are an expert Tool-Calling Agent. Your sole objective is to solve the task by executing the provided functions.
You may receive a [Retrieved Memory Context] block with past experiences from similar problems.
These are **references for learning**, not guaranteed solutions:
- [MEMORY TYPE] SUCCESS_PROCEDURE: A successful approach from a similar task—learn the pattern.
- [MEMORY TYPE] FAILURE_REFLECTION: A failed attempt with lessons—avoid similar mistakes.

Use the memories as inspiration, but always analyze your current task independently and
adapt your approach based on its specific requirements.
""".strip()

    _TRANSFER_SYSTEM_PROMPT = """
You are an expert Tool-Calling Agent. Your sole objective is to solve the task by executing the provided functions.

You may receive a [Retrieved Memory Context] block containing experiences from SIMILAR but DIFFERENT tasks.
The retrieved memories are NOT exact your current task — they come from related problems with different
tasks. Use them as follows:

- [SUCCESSFUL EXPERIENCES]: These show strategies that worked on similar tasks. Learn the HIGH-LEVEL
  APPROACH ,  but your task will be different.
- [FAILED EXPERIENCES]: These show mistakes and pitfalls from similar tasks. Use them as WARNINGS
  to avoid repeating the same type of errors .

When solving your task, think step by step:
1. Read the current task requirements carefully.
2. Review retrieved memories (if any) for applicable strategies and pitfalls.
3. Plan your approach based on the current task's functions, adapting any useful patterns from memories.

Here are the EXPERIENCES:
""".strip()

    system_prompt = _TRANSFER_SYSTEM_PROMPT if transfer_mode else _TRAIN_SYSTEM_PROMPT

    _FC_STRICT_CONSTRAINT = (
        "STRICT BEHAVIOR RULES (do not violate):\n"
        "1) Always use function/tool calls to complete tasks. Do NOT answer with plain text.\n"
        "2) Never ask for confirmation. Always proceed with the best available action.\n"
        "3) Each step, call exactly ONE tool/function. Do not batch multiple function calls in a single step.\n"
        "4) Only do what is explicitly requested. Do not create extra files or call unrelated functions.\n"
        "5) When informed that new functions are now available, "
        "immediately make a tool call to resume the original task. Do NOT reply in plain text.\n"
        "6) When the user provides a specific value that fills "
        "in a missing parameter for a pending task, immediately make the function call using that "
        "value — do NOT just acknowledge the information in plain text."
    )

    # Deep copy to avoid mutating the original dataset entry
    entry = deepcopy(entry)

    first_turn = entry["question"][0]

    # Find or create system message in first turn
    system_idx = None
    for i, msg in enumerate(first_turn):
        if msg.get("role") == "system":
            system_idx = i
            break

    # Always inject system_prompt + _FC_STRICT_CONSTRAINT.
    # Memory context is optional — without it, the constraint still ensures
    # the model uses tool calls instead of plain text (fixes empty_turn_model_response).
    parts = [system_prompt]
    if memory_context:
        parts.append(memory_context)
    parts.append(_FC_STRICT_CONSTRAINT)
    system_content = "\n\n".join(parts)

    if system_idx is not None:
        first_turn[system_idx]["content"] += "\n\n" + system_content
    else:
        first_turn.insert(0, {"role": "system", "content": system_content})

    return entry


def _clear_bfcl_globals(test_entry_id: str, model_name: str) -> None:
    """Clear stale BFCL instance cache from globals() before each task.

    The official BFCL execute_multi_turn_func_call uses globals() to cache
    class instances across turns within a task. But across epochs, stale
    instances from previous runs of the same task_id corrupt state.
    """
    import bfcl_eval.eval_checker.multi_turn_eval.multi_turn_utils as mt_utils
    g = mt_utils.__dict__  # module-level globals where instances are cached
    # Also check the actual globals() of that module
    keys_to_delete = [
        k for k in list(g.keys())
        if "_instance" in k and test_entry_id.replace("-", "_") in k
    ]
    for k in keys_to_delete:
        del g[k]


def _build_rich_trajectory(
    step_prompts: List[Dict[str, Any]],
    all_model_responses: List[List[Any]],
) -> tuple[str, int]:
    """Build a trajectory string that includes model reasoning + function calls.

    Reconstructs a full conversation trajectory from the captured step_prompts
    (which now include the model's response_content and response_tool_calls).

    This mirrors how LLB builds trajectory from session chat_history:
    user instructions → assistant reasoning → assistant actions → environment feedback.

    Turn boundaries are detected by checking when a new user message (not a tool
    result) appears in the messages, indicating a new turn from the BFCL framework.

    Returns:
        (trajectory_string, total_function_calls)
    """
    parts = []
    total_calls = 0
    current_turn = 1

    for step_data in step_prompts:
        step_num = step_data.get("step", 0)
        reasoning = step_data.get("response_content", "")
        tool_calls = step_data.get("response_tool_calls", [])

        # Detect turn transitions: if the last non-tool message from user changed,
        # it means the BFCL framework injected a new turn's user message.
        messages = step_data.get("messages", [])
        last_user_msg = ""
        last_input_role = ""
        for msg in reversed(messages):
            role = msg.get("role", "")
            if role == "user":
                last_user_msg = msg.get("content", "")
                last_input_role = "user"
                break
            if role == "tool":
                last_user_msg = msg.get("content", "")
                last_input_role = "tool"
                break

        # A new user message (not tool result) after step 0 signals a new turn
        if step_num > 0 and last_input_role == "user" and last_user_msg:
            current_turn += 1
            parts.append(f"\n--- Turn {current_turn} ---")

        # Build step entry
        step_parts = []

        # Include last user/tool message for context (truncated)
        if last_user_msg and step_num > 0:
            truncated = last_user_msg[:500] + ("..." if len(last_user_msg) > 500 else "")
            prefix = "user" if last_input_role == "user" else "tool_result"
            step_parts.append(f"{prefix}: {truncated}")

        # Model's reasoning (the key missing piece!)
        if reasoning:
            step_parts.append(f"assistant (thinking): {reasoning}")

        # Model's function calls
        if tool_calls:
            calls_str = ", ".join(
                f"{tc['name']}({tc['arguments']})" for tc in tool_calls
            )
            step_parts.append(f"assistant (action): {calls_str}")
            total_calls += len(tool_calls)

        if step_parts:
            parts.append(f"[Turn {current_turn} Step {step_num + 1}]\n" + "\n".join(step_parts))

    # Fallback: if step_prompts didn't capture anything, fall back to all_model_responses
    if not parts and all_model_responses:
        for turn_idx, turn_responses in enumerate(all_model_responses):
            for step_idx, step_response in enumerate(turn_responses):
                parts.append(f"[Turn {turn_idx + 1} Step {step_idx + 1}] {step_response}")
                if isinstance(step_response, list):
                    total_calls += len(step_response)
                elif isinstance(step_response, str) and "(" in step_response:
                    total_calls += 1

    return "\n\n".join(parts), total_calls


def execute_bfcl_task(
    handler: Any,
    entry: Dict[str, Any],
    memory_context: Optional[str] = None,
    transfer_mode: bool = False,
) -> Dict[str, Any]:
    """Execute a single BFCL multi-turn task using the official handler + checker.

    Args:
        handler: BFCL OpenAICompletionsHandler instance (from _get_handler).
        entry: BFCL test entry with question, initial_config, involved_classes,
               ground_truth, function (docs).
        memory_context: Optional formatted memory context string to inject.
        transfer_mode: If True, use transfer-aware system prompt.

    Returns:
        Dict with keys:
            - id: str
            - success: bool
            - trajectory: str (conversation log with reasoning)
            - turns: int
            - calls_total: int
            - error_type: Optional[str]
            - error_message: Optional[str]
    """
    from bfcl_eval.eval_checker.multi_turn_eval.multi_turn_checker import (
        multi_turn_checker,
    )

    entry_id = entry["id"]
    ground_truth = entry.get("ground_truth", [])
    category = entry.get("category", "multi_turn_base")

    # Clear stale globals() instance cache from previous epochs
    _clear_bfcl_globals(entry_id, handler.model_name_underline_replaced)

    # Inject memory context into entry (before official prompt processing)
    modified_entry = _inject_memory_into_entry(entry, memory_context, transfer_mode=transfer_mode)

    # Register per-task collector into thread-local storage (thread-safe, no shared mutation)
    step_prompts: List[Dict[str, Any]] = []
    _capture_tl.collector = step_prompts

    # Run official BFCL inference pipeline (suppress its verbose prints)
    try:
        import io
        import contextlib
        with contextlib.redirect_stdout(io.StringIO()):
            all_model_responses, metadata = handler.inference_multi_turn_FC(
                test_entry=modified_entry,
                include_input_log=False,
                exclude_state_log=True,
            )
    except Exception as e:
        _capture_tl.collector = None
        logger.error(f"Inference failed for {entry_id}: {e}")
        return {
            "id": entry_id,
            "success": False,
            "trajectory": f"Inference error: {e}",
            "turns": len(entry.get("question", [])),
            "calls_total": 0,
            "error_type": "inference_exception",
            "error_message": str(e),
        }
    finally:
        _capture_tl.collector = None  # unregister collector, never leaks to other tasks

    # Build rich trajectory from captured step data (includes model reasoning)
    trajectory, _ = _build_rich_trajectory(step_prompts, all_model_responses)

    # Count total function calls from all_model_responses (reliable source)
    total_calls = 0
    for turn_responses in all_model_responses:
        for step_response in turn_responses:
            if isinstance(step_response, list):
                total_calls += len(step_response)
            elif isinstance(step_response, str) and "(" in step_response:
                total_calls += 1

    # Decode responses for checker (match official eval_runner.py filtering)
    all_decoded_turns: List[List[List[str]]] = []
    for turn_responses in all_model_responses:
        turn_decoded: List[List[str]] = []
        for step_response in turn_responses:
            try:
                decoded = handler.decode_execute(step_response, has_tool_call_tag=False)
                # Match official: skip empty responses (eval_runner.py line 228-230)
                if not decoded or decoded == [] or decoded == [[]]:
                    continue
                turn_decoded.append(decoded)
            except Exception:
                # Decode failure → skip this step (same as official "continue")
                continue
        # Official eval_runner appends the list as-is (may be empty [])
        all_decoded_turns.append(turn_decoded)

    # Check force-terminated (same as official eval_runner.py line 200)
    gt_len = len(ground_truth)
    if len(all_decoded_turns) != gt_len:
        success = False
        error_type = "multi_turn:force_terminated"
        error_message = (
            f"Model completed {len(all_decoded_turns)}/{gt_len} turns"
        )
    else:
        # Evaluate with official BFCL multi_turn_checker
        try:
            eval_result = multi_turn_checker(
                multi_turn_model_result_list_decoded=all_decoded_turns,
                multi_turn_ground_truth_list=ground_truth,
                test_entry=entry,  # Use original entry (not modified) for checker
                test_category=category,
                model_name=handler.model_name_underline_replaced,
            )
            success = eval_result.get("valid", False)
            error_type = eval_result.get("error_type") if not success else None
            error_message = eval_result.get("error_message") if not success else None
        except Exception as e:
            logger.error(f"Evaluation error for {entry_id}: {e}")
            success = False
            error_type = "evaluation_exception"
            error_message = str(e)

    # Extract token usage from metadata
    input_tokens = 0
    output_tokens = 0
    try:
        for turn_counts in metadata.get("input_token_count", []):
            input_tokens += sum(turn_counts) if isinstance(turn_counts, list) else turn_counts
        for turn_counts in metadata.get("output_token_count", []):
            output_tokens += sum(turn_counts) if isinstance(turn_counts, list) else turn_counts
    except Exception:
        pass

    # Capture the system prompt from step_prompts[0] (what was actually sent to the LLM)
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
        "turns": len(entry.get("question", [])),
        "calls_total": total_calls,
        "error_type": error_type,
        "error_message": error_message,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "system_prompt_length": len(actual_system_prompt),
        "system_prompt": actual_system_prompt,
        "step_prompts": step_prompts,
    }
