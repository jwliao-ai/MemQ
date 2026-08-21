"""BFCL memory context formatting for MemRL2.

In FC mode, function docs are passed as structured `tools` via the API,
NOT embedded in the system prompt text. This module only handles memory
context formatting for injection into the conversation.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Set


def _strip_failed_trajectory(content: str) -> str:
    """Remove the verbose failed-execution trajectory tail from failure memories.

    Failure memories end with "Failed approach:\n<long trajectory>".
    The reflection above it already summarises what went wrong;
    the raw trajectory just bloats the prompt.
    """
    if not content:
        return content
    idx = content.lower().find("failed approach:")
    if idx == -1:
        return content
    return content[:idx].rstrip()


def _strip_trajectory_section(content: str) -> str:
    """Remove the TRAJECTORY section from proceduralized memory content.

    Keeps only the SCRIPT (high-level strategy) portion, stripping the
    detailed execution trajectory which contains task-specific function
    calls and parameters that don't transfer well to new tasks.
    """
    if not content:
        return content
    # Look for the TRAJECTORY: marker that separates script from trajectory
    for marker in ("TRAJECTORY:", "\nTRAJECTORY:\n", "\n\nTRAJECTORY:\n"):
        idx = content.find(marker)
        if idx != -1:
            return content[:idx].rstrip()
    return content


def format_bfcl_memory_context(
    processed_mems: Dict[str, List[dict]],
    omit_memory_ids: Optional[Set[str]] = None,
    strip_success_trajectory: bool = False,
) -> str:
    """Format categorized memories into a [Retrieved Memory Context] block.

    Follows the same pattern as LLB's format_llb_memory_context.

    Args:
        processed_mems: Dict with 'successful' and/or 'failed' keys.
        omit_memory_ids: If provided, skip memories whose memory_id is in this set
            (used by mem2skill to avoid redundancy with selected skills).
        strip_success_trajectory: If True, strip the detailed TRAJECTORY section
            from successful memories, keeping only the high-level SCRIPT.
            Useful for transfer learning where task-specific trajectories
            don't generalize well to new test sets.
    """
    lines = ["[Retrieved Memory Context]"]

    success_mems = processed_mems.get("successful", [])
    if success_mems:
        lines.append("\n=== SUCCESSFUL EXPERIENCES (Learn from these) ===")
        for i, mem in enumerate(success_mems):
            if omit_memory_ids and mem.get("memory_id") in omit_memory_ids:
                continue
            metadata = mem.get("metadata") or {}
            mem_type = metadata.get("type", "SUCCESS_PROCEDURE") if isinstance(metadata, dict) else getattr(metadata, "type", "SUCCESS_PROCEDURE")
            content = mem.get("content", "")
            if not content:
                continue
            if strip_success_trajectory:
                content = _strip_trajectory_section(content)
            lines.append(f"[SUCCESS {i + 1}] [TYPE: {mem_type}]\n{content}\n")

    failed_mems = processed_mems.get("failed", [])
    if failed_mems:
        lines.append("\n=== FAILED EXPERIENCES (Avoid these mistakes) ===")
        for i, mem in enumerate(failed_mems):
            if omit_memory_ids and mem.get("memory_id") in omit_memory_ids:
                continue
            metadata = mem.get("metadata") or {}
            mem_type = metadata.get("type", "FAILURE_REFLECTION") if isinstance(metadata, dict) else getattr(metadata, "type", "FAILURE_REFLECTION")
            content = mem.get("content", "")
            content = _strip_failed_trajectory(content)
            if not content:
                continue
            lines.append(f"[FAILURE {i + 1}] [TYPE: {mem_type}]\n{content}\n")

    return "\n".join(lines)
