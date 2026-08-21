"""Memory context formatting for GPQA evaluation."""

from __future__ import annotations

from typing import Dict, List, Optional, Set


def _strip_failed_trajectory(content: str) -> str:
    """Remove the verbose failed-trajectory tail from failure memories.

    Failure memories from the Adjustment updater end with
    ``Failed approach:\\n<long trajectory>``.  The reflection above it
    already summarises what went wrong; the raw trajectory just bloats
    the prompt.  Mirrors the same helper used in LLB / BFCL.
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
    detailed execution trajectory which contains task-specific details
    that don't transfer well to new tasks.
    """
    if not content:
        return content
    for marker in ("TRAJECTORY:", "\nTRAJECTORY:\n", "\n\nTRAJECTORY:\n"):
        idx = content.find(marker)
        if idx != -1:
            return content[:idx].rstrip()
    return content


def format_gpqa_memory_context(
    processed_mems: Dict[str, List[dict]],
    *,
    budget_tokens: Optional[int] = None,
    omit_memory_ids: Optional[Set[str]] = None,
    strip_success_trajectory: bool = False,
) -> str:
    """Format categorized memories into a ``[Retrieved Memory Context]`` block.

    Args:
        processed_mems: Dict with "successful" and/or "failed" keys,
            each mapping to a list of memory dicts.
        budget_tokens: Approximate word budget (None = unlimited).
        omit_memory_ids: Memory IDs to skip (e.g., constituents of a selected skill).
        strip_success_trajectory: If True, strip the detailed TRAJECTORY section
            from successful memories, keeping only the high-level SCRIPT.

    Returns:
        Formatted context string.
    """
    lines = ["[Retrieved Memory Context]"]
    used = 0

    success_mems = processed_mems.get("successful", [])
    if success_mems:
        lines.append("\n=== SUCCESSFUL EXPERIENCES (Learn from these) ===")
        for i, mem in enumerate(success_mems):
            if omit_memory_ids and mem.get("memory_id") in omit_memory_ids:
                continue
            metadata = mem.get("metadata") or {}
            mem_type = (
                metadata.get("type", "SUCCESS_PROCEDURE")
                if isinstance(metadata, dict)
                else getattr(metadata, "type", "SUCCESS_PROCEDURE")
            )
            content = mem.get("content", "")
            if not content:
                continue
            if strip_success_trajectory:
                content = _strip_trajectory_section(content)
            snippet = f"[SUCCESS {i + 1}] [TYPE: {mem_type}]\n{content}\n"
            lines.append(snippet)
            used += len(snippet.split())
            if budget_tokens and used >= budget_tokens:
                return "\n".join(lines)

    failed_mems = processed_mems.get("failed", [])
    if failed_mems:
        lines.append("\n=== FAILED EXPERIENCES (Avoid these mistakes) ===")
        for i, mem in enumerate(failed_mems):
            if omit_memory_ids and mem.get("memory_id") in omit_memory_ids:
                continue
            metadata = mem.get("metadata") or {}
            mem_type = (
                metadata.get("type", "FAILURE_REFLECTION")
                if isinstance(metadata, dict)
                else getattr(metadata, "type", "FAILURE_REFLECTION")
            )
            content = _strip_failed_trajectory(mem.get("content", ""))
            if not content:
                continue
            snippet = f"[FAILURE {i + 1}] [TYPE: {mem_type}]\n{content}\n"
            lines.append(snippet)
            used += len(snippet.split())
            if budget_tokens and used >= budget_tokens:
                break

    return "\n".join(lines)
