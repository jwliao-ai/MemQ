"""LLB memory-context formatting utilities."""

from __future__ import annotations

from typing import Dict, List, Optional, Set

from .sanitize import sanitize_llb_env_preamble


def _llb_is_db_or_os_task(task: str) -> bool:
    t = (task or "").strip().lower()
    return t in ("db", "db_bench", "os", "os_interaction")


def format_llb_memory_context(
    processed_mems: Dict[str, List[dict]],
    *,
    task: str,
    budget_tokens: Optional[int] = None,
    omit_memory_ids: Optional[Set[str]] = None,
    actor_memory_view: str = "stored_content",
) -> str:
    """Format categorized memories into a single `[Retrieved Memory Context]` block.

    Args:
        processed_mems: Dict with "successful" and "failed" keys.
        task: Task type string (e.g., "db", "os").
        budget_tokens: Approximate word budget.
        omit_memory_ids: Memory IDs to skip (e.g., constituents of a selected skill).
        actor_memory_view: ``stored_content`` preserves the baseline behavior;
            ``q_text_only`` exposes only stored Q_TEXT; and
            ``successful_trajectory_plus_q_text`` prepends the complete source
            trajectory only for successful trajectory-Q memories.
    """
    valid_views = {
        "stored_content",
        "q_text_only",
        "successful_trajectory_plus_q_text",
        "trajectory_plus_q_text_all",
    }
    if actor_memory_view not in valid_views:
        raise ValueError(
            f"Unsupported actor_memory_view={actor_memory_view!r}; "
            f"expected one of {sorted(valid_views)}"
        )
    lines = ["[Retrieved Memory Context]"]
    used = 0
    sanitize = _llb_is_db_or_os_task(task)

    success_mems = processed_mems.get("successful", [])
    if success_mems:
        lines.append("\n=== SUCCESSFUL EXPERIENCES (Learn from these) ===")
        for i, mem in enumerate(success_mems):
            # Skip constituent memories when their skill is selected
            if omit_memory_ids and mem.get("memory_id") in omit_memory_ids:
                continue
            metadata = mem.get("metadata") or {}
            mem_type = metadata.get("type", "SUCCESS_PROCEDURE") if isinstance(metadata, dict) else getattr(metadata, "type", "SUCCESS_PROCEDURE")
            content = mem.get("content", "")
            if (
                actor_memory_view in {
                    "successful_trajectory_plus_q_text",
                    "trajectory_plus_q_text_all",
                }
                and isinstance(metadata, dict)
                and metadata.get("source_algorithm") == "vpi_trajectory_q_text"
            ):
                source_trajectory = str(
                    metadata.get("vpi_source_trajectory") or ""
                ).strip()
                if source_trajectory:
                    content = (
                        "SUCCESSFUL TRAJECTORY:\n"
                        f"{source_trajectory}\n\n"
                        "LATEST Q_TEXT:\n"
                        f"{content}"
                    )
            if sanitize:
                content = sanitize_llb_env_preamble(content)
            if not content:
                continue
            snippet = f"[SUCCESS {i+1}] [TYPE: {mem_type}]\n{content}\n"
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
            mem_type = metadata.get("type", "FAILURE_REFLECTION") if isinstance(metadata, dict) else getattr(metadata, "type", "FAILURE_REFLECTION")
            content = mem.get("content", "")
            if (
                actor_memory_view == "trajectory_plus_q_text_all"
                and isinstance(metadata, dict)
                and metadata.get("source_algorithm") == "vpi_trajectory_q_text"
            ):
                source_trajectory = str(
                    metadata.get("vpi_source_trajectory") or ""
                ).strip()
                if source_trajectory:
                    content = (
                        "HISTORICAL RESPONSE:\n"
                        f"{source_trajectory}\n\n"
                        "LATEST Q_TEXT:\n"
                        f"{content}"
                    )
            if sanitize:
                content = sanitize_llb_env_preamble(content)
            if not content:
                continue
            snippet = f"[FAILURE {i+1}] [TYPE: {mem_type}]\n{content}\n"
            lines.append(snippet)
            used += len(snippet.split())
            if budget_tokens and used >= budget_tokens:
                break

    return "\n".join(lines)


def format_skill_context(skills: List[Dict]) -> str:
    """Format LLM-selected skills into a ``[Skill Context]`` block.

    Args:
        skills: List of skill dicts (from MemoryService.select_skills).
            Each dict has: name, description, when_to_use, content.

    Returns:
        Formatted string, or empty string if no skills.
    """
    if not skills:
        return ""
    lines = ["[Skill Context]"]
    for i, skill in enumerate(skills, start=1):
        lines.append(f"\n[SKILL {i}: {skill.get('name', 'Unnamed')}]")
        desc = skill.get("description", "")
        if desc:
            lines.append(f"  Description: {desc}")
        when = skill.get("when_to_use", "")
        if when:
            lines.append(f"  When to use: {when}")
        content = skill.get("content", "")
        if content:
            lines.append(f"  Procedure:\n{content}")
    return "\n".join(lines)


__all__ = ["format_llb_memory_context", "format_skill_context"]
