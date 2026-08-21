"""Skill dataclass — first-class type for procedural knowledge.

Skills are consolidated from co-retrieved memory clusters via mem2skill.
Unlike memories, skills do not participate in RL (no Q-values, no eligibility
traces). They are static procedural knowledge selected by the LLM at task
start, before memory retrieval.

Structure inspired by Claude Code's skill mechanism:
  name        — short identifier (2-5 words)
  description — one-line for discovery / LLM matching
  when_to_use — conditions / triggers
  content     — consolidated procedure (3-7 steps)
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime
from typing import Any, Dict, List, Optional


@dataclass
class Skill:
    """A reusable procedural skill consolidated from co-retrieved memories."""

    skill_id: str
    name: str
    description: str
    when_to_use: str
    content: str
    constituent_ids: List[str]
    created_at: str
    version: int = 1

    # ---- factories --------------------------------------------------------

    @classmethod
    def create(
        cls,
        *,
        name: str,
        description: str,
        when_to_use: str,
        content: str,
        constituent_ids: List[str],
    ) -> "Skill":
        """Create a new Skill with auto-generated ID and timestamp."""
        return cls(
            skill_id=str(uuid.uuid4()),
            name=name,
            description=description,
            when_to_use=when_to_use,
            content=content,
            constituent_ids=list(constituent_ids),
            created_at=datetime.now().isoformat(),
        )

    # ---- mutation ----------------------------------------------------------

    def absorb_constituents(self, new_ids: List[str]) -> int:
        """Merge new constituent IDs into this skill.

        Preserves order, deduplicates, and bumps version.

        Returns:
            Count of newly added IDs.
        """
        before = len(self.constituent_ids)
        merged = list(dict.fromkeys(self.constituent_ids + new_ids))
        self.constituent_ids = merged
        self.version += 1
        return len(merged) - before

    # ---- serialization ----------------------------------------------------

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Skill":
        return cls(
            skill_id=str(d["skill_id"]),
            name=str(d.get("name", "")),
            description=str(d.get("description", "")),
            when_to_use=str(d.get("when_to_use", "")),
            content=str(d.get("content", "")),
            constituent_ids=[str(x) for x in d.get("constituent_ids", [])],
            created_at=str(d.get("created_at", "")),
            version=int(d.get("version", 1)),
        )
