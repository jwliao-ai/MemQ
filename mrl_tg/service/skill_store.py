"""In-memory skill store with JSON file persistence.

Skills are stored separately from memories (not in Qdrant / MemOS).
Selection is LLM-driven via ``format_listing()`` — no embedding-based
matching.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from .skill import Skill

logger = logging.getLogger(__name__)


class SkillStore:
    """Dict-backed skill storage with JSON persistence."""

    def __init__(self) -> None:
        self._skills: Dict[str, Skill] = {}

    # ---- CRUD -------------------------------------------------------------

    def add(self, skill: Skill) -> str:
        """Add a skill and return its ID."""
        self._skills[skill.skill_id] = skill
        return skill.skill_id

    def get(self, skill_id: str) -> Optional[Skill]:
        return self._skills.get(skill_id)

    def remove(self, skill_id: str) -> bool:
        return self._skills.pop(skill_id, None) is not None

    def list_all(self) -> List[Skill]:
        return list(self._skills.values())

    def __len__(self) -> int:
        return len(self._skills)

    def __bool__(self) -> bool:
        return bool(self._skills)

    # ---- LLM listing (CC-inspired) ----------------------------------------

    def format_listing(self) -> str:
        """Build a numbered skill listing for the LLM selection prompt.

        Returns empty string when there are no skills.

        Format per skill::

            1. [Short Name] — One-line description
               When to use: <conditions>
        """
        if not self._skills:
            return ""
        lines: List[str] = []
        for idx, skill in enumerate(self._skills.values(), start=1):
            lines.append(
                f"{idx}. [{skill.name}] — {skill.description}\n"
                f"   When to use: {skill.when_to_use}"
            )
        return "\n".join(lines)

    def skill_at_index(self, index: int) -> Optional[Skill]:
        """Return the skill at 1-based listing index (matches ``format_listing``)."""
        skills = list(self._skills.values())
        if 1 <= index <= len(skills):
            return skills[index - 1]
        return None

    # ---- persistence ------------------------------------------------------

    def save_to_json(self, path: str) -> None:
        """Write all skills to a JSON file."""
        payload = [s.to_dict() for s in self._skills.values()]
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        logger.debug("[SkillStore] Saved %d skills to %s", len(payload), path)

    def load_from_json(self, path: str) -> int:
        """Load skills from a JSON file. Returns count loaded."""
        if not Path(path).is_file():
            return 0
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        if not isinstance(raw, list):
            logger.warning("[SkillStore] Expected list in %s, got %s", path, type(raw))
            return 0
        count = 0
        for entry in raw:
            try:
                skill = Skill.from_dict(entry)
                self._skills[skill.skill_id] = skill
                count += 1
            except Exception:
                logger.warning("[SkillStore] Skipping malformed entry", exc_info=True)
        logger.info("[SkillStore] Loaded %d skills from %s", count, path)
        return count
