"""Append-only audit logs for VPI critic calls and criterion evolution."""

from __future__ import annotations

import difflib
import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional


class VPIAuditLogger:
    """Write full critic inputs and outputs without truncation."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.prompt_path = self.root / "critic_prompts.jsonl"
        self.evolution_path = self.root / "critic_evolution.jsonl"
        self.retrieval_path = self.root / "retrieval_outcomes.jsonl"
        self._lock = threading.Lock()

    @staticmethod
    def _timestamp() -> str:
        return datetime.now(timezone.utc).isoformat()

    def _append(self, path: Path, payload: Dict[str, Any]) -> None:
        record = {"timestamp": self._timestamp(), **payload}
        line = json.dumps(record, ensure_ascii=False, default=str)
        with self._lock:
            with path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")

    def log_prompt(
        self,
        *,
        prompt_type: str,
        system_prompt: str,
        user_prompt: str,
        response: str,
        region_id: Optional[int] = None,
        critic_version_before: Optional[int] = None,
        critic_version_after: Optional[int] = None,
        criterion_before: Optional[str] = None,
        criterion_after: Optional[str] = None,
        gradient: Optional[str] = None,
        context: Optional[Dict[str, Any]] = None,
    ) -> None:
        context_payload = dict(context or {})
        self._append(
            self.prompt_path,
            {
                "prompt_type": prompt_type,
                "region_id": region_id,
                "critic_version_before": critic_version_before,
                "critic_version_after": critic_version_after,
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
                "response": response,
                "criterion_before": criterion_before,
                "criterion_after": criterion_after,
                "gradient": gradient,
                "epoch": context_payload.get("epoch"),
                "batch": context_payload.get("batch"),
                "task_id": context_payload.get("task_id"),
                "task_ids": context_payload.get("task_ids"),
                "step_index": context_payload.get("step_index"),
                "context": context_payload,
            },
        )

    def log_evolution(
        self,
        *,
        region_id: int,
        version_before: int,
        version_after: int,
        criterion_before: str,
        criterion_after: str,
        gradient: str,
        context: Optional[Dict[str, Any]] = None,
    ) -> None:
        diff = "\n".join(
            difflib.unified_diff(
                criterion_before.splitlines(),
                criterion_after.splitlines(),
                fromfile=f"region_{region_id}_v{version_before}",
                tofile=f"region_{region_id}_v{version_after}",
                lineterm="",
            )
        )
        self._append(
            self.evolution_path,
            {
                "region_id": int(region_id),
                "critic_version_before": int(version_before),
                "critic_version_after": int(version_after),
                "criterion_before": criterion_before,
                "criterion_after": criterion_after,
                "gradient": gradient,
                "unified_diff": diff,
                "context": dict(context or {}),
            },
        )

    def log_retrieval(self, payload: Dict[str, Any]) -> None:
        self._append(self.retrieval_path, payload)
