"""Frozen HealthBench evaluation over a committed runtime-learning checkpoint."""

from __future__ import annotations

import hashlib
import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np
from memq.run.healthbench_retry import run_until_complete

from memq.healthbench import (
    AXES,
    BATCHED_GRADER_SYSTEM,
    batched_grader_prompt,
    build_healthbench_actor_messages,
    calculate_feedback,
    grader_prompt_hash,
    load_healthbench,
    parse_grader_response,
    serialize_conversation,
)

logger = logging.getLogger(__name__)


class HealthBenchFrozenEvaluator:
    """Evaluate a trained memory system without writing any learning state."""

    def __init__(
        self,
        *,
        source_runner: Any,
        actor_provider: Any,
        grader_provider: Any,
        data_path: str,
        split: str,
        run_dir: str | Path,
        batch_size: int,
        actor_max_inflight: int,
        grader_max_inflight: int,
        grader_model: str,
        expected_count: int = 200,
        allow_training_overlap: bool = False,
        include_q_text: bool = True,
    ) -> None:
        if split not in {"dev", "test", "train_replay"}:
            raise ValueError(
                "HealthBench frozen split must be 'dev', 'test', or 'train_replay'"
            )
        if int(batch_size) != 100:
            raise ValueError("HealthBench held-out batch_size must be exactly 100")
        if not source_runner._committed_epochs():
            raise ValueError("Held-out evaluation requires a committed training checkpoint")

        self.source_runner = source_runner
        self.actor_provider = actor_provider
        self.grader_provider = grader_provider
        self.rows = load_healthbench(data_path, expected_count=int(expected_count))
        self.split = split
        self.batch_size = int(batch_size)
        self.actor_workers = int(actor_max_inflight)
        self.grader_workers = int(grader_max_inflight)
        self.grader_model = grader_model
        self.include_q_text = bool(include_q_text)
        self.run_dir = Path(run_dir)
        self.stage_dir = self.run_dir / "stages"
        self.grader_cache_dir = self.run_dir / "grader_cache"
        self.stage_dir.mkdir(parents=True, exist_ok=True)
        self.grader_cache_dir.mkdir(parents=True, exist_ok=True)

        training_ids = {str(row["prompt_id"]) for row in source_runner.rows}
        heldout_ids = {str(row["prompt_id"]) for row in self.rows}
        overlap = training_ids & heldout_ids
        if overlap and not allow_training_overlap:
            raise ValueError(
                f"Held-out split overlaps training prompts: {sorted(overlap)[:5]}"
            )
        if len(heldout_ids) != len(self.rows):
            raise ValueError("Held-out split contains duplicate prompt IDs")

    @staticmethod
    def _atomic_json(path: Path, payload: Dict[str, Any]) -> None:
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        temporary.replace(path)

    @staticmethod
    def _safe_name(value: str) -> str:
        return hashlib.sha256(value.encode()).hexdigest()

    def _stage_path(self, prompt_id: str) -> Path:
        return self.stage_dir / f"{self._safe_name(prompt_id)}.json"

    def _retrieve(self, query: str, prompt_id: str) -> List[Dict[str, Any]]:
        if hasattr(self.source_runner, "vpi"):
            return list(self.source_runner._retrieve(query, prompt_id))
        return list(self.source_runner._retrieve(query))

    def _actor(self, row: Dict[str, Any]) -> Dict[str, Any]:
        prompt_id = str(row["prompt_id"])
        path = self._stage_path(prompt_id)
        if path.exists():
            payload = json.loads(path.read_text(encoding="utf-8"))
            if (
                payload.get("actor_complete")
                and not payload.get("actor_skipped")
                and str(payload.get("actor_response") or "").strip()
            ):
                return payload

        query = serialize_conversation(row["prompt"])
        memories = self._retrieve(query, prompt_id)
        try:
            context = self.source_runner._memory_context(
                memories, include_q_text=self.include_q_text
            )
        except TypeError:
            if not self.include_q_text:
                raise ValueError(
                    "source runner does not support frozen Q_TEXT-off evaluation"
                )
            context = self.source_runner._memory_context(memories)
        messages = build_healthbench_actor_messages(
            row["prompt"], memory_context=context
        )
        try:
            answer = self.actor_provider.generate(
                messages,
                temperature=0.0,
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            )
        except Exception as error:
            payload = {
                "phase": "heldout_eval",
                "split": self.split,
                "prompt_id": prompt_id,
                "conversation": row["prompt"],
                "rubrics": row["rubrics"],
                "example_tags": row.get("example_tags", []),
                "query": query,
                "actor_response": "",
                "retrieved_memory_ids": [item.get("memory_id") for item in memories],
                "retrieved_memory_count": len(memories),
                "actor_complete": True,
                "actor_skipped": True,
                "actor_skip_reason": str(error),
                "q_text_generated": False,
                "textual_td_generated": False,
                "memory_written": False,
                "q_updated": False,
                "critic_updated": False,
                "q_text_visible_to_actor": self.include_q_text,
            }
            self._atomic_json(path, payload)
            return payload
        payload = {
            "phase": "heldout_eval",
            "split": self.split,
            "prompt_id": prompt_id,
            "conversation": row["prompt"],
            "rubrics": row["rubrics"],
            "example_tags": row.get("example_tags", []),
            "query": query,
            "actor_response": answer,
            "retrieved_memory_ids": [item.get("memory_id") for item in memories],
            "retrieved_memory_count": len(memories),
            "actor_complete": True,
            "q_text_generated": False,
            "textual_td_generated": False,
            "memory_written": False,
            "q_updated": False,
            "critic_updated": False,
            "q_text_visible_to_actor": self.include_q_text,
        }
        self._atomic_json(path, payload)
        return payload

    def _grade(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        if payload.get("actor_skipped"):
            payload["feedback"] = None
            payload["grader_complete"] = True
            payload["grader_skipped"] = True
            payload["grader_skip_reason"] = "actor_skipped"
            self._atomic_json(self._stage_path(payload["prompt_id"]), payload)
            return payload
        if payload.get("grader_complete") and payload.get("feedback") is not None:
            if payload.get("grader_skipped"):
                payload.pop("grader_skipped", None)
                payload.pop("grader_skip_reason", None)
                self._atomic_json(self._stage_path(payload["prompt_id"]), payload)
            return payload
        answer_hash = hashlib.sha256(payload["actor_response"].encode()).hexdigest()
        cache_key = hashlib.sha256(
            (
                payload["prompt_id"]
                + answer_hash
                + self.grader_model
                + grader_prompt_hash()
            ).encode()
        ).hexdigest()
        cache_path = self.grader_cache_dir / f"{cache_key}.json"
        if cache_path.exists():
            feedback = json.loads(cache_path.read_text(encoding="utf-8"))
        else:
            prompt = batched_grader_prompt(
                payload["conversation"],
                payload["actor_response"],
                payload["rubrics"],
            )
            last_error = ""
            for _ in range(3):
                response = self.grader_provider.generate(
                    [
                        {"role": "system", "content": BATCHED_GRADER_SYSTEM},
                        {
                            "role": "user",
                            "content": prompt + (
                                f"\nPrevious output was invalid: {last_error}"
                                if last_error else ""
                            ),
                        },
                    ],
                    temperature=0.0,
                    extra_body={"chat_template_kwargs": {"enable_thinking": False}},
                )
                try:
                    feedback = calculate_feedback(
                        payload["rubrics"],
                        parse_grader_response(response),
                        grader_model=self.grader_model,
                        grader_prompt_hash=grader_prompt_hash(),
                    )
                    break
                except Exception as exc:
                    last_error = str(exc)
            else:
                payload["feedback"] = None
                payload["grader_complete"] = True
                payload["grader_skipped"] = True
                payload["grader_skip_reason"] = last_error
                self._atomic_json(self._stage_path(payload["prompt_id"]), payload)
                return payload
            self._atomic_json(cache_path, feedback)
        payload["feedback"] = feedback
        payload["grader_complete"] = True
        payload.pop("grader_skipped", None)
        payload.pop("grader_skip_reason", None)
        self._atomic_json(self._stage_path(payload["prompt_id"]), payload)
        return payload

    @staticmethod
    def _parallel(fn, items: Sequence[Any], workers: int) -> List[Any]:
        results = []
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = [executor.submit(fn, item) for item in items]
            for future in as_completed(futures):
                results.append(future.result())
        return results

    def _frozen_state_fingerprint(self) -> str:
        memory = self.source_runner.memory_service
        memories = []
        for payload in memory._store.get_all():
            raw_metadata = payload.get("metadata")
            if hasattr(raw_metadata, "model_dump"):
                metadata = dict(raw_metadata.model_dump())
            elif isinstance(raw_metadata, dict):
                metadata = dict(raw_metadata)
            else:
                metadata = dict(getattr(raw_metadata, "__dict__", {}) or {})
            for volatile_key in ("last_used_at", "memory_time"):
                metadata.pop(volatile_key, None)
            memories.append({
                "id": str(payload.get("id") or ""),
                "memory": str(payload.get("memory") or ""),
                "metadata": metadata,
            })
        memories.sort(key=lambda item: item["id"])
        state: Dict[str, Any] = {
            "memories": memories,
            "live_index": {
                str(query): sorted(str(memory_id) for memory_id in memory_ids)
                for query, memory_ids in sorted(
                    (getattr(memory, "dict_memory", {}) or {}).items()
                )
            },
        }
        if hasattr(self.source_runner, "vpi"):
            state["critics"] = {
                str(region_id): critic.state_dict()
                for region_id, critic in sorted(
                    self.source_runner.vpi.critics.items()
                )
            }
        encoded = json.dumps(
            state,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        ).encode()
        return hashlib.sha256(encoded).hexdigest()

    def run(self) -> Dict[str, Any]:
        marker = self.run_dir / "COMMITTED.json"
        if marker.exists():
            return json.loads(marker.read_text(encoding="utf-8"))["metrics"]

        before = self._frozen_state_fingerprint()
        started = time.time()
        payloads: List[Dict[str, Any]] = []
        for offset in range(0, len(self.rows), self.batch_size):
            batch = self.rows[offset : offset + self.batch_size]
            actors = run_until_complete(
                self._actor,
                batch,
                workers=self.actor_workers,
                is_complete=lambda item: bool(
                    item.get("actor_complete")
                    and not item.get("actor_skipped")
                    and str(item.get("actor_response") or "").strip()
                ),
                item_id=lambda row: str(row["prompt_id"]),
                label=f"held-out actor split={self.split}",
            )
            payloads.extend(
                run_until_complete(
                    self._grade,
                    actors,
                    workers=self.grader_workers,
                    is_complete=lambda item: bool(
                        item.get("grader_complete")
                        and not item.get("grader_skipped")
                        and item.get("feedback") is not None
                    ),
                    item_id=lambda item: str(item["prompt_id"]),
                    label=f"held-out grader split={self.split}",
                )
            )
        after = self._frozen_state_fingerprint()
        if after != before:
            raise RuntimeError(
                "Held-out evaluation changed frozen memory/Q/critic state"
            )

        feedbacks = [
            payload["feedback"]
            for payload in payloads
            if payload.get("feedback") is not None
        ]
        metrics = {
            "split": self.split,
            "trajectories": len(payloads),
            "scored_trajectories": len(feedbacks),
            "grader_skipped": len(payloads) - len(feedbacks),
            "actor_skipped": sum(
                1 for payload in payloads if payload.get("actor_skipped")
            ),
            "mean_raw_score": (
                float(np.mean([item["raw_score"] for item in feedbacks]))
                if feedbacks else None
            ),
            "mean_clipped_score": (
                float(np.mean([item["clipped_score"] for item in feedbacks]))
                if feedbacks else None
            ),
            "axis_scores": {
                axis: (
                    float(np.mean(values))
                    if (values := [
                        item["axis_scores"][axis]
                        for item in feedbacks
                        if item["axis_scores"].get(axis) is not None
                    ])
                    else None
                )
                for axis in AXES
            },
            "retrieved_memory_count": sum(
                int(payload["retrieved_memory_count"]) for payload in payloads
            ),
            "q_text_generated": 0,
            "textual_td_generated": 0,
            "memory_writes": 0,
            "q_updates": 0,
            "critic_updates": 0,
            "q_text_visible_to_actor": self.include_q_text,
            "source_state_sha256_before": before,
            "source_state_sha256_after": after,
            "elapsed_seconds": time.time() - started,
        }
        self._atomic_json(marker, {
            "status": "COMMITTED",
            "frozen": True,
            "metrics": metrics,
        })
        with (self.run_dir / "heldout_metrics.jsonl").open(
            "a", encoding="utf-8"
        ) as handle:
            handle.write(json.dumps(metrics, ensure_ascii=False) + "\n")
        logger.info("HealthBench held-out evaluation complete metrics=%s", metrics)
        return metrics
