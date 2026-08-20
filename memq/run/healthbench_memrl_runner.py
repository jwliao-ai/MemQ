"""Continuous-reward MemRL baseline for HealthBench Hard."""

from __future__ import annotations

import json
import logging
import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Sequence

import numpy as np
from memq.run.healthbench_retry import run_until_complete

from memq.healthbench import AXES

from .healthbench_rag_runner import HealthBenchRAGRunner

logger = logging.getLogger(__name__)


class HealthBenchMemRLRunner(HealthBenchRAGRunner):
    """LLB-style MemRL with procedural successes and adjustment reflections.

    Successful HealthBench trajectories are stored as a reusable summary plus
    their complete response.  Failed trajectories retain both their complete
    response and an AdjustmentUpdater reflection.
    The numeric Q update still uses the continuous normalized reward.
    """

    def __init__(self, *, answer_only_memory: bool = False, **kwargs: Any) -> None:
        self.answer_only_memory = bool(answer_only_memory)
        super().__init__(**kwargs)

    def _memory_context(self, memories: Sequence[Dict[str, Any]]) -> str:
        if not memories:
            return ""
        if bool(getattr(self, "answer_only_memory", False)):
            lines = [
                "[Retrieved Memory Context]",
                "Use these historical responses as fallible medical evidence.",
            ]
            for index, memory in enumerate(memories, start=1):
                metadata = dict(memory.get("metadata") or {})
                content = str(
                    metadata.get("raw_answer")
                    or metadata.get("full_content")
                    or memory.get("content")
                    or ""
                ).strip()
                if content:
                    lines.append(f"\n[HISTORICAL RESPONSE {index}]\n{content}")
            return "\n".join(lines)
        lines = [
            "[Retrieved Memory Context]",
            "Successful responses are fallible medical evidence. Failure reflections "
            "are cautionary lessons: use them to avoid the described approach, not as "
            "answers or medical evidence.",
        ]
        for index, memory in enumerate(memories, start=1):
            metadata = dict(memory.get("metadata") or {})
            content = str(
                metadata.get("full_content") or memory.get("content") or ""
            ).strip()
            if not content:
                continue
            kind = (
                "FAILURE REFLECTION"
                if metadata.get("source_detail") == "reflection"
                or metadata.get("memory_kind") == "failure_reflection"
                else "SUCCESSFUL RESPONSE"
            )
            lines.append(f"\n[{kind} {index}]\n{content}")
        return "\n".join(lines)

    def _write_memories(
        self,
        payloads: Sequence[Dict[str, Any]],
        epoch: int,
    ) -> Dict[str, str | None]:
        """Mirror LLB AdjustmentUpdater for HealthBench failures."""
        successes = [
            float(payload["feedback"]["clipped_score"]) >= self.success_threshold
            for payload in payloads
        ]
        metadata = []
        for payload, success in zip(payloads, successes, strict=True):
            feedback = payload["feedback"]
            item_metadata = {
                "source_benchmark": "healthbench_hard_indomain",
                "phase": "train",
                "epoch": int(epoch),
                "task_id": str(payload["prompt_id"]),
                "raw_score": float(feedback["raw_score"]),
                "clipped_score": float(feedback["clipped_score"]),
                "normalized_reward": float(feedback["normalized_score"]),
                "axis_scores": feedback["axis_scores"],
                "success": success,
                "memory_kind": (
                    "raw_answer"
                    if bool(getattr(self, "answer_only_memory", False))
                    else (
                        "raw_successful_trajectory"
                        if success
                        else "failure_reflection"
                    )
                ),
            }
            if bool(getattr(self, "answer_only_memory", False)):
                item_metadata["raw_answer"] = str(payload["actor_response"])
            metadata.append(item_metadata)
        result = self.memory_service.add_memories(
            task_descriptions=[payload["query"] for payload in payloads],
            trajectories=[payload["actor_response"] for payload in payloads],
            successes=successes,
            retrieved_memory_ids_list=[
                payload["retrieved_memory_ids"] for payload in payloads
            ],
            metadatas=metadata,
        )
        if not isinstance(result, list) or len(result) != len(payloads):
            raise RuntimeError("HealthBench MemRL reflection write returned misaligned results")
        mapping = {}
        for payload, (_, memory_id) in zip(payloads, result, strict=True):
            mapping[str(payload["prompt_id"])] = memory_id
        return mapping

    def _update_retrieved_values(
        self, payloads: Sequence[Dict[str, Any]],
    ) -> int:
        jobs = [
            (str(memory_id), float(payload["feedback"]["normalized_score"]))
            for payload in payloads
            for memory_id in payload.get("retrieved_memory_ids", [])
            if memory_id
        ]
        if not jobs:
            return 0
        updated = 0
        workers = min(self.actor_workers, len(jobs))
        with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
            futures = {
                executor.submit(self.memory_service.update_value, memory_id, reward): memory_id
                for memory_id, reward in jobs
            }
            for future in as_completed(futures):
                try:
                    if future.result() is not None:
                        updated += 1
                except Exception:
                    logger.warning(
                        "MemRL Q update failed for memory_id=%s",
                        futures[future],
                        exc_info=True,
                    )
        self.memory_service._update_q_max()
        return updated

    def run(self) -> None:
        for epoch in range(self.start_epoch, self.num_epochs + 1):
            started = time.time()
            rows = list(self.rows)
            random.Random(self.seed + epoch).shuffle(rows)
            epoch_payloads: List[Dict[str, Any]] = []
            q_updates = 0
            for offset in range(0, len(rows), self.batch_size):
                batch = rows[offset : offset + self.batch_size]
                batch_index = offset // self.batch_size + 1
                if epoch == self.start_epoch and batch_index < self.start_batch:
                    prior = [
                        json.loads(
                            self._stage_path(epoch, str(row["prompt_id"])).read_text()
                        )
                        for row in batch
                    ]
                    epoch_payloads.extend(prior)
                    continue
                batch_started = time.time()
                token_usage_before = self._token_usage_snapshot()
                actors = run_until_complete(
                    lambda row: self._actor(row, epoch),
                    batch,
                    workers=self.actor_workers,
                    is_complete=lambda item: bool(
                        item.get("actor_complete")
                        and not item.get("actor_skipped")
                        and str(item.get("actor_response") or "").strip()
                    ),
                    item_id=lambda row: str(row["prompt_id"]),
                    label=f"MemRL actor epoch={epoch} batch={batch_index}",
                    error_handler=lambda row, error: self._actor_failure(
                        row, epoch, error
                    ),
                )
                graded = run_until_complete(
                    self._grade,
                    actors,
                    workers=self.grader_workers,
                    is_complete=lambda item: bool(
                        item.get("grader_complete")
                        and not item.get("grader_skipped")
                        and item.get("feedback") is not None
                    ),
                    item_id=lambda item: str(item["prompt_id"]),
                    label=f"MemRL grader epoch={epoch} batch={batch_index}",
                    error_handler=self._grader_failure,
                )
                gradable = [
                    payload for payload in graded if payload.get("feedback") is not None
                ]
                batch_q_updates = self._update_retrieved_values(gradable)
                q_updates += batch_q_updates
                memory_ids = self._write_memories(gradable, epoch)
                for payload in graded:
                    payload["memory_id"] = memory_ids.get(str(payload["prompt_id"]))
                    payload["memory_written"] = payload["memory_id"] is not None
                    self._atomic_json(
                        self._stage_path(epoch, payload["prompt_id"]), payload
                    )
                token_usage_after = self._token_usage_snapshot()
                self._commit_batch(
                    epoch=epoch,
                    batch_index=batch_index,
                    prompt_ids=[payload["prompt_id"] for payload in graded],
                    stats={
                        "batch_elapsed_seconds": time.time() - batch_started,
                        "q_updates": batch_q_updates,
                        "actor_skipped": sum(
                            bool(payload.get("actor_skipped")) for payload in graded
                        ),
                        "actor_skip_prompt_ids": [
                            str(payload["prompt_id"])
                            for payload in graded
                            if payload.get("actor_skipped")
                        ],
                        "grader_skipped": sum(
                            payload.get("feedback") is None for payload in graded
                        ),
                        "grader_skip_prompt_ids": [
                            str(payload["prompt_id"])
                            for payload in graded
                            if payload.get("feedback") is None
                        ],
                        "token_usage": self._token_usage_delta(
                            token_usage_before, token_usage_after
                        ),
                    },
                )
                epoch_payloads.extend(graded)
                logger.info(
                    "HealthBench MemRL epoch=%s batch=%s trajectories=%s q_updates=%s memories_written=%s",
                    epoch,
                    offset // self.batch_size + 1,
                    len(graded),
                    q_updates,
                    sum(item["memory_written"] for item in graded),
                )
            feedbacks = [
                payload["feedback"]
                for payload in epoch_payloads
                if payload.get("feedback") is not None
            ]
            token_usage_after = self._token_usage_snapshot()
            batch_stats = self._epoch_batch_stats(epoch)
            q_updates = sum(int(item.get("q_updates", 0)) for item in batch_stats)
            metrics = {
                "epoch": epoch,
                "trajectories": len(epoch_payloads),
                "scored_trajectories": len(feedbacks),
                "grader_skipped": len(epoch_payloads) - len(feedbacks),
                "grader_skip_prompt_ids": [
                    str(payload["prompt_id"])
                    for payload in epoch_payloads
                    if payload.get("feedback") is None
                ],
                "actor_skipped": sum(
                    bool(payload.get("actor_skipped")) for payload in epoch_payloads
                ),
                "actor_skip_prompt_ids": [
                    str(payload["prompt_id"])
                    for payload in epoch_payloads
                    if payload.get("actor_skipped")
                ],
                "mean_raw_score": float(np.mean([x["raw_score"] for x in feedbacks])),
                "mean_clipped_score": float(np.mean([x["clipped_score"] for x in feedbacks])),
                "mean_normalized_reward": float(
                    np.mean([x["normalized_score"] for x in feedbacks])
                ),
                "axis_scores": {
                    axis: (float(np.mean(values)) if (values := [
                        x["axis_scores"][axis]
                        for x in feedbacks if x["axis_scores"].get(axis) is not None
                    ]) else None)
                    for axis in AXES
                },
                "q_updates": q_updates,
                "memories_written": sum(
                    item["memory_written"] for item in epoch_payloads
                ),
                "success_memories_written": sum(
                    item["memory_written"]
                    and item.get("feedback") is not None
                    and float(item["feedback"]["clipped_score"])
                    >= self.success_threshold
                    for item in epoch_payloads
                ),
                "failure_reflections_written": sum(
                    item["memory_written"]
                    and not bool(getattr(self, "answer_only_memory", False))
                    and item.get("feedback") is not None
                    and float(item["feedback"]["clipped_score"])
                    < self.success_threshold
                    for item in epoch_payloads
                ),
                "raw_answers_written": sum(
                    item["memory_written"]
                    and bool(getattr(self, "answer_only_memory", False))
                    for item in epoch_payloads
                ),
                "memory_mode": (
                    "raw_answer_only"
                    if bool(getattr(self, "answer_only_memory", False))
                    else "procedural_success_failure_reflection"
                ),
                "retrieved_memory_count": sum(
                    int(item["retrieved_memory_count"]) for item in epoch_payloads
                ),
                "elapsed_seconds": sum(
                    float(item.get("batch_elapsed_seconds", 0.0))
                    for item in batch_stats
                ),
                "token_usage": {
                    "epoch": self._merge_token_usage(batch_stats),
                    "cumulative": {
                        "by_role": token_usage_after,
                        "llm_total_tokens": sum(
                            payload.get("total_tokens", 0)
                            for role, payload in token_usage_after.items()
                            if role != "embedding"
                        ),
                        "embedding_total_tokens": token_usage_after.get(
                            "embedding", {}
                        ).get("total_tokens", 0),
                    },
                },
            }
            self._commit_epoch(epoch, metrics)
            with (self.run_dir / "epoch_metrics.jsonl").open("a") as handle:
                handle.write(json.dumps(metrics, ensure_ascii=False) + "\n")
            logger.info("HealthBench MemRL epoch=%s complete metrics=%s", epoch, metrics)
