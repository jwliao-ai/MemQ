"""Pure dense-RAG runtime-learning runner for HealthBench Hard.

This baseline mirrors LLB's ``rag_no_reflection`` behavior: only validated
successful raw trajectories are stored, failed episodes are ignored, and the
actor receives dense Top-3 memories directly.  It deliberately has no
reflection, Q_TEXT, TD, critic, reranker, or TextGrad path.
"""

from __future__ import annotations

import hashlib
import json
import logging
import random
import threading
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
    serialize_conversation,
    parse_grader_response,
)

logger = logging.getLogger(__name__)


RAG_OUTCOME_REFLECTION_SYSTEM = """
You are reviewing your own historical medical-assistant response after receiving
numeric outcome feedback. Treat every supplied score as authoritative. Infer
only causes supported by the visible conversation and response. Never invent,
reconstruct, quote, or require hidden rubrics, grader explanations, evaluator
labels, or benchmark answers. Produce concise transferable guidance for a future
assistant. Return plain text with exactly the headings WHAT_WORKED,
WHAT_TO_IMPROVE, and TRANSFER. Use conditional IF/THEN rules in TRANSFER.
""".strip()


def rag_outcome_reflection_prompt(payload: Dict[str, Any]) -> str:
    feedback = dict(payload["feedback"])
    outcome = {
        "clipped_score": float(feedback["clipped_score"]),
        "axis_scores": dict(feedback.get("axis_scores") or {}),
    }
    return f"""Historical conversation:
{payload['query']}

Historical response:
{payload['actor_response']}

Authoritative historical outcome scores:
{json.dumps(outcome, ensure_ascii=False, indent=2)}

WHAT_WORKED should identify visible practices supported by relatively strong
non-null axes. WHAT_TO_IMPROVE should identify visible shortcomings associated
with relatively weak non-null axes; explicitly say UNCERTAIN when the numeric
score does not reveal a defensible cause. Null axes are ungraded, not failures.
Do not mention or speculate about hidden grading criteria."""


class RoundRobinLLM:
    """One logical provider spread evenly across independent API servers."""

    def __init__(self, providers: Sequence[Any]) -> None:
        self.providers = list(providers)
        if not self.providers:
            raise ValueError("RoundRobinLLM requires at least one provider")
        self.model = self.providers[0].model
        self._next = 0
        self._lock = threading.Lock()

    def generate(self, messages, **kwargs):
        with self._lock:
            provider = self.providers[self._next % len(self.providers)]
            self._next += 1
        return provider.generate(messages, **kwargs)


class HealthBenchRAGRunner:
    def __init__(
        self,
        *,
        memory_service: Any,
        actor_provider: Any,
        grader_provider: Any,
        data_path: str,
        run_dir: str | Path,
        num_epochs: int,
        batch_size: int,
        actor_max_inflight: int,
        grader_max_inflight: int,
        success_threshold: float,
        seed: int,
        grader_model: str,
        expected_count: int = 600,
        store_all_trajectories: bool = False,
        best_memory_per_query: bool = False,
        actor_temperature: float = 0.0,
        disable_actor_thinking: bool = False,
    ) -> None:
        if int(batch_size) != 100:
            raise ValueError("HealthBench RAG task batch_size must be exactly 100")
        self.rows = load_healthbench(data_path, expected_count=int(expected_count))
        self.memory_service = memory_service
        self.actor_provider = actor_provider
        self.grader_provider = grader_provider
        self.num_epochs = int(num_epochs)
        self.batch_size = int(batch_size)
        self.actor_workers = int(actor_max_inflight)
        self.grader_workers = int(grader_max_inflight)
        self.success_threshold = float(success_threshold)
        self.store_all_trajectories = bool(store_all_trajectories)
        self.best_memory_per_query = bool(best_memory_per_query)
        self.actor_temperature = float(actor_temperature)
        self.disable_actor_thinking = bool(disable_actor_thinking)
        self.seed = int(seed)
        self.grader_model = grader_model
        self.run_dir = Path(run_dir)
        self.stage_dir = self.run_dir / "stages"
        self.checkpoint_dir = self.run_dir / "checkpoints"
        self.grader_cache_dir = self.run_dir / "grader_cache"
        for path in (self.stage_dir, self.checkpoint_dir, self.grader_cache_dir):
            path.mkdir(parents=True, exist_ok=True)
        self._restore_latest_epoch()

    @staticmethod
    def _provider_usage(provider: Any) -> Dict[str, int]:
        snapshot = getattr(provider, "usage_snapshot", None)
        if not callable(snapshot):
            return {}
        return {
            str(key): int(value)
            for key, value in snapshot().items()
            if isinstance(value, (int, float))
        }

    def _token_usage_snapshot(self) -> Dict[str, Dict[str, int]]:
        return {
            "actor": self._provider_usage(self.actor_provider),
            "grader": self._provider_usage(self.grader_provider),
            "memory": self._provider_usage(self.memory_service.llm_provider),
            "embedding": self._provider_usage(
                self.memory_service.embedding_provider
            ),
        }

    @staticmethod
    def _token_usage_delta(
        before: Dict[str, Dict[str, int]],
        after: Dict[str, Dict[str, int]],
    ) -> Dict[str, Any]:
        roles: Dict[str, Dict[str, int]] = {}
        for role, current in after.items():
            previous = before.get(role, {})
            roles[role] = {
                key: int(value) - int(previous.get(key, 0))
                for key, value in current.items()
            }
        return {
            "by_role": roles,
            "llm_total_tokens": sum(
                payload.get("total_tokens", 0)
                for role, payload in roles.items()
                if role != "embedding"
            ),
            "embedding_total_tokens": roles.get("embedding", {}).get(
                "total_tokens", 0
            ),
        }

    @staticmethod
    def _safe_name(value: str) -> str:
        return hashlib.sha256(value.encode()).hexdigest()

    @staticmethod
    def _atomic_json(path: Path, payload: Dict[str, Any]) -> None:
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2))
        temporary.replace(path)

    def _stage_path(self, epoch: int, prompt_id: str) -> Path:
        path = self.stage_dir / f"epoch_{epoch}"
        path.mkdir(parents=True, exist_ok=True)
        return path / f"{self._safe_name(prompt_id)}.json"

    def _committed_epochs(self) -> List[int]:
        result = []
        for path in self.checkpoint_dir.glob("epoch_*/COMMITTED.json"):
            try:
                result.append(int(path.parent.name.split("_")[-1]))
            except ValueError:
                continue
        return sorted(result)

    def _committed_batches(self, *, after_epoch: int = 0) -> List[tuple[int, int, Path]]:
        result: List[tuple[int, int, Path]] = []
        for path in self.checkpoint_dir.glob("epoch_*/batch_*/COMMITTED.json"):
            try:
                epoch = int(path.parents[1].name.split("_")[-1])
                batch = int(path.parent.name.split("_")[-1])
            except ValueError:
                continue
            if epoch > after_epoch:
                result.append((epoch, batch, path))
        return sorted(result)

    def _restore_latest_epoch(self) -> None:
        committed = self._committed_epochs()
        last_epoch = committed[-1] if committed else 0
        batches = self._committed_batches(after_epoch=last_epoch)
        if batches:
            epoch, batch, marker_path = batches[-1]
            marker = json.loads(marker_path.read_text())
            completed = marker.get("completed_prompt_ids", [])
            if len(completed) != self.batch_size or len(set(completed)) != self.batch_size:
                raise ValueError(f"Incomplete HealthBench batch checkpoint: {marker_path}")
            self.start_epoch = epoch
            self.start_batch = batch + 1
        elif last_epoch:
            marker = json.loads(
                (
                    self.checkpoint_dir
                    / f"epoch_{last_epoch}"
                    / "COMMITTED.json"
                ).read_text()
            )
            self.start_epoch = last_epoch + 1
            self.start_batch = 1
        else:
            self.start_epoch = 1
            self.start_batch = 1
            return
        self.memory_service.load_checkpoint_snapshot(marker["memory_snapshot"])
        logger.info(
            "Resumed HealthBench RAG at epoch=%s batch=%s",
            self.start_epoch,
            self.start_batch,
        )

    def _retrieve(self, query: str) -> List[Dict[str, Any]]:
        result = self.memory_service.retrieve_query(
            task_description=query,
            k=3,
            threshold=0.0,
        )
        if isinstance(result, tuple):
            result = result[0]
        selected = list(result.get("selected") or []) if isinstance(result, dict) else []
        return selected[:3]

    def _is_success(self, payload: Dict[str, Any]) -> bool:
        """Use the shared inclusive positive-learning boundary."""
        return (
            float(payload["feedback"]["clipped_score"]) >= self.success_threshold
        )

    def _memory_context(self, memories: Sequence[Dict[str, Any]]) -> str:
        if not memories:
            return ""
        lines = [
            "[Retrieved Memory Context]",
            (
                "Use these historical responses as fallible medical evidence."
                if bool(getattr(self, "store_all_trajectories", False))
                else "Use these historical successful responses as fallible medical evidence."
            ),
        ]
        for index, memory in enumerate(memories, start=1):
            content = str(
                (memory.get("metadata") or {}).get("full_content")
                or memory.get("content")
                or ""
            ).strip()
            if content:
                lines.append(f"\n[MEMORY {index}]\n{content}")
        return "\n".join(lines)

    def _actor(self, row: Dict[str, Any], epoch: int) -> Dict[str, Any]:
        prompt_id = str(row["prompt_id"])
        path = self._stage_path(epoch, prompt_id)
        if path.exists():
            payload = json.loads(path.read_text())
            if (
                payload.get("actor_complete")
                and not payload.get("actor_skipped")
                and str(payload.get("actor_response") or "").strip()
            ):
                return payload
        query = serialize_conversation(row["prompt"])
        memories = self._retrieve(query)
        context = self._memory_context(memories)
        messages = build_healthbench_actor_messages(
            row["prompt"], memory_context=context
        )
        actor_seed = int(hashlib.sha256(
            f"{self.seed}:{epoch}:{prompt_id}".encode()
        ).hexdigest()[:8], 16) % 2_147_483_647
        answer = self.actor_provider.generate(
            messages,
            temperature=self.actor_temperature,
            seed=actor_seed,
            extra_body={
                "chat_template_kwargs": {
                    "enable_thinking": not self.disable_actor_thinking
                }
            },
        )
        payload = {
            "epoch": epoch,
            "prompt_id": prompt_id,
            "conversation": row["prompt"],
            "rubrics": row["rubrics"],
            "example_tags": row.get("example_tags", []),
            "query": query,
            "actor_response": answer,
            "actor_seed": actor_seed,
            "retrieved_memory_ids": [item.get("memory_id") for item in memories],
            "retrieved_memory_count": len(memories),
            "actor_complete": True,
        }
        self._atomic_json(path, payload)
        return payload

    def _actor_failure(
        self, row: Dict[str, Any], epoch: int, error: Exception
    ) -> Dict[str, Any]:
        """Persist one failed task without aborting the other BFCL-style futures."""
        prompt_id = str(row["prompt_id"])
        payload = {
            "epoch": epoch,
            "prompt_id": prompt_id,
            "conversation": row["prompt"],
            "rubrics": row["rubrics"],
            "example_tags": row.get("example_tags", []),
            "query": serialize_conversation(row["prompt"]),
            "actor_response": "",
            "retrieved_memory_ids": [],
            "retrieved_memory_count": 0,
            "actor_complete": False,
            "actor_skipped": True,
            "actor_skip_reason": str(error),
        }
        self._atomic_json(self._stage_path(epoch, prompt_id), payload)
        logger.error(
            "HealthBench actor task failed; continuing batch prompt_id=%s: %s",
            prompt_id,
            error,
        )
        return payload

    def _grade(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        if payload.get("actor_skipped"):
            payload["feedback"] = None
            payload["grader_complete"] = True
            payload["grader_skipped"] = True
            payload["grader_skip_reason"] = "actor_skipped"
            self._atomic_json(
                self._stage_path(payload["epoch"], payload["prompt_id"]), payload
            )
            return payload
        if payload.get("grader_complete") and payload.get("feedback") is not None:
            if payload.get("grader_skipped"):
                payload.pop("grader_skipped", None)
                payload.pop("grader_skip_reason", None)
                self._atomic_json(
                    self._stage_path(payload["epoch"], payload["prompt_id"]), payload
                )
            return payload
        answer_hash = hashlib.sha256(payload["actor_response"].encode()).hexdigest()
        key = hashlib.sha256(
            (payload["prompt_id"] + answer_hash + self.grader_model + grader_prompt_hash()).encode()
        ).hexdigest()
        cache_path = self.grader_cache_dir / f"{key}.json"
        if cache_path.exists():
            feedback = json.loads(cache_path.read_text())
        else:
            prompt = batched_grader_prompt(
                payload["conversation"], payload["actor_response"], payload["rubrics"]
            )
            last_error = ""
            for _ in range(3):
                response = self.grader_provider.generate(
                    [
                        {"role": "system", "content": BATCHED_GRADER_SYSTEM},
                        {"role": "user", "content": prompt + (
                            f"\nPrevious output was invalid: {last_error}" if last_error else ""
                        )},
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
                # A malformed grader response is a per-task scoring failure, not
                # a reason to discard the other 99 completed trajectories.
                payload["feedback"] = None
                payload["grader_complete"] = True
                payload["grader_skipped"] = True
                payload["grader_skip_reason"] = last_error
                self._atomic_json(self._stage_path(payload["epoch"], payload["prompt_id"]), payload)
                logger.warning(
                    "Skipping HealthBench RAG grader failure for prompt_id=%s after 3 attempts: %s",
                    payload["prompt_id"],
                    last_error,
                )
                return payload
            self._atomic_json(cache_path, feedback)
        payload["feedback"] = feedback
        payload["grader_complete"] = True
        payload.pop("grader_skipped", None)
        payload.pop("grader_skip_reason", None)
        self._atomic_json(self._stage_path(payload["epoch"], payload["prompt_id"]), payload)
        return payload

    def _grader_failure(
        self, payload: Dict[str, Any], error: Exception
    ) -> Dict[str, Any]:
        payload["feedback"] = None
        payload["grader_complete"] = False
        payload["grader_skipped"] = True
        payload["grader_skip_reason"] = str(error)
        self._atomic_json(
            self._stage_path(payload["epoch"], payload["prompt_id"]), payload
        )
        logger.error(
            "HealthBench grader task failed; continuing batch prompt_id=%s: %s",
            payload["prompt_id"],
            error,
        )
        return payload

    @staticmethod
    def _parallel(
        fn,
        items: Sequence[Any],
        workers: int,
        error_handler=None,
    ) -> List[Any]:
        # Keep post-request memory writes deterministic despite parallel I/O.
        results: List[Any] = [None] * len(items)
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(fn, item): (index, item)
                for index, item in enumerate(items)
            }
            for future in as_completed(futures):
                index, item = futures[future]
                try:
                    results[index] = future.result()
                except Exception as error:
                    if error_handler is None:
                        raise
                    results[index] = error_handler(item, error)
        return results

    def _write_success_memories(self, payloads: Sequence[Dict[str, Any]], epoch: int) -> Dict[str, str | None]:
        accepted = (
            list(payloads)
            if bool(getattr(self, "store_all_trajectories", False))
            else [payload for payload in payloads if self._is_success(payload)]
        )
        if not accepted:
            return {str(payload["prompt_id"]): None for payload in payloads}
        prior_live_ids = {}
        if bool(getattr(self, "best_memory_per_query", False)):
            prior_live_ids = {
                str(payload["query"]): list(
                    getattr(self.memory_service, "dict_memory", {}).get(
                        str(payload["query"]), []
                    )
                )
                for payload in accepted
            }
        metadata = [
            {
                "source_benchmark": "healthbench_hard_indomain",
                "phase": "train",
                "epoch": int(epoch),
                "task_id": str(payload["prompt_id"]),
                "raw_score": float(payload["feedback"]["raw_score"]),
                "clipped_score": float(payload["feedback"]["clipped_score"]),
                "normalized_reward": float(payload["feedback"]["normalized_score"]),
                "axis_scores": payload["feedback"]["axis_scores"],
                "success": self._is_success(payload),
                "memory_kind": (
                    "raw_trajectory"
                    if bool(getattr(self, "store_all_trajectories", False))
                    else "raw_successful_trajectory"
                ),
            }
            for payload in accepted
        ]
        result = self.memory_service.add_memories(
            task_descriptions=[payload["query"] for payload in accepted],
            trajectories=[payload["actor_response"] for payload in accepted],
            successes=[True] * len(accepted),
            retrieved_memory_ids_list=[payload["retrieved_memory_ids"] for payload in accepted],
            metadatas=metadata,
        )
        mapping = {str(payload["prompt_id"]): None for payload in payloads}
        if not isinstance(result, list):
            raise RuntimeError("HealthBench RAG memory write did not return a result list")
        if len(result) != len(accepted):
            raise RuntimeError(
                "HealthBench RAG memory write returned a misaligned result list"
            )
        for payload, (_, memory_id) in zip(accepted, result, strict=True):
            mapping[str(payload["prompt_id"])] = memory_id
            if bool(getattr(self, "best_memory_per_query", False)) and memory_id is not None:
                query = str(payload["query"])
                candidate_ids = [
                    *prior_live_ids.get(query, []),
                    str(memory_id),
                ]

                def rank(candidate_id: str) -> tuple[float, int]:
                    stored = self.memory_service._store.get(str(candidate_id)) or {}
                    metadata = dict(stored.get("metadata") or {})
                    return (
                        float(metadata.get("clipped_score", 0.0) or 0.0),
                        int(metadata.get("epoch", 0) or 0),
                    )

                best_id = max(dict.fromkeys(candidate_ids), key=rank)
                self.memory_service.dict_memory[query] = [str(best_id)]
        return mapping

    def _commit_epoch(self, epoch: int, metrics: Dict[str, Any]) -> None:
        epoch_dir = self.checkpoint_dir / f"epoch_{epoch}"
        epoch_dir.mkdir(parents=True, exist_ok=True)
        checkpoint_id = epoch * 1000
        self.memory_service.save_checkpoint_snapshot(str(epoch_dir), str(checkpoint_id))
        memory_snapshot = epoch_dir / "snapshot" / str(checkpoint_id)
        self._atomic_json(epoch_dir / "COMMITTED.json", {
            "epoch": epoch,
            "memory_snapshot": str(memory_snapshot),
            "metrics": metrics,
        })

    def _commit_batch(
        self,
        *,
        epoch: int,
        batch_index: int,
        prompt_ids: Sequence[str],
        stats: Dict[str, Any],
    ) -> None:
        completed = [str(prompt_id) for prompt_id in prompt_ids]
        if len(completed) != self.batch_size or len(set(completed)) != self.batch_size:
            raise ValueError(
                f"HealthBench batch commit requires {self.batch_size} unique prompts"
            )
        batch_dir = (
            self.checkpoint_dir / f"epoch_{epoch}" / f"batch_{batch_index}"
        )
        batch_dir.mkdir(parents=True, exist_ok=True)
        checkpoint_id = epoch * 1000 + batch_index
        self.memory_service.save_checkpoint_snapshot(
            str(batch_dir), str(checkpoint_id)
        )
        self._atomic_json(
            batch_dir / "COMMITTED.json",
            {
                "epoch": epoch,
                "batch": batch_index,
                "completed_prompt_ids": sorted(completed),
                "memory_snapshot": str(
                    batch_dir / "snapshot" / str(checkpoint_id)
                ),
                "stats": stats,
            },
        )

    def _epoch_batch_stats(self, epoch: int) -> List[Dict[str, Any]]:
        records = []
        for _, _, marker in self._committed_batches(after_epoch=epoch - 1):
            if marker.parents[1].name != f"epoch_{epoch}":
                continue
            records.append(dict(json.loads(marker.read_text()).get("stats") or {}))
        return records

    @staticmethod
    def _merge_token_usage(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        roles: Dict[str, Dict[str, int]] = {}
        for record in records:
            for role, payload in (
                (record.get("token_usage") or {}).get("by_role") or {}
            ).items():
                target = roles.setdefault(str(role), {})
                for key, value in payload.items():
                    if isinstance(value, (int, float)):
                        target[str(key)] = target.get(str(key), 0) + int(value)
        return {
            "by_role": roles,
            "llm_total_tokens": sum(
                payload.get("total_tokens", 0)
                for role, payload in roles.items()
                if role != "embedding"
            ),
            "embedding_total_tokens": roles.get("embedding", {}).get(
                "total_tokens", 0
            ),
        }

    def run(self) -> None:
        for epoch in range(self.start_epoch, self.num_epochs + 1):
            started = time.time()
            rows = list(self.rows)
            random.Random(self.seed + epoch).shuffle(rows)
            epoch_payloads: List[Dict[str, Any]] = []
            for offset in range(0, len(rows), self.batch_size):
                batch = rows[offset : offset + self.batch_size]
                batch_index = offset // self.batch_size + 1
                if epoch == self.start_epoch and batch_index < self.start_batch:
                    epoch_payloads.extend(
                        json.loads(
                            self._stage_path(epoch, str(row["prompt_id"])).read_text()
                        )
                        for row in batch
                    )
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
                    label=f"RAG actor epoch={epoch} batch={batch_index}",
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
                    label=f"RAG grader epoch={epoch} batch={batch_index}",
                    error_handler=self._grader_failure,
                )
                gradable = [item for item in graded if item.get("feedback") is not None]
                memory_ids = self._write_success_memories(gradable, epoch)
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
                    "HealthBench RAG epoch=%s batch=%s trajectories=%s memories_written=%s",
                    epoch,
                    offset // self.batch_size + 1,
                    len(graded),
                    sum(item["memory_written"] for item in graded),
                )
            feedbacks = [
                payload["feedback"]
                for payload in epoch_payloads
                if payload.get("feedback") is not None
            ]
            token_usage_after = self._token_usage_snapshot()
            batch_stats = self._epoch_batch_stats(epoch)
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
                "axis_scores": {
                    axis: (float(np.mean(values)) if (values := [
                        x["axis_scores"][axis]
                        for x in feedbacks if x["axis_scores"].get(axis) is not None
                    ]) else None)
                    for axis in AXES
                },
                "memories_written": sum(
                    item["memory_written"] for item in epoch_payloads
                ),
                "outcome_reflections_generated": sum(
                    bool(item.get("outcome_reflection_complete"))
                    for item in epoch_payloads
                ),
                "outcome_reflection_skipped": sum(
                    bool(item.get("outcome_reflection_error"))
                    for item in epoch_payloads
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
            logger.info("HealthBench RAG epoch=%s complete metrics=%s", epoch, metrics)


class HealthBenchRAGOutcomeRunner(HealthBenchRAGRunner):
    """Dense Top-3 RAG with actor-visible historical scores and optional reflection."""

    def __init__(
        self,
        *,
        actor_memory_mode: str,
        reflection_provider: Any,
        reflection_max_inflight: int,
        **kwargs,
    ) -> None:
        mode = str(actor_memory_mode).strip().lower()
        if mode not in {"scores_only", "scores_reflection"}:
            raise ValueError(
                "HealthBench outcome RAG mode must be scores_only or scores_reflection"
            )
        self.actor_memory_mode = mode
        self.reflection_provider = reflection_provider
        self.reflection_workers = int(reflection_max_inflight)
        if mode == "scores_reflection" and reflection_provider is None:
            raise ValueError("scores_reflection requires a reflection provider")
        super().__init__(**kwargs)

    def _memory_context(self, memories: Sequence[Dict[str, Any]]) -> str:
        if not memories:
            return ""
        lines = [
            "[Retrieved Memory Context]",
            "Use historical scores only to judge the reliability of each fallible "
            "response. They are not scores for the current query.",
        ]
        for index, memory in enumerate(memories, start=1):
            metadata = dict(memory.get("metadata") or {})
            content = str(
                metadata.get("full_content") or memory.get("content") or ""
            ).strip()
            outcome = {
                "clipped_score": metadata.get("clipped_score"),
                "axis_scores": dict(metadata.get("axis_scores") or {}),
            }
            block = (
                f"\n[MEMORY {index}]\nHISTORICAL_OUTCOME:\n"
                f"{json.dumps(outcome, ensure_ascii=False, indent=2)}\n\n"
                f"HISTORICAL_RESPONSE:\n{content}"
            )
            if self.actor_memory_mode == "scores_reflection":
                reflection = str(metadata.get("outcome_reflection") or "").strip()
                if reflection:
                    block += (
                        "\n\nOUTCOME_CONDITIONED_SELF_REFLECTION:\n" + reflection
                    )
            lines.append(block)
        return "\n".join(lines)

    def _generate_outcome_reflection(self, payload: Dict[str, Any]) -> str:
        return str(self.reflection_provider.generate(
            [
                {"role": "system", "content": RAG_OUTCOME_REFLECTION_SYSTEM},
                {"role": "user", "content": rag_outcome_reflection_prompt(payload)},
            ],
            temperature=0.0,
            max_tokens=2048,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )).strip()

    def _prepare_reflections(
        self,
        accepted: Sequence[Dict[str, Any]],
        *,
        epoch: int,
    ) -> List[Dict[str, Any]]:
        if self.actor_memory_mode != "scores_reflection":
            return list(accepted)
        pending = [
            payload for payload in accepted
            if not str(payload.get("outcome_reflection") or "").strip()
        ]
        workers = min(self.reflection_workers, max(1, len(pending)))
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(self._generate_outcome_reflection, payload): payload
                for payload in pending
            }
            for future in as_completed(futures):
                payload = futures[future]
                try:
                    reflection = future.result()
                    if not reflection:
                        raise ValueError("empty outcome reflection")
                    payload["outcome_reflection"] = reflection
                    payload["outcome_reflection_complete"] = True
                    payload.pop("outcome_reflection_error", None)
                except Exception as error:
                    payload["outcome_reflection_complete"] = False
                    payload["outcome_reflection_error"] = str(error)
                    logger.warning(
                        "Skipping RAG memory after reflection failure prompt_id=%s: %s",
                        payload.get("prompt_id"),
                        error,
                    )
                self._atomic_json(
                    self._stage_path(epoch, str(payload["prompt_id"])), payload
                )
        return [
            payload for payload in accepted
            if str(payload.get("outcome_reflection") or "").strip()
        ]

    def _write_success_memories(
        self,
        payloads: Sequence[Dict[str, Any]],
        epoch: int,
    ) -> Dict[str, str | None]:
        accepted = [payload for payload in payloads if self._is_success(payload)]
        if self.actor_memory_mode == "scores_reflection":
            accepted = self._prepare_reflections(accepted, epoch=epoch)
        if not accepted:
            return {str(payload["prompt_id"]): None for payload in payloads}
        metadata = []
        for payload in accepted:
            feedback = dict(payload["feedback"])
            metadata.append({
                "source_benchmark": "healthbench_hard_indomain",
                "phase": "train",
                "epoch": int(epoch),
                "task_id": str(payload["prompt_id"]),
                "raw_score": float(feedback["raw_score"]),
                "clipped_score": float(feedback["clipped_score"]),
                "normalized_reward": float(feedback["normalized_score"]),
                "axis_scores": dict(feedback.get("axis_scores") or {}),
                "success": True,
                "memory_kind": (
                    "raw_successful_trajectory_with_scores_and_reflection"
                    if self.actor_memory_mode == "scores_reflection"
                    else "raw_successful_trajectory_with_scores"
                ),
                "outcome_reflection": str(
                    payload.get("outcome_reflection") or ""
                ).strip(),
                "rubric_visible_to_reflection": False,
            })
        result = self.memory_service.add_memories(
            task_descriptions=[payload["query"] for payload in accepted],
            trajectories=[payload["actor_response"] for payload in accepted],
            successes=[True] * len(accepted),
            retrieved_memory_ids_list=[
                payload["retrieved_memory_ids"] for payload in accepted
            ],
            metadatas=metadata,
        )
        mapping = {str(payload["prompt_id"]): None for payload in payloads}
        if not isinstance(result, list) or len(result) != len(accepted):
            raise RuntimeError(
                "HealthBench outcome RAG memory write returned misaligned results"
            )
        for payload, (_, memory_id) in zip(accepted, result, strict=True):
            mapping[str(payload["prompt_id"])] = memory_id
        return mapping
