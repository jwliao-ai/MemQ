"""Runtime-learning HealthBench Hard runner for textual VPI."""

from __future__ import annotations

import hashlib
import json
import logging
import random
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np

from memq.healthbench import (
    BATCHED_GRADER_SYSTEM,
    batched_grader_prompt,
    build_healthbench_actor_messages,
    calculate_feedback,
    grader_prompt_hash,
    load_healthbench,
    parse_grader_response,
    serialize_conversation,
)
from memq.vpi import VPIController
from memq.run.healthbench_retry import run_until_complete

logger = logging.getLogger(__name__)


class HealthBenchRunner:
    def __init__(
        self,
        *,
        memory_service: Any,
        actor_provider: Any,
        grader_provider: Any,
        critic_provider: Any,
        embedding_provider: Any,
        data_path: str,
        run_dir: str | Path,
        vpi_config: Any,
        num_epochs: int = 20,
        batch_size: int = 100,
        expected_count: int = 600,
        actor_max_inflight: int = 5,
        grader_max_inflight: int = 5,
        seed: int = 42,
        grader_model: str = "qwen3.5-27b",
        actor_include_q_text: bool = True,
        actor_temperature: float = 0.0,
        disable_actor_thinking: bool = False,
    ) -> None:
        if int(batch_size) != 100:
            raise ValueError("HealthBench VPI task batch_size must be exactly 100")
        self.rows = load_healthbench(data_path, expected_count=expected_count)
        self.memory_service = memory_service
        self.actor_provider = actor_provider
        self.grader_provider = grader_provider
        self.critic_provider = critic_provider
        self.embedding_provider = embedding_provider
        self.num_epochs = int(num_epochs)
        self.batch_size = int(batch_size)
        self.actor_workers = int(actor_max_inflight)
        self.grader_workers = int(grader_max_inflight)
        self.seed = int(seed)
        self.grader_model = grader_model
        self.actor_include_q_text = bool(actor_include_q_text)
        self.actor_temperature = float(actor_temperature)
        self.disable_actor_thinking = bool(disable_actor_thinking)
        self.actor_memory_mode = str(getattr(
            vpi_config, "healthbench_actor_memory_mode", "online"
        )).lower()
        if self.actor_memory_mode not in {"online", "frozen"}:
            raise ValueError(
                "vpi.healthbench_actor_memory_mode must be online or frozen"
            )
        self.actor_memory_snapshot_path = getattr(
            vpi_config, "healthbench_actor_memory_snapshot_path", None
        )
        self.frozen_refresh_q_text = bool(getattr(
            vpi_config, "healthbench_frozen_refresh_q_text", False
        ))
        self.frozen_fixed_retrieval = bool(getattr(
            vpi_config, "healthbench_frozen_fixed_retrieval", False
        ))
        self.exact_memory_pinning = bool(getattr(
            vpi_config, "healthbench_exact_memory_pinning", True
        ))
        self.memrl_live_retrieval = bool(getattr(
            vpi_config, "healthbench_memrl_live_retrieval", False
        ))
        if self.memrl_live_retrieval and self.exact_memory_pinning:
            raise ValueError(
                "healthbench_memrl_live_retrieval requires exact memory pinning off"
            )
        self.frozen_q_text_start_epoch = int(getattr(
            vpi_config, "healthbench_frozen_q_text_start_epoch", 1
        ))
        if self.frozen_refresh_q_text and self.actor_memory_mode != "frozen":
            raise ValueError(
                "healthbench_frozen_refresh_q_text requires frozen actor memory"
            )
        if self.frozen_refresh_q_text and not self.actor_include_q_text:
            raise ValueError(
                "healthbench_frozen_refresh_q_text requires actor Q_TEXT"
            )
        if self.frozen_fixed_retrieval and self.actor_memory_mode != "frozen":
            raise ValueError(
                "healthbench_frozen_fixed_retrieval requires frozen actor memory"
            )
        if self.frozen_q_text_start_epoch < 1:
            raise ValueError(
                "healthbench_frozen_q_text_start_epoch must be at least 1"
            )
        self.critic_learning_enabled = bool(getattr(
            vpi_config, "healthbench_critic_learning_enabled", True
        ))
        self.run_dir = Path(run_dir)
        self.stage_dir = self.run_dir / "stages"
        self.checkpoint_dir = self.run_dir / "checkpoints"
        self.grader_cache_dir = self.run_dir / "grader_cache"
        for path in (self.stage_dir, self.checkpoint_dir, self.grader_cache_dir):
            path.mkdir(parents=True, exist_ok=True)

        queries = [serialize_conversation(row["prompt"]) for row in self.rows]
        task_ids = [str(row["prompt_id"]) for row in self.rows]
        self.vpi = VPIController(
            memory_service=memory_service,
            llm_provider=critic_provider,
            embedding_provider=embedding_provider,
            routing_queries=queries,
            routing_task_ids=task_ids,
            config=vpi_config,
            state_dir=self.run_dir / "vpi",
            seed=self.seed,
            source_benchmark="healthbench_hard_indomain",
        )
        report = json.loads((self.run_dir / "vpi" / "region_report.json").read_text())
        expected_regions = int(vpi_config.n_regions)
        allow_routing_subset = bool(getattr(
            vpi_config, "healthbench_routing_manifest_allow_subset", False
        ))
        if (
            report["task_count"] != len(self.rows)
            or (
                report["n_regions"] != expected_regions
                and not (
                    allow_routing_subset
                    and 1 <= int(report["n_regions"]) <= expected_regions
                )
            )
        ):
            raise ValueError(f"Invalid HealthBench routing report: {report}")
        if report["min_region_size"] < 1:
            raise ValueError(
                f"K={expected_regions} routing manifest contains an empty region"
            )
        self._restore_latest_epoch()
        self._initialize_frozen_memory()

    def _memory_fingerprint(self) -> tuple[str, int]:
        memories = []
        for payload in self.memory_service._store.get_all():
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
        state = {
            "memories": memories,
            "live_index": {
                str(query): sorted(str(memory_id) for memory_id in memory_ids)
                for query, memory_ids in sorted(
                    (getattr(self.memory_service, "dict_memory", {}) or {}).items()
                )
            },
        }
        encoded = json.dumps(
            state,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        ).encode()
        return hashlib.sha256(encoded).hexdigest(), len(memories)

    def _initialize_frozen_memory(self) -> None:
        self.frozen_memory_fingerprint: str | None = None
        self.frozen_memory_count: int | None = None
        if self.actor_memory_mode != "frozen":
            return
        manifest_path = self.run_dir / "frozen_memory_manifest.json"
        has_run_checkpoint = bool(
            self._committed_epochs() or self._committed_batches()
        )
        if not has_run_checkpoint:
            if not self.actor_memory_snapshot_path:
                raise ValueError(
                    "Frozen actor memory requires "
                    "vpi.healthbench_actor_memory_snapshot_path"
                )
            source = Path(str(self.actor_memory_snapshot_path))
            if not source.exists():
                raise FileNotFoundError(f"Frozen memory snapshot does not exist: {source}")
            self.memory_service.load_checkpoint_snapshot(str(source))
        fingerprint, count = self._memory_fingerprint()
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            expected = str(manifest.get("fingerprint") or "")
            if fingerprint != expected:
                raise RuntimeError(
                    "Run-local memory checkpoint does not match frozen source: "
                    f"expected={expected} actual={fingerprint}"
                )
        else:
            manifest = {
                "mode": "frozen",
                "source_snapshot": str(self.actor_memory_snapshot_path),
                "fingerprint": fingerprint,
                "memory_count": count,
            }
            self._atomic_json(manifest_path, manifest)
        self.frozen_memory_fingerprint = fingerprint
        self.frozen_memory_count = count

    def _assert_frozen_memory(self, *, phase: str) -> Dict[str, Any]:
        fingerprint, count = self._memory_fingerprint()
        if self.actor_memory_mode == "frozen" and (
            fingerprint != self.frozen_memory_fingerprint
            or count != self.frozen_memory_count
        ):
            raise RuntimeError(
                "Frozen actor memory changed "
                f"during {phase}: expected={self.frozen_memory_fingerprint}/"
                f"{self.frozen_memory_count} actual={fingerprint}/{count}"
            )
        return {"fingerprint": fingerprint, "memory_count": count}

    def _token_usage_snapshot(self) -> Dict[str, Dict[str, int]]:
        providers = {
            "actor": self.actor_provider,
            "grader": self.grader_provider,
            "critic": self.critic_provider,
            "embedding": self.embedding_provider,
        }
        return {
            role: (
                provider.usage_snapshot()
                if hasattr(provider, "usage_snapshot")
                else {}
            )
            for role, provider in providers.items()
        }

    @staticmethod
    def _token_usage_delta(
        before: Dict[str, Dict[str, int]],
        after: Dict[str, Dict[str, int]],
    ) -> Dict[str, Any]:
        roles = {}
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
            epoch, batch, marker = batches[-1]
            commit = json.loads(marker.read_text())
            if len(commit.get("completed_prompt_ids", [])) != self.batch_size:
                raise ValueError(f"Incomplete HealthBench batch checkpoint: {marker}")
            self.start_epoch = epoch
            self.start_batch = batch + 1
        elif last_epoch:
            epoch = last_epoch
            commit = json.loads(
                (self.checkpoint_dir / f"epoch_{epoch}" / "COMMITTED.json").read_text()
            )
            self.start_epoch = epoch + 1
            self.start_batch = 1
        else:
            self.start_epoch = 1
            self.start_batch = 1
            return
        self.memory_service.load_checkpoint_snapshot(commit["memory_snapshot"])
        self.vpi.load_snapshot(commit["vpi_snapshot"])
        logger.info(
            "Resumed HealthBench at epoch=%s batch=%s",
            self.start_epoch,
            self.start_batch,
        )

    @staticmethod
    def _safe_name(value: str) -> str:
        return hashlib.sha256(value.encode()).hexdigest()

    def _stage_path(self, epoch: int, prompt_id: str) -> Path:
        path = self.stage_dir / f"epoch_{epoch}"
        path.mkdir(parents=True, exist_ok=True)
        return path / f"{self._safe_name(prompt_id)}.json"

    @staticmethod
    def _atomic_json(path: Path, payload: Dict[str, Any]) -> None:
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2))
        temporary.replace(path)

    def _retrieve(self, query: str, prompt_id: str) -> List[Dict[str, Any]]:
        document_retriever = getattr(
            self.vpi, "retrieve_textual_dense_candidates", None
        )

        if getattr(self, "memrl_live_retrieval", False):
            if callable(document_retriever):
                candidates = document_retriever(
                    query,
                    region_id=None,
                    k=8,
                    live_only=True,
                    exclude_memory_ids=set(),
                    exclude_task_id=None,
                )
            else:
                result = self.memory_service.retrieve_query(
                    task_description=query,
                    k=8,
                    threshold=0.0,
                )
                if isinstance(result, tuple):
                    result = result[0]
                candidates = (
                    list(result.get("selected") or [])
                    if isinstance(result, dict) else []
                )

            unique_candidates: List[Dict[str, Any]] = []
            seen_tasks: set[str] = set()
            for item in candidates:
                metadata = dict(item.get("metadata") or {})
                task_id = metadata.get("task_id")
                key = (
                    str(task_id)
                    if task_id is not None
                    else f"__memory__:{item.get('memory_id')}"
                )
                if key in seen_tasks:
                    continue
                seen_tasks.add(key)
                unique_candidates.append(item)
                if len(unique_candidates) >= 8:
                    break
            if unique_candidates and not getattr(
                self, "frozen_fixed_retrieval", False
            ):
                unique_candidates = self.vpi.rerank_textual_memories(
                    query, unique_candidates, task_id=prompt_id
                )
            return unique_candidates[:3]

        region_id = int(self.vpi.router.route(query))
        exact: List[Dict[str, Any]] = []

        # Include the live latest exact memory in the Dense Top-8 pool. It is a
        # strong candidate, but the Q_TEXT reranker still makes the final Top-3
        # decision jointly with same-region and global-backfill candidates.
        if getattr(self, "exact_memory_pinning", True):
            live_query_index = getattr(self.memory_service, "dict_memory", {}) or {}
            for memory_id in live_query_index.get(query, []):
                payload = self.memory_service._store.get(str(memory_id))
                if not payload:
                    continue
                metadata = dict(payload.get("metadata") or {})
                if str(metadata.get("task_id")) != str(prompt_id):
                    continue
                exact.append({
                    "memory_id": str(memory_id),
                    "content": metadata.get("full_content") or payload.get("memory"),
                    "similarity": 1.0,
                    "metadata": metadata,
                    "memory_item": payload,
                    "dense_document_retrieval": False,
                    "live_latest": True,
                    "exact_task_memory": True,
                })
                break
        existing = {str(item["memory_id"]) for item in exact}
        candidate_k = max(0, 8 - len(exact))
        if callable(document_retriever):
            # Dense Top-8 uses query-to-document similarity where a document is
            # historical query plus the Q_TEXT CONDITION. Reranking below still
            # consumes the complete Q_TEXT, not this embedding surrogate.
            selected = document_retriever(
                query,
                region_id=region_id,
                k=candidate_k,
                live_only=True,
                exclude_memory_ids=existing,
                exclude_task_id=(
                    prompt_id if getattr(self, "exact_memory_pinning", True) else None
                ),
            )
        else:
            result = self.memory_service.retrieve_query(
                task_description=query,
                k=8,
                threshold=0.0,
                metadata_filter={"vpi_region_id": region_id},
            )
            if isinstance(result, tuple):
                result = result[0]
            selected = list(result.get("selected") or []) if isinstance(result, dict) else []
        if len(selected) < candidate_k:
            existing.update(str(item.get("memory_id")) for item in selected)
            if callable(document_retriever):
                selected.extend(document_retriever(
                    query,
                    region_id=region_id,
                    k=candidate_k - len(selected),
                    live_only=False,
                    exclude_memory_ids=existing,
                    exclude_task_id=(
                        prompt_id if getattr(self, "exact_memory_pinning", True) else None
                    ),
                ))
            else:
                selected.extend(self.memory_service.retrieve_region_history_candidates(
                    query,
                    region_id=region_id,
                    k=8 - len(selected),
                    exclude_memory_ids=existing,
                    exclude_task_id=(
                        prompt_id if getattr(self, "exact_memory_pinning", True) else None
                    ),
                ))
        if len(selected) < candidate_k and callable(document_retriever):
            existing.update(str(item.get("memory_id")) for item in selected)
            # Sparse regions fall back to the globally closest document vectors.
            selected.extend(document_retriever(
                query,
                region_id=None,
                k=candidate_k - len(selected),
                live_only=True,
                exclude_memory_ids=existing,
                exclude_task_id=(
                    prompt_id if getattr(self, "exact_memory_pinning", True) else None
                ),
            ))
        candidates = exact + selected
        if candidates and not getattr(self, "frozen_fixed_retrieval", False):
            candidates = self.vpi.rerank_textual_memories(
                query, candidates, task_id=prompt_id
            )
        if exact:
            exact_id = str(exact[0]["memory_id"])
            reranked_others = [
                item for item in candidates
                if str(item.get("memory_id")) != exact_id
            ]
            return [exact[0], *reranked_others[:2]]
        return candidates[:3]

    @staticmethod
    def _memory_context(
        memories: Sequence[Dict[str, Any]], *, include_q_text: bool = True
    ) -> str:
        if not memories:
            return ""
        blocks = [
            "[Retrieved Memory Context]",
            "Past experiences below are references for learning, not candidate answers. "
            "Analyze the current conversation independently. Use only transferable insights "
            "that apply, and do not copy or closely paraphrase a past response.",
        ]
        for index, memory in enumerate(memories, start=1):
            metadata = dict(memory.get("metadata") or {})
            response = str(
                metadata.get("vpi_actor_response")
                or metadata.get("vpi_source_trajectory")
                or ""
            )
            q_text = str(
                metadata.get("textual_value")
                or memory.get("content")
                or ""
            )
            memory_parts = [f"\n[MEMORY {index}]"]
            if include_q_text:
                memory_parts.append(
                    "Q_TEXT TRANSFER GUIDANCE (ANALYZE FIRST):\n"
                    f"{q_text}"
                )
            memory_parts.append(
                "PAST RESPONSE FOR CRITIQUE (DO NOT COPY OR CLOSELY PARAPHRASE):\n"
                f"{response}"
            )
            blocks.append("\n\n".join(memory_parts))
        return "\n".join(blocks)

    def _actor(self, row: Dict[str, Any], epoch: int) -> Dict[str, Any]:
        prompt_id = str(row["prompt_id"])
        stage_path = self._stage_path(epoch, prompt_id)
        if stage_path.exists():
            payload = json.loads(stage_path.read_text())
            if (
                payload.get("actor_complete")
                and not payload.get("actor_skipped")
                and str(payload.get("actor_response") or "").strip()
            ):
                return payload
        query = serialize_conversation(row["prompt"])
        memories = self._retrieve(query, prompt_id)
        q_text_start_epoch = int(getattr(
            self, "frozen_q_text_start_epoch", 1
        ))
        expose_q_text = bool(
            self.actor_include_q_text and epoch >= q_text_start_epoch
        )
        q_text_refresh = {
            "enabled": self.frozen_refresh_q_text,
            "exposed_to_actor": expose_q_text,
            "start_epoch": q_text_start_epoch,
            "requested": 0,
            "refreshed": 0,
            "cache_hits": 0,
            "critic_versions": {},
            "q_text_hashes": {},
        }
        if self.frozen_refresh_q_text and expose_q_text and memories:
            memories, refresh_stats = self.vpi.refresh_frozen_memory_q_text(
                memories,
                epoch=epoch,
                actor_task_id=prompt_id,
            )
            q_text_refresh.update(refresh_stats)
        memory_context = self._memory_context(
            memories,
            include_q_text=expose_q_text,
        )
        messages = build_healthbench_actor_messages(
            row["prompt"],
            memory_context=memory_context,
        )
        memory_context_hash = hashlib.sha256(memory_context.encode()).hexdigest()
        actor_prompt_hash = hashlib.sha256(
            json.dumps(messages, ensure_ascii=False, sort_keys=True).encode()
        ).hexdigest()
        actor_seed = int(hashlib.sha256(
            f"{self.seed}:{epoch}:{prompt_id}".encode()
        ).hexdigest()[:8], 16)
        answer = self.actor_provider.generate(
            messages,
            temperature=self.actor_temperature,
            seed=actor_seed,
            extra_body={
                "chat_template_kwargs": {
                    "enable_thinking": not bool(
                        getattr(self, "disable_actor_thinking", False)
                    )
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
            "retrieved_mems": {"all": memories},
            "retrieved_memory_ids": [m.get("memory_id") for m in memories],
            "actor_memory_count": len(memories),
            "actor_memory_context_hash": memory_context_hash,
            "actor_q_text_refresh": q_text_refresh,
            "actor_prompt_hash": actor_prompt_hash,
            "actor_complete": True,
        }
        self._atomic_json(stage_path, payload)
        return payload

    def _actor_failure(
        self, row: Dict[str, Any], epoch: int, error: Exception
    ) -> Dict[str, Any]:
        prompt_id = str(row["prompt_id"])
        payload = {
            "epoch": epoch,
            "prompt_id": prompt_id,
            "conversation": row["prompt"],
            "rubrics": row["rubrics"],
            "example_tags": row.get("example_tags", []),
            "query": serialize_conversation(row["prompt"]),
            "actor_response": "",
            "retrieved_mems": {"all": []},
            "retrieved_memory_ids": [],
            "actor_complete": False,
            "actor_skipped": True,
            "actor_skip_reason": str(error),
        }
        self._atomic_json(self._stage_path(epoch, prompt_id), payload)
        logger.error(
            "HealthBench VPI actor task failed; continuing batch prompt_id=%s: %s",
            prompt_id,
            error,
        )
        return payload

    def _grade(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        if payload.get("actor_skipped"):
            payload["vpi_outcome_feedback"] = None
            payload["grader_complete"] = True
            payload["grader_skipped"] = True
            payload["grader_skip_reason"] = "actor_skipped"
            self._atomic_json(
                self._stage_path(payload["epoch"], payload["prompt_id"]), payload
            )
            return payload
        if payload.get("grader_complete") and payload.get("vpi_outcome_feedback") is not None:
            if payload.get("grader_skipped"):
                payload.pop("grader_skipped", None)
                payload.pop("grader_skip_reason", None)
                self._atomic_json(
                    self._stage_path(payload["epoch"], payload["prompt_id"]),
                    payload,
                )
            return payload
        answer_hash = hashlib.sha256(payload["actor_response"].encode()).hexdigest()
        cache_key = hashlib.sha256(
            (payload["prompt_id"] + answer_hash + self.grader_model + grader_prompt_hash()).encode()
        ).hexdigest()
        cache_path = self.grader_cache_dir / f"{cache_key}.json"
        if cache_path.exists():
            feedback = json.loads(cache_path.read_text())
        else:
            user_prompt = batched_grader_prompt(
                payload["conversation"], payload["actor_response"], payload["rubrics"]
            )
            last_error = ""
            for attempt in range(3):
                response = self.grader_provider.generate(
                    [
                        {"role": "system", "content": BATCHED_GRADER_SYSTEM},
                        {"role": "user", "content": user_prompt + (
                            f"\nPrevious output was invalid: {last_error}" if last_error else ""
                        )},
                    ],
                    temperature=0.0,
                    extra_body={"chat_template_kwargs": {"enable_thinking": False}},
                )
                try:
                    grades = parse_grader_response(response)
                    feedback = calculate_feedback(
                        payload["rubrics"],
                        grades,
                        grader_model=self.grader_model,
                        grader_prompt_hash=grader_prompt_hash(),
                    )
                    break
                except Exception as exc:
                    last_error = str(exc)
            else:
                raise ValueError(
                    "HealthBench grader remained malformed after 3 attempts: "
                    + last_error
                )
            self._atomic_json(cache_path, feedback)
        payload["vpi_outcome_feedback"] = feedback
        payload["grader_complete"] = True
        payload.pop("grader_skipped", None)
        payload.pop("grader_skip_reason", None)
        payload.pop("grader_skipped", None)
        payload.pop("grader_skip_reason", None)
        self._atomic_json(self._stage_path(payload["epoch"], payload["prompt_id"]), payload)
        return payload

    def _grader_failure(
        self, payload: Dict[str, Any], error: Exception
    ) -> Dict[str, Any]:
        payload["vpi_outcome_feedback"] = None
        payload["grader_complete"] = False
        payload["grader_skipped"] = True
        payload["grader_skip_reason"] = str(error)
        self._atomic_json(
            self._stage_path(payload["epoch"], payload["prompt_id"]), payload
        )
        logger.error(
            "HealthBench VPI grader task failed; continuing batch prompt_id=%s: %s",
            payload["prompt_id"],
            error,
        )
        return payload

    def _parallel(
        self,
        fn,
        items: Sequence[Any],
        workers: int,
        error_handler=None,
    ) -> List[Any]:
        # Worker completion order is nondeterministic. Preserve the shuffled
        # batch order so concurrent requests cannot change memory/TD ordering.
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

    @staticmethod
    def _assert_complete_batch(
        batch: Sequence[Dict[str, Any]],
        graded: Sequence[Dict[str, Any]],
        *,
        epoch: int,
        batch_index: int,
    ) -> None:
        scored = [
            item for item in graded
            if not item.get("grader_skipped")
            and item.get("vpi_outcome_feedback") is not None
        ]
        skipped = [item for item in graded if item.get("grader_skipped")]
        actor_skipped = [item for item in graded if item.get("actor_skipped")]
        if len(graded) != len(batch) or len(scored) != len(batch) or skipped or actor_skipped:
            raise RuntimeError(
                "HealthBench batch is incomplete; refusing to learn or commit "
                f"epoch={epoch} batch={batch_index} "
                f"scored={len(scored)}/{len(batch)} "
                f"actor_skipped={len(actor_skipped)} grader_skipped={len(skipped)}"
            )

    def _commit_epoch(self, epoch: int, metrics: Dict[str, Any]) -> None:
        epoch_dir = self.checkpoint_dir / f"epoch_{epoch}"
        epoch_dir.mkdir(parents=True, exist_ok=True)
        checkpoint_id = epoch * 1000
        self.memory_service.save_checkpoint_snapshot(str(epoch_dir), str(checkpoint_id))
        memory_snapshot = epoch_dir / "snapshot" / str(checkpoint_id)
        vpi_snapshot = self.vpi.save_snapshot(epoch)
        commit = {
            "epoch": epoch,
            "memory_snapshot": str(memory_snapshot),
            "vpi_snapshot": str(vpi_snapshot),
            "metrics": metrics,
        }
        self._atomic_json(epoch_dir / "COMMITTED.json", commit)

    def _commit_batch(
        self,
        *,
        epoch: int,
        batch_index: int,
        prompt_ids: Sequence[str],
        stats: Dict[str, Any],
    ) -> None:
        if len(prompt_ids) != self.batch_size or len(set(prompt_ids)) != self.batch_size:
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
        memory_snapshot = batch_dir / "snapshot" / str(checkpoint_id)
        vpi_snapshot = self.vpi.save_snapshot(
            epoch, checkpoint_tag=f"batch_{batch_index}"
        )
        self._atomic_json(
            batch_dir / "COMMITTED.json",
            {
                "epoch": epoch,
                "batch": batch_index,
                "completed_prompt_ids": sorted(str(x) for x in prompt_ids),
                "memory_snapshot": str(memory_snapshot),
                "vpi_snapshot": str(vpi_snapshot),
                "stats": stats,
            },
        )

    def _persist_learning_stages(
        self,
        *,
        epoch: int,
        trajectories: Sequence[Dict[str, Any]],
        memory_results: Sequence[tuple[str, str | None]],
        stats: Dict[str, Any],
    ) -> None:
        if len(trajectories) != len(memory_results):
            raise ValueError("HealthBench VPI returned a misaligned memory result batch")
        for trajectory, (_, memory_id) in zip(
            trajectories, memory_results, strict=True
        ):
            prompt_id = str(trajectory["sample_index"])
            path = self._stage_path(epoch, prompt_id)
            payload = json.loads(path.read_text())
            payload["q_text"] = str(trajectory.get("vpi_q_text") or "")
            payload["q_text_complete"] = bool(payload["q_text"])
            payload["memory_id"] = memory_id
            payload["memory_write_complete"] = memory_id is not None
            payload["vpi_region_id"] = trajectory.get("vpi_region_id")
            payload["critic_version_at_write"] = trajectory.get(
                "vpi_critic_version"
            )
            self._atomic_json(path, payload)
        self._persist_td_stages(epoch)
        batch_path = self.stage_dir / f"epoch_{epoch}" / (
            f"batch_{self.vpi.batch_count}_learning.json"
        )
        self._atomic_json(
            batch_path,
            {
                "epoch": epoch,
                "batch": self.vpi.batch_count,
                "critic_update_complete": True,
                "stats": stats,
            },
        )

    def _persist_td_stages(self, epoch: int) -> None:
        for prompt_id, td_feedback in self.vpi.last_textual_td_by_task_id.items():
            path = self._stage_path(epoch, prompt_id)
            if not path.exists():
                continue
            payload = json.loads(path.read_text())
            payload["textual_td"] = td_feedback
            payload["textual_td_complete"] = bool(td_feedback)
            self._atomic_json(path, payload)

    def run(self) -> None:
        for epoch in range(self.start_epoch, self.num_epochs + 1):
            started = time.time()
            token_usage_before = self._token_usage_snapshot()
            elapsed_before_resume = 0.0
            if epoch == self.start_epoch and self.start_batch > 1:
                for prior_batch in range(1, self.start_batch):
                    marker = (
                        self.checkpoint_dir
                        / f"epoch_{epoch}"
                        / f"batch_{prior_batch}"
                        / "COMMITTED.json"
                    )
                    payload = json.loads(marker.read_text())
                    elapsed_before_resume += float(
                        payload.get("stats", {}).get("batch_elapsed_seconds", 0.0)
                    )
            rows = list(self.rows)
            random.Random(self.seed + epoch).shuffle(rows)
            epoch_payloads: List[Dict[str, Any]] = []
            for offset in range(0, len(rows), self.batch_size):
                batch = rows[offset : offset + self.batch_size]
                batch_index = offset // self.batch_size + 1
                if epoch == self.start_epoch and batch_index < self.start_batch:
                    epoch_payloads.extend(
                        json.loads(self._stage_path(epoch, str(row["prompt_id"])).read_text())
                        for row in batch
                    )
                    continue
                batch_started = time.time()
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
                    label=f"VPI actor epoch={epoch} batch={batch_index}",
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
                        and item.get("vpi_outcome_feedback") is not None
                    ),
                    item_id=lambda item: str(item["prompt_id"]),
                    label=f"VPI grader epoch={epoch} batch={batch_index}",
                    error_handler=self._grader_failure,
                )
                scored = [
                    item for item in graded
                    if not item.get("grader_skipped")
                    and item.get("vpi_outcome_feedback") is not None
                ]
                skipped = [item for item in graded if item.get("grader_skipped")]
                self._assert_complete_batch(
                    batch, graded, epoch=epoch, batch_index=batch_index
                )
                trajectories = []
                for item in scored:
                    prompt_id = item["prompt_id"]
                    trajectories.append({
                        "sample_index": prompt_id,
                        "task_description": item["query"],
                        "trajectory": item["actor_response"],
                        "trajectory_for_critic": item["actor_response"],
                        "actor_response": item["actor_response"],
                        "retrieved_mems": item["retrieved_mems"],
                        "vpi_outcome_feedback": item["vpi_outcome_feedback"],
                        "domain": "healthbench_hard",
                        "subdomain": ",".join(item.get("example_tags", [])),
                        "vpi_memory_id": str(uuid.uuid5(
                            uuid.NAMESPACE_URL,
                            f"healthbench-vpi:{epoch}:{prompt_id}",
                        )),
                    })
                if trajectories and self.critic_learning_enabled:
                    memory_results, stats = self.vpi.process_batch(
                        trajectories, epoch=epoch
                    )
                elif trajectories:
                    memory_results = [
                        (str(item["task_description"]), None)
                        for item in trajectories
                    ]
                    stats = {
                        "epoch": int(epoch),
                        "evaluated": len(trajectories),
                        "written": 0,
                        "updated_regions": 0,
                        "critic_learning_enabled": False,
                    }
                else:
                    memory_results, stats = [], {}
                memory_state = self._assert_frozen_memory(
                    phase=f"epoch={epoch} batch={batch_index}"
                )
                stats["actor_memory"] = {
                    "mode": self.actor_memory_mode,
                    **memory_state,
                }
                stats["batch_elapsed_seconds"] = time.time() - batch_started
                stats["graded_trajectories"] = len(scored)
                stats["grader_skipped"] = len(skipped)
                stats["grader_skip_prompt_ids"] = [
                    str(item["prompt_id"]) for item in skipped
                ]
                actor_skipped = [
                    item for item in graded if item.get("actor_skipped")
                ]
                stats["actor_skipped"] = len(actor_skipped)
                stats["actor_skip_prompt_ids"] = [
                    str(item["prompt_id"]) for item in actor_skipped
                ]
                if trajectories:
                    self._persist_learning_stages(
                        epoch=epoch,
                        trajectories=trajectories,
                        memory_results=memory_results,
                        stats=stats,
                    )
                self._commit_batch(
                    epoch=epoch,
                    batch_index=batch_index,
                    prompt_ids=[item["prompt_id"] for item in graded],
                    stats=stats,
                )
                epoch_payloads.extend(graded)
                logger.info(
                    "HealthBench epoch=%s batch=%s complete trajectories=%s stats=%s",
                    epoch,
                    batch_index,
                    len(trajectories),
                    stats,
                )
            self.vpi.last_textual_td_by_task_id = {}
            flush = (
                self.vpi.flush_pending_textual_memory_critics(epoch=epoch)
                if self.critic_learning_enabled
                else {"epoch": int(epoch), "critic_learning_enabled": False}
            )
            epoch_memory_state = self._assert_frozen_memory(
                phase=f"epoch={epoch} final"
            )
            self._persist_td_stages(epoch)
            elapsed = elapsed_before_resume + (time.time() - started)
            feedbacks = [
                item["vpi_outcome_feedback"]
                for item in epoch_payloads
                if item.get("vpi_outcome_feedback") is not None
            ]
            token_usage_after = self._token_usage_snapshot()
            metrics = {
                "epoch": epoch,
                "trajectories": len(epoch_payloads),
                "scored_trajectories": len(feedbacks),
                "grader_skipped": len(epoch_payloads) - len(feedbacks),
                "grader_skip_prompt_ids": [
                    str(item["prompt_id"])
                    for item in epoch_payloads
                    if item.get("grader_skipped")
                ],
                "actor_skipped": sum(
                    bool(item.get("actor_skipped")) for item in epoch_payloads
                ),
                "actor_skip_prompt_ids": [
                    str(item["prompt_id"])
                    for item in epoch_payloads
                    if item.get("actor_skipped")
                ],
                "elapsed_seconds": elapsed,
                "mean_raw_score": (
                    float(np.mean([x["raw_score"] for x in feedbacks]))
                    if feedbacks else None
                ),
                "mean_clipped_score": (
                    float(np.mean([x["clipped_score"] for x in feedbacks]))
                    if feedbacks else None
                ),
                "axis_scores": {
                    axis: float(np.mean(values)) if values else None
                    for axis in (feedbacks[0]["axis_scores"] if feedbacks else {})
                    for values in [[
                        x["axis_scores"][axis]
                        for x in feedbacks
                        if x["axis_scores"].get(axis) is not None
                    ]]
                },
                "critic_flush": flush,
                "actor_temperature": self.actor_temperature,
                "actor_memory": {
                    "mode": self.actor_memory_mode,
                    **epoch_memory_state,
                },
                "token_usage": {
                    "epoch": self._token_usage_delta(
                        token_usage_before, token_usage_after
                    ),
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
            self.start_batch = 1
