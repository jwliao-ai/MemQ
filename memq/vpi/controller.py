"""VPI learning controller that plugs into MemQ benchmark trajectories."""

from __future__ import annotations

import json
import logging
import math
import random
import re
import threading
import uuid
from collections import defaultdict
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.preprocessing import normalize

from memq.providers.base import BaseEmbedder, BaseLLM, LLMError
from memq.gdpval_firewall import audit_no_rubric_leak

from .audit import VPIAuditLogger
from .critic import (
    HEALTHBENCH_AXES,
    RegionalTextGradCritic,
    TextualValueSignal,
    ValueSignal,
    parse_json_object,
    validate_healthbench_q_text,
)
from .prompts import (
    REFLECTION_SYSTEM,
    reflection_prompt,
    textual_rerank_prompt,
    textual_rerank_score_prompt,
)
from .router import FixedRegionRouter
from .textgrad_engine import ProviderTextGradEngine

logger = logging.getLogger(__name__)


def _is_context_overflow_error(error: BaseException) -> bool:
    message = str(error).lower()
    return (
        "context length" in message
        or "longer than the model" in message
        or "maximum context" in message
        or ("input" in message and "tokens" in message and "longer" in message)
    )


class VPIController:
    @staticmethod
    def _axis_only_outcome_feedback(
        outcome_feedback: Any,
    ) -> Optional[Dict[str, Any]]:
        """Whitelist the only post-hoc HealthBench fields allowed into TD."""
        if not isinstance(outcome_feedback, dict):
            return None
        axis_scores = outcome_feedback.get("axis_scores") or {}
        return {
            "raw_score": float(outcome_feedback.get("raw_score", 0.0)),
            "clipped_score": float(outcome_feedback.get("clipped_score", 0.0)),
            "normalized_score": float(
                outcome_feedback.get("normalized_score", 0.0)
            ),
            "axis_scores": {
                str(axis): (float(value) if value is not None else None)
                for axis, value in dict(axis_scores).items()
            },
        }

    def _signal_outcome_feedback(
        self,
        outcome_feedback: Any,
    ) -> Optional[Dict[str, Any]]:
        if str(getattr(self.config, "textual_feedback_mode", "")).lower() == (
            "healthbench_axis"
        ):
            return self._axis_only_outcome_feedback(outcome_feedback)
        return dict(outcome_feedback) if isinstance(outcome_feedback, dict) else None

    def _positive_learning_eligible(self, outcome_feedback: Any) -> bool:
        """Gate learning artifacts, not actor evaluation or score reporting."""
        if not bool(getattr(self.config, "healthbench_positive_learning_only", False)):
            return True
        if not isinstance(outcome_feedback, dict):
            return False
        try:
            score = float(outcome_feedback.get("clipped_score"))
        except (TypeError, ValueError):
            return False
        return score >= float(
            getattr(self.config, "healthbench_positive_score_threshold", 0.5)
        )

    def _actor_memory_eligible(self, outcome_feedback: Any) -> bool:
        """Gate actor-visible memory without removing critic supervision."""
        if str(getattr(self, "source_benchmark", "")) == "automationbench":
            actor_positive_only = bool(getattr(
                self.config,
                "automationbench_actor_positive_memory_only",
                False,
            ))
            if not actor_positive_only:
                return True
            if not isinstance(outcome_feedback, dict):
                return False
            try:
                score = float(outcome_feedback.get("clipped_score"))
            except (TypeError, ValueError):
                return False
            return score >= float(getattr(
                self.config,
                "automationbench_actor_memory_score_threshold",
                0.5,
            ))

        positive_learning_only = bool(getattr(
            self.config, "healthbench_positive_learning_only", False
        ))
        actor_positive_only = bool(getattr(
            self.config, "healthbench_actor_positive_memory_only", False
        ))
        if not positive_learning_only and not actor_positive_only:
            return True
        if not isinstance(outcome_feedback, dict):
            return False
        try:
            score = float(outcome_feedback.get("clipped_score"))
        except (TypeError, ValueError):
            return False
        threshold = (
            float(getattr(self.config, "healthbench_positive_score_threshold", 0.5))
            if positive_learning_only
            else float(getattr(
                self.config, "healthbench_actor_memory_score_threshold", 0.5
            ))
        )
        return score >= threshold

    @staticmethod
    def _q_text_condition(q_text: str) -> str:
        """Extract the reward-blind retrieval scope from a Q_TEXT packet."""
        match = re.search(
            r"(?ims)^\s*(?:\*\*)?CONDITION:(?:\*\*)?\s*(.*?)"
            r"(?=^\s*(?:\*\*)?PRACTICE:(?:\*\*)?|\Z)",
            str(q_text),
        )
        if match:
            return re.sub(r"\s+", " ", match.group(1)).strip()
        match = re.search(
            r"(?ims)^\s*USE_WHEN:\s*(.*?)"
            r"(?=^\s*AVOID_WHEN:|\Z)",
            str(q_text),
        )
        return re.sub(r"\s+", " ", match.group(1)).strip() if match else ""

    @classmethod
    def _trajectory_retrieval_text(cls, query: str, q_text: str) -> str:
        """Build the document embedding text; reranking still receives full Q_TEXT."""
        condition = cls._q_text_condition(q_text)
        if not condition:
            return str(query).strip()
        return f"Historical query:\n{str(query).strip()}\n\nCondition:\n{condition}"

    def _remember_raw_query_embedding(self, query: str) -> None:
        """Keep the live query index in query space, distinct from memory vectors."""
        self.memory_service.query_embeddings[str(query)] = (
            self.embedding_provider.embed_single(str(query))
        )

    def retrieve_textual_dense_candidates(
        self,
        query: str,
        *,
        region_id: Optional[int],
        k: int,
        live_only: Optional[bool],
        exclude_memory_ids: Optional[set[str]] = None,
        exclude_task_id: Any = None,
    ) -> List[Dict[str, Any]]:
        """Retrieve VPI memories by query-to-document cosine similarity.

        The document vector is generated from ``historical query + CONDITION``;
        it is intentionally distinct from the raw-query vectors used to maintain
        the live task index. ``live_only`` selects current latest memories or
        archived history, letting the runner preserve its explicit backfill
        policy before textual reranking.
        """
        store = self.memory_service._store
        total = len(store)
        if total <= 0 or int(k) <= 0:
            return []
        live_ids = {
            str(memory_id)
            for memory_ids in getattr(self.memory_service, "dict_memory", {}).values()
            for memory_id in memory_ids
        }
        excluded = {str(value) for value in (exclude_memory_ids or set())}
        excluded_task = str(exclude_task_id) if exclude_task_id is not None else None
        query_vector = self.embedding_provider.embed_single(str(query))
        selected: List[Dict[str, Any]] = []
        for hit in store.search(query_vector, k=total):
            payload = dict(hit.payload or {})
            memory_id = str(payload.get("id") or "")
            if not memory_id or memory_id in excluded:
                continue
            metadata = dict(payload.get("metadata") or {})
            if region_id is not None and int(metadata.get("vpi_region_id", -1)) != int(region_id):
                continue
            is_live = memory_id in live_ids
            if live_only is True and not is_live:
                continue
            if live_only is False and is_live:
                continue
            if (
                excluded_task is not None
                and str(metadata.get("task_id")) == excluded_task
            ):
                continue
            selected.append({
                "memory_id": memory_id,
                "content": metadata.get("full_content") or payload.get("memory"),
                "similarity": float(hit.score),
                "metadata": metadata,
                "memory_item": payload,
                "dense_document_retrieval": True,
                "live_latest": is_live,
            })
            if len(selected) >= int(k):
                break
        return selected

    def __init__(
        self,
        *,
        memory_service: Any,
        llm_provider: BaseLLM,
        embedding_provider: BaseEmbedder,
        routing_queries: Sequence[str],
        config: Any,
        state_dir: str | Path,
        seed: int = 42,
        resume_path: Optional[str | Path] = None,
        source_benchmark: str = "gpqa",
        routing_task_ids: Optional[Sequence[Any]] = None,
    ) -> None:
        self.memory_service = memory_service
        self.llm_provider = llm_provider
        self.embedding_provider = embedding_provider
        self.config = config
        self.source_benchmark = source_benchmark
        self.seed = int(seed)
        self.state_dir = Path(state_dir)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.audit_logger = VPIAuditLogger(self.state_dir)
        if not hasattr(memory_service, "dict_memory"):
            memory_service.dict_memory = {}
        if not hasattr(memory_service, "query_embeddings"):
            memory_service.query_embeddings = {}
        self.router = self._build_router(
            routing_queries,
            routing_task_ids=routing_task_ids,
            seed=seed,
        )
        self._routing_task_ids = (
            [str(task_id) for task_id in routing_task_ids]
            if routing_task_ids is not None
            else []
        )
        self.routing_region_by_task_id: Dict[str, int] = {}
        if routing_task_ids is not None:
            assignments = list(self.router.training_assignments)
            if len(assignments) == len(routing_task_ids):
                self.routing_region_by_task_id = {
                    str(task_id): int(region_id)
                    for task_id, region_id in zip(
                        routing_task_ids, assignments, strict=True
                    )
                }
        self._save_region_manifest(routing_queries, routing_task_ids)
        self.engine = ProviderTextGradEngine(
            llm_provider,
            temperature=0.0,
            max_tokens=int(config.textgrad_max_tokens),
            disable_thinking=bool(config.disable_thinking),
            audit_logger=self.audit_logger,
        )
        textual_granularity = str(
            getattr(config, "textual_value_granularity", "step")
        ).lower()
        trajectory_q_mode = textual_granularity in {"trajectory", "episode"}
        self.critics = {
            region_id: RegionalTextGradCritic(
                region_id=region_id,
                initial_dimensions=str(config.initial_dimensions),
                llm_provider=llm_provider,
                engine=self.engine,
                gradient_memory=int(config.gradient_memory),
                disable_thinking=bool(config.disable_thinking),
                trajectory_q_mode=trajectory_q_mode,
                textual_update_mode=str(
                    getattr(config, "textual_critic_update_mode", "textgrad_chain")
                ),
                textual_feedback_mode=str(
                    getattr(config, "textual_feedback_mode", "scalar_outcome")
                ),
                healthbench_axis_isolated_criterion=bool(
                    getattr(config, "healthbench_axis_isolated_criterion", False)
                ),
                healthbench_positive_learning_only=bool(
                    getattr(config, "healthbench_positive_learning_only", False)
                ),
                healthbench_self_batch_enabled=bool(
                    getattr(config, "healthbench_self_batch_enabled", False)
                ),
                healthbench_all_sample_contrast_learning=bool(
                    getattr(
                        config,
                        "healthbench_all_sample_contrast_learning",
                        False,
                    )
                ),
                healthbench_self_batch_min_axis_spread=float(
                    getattr(config, "healthbench_self_batch_min_axis_spread", 1e-6)
                ),
                healthbench_group_advantage_td=bool(
                    getattr(config, "healthbench_group_advantage_td", False)
                ),
                healthbench_unified_textgrad_update=bool(
                    getattr(config, "healthbench_unified_textgrad_update", False)
                ),
                automationbench_unified_textgrad_update=bool(
                    getattr(
                        config,
                        "automationbench_unified_textgrad_update",
                        False,
                    )
                ),
                healthbench_group_advantage_direct_patch=bool(
                    getattr(
                        config,
                        "healthbench_group_advantage_direct_patch",
                        False,
                    )
                ),
                healthbench_group_advantage_marginal_spread=float(
                    getattr(config, "healthbench_group_advantage_marginal_spread", 0.05)
                ),
                healthbench_group_advantage_moderate_spread=float(
                    getattr(config, "healthbench_group_advantage_moderate_spread", 0.15)
                ),
                healthbench_group_advantage_strong_spread=float(
                    getattr(config, "healthbench_group_advantage_strong_spread", 0.4)
                ),
                healthbench_axis_max_field_chars=int(
                    getattr(config, "healthbench_axis_max_field_chars", 4096)
                ),
                healthbench_axis_compaction_max_attempts=int(
                    getattr(config, "healthbench_axis_compaction_max_attempts", 3)
                ),
                healthbench_axis_line_budget=int(
                    getattr(config, "healthbench_axis_line_budget", 12)
                ),
                healthbench_axis_max_deletions=int(
                    getattr(config, "healthbench_axis_max_deletions", 2)
                ),
                healthbench_axis_protect_base=bool(
                    getattr(config, "healthbench_axis_protect_base", True)
                ),
                audit_logger=self.audit_logger,
            )
            for region_id in self.router.centroids
        }
        self.signal_buffers: Dict[int, List[ValueSignal]] = defaultdict(list)
        self.textual_signal_buffers: Dict[int, List[TextualValueSignal]] = defaultdict(list)
        self.textual_memory_signal_buffers: Dict[
            int, List[Tuple[str, TextualValueSignal]]
        ] = defaultdict(list)
        self.textual_epoch_signal_cache: Dict[
            int, List[TextualValueSignal]
        ] = defaultdict(list)
        self.textual_regions_updated_this_epoch: set[int] = set()
        self.textual_memory_batches_processed = 0
        self._last_reevaluation_stats: Dict[str, Any] = {
            "attempted": 0,
            "succeeded": 0,
            "failed": 0,
            "failed_memory_ids": [],
        }
        self.last_textual_td_by_task_id: Dict[str, str] = {}
        self.trajectory_versions_by_task_id: Dict[str, List[Dict[str, Any]]] = {}
        self.contrast_fingerprint_by_region: Dict[int, str] = {}
        self.contrast_fingerprint_by_task_id: Dict[str, str] = {}
        self.last_group_advantage_stats: Dict[str, Any] = {}
        self.last_single_textgrad_stats: Dict[str, Any] = {}
        self._frozen_q_text_futures: Dict[str, Future[str]] = {}
        self._frozen_q_text_lock = threading.Lock()
        self.batch_count = 0
        self.update_count = 0
        # A successful round has at least one changed region; an event is one
        # region whose criterion actually changed during that round.
        self.critic_update_events = 0
        self.critic_update_events_by_region: Dict[int, int] = {
            int(region_id): 0 for region_id in self.critics
        }
        self.critic_update_events_by_mechanism: Dict[str, int] = defaultdict(int)
        self._calibration = {
            "count": 0.0,
            "sum_squared_error": 0.0,
            "sum_x": 0.0,
            "sum_y": 0.0,
            "sum_x2": 0.0,
            "sum_y2": 0.0,
            "sum_xy": 0.0,
        }
        if resume_path is not None:
            self._routing_map_restored_from_snapshot = False
            self.load_snapshot(resume_path)
            if not self._routing_map_restored_from_snapshot:
                self._realign_training_routes(
                    routing_queries,
                    routing_task_ids=routing_task_ids,
                )
            # The first manifest was written before snapshot state was loaded.
            # Rewrite it so continuation metadata describes the routes in use.
            self._save_region_manifest(routing_queries, routing_task_ids)

    def _realign_training_routes(
        self,
        routing_queries: Sequence[str],
        *,
        routing_task_ids: Optional[Sequence[Any]],
    ) -> None:
        """Route legacy resumes against restored centroids, not a fresh fit."""
        if routing_task_ids is None:
            return
        if len(routing_queries) != len(routing_task_ids):
            raise ValueError("routing_task_ids must match routing_queries")
        vectors = normalize(
            np.asarray(
                self.embedding_provider.embed(list(routing_queries)),
                dtype=np.float32,
            )
        )
        assignments = [
            int(self.router.route_embedding(vector)) for vector in vectors
        ]
        self.router.training_assignments = assignments
        self.router.training_similarities = [
            float(
                vector
                @ np.asarray(self.router.centroids[region_id], dtype=np.float32)
            )
            for vector, region_id in zip(vectors, assignments, strict=True)
        ]
        self.routing_region_by_task_id = {
            str(task_id): region_id
            for task_id, region_id in zip(
                routing_task_ids,
                assignments,
                strict=True,
            )
        }

    def _build_router(
        self,
        routing_queries: Sequence[str],
        *,
        routing_task_ids: Optional[Sequence[Any]],
        seed: int,
    ) -> FixedRegionRouter:
        manifest_path = getattr(self.config, "routing_manifest_path", None)
        if not manifest_path:
            return FixedRegionRouter.fit(
                self.embedding_provider,
                routing_queries,
                n_regions=int(self.config.n_regions),
                iterations=int(self.config.kmeans_iterations),
                seed=seed,
            )
        if routing_task_ids is None:
            raise ValueError("routing_manifest_path requires routing_task_ids")
        path = Path(manifest_path)
        if not path.is_absolute():
            path = Path.cwd() / path
        # JSONL is newline-delimited; str.splitlines() would also split on
        # U+2028/U+2029/U+0085 occurring inside JSON string values.
        rows = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").split("\n")
            if line.strip()
        ]
        assignment_by_task = {
            str(row["task_id"]): int(row["region_id"])
            for row in rows
        }
        task_keys = [str(task_id) for task_id in routing_task_ids]
        allow_subset = bool(getattr(
            self.config, "healthbench_routing_manifest_allow_subset", False
        ))
        manifest_keys = set(assignment_by_task)
        if len(task_keys) != len(routing_queries) or (
            set(task_keys) != manifest_keys
            and not (allow_subset and set(task_keys) <= manifest_keys)
        ):
            raise ValueError(
                "Routing manifest task IDs do not match the current dataset"
            )
        assignments = [assignment_by_task[task_id] for task_id in task_keys]
        region_ids = sorted(set(assignments))
        manifest_region_ids = {int(row["region_id"]) for row in rows}
        if len(manifest_region_ids) != int(self.config.n_regions):
            raise ValueError(
                "routing_manifest_path region count does not match vpi.n_regions"
            )
        vectors = normalize(
            np.asarray(self.embedding_provider.embed(list(routing_queries)), dtype=np.float32)
        )
        centroids: Dict[int, List[float]] = {}
        similarities: List[float] = []
        for region_id in region_ids:
            indices = [index for index, value in enumerate(assignments) if value == region_id]
            centroid = normalize(vectors[indices].mean(axis=0, keepdims=True))[0]
            centroids[region_id] = centroid.tolist()
        for index, region_id in enumerate(assignments):
            similarities.append(float(vectors[index] @ np.asarray(centroids[region_id])))
        return FixedRegionRouter(
            self.embedding_provider,
            centroids,
            training_assignments=assignments,
            training_similarities=similarities,
        )

    def _save_region_manifest(
        self,
        routing_queries: Sequence[str],
        routing_task_ids: Optional[Sequence[Any]],
    ) -> None:
        assignments = list(self.router.training_assignments)
        similarities = list(self.router.training_similarities)
        if not assignments:
            return
        if routing_task_ids is not None and len(routing_task_ids) != len(routing_queries):
            raise ValueError("routing_task_ids must match routing_queries")
        sizes = [assignments.count(region_id) for region_id in self.router.centroids]
        report = {
            "task_count": len(routing_queries),
            "n_regions": len(self.router.centroids),
            "routing_manifest_path": getattr(
                self.config, "routing_manifest_path", None
            ),
            "region_sizes": sizes,
            "min_region_size": min(sizes),
            "max_region_size": max(sizes),
            "imbalance_ratio": max(sizes) / max(1, min(sizes)),
        }
        (self.state_dir / "region_report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        with (self.state_dir / "region_assignments.jsonl").open(
            "w", encoding="utf-8"
        ) as handle:
            for index, query in enumerate(routing_queries):
                task_id = (
                    routing_task_ids[index]
                    if routing_task_ids is not None
                    else index
                )
                handle.write(json.dumps({
                    "routing_index": index,
                    "task_id": task_id,
                    "instruction": query,
                    "region_id": assignments[index],
                    "centroid_similarity": similarities[index],
                }, ensure_ascii=False) + "\n")

    def process_batch(
        self,
        trajectories: Sequence[Dict[str, Any]],
        *,
        epoch: int,
    ) -> Tuple[List[Tuple[str, Optional[str]]], Dict[str, Any]]:
        value_mode = str(getattr(self.config, "value_mode", "numeric_dynamic")).lower()
        if value_mode == "textual_dynamic":
            return self._process_textual_batch(trajectories, epoch=epoch)

        evaluated = self._evaluate_batch(trajectories, epoch=epoch)
        self._record_retrieval_outcomes(trajectories, epoch=epoch)
        candidate_mode = str(
            getattr(self.config, "memory_candidate_mode", "adjustment")
        ).lower()
        candidates: List[Optional[Dict[str, Any]]] = []
        if candidate_mode == "adjustment":
            candidates = self._prepare_adjustment_candidates(evaluated, epoch=epoch)

        # Embedding each newly created candidate one by one leaves the chat
        # service idle at the end of a batch.  Keep candidate contents and
        # store semantics unchanged, but use the embedding provider's native
        # batch API for append operations.
        candidate_embeddings = self._prefetch_candidate_embeddings(candidates)

        result_vis: List[Tuple[str, Optional[str]]] = []
        written = 0
        candidate_count = 0
        rejected_advantage = 0
        rejected_value = 0
        signal_count = 0
        for index, (trajectory, signals, region_id) in enumerate(evaluated):
            self.signal_buffers[region_id].extend(signals)
            signal_count += len(signals)
            memory_id: Optional[str] = None
            representative = max(signals, key=lambda signal: abs(signal.advantage))
            if candidate_mode == "adjustment":
                candidate = candidates[index]
                if candidate and candidate.get("op") != "noop":
                    candidate_count += 1
                    candidate_content = self._candidate_content(candidate)
                    value_packet = self.critics[region_id].score_memory(
                        candidate_content,
                        audit_context={
                            "epoch": int(epoch),
                            "batch": self.batch_count + 1,
                            "task_id": trajectory.get("sample_index"),
                            "memory_id": self._candidate_memory_id(candidate),
                            "phase": "candidate_filter",
                        },
                    )
                    trajectory["vpi_candidate_value_packet"] = value_packet
                    passes_advantage = (
                        abs(representative.advantage)
                        >= float(self.config.write_threshold)
                    )
                    passes_value = (
                        float(value_packet["score"])
                        >= float(getattr(self.config, "memory_value_threshold", 0.5))
                    )
                    if passes_advantage and passes_value:
                        memory_id = self._write_candidate(
                            candidate=candidate,
                            trajectory=trajectory,
                            signal=representative,
                            region_id=region_id,
                            epoch=epoch,
                            value_packet=value_packet,
                            embedding=candidate_embeddings.get(index),
                        )
                        written += int(memory_id is not None)
                    else:
                        rejected_advantage += int(not passes_advantage)
                        rejected_value += int(not passes_value)
                result_vis.append((representative.task, memory_id))
                continue

            if abs(representative.advantage) >= float(self.config.write_threshold):
                reflection = self._reflect(
                    representative,
                    epoch=epoch,
                    trajectory=trajectory,
                )
                if reflection:
                    memory_id = self._append_memory(
                        trajectory=trajectory,
                        signal=representative,
                        reflection=reflection,
                        region_id=region_id,
                        epoch=epoch,
                    )
                    written += int(memory_id is not None)
            result_vis.append((representative.task, memory_id))

        self.batch_count += 1
        updated_regions = 0
        if self.batch_count % int(self.config.critic_update_every_batches) == 0:
            updated_regions = self._update_critics(epoch=epoch)
            if updated_regions:
                self.update_count += 1
                if (
                    bool(getattr(self.config, "reeval_enabled", True))
                    and self.update_count % int(self.config.reeval_every_updates) == 0
                ):
                    self.reestimate_stale_memories()

        self.memory_service._update_q_max()
        stats = {
            "epoch": int(epoch),
            "evaluated": len(evaluated),
            "value_signals": signal_count,
            "memory_candidates": candidate_count,
            "written": written,
            "rejected_by_advantage": rejected_advantage,
            "rejected_by_value": rejected_value,
            "updated_regions": updated_regions,
            "memory_count": len(self.memory_service._store.get_all()),
            "mean_abs_advantage": (
                sum(
                    abs(signal.advantage)
                    for _, signals, _ in evaluated
                    for signal in signals
                ) / signal_count
                if signal_count else 0.0
            ),
            "retrieval_calibration": self._calibration_summary(),
        }
        stats.update(
            self._critic_telemetry(
                update_events_this_batch=updated_regions,
                value_mode=value_mode,
            )
        )
        self._write_critic_telemetry(stats)
        return result_vis, stats

    def _unified_task_group_mode(self) -> bool:
        """Return whether this controller performs only task-local Group TGD."""
        healthbench_group = bool(
            getattr(self.config, "healthbench_unified_textgrad_update", False)
            and getattr(
                self.config, "healthbench_all_sample_contrast_learning", False
            )
            and getattr(self.config, "healthbench_group_advantage_td", False)
            and getattr(
                self.config, "healthbench_group_advantage_one_task_per_update", False
            )
        )
        automationbench_group = bool(
            getattr(
                self.config, "automationbench_unified_textgrad_update", False
            )
            and getattr(
                self.config, "automationbench_task_group_textgrad", False
            )
        )
        return healthbench_group or automationbench_group

    def _process_textual_batch(
        self,
        trajectories: Sequence[Dict[str, Any]],
        *,
        epoch: int,
    ) -> Tuple[List[Tuple[str, Optional[str]]], Dict[str, Any]]:
        self.last_textual_td_by_task_id = {}
        actor_memory_frozen = str(getattr(
            self.config, "healthbench_actor_memory_mode", "online"
        )).lower() == "frozen"
        standalone_qtext_memory_enabled = not (
            self.source_benchmark == "automationbench"
            and bool(getattr(
                self.config, "automationbench_unified_textgrad_update", False
            ))
            and not bool(getattr(
                self.config, "automationbench_write_qtext_memory", True
            ))
        )
        actor_memory_write_enabled = (
            not actor_memory_frozen and standalone_qtext_memory_enabled
        )
        value_granularity = str(
            getattr(self.config, "textual_value_granularity", "step")
        ).lower()
        if value_granularity == "step":
            evaluated = self._evaluate_textual_batch(trajectories, epoch=epoch)
            candidates = self._prepare_adjustment_candidates(evaluated, epoch=epoch)
        elif value_granularity in {"trajectory", "episode"}:
            candidates = [None] * len(trajectories)
            evaluated = self._evaluate_textual_trajectory_batch(
                trajectories,
                epoch=epoch,
            )
        else:
            raise ValueError(
                "vpi.textual_value_granularity must be step, trajectory, or episode"
            )
        if not actor_memory_frozen:
            self._record_retrieval_outcomes(trajectories, epoch=epoch)
        candidate_embeddings = (
            self._prefetch_candidate_embeddings(candidates)
            if value_granularity == "step" and actor_memory_write_enabled
            else {}
        )
        trajectory_embeddings: Dict[int, Sequence[float]] = {}
        if (
            actor_memory_write_enabled
            and value_granularity in {"trajectory", "episode"}
            and evaluated
        ):
            vectors = self.embedding_provider.embed([
                self._trajectory_retrieval_text(
                    str(trajectory["task_description"]),
                    str(signals[0].textual_value) if signals else "",
                )
                for trajectory, signals, _ in evaluated
            ])
            if len(vectors) != len(evaluated):
                raise ValueError(
                    "trajectory embedding batch returned a misaligned result"
                )
            trajectory_embeddings = dict(enumerate(vectors))
        result_vis: List[Tuple[str, Optional[str]]] = []
        candidate_count = 0
        written = 0
        signal_count = 0
        positive_learning_skipped = 0
        actor_memory_skipped = 0
        update_trigger = str(
            getattr(self.config, "textual_update_trigger", "batch_interval")
        ).lower()
        unified_group_only = self._unified_task_group_mode()
        if update_trigger not in {
            "batch_interval",
            "region_memory_count",
            "epoch_end",
        }:
            raise ValueError(
                "vpi.textual_update_trigger must be batch_interval, "
                "region_memory_count, or epoch_end"
            )
        for index, (trajectory, signals, region_id) in enumerate(evaluated):
            self._record_trajectory_version(trajectory, epoch=epoch)
            positive_learning_skipped += int(
                bool(trajectory.get("vpi_positive_learning_skipped"))
            )
            actor_memory_skipped += int(
                bool(trajectory.get("vpi_actor_memory_skipped"))
            )
            if (
                update_trigger in {"batch_interval", "epoch_end"}
                and not unified_group_only
            ):
                self.textual_signal_buffers[region_id].extend(signals)
            signal_count += len(signals)
            memory_id: Optional[str] = None
            candidate = candidates[index]
            if (
                value_granularity in {"trajectory", "episode"}
                and signals
                and not bool(trajectory.get("vpi_actor_memory_skipped"))
                and actor_memory_write_enabled
            ):
                candidate_count += 1
                representative = signals[0]
                trajectory["vpi_candidate_textual_value"] = representative.textual_value
                memory_id = self._write_textual_trajectory_memory(
                    trajectory=trajectory,
                    signal=representative,
                    region_id=region_id,
                    epoch=epoch,
                    embedding=trajectory_embeddings.get(index),
                )
                written += int(memory_id is not None)
                if (
                    memory_id is not None
                    and update_trigger == "region_memory_count"
                    and not unified_group_only
                ):
                    self.textual_epoch_signal_cache[region_id].append(representative)
                    if not bool(getattr(
                        self.config,
                        "healthbench_all_sample_contrast_learning",
                        False,
                    )):
                        self.textual_memory_signal_buffers[region_id].append(
                            (memory_id, representative)
                        )
            elif (
                candidate
                and candidate.get("op") != "noop"
                and signals
                and not bool(trajectory.get("vpi_actor_memory_skipped"))
                and actor_memory_write_enabled
            ):
                candidate_count += 1
                content = self._candidate_content(candidate)
                representative = signals[-1]
                trajectory["vpi_candidate_textual_value"] = representative.textual_value
                memory_id = self._write_textual_candidate(
                    candidate=candidate,
                    trajectory=trajectory,
                    signal=representative,
                    region_id=region_id,
                    epoch=epoch,
                    embedding=candidate_embeddings.get(index),
                )
                written += int(memory_id is not None)
                if (
                    memory_id is not None
                    and update_trigger == "region_memory_count"
                    and not unified_group_only
                ):
                    self.textual_memory_signal_buffers[region_id].append(
                        (memory_id, representative)
                    )
                    self.textual_epoch_signal_cache[region_id].append(representative)
            result_vis.append((str(trajectory["task_description"]), memory_id))

        self.batch_count += 1
        updated_regions = 0
        memory_batches_this_batch = 0
        if update_trigger == "region_memory_count" and not unified_group_only:
            updated_regions, memory_batches_this_batch = (
                self._update_ready_textual_memory_critics(epoch=epoch)
            )
            self.textual_memory_batches_processed += memory_batches_this_batch
        elif (
            update_trigger == "batch_interval"
            and self.batch_count % int(self.config.critic_update_every_batches) == 0
        ):
            updated_regions = self._update_textual_critics(epoch=epoch)
        if updated_regions:
            self.update_count += 1
            if (
                not actor_memory_frozen
                and
                bool(getattr(self.config, "reeval_enabled", True))
                and self.update_count % int(self.config.reeval_every_updates) == 0
            ):
                self.reestimate_stale_memories()
        pending_memories = {
            str(region_id): len(buffer)
            for region_id, buffer in sorted(
                self.textual_memory_signal_buffers.items()
            )
            if buffer
        }
        stats = {
            "epoch": int(epoch),
            "evaluated": len(evaluated),
            "value_signals": signal_count,
            "memory_candidates": candidate_count,
            "written": written,
            "rejected_by_advantage": 0,
            "rejected_by_value": 0,
            "updated_regions": updated_regions,
            "memory_count": len(self.memory_service._store.get_all()),
            "mean_abs_advantage": 0.0,
            "retrieval_calibration": self._calibration_summary(),
            "value_mode": "textual_dynamic",
            "textual_value_granularity": value_granularity,
            "textual_update_trigger": update_trigger,
            "textual_memories_per_update": int(
                getattr(self.config, "textual_memories_per_update", 6)
            ),
            "textual_memory_batches_this_batch": memory_batches_this_batch,
            "textual_memory_batches_processed": self.textual_memory_batches_processed,
            "textual_pending_memories": sum(pending_memories.values()),
            "textual_pending_memories_by_region": pending_memories,
            "positive_learning_only": bool(getattr(
                self.config, "healthbench_positive_learning_only", False
            )),
            "positive_learning_score_threshold": float(getattr(
                self.config, "healthbench_positive_score_threshold", 0.5
            )),
            "positive_learning_skipped": positive_learning_skipped,
            "positive_learning_episodes": len(evaluated) - positive_learning_skipped,
            "actor_positive_memory_only": bool(getattr(
                self.config, "healthbench_actor_positive_memory_only", False
            )),
            "actor_memory_score_threshold": float(getattr(
                self.config, "healthbench_actor_memory_score_threshold", 0.5
            )),
            "actor_memory_skipped": actor_memory_skipped,
            "actor_memory_eligible": len(evaluated) - actor_memory_skipped,
            "self_batch_enabled": bool(getattr(
                self.config, "healthbench_self_batch_enabled", False
            )),
            "self_batch_tasks_cached": len(self.trajectory_versions_by_task_id),
            "self_batch_versions_cached": sum(
                len(versions)
                for versions in self.trajectory_versions_by_task_id.values()
            ),
            "actor_memory_mode": (
                "frozen"
                if actor_memory_frozen
                else (
                    "external_memrl_textgrad"
                    if not standalone_qtext_memory_enabled
                    else "online"
                )
            ),
        }
        stats.update(
            self._critic_telemetry(
                update_events_this_batch=updated_regions,
                value_mode="textual_dynamic",
            )
        )
        self._write_critic_telemetry(stats)
        return result_vis, stats

    def _record_trajectory_version(
        self,
        trajectory: Dict[str, Any],
        *,
        epoch: int,
    ) -> None:
        """Keep recent same-task outcomes for critic-only contrastive updates."""
        automationbench_group = bool(
            getattr(
                self.config, "automationbench_unified_textgrad_update", False
            )
            and getattr(
                self.config, "automationbench_task_group_textgrad", False
            )
        )
        if not (
            bool(getattr(self.config, "healthbench_self_batch_enabled", False))
            or automationbench_group
        ):
            return
        raw_outcome = trajectory.get("vpi_outcome_feedback")
        if automationbench_group:
            outcome = (
                dict(raw_outcome) if isinstance(raw_outcome, dict) else None
            )
        else:
            outcome = self._axis_only_outcome_feedback(raw_outcome)
        task_id = trajectory.get("sample_index")
        if task_id is None or outcome is None:
            return
        response = str(
            trajectory.get("actor_response")
            or trajectory.get("trajectory_for_critic")
            or trajectory.get("trajectory")
            or ""
        ).strip()
        if not response:
            return
        key = str(task_id)
        versions = self.trajectory_versions_by_task_id.setdefault(key, [])
        version = {
            "task_id": key,
            "epoch": int(epoch),
            "query": str(trajectory.get("task_description") or ""),
            "response": response,
            "q_text": str(trajectory.get("vpi_q_text") or ""),
            "clipped_score": float(outcome["clipped_score"]),
            "region_id": int(trajectory.get("vpi_region_id", 0)),
            # Retrieval provenance is audit-only. Never cache memory bodies in
            # critic trajectory history or expose them to credit assignment.
            "retrieved_memory_ids": [
                str(memory.get("memory_id") or "")
                for memory_list in (trajectory.get("retrieved_mems") or {}).values()
                for memory in memory_list
            ][:3],
        }
        if automationbench_group:
            version["reflection_diagnostics"] = dict(
                outcome.get("reflection_diagnostics") or {}
            )
        else:
            version["axis_scores"] = dict(outcome["axis_scores"])
        versions.append(version)
        if automationbench_group:
            history_size = int(getattr(
                self.config,
                "automationbench_group_history_size",
                getattr(self.config, "automationbench_group_size", 4),
            ))
            if history_size > 0:
                del versions[:-history_size]
        else:
            size = int(getattr(self.config, "healthbench_self_batch_size", 4))
            del versions[:-size]

    def _sample_automationbench_group_versions(
        self,
        *,
        task_id: str,
        versions: Sequence[Dict[str, Any]],
        epoch: int,
    ) -> List[Dict[str, Any]]:
        """Select a reproducible group while always consuming the newest rollout."""
        ordered = sorted(versions, key=lambda item: int(item.get("epoch", 0)))
        group_size = int(getattr(self.config, "automationbench_group_size", 4))
        if len(ordered) <= group_size:
            return list(ordered)
        mode = str(getattr(
            self.config,
            "automationbench_group_sampling",
            "latest",
        )).lower()
        if mode == "latest":
            return ordered[-group_size:]
        if mode != "current_plus_uniform_history":
            raise ValueError(
                "vpi.automationbench_group_sampling must be latest or "
                "current_plus_uniform_history"
            )
        current = ordered[-1]
        prior = ordered[:-1]
        sample_size = min(group_size - 1, len(prior))
        sample_seed = uuid.uuid5(
            uuid.NAMESPACE_URL,
            f"automationbench-group:{self.seed}:{task_id}:{int(epoch)}",
        ).int
        sampled = random.Random(sample_seed).sample(prior, sample_size)
        return sorted(
            [*sampled, current],
            key=lambda item: int(item.get("epoch", 0)),
        )

    def _self_batch_context(
        self,
        signals: Sequence[TextualValueSignal],
    ) -> Dict[str, Any]:
        if not bool(getattr(self.config, "healthbench_self_batch_enabled", False)):
            return {}
        histories = {
            str(signal.task_id): list(
                self.trajectory_versions_by_task_id.get(str(signal.task_id), [])
            )
            for signal in signals
        }
        return {
            "self_batch_enabled": True,
            "self_batch_versions_by_task_id": histories,
        }

    def _record_critic_update(self, region_id: int, mechanism: str) -> None:
        """Track one successful region-level TextGrad optimizer update."""
        self.critic_update_events += 1
        self.critic_update_events_by_region[int(region_id)] = (
            self.critic_update_events_by_region.get(int(region_id), 0) + 1
        )
        self.critic_update_events_by_mechanism[str(mechanism)] += 1
        if str(mechanism).startswith(("textual_", "automationbench_")):
            self.textual_regions_updated_this_epoch.add(int(region_id))

    def _critic_telemetry(
        self,
        *,
        update_events_this_batch: int,
        value_mode: str,
    ) -> Dict[str, Any]:
        """Return reportable critic-update counts without scanning audit logs."""
        rounds = int(self.update_count)
        events = int(self.critic_update_events)
        batches = int(self.batch_count)
        return {
            "critic_update_rounds": rounds,
            "critic_update_events": events,
            "critic_updates_this_batch": int(update_events_this_batch),
            "critic_update_round_this_batch": int(update_events_this_batch > 0),
            "critic_update_events_by_region": {
                str(region_id): int(count)
                for region_id, count in sorted(
                    self.critic_update_events_by_region.items()
                )
            },
            "critic_update_events_by_mechanism": {
                mechanism: int(count)
                for mechanism, count in sorted(
                    self.critic_update_events_by_mechanism.items()
                )
            },
            "critic_update_events_per_round": events / rounds if rounds else 0.0,
            "critic_update_events_per_batch": events / batches if batches else 0.0,
            "critic_value_mode": str(value_mode),
        }

    def _write_critic_telemetry(self, stats: Dict[str, Any]) -> None:
        """Publish a complete live telemetry snapshot after every VPI batch."""
        payload = {
            "schema_version": 1,
            "updated_at": datetime.now().isoformat(),
            "batch_count": int(self.batch_count),
            "critic_update_rounds": stats["critic_update_rounds"],
            "critic_update_events": stats["critic_update_events"],
            "critic_update_events_by_region": stats[
                "critic_update_events_by_region"
            ],
            "critic_update_events_by_mechanism": stats[
                "critic_update_events_by_mechanism"
            ],
            "latest_batch": {
                "epoch": int(stats.get("epoch", 0)),
                "critic_updates_this_batch": stats["critic_updates_this_batch"],
                "critic_update_round_this_batch": stats[
                    "critic_update_round_this_batch"
                ],
                "updated_regions": int(stats["updated_regions"]),
                "value_mode": stats["critic_value_mode"],
                "textual_update_trigger": stats.get("textual_update_trigger"),
                "textual_memories_per_update": stats.get(
                    "textual_memories_per_update"
                ),
                "textual_memory_batches_this_batch": int(
                    stats.get("textual_memory_batches_this_batch", 0)
                ),
                "textual_memory_batches_processed": int(
                    stats.get("textual_memory_batches_processed", 0)
                ),
                "textual_pending_memories": int(
                    stats.get("textual_pending_memories", 0)
                ),
                "textual_pending_memories_by_region": stats.get(
                    "textual_pending_memories_by_region", {}
                ),
                "textual_partial_flush": bool(
                    stats.get("textual_partial_flush", False)
                ),
            },
        }
        path = self.state_dir / "critic_telemetry.json"
        temporary = path.with_suffix(".tmp")
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        temporary.replace(path)

    def _evaluate_textual_batch(
        self,
        trajectories: Sequence[Dict[str, Any]],
        *,
        epoch: int,
    ) -> List[Tuple[Dict[str, Any], List[TextualValueSignal], int]]:
        prepared: List[Tuple[Dict[str, Any], int, List[Dict[str, Any]]]] = []
        for trajectory in trajectories:
            task = str(trajectory["task_description"])
            region_id = self.router.route(task)
            raw_steps = list(trajectory.get("vpi_steps") or [])
            if not raw_steps:
                raw_steps = [{
                    "state_text": str(trajectory.get("user_prompt") or task),
                    "action_text": str(trajectory.get("trajectory") or ""),
                }]
            prepared.append((trajectory, region_id, raw_steps))

        packets: Dict[Tuple[int, int], Any] = {}
        jobs = []
        for trajectory_index, (trajectory, region_id, raw_steps) in enumerate(prepared):
            task = str(trajectory["task_description"])
            for step_index, step in enumerate(raw_steps):
                state = str(step.get("state_text") or task)
                action = str(step.get("action_text") or "")
                jobs.append((trajectory_index, step_index, region_id, state, action))

        workers = min(int(self.config.max_workers), max(1, len(jobs)))
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(
                    self.critics[region_id].evaluate_textual_variable,
                    state,
                    action,
                    audit_context={
                        "epoch": int(epoch),
                        "batch": self.batch_count + 1,
                        "task_id": prepared[trajectory_index][0].get("sample_index"),
                        "step_index": step_index,
                        "total_steps": len(prepared[trajectory_index][2]),
                    },
                ): (trajectory_index, step_index)
                for trajectory_index, step_index, region_id, state, action in jobs
            }
            for future in as_completed(futures):
                key = futures[future]
                try:
                    packets[key] = future.result()
                except LLMError as error:
                    if not _is_context_overflow_error(error):
                        raise
                    trajectory_index, step_index = key
                    trajectory = prepared[trajectory_index][0]
                    trajectory.setdefault("vpi_textual_value_errors", []).append({
                        "type": "context_overflow",
                        "phase": "step_value_estimate",
                        "step_index": step_index,
                        "error": str(error),
                    })
                    logger.warning(
                        "Skipping textual value packet due to context overflow "
                        "(task_id=%s, step=%s/%s, epoch=%s, batch=%s): %s",
                        trajectory.get("sample_index"),
                        step_index,
                        len(prepared[trajectory_index][2]),
                        epoch,
                        self.batch_count + 1,
                        error,
                    )

        results: List[Tuple[Dict[str, Any], List[TextualValueSignal], int]] = []
        for trajectory_index, (trajectory, region_id, raw_steps) in enumerate(prepared):
            task = str(trajectory["task_description"])
            outcome_feedback = trajectory.get("vpi_outcome_feedback")
            terminal_reward = (
                float(outcome_feedback.get("raw_score", 0.0))
                if isinstance(outcome_feedback, dict)
                else (1.0 if bool(trajectory.get("success")) else 0.0)
            )
            signals: List[TextualValueSignal] = []
            for step_index, step in enumerate(raw_steps):
                packet = packets.get((trajectory_index, step_index))
                if packet is None:
                    continue
                state = str(step.get("state_text") or task)
                action = str(step.get("action_text") or "")
                signals.append(TextualValueSignal(
                    task_id=trajectory.get("sample_index"),
                    task=task,
                    state=state,
                    action=action,
                    trajectory=str(trajectory.get("trajectory", "")),
                    terminal_reward=terminal_reward,
                    textual_value=str(packet.value),
                    step_index=step_index,
                    total_steps=len(raw_steps),
                    value_node=packet,
                    outcome_feedback=self._signal_outcome_feedback(outcome_feedback),
                ))
            trajectory["vpi_region_id"] = region_id
            trajectory["vpi_textual_values"] = [signal.textual_value for signal in signals]
            trajectory["vpi_critic_version"] = self.critics[region_id].version
            results.append((trajectory, signals, region_id))
        return results

    def _evaluate_textual_trajectory_batch(
        self,
        trajectories: Sequence[Dict[str, Any]],
        *,
        epoch: int,
    ) -> List[Tuple[Dict[str, Any], List[TextualValueSignal], int]]:
        """Produce one reward-blind Q_TEXT for each complete trajectory."""
        jobs = []
        for index, trajectory in enumerate(trajectories):
            task = str(trajectory["task_description"])
            task_id = trajectory.get("sample_index")
            region_id = self.routing_region_by_task_id.get(str(task_id))
            if region_id is None:
                region_id = self.router.route(task)
            positive_eligible = self._positive_learning_eligible(
                trajectory.get("vpi_outcome_feedback")
            )
            actor_memory_eligible = self._actor_memory_eligible(
                trajectory.get("vpi_outcome_feedback")
            )
            critic_only_qtext = bool(getattr(
                self.config,
                "healthbench_group_advantage_all_sample_qtext",
                False,
            ))
            if not actor_memory_eligible:
                trajectory.update({
                    "vpi_actor_memory_skipped": True,
                    "vpi_actor_memory_skip_reason": (
                        "clipped_score_below_actor_memory_threshold"
                    ),
                })
            if not positive_eligible:
                trajectory.update({
                    "vpi_region_id": region_id,
                    "vpi_textual_value_granularity": "trajectory",
                    "vpi_critic_version": self.critics[region_id].version,
                    "vpi_positive_learning_skipped": True,
                    "vpi_positive_learning_skip_reason": (
                        "clipped_score_below_threshold"
                    ),
                })
                if not critic_only_qtext:
                    trajectory["vpi_textual_values"] = []
                    continue
            completed_trajectory = str(
                trajectory.get("trajectory_for_critic")
                or trajectory.get("trajectory")
                or ""
            )
            raw_steps = list(trajectory.get("vpi_steps") or [])
            total_steps = max(1, len(raw_steps))
            jobs.append((
                index,
                trajectory,
                region_id,
                task,
                completed_trajectory,
                total_steps,
            ))

        job_by_index = {job[0]: job for job in jobs}
        packets: Dict[int, Any] = {}
        workers = min(int(self.config.max_workers), max(1, len(jobs)))
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(
                    self.critics[region_id].evaluate_trajectory_q_variable,
                    task,
                    completed_trajectory,
                    audit_context={
                        "epoch": int(epoch),
                        "batch": self.batch_count + 1,
                        "task_id": trajectory.get("sample_index"),
                        "value_granularity": "trajectory",
                        "total_steps": total_steps,
                        "reward_visible_to_critic": False,
                        "retrieved_memories_visible_to_critic": False,
                    },
                ): index
                for (
                    index,
                    trajectory,
                    region_id,
                    task,
                    completed_trajectory,
                    total_steps,
                ) in jobs
            }
            for future in as_completed(futures):
                index = futures[future]
                try:
                    packets[index] = future.result()
                except (LLMError, ValueError) as error:
                    trajectory = job_by_index[index][1]
                    error_type = (
                        "context_overflow"
                        if isinstance(error, LLMError)
                        and _is_context_overflow_error(error)
                        else (
                            "q_text_api_error"
                            if isinstance(error, LLMError)
                            else "invalid_q_text"
                        )
                    )
                    trajectory.setdefault("vpi_textual_value_errors", []).append({
                        "type": error_type,
                        "phase": "trajectory_q_text",
                        "error": str(error),
                    })
                    logger.warning(
                        "Skipping trajectory Q_TEXT after critic failure "
                        "(task_id=%s, epoch=%s, batch=%s): %s",
                        trajectory.get("sample_index"),
                        epoch,
                        self.batch_count + 1,
                        error,
                    )

        results: List[Tuple[Dict[str, Any], List[TextualValueSignal], int]] = []
        for index, trajectory in enumerate(trajectories):
            if index not in job_by_index:
                results.append((trajectory, [], int(trajectory["vpi_region_id"])))
                continue
            _, _, region_id, task, completed_trajectory, total_steps = job_by_index[index]
            outcome_feedback = trajectory.get("vpi_outcome_feedback")
            terminal_reward = (
                float(outcome_feedback.get("raw_score", 0.0))
                if isinstance(outcome_feedback, dict)
                else (1.0 if bool(trajectory.get("success")) else 0.0)
            )
            packet = packets.get(index)
            if (
                packet is not None
                and self.critics[region_id].textual_feedback_mode == "gdpval_rubric"
                and isinstance(outcome_feedback, dict)
            ):
                firewall = audit_no_rubric_leak(
                    str(packet.value),
                    rubrics=list(outcome_feedback.get("rubric_grades") or []),
                )
                if not firewall.safe:
                    trajectory.setdefault("vpi_textual_value_errors", []).append({
                        "type": "rubric_leak",
                        "phase": "trajectory_q_text",
                        "violations": firewall.violations,
                    })
                    logger.warning(
                        "Skipping GDPval Q_TEXT that failed rubric firewall task_id=%s",
                        trajectory.get("sample_index"),
                    )
                    packet = None
            if packet is None:
                trajectory["vpi_region_id"] = region_id
                trajectory["vpi_textual_values"] = []
                trajectory["vpi_textual_value_granularity"] = "trajectory"
                trajectory["vpi_critic_version"] = self.critics[region_id].version
                results.append((trajectory, [], region_id))
                continue
            signal = TextualValueSignal(
                task_id=trajectory.get("sample_index"),
                task=task,
                state=task,
                action=completed_trajectory,
                trajectory=completed_trajectory,
                terminal_reward=terminal_reward,
                textual_value=str(packet.value),
                step_index=total_steps - 1,
                total_steps=total_steps,
                value_node=packet,
                outcome_feedback=self._signal_outcome_feedback(outcome_feedback),
            )
            trajectory["vpi_region_id"] = region_id
            trajectory["vpi_textual_values"] = [signal.textual_value]
            trajectory["vpi_q_text"] = signal.textual_value
            trajectory["vpi_textual_value_granularity"] = "trajectory"
            trajectory["vpi_critic_version"] = self.critics[region_id].version
            results.append((trajectory, [signal], region_id))
        return results

    def _prepare_adjustment_candidates(
        self,
        evaluated: Sequence[Tuple[Dict[str, Any], List[Any], int]],
        *,
        epoch: int,
    ) -> List[Optional[Dict[str, Any]]]:
        trajectories = [item[0] for item in evaluated]
        retrieved_ids_list = [self._retrieved_ids(item) for item in trajectories]
        now = datetime.now().isoformat()
        metadatas = []
        for trajectory, retrieved_ids in zip(trajectories, retrieved_ids_list):
            task_id = trajectory.get("sample_index")
            metadata = {
                "source_benchmark": self.source_benchmark,
                "phase": "train",
                "lb_epoch": int(epoch),
                "sample_index": task_id,
                "task_id": task_id,
                "success": bool(trajectory.get("success")),
                "q_visits": 0,
                "q_updated_at": now,
                "last_used_at": now,
                "reward_ma": 0.0,
            }
            if retrieved_ids:
                metadata["related_memory_ids"] = retrieved_ids
            metadatas.append(metadata)
        return self.memory_service.prepare_memory_candidates(
            task_descriptions=[str(item["task_description"]) for item in trajectories],
            trajectories=[str(item.get("trajectory", "")) for item in trajectories],
            successes=[bool(item.get("success")) for item in trajectories],
            retrieved_ids_list=retrieved_ids_list,
            metadatas=metadatas,
            images_list=[item.get("images") for item in trajectories],
        )

    @staticmethod
    def _retrieved_ids(trajectory: Dict[str, Any]) -> List[str]:
        return [
            str(memory.get("memory_id"))
            for memory_list in trajectory.get("retrieved_mems", {}).values()
            for memory in memory_list
            if memory.get("memory_id")
        ]

    @staticmethod
    def _candidate_memory_id(candidate: Dict[str, Any]) -> str:
        if candidate.get("op") == "update":
            return str(candidate.get("id", ""))
        return str(candidate.get("mem_id", ""))

    @staticmethod
    def _candidate_payload(candidate: Dict[str, Any]) -> Dict[str, Any]:
        key = "data" if candidate.get("op") == "update" else "payload"
        return dict(candidate.get(key) or {})

    def _candidate_content(self, candidate: Dict[str, Any]) -> str:
        payload = self._candidate_payload(candidate)
        metadata = dict(payload.get("metadata") or {})
        return str(metadata.get("full_content") or payload.get("memory") or "")

    def _prefetch_candidate_embeddings(
        self,
        candidates: Sequence[Optional[Dict[str, Any]]],
    ) -> Dict[int, List[float]]:
        """Batch embeddings for candidate appends while preserving ordering."""
        pending: List[Tuple[int, str]] = []
        for index, candidate in enumerate(candidates):
            if not candidate or candidate.get("op") in {"noop", "update"}:
                continue
            payload = self._candidate_payload(candidate)
            task_description = str(
                candidate.get("task_description")
                or payload.get("memory")
                or ""
            )
            if task_description:
                pending.append((index, task_description))
        if not pending:
            return {}

        vectors = self.embedding_provider.embed([text for _, text in pending])
        if len(vectors) != len(pending):
            raise RuntimeError(
                "Embedding provider returned an unexpected number of candidate vectors: "
                f"expected {len(pending)}, got {len(vectors)}"
            )
        return {
            index: vector for (index, _), vector in zip(pending, vectors)
        }

    def _write_candidate(
        self,
        *,
        candidate: Dict[str, Any],
        trajectory: Dict[str, Any],
        signal: ValueSignal,
        region_id: int,
        epoch: int,
        value_packet: Dict[str, Any],
        embedding: Optional[List[float]] = None,
    ) -> Optional[str]:
        payload = self._candidate_payload(candidate)
        memory_id = self._candidate_memory_id(candidate)
        if not memory_id or not payload:
            return None

        metadata = dict(payload.get("metadata") or {})
        candidate_content = str(
            metadata.get("full_content") or payload.get("memory") or ""
        )
        now = datetime.now().isoformat()
        metadata.update({
            "source_algorithm": "vpi",
            "q_value": float(value_packet["score"]),
            "q_visits": int(metadata.get("q_visits", 0)),
            "vpi_region_id": region_id,
            "vpi_value_interpretation": signal.interpretation,
            "vpi_value_packet": value_packet,
            "vpi_critic_version": self.critics[region_id].version,
            "vpi_source_advantage": abs(signal.advantage),
            "vpi_created_epoch": int(epoch),
            "vpi_source_step_index": signal.step_index,
            "vpi_source_step_count": signal.total_steps,
            "vpi_retrieval_success_count": 0,
            "vpi_retrieval_failure_count": 0,
            "vpi_empirical_success_rate": None,
            "created_at": metadata.get("created_at", now),
            "last_used_at": now,
        })
        # Preserve the updater-produced candidate text byte-for-byte.
        metadata["full_content"] = candidate_content
        payload["id"] = memory_id
        payload["metadata"] = metadata

        if candidate.get("op") == "update":
            self.memory_service._store.update(memory_id, payload)
            return memory_id

        task_description = str(
            candidate.get("task_description") or payload.get("memory") or ""
        )
        if embedding is None:
            embedding = self.embedding_provider.embed_single(task_description)
        self.memory_service._store.add(memory_id, embedding, payload)
        self._index_memory_for_query(task_description, memory_id)
        self.memory_service.query_embeddings[task_description] = embedding
        return memory_id

    def _index_memory_for_query(self, query: str, memory_id: str) -> None:
        """Update the live index while retaining all payloads in the store."""
        if bool(getattr(
            self.config,
            "healthbench_best_memory_per_query",
            False,
        )):
            query = str(query)
            candidates = [
                *list(self.memory_service.dict_memory.get(query, [])),
                str(memory_id),
            ]

            def rank(candidate_id: str) -> tuple[float, int]:
                payload = self.memory_service._store.get(str(candidate_id)) or {}
                metadata = dict(payload.get("metadata") or {})
                outcome = dict(metadata.get("vpi_outcome_feedback") or {})
                score = outcome.get("clipped_score", metadata.get("terminal_reward", 0.0))
                return float(score or 0.0), int(metadata.get("vpi_created_epoch", 0))

            best_id = max(dict.fromkeys(candidates), key=rank)
            self.memory_service.dict_memory[query] = [str(best_id)]
            return
        index_memory = getattr(self.memory_service, "index_memory_for_query", None)
        if callable(index_memory):
            index_memory(query, memory_id)
            return
        if bool(getattr(self.memory_service, "latest_memory_per_query", False)):
            self.memory_service.dict_memory[str(query)] = [str(memory_id)]
            return
        self.memory_service.dict_memory.setdefault(str(query), []).append(str(memory_id))

    def _write_textual_candidate(
        self,
        *,
        candidate: Dict[str, Any],
        trajectory: Dict[str, Any],
        signal: TextualValueSignal,
        region_id: int,
        epoch: int,
        embedding: Optional[List[float]] = None,
    ) -> Optional[str]:
        payload = self._candidate_payload(candidate)
        memory_id = self._candidate_memory_id(candidate)
        if not memory_id or not payload:
            return None
        metadata = dict(payload.get("metadata") or {})
        content = str(metadata.get("full_content") or payload.get("memory") or "")
        now = datetime.now().isoformat()
        metadata.update({
            "source_algorithm": "vpi_textual",
            "value_format": "textual_value_packet",
            "critic_value": signal.textual_value,
            "textual_value": signal.textual_value,
            # MemoryService requires this field, but textual VPI never reads it.
            "q_value": 0.0,
            "q_visits": 0,
            "vpi_region_id": region_id,
            "vpi_critic_version": self.critics[region_id].version,
            "vpi_value_state": signal.state,
            "vpi_value_action": signal.action,
            "vpi_value_granularity": str(
                getattr(self.config, "textual_value_granularity", "step")
            ).lower(),
            "vpi_source_step_index": signal.step_index,
            "vpi_source_step_count": signal.total_steps,
            "vpi_created_batch": self.batch_count + 1,
            "vpi_created_epoch": int(epoch),
            "vpi_retrieval_success_count": 0,
            "vpi_retrieval_failure_count": 0,
            "vpi_empirical_success_rate": None,
            "created_at": metadata.get("created_at", now),
            "last_used_at": now,
        })
        metadata["full_content"] = content
        payload["id"] = memory_id
        payload["metadata"] = metadata
        if candidate.get("op") == "update":
            self.memory_service._store.update(memory_id, payload)
            return memory_id
        task_description = str(
            candidate.get("task_description") or payload.get("memory") or ""
        )
        if embedding is None:
            embedding = self.embedding_provider.embed_single(task_description)
        self.memory_service._store.add(memory_id, embedding, payload)
        self._index_memory_for_query(task_description, memory_id)
        self.memory_service.query_embeddings[task_description] = embedding
        return memory_id

    def _write_textual_trajectory_memory(
        self,
        *,
        trajectory: Dict[str, Any],
        signal: TextualValueSignal,
        region_id: int,
        epoch: int,
        embedding: Optional[Sequence[float]] = None,
    ) -> str:
        """Write the reward-blind trajectory Q_TEXT directly as the memory."""
        memory_id = str(trajectory.get("vpi_memory_id") or uuid.uuid4())
        task_description = str(trajectory["task_description"])
        q_text = str(signal.textual_value).strip()
        retrieval_embedding_text = self._trajectory_retrieval_text(
            task_description, q_text
        )
        if embedding is None:
            embedding = self.embedding_provider.embed_single(retrieval_embedding_text)
        now = datetime.now().isoformat()
        outcome_feedback = dict(signal.outcome_feedback or {})
        metadata = {
            "full_content": q_text,
            "source_benchmark": self.source_benchmark,
            "source_algorithm": "vpi_trajectory_q_text",
            "value_format": "trajectory_q_text",
            "critic_value": q_text,
            "textual_value": q_text,
            "task_id": trajectory.get("sample_index"),
            "domain": trajectory.get("domain", ""),
            "subdomain": trajectory.get("subdomain", ""),
            "terminal_reward": float(signal.terminal_reward),
            "observed_outcome": (
                "graded_multiobjective"
                if signal.outcome_feedback is not None
                else ("success" if float(signal.terminal_reward) > 0 else "failure")
            ),
            "vpi_outcome_feedback": outcome_feedback or None,
            "vpi_region_id": region_id,
            "vpi_critic_version": self.critics[region_id].version,
            "vpi_value_state": task_description,
            "vpi_value_action": "complete trajectory",
            "vpi_source_query": task_description,
            "vpi_retrieval_condition": self._q_text_condition(q_text),
            "vpi_retrieval_embedding_text": retrieval_embedding_text,
            "vpi_source_trajectory": str(signal.trajectory),
            "vpi_actor_response": str(
                trajectory.get("actor_response") or signal.trajectory
            ),
            "vpi_value_granularity": "trajectory",
            "vpi_source_step_index": signal.step_index,
            "vpi_source_step_count": signal.total_steps,
            "vpi_created_batch": self.batch_count + 1,
            "vpi_created_epoch": int(epoch),
            "vpi_retrieval_success_count": 0,
            "vpi_retrieval_failure_count": 0,
            "vpi_empirical_success_rate": None,
            "created_at": now,
            "last_used_at": now,
            "rubric_visible": False,
        }
        if trajectory.get("gdpval_artifact_bundle_path"):
            metadata["gdpval_artifact_bundle_path"] = str(
                trajectory["gdpval_artifact_bundle_path"]
            )
        if self.critics[region_id].textual_feedback_mode == "gdpval_rubric":
            metadata.pop("terminal_reward", None)
            metadata.pop("vpi_outcome_feedback", None)
            metadata["observed_outcome"] = "posthoc_supervision_hidden"
        if signal.outcome_feedback is None:
            # Legacy scalar trajectory-Q consumers still expect these fields.
            metadata.update({
                "q_value": 0.0,
                "q_visits": 0,
                "success": bool(trajectory.get("success")),
            })
        payload = {"id": memory_id, "memory": q_text, "metadata": metadata}
        # MemoryStore.add deliberately overwrites both payload and vector for an
        # existing id. Resume may regenerate a Q_TEXT with a new CONDITION, so a
        # metadata-only update would leave retrieval indexed by stale semantics.
        self.memory_service._store.add(memory_id, embedding, payload)
        self._index_memory_for_query(task_description, memory_id)
        self._remember_raw_query_embedding(task_description)
        return memory_id

    def refresh_frozen_memory_q_text(
        self,
        memories: Sequence[Dict[str, Any]],
        *,
        epoch: int,
        actor_task_id: Any = None,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """Render frozen answers through the latest critic without mutating memory.

        The memory ID, historical answer, retrieval index, and persisted payload
        remain frozen.  Only the actor-facing Q_TEXT is replaced on a cloned
        retrieval result.  Cache keys include critic version, so an epoch-end TD
        update naturally produces a fresh Q_TEXT on the next actor request.
        """
        rendered: List[Dict[str, Any]] = []
        refreshed = 0
        cache_hits = 0
        versions: Dict[str, int] = {}
        q_text_hashes: Dict[str, str] = {}
        for memory in memories:
            clone = dict(memory)
            metadata = dict(memory.get("metadata") or {})
            memory_id = str(memory.get("memory_id") or memory.get("id") or "")
            source_query = str(
                metadata.get("vpi_source_query")
                or metadata.get("vpi_value_state")
                or ""
            ).strip()
            source_answer = str(
                metadata.get("vpi_actor_response")
                or metadata.get("vpi_source_trajectory")
                or metadata.get("vpi_value_action")
                or ""
            ).strip()
            if not source_query or not source_answer:
                raise ValueError(
                    f"Frozen memory {memory_id or '<unknown>'} lacks source query/answer"
                )
            region_id = int(
                metadata.get("vpi_region_id", self.router.route(source_query))
            )
            critic = self.critics[region_id]
            version = int(critic.version)
            cache_key = f"{memory_id}:{region_id}:{version}"
            owner = False
            with self._frozen_q_text_lock:
                future = self._frozen_q_text_futures.get(cache_key)
                if future is None:
                    future = Future()
                    self._frozen_q_text_futures[cache_key] = future
                    owner = True
            if owner:
                try:
                    packet = critic.evaluate_trajectory_q_variable(
                        source_query,
                        source_answer,
                        audit_context={
                            "epoch": int(epoch),
                            "task_id": actor_task_id,
                            "memory_id": memory_id,
                            "phase": "frozen_actor_q_text_refresh",
                            "reward_visible_to_critic": False,
                            "memory_payload_mutated": False,
                        },
                    )
                    q_text = str(packet.value).strip()
                    if critic.textual_feedback_mode in {
                        "healthbench_rubric",
                        "healthbench_axis",
                    }:
                        validation_packet = q_text
                        if not re.search(r"(?im)^\s*Q_TEXT\s*:", q_text):
                            validation_packet = "Q_TEXT:\n" + q_text
                        validate_healthbench_q_text(validation_packet)
                    future.set_result(q_text)
                    refreshed += 1
                except BaseException as error:
                    future.set_exception(error)
                    with self._frozen_q_text_lock:
                        self._frozen_q_text_futures.pop(cache_key, None)
                    raise
            else:
                cache_hits += 1
            q_text = future.result()
            metadata["textual_value"] = q_text
            metadata["critic_value"] = q_text
            metadata["actor_q_text_refreshed"] = True
            metadata["actor_q_text_critic_version"] = version
            clone["metadata"] = metadata
            rendered.append(clone)
            versions[memory_id] = version
            q_text_hashes[memory_id] = str(uuid.uuid5(uuid.NAMESPACE_URL, q_text))
        return rendered, {
            "requested": len(memories),
            "refreshed": refreshed,
            "cache_hits": cache_hits,
            "critic_versions": versions,
            "q_text_hashes": q_text_hashes,
        }

    def rerank_textual_memories(
        self,
        task_description: str,
        memories: Sequence[Dict[str, Any]],
        *,
        task_id: Any = None,
    ) -> List[Dict[str, Any]]:
        if not memories:
            return []
        final_k = min(int(getattr(self.config, "textual_rerank_k", 3)), len(memories))
        if len(memories) <= final_k:
            return list(memories)
        rerank_mode = str(
            getattr(self.config, "textual_rerank_mode", "llm_topk")
        ).lower()
        if rerank_mode == "independent_softmax":
            return self._rerank_textual_memories_with_softmax(
                task_description,
                memories,
                final_k=final_k,
                task_id=task_id,
            )
        if rerank_mode != "llm_topk":
            raise ValueError(
                "vpi.textual_rerank_mode must be llm_topk or independent_softmax"
            )
        memory_info = []
        for index, memory in enumerate(memories):
            metadata = dict(memory.get("metadata") or {})
            content = str(memory.get("content") or metadata.get("full_content") or "")
            if self.source_benchmark == "gdpval_gold":
                memory_info.append({
                    "index": index,
                    "q_text": (
                        metadata.get("textual_value")
                        or metadata.get("critic_value")
                        or content
                    ),
                })
                continue
            q_text = str(
                metadata.get("textual_value")
                or metadata.get("critic_value")
                or content
                or "No Q_TEXT available"
            )
            historical_response = str(
                metadata.get("vpi_actor_response")
                or metadata.get("vpi_source_trajectory")
                or ""
            )
            if not historical_response and content.strip() != q_text.strip():
                historical_response = content
            memory_info.append({
                "index": index,
                "memory_id": memory.get("memory_id"),
                "similarity": f"{float(memory.get('similarity', 0.0)):.3f}",
                "q_text": q_text,
                "partial_credit": float(
                    (metadata.get("reflection_diagnostics") or {}).get(
                        "partial_credit",
                        metadata.get(
                            "actor_memory_partial_credit",
                            metadata.get("partial_credit_diagnostic", 0.0),
                        ),
                    )
                    or 0.0
                ),
                "benchmark_assertions": list(
                    (metadata.get("reflection_diagnostics") or {}).get(
                        "benchmark_assertions"
                    )
                    or []
                ),
                "historical_response": (
                    historical_response or "No historical response available"
                ),
            })
        prompt = textual_rerank_prompt(
            task_description,
            json.dumps(memory_info, indent=2, ensure_ascii=False),
            final_k,
            len(memories),
        )
        # Keep the complete memory text as requested; warn before approaching
        # the 262k-token chat context rather than silently truncating it.
        if len(prompt) > 500_000:
            logger.warning(
                "Textual memory rerank prompt is %s characters; no content was truncated",
                len(prompt),
            )
        system_prompt = (
            "You are a helpful assistant that selects the most relevant memories "
            "for task solving. Return only the compact JSON array of selected "
            "integer indices requested by the user. Do not output reasoning, "
            "analysis, markdown, or any other text."
        )
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ]
        call_kwargs = {
            "temperature": float(
                getattr(self.config, "textual_rerank_temperature", 0.3)
            ),
            "max_tokens": 64,
            "extra_body": {
                "chat_template_kwargs": {"enable_thinking": False}
            },
        }
        generate_with_role = getattr(
            self.llm_provider, "generate_with_role", None
        )
        if callable(generate_with_role):
            response = generate_with_role(
                messages,
                usage_role="textual_memory_rerank",
                **call_kwargs,
            )
        else:
            response = self.llm_provider.generate(messages, **call_kwargs)
        self.audit_logger.log_prompt(
            prompt_type="textual_memory_rerank",
            system_prompt=system_prompt,
            user_prompt=prompt,
            response=response,
            region_id=self.router.route(task_description),
            context={
                "task_id": task_id,
                "candidate_count": len(memories),
                "selected_count": final_k,
                "thinking_disabled": True,
                "max_tokens": 64,
            },
        )
        match = re.search(r"\[(\s*\d+\s*(?:,\s*\d+\s*)*)\]", str(response))
        try:
            indices = json.loads(match.group(0) if match else str(response).strip())
        except Exception:
            indices = list(range(final_k))
        valid = [
            index for index in indices
            if isinstance(index, int) and 0 <= index < len(memories)
        ][:final_k]
        if not valid:
            valid = list(range(final_k))
        return [
            dict(memories[index], reranked=True, textual_reranked=True)
            for index in valid
        ]

    def _rerank_textual_memories_with_softmax(
        self,
        task_description: str,
        memories: Sequence[Dict[str, Any]],
        *,
        final_k: int,
        task_id: Any = None,
    ) -> List[Dict[str, Any]]:
        """Score memories independently, then apply a real softmax."""
        system_prompt = (
            "You independently score one memory for a task. Return valid JSON only."
        )

        def score_one(index: int, memory: Dict[str, Any]) -> Dict[str, Any]:
            metadata = dict(memory.get("metadata") or {})
            content = str(
                memory.get("content") or metadata.get("full_content") or ""
            )
            memory_info = {
                "memory_id": memory.get("memory_id"),
                "similarity": float(memory.get("similarity", 0.0)),
                "textual_value": (
                    metadata.get("textual_value")
                    or metadata.get("critic_value")
                    or "No value estimate available"
                ),
                "content": content,
            }
            prompt = textual_rerank_score_prompt(
                task_description,
                json.dumps(memory_info, indent=2, ensure_ascii=False),
            )
            response = self.llm_provider.generate(
                [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.0,
            )
            reason = ""
            try:
                payload = parse_json_object(response)
                score = float(payload["score"])
                if not math.isfinite(score):
                    raise ValueError("non-finite score")
                score = min(1.0, max(0.0, score))
                reason = str(payload.get("reason") or "")
            except Exception:
                score = min(
                    1.0,
                    max(0.0, float(memory.get("similarity", 0.0))),
                )
                reason = "Fallback to embedding similarity after score parse failure."
                logger.warning(
                    "Textual memory score parse failed for memory %s",
                    memory.get("memory_id"),
                )
            self.audit_logger.log_prompt(
                prompt_type="textual_memory_softmax_score",
                system_prompt=system_prompt,
                user_prompt=prompt,
                response=response,
                region_id=self.router.route(task_description),
                context={
                    "task_id": task_id,
                    "candidate_index": index,
                    "memory_id": memory.get("memory_id"),
                    "independent_score": score,
                    "score_reason": reason,
                },
            )
            return {
                "index": index,
                "score": score,
                "reason": reason,
            }

        workers = min(
            int(getattr(self.config, "textual_rerank_score_workers", 8)),
            len(memories),
        )
        with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
            scored = list(executor.map(
                lambda pair: score_one(*pair),
                enumerate(memories),
            ))

        temperature = float(
            getattr(self.config, "textual_rerank_softmax_temperature", 0.3)
        )
        logits = np.asarray([item["score"] for item in scored], dtype=np.float64)
        scaled = logits / max(temperature, 1e-8)
        weights = np.exp(scaled - np.max(scaled))
        probabilities = weights / weights.sum()
        for item, probability in zip(scored, probabilities):
            item["probability"] = float(probability)

        selected = sorted(
            scored,
            key=lambda item: (
                item["probability"],
                float(memories[item["index"]].get("similarity", 0.0)),
                str(memories[item["index"]].get("memory_id", "")),
            ),
            reverse=True,
        )[:final_k]
        return [
            dict(
                memories[item["index"]],
                reranked=True,
                textual_reranked=True,
                textual_rerank_mode="independent_softmax",
                textual_rerank_score=item["score"],
                textual_rerank_probability=item["probability"],
                textual_rerank_reason=item["reason"],
            )
            for item in selected
        ]

    def _evaluate_batch(
        self,
        trajectories: Sequence[Dict[str, Any]],
        *,
        epoch: int,
    ) -> List[Tuple[Dict[str, Any], List[ValueSignal], int]]:
        def evaluate_one(trajectory: Dict[str, Any]):
            task = str(trajectory["task_description"])
            region_id = self.router.route(task)
            terminal_reward = 1.0 if bool(trajectory.get("success")) else 0.0
            raw_steps = list(trajectory.get("vpi_steps") or [])
            if not raw_steps:
                raw_steps = [{
                    "state_text": str(trajectory.get("user_prompt") or task),
                    "action_text": "",
                    "observation_text": "",
                }]
            gamma = float(getattr(self.config, "credit_gamma", 1.0))
            signals: List[ValueSignal] = []
            total_steps = len(raw_steps)
            for step_index, step in enumerate(raw_steps):
                state = str(step.get("state_text") or task)
                estimate, interpretation = self.critics[region_id].estimate(
                    state,
                    audit_context={
                        "epoch": int(epoch),
                        "batch": self.batch_count + 1,
                        "task_id": trajectory.get("sample_index"),
                        "step_index": step_index,
                        "total_steps": total_steps,
                    },
                )
                discounted_return = terminal_reward * (
                    gamma ** max(0, total_steps - step_index - 1)
                )
                signals.append(ValueSignal(
                    task_id=trajectory.get("sample_index"),
                    task=task,
                    state=state,
                    action=str(step.get("action_text") or ""),
                    observation=str(step.get("observation_text") or ""),
                    trajectory=str(trajectory.get("trajectory", "")),
                    reward=discounted_return,
                    terminal_reward=terminal_reward,
                    estimate=estimate,
                    advantage=discounted_return - estimate,
                    interpretation=interpretation,
                    step_index=step_index,
                    total_steps=total_steps,
                ))
            trajectory["vpi_region_id"] = region_id
            trajectory["vpi_step_values"] = [signal.estimate for signal in signals]
            trajectory["vpi_step_returns"] = [signal.reward for signal in signals]
            trajectory["vpi_step_advantages"] = [signal.advantage for signal in signals]
            trajectory["vpi_value"] = signals[0].estimate
            trajectory["vpi_advantage"] = max(
                signals, key=lambda signal: abs(signal.advantage)
            ).advantage
            trajectory["vpi_critic_version"] = self.critics[region_id].version
            return trajectory, signals, region_id

        workers = min(int(self.config.max_workers), max(1, len(trajectories)))
        results: List[Tuple[Dict[str, Any], List[ValueSignal], int]] = []
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = [executor.submit(evaluate_one, trajectory) for trajectory in trajectories]
            for future in as_completed(futures):
                results.append(future.result())
        order = {id(trajectory): index for index, trajectory in enumerate(trajectories)}
        results.sort(key=lambda item: order[id(item[0])])
        return results

    def _reflect(
        self,
        signal: ValueSignal,
        *,
        epoch: int,
        trajectory: Dict[str, Any],
    ) -> Optional[str]:
        credit = (
            "reinforce successful reasoning" if signal.advantage > 0
            else "correct the overestimated reasoning and record its failure conditions"
        )
        credit += (
            f"; strongest credit assigned to step {signal.step_index + 1}/"
            f"{signal.total_steps}, discounted return={signal.reward:.6f}, "
            f"value={signal.estimate:.6f}, advantage={signal.advantage:.6f}"
        )
        generation_kwargs: Dict[str, Any] = {}
        if bool(self.config.disable_thinking):
            generation_kwargs["extra_body"] = {
                "chat_template_kwargs": {"enable_thinking": False}
            }
        base_prompt = reflection_prompt(
            signal.task,
            signal.trajectory,
            signal.terminal_reward,
            credit,
        )
        for attempt in range(2):
            prompt = base_prompt + (
                "\nThe JSON object must contain a non-empty reflection field."
                if attempt else ""
            )
            try:
                response = self.llm_provider.generate(
                    [
                        {"role": "system", "content": REFLECTION_SYSTEM},
                        {"role": "user", "content": prompt},
                    ],
                    temperature=0.0,
                    **generation_kwargs,
                )
            except Exception as exc:
                self.audit_logger.log_prompt(
                    prompt_type="reflection",
                    system_prompt=REFLECTION_SYSTEM,
                    user_prompt=prompt,
                    response="",
                    region_id=int(trajectory.get("vpi_region_id", 0)),
                    critic_version_before=int(
                        trajectory.get("vpi_critic_version", 0)
                    ),
                    critic_version_after=int(
                        trajectory.get("vpi_critic_version", 0)
                    ),
                    context={
                        "epoch": int(epoch),
                        "batch": self.batch_count + 1,
                        "task_id": trajectory.get("sample_index"),
                        "step_index": signal.step_index,
                        "attempt": attempt + 1,
                        "error_type": type(exc).__name__,
                        "error_message": str(exc),
                    },
                )
                raise
            self.audit_logger.log_prompt(
                prompt_type="reflection",
                system_prompt=REFLECTION_SYSTEM,
                user_prompt=prompt,
                response=response,
                region_id=int(trajectory.get("vpi_region_id", 0)),
                critic_version_before=int(trajectory.get("vpi_critic_version", 0)),
                critic_version_after=int(trajectory.get("vpi_critic_version", 0)),
                context={
                    "epoch": int(epoch),
                    "batch": self.batch_count + 1,
                    "task_id": trajectory.get("sample_index"),
                    "step_index": signal.step_index,
                    "attempt": attempt + 1,
                },
            )
            try:
                payload = parse_json_object(response)
            except Exception:
                logger.warning("VPI reflection JSON parse failed on attempt %d", attempt + 1)
                continue
            reflection_value = (
                payload.get("reflection")
                or payload.get("summary")
                or payload.get("memory")
                or ""
            )
            if not reflection_value:
                structured_keys = (
                    "approach",
                    "result",
                    "lesson",
                    "applicable_conditions",
                    "conditions",
                    "failure_warnings",
                    "failure_modes",
                )
                structured = {
                    key: payload[key]
                    for key in structured_keys
                    if payload.get(key) not in (None, "", [], {})
                }
                if structured:
                    reflection_value = structured
            if isinstance(reflection_value, dict):
                reflection = "\n".join(
                    f"{key}: {value}" for key, value in reflection_value.items()
                ).strip()
            elif isinstance(reflection_value, list):
                reflection = "\n".join(str(item) for item in reflection_value).strip()
            else:
                reflection = str(reflection_value).strip()
            if reflection:
                return reflection
            logger.warning(
                "VPI reflection missing expected text on attempt %d; keys=%s",
                attempt + 1,
                sorted(payload.keys()),
            )
        logger.warning("Skipping VPI memory because reflection generation failed")
        return None

    def _append_memory(
        self,
        *,
        trajectory: Dict[str, Any],
        signal: ValueSignal,
        reflection: str,
        region_id: int,
        epoch: int,
    ) -> str:
        memory_id = str(uuid.uuid4())
        embedding = self.embedding_provider.embed_single(reflection)
        now = datetime.now().isoformat()
        value_packet = self.critics[region_id].score_memory(
            reflection,
            audit_context={
                "epoch": int(epoch),
                "batch": self.batch_count + 1,
                "task_id": trajectory.get("sample_index"),
                "memory_id": memory_id,
                "phase": "initial_write",
            },
        )
        retrieved_ids = [
            str(memory.get("memory_id"))
            for memory_list in trajectory.get("retrieved_mems", {}).values()
            for memory in memory_list
            if memory.get("memory_id")
        ]
        metadata = {
            "full_content": reflection,
            "source_benchmark": self.source_benchmark,
            "source_algorithm": "vpi",
            "task_id": trajectory.get("sample_index"),
            "domain": trajectory.get("domain", ""),
            "subdomain": trajectory.get("subdomain", ""),
            "success": bool(trajectory.get("success")),
            "related_memory_ids": retrieved_ids,
            "q_value": float(value_packet["score"]),
            "q_visits": 0,
            "vpi_region_id": region_id,
            "vpi_value_interpretation": signal.interpretation,
            "vpi_value_packet": value_packet,
            "vpi_critic_version": self.critics[region_id].version,
            "vpi_source_advantage": abs(signal.advantage),
            "vpi_created_epoch": int(epoch),
            "vpi_source_step_index": signal.step_index,
            "vpi_source_step_count": signal.total_steps,
            "vpi_retrieval_success_count": 0,
            "vpi_retrieval_failure_count": 0,
            "vpi_empirical_success_rate": None,
            "created_at": now,
            "last_used_at": now,
        }
        payload = {"id": memory_id, "memory": reflection, "metadata": metadata}
        self.memory_service._store.add(memory_id, embedding, payload)
        self._index_memory_for_query(reflection, memory_id)
        self.memory_service.query_embeddings[reflection] = embedding
        return memory_id

    def _update_critics(self, *, epoch: int) -> int:
        updated = 0
        max_signals = int(self.config.max_signals_per_update)
        threshold = float(self.config.td_threshold)
        for region_id, critic in self.critics.items():
            signals = [
                signal for signal in self.signal_buffers[region_id]
                if abs(signal.advantage) >= threshold
            ][-max_signals:]
            self.signal_buffers[region_id].clear()
            if critic.update(
                signals,
                audit_context={
                    "epoch": int(epoch),
                    "batch": self.batch_count,
                    "update_count": self.update_count + 1,
                },
            ):
                updated += 1
                self._record_critic_update(region_id, "numeric_textgrad")
        return updated

    def _update_textual_critics(self, *, epoch: int) -> int:
        updated = 0
        max_signals = int(self.config.max_signals_per_update)
        unified = bool(
            getattr(self.config, "healthbench_unified_textgrad_update", False)
            or getattr(
                self.config, "automationbench_unified_textgrad_update", False
            )
        )
        for region_id, critic in self.critics.items():
            signals = self.textual_signal_buffers[region_id][-max_signals:]
            self.textual_signal_buffers[region_id].clear()
            if not signals:
                continue
            if unified:
                for signal in signals:
                    if critic.update_textual(
                        [signal],
                        audit_context={
                            "epoch": int(epoch),
                            "batch": self.batch_count,
                            "update_count": self.update_count + 1,
                            "task_id": signal.task_id,
                            "step_index": signal.step_index,
                            "value_mode": "textual_dynamic",
                        },
                    ):
                        updated += 1
                        self._record_critic_update(
                            region_id, "healthbench_unified_single_textgrad"
                        )
                continue
            workers = min(int(self.config.max_workers), max(1, len(signals)))
            with ThreadPoolExecutor(max_workers=workers) as executor:
                futures = {
                    executor.submit(
                        self._compute_textual_td,
                        critic,
                        signal,
                        {
                            "epoch": int(epoch),
                            "batch": self.batch_count,
                            "update_count": self.update_count + 1,
                            "task_id": signal.task_id,
                            "step_index": signal.step_index,
                        },
                    ): signal
                    for signal in signals
                }
                for future in as_completed(futures):
                    td_error = future.result()
                    futures[future].td_error_node = td_error
                    futures[future].td_feedback = str(td_error.value)
            if critic.update_textual(
                signals,
                audit_context={
                    "epoch": int(epoch),
                    "batch": self.batch_count,
                    "update_count": self.update_count + 1,
                    "value_mode": "textual_dynamic",
                    **self._self_batch_context(signals),
                },
            ):
                updated += 1
                self._record_critic_update(region_id, "textual_td_backward")
        return updated

    def _update_epoch_end_single_td_critics(self, *, epoch: int) -> Tuple[int, int]:
        """Consume every buffered trajectory TD after an epoch barrier.

        A frozen-memory Single-vs-Group comparison must not let Single alter
        later actor requests inside the same epoch.  We therefore process the
        complete epoch only here.  Signals for a region are deliberately
        serial: each trajectory observes the criterion produced by the prior
        trajectory in that region.  Regions remain independent.
        """
        pending = {
            region_id: list(signals)
            for region_id, signals in self.textual_signal_buffers.items()
            if signals
        }
        for signals in self.textual_signal_buffers.values():
            signals.clear()
        if not pending:
            self.last_single_textgrad_stats = {
                "epoch": int(epoch),
                "critic_attempted": 0,
                "critic_changed": 0,
                "critic_noop": 0,
                "critic_failed": 0,
                "failure_types": {},
            }
            return 0, 0

        unified = bool(
            getattr(self.config, "healthbench_unified_textgrad_update", False)
            or getattr(
                self.config, "automationbench_unified_textgrad_update", False
            )
        )

        def update_region(
            region_id: int,
            signals: Sequence[TextualValueSignal],
        ) -> Tuple[int, int, int, Dict[str, int]]:
            critic = self.critics[region_id]
            regional_peer_task_ids = sorted({
                str(item.task_id) for item in signals
            })
            changed = 0
            consumed = 0
            reasons: Dict[str, int] = defaultdict(int)
            for signal in signals:
                audit_context = {
                    "epoch": int(epoch),
                    "batch": self.batch_count,
                    "update_count": self.update_count + 1,
                    "task_id": signal.task_id,
                    "regional_peer_task_ids": regional_peer_task_ids,
                    "step_index": signal.step_index,
                    "textual_update_trigger": "epoch_end_single_td",
                    "single_trajectory_update": True,
                }
                if not unified:
                    td_error = self._compute_textual_td(critic, signal, audit_context)
                    signal.td_error_node = td_error
                    signal.td_feedback = str(td_error.value)
                consumed += 1
                if critic.update_textual([signal], audit_context=audit_context):
                    changed += 1
                if unified:
                    update = dict(getattr(critic, "last_unified_update", {}) or {})
                    reasons[str(update.get("status") or "noop")] += 1
                    for axis in update.get("changed_axes") or []:
                        reasons[f"axis_changed:{axis}"] += 1
                    for axis in update.get("abstained_axes") or []:
                        reasons[f"axis_abstained:{axis}"] += 1
                    for axis in update.get("preserved_axes") or []:
                        reasons[f"axis_preserved:{axis}"] += 1
                    failure_type = update.get("failure_type")
                    if failure_type:
                        reasons[f"failure:{failure_type}"] += 1
            return region_id, changed, consumed, dict(reasons)

        updated = 0
        consumed = 0
        aggregate_reasons: Dict[str, int] = defaultdict(int)
        workers = min(int(self.config.max_workers), max(1, len(pending)))
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(update_region, region_id, signals): region_id
                for region_id, signals in pending.items()
            }
            for future in as_completed(futures):
                region_id, changed, region_consumed, region_reasons = future.result()
                consumed += region_consumed
                for reason, count in region_reasons.items():
                    aggregate_reasons[reason] += int(count)
                if changed:
                    updated += changed
                    self._record_critic_update(region_id, "textual_epoch_single_td")
        if unified:
            failures = {
                key.split(":", 1)[1]: int(value)
                for key, value in aggregate_reasons.items()
                if key.startswith("failure:")
            }
            self.last_single_textgrad_stats = {
                "epoch": int(epoch),
                "critic_attempted": consumed,
                "critic_changed": int(aggregate_reasons.get("changed", 0)),
                "critic_noop": int(aggregate_reasons.get("noop", 0)),
                "critic_failed": int(aggregate_reasons.get("failed", 0)),
                "failure_types": failures,
                "axis_outcomes": {
                    axis: {
                        outcome: int(aggregate_reasons.get(
                            f"axis_{outcome}:{axis}", 0
                        ))
                        for outcome in ("changed", "abstained", "preserved")
                    }
                    for axis in HEALTHBENCH_AXES
                },
            }
        return updated, consumed

    @staticmethod
    def _compute_textual_td(
        critic: RegionalTextGradCritic,
        signal: TextualValueSignal,
        audit_context: Dict[str, Any],
    ):
        if signal.value_node is None:
            raise ValueError("textual signal is missing its TextGrad value node")
        if critic.trajectory_q_mode:
            if signal.outcome_feedback is not None:
                if critic.textual_feedback_mode == "gdpval_rubric":
                    return critic.gdpval_textual_td_error(
                        signal.value_node,
                        signal.task,
                        signal.trajectory,
                        signal.outcome_feedback,
                        audit_context=audit_context,
                    )
                if critic.textual_feedback_mode == "healthbench_axis":
                    return critic.healthbench_axis_textual_td_error(
                        signal.value_node,
                        signal.task,
                        signal.trajectory,
                        signal.outcome_feedback,
                        audit_context=audit_context,
                    )
                return critic.healthbench_textual_td_error(
                    signal.value_node,
                    signal.task,
                    signal.trajectory,
                    signal.outcome_feedback,
                    audit_context=audit_context,
                )
            if critic.textual_update_mode == "direct_td_batch":
                return critic.trajectory_direct_td_error(
                    signal.value_node,
                    signal.task,
                    signal.trajectory,
                    signal.terminal_reward,
                    audit_context=audit_context,
                )
            return critic.trajectory_textual_td_error(
                signal.value_node,
                signal.task,
                signal.trajectory,
                signal.terminal_reward,
                audit_context=audit_context,
            )
        return critic.textual_td_error(
            signal.value_node,
            signal.terminal_reward,
            audit_context=audit_context,
        )

    def _update_ready_textual_memory_critics(
        self,
        *,
        epoch: int,
        flush_partial: bool = False,
    ) -> Tuple[int, int]:
        """Update regions whose queue contains a full batch of written memories."""
        memories_per_update = int(
            getattr(self.config, "textual_memories_per_update", 6)
        )
        ready: Dict[
            int, List[Tuple[List[str], List[TextualValueSignal]]]
        ] = {}
        for region_id, buffer in self.textual_memory_signal_buffers.items():
            full_batch_count = len(buffer) // memories_per_update
            consumed = full_batch_count * memories_per_update
            if flush_partial and len(buffer) > consumed:
                consumed = len(buffer)
            if consumed <= 0:
                continue
            selected = buffer[:consumed]
            del buffer[:consumed]
            ready[region_id] = []
            for offset in range(0, consumed, memories_per_update):
                memory_batch = selected[offset : offset + memories_per_update]
                ready[region_id].append(
                    (
                        [memory_id for memory_id, _ in memory_batch],
                        [signal for _, signal in memory_batch],
                    )
                )

        total_memory_batches = sum(len(batches) for batches in ready.values())
        if total_memory_batches == 0:
            return 0, 0

        td_jobs = []
        for region_id, batches in ready.items():
            critic = self.critics[region_id]
            for memory_batch_index, (memory_ids, signals) in enumerate(batches):
                for signal in signals:
                    td_jobs.append(
                        (
                            critic,
                            signal,
                            region_id,
                            memory_batch_index,
                            memory_ids,
                        )
                    )

        workers = min(int(self.config.max_workers), max(1, len(td_jobs)))
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(
                    self._compute_textual_td,
                    critic,
                    signal,
                    {
                        "epoch": int(epoch),
                        "batch": self.batch_count,
                        "update_count": self.update_count + 1,
                        "task_id": signal.task_id,
                        "step_index": signal.step_index,
                        "textual_update_trigger": "region_memory_count",
                        "memory_batch_index": memory_batch_index,
                        "memory_batch_size": len(memory_ids),
                        "partial_memory_batch": len(memory_ids) < memories_per_update,
                        "memory_ids": memory_ids,
                    },
                ): signal
                for (
                    critic,
                    signal,
                    _,
                    memory_batch_index,
                    memory_ids,
                ) in td_jobs
            }
            for future in as_completed(futures):
                signal = futures[future]
                try:
                    td_error = future.result()
                except Exception as error:
                    signal.td_error_node = None
                    signal.td_feedback = ""
                    logger.warning(
                        "Skipping textual TD signal after generation failure "
                        "task_id=%s region=%s: %s",
                        signal.task_id,
                        self.router.route(signal.task),
                        error,
                    )
                    continue
                signal.td_error_node = td_error
                signal.td_feedback = str(td_error.value)
                self.last_textual_td_by_task_id[str(signal.task_id)] = (
                    signal.td_feedback
                )

        def update_region(region_id: int) -> Tuple[int, List[int]]:
            successful_batch_sizes: List[int] = []
            critic = self.critics[region_id]
            for memory_batch_index, (memory_ids, signals) in enumerate(ready[region_id]):
                if critic.update_textual(
                    signals,
                    audit_context={
                        "epoch": int(epoch),
                        "batch": self.batch_count,
                        "update_count": self.update_count + 1,
                        "value_mode": "textual_dynamic",
                        "textual_update_trigger": "region_memory_count",
                        "memory_batch_index": memory_batch_index,
                        "memory_batch_size": len(memory_ids),
                        "partial_memory_batch": len(memory_ids) < memories_per_update,
                        "memory_ids": memory_ids,
                        **self._self_batch_context(signals),
                    },
                ):
                    successful_batch_sizes.append(len(memory_ids))
            return region_id, successful_batch_sizes

        region_workers = min(int(self.config.max_workers), max(1, len(ready)))
        successful_by_region: Dict[int, List[int]] = {}
        with ThreadPoolExecutor(max_workers=region_workers) as executor:
            futures = {
                executor.submit(update_region, region_id): region_id
                for region_id in ready
            }
            for future in as_completed(futures):
                region_id, successful_batch_sizes = future.result()
                successful_by_region[region_id] = successful_batch_sizes

        for region_id, successful_batch_sizes in successful_by_region.items():
            for batch_size in successful_batch_sizes:
                self._record_critic_update(
                    region_id,
                    (
                        "textual_region_memory_partial_flush"
                        if batch_size < memories_per_update
                        else "textual_region_memory_batch"
                    ),
                )
        updated_regions = sum(
            1 for batch_sizes in successful_by_region.values() if batch_sizes
        )
        return updated_regions, total_memory_batches

    def _force_missing_textual_region_updates(
        self,
        *,
        epoch: int,
    ) -> Tuple[int, List[int]]:
        """Retry one update for regions that saw data but never changed."""
        if not bool(getattr(
            self.config,
            "textual_force_region_update_at_epoch_end",
            False,
        )):
            return 0, []

        missing = sorted(
            set(self.textual_epoch_signal_cache)
            - self.textual_regions_updated_this_epoch
        )
        if not missing:
            return 0, []

        batch_size = int(getattr(self.config, "textual_memories_per_update", 6))
        jobs = [
            (region_id, signal)
            for region_id in missing
            for signal in self.textual_epoch_signal_cache[region_id][-batch_size:]
        ]

        def refresh_signal(
            region_id: int,
            signal: TextualValueSignal,
        ) -> Tuple[int, TextualValueSignal]:
            critic = self.critics[region_id]
            if critic.trajectory_q_mode:
                # One complete trajectory owns exactly one Q_TEXT. A forced
                # regional update may create fresh TD feedback, but not a new Q.
                value_node = signal.value_node
                if value_node is None:
                    raise ValueError(
                        "trajectory signal is missing its original Q_TEXT node"
                    )
            else:
                value_node = critic.evaluate_textual_variable(
                    signal.state,
                    signal.action,
                    audit_context={
                        "epoch": int(epoch),
                        "batch": self.batch_count,
                        "task_id": signal.task_id,
                        "step_index": signal.step_index,
                        "textual_update_trigger": "epoch_forced_update",
                        "phase": "forced_value_refresh",
                    },
                )
            refreshed = TextualValueSignal(
                task_id=signal.task_id,
                task=signal.task,
                state=signal.state,
                action=signal.action,
                trajectory=signal.trajectory,
                terminal_reward=signal.terminal_reward,
                textual_value=str(value_node.value),
                step_index=signal.step_index,
                total_steps=signal.total_steps,
                value_node=value_node,
                outcome_feedback=signal.outcome_feedback,
            )
            td_error = self._compute_textual_td(
                critic,
                refreshed,
                {
                    "epoch": int(epoch),
                    "batch": self.batch_count,
                    "task_id": refreshed.task_id,
                    "step_index": refreshed.step_index,
                    "textual_update_trigger": "epoch_forced_update",
                    "phase": "forced_td_refresh",
                },
            )
            refreshed.td_error_node = td_error
            refreshed.td_feedback = str(td_error.value)
            return region_id, refreshed

        refreshed_by_region: Dict[int, List[TextualValueSignal]] = defaultdict(list)
        workers = min(int(self.config.max_workers), max(1, len(jobs)))
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(refresh_signal, region_id, signal): region_id
                for region_id, signal in jobs
            }
            for future in as_completed(futures):
                region_id, signal = future.result()
                refreshed_by_region[region_id].append(signal)

        def update_region(region_id: int) -> Tuple[int, bool]:
            signals = refreshed_by_region.get(region_id, [])
            if not signals:
                return region_id, False
            changed = self.critics[region_id].update_textual(
                signals,
                audit_context={
                    "epoch": int(epoch),
                    "batch": self.batch_count,
                    "update_count": self.update_count + 1,
                    "value_mode": "textual_dynamic",
                    "textual_update_trigger": "epoch_forced_update",
                    "signal_count": len(signals),
                    **self._self_batch_context(signals),
                },
            )
            return region_id, bool(changed)

        successful: List[int] = []
        failed: List[int] = []
        region_workers = min(int(self.config.max_workers), max(1, len(missing)))
        with ThreadPoolExecutor(max_workers=region_workers) as executor:
            futures = {
                executor.submit(update_region, region_id): region_id
                for region_id in missing
            }
            for future in as_completed(futures):
                region_id, changed = future.result()
                if changed:
                    successful.append(region_id)
                    self._record_critic_update(
                        region_id,
                        "textual_epoch_forced_update",
                    )
                else:
                    failed.append(region_id)
        return len(successful), sorted(failed)

    def _flush_automationbench_task_groups(
        self, *, epoch: int
    ) -> Tuple[int, List[int]]:
        """Apply one public-evidence Group TextGrad step per changed task window."""
        by_region: Dict[
            int, List[Tuple[str, List[Dict[str, Any]], str]]
        ] = defaultdict(list)
        version_counts: Dict[str, int] = defaultdict(int)
        trajectory_references = 0
        for task_id, versions in self.trajectory_versions_by_task_id.items():
            if len(versions) < 2:
                continue
            selected_versions = self._sample_automationbench_group_versions(
                task_id=str(task_id),
                versions=versions,
                epoch=epoch,
            )
            fingerprint = str(uuid.uuid5(
                uuid.NAMESPACE_URL,
                json.dumps(
                    {str(task_id): selected_versions},
                    ensure_ascii=False,
                    sort_keys=True,
                ),
            ))
            if self.contrast_fingerprint_by_task_id.get(str(task_id)) == fingerprint:
                continue
            region_id = int(versions[-1].get("region_id", 0))
            by_region[region_id].append(
                (str(task_id), selected_versions, fingerprint)
            )
            version_counts[str(len(selected_versions))] += 1
            trajectory_references += len(selected_versions)

        if not by_region:
            self.last_group_advantage_stats = {
                "epoch": int(epoch),
                "critic_attempted": 0,
                "critic_changed": 0,
                "critic_noop": 0,
                "critic_failed": 0,
                "failure_types": {},
                "version_counts": {},
                "trajectory_references_consumed": 0,
            }
            return 0, []

        def update_region(
            region_id: int,
        ) -> Tuple[int, int, int, int, Dict[str, int]]:
            attempted = changed = failed = 0
            reasons: Dict[str, int] = defaultdict(int)
            critic = self.critics[region_id]
            regional_peer_task_ids = sorted(
                task_id for task_id, _, _ in by_region[region_id]
            )
            for task_id, versions, fingerprint in sorted(by_region[region_id]):
                attempted += 1
                try:
                    did_change = critic.update_textual_from_contrasts(
                        {task_id: versions},
                        audit_context={
                            "epoch": int(epoch),
                            "batch": self.batch_count,
                            "update_count": self.update_count + 1,
                            "textual_update_trigger": (
                                "epoch_end_automationbench_task_group"
                            ),
                            "group_task_id": task_id,
                            "regional_peer_task_ids": regional_peer_task_ids,
                            "one_task_group": True,
                            "group_sampling": str(getattr(
                                self.config,
                                "automationbench_group_sampling",
                                "latest",
                            )),
                            "selected_epochs": [
                                int(item.get("epoch", 0)) for item in versions
                            ],
                            "retrieved_memory_ids_by_epoch": {
                                str(item.get("epoch")): list(
                                    item.get("retrieved_memory_ids") or []
                                )
                                for item in versions
                            },
                        },
                    )
                except Exception as error:
                    failed += 1
                    reasons["failed"] += 1
                    reasons[f"failure:{type(error).__name__}"] += 1
                    logger.exception(
                        "AutomationBench Group TextGrad failed region=%s task=%s epoch=%s",
                        region_id,
                        task_id,
                        epoch,
                    )
                else:
                    update = dict(critic.last_unified_update or {})
                    status = str(update.get("status") or "noop")
                    reasons[status] += 1
                    failure_type = update.get("failure_type")
                    if failure_type:
                        reasons[f"failure:{failure_type}"] += 1
                    if did_change:
                        changed += 1
                finally:
                    # A failed/no-op window is consumed. The next epoch's new
                    # trajectory creates a new deterministic evidence window.
                    self.contrast_fingerprint_by_task_id[task_id] = fingerprint
            return region_id, attempted, changed, failed, dict(reasons)

        attempted = changed = failed_calls = 0
        failed_regions: List[int] = []
        aggregate: Dict[str, int] = defaultdict(int)
        workers = min(int(self.config.max_workers), max(1, len(by_region)))
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(update_region, region_id): region_id
                for region_id in by_region
            }
            for future in as_completed(futures):
                region_id, region_attempted, region_changed, region_failed, reasons = (
                    future.result()
                )
                attempted += region_attempted
                changed += region_changed
                failed_calls += region_failed
                if region_failed:
                    failed_regions.append(region_id)
                if region_changed:
                    self._record_critic_update(
                        region_id, "automationbench_task_group_textgrad"
                    )
                for reason, count in reasons.items():
                    aggregate[reason] += int(count)

        self.last_group_advantage_stats = {
            "epoch": int(epoch),
            "eligible_task_groups": attempted,
            "critic_calls": attempted,
            "critic_attempted": attempted,
            "critic_changed": changed,
            "critic_noop": int(aggregate.get("noop", 0)),
            "critic_failed": max(failed_calls, int(aggregate.get("failed", 0))),
            "failure_types": {
                key.split(":", 1)[1]: int(value)
                for key, value in aggregate.items()
                if key.startswith("failure:")
            },
            "group_update_reasons": dict(aggregate),
            "version_counts": dict(version_counts),
            "trajectory_references_consumed": trajectory_references,
        }
        return changed, sorted(set(failed_regions))

    def _flush_all_sample_contrasts(self, *, epoch: int) -> Tuple[int, List[int]]:
        """Apply one contrast-only update per changed region at epoch end."""
        if bool(
            getattr(
                self.config, "automationbench_unified_textgrad_update", False
            )
            and getattr(
                self.config, "automationbench_task_group_textgrad", False
            )
        ):
            return self._flush_automationbench_task_groups(epoch=epoch)
        if not bool(getattr(
            self.config,
            "healthbench_all_sample_contrast_learning",
            False,
        )):
            return 0, []
        if bool(getattr(self.config, "healthbench_group_advantage_td", False)):
            block_epochs = int(getattr(
                self.config, "healthbench_group_advantage_block_epochs", 4
            ))
            if int(epoch) % block_epochs:
                return 0, []
        if bool(getattr(self.config, "healthbench_group_advantage_one_task_per_update", False)):
            spread_buckets = {
                axis: {"zero": 0, "marginal": 0, "moderate": 0, "strong": 0}
                for axis in HEALTHBENCH_AXES
            }
            version_counts: Dict[str, int] = defaultdict(int)
            eligible_task_groups = 0
            neutral_task_groups = 0
            trajectory_references = 0
            group_update_reasons: Dict[str, int] = defaultdict(int)
            by_region: Dict[int, List[Tuple[str, List[Dict[str, Any]], str]]] = defaultdict(list)
            for task_id, versions in self.trajectory_versions_by_task_id.items():
                if not 2 <= len(versions) <= int(self.config.healthbench_self_batch_size):
                    continue
                eligible_task_groups += 1
                version_counts[str(len(versions))] += 1
                trajectory_references += len(versions)
                directional = False
                for axis in HEALTHBENCH_AXES:
                    values = [
                        float((item.get("axis_scores") or {})[axis])
                        for item in versions
                        if (item.get("axis_scores") or {}).get(axis) is not None
                    ]
                    if len(values) < 2:
                        continue
                    spread = max(values) - min(values)
                    if spread == 0.0:
                        bucket = "zero"
                    elif spread < float(getattr(
                        self.config,
                        "healthbench_group_advantage_moderate_spread",
                        0.15,
                    )):
                        bucket = "marginal"
                        directional = True
                    elif spread < float(getattr(
                        self.config,
                        "healthbench_group_advantage_strong_spread",
                        0.4,
                    )):
                        bucket = "moderate"
                        directional = True
                    else:
                        bucket = "strong"
                        directional = True
                    spread_buckets[axis][bucket] += 1
                if not directional:
                    neutral_task_groups += 1
                region_id = int(versions[-1].get("region_id", 0))
                fingerprint = str(uuid.uuid5(uuid.NAMESPACE_URL, json.dumps(
                    {str(task_id): versions}, ensure_ascii=False, sort_keys=True,
                )))
                if self.contrast_fingerprint_by_task_id.get(str(task_id)) != fingerprint:
                    by_region[region_id].append((str(task_id), list(versions), fingerprint))

            def update_region(
                region_id: int,
            ) -> Tuple[int, int, int, int, Dict[str, int]]:
                changed = 0
                attempted = 0
                failed_count = 0
                reasons: Dict[str, int] = defaultdict(int)
                for task_id, versions, fingerprint in sorted(by_region[region_id]):
                    memory_ids = {
                        str(item.get("epoch")): (
                            [str(value) for value in item.get("retrieved_memory_ids") or []]
                            or [
                                str(memory.get("memory_id") or "")
                                for memory in item.get("retrieved_memories") or []
                            ]
                        )
                        for item in versions
                    }
                    attempted += 1
                    try:
                        did_change = self.critics[
                            region_id
                        ].update_textual_from_contrasts(
                            {task_id: versions}, audit_context={
                                "epoch": int(epoch), "batch": self.batch_count,
                                "update_count": self.update_count + 1,
                                "textual_update_trigger": "epoch_end_one_task_group",
                                "contrast_task_count": 1, "one_task_group": True,
                                "strict_update": False,
                                "group_task_id": task_id,
                                "retrieved_memory_ids_by_epoch": memory_ids,
                            },
                        )
                    except Exception:
                        failed_count += 1
                        reasons["failed"] += 1
                        reasons["failure:unexpected_exception"] += 1
                        self.contrast_fingerprint_by_task_id[task_id] = fingerprint
                        logger.exception(
                            "One-task Group TD failed region=%s task=%s epoch=%s",
                            region_id,
                            task_id,
                            epoch,
                        )
                        continue
                    self.contrast_fingerprint_by_task_id[task_id] = fingerprint
                    if bool(getattr(
                        self.config, "healthbench_unified_textgrad_update", False
                    )):
                        update = dict(getattr(
                            self.critics[region_id], "last_unified_update", {}
                        ) or {})
                        reasons[str(update.get("status") or "noop")] += 1
                        for axis in update.get("changed_axes") or []:
                            reasons[f"axis_changed:{axis}"] += 1
                        for axis in update.get("abstained_axes") or []:
                            reasons[f"axis_abstained:{axis}"] += 1
                        for axis in update.get("preserved_axes") or []:
                            reasons[f"axis_preserved:{axis}"] += 1
                        failure_type = update.get("failure_type")
                        if failure_type:
                            reasons[f"failure:{failure_type}"] += 1
                    else:
                        reason = str(getattr(
                            self.critics[region_id], "last_group_update_reason", ""
                        ) or "unclassified_noop")
                        reasons[reason] += 1
                    if did_change:
                        changed += 1
                return region_id, attempted, changed, failed_count, dict(reasons)

            successful = 0
            attempted_calls = 0
            failed: List[int] = []
            with ThreadPoolExecutor(max_workers=min(int(self.config.max_workers), max(1, len(by_region)))) as executor:
                futures = {executor.submit(update_region, region_id): region_id for region_id in by_region}
                for future in as_completed(futures):
                    region_id = futures[future]
                    try:
                        (
                            _, region_attempted, changed, region_failed,
                            region_reasons,
                        ) = future.result()
                    except Exception:
                        failed.append(region_id)
                        logger.exception("One-task Group TD failed region=%s epoch=%s", region_id, epoch)
                        continue
                    attempted_calls += region_attempted
                    if region_failed:
                        failed.append(region_id)
                    if changed:
                        successful += changed
                        self._record_critic_update(region_id, "textual_epoch_one_task_group")
                    for reason, count in region_reasons.items():
                        group_update_reasons[reason] += int(count)
            critic_calls = attempted_calls
            failed_calls = int(group_update_reasons.get("failed", 0))
            noop_calls = int(group_update_reasons.get("noop", 0))
            failure_types = {
                reason.split(":", 1)[1]: int(count)
                for reason, count in group_update_reasons.items()
                if reason.startswith("failure:")
            }
            self.last_group_advantage_stats = {
                "epoch": int(epoch),
                "eligible_task_groups": eligible_task_groups,
                "neutral_task_groups": neutral_task_groups,
                "all_axes_zero_task_groups": neutral_task_groups,
                "critic_calls": critic_calls,
                "changed_task_groups": successful,
                "critic_attempted": critic_calls,
                "critic_changed": successful,
                "critic_noop": noop_calls,
                "critic_failed": failed_calls,
                "failure_types": failure_types,
                "axis_outcomes": {
                    axis: {
                        outcome: int(group_update_reasons.get(
                            f"axis_{outcome}:{axis}", 0
                        ))
                        for outcome in ("changed", "abstained", "preserved")
                    }
                    for axis in HEALTHBENCH_AXES
                },
                "abstained_task_groups": int(
                    group_update_reasons.get("empty_critic_credit", 0)
                ),
                "group_update_reasons": {
                    "zero_spread": int(neutral_task_groups),
                    **dict(group_update_reasons),
                },
                "trajectory_references_consumed": trajectory_references,
                "version_counts": dict(version_counts),
                "axis_spread_buckets": spread_buckets,
                "graded_axis_groups": sum(
                    sum(bucket.values()) for bucket in spread_buckets.values()
                ),
                "zero_axis_groups": sum(
                    bucket["zero"] for bucket in spread_buckets.values()
                ),
                "zero_plus_marginal_axis_groups": sum(
                    bucket["zero"] + bucket["marginal"]
                    for bucket in spread_buckets.values()
                ),
            }
            return successful, sorted(failed)
        versions_by_region: Dict[int, Dict[str, List[Dict[str, Any]]]] = defaultdict(dict)
        for task_id, versions in self.trajectory_versions_by_task_id.items():
            if len(versions) < 2:
                continue
            region_id = int(versions[-1].get("region_id", 0))
            versions_by_region[region_id][str(task_id)] = list(versions)

        ready: Dict[int, Tuple[str, Dict[str, List[Dict[str, Any]]]]] = {}
        for region_id, task_versions in versions_by_region.items():
            fingerprint = str(uuid.uuid5(
                uuid.NAMESPACE_URL,
                json.dumps(task_versions, ensure_ascii=False, sort_keys=True),
            ))
            if self.contrast_fingerprint_by_region.get(region_id) == fingerprint:
                continue
            ready[region_id] = (fingerprint, task_versions)
        if not ready:
            return 0, []

        def update_region(region_id: int) -> Tuple[int, str, bool]:
            fingerprint, task_versions = ready[region_id]
            changed = self.critics[region_id].update_textual_from_contrasts(
                task_versions,
                audit_context={
                    "epoch": int(epoch),
                    "batch": self.batch_count,
                    "update_count": self.update_count + 1,
                    "value_mode": "textual_dynamic",
                    "textual_update_trigger": "epoch_end_all_sample_contrast",
                    "contrast_task_count": len(task_versions),
                },
            )
            return region_id, fingerprint, bool(changed)

        successful: List[int] = []
        failed: List[int] = []
        workers = min(int(self.config.max_workers), max(1, len(ready)))
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(update_region, region_id): region_id
                for region_id in ready
            }
            for future in as_completed(futures):
                submitted_region_id = futures[future]
                try:
                    region_id, fingerprint, changed = future.result()
                except Exception:
                    fingerprint = ready[submitted_region_id][0]
                    self.contrast_fingerprint_by_region[
                        submitted_region_id
                    ] = fingerprint
                    failed.append(submitted_region_id)
                    logger.warning(
                        "Skipping failed all-sample contrast update region=%s epoch=%s",
                        submitted_region_id,
                        epoch,
                        exc_info=True,
                    )
                    continue
                # Mark the evidence window consumed even when the optimizer
                # produces no edit; a future trajectory changes the fingerprint.
                self.contrast_fingerprint_by_region[region_id] = fingerprint
                if changed:
                    successful.append(region_id)
                    self._record_critic_update(
                        region_id,
                        "textual_epoch_all_sample_contrast",
                    )
                else:
                    failed.append(region_id)
        return len(successful), sorted(failed)

    def flush_pending_textual_memory_critics(self, *, epoch: int) -> Dict[str, Any]:
        """Finish one textual epoch, then refresh updated regions once."""
        if not bool(getattr(
            self.config, "healthbench_criterion_updates_enabled", True
        )):
            buffered_signals = sum(
                len(signals) for signals in self.textual_signal_buffers.values()
            )
            buffered_memories = sum(
                len(signals)
                for signals in self.textual_memory_signal_buffers.values()
            )
            for signals in self.textual_signal_buffers.values():
                signals.clear()
            for signals in self.textual_memory_signal_buffers.values():
                signals.clear()
            self.last_single_textgrad_stats = {
                "epoch": int(epoch),
                "criterion_updates_enabled": False,
                "critic_attempted": 0,
                "critic_changed": 0,
                "critic_noop": 0,
                "critic_failed": 0,
                "failure_types": {},
                "buffered_signals_discarded": int(buffered_signals),
            }
            self.last_group_advantage_stats = {
                "epoch": int(epoch),
                "criterion_updates_enabled": False,
                "critic_attempted": 0,
                "critic_changed": 0,
                "critic_noop": 0,
                "critic_failed": 0,
                "failure_types": {},
            }
            return {
                "epoch": int(epoch),
                "criterion_updates_enabled": False,
                "updated_regions": 0,
                "textual_epoch_single_td_updates": 0,
                "textual_epoch_single_td_signals_consumed": 0,
                "textual_buffered_signals_discarded": int(buffered_signals),
                "textual_buffered_memories_discarded": int(buffered_memories),
                "group_advantage": dict(self.last_group_advantage_stats),
                "unified_single_textgrad": dict(self.last_single_textgrad_stats),
            }
        update_trigger = str(
            getattr(self.config, "textual_update_trigger", "batch_interval")
        ).lower()
        unified_group_only = self._unified_task_group_mode()
        flush_enabled = bool(
            getattr(self.config, "textual_flush_partial_at_epoch_end", False)
        )
        force_enabled = bool(getattr(
            self.config,
            "textual_force_region_update_at_epoch_end",
            False,
        ))
        reeval_at_epoch_end = bool(getattr(
            self.config,
            "textual_reeval_at_epoch_end",
            False,
        ))
        if update_trigger not in {"region_memory_count", "epoch_end"}:
            return {}

        updated_regions = 0
        memory_batches = 0
        single_td_updates = 0
        single_td_signals_consumed = 0
        if update_trigger == "epoch_end" and not unified_group_only:
            single_td_updates, single_td_signals_consumed = (
                self._update_epoch_end_single_td_critics(epoch=epoch)
            )
            updated_regions = single_td_updates
        elif flush_enabled and not unified_group_only:
            updated_regions, memory_batches = self._update_ready_textual_memory_critics(
                epoch=epoch,
                flush_partial=True,
            )
        self.textual_memory_batches_processed += memory_batches
        forced_updates, forced_failed_regions = (
            self._force_missing_textual_region_updates(epoch=epoch)
            if (
                update_trigger == "region_memory_count"
                and force_enabled
                and not unified_group_only
            )
            else (0, [])
        )
        contrast_updates, contrast_failed_regions = (
            self._flush_all_sample_contrasts(epoch=epoch)
            if unified_group_only or update_trigger == "region_memory_count"
            else (0, [])
        )
        total_changed_units = updated_regions + forced_updates + contrast_updates

        if total_changed_units:
            self.update_count += 1
            if (
                str(getattr(
                    self.config, "healthbench_actor_memory_mode", "online"
                )).lower() != "frozen"
                and
                bool(getattr(self.config, "reeval_enabled", True))
                and not reeval_at_epoch_end
                and self.update_count % int(self.config.reeval_every_updates) == 0
            ):
                self.reestimate_stale_memories()

        epoch_updated_regions = sorted(self.textual_regions_updated_this_epoch)
        epoch_memories_reevaluated = 0
        epoch_reevaluation_stats: Dict[str, Any] = {
            "attempted": 0,
            "succeeded": 0,
            "failed": 0,
            "failed_memory_ids": [],
        }
        if (
            reeval_at_epoch_end
            and epoch_updated_regions
            and str(getattr(
                self.config, "healthbench_actor_memory_mode", "online"
            )).lower() != "frozen"
        ):
            epoch_memories_reevaluated = self.reestimate_stale_memories(
                region_ids=epoch_updated_regions,
                recent_limit=0,
                phase="epoch_end_trajectory_q_reevaluation",
            )
            epoch_reevaluation_stats = dict(self._last_reevaluation_stats)

        pending_memories = {
            str(region_id): len(buffer)
            for region_id, buffer in sorted(
                self.textual_memory_signal_buffers.items()
            )
            if buffer
        }
        stats: Dict[str, Any] = {
            "epoch": int(epoch),
            "updated_regions": len(epoch_updated_regions),
            "updated_task_or_memory_units": total_changed_units,
            "textual_update_trigger": update_trigger,
            "textual_memories_per_update": int(
                getattr(self.config, "textual_memories_per_update", 6)
            ),
            "textual_memory_batches_this_batch": memory_batches,
            "textual_memory_batches_processed": self.textual_memory_batches_processed,
            "textual_pending_memories": sum(pending_memories.values()),
            "textual_pending_memories_by_region": pending_memories,
            "textual_partial_flush": flush_enabled,
            "textual_forced_updates": forced_updates,
            "textual_forced_failed_regions": forced_failed_regions,
            "textual_all_sample_contrast_updates": contrast_updates,
            "textual_all_sample_contrast_failed_regions": contrast_failed_regions,
            "textual_epoch_single_td_updates": single_td_updates,
            "textual_epoch_single_td_signals_consumed": single_td_signals_consumed,
            "group_advantage": dict(self.last_group_advantage_stats),
            "unified_single_textgrad": dict(self.last_single_textgrad_stats),
            "textual_epoch_updated_regions": epoch_updated_regions,
            "textual_epoch_memories_reevaluated": epoch_memories_reevaluated,
            "textual_epoch_reevaluation_attempted": int(
                epoch_reevaluation_stats["attempted"]
            ),
            "textual_epoch_reevaluation_failed": int(
                epoch_reevaluation_stats["failed"]
            ),
            "textual_epoch_reevaluation_failed_memory_ids": list(
                epoch_reevaluation_stats["failed_memory_ids"]
            ),
        }
        stats.update(
            self._critic_telemetry(
                update_events_this_batch=len(epoch_updated_regions),
                value_mode="textual_dynamic",
            )
        )
        self._write_critic_telemetry(stats)
        self.textual_epoch_signal_cache.clear()
        self.textual_regions_updated_this_epoch.clear()
        return stats

    def reestimate_stale_memories(
        self,
        *,
        region_ids: Optional[Sequence[int]] = None,
        recent_limit: Optional[int] = None,
        phase: str = "reevaluation",
    ) -> int:
        """Re-score stale memories, optionally for selected regions in parallel."""
        allowed_regions = (
            {int(region_id) for region_id in region_ids}
            if region_ids is not None
            else None
        )
        stale: List[Tuple[str, Dict[str, Any], int, str]] = []
        live_memory_ids: Optional[set[str]] = None
        if bool(getattr(self.memory_service, "latest_memory_per_query", False)):
            live_memory_ids = {
                str(memory_id)
                for memory_ids in self.memory_service.dict_memory.values()
                for memory_id in memory_ids
            }
        for payload in self.memory_service._store.get_all():
            if (
                live_memory_ids is not None
                and str(payload.get("id")) not in live_memory_ids
            ):
                continue
            metadata = dict(payload.get("metadata") or {})
            source_algorithm = metadata.get("source_algorithm")
            if source_algorithm not in {
                "vpi",
                "vpi_textual",
                "vpi_trajectory_q_text",
                "memrl_textgrad_rerank",
            }:
                continue
            region_id = int(metadata.get("vpi_region_id", 0))
            if allowed_regions is not None and region_id not in allowed_regions:
                continue
            if int(metadata.get("vpi_critic_version", -1)) < self.critics[region_id].version:
                stale.append((str(payload["id"]), payload, region_id, str(source_algorithm)))

        limit = (
            int(getattr(self.config, "reeval_recent_limit", 0) or 0)
            if recent_limit is None
            else int(recent_limit)
        )
        if limit > 0:
            stale = stale[-limit:]

        def reestimate_one(
            item: Tuple[str, Dict[str, Any], int, str],
        ) -> Tuple[str, Dict[str, Any]]:
            memory_id, payload, region_id, source_algorithm = item
            metadata = dict(payload.get("metadata") or {})
            audit_context = {
                "memory_id": memory_id,
                "phase": phase,
                "previous_critic_version": metadata.get("vpi_critic_version"),
            }
            if source_algorithm in {
                "vpi_trajectory_q_text",
                "memrl_textgrad_rerank",
            }:
                query = str(metadata.get("vpi_source_query") or "").strip()
                trajectory = str(
                    metadata.get("vpi_source_trajectory") or ""
                ).strip()
                if not query or not trajectory:
                    raise ValueError(
                        "trajectory Q memory is missing its source query or trajectory"
                    )
                packet = self.critics[region_id].evaluate_trajectory_q_variable(
                    query,
                    trajectory,
                    audit_context={
                        **audit_context,
                        "source_critic_version": metadata.get(
                            "vpi_critic_version"
                        ),
                        "reevaluation_count": int(
                            metadata.get("vpi_reevaluation_count", 0)
                        ) + 1,
                    },
                )
                q_text = str(packet.value).strip()
                metadata["full_content"] = q_text
                metadata["critic_value"] = q_text
                metadata["textual_value"] = q_text
                metadata["textual_guidance"] = q_text
                metadata["value_format"] = "trajectory_q_text"
                metadata["vpi_retrieval_condition"] = self._q_text_condition(q_text)
                metadata["vpi_retrieval_embedding_text"] = (
                    self._trajectory_retrieval_text(query, q_text)
                )
                metadata["vpi_reevaluation_count"] = int(
                    metadata.get("vpi_reevaluation_count", 0)
                ) + 1
                update = {"memory": q_text, "metadata": metadata}
            elif source_algorithm == "vpi_textual":
                state = str(
                    metadata.get("vpi_value_state")
                    or metadata.get("full_content")
                    or payload.get("memory")
                    or ""
                )
                metadata["critic_value"] = self.critics[region_id].evaluate_textual(
                    state,
                    str(metadata.get("vpi_value_action") or "Stored memory outcome"),
                    audit_context=audit_context,
                )
                metadata["textual_value"] = metadata["critic_value"]
                metadata["value_format"] = "textual_value_packet"
                update = {"metadata": metadata}
            else:
                reflection = str(metadata.get("full_content") or payload.get("memory") or "")
                packet = self.critics[region_id].score_memory(
                    reflection,
                    audit_context=audit_context,
                )
                metadata["q_value"] = float(packet["score"])
                metadata["vpi_value_packet"] = packet
                metadata["vpi_value_interpretation"] = packet["interpretation"]
                update = {"metadata": metadata}
            metadata["vpi_critic_version"] = self.critics[region_id].version
            metadata["value_updated_at"] = datetime.now().isoformat()
            update["metadata"] = metadata
            return memory_id, update

        updates: List[Tuple[str, Dict[str, Any]]] = []
        failed_memory_ids: List[str] = []
        if stale:
            workers = min(int(self.config.max_workers), len(stale))
            with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
                futures = {
                    executor.submit(reestimate_one, item): item
                    for item in stale
                }
                for future in as_completed(futures):
                    item = futures[future]
                    try:
                        updates.append(future.result())
                    except Exception:
                        memory_id, _, region_id, _ = item
                        failed_memory_ids.append(memory_id)
                        logger.warning(
                            "Trajectory memory re-evaluation failed; preserving "
                            "the previous Q_TEXT (memory_id=%s, region_id=%s, phase=%s)",
                            memory_id,
                            region_id,
                            phase,
                            exc_info=True,
                        )
        for memory_id, update in updates:
            self.memory_service._store.update(memory_id, update)
            metadata = dict(update.get("metadata") or {})
            retrieval_text = metadata.get("vpi_retrieval_embedding_text")
            if retrieval_text:
                # Update the vector in the same commit as a refreshed Q_TEXT.
                # `add` overwrites an existing MemoryStore id atomically under
                # its lock while retaining the complete updated payload.
                payload = self.memory_service._store.get(memory_id)
                if payload is not None:
                    self.memory_service._store.add(
                        memory_id,
                        self.embedding_provider.embed_single(str(retrieval_text)),
                        payload,
                    )
                    source_query = str(metadata.get("vpi_source_query") or "")
                    if source_query:
                        self._remember_raw_query_embedding(source_query)
        self._last_reevaluation_stats = {
            "attempted": len(stale),
            "succeeded": len(updates),
            "failed": len(failed_memory_ids),
            "failed_memory_ids": sorted(failed_memory_ids),
        }
        self.memory_service._update_q_max()
        return len(updates)

    def _record_retrieval_outcomes(
        self,
        trajectories: Sequence[Dict[str, Any]],
        *,
        epoch: int,
    ) -> None:
        if self.source_benchmark == "gdpval_gold":
            return
        payload_by_id = {
            str(payload.get("id")): payload
            for payload in self.memory_service._store.get_all()
        }
        for trajectory in trajectories:
            outcome_feedback = trajectory.get("vpi_outcome_feedback")
            if isinstance(outcome_feedback, dict):
                raw_score = float(outcome_feedback.get("raw_score", 0.0))
                axis_scores = dict(outcome_feedback.get("axis_scores") or {})
                memory_ids = {
                    str(memory.get("memory_id"))
                    for memory_list in trajectory.get("retrieved_mems", {}).values()
                    for memory in memory_list
                    if memory.get("memory_id")
                }
                for memory_id in memory_ids:
                    payload = payload_by_id.get(memory_id)
                    if payload is None:
                        continue
                    metadata = dict(payload.get("metadata") or {})
                    count = int(metadata.get("vpi_retrieval_grade_count", 0)) + 1
                    score_sum = float(metadata.get("vpi_retrieval_raw_score_sum", 0.0)) + raw_score
                    metadata["vpi_retrieval_grade_count"] = count
                    metadata["vpi_retrieval_raw_score_sum"] = score_sum
                    metadata["vpi_retrieval_mean_raw_score"] = score_sum / count
                    axis_sums = dict(metadata.get("vpi_retrieval_axis_sums") or {})
                    axis_counts = dict(metadata.get("vpi_retrieval_axis_counts") or {})
                    for axis, value in axis_scores.items():
                        if value is None:
                            continue
                        axis_sums[axis] = float(axis_sums.get(axis, 0.0)) + float(value)
                        axis_counts[axis] = int(axis_counts.get(axis, 0)) + 1
                    metadata["vpi_retrieval_axis_sums"] = axis_sums
                    metadata["vpi_retrieval_axis_counts"] = axis_counts
                    metadata["vpi_last_retrieved_epoch"] = int(epoch)
                    self.memory_service._store.update(memory_id, {"metadata": metadata})
                continue
            success = 1.0 if bool(trajectory.get("success")) else 0.0
            memory_ids = {
                str(memory.get("memory_id"))
                for memory_list in trajectory.get("retrieved_mems", {}).values()
                for memory in memory_list
                if memory.get("memory_id")
            }
            for memory_id in memory_ids:
                payload = payload_by_id.get(memory_id)
                if payload is None:
                    continue
                metadata = dict(payload.get("metadata") or {})
                is_textual_value = (
                    metadata.get("value_format") == "textual_value_packet"
                )
                predicted = None
                if not is_textual_value:
                    predicted = min(1.0, max(0.0, float(metadata.get("q_value", 0.0))))
                success_count = int(metadata.get("vpi_retrieval_success_count", 0))
                failure_count = int(metadata.get("vpi_retrieval_failure_count", 0))
                if success:
                    success_count += 1
                else:
                    failure_count += 1
                total = success_count + failure_count
                metadata["vpi_retrieval_success_count"] = success_count
                metadata["vpi_retrieval_failure_count"] = failure_count
                metadata["vpi_empirical_success_rate"] = success_count / total
                metadata["vpi_last_retrieved_epoch"] = int(epoch)
                self.memory_service._store.update(memory_id, {"metadata": metadata})

                if predicted is not None:
                    self._calibration["count"] += 1.0
                    self._calibration["sum_squared_error"] += (predicted - success) ** 2
                    self._calibration["sum_x"] += predicted
                    self._calibration["sum_y"] += success
                    self._calibration["sum_x2"] += predicted * predicted
                    self._calibration["sum_y2"] += success * success
                    self._calibration["sum_xy"] += predicted * success
                self.audit_logger.log_retrieval({
                    "epoch": int(epoch),
                    "batch": self.batch_count + 1,
                    "task_id": trajectory.get("sample_index"),
                    "memory_id": memory_id,
                    "predicted_value": predicted,
                    "value_format": metadata.get("value_format", "numeric_score"),
                    "outcome": success,
                    "memory_success_count": success_count,
                    "memory_failure_count": failure_count,
                    "memory_empirical_success_rate": success_count / total,
                    "calibration": self._calibration_summary(),
                })

    def _calibration_summary(self) -> Dict[str, Optional[float]]:
        count = self._calibration["count"]
        if count <= 0:
            return {"count": 0, "brier_score": None, "pearson_r": None}
        numerator = (
            count * self._calibration["sum_xy"]
            - self._calibration["sum_x"] * self._calibration["sum_y"]
        )
        denominator = math.sqrt(max(
            0.0,
            (
                count * self._calibration["sum_x2"]
                - self._calibration["sum_x"] ** 2
            ) * (
                count * self._calibration["sum_y2"]
                - self._calibration["sum_y"] ** 2
            ),
        ))
        return {
            "count": int(count),
            "brier_score": self._calibration["sum_squared_error"] / count,
            "pearson_r": numerator / denominator if denominator > 0 else None,
        }

    def save_snapshot(self, epoch: int, *, checkpoint_tag: str = "") -> Path:
        suffix = f"_{checkpoint_tag}" if checkpoint_tag else ""
        path = self.state_dir / f"vpi_critic_epoch_{epoch}{suffix}.json"
        payload = {
            "epoch": int(epoch),
            "rubric_visible": False,
            "batch_count": self.batch_count,
            "update_count": self.update_count,
            "critic_update_events": self.critic_update_events,
            "critic_update_events_by_region": self.critic_update_events_by_region,
            "critic_update_events_by_mechanism": dict(
                self.critic_update_events_by_mechanism
            ),
            "textual_memory_batches_processed": self.textual_memory_batches_processed,
            "source_benchmark": self.source_benchmark,
            "calibration": self._calibration,
            "centroids": self.router.centroids,
            "routing_region_by_task_id": dict(
                getattr(self, "routing_region_by_task_id", {})
            ),
            "routing_training_assignments": list(
                getattr(self.router, "training_assignments", [])
            ),
            "routing_training_similarities": list(
                getattr(self.router, "training_similarities", [])
            ),
            "critics": {
                str(region_id): critic.state_dict()
                for region_id, critic in self.critics.items()
            },
            "textual_signal_buffers": {
                str(region_id): [signal.to_dict() for signal in signals]
                for region_id, signals in self.textual_signal_buffers.items()
                if signals
            },
            "textual_memory_signal_buffers": {
                str(region_id): [
                    {"memory_id": memory_id, "signal": signal.to_dict()}
                    for memory_id, signal in buffer
                ]
                for region_id, buffer in self.textual_memory_signal_buffers.items()
                if buffer
            },
            "textual_epoch_signal_cache": {
                str(region_id): [signal.to_dict() for signal in signals]
                for region_id, signals in self.textual_epoch_signal_cache.items()
                if signals
            },
            "textual_regions_updated_this_epoch": sorted(
                self.textual_regions_updated_this_epoch
            ),
            "trajectory_versions_by_task_id": self.trajectory_versions_by_task_id,
            "contrast_fingerprint_by_region": {
                str(region_id): fingerprint
                for region_id, fingerprint in self.contrast_fingerprint_by_region.items()
            },
            "contrast_fingerprint_by_task_id": self.contrast_fingerprint_by_task_id,
        }
        tmp_path = path.with_suffix(".json.tmp")
        tmp_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        tmp_path.replace(path)
        return path

    def load_snapshot(self, path: str | Path) -> None:
        snapshot_path = Path(path)
        payload = json.loads(snapshot_path.read_text(encoding="utf-8"))
        centroids = {
            int(region_id): [float(value) for value in centroid]
            for region_id, centroid in payload["centroids"].items()
        }
        if set(centroids) != set(self.critics):
            raise ValueError(
                "VPI snapshot region IDs do not match the configured critic regions"
            )
        self.router.centroids = centroids
        saved_routing = payload.get("routing_region_by_task_id")
        self._routing_map_restored_from_snapshot = False
        if isinstance(saved_routing, dict) and saved_routing:
            restored_routing = {
                str(task_id): int(region_id)
                for task_id, region_id in saved_routing.items()
            }
            unknown_regions = set(restored_routing.values()) - set(centroids)
            if unknown_regions:
                raise ValueError(
                    "VPI snapshot routing map references unknown regions: "
                    f"{sorted(unknown_regions)}"
                )
            current_task_ids = list(getattr(self, "_routing_task_ids", []))
            if current_task_ids and set(current_task_ids) != set(restored_routing):
                raise ValueError(
                    "VPI snapshot routing task IDs do not match the current dataset"
                )
            self.routing_region_by_task_id = restored_routing
            if current_task_ids:
                self.router.training_assignments = [
                    restored_routing[task_id] for task_id in current_task_ids
                ]
            saved_similarities = payload.get("routing_training_similarities")
            if (
                isinstance(saved_similarities, list)
                and len(saved_similarities)
                == len(getattr(self.router, "training_assignments", []))
            ):
                self.router.training_similarities = [
                    float(value) for value in saved_similarities
                ]
            self._routing_map_restored_from_snapshot = True
        for region_id, critic in self.critics.items():
            critic.load_state_dict(payload["critics"][str(region_id)])
        self.batch_count = int(payload.get("batch_count", 0))
        self.update_count = int(payload.get("update_count", 0))
        self.textual_memory_batches_processed = int(
            payload.get("textual_memory_batches_processed", 0)
        )
        saved_by_region = payload.get("critic_update_events_by_region", {})
        if isinstance(saved_by_region, dict):
            for region_id in self.critics:
                self.critic_update_events_by_region[region_id] = int(
                    saved_by_region.get(str(region_id), saved_by_region.get(region_id, 0))
                )
        else:
            self.critic_update_events_by_region = {
                region_id: int(critic.version)
                for region_id, critic in self.critics.items()
            }
        self.critic_update_events = int(
            payload.get(
                "critic_update_events",
                sum(self.critic_update_events_by_region.values()),
            )
        )
        saved_by_mechanism = payload.get("critic_update_events_by_mechanism", {})
        if isinstance(saved_by_mechanism, dict):
            self.critic_update_events_by_mechanism = defaultdict(
                int,
                {
                    str(mechanism): int(count)
                    for mechanism, count in saved_by_mechanism.items()
                },
            )
        saved_calibration = payload.get("calibration")
        if isinstance(saved_calibration, dict):
            for key in self._calibration:
                self._calibration[key] = float(saved_calibration.get(key, 0.0))
        self.textual_signal_buffers.clear()
        for region_id, items in dict(
            payload.get("textual_signal_buffers") or {}
        ).items():
            self.textual_signal_buffers[int(region_id)] = [
                TextualValueSignal.from_dict(dict(item)) for item in items
            ]
        self.textual_memory_signal_buffers.clear()
        for region_id, items in dict(
            payload.get("textual_memory_signal_buffers") or {}
        ).items():
            self.textual_memory_signal_buffers[int(region_id)] = [
                (
                    str(item["memory_id"]),
                    TextualValueSignal.from_dict(dict(item["signal"])),
                )
                for item in items
            ]
        self.textual_epoch_signal_cache.clear()
        for region_id, items in dict(
            payload.get("textual_epoch_signal_cache") or {}
        ).items():
            self.textual_epoch_signal_cache[int(region_id)] = [
                TextualValueSignal.from_dict(dict(item)) for item in items
            ]
        self.textual_regions_updated_this_epoch = {
            int(region_id)
            for region_id in payload.get(
                "textual_regions_updated_this_epoch", []
            )
        }
        self.trajectory_versions_by_task_id = {
            str(task_id): [dict(version) for version in versions]
            for task_id, versions in dict(
                payload.get("trajectory_versions_by_task_id") or {}
            ).items()
        }
        self.contrast_fingerprint_by_region = {
            int(region_id): str(fingerprint)
            for region_id, fingerprint in dict(
                payload.get("contrast_fingerprint_by_region") or {}
            ).items()
        }
        self.contrast_fingerprint_by_task_id = {
            str(task_id): str(fingerprint)
            for task_id, fingerprint in dict(
                payload.get("contrast_fingerprint_by_task_id") or {}
            ).items()
        }
        logger.info("Loaded VPI critic snapshot from %s", snapshot_path)
