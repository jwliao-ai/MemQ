"""
Core MemoryService implementation for the Memp procedural memory system.

This module provides the central MemoryService class that orchestrates the
Build/Retrieve/Update memory management strategies with an in-memory vector store.
"""

import logging
import math
import random
import statistics
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from tqdm import tqdm

from ..utils.task_id import extract_task_id
from .builders import get_builder
from .keyer import AveFactKeyer, SimpleKeyer
from .memory_store import MemoryStore
from .procedural_memory import ProceduralMemory
from .retrievers import get_retriever
from .skill import Skill
from .skill_store import SkillStore
from .strategies import (
    BuildStrategy,
    RetrieveStrategy,
    StrategyConfiguration,
)
from .updater import get_updater

# Configure logger
logger = logging.getLogger(__name__)
from ..providers.base import BaseEmbedder, BaseLLM
from .value_driven import RLConfig, _meta_to_dict


def _now_iso() -> str:
    return datetime.now().isoformat()


def get_embedding_with_retry(embed_func, text, max_retries=5, base_delay=2.0):
    """
    Retry for embedding queries
    """
    for attempt in range(1, max_retries + 1):
        try:
            result = embed_func(text)
            return result

        except Exception as e:
            logger.warning(
                f"[Retry {attempt}/{max_retries}] Embedding API 调用失败: {e}"
            )
            if attempt == max_retries:
                logger.error("达到最大重试次数，仍未成功。")
                raise

            sleep_time = base_delay * (2 ** (attempt - 1))
            time.sleep(sleep_time)


def _meta_to_dict(meta: Any) -> Dict[str, Any]:
    """Convert TextualMemoryMetadata or dict-like to a plain dict safely."""
    if meta is None:
        return {}
    try:
        if hasattr(meta, "model_extra"):
            return dict(meta.model_dump())
    except Exception:
        pass
    try:
        if isinstance(meta, dict):
            return dict(meta)
    except Exception:
        pass
    # best effort fallback
    try:
        return dict(getattr(meta, "__dict__", {}))
    except Exception:
        return {}


def _parse_datetime(value: Any) -> datetime | None:
    """Best-effort parse of various datetime string formats."""
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        return value
    if isinstance(value, (int, float)):
        try:
            return datetime.fromtimestamp(value)
        except Exception:
            return None
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        # Try python's ISO parser first
        try:
            return datetime.fromisoformat(text)
        except Exception:
            pass
        # Fallback patterns
        patterns = [
            "%Y-%m-%d %H:%M:%S",
            "%Y/%m/%d %H:%M:%S",
            "%Y-%m-%dT%H:%M:%S.%fZ",
            "%Y-%m-%dT%H:%M:%S.%f",
            "%Y-%m-%dT%H:%M:%S",
        ]
        for fmt in patterns:
            try:
                return datetime.strptime(text, fmt)
            except Exception:
                continue
    return None


def _coerce_success(value: Any) -> Optional[bool]:
    """Parse a best-effort boolean success flag.

    Returns:
        True / False if value can be reliably interpreted, otherwise None.
    """
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        if value == 0:
            return False
        if value == 1:
            return True
        return None
    if isinstance(value, str):
        s = value.strip().lower()
        if not s:
            return None
        if s in {"true", "t", "yes", "y", "1"}:
            return True
        if s in {"false", "f", "no", "n", "0"}:
            return False
        # Treat "unknown"/"n/a" and other strings as unknown
        return None
    return None


class MemoryService:
    """
    Core memory service implementing the Memp procedural memory algorithms.

    This service orchestrates the three-phase memory management:
    1. Build: Construct procedural memories from task trajectories
    2. Retrieve: Find relevant memories for new tasks
    3. Update: Learn from new experiences and adjust existing memories

    The service uses an in-memory MemoryStore for storage and retrieval operations.
    """

    def __init__(
        self,
        llm_provider: BaseLLM,
        embedding_provider: BaseEmbedder,
        strategy_config: Optional[StrategyConfiguration] = None,
        user_id: str = "memp_user",
        num_workers: int = 32,
        **kwargs,
    ):
        """
        Initialize the memory service.

        Args:
            llm_provider: LLM provider for text generation and keyword extraction
            embedding_provider: Embedding provider for vector operations
            strategy_config: Strategy configuration (defaults to main combination)
            user_id: User ID for multi-tenant memory management
            **kwargs: Additional configuration parameters
        """
        # Set strategy configuration
        self.strategy_config = (
            strategy_config or StrategyConfiguration.main_combination()
        )
        self.user_id = user_id
        self.num_workers = num_workers
        import threading

        self.db_max_concurrency: int = int(kwargs.get("db_max_concurrency", 4))
        self._db_gate = threading.BoundedSemaphore(self.db_max_concurrency)
        # TD(λ) eligibility traces for memq algorithm
        self._eligibility_traces: dict[str, float] = {}
        self._accumulated_dq: dict[str, float] = {}  # accumulated ΔQ for epoch-end write
        self._accumulated_dq_count: dict[str, int] = {}  # contribution count per memory (for normalize_dq)
        # Structural decay: DAG reference shared by runner (new_mem_id -> [parent_ids])
        self._memid_pair: Optional[dict] = None
        # mem2skill co-retrieval tracking (accumulates within each frequency window)
        self._co_retrieval_count: dict[frozenset, int] = {}
        self._co_retrieval_success: dict[frozenset, int] = {}
        self._m2s_epochs_in_window: int = 0  # epochs accumulated since last consolidation
        self._mem2skill_config: Optional[Any] = None  # set by runner (Mem2SkillConfig)
        self._mem2skill_records: List[Dict[str, Any]] = []  # structured log of created skills
        # mem2skill skill retrieval hit tracking (per-epoch + cumulative)
        self._skill_hits_epoch: int = 0        # tasks this epoch where ≥1 skill was retrieved
        self._skill_total_epoch: int = 0       # total tasks with retrieval this epoch
        self._per_skill_hits: dict[str, int] = {}       # cumulative per-skill retrieval count
        self._per_skill_successes: dict[str, int] = {}  # cumulative per-skill success count
        # Separate skill store (skills are NOT stored in MemoryStore)
        self._skill_store: SkillStore = SkillStore()
        # Store providers
        self.llm_provider = llm_provider
        self.embedding_provider = embedding_provider

        # Similarity normalization constants (default from corpus stats; override via kwargs if needed)
        self.sim_norm_mean: float = float(kwargs.get("sim_norm_mean", 0.1856827586889267))
        self.sim_norm_std: float = float(kwargs.get("sim_norm_std", 0.09407906234264374)) or 1.0
        # Independent normalization controls for similarity (z-score) and Q (max-scaling).
        self.normalize_sim: bool = bool(kwargs.get("normalize_sim", True))
        self.normalize_q: bool = bool(kwargs.get("normalize_q", True))
        # Cosine annealing epoch tracking
        self._current_epoch: int = 0
        self._total_epochs: int = 1
        # Optional: LLB-only Phase-B behavior to reduce repeated same-task memories.
        self.dedup_by_task_id: bool = bool(kwargs.get("dedup_by_task_id", False))
        self.latest_memory_per_query: bool = bool(
            kwargs.get("latest_memory_per_query", False)
        )

        # Initialize in-memory vector store
        self._store = MemoryStore(vector_dim=int(kwargs.get("vector_dim", 4096)))

        # Configuration parameters (must be set before _init_key_generators)
        self.max_keywords = kwargs.get("max_keywords", 8)
        self.memory_confidence = kwargs.get("memory_confidence", 100.0)
        self.add_similarity_threshold = kwargs.get("add_similarity_threshold", 0.90)
        self.adjustment_include_failed_trajectory = bool(
            kwargs.get("adjustment_include_failed_trajectory", False)
        )
        # Value-driven config and components (optional)
        self.enable_value_driven: bool = bool(kwargs.get("enable_value_driven", True))
        self.rl_config: Optional[RLConfig] = kwargs.get("rl_config", None)
        if self.enable_value_driven and self.rl_config is None:
            self.rl_config = RLConfig()

        # Cached max Q for max-scaling normalization (auto-computed from store)
        self._q_max: float = 0.0

        # Default retrieval weights (overridden below if value-driven is enabled)
        self.weight_sim = 1.0
        self.weight_q = 0.0

        # Initialize key generators for different retrieval strategies
        self._init_key_generators()

        if self.enable_value_driven and self.rl_config is not None:
            try:
                self.dict_memory = {}
                self.query_embeddings = {}
                self.weight_sim = self.rl_config.weight_sim
                self.weight_q = self.rl_config.weight_q
            except Exception:
                # Fail gracefully; callers can still use baseline flows
                self.enable_value_driven = False

    def _init_key_generators(self) -> None:
        """Initialize key generators for retrieval strategies."""
        self.avefact_keyer = AveFactKeyer(
            self.llm_provider, self.embedding_provider, max_keywords=self.max_keywords
        )
        self.simple_keyer = SimpleKeyer(self.embedding_provider)

    def index_memory_for_query(self, query: str, memory_id: str) -> None:
        """Update the live query index without deleting historical payloads."""
        query = str(query)
        memory_id = str(memory_id)
        if self.latest_memory_per_query:
            self.dict_memory[query] = [memory_id]
            return
        bucket = self.dict_memory.setdefault(query, [])
        if memory_id not in bucket:
            bucket.append(memory_id)

    def retrieve_region_history_candidates(
        self,
        task_description: str,
        *,
        region_id: int,
        k: int,
        exclude_memory_ids: Optional[set[str]] = None,
        exclude_task_id: Any = None,
    ) -> List[Dict[str, Any]]:
        """Rank archived memories from one region without adding exact history."""
        excluded_ids = {str(value) for value in (exclude_memory_ids or set())}
        excluded_task = (
            str(exclude_task_id) if exclude_task_id is not None else None
        )
        query_vec = get_embedding_with_retry(
            self.embedding_provider.embed,
            [str(task_description)],
        )[0]
        query_norm = math.sqrt(sum(value * value for value in query_vec)) or 1e-8
        candidates: List[Dict[str, Any]] = []
        source_queries: List[str] = []
        payloads: List[Tuple[Dict[str, Any], Dict[str, Any], str]] = []
        for payload in self._store.get_all():
            memory_id = str(payload.get("id") or "")
            if not memory_id or memory_id in excluded_ids:
                continue
            metadata = _meta_to_dict(payload.get("metadata"))
            if int(metadata.get("vpi_region_id", -1)) != int(region_id):
                continue
            source_query = str(metadata.get("vpi_source_query") or "")
            source_task = extract_task_id(metadata)
            if (
                excluded_task is not None
                and source_task is not None
                and str(source_task) == excluded_task
            ):
                continue
            if not source_query or source_query == str(task_description):
                continue
            payloads.append((payload, metadata, source_query))
            source_queries.append(source_query)

        missing_queries = [
            query for query in dict.fromkeys(source_queries)
            if query not in self.query_embeddings
        ]
        if missing_queries:
            vectors = get_embedding_with_retry(
                self.embedding_provider.embed,
                missing_queries,
            )
            self.query_embeddings.update(zip(missing_queries, vectors))

        for payload, metadata, source_query in payloads:
            source_vec = self.query_embeddings[source_query]
            source_norm = math.sqrt(
                sum(value * value for value in source_vec)
            ) or 1e-8
            similarity = sum(
                left * right for left, right in zip(query_vec, source_vec)
            ) / (query_norm * source_norm)
            candidates.append({
                "memory_id": str(payload["id"]),
                "content": metadata.get("full_content"),
                "similarity": float(similarity),
                "metadata": metadata,
                "memory_item": payload,
                "region_history_backfill": True,
                "source_query": source_query,
            })
        candidates.sort(
            key=lambda item: (
                float(item["similarity"]),
                int(item["metadata"].get("vpi_created_epoch", -1)),
                int(item["metadata"].get("vpi_created_batch", -1)),
            ),
            reverse=True,
        )
        return candidates[: max(0, int(k))]

    def _apply_q_update(self, memory_id: str, reward: float, next_max_q: float | None = None) -> float:
        """Single-step Q-learning update on a memory's metadata. Returns new Q."""
        item = self._store.get(memory_id)
        if item is None:
            raise RuntimeError(f"Memory {memory_id} not found")
        old_meta = _meta_to_dict(item.get("metadata"))
        old_q = float(old_meta.get("q_value", self.rl_config.q_init_pos))
        target = float(reward) + (self.rl_config.gamma * float(next_max_q or 0.0))
        new_q = (1.0 - self.get_alpha()) * old_q + self.get_alpha() * target
        if self.rl_config.q_floor is not None:
            new_q = max(float(self.rl_config.q_floor), new_q)
        if self.rl_config.q_ceiling is not None:
            new_q = min(float(self.rl_config.q_ceiling), new_q)
        visits = int(old_meta.get("q_visits", 0)) + 1
        old_ma = float(old_meta.get("reward_ma", 0.0))
        reward_ma = (1.0 - self.get_alpha()) * old_ma + self.get_alpha() * float(reward)
        new_meta = old_meta | {
            "q_value": float(new_q), "q_visits": visits, "last_reward": float(reward),
            "reward_ma": reward_ma, "q_updated_at": _now_iso(), "last_used_at": _now_iso(),
        }
        self._store.update(memory_id, {"id": memory_id, "memory": item.get("memory", ""), "metadata": new_meta})
        return float(new_q)

    def build_memory(
        self,
        task_description: str,
        trajectory: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        """
        Build procedural memory from task trajectory using the configured build strategy.

        Args:
            task_description: Natural language description of the task
            trajectory: Detailed step-by-step trajectory of task execution
            metadata: Optional additional metadata

        Returns:
            Memory ID of the created memory

        Raises:
            RuntimeError: If memory building fails
        """
        try:
            # Extract source benchmark from metadata
            source_benchmark = (metadata or {}).get("source_benchmark", "unknown")
            raw_success = (metadata or {}).get("success", None)
            success = _coerce_success(raw_success)

            # Use Builder pattern to generate memory content
            builder = get_builder(self.strategy_config.build, self.llm_provider)
            memory_content = builder.build(task_description, trajectory)

            # Create procedural memory based on build strategy
            if self.strategy_config.build == BuildStrategy.TRAJECTORY:
                procedural_memory = ProceduralMemory.create_trajectory_memory(
                    task_description=task_description,
                    trajectory=memory_content,  # Use builder output
                    build_strategy=self.strategy_config.build,
                    retrieve_strategy=self.strategy_config.retrieve,
                    update_strategy=self.strategy_config.update,
                    source_benchmark=source_benchmark,
                    confidence_score=self.memory_confidence,
                )

            elif self.strategy_config.build == BuildStrategy.SCRIPT:
                procedural_memory = ProceduralMemory.create_script_memory(
                    task_description=task_description,
                    script=memory_content,  # Use builder output
                    trajectory=trajectory,  # Keep original trajectory for reference
                    build_strategy=self.strategy_config.build,
                    retrieve_strategy=self.strategy_config.retrieve,
                    update_strategy=self.strategy_config.update,
                    source_benchmark=source_benchmark,
                    confidence_score=self.memory_confidence,
                )

            else:  # BuildStrategy.PROCEDURALIZATION
                # For proceduralization, the builder returns combined content
                # Extract script from the combined content for metadata
                lines = memory_content.split("\n")
                script_start = None
                trajectory_start = None

                for i, line in enumerate(lines):
                    if line.strip() == "SCRIPT:":
                        script_start = i + 1
                    elif line.strip() == "TRAJECTORY:":
                        trajectory_start = i + 1
                        break

                if script_start is not None and trajectory_start is not None:
                    script = "\n".join(
                        lines[script_start : trajectory_start - 2]
                    ).strip()
                else:
                    # Fallback: generate script separately if parsing fails
                    script = self.llm_provider.generate_script(trajectory)

                procedural_memory = ProceduralMemory.create_procedural_memory(
                    task_description=task_description,
                    script=script,
                    trajectory=trajectory,
                    build_strategy=self.strategy_config.build,
                    retrieve_strategy=self.strategy_config.retrieve,
                    update_strategy=self.strategy_config.update,
                    source_benchmark=source_benchmark,
                    confidence_score=self.memory_confidence,
                )

            # Generate retrieval keys if needed
            if self.strategy_config.retrieve == RetrieveStrategy.AVEFACT:
                keywords = self.llm_provider.extract_keywords(
                    task_description, self.max_keywords
                )
                avefact_vector = self.avefact_keyer.generate_key(task_description)
                procedural_memory.memp_metadata.avefact_keywords = keywords
                procedural_memory.memp_metadata.avefact_vector = avefact_vector
            elif self.strategy_config.retrieve == RetrieveStrategy.QUERY:
                query_vector = self.simple_keyer.generate_key(task_description)
                procedural_memory.memp_metadata.query_vector = query_vector

            # Write using _store with retrieval key = task_description (embedding),
            # and full content stored in metadata.full_content
            full_content = (
                f"Task: {task_description}\n\n{procedural_memory.memory_content}"
            )

            # Build metadata and item
            base_meta = {
                "type": "procedure",
                "source": "conversation",
                "source_benchmark": source_benchmark,
                "success": success,
                "strategy_build": self.strategy_config.build.value,
                "strategy_retrieve": self.strategy_config.retrieve.value,
                "strategy_update": self.strategy_config.update.value,
                "confidence": self.memory_confidence,
                "full_content": full_content,
            }
            # Initialize value fields when enabled
            if (
                getattr(self, "enable_value_driven", False)
                and getattr(self, "rl_config", None) is not None
            ):
                # User-selected behavior: unknown success defaults to q_init_pos.
                is_success = True if success is None else bool(success)
                base_meta |= {
                    "q_value": (
                        float(self.rl_config.q_init_pos)
                        if is_success
                        else float(self.rl_config.q_init_neg)
                    ),
                    "q_visits": 0,
                    "retrieval_count": 0,
                    "q_updated_at": datetime.now().isoformat(),
                    "last_used_at": datetime.now().isoformat(),
                    "reward_ma": 0.0,
                }

            import uuid
            mem_id = str(uuid.uuid4())
            vector = self.embedding_provider.embed([task_description])[0]
            payload = {"id": mem_id, "memory": task_description, "metadata": base_meta}
            self._store.add(mem_id, vector, payload)
            return mem_id

        except Exception as e:
            raise RuntimeError(f"Failed to build memory: {e}")

    def retrieve(
        self,
        task_description: str,
        k: int = 1,
        threshold: float = 0.0,
        max_retries: int = 10,
        retry_delay: float = 1.0,
    ) -> List[Dict[str, Any]]:
        """
        Retrieve relevant memories for a task using the configured retrieval strategy.

        Args:
            task_description: Natural language description of the task
            k: Number of memories to retrieve
            threshold: Minimum similarity threshold (for applicable strategies)
            max_retries: Maximum number of retry attempts
            retry_delay: Base delay (in seconds) between retries (exponential backoff)

        Returns:
            List of retrieved memory dictionaries

        Raises:
            RuntimeError: If memory retrieval fails after retries
        """
        retriever = get_retriever(
            self.strategy_config.retrieve,
            store=self._store,
            user_id=self.user_id,
            llm=self.llm_provider,
            keyer=self.avefact_keyer,
            max_keywords=self.max_keywords,
            embedder=self.embedding_provider,
        )

        last_error = None
        for attempt in range(1, max_retries + 1):
            try:
                return retriever.retrieve(task_description, k, threshold)
            except Exception as e:
                last_error = e
                if attempt < max_retries:
                    sleep_time = retry_delay * (2 ** (attempt - 1)) + random.uniform(
                        0, 0.5
                    )
                    logger.warning(
                        f"Retrieve attempt {attempt} failed: {e}. "
                        f"Retrying in {sleep_time:.2f}s..."
                    )
                    time.sleep(sleep_time)
                else:
                    logger.error(
                        f"Retrieve failed after {max_retries} attempts. Last error: {e}"
                    )
                    raise RuntimeError(
                        f"Failed to retrieve memories after {max_retries} attempts: {last_error}"
                    )

    def update_value(
        self,
        memory_id: Optional[str],
        reward: float,
        *,
        next_max_q: Optional[float] = None
    ) -> Optional[float]:
        """
        Update Q-value for the selected memory. If memory_id is None (null action),
        this is a no-op here (curation can be applied by caller if needed).

        Returns the new Q if updated, else None.
        """
        if not getattr(self, 'enable_value_driven', False):
            return None
        if memory_id is None:
            return None
        try:
            return self._apply_q_update(memory_id, reward, next_max_q=next_max_q)
        except Exception as e:
            raise RuntimeError(f"Failed to update Q-value: {e}")


    def update_values(
        self,
        successes: list[float],
        retrieved_ids_list: list[list[str]],
        *,
        rewards_are_raw: bool = False,
    ) -> dict[str, Optional[float]]:
        """
        Concurrently update Q-values for all retrieved memory_ids.

        Args:
            successes: Outcome values, one per trajectory. Legacy callers pass
                binary success flags; raw-reward callers pass deterministic rewards.
            retrieved_ids_list: list of lists of memory_ids (aligned with successes)
            rewards_are_raw: Preserve each numeric outcome instead of mapping
                truthiness to success_reward/failure_reward.

        Returns:
            dict mapping memory_id -> new Q value (or None if failed).
        """
        if not getattr(self, "enable_value_driven", False):
            return {}

        # Build update tasks: (memory_id, reward, next_max_q)
        updates = []
        for success, mem_ids in zip(successes, retrieved_ids_list):
            reward = (
                float(success)
                if rewards_are_raw
                else (
                    self.rl_config.success_reward
                    if success
                    else self.rl_config.failure_reward
                )
            )
            for mem_id in mem_ids:
                updates.append((mem_id, reward, None))

        results = {}
        with ThreadPoolExecutor(max_workers=1) as executor:
            future_to_mem = {
                executor.submit(
                    self._apply_q_update, mem_id, reward, next_max_q
                ): mem_id
                for mem_id, reward, next_max_q in updates
            }
            for future in as_completed(future_to_mem):
                mem_id = future_to_mem[future]
                try:
                    new_q = future.result()
                    results[mem_id] = new_q
                except Exception as e:
                    results[mem_id] = None
                    logger.info(f"Failed to update Q-value for {mem_id}: {e}")
        return results

    # ========================= MDP chain-based Q updates =========================

    def get_chain(self, memid: str, memid_pair: dict, max_depth: int = 7, current_depth: int = 0) -> List[List[str]]:
        """Recursively extract reference chains from the memory graph.

        Args:
            memid: Current memory ID.
            memid_pair: Dict mapping memory IDs to their referenced memory IDs.
            max_depth: Maximum recursion depth to prevent runaway chains.
            current_depth: Internal recursion tracker.

        Returns:
            List of chains, where each chain is a list of memory IDs.
        """
        if memid not in memid_pair or not memid_pair[memid]:
            return []
        if current_depth >= max_depth:
            return []

        result_chains = []
        for next_memid in memid_pair[memid]:
            sub_chains = self.get_chain(next_memid, memid_pair, max_depth, current_depth + 1)
            if sub_chains:
                for sub_chain in sub_chains:
                    result_chains.append([next_memid] + sub_chain)
            else:
                result_chains.append([next_memid])
        return result_chains

    def get_chain_single(self, memid: str, memid_pair: dict) -> List[str]:
        """Get direct (depth-1) references for a memory ID."""
        if memid not in memid_pair or not memid_pair[memid]:
            return []
        return list(memid_pair[memid])

    def _mdp_chain_worker(self, result_chain: list, reward: float, next_max_q):
        """Compute discounted Q-value targets along a memory reference chain.

        For each position idx in the chain, the target is reward * gamma^(idx+1).
        Returns a dict mapping memory_id -> [cumulative_target, visit_count].
        """
        result_dict: Dict[str, List[float]] = defaultdict(lambda: [0.0, 0.0])
        gamma = self.rl_config.gamma

        for idx, memory_id in enumerate(result_chain):
            target = reward * gamma ** idx
            result_dict[memory_id][0] += target
            result_dict[memory_id][1] += 1

        return dict(result_dict)

    def _update_memory_item_mdp(
        self, mem_id: str, unique_mem_id_dict: Dict[str, Any]
    ) -> Optional[tuple]:
        """Update a single memory item's Q-value using aggregated MDP chain targets."""
        try:
            item = self._store.get(mem_id)
            if item is None:
                return None

            old_meta = _meta_to_dict(item.get("metadata"))
            old_q = float(old_meta.get("q_value", 0))

            agg_target = unique_mem_id_dict[mem_id][0]
            agg_count = unique_mem_id_dict[mem_id][1]
            new_q_value = float(
                (1 - self.get_alpha()) * old_q
                + self.get_alpha() * agg_target / agg_count
            )

            new_meta = old_meta | {
                "q_value": new_q_value,
                "q_visits": 0,
                "last_used_at": _now_iso(),
            }

            memory_text = item.get("memory", "")

            self._store.update(mem_id, {"id": mem_id, "memory": memory_text, "metadata": new_meta})

            return mem_id, new_q_value
        except Exception as e:
            logger.error(f"Unable to update memory {mem_id}: {e}")
            return None

    def update_values_chain_mdp(
        self,
        des_id_list: list,
        memid_pair: dict,
        successes: list,
    ) -> Dict[str, Optional[float]]:
        """Update Q-values via multi-step MDP chain propagation.

        Extracts reference chains from memid_pair, computes discounted targets
        along each chain, aggregates per memory, then writes the updated Q-values.

        Args:
            des_id_list: List of (task_desc, mem_id) tuples from add_memories.
            memid_pair: Mapping of memory IDs to their referenced memory IDs.
            successes: List of success flags aligned with des_id_list.

        Returns:
            Dict mapping memory_id -> new Q-value.
        """
        if (
            not getattr(self, "enable_value_driven", False)
        ):
            return {}

        unique_mem_id_dict: Dict[str, List[float]] = defaultdict(lambda: [0.0, 0.0])
        batch_size = 128

        for batch_start in range(0, len(des_id_list), batch_size):
            batch_end = min(batch_start + batch_size, len(des_id_list))
            batch_des_ids = des_id_list[batch_start:batch_end]
            batch_successes = successes[batch_start:batch_end]

            memid_rewards: Dict[str, List[float]] = defaultdict(list)
            for idx, des_id in enumerate(batch_des_ids):
                memid = des_id[1]
                reward = (
                    self.rl_config.success_reward
                    if batch_successes[idx]
                    else self.rl_config.failure_reward
                )
                memid_rewards[memid].append(reward)

            result_chains = []
            for memid, rewards in memid_rewards.items():
                chains = self.get_chain(memid, memid_pair)
                for chain in chains:
                    for r in rewards:
                        result_chains.append((chain, r, None))
                del chains

            logger.info(
                f"[Chain MDP] Batch: Generated {len(result_chains)} chains for {len(batch_des_ids)} memories"
            )

            with ThreadPoolExecutor(max_workers=4) as executor:
                futures = [
                    executor.submit(self._mdp_chain_worker, rc, sf, nq)
                    for rc, sf, nq in result_chains
                ]
                for f in as_completed(futures):
                    local_updates = f.result()
                    for k, v in local_updates.items():
                        unique_mem_id_dict[k][0] += v[0]
                        unique_mem_id_dict[k][1] += v[1]
                    del local_updates
                del futures

            del result_chains, batch_des_ids, batch_successes

            import gc
            gc.collect()

        results: Dict[str, Optional[float]] = {}
        logger.info(f"[Chain MDP] Starting DB updates for {len(unique_mem_id_dict)} unique memories")

        with ThreadPoolExecutor(max_workers=4) as executor:
            future_to_mem_id = {
                executor.submit(self._update_memory_item_mdp, mem_id, unique_mem_id_dict): mem_id
                for mem_id in unique_mem_id_dict
            }
            for future in as_completed(future_to_mem_id):
                mem_id = future_to_mem_id[future]
                try:
                    result = future.result()
                    if result:
                        updated_mem_id, new_q_value = result
                        results[updated_mem_id] = new_q_value
                except Exception as exc:
                    logger.error(f"{mem_id} update caused an exception: {exc}")

        del future_to_mem_id, unique_mem_id_dict

        logger.info(f"[Chain MDP] Updated {len(results)} Q-values (MDP). Store size: {len(self._store)}")

        import gc
        gc.collect()
        return results

    # ========================= TD(λ) eligibility trace updates =========================

    def set_memid_pair(self, memid_pair: dict) -> None:
        """Share the runner's memory reference DAG by reference for structural decay.

        Args:
            memid_pair: OrderedDict mapping new_mem_id -> [parent_ids].
        """
        self._memid_pair = memid_pair

    def reset_traces(self, keep_eligibility: bool = False) -> None:
        """Clear accumulated ΔQ and optionally eligibility traces (called at epoch boundaries).

        Args:
            keep_eligibility: If True, preserve eligibility traces across epochs
                for lifelong credit assignment. Traces decay naturally via γλ each
                mini-batch, so stale traces self-attenuate. Only ΔQ is cleared
                (it has already been flushed to the store).
                If False (default), clear both traces and ΔQ.
        """
        trace_mode = getattr(self.rl_config, "trace_mode", "temporal") if self.rl_config else "temporal"
        if not keep_eligibility:
            self._eligibility_traces.clear()
            logger.info("[MemQ] Reset eligibility traces and accumulated ΔQ (mode=%s)", trace_mode)
        else:
            logger.info(
                f"[MemQ] Reset accumulated ΔQ, keeping {len(self._eligibility_traces)} "
                f"eligibility traces for cross-epoch credit (mode={trace_mode})"
            )
        self._accumulated_dq.clear()
        self._accumulated_dq_count.clear()

    def record_retrieval_traces(self, retrieved_ids_list: list[list[str]]) -> None:
        """Step A: Activate traces for retrieved memories.

        For each task's retrieved memory IDs, increment the trace: e(m) += 1.
        Skipped in structural mode (traces are computed from DAG, not accumulated).

        Args:
            retrieved_ids_list: List of lists of memory IDs (one list per task in mini-batch).
        """
        trace_mode = getattr(self.rl_config, "trace_mode", "temporal") if self.rl_config else "temporal"
        if trace_mode == "structural":
            return
        for mem_ids in retrieved_ids_list:
            for mem_id in mem_ids:
                self._eligibility_traces[mem_id] = self._eligibility_traces.get(mem_id, 0.0) + 1.0

    def decay_traces(self) -> None:
        """Step B: Decay all traces by γ·λ and prune near-zero entries.
        Skipped in structural mode (no temporal trace accumulation)."""
        trace_mode = getattr(self.rl_config, "trace_mode", "temporal") if self.rl_config else "temporal"
        if trace_mode == "structural":
            return
        if not self._eligibility_traces:
            return
        if self.rl_config is None:
            return
        decay = self.rl_config.gamma * self.rl_config.trace_lambda
        to_prune = []
        for mem_id, trace_val in self._eligibility_traces.items():
            new_val = trace_val * decay
            if new_val < 1e-6:
                to_prune.append(mem_id)
            else:
                self._eligibility_traces[mem_id] = new_val
        for mem_id in to_prune:
            del self._eligibility_traces[mem_id]

    def accumulate_memq_updates(
        self,
        td_errors: list[float],
        retrieved_ids_list: Optional[List[List[str]]] = None,
    ) -> None:
        """Step C: Accumulate ΔQ from TD errors (per mini-batch, in-memory only).

        Dispatches to temporal or structural mode based on rl_config.trace_mode.

        Args:
            td_errors: List of TD error values (one per task in mini-batch).
            retrieved_ids_list: Per-task list of retrieved memory IDs.
        """
        if self.rl_config is None:
            return
        trace_mode = getattr(self.rl_config, "trace_mode", "temporal")
        if trace_mode == "structural":
            self._accumulate_structural(td_errors, retrieved_ids_list)
        else:
            self._accumulate_temporal(td_errors, retrieved_ids_list)

    def _accumulate_temporal(
        self,
        td_errors: list[float],
        retrieved_ids_list: Optional[List[List[str]]] = None,
    ) -> None:
        """Temporal mode: accumulate ΔQ weighted by eligibility traces.

        Task-scoped mode (retrieved_ids_list provided):
            For each task j, δ_j updates ONLY memories in A_j (task j's retrieved set),
            weighted by trace e(m). This avoids cross-task contamination where δ_j
            (computed from task j's retrieval baseline) modifies memories that had no
            role in task j's outcome.

        Broadcast mode (retrieved_ids_list=None, legacy fallback):
            Each δ_j updates ALL memories with non-zero traces.
        """
        if not self._eligibility_traces or self.rl_config is None:
            return
        alpha = self.get_alpha()
        for j, delta in enumerate(td_errors):
            if abs(delta) < 1e-12:
                continue
            # Task-scoped: restrict to memories retrieved for this task
            scope = None
            if retrieved_ids_list is not None and j < len(retrieved_ids_list):
                ids = retrieved_ids_list[j]
                if ids:
                    scope = set(ids)
            for mem_id, trace_val in self._eligibility_traces.items():
                if scope is not None and mem_id not in scope:
                    continue
                increment = alpha * delta * trace_val
                self._accumulated_dq[mem_id] = self._accumulated_dq.get(mem_id, 0.0) + increment
                self._accumulated_dq_count[mem_id] = self._accumulated_dq_count.get(mem_id, 0) + 1

    def _accumulate_structural(
        self,
        td_errors: list[float],
        retrieved_ids_list: Optional[List[List[str]]] = None,
    ) -> None:
        """Structural mode: propagate credit along memory reference DAG by BFS depth.

        For each task j with TD error δ_j and retrieved set A_j:
            For each m in A_j, BFS backward through _memid_pair:
                depth 0 (m itself):     ΔQ(m)  += α · δ_j · (γλ)^0
                depth 1 (parents):      ΔQ(p)  += α · δ_j · (γλ)^1
                depth 2 (grandparents): ΔQ(gp) += α · δ_j · (γλ)^2
                ...up to structural_max_depth

        If _memid_pair is None or memory not in DAG: depth-0 only (graceful fallback).
        Visited set prevents double-counting in diamond DAGs.
        Early stop when (γλ)^depth < 1e-12.
        """
        if self.rl_config is None or retrieved_ids_list is None:
            return
        alpha = self.get_alpha()
        gamma = self.rl_config.gamma
        trace_lambda = self.rl_config.trace_lambda
        max_depth = getattr(self.rl_config, "structural_max_depth", 7)
        dag = self._memid_pair  # may be None

        for j, delta in enumerate(td_errors):
            if abs(delta) < 1e-12:
                continue
            if j >= len(retrieved_ids_list):
                continue
            retrieved_ids = retrieved_ids_list[j]
            if not retrieved_ids:
                continue

            # BFS from each retrieved memory
            for root_mem_id in retrieved_ids:
                visited: set = set()
                # BFS queue: (mem_id, depth)
                queue = [(root_mem_id, 0)]
                while queue:
                    mem_id, depth = queue.pop(0)
                    if mem_id in visited:
                        continue
                    visited.add(mem_id)
                    if depth > max_depth:
                        continue

                    # (γλ)^depth discount
                    discount = (gamma * trace_lambda) ** depth
                    if discount < 1e-12:
                        continue

                    increment = alpha * delta * discount
                    self._accumulated_dq[mem_id] = self._accumulated_dq.get(mem_id, 0.0) + increment
                    self._accumulated_dq_count[mem_id] = self._accumulated_dq_count.get(mem_id, 0) + 1

                    # Enqueue parents from DAG
                    if dag is not None and mem_id in dag:
                        parents = dag[mem_id]
                        if parents:
                            for parent_id in parents:
                                if parent_id not in visited:
                                    queue.append((parent_id, depth + 1))

    def _update_memory_item_memq(self, mem_id: str, q_increment: float) -> Optional[tuple]:
        """Apply accumulated ΔQ to a single memory item.

        Reads old Q, computes new_q = clamp(old_q + increment, q_floor, q_ceiling),
        writes back to store.

        Returns:
            (mem_id, new_q_value) on success, None on failure.
        """
        try:
            item = self._store.get(mem_id)
            if item is None:
                return None

            old_meta = _meta_to_dict(item.get("metadata"))
            old_q = float(old_meta.get("q_value", self.rl_config.q_init_pos if self.rl_config else 0.0))

            new_q = old_q + q_increment

            # Clamp to [q_floor, q_ceiling]
            if self.rl_config is not None:
                if self.rl_config.q_floor is not None:
                    new_q = max(float(self.rl_config.q_floor), new_q)
                if self.rl_config.q_ceiling is not None:
                    new_q = min(float(self.rl_config.q_ceiling), new_q)

            new_meta = old_meta | {
                "q_value": float(new_q),
                "q_updated_at": _now_iso(),
                "last_used_at": _now_iso(),
            }

            memory_text = item.get("memory", "")
            self._store.update(mem_id, {"id": mem_id, "memory": memory_text, "metadata": new_meta})

            return mem_id, float(new_q)
        except Exception as e:
            logger.error(f"[MemQ] Unable to update memory {mem_id}: {e}")
            return None

    def compute_bellman_td_and_accumulate(
        self,
        edges: List[Dict[str, Any]],
        memid_pair: dict,
    ) -> Tuple[float, int]:
        """Backward-pass Bellman TD: compute per-edge δ = R + γ·Q(child) - Q(parent) and accumulate ΔQ.

        Called at epoch end when all new memories exist in the store.

        Each edge represents a task that retrieved parent memories and created a child memory:
            edge = {"reward": float, "retrieved_ids": [parent_ids], "new_mem_id": child_id | None}

        For each (parent ← child) edge:
            δ = R + γ · Q(child) - Q(parent)
            ΔQ(parent) += α · δ  (+ structural BFS propagation if enabled)

        Args:
            edges: Per-task edge records collected during mini-batches.
            memid_pair: DAG mapping child_mem → [parent_mems].

        Returns:
            (sum_td, sum_td_sq, count) for TensorBoard logging of bias/variance.
        """
        if self.rl_config is None:
            return 0.0, 0

        alpha = self.get_alpha()
        gamma = self.rl_config.gamma
        trace_mode = getattr(self.rl_config, "trace_mode", "temporal")
        trace_lambda = self.rl_config.trace_lambda
        max_depth = getattr(self.rl_config, "structural_max_depth", 7)
        dag = self._memid_pair  # for structural BFS

        sum_td_sq = 0.0
        sum_td = 0.0
        td_count = 0

        for edge in edges:
            reward = edge["reward"]
            retrieved_ids = edge.get("retrieved_ids") or []
            child_id = edge.get("new_mem_id")

            # Get child Q (next-state value)
            child_q = 0.0
            if child_id and gamma > 0:
                child_item = self._store.get(child_id)
                if child_item is not None:
                    child_meta = _meta_to_dict(child_item.get("metadata"))
                    try:
                        child_q = float(child_meta.get("q_value", 0.0))
                    except (TypeError, ValueError):
                        child_q = 0.0

            # Compute per-edge δ for each parent
            for parent_id in retrieved_ids:
                if not parent_id:
                    continue
                parent_item = self._store.get(parent_id)
                if parent_item is None:
                    continue
                parent_meta = _meta_to_dict(parent_item.get("metadata"))
                try:
                    parent_q = float(parent_meta.get("q_value", 0.0))
                except (TypeError, ValueError):
                    parent_q = 0.0

                delta = reward + gamma * child_q - parent_q

                sum_td += delta
                sum_td_sq += delta * delta
                td_count += 1

                # Accumulate ΔQ for this parent (depth 0)
                increment = alpha * delta
                self._accumulated_dq[parent_id] = self._accumulated_dq.get(parent_id, 0.0) + increment
                self._accumulated_dq_count[parent_id] = self._accumulated_dq_count.get(parent_id, 0) + 1

                # Structural mode: propagate along DAG with λ^depth
                if trace_mode == "structural" and dag is not None:
                    visited: set = {parent_id}
                    queue = []
                    # Enqueue parents of parent_id (depth 1+)
                    if parent_id in dag:
                        for grandparent_id in dag[parent_id]:
                            if grandparent_id not in visited:
                                queue.append((grandparent_id, 1))
                    while queue:
                        mem_id, depth = queue.pop(0)
                        if mem_id in visited or depth > max_depth:
                            continue
                        visited.add(mem_id)
                        discount = (gamma * trace_lambda) ** depth
                        if discount < 1e-12:
                            continue
                        prop_increment = alpha * delta * discount
                        self._accumulated_dq[mem_id] = self._accumulated_dq.get(mem_id, 0.0) + prop_increment
                        self._accumulated_dq_count[mem_id] = self._accumulated_dq_count.get(mem_id, 0) + 1
                        # Continue BFS
                        if dag is not None and mem_id in dag:
                            for ancestor_id in dag[mem_id]:
                                if ancestor_id not in visited:
                                    queue.append((ancestor_id, depth + 1))

        logger.info(
            f"[MemQ] Computed {td_count} per-edge TD errors, "
            f"mean_δ²={sum_td_sq / td_count:.4f}" if td_count > 0 else "[MemQ] No edges",
        )
        return sum_td, sum_td_sq, td_count

    def flush_memq_updates(self) -> Dict[str, Optional[float]]:
        """Write phase: apply all accumulated ΔQ to store (called at epoch end).

        For each memory with accumulated ΔQ:
        - Read old Q from store payload
        - new_q = clamp(old_q + accumulated_dq[m], q_floor, q_ceiling)
        - Write to store via ThreadPoolExecutor

        Returns:
            Dict mapping memory_id -> new Q-value (or None if update failed).
        """
        if not self._accumulated_dq:
            logger.info("[MemQ] No accumulated ΔQ to flush")
            return {}

        if not getattr(self, "enable_value_driven", False):
            return {}

        logger.info(f"[MemQ] Flushing ΔQ updates for {len(self._accumulated_dq)} memories")

        results: Dict[str, Optional[float]] = {}
        do_normalize = getattr(self.rl_config, "normalize_dq", False)
        with ThreadPoolExecutor(max_workers=4) as executor:
            future_to_mem = {}
            for mem_id, dq in self._accumulated_dq.items():
                if do_normalize:
                    count = self._accumulated_dq_count.get(mem_id, 1)
                    dq = dq / count if count > 0 else dq
                future_to_mem[executor.submit(self._update_memory_item_memq, mem_id, dq)] = mem_id
            for future in as_completed(future_to_mem):
                mem_id = future_to_mem[future]
                try:
                    result = future.result()
                    if result:
                        updated_mem_id, new_q_value = result
                        results[updated_mem_id] = new_q_value
                except Exception as exc:
                    logger.error(f"[MemQ] {mem_id} update caused an exception: {exc}")

        logger.info(
            f"[MemQ] Flushed {len(results)} Q-value updates. Store size: {len(self._store)}"
        )

        self._accumulated_dq.clear()
        self._accumulated_dq_count.clear()
        return results

    # ---- mem2skill: co-retrieval tracking and skill consolidation ----

    def track_co_retrieval(
        self,
        retrieved_ids_list: List[List[str]],
        successes: List[bool],
    ) -> None:
        """Update pairwise co-retrieval counts from a mini-batch.

        For each task's retrieved-ID set, increment co_retrieval_count for every
        pair. If the task succeeded, also increment co_retrieval_success.

        Args:
            retrieved_ids_list: Per-task list of retrieved memory IDs.
            successes: Per-task success flags.
        """
        for ids, success in zip(retrieved_ids_list, successes):
            if not ids or len(ids) < 2:
                continue
            unique_ids = sorted(set(ids))
            for i in range(len(unique_ids)):
                for j in range(i + 1, len(unique_ids)):
                    pair = frozenset((unique_ids[i], unique_ids[j]))
                    self._co_retrieval_count[pair] = self._co_retrieval_count.get(pair, 0) + 1
                    if success:
                        self._co_retrieval_success[pair] = self._co_retrieval_success.get(pair, 0) + 1

    def track_skill_retrievals(
        self,
        selected_skill_ids_list: List[List[str]],
        successes: List[bool],
    ) -> None:
        """Track how often skills are selected by the LLM.

        Called per mini-batch. Accepts skill IDs directly.

        Args:
            selected_skill_ids_list: Per-task list of selected skill IDs.
            successes: Per-task success flags.
        """
        for ids, success in zip(selected_skill_ids_list, successes):
            if not ids:
                self._skill_total_epoch += 1
                continue
            self._skill_total_epoch += 1

            hit = False
            for sid in ids:
                hit = True
                self._per_skill_hits[sid] = self._per_skill_hits.get(sid, 0) + 1
                if success:
                    self._per_skill_successes[sid] = self._per_skill_successes.get(sid, 0) + 1

            if hit:
                self._skill_hits_epoch += 1

    def detect_skill_candidates(self) -> List[List[str]]:
        """Build co-retrieval graph and find connected components that qualify.

        Returns:
            List of groups (each group is a list of memory IDs).
        """
        cfg = self._mem2skill_config
        if cfg is None:
            return []

        min_co = cfg.min_coretrieval
        min_sr = cfg.min_success_rate
        min_gs = cfg.min_group_size
        max_gs = cfg.max_group_size

        # Build adjacency list from qualifying pairs
        adj: dict[str, set[str]] = defaultdict(set)
        for pair, count in self._co_retrieval_count.items():
            if count < min_co:
                continue
            success_count = self._co_retrieval_success.get(pair, 0)
            if success_count / count < min_sr:
                continue
            ids = list(pair)
            adj[ids[0]].add(ids[1])
            adj[ids[1]].add(ids[0])

        if not adj:
            return []

        # BFS to find connected components
        visited: set[str] = set()
        components: List[List[str]] = []
        for node in adj:
            if node in visited:
                continue
            component: List[str] = []
            queue = [node]
            while queue:
                cur = queue.pop()
                if cur in visited:
                    continue
                visited.add(cur)
                component.append(cur)
                for neighbor in adj.get(cur, set()):
                    if neighbor not in visited:
                        queue.append(neighbor)
            components.append(component)

        # Filter components by size and skip already-consolidated members
        result: List[List[str]] = []
        for comp in components:
            if not (min_gs <= len(comp) <= max_gs):
                continue
            # Skip if any member already has parent_skill_id
            has_consolidated = False
            for mid in comp:
                mem_obj = self._store.get(mid)
                if mem_obj is not None:
                    md = _meta_to_dict(mem_obj.get("metadata"))
                    if md.get("parent_skill_id"):
                        has_consolidated = True
                        break
            if not has_consolidated:
                result.append(comp)

        return result

    def _find_similar_skill(
        self,
        new_text: str,
        threshold: float,
    ) -> Optional[tuple]:
        """Check if a skill with similar content already exists.

        Embeds *new_text* alongside all existing skills' selection-surface
        text (name + description + when_to_use) in a single batch call,
        then computes cosine similarity.

        Returns:
            ``(skill_id, score)`` of the best match above *threshold*,
            or ``None``.
        """
        existing = self._skill_store.list_all()
        if not existing:
            return None

        existing_texts = [
            f"{s.name} {s.description} {s.when_to_use}" for s in existing
        ]

        try:
            all_embeddings = self.embedding_provider.embed(
                [new_text] + existing_texts
            )
        except Exception as e:
            logger.warning(f"[Mem2Skill] Similarity check embedding failed: {e}")
            return None

        import numpy as np

        new_vec = np.array(all_embeddings[0])
        new_norm = float(np.linalg.norm(new_vec))
        if new_norm == 0:
            return None

        best_id: Optional[str] = None
        best_score: float = 0.0

        for i, skill in enumerate(existing):
            ex_vec = np.array(all_embeddings[i + 1])
            ex_norm = float(np.linalg.norm(ex_vec))
            if ex_norm == 0:
                continue
            score = float(np.dot(new_vec, ex_vec) / (new_norm * ex_norm))
            if score > best_score:
                best_score = score
                best_id = skill.skill_id

        if best_id is not None and best_score >= threshold:
            return (best_id, best_score)
        return None

    def _polish_skill(self, skill: Any) -> None:
        """Re-generate a skill's text from all its constituent memories.

        Called in ``dedup_mode='polish'`` after absorbing new constituents.
        Updates ``skill.description``, ``skill.when_to_use``, and
        ``skill.content`` in place using the same LLM prompt template
        as initial generation.
        """
        contents: List[str] = []
        for mid in skill.constituent_ids:
            mem_obj = self._store.get(mid)
            if mem_obj is None:
                continue
            meta = mem_obj.get("metadata")
            fc = meta.get("full_content") if isinstance(meta, dict) else None
            if not fc:
                fc = mem_obj.get("memory", "")
            if fc:
                contents.append(str(fc))

        if len(contents) < 2:
            return

        memory_block = "\n".join(
            f"Memory {i + 1}: {c}" for i, c in enumerate(contents)
        )
        prompt = (
            f"The following {len(contents)} memory entries are frequently used together "
            f"and lead to successful outcomes. Analyze them and extract ONE concise, "
            f"abstract skill that captures their combined knowledge.\n\n"
            f"{memory_block}\n\n"
            f"Output format:\n"
            f"SKILL_NAME: <short identifier, 2-5 words>\n"
            f"SKILL_DESCRIPTION: <one-line abstract description>\n"
            f"WHEN_TO_USE: <conditions under which this skill should be applied>\n"
            f"SKILL_CONTENT: <consolidated procedure, 3-7 steps>"
        )

        try:
            response = self.llm_provider.generate(
                [{"role": "user", "content": prompt}]
            )
        except Exception as e:
            logger.warning(f"[Mem2Skill] Polish LLM call failed: {e}")
            return

        for line in response.split("\n"):
            stripped = line.strip()
            if stripped.upper().startswith("SKILL_NAME:"):
                skill.name = stripped[len("SKILL_NAME:"):].strip() or skill.name
            elif stripped.upper().startswith("SKILL_DESCRIPTION:"):
                skill.description = stripped[len("SKILL_DESCRIPTION:"):].strip() or skill.description
            elif stripped.upper().startswith("WHEN_TO_USE:"):
                skill.when_to_use = stripped[len("WHEN_TO_USE:"):].strip() or skill.when_to_use

        if "SKILL_CONTENT:" in response:
            new_content = response.split("SKILL_CONTENT:", 1)[1].strip()
            if new_content:
                skill.content = new_content

        logger.info(
            f"[Mem2Skill] Polished skill {skill.skill_id[:12]}.. "
            f"name='{skill.name}' from {len(contents)} constituents"
        )

    def generate_and_store_skill(self, group_ids: List[str]) -> Optional[Dict[str, Any]]:
        """Generate a skill from a group of co-retrieved memories and store it.

        Skills are stored in the separate SkillStore (not in MemoryStore).
        They are first-class objects with name/description/when_to_use/content,
        selected by the LLM at task start (not by embedding retrieval).

        Args:
            group_ids: List of memory IDs to consolidate into a skill.

        Returns:
            Detailed skill record dict, or None on failure.
        """
        cfg = self._mem2skill_config
        if cfg is None or not self.llm_provider:
            return None

        # Read full_content for each constituent
        contents: List[str] = []
        retrieval_keys: List[str] = []
        co_weights: List[float] = []
        constituent_details: List[Dict[str, Any]] = []
        for mid in group_ids:
            mem_obj = self._store.get(mid)
            if mem_obj is None:
                logger.warning(f"[Mem2Skill] Memory {mid} not found in store")
                continue

            md = _meta_to_dict(mem_obj.get("metadata"))
            content = md.get("full_content") or mem_obj.get("memory", "")
            memory_key = mem_obj.get("memory", "")
            contents.append(content)
            retrieval_keys.append(memory_key)

            # Sum co-retrieval counts involving this memory as weight
            weight = 0.0
            for pair, count in self._co_retrieval_count.items():
                if mid in pair:
                    weight += count
            co_weights.append(weight)

            constituent_details.append({
                "memory_id": mid,
                "retrieval_key": memory_key[:200],
                "co_weight": float(weight),
            })

        if len(contents) < 2:
            logger.warning(f"[Mem2Skill] Not enough content loaded for group {group_ids}")
            return None

        # Build LLM prompt (4 fields: NAME, DESCRIPTION, WHEN_TO_USE, CONTENT)
        memory_block = "\n".join(
            f"Memory {i + 1}: {c}" for i, c in enumerate(contents)
        )
        prompt = (
            f"The following {len(contents)} memory entries are frequently used together "
            f"and lead to successful outcomes. Analyze them and extract ONE concise, "
            f"abstract skill that captures their combined knowledge.\n\n"
            f"{memory_block}\n\n"
            f"Output format:\n"
            f"SKILL_NAME: <short identifier, 2-5 words>\n"
            f"SKILL_DESCRIPTION: <one-line abstract description>\n"
            f"WHEN_TO_USE: <conditions under which this skill should be applied>\n"
            f"SKILL_CONTENT: <consolidated procedure, 3-7 steps>"
        )

        try:
            response = self.llm_provider.generate(
                [{"role": "user", "content": prompt}]
            )
        except Exception as e:
            logger.error(f"[Mem2Skill] LLM generation failed for group {group_ids}: {e}")
            return None

        # Parse response
        skill_name = ""
        skill_desc = ""
        skill_when = ""
        skill_content = ""
        for line in response.split("\n"):
            stripped = line.strip()
            if stripped.upper().startswith("SKILL_NAME:"):
                skill_name = stripped[len("SKILL_NAME:"):].strip()
            elif stripped.upper().startswith("SKILL_DESCRIPTION:"):
                skill_desc = stripped[len("SKILL_DESCRIPTION:"):].strip()
            elif stripped.upper().startswith("WHEN_TO_USE:"):
                skill_when = stripped[len("WHEN_TO_USE:"):].strip()
            elif stripped.upper().startswith("SKILL_CONTENT:"):
                skill_content = stripped[len("SKILL_CONTENT:"):].strip()

        # If SKILL_CONTENT spans multiple lines, grab everything after the tag
        if "SKILL_CONTENT:" in response:
            skill_content = response.split("SKILL_CONTENT:", 1)[1].strip()

        if not skill_name:
            skill_name = f"Skill from {len(group_ids)} memories"
        if not skill_desc:
            skill_desc = f"Consolidated skill from {len(group_ids)} memories"
        if not skill_when:
            skill_when = "When facing tasks similar to the constituent memories"
        if not skill_content:
            skill_content = response  # fallback to full response

        # Create Skill dataclass and check for dedup before storing
        absorbed_into: Optional[str] = None
        try:
            skill = Skill.create(
                name=skill_name,
                description=skill_desc,
                when_to_use=skill_when,
                content=skill_content,
                constituent_ids=group_ids,
            )

            # --- Dedup: absorb into existing skill if too similar ---
            sim_threshold = getattr(cfg, "skill_similarity_threshold", 0.85)
            dedup_mode = getattr(cfg, "skill_dedup_mode", "skip")

            if sim_threshold < 1.0:
                new_text = f"{skill_name} {skill_desc} {skill_when}"
                match = self._find_similar_skill(new_text, sim_threshold)
                if match:
                    existing_id, score = match
                    existing_skill = self._skill_store.get(existing_id)
                    if existing_skill:
                        added = existing_skill.absorb_constituents(group_ids)
                        absorbed_into = existing_id

                        if dedup_mode == "polish":
                            self._polish_skill(existing_skill)

                        logger.info(
                            f"[Mem2Skill] Dedup ({dedup_mode}): '{skill_name}' "
                            f"absorbed into '{existing_skill.name}' "
                            f"(sim={score:.3f}, +{added} constituents, "
                            f"now {len(existing_skill.constituent_ids)} total)"
                        )
                        skill_id = existing_id
                        # Skip storage — fall through to constituent marking

            if absorbed_into is None:
                # New unique skill — store it
                skill_id = self._skill_store.add(skill)
                logger.info(
                    f"[Mem2Skill] Created skill {skill_id[:12]}.. name='{skill_name}' "
                    f"desc='{skill_desc[:60]}' from {len(group_ids)} constituents"
                )
        except Exception as e:
            logger.error(f"[Mem2Skill] Failed to create/store skill: {e}", exc_info=True)
            return None

        # Mark constituents with parent_skill_id (prevents re-consolidation)
        for mid in group_ids:
            try:
                mem_obj = self._store.get(mid)
                if mem_obj is not None:
                    old_meta = _meta_to_dict(mem_obj.get("metadata"))
                    new_meta = old_meta | {"parent_skill_id": skill_id}
                    memory_text = mem_obj.get("memory", "")
                    self._store.update(mid, {"id": mid, "memory": memory_text, "metadata": new_meta})
            except Exception as e:
                logger.warning(f"[Mem2Skill] Failed to mark constituent {mid}: {e}")

        # Collect pairwise co-retrieval stats for the record
        pair_stats: List[Dict[str, Any]] = []
        group_set = set(group_ids)
        for pair, count in self._co_retrieval_count.items():
            if pair <= group_set:
                pair_ids = sorted(pair)
                pair_stats.append({
                    "pair": pair_ids,
                    "co_retrieval_count": count,
                    "co_retrieval_success": self._co_retrieval_success.get(pair, 0),
                })

        record: Dict[str, Any] = {
            "skill_id": skill_id,
            "skill_name": skill_name,
            "skill_description": skill_desc,
            "skill_when_to_use": skill_when,
            "skill_content": skill_content,
            "num_constituents": len(group_ids),
            "constituents": constituent_details,
            "pair_stats": pair_stats,
            "absorbed_into": absorbed_into,
            "created_at": _now_iso(),
        }
        return record

    def consolidate_skills(self, epoch: Optional[int] = None) -> List[Dict[str, Any]]:
        """Orchestrator: detect skill candidates and generate skills.

        Called at epoch end when mem2skill is enabled.  Uses frequency-based
        windowing: accumulates co-retrieval data for ``cfg.frequency`` epochs,
        then consolidates and resets the window.

        Args:
            epoch: Current epoch number (for logging/records).

        Returns:
            List of detailed skill record dicts for the skills created.
        """
        cfg = self._mem2skill_config
        if cfg is None or not cfg.enabled:
            return []

        # Count this epoch into the current window
        self._m2s_epochs_in_window += 1
        freq = cfg.frequency

        if self._m2s_epochs_in_window < freq:
            logger.info(
                f"[Mem2Skill] Window {self._m2s_epochs_in_window}/{freq}, "
                f"skipping consolidation "
                f"(co-retrieval pairs: {len(self._co_retrieval_count)})"
            )
            return []

        # Window is full — consolidate and reset
        logger.info(
            f"[Mem2Skill] Window complete ({freq} epochs), "
            f"consolidating from {len(self._co_retrieval_count)} co-retrieval pairs"
        )

        candidates = self.detect_skill_candidates()
        if not candidates:
            logger.info("[Mem2Skill] No skill candidates found")
            # Reset window even when no candidates — avoid stale accumulation
            self._m2s_epochs_in_window = 0
            self._co_retrieval_count.clear()
            self._co_retrieval_success.clear()
            return []

        # Sort by aggregate co-retrieval count (descending)
        def _group_weight(group: List[str]) -> int:
            total = 0
            for pair, count in self._co_retrieval_count.items():
                if pair <= set(group):
                    total += count
            return total

        candidates.sort(key=_group_weight, reverse=True)
        candidates = candidates[: cfg.max_skills_per_epoch]

        records: List[Dict[str, Any]] = []
        for group in candidates:
            record = self.generate_and_store_skill(group)
            if record:
                record["epoch"] = epoch
                records.append(record)

        self._mem2skill_records.extend(records)

        total_constituents = sum(r["num_constituents"] for r in records)
        logger.info(
            f"[Mem2Skill] Epoch {epoch}: created {len(records)} skills "
            f"from {len(candidates)} candidate groups, "
            f"covering {total_constituents} constituent memories"
        )
        for r in records:
            logger.info(
                f"[Mem2Skill]   skill={r['skill_id'][:12]}.. "
                f"n_constituents={r['num_constituents']} "
                f"name=\"{r.get('skill_name', '')[:40]}\" "
                f"desc=\"{r.get('skill_description', '')[:80]}\""
            )

        # Reset window: counter + co-retrieval data
        self._m2s_epochs_in_window = 0
        self._co_retrieval_count.clear()
        self._co_retrieval_success.clear()

        return records

    # ---- LLM-driven skill selection (CC-inspired) -------------------------

    def select_skills(self, task_description: str) -> List[Dict[str, Any]]:
        """Select skills for a task via LLM judgment (before memory retrieval).

        Presents a numbered listing of available skills (name + description +
        when_to_use) to the LLM and asks it to pick the relevant ones.

        Returns an empty list when no skills exist or the LLM selects none.
        """
        cfg = self._mem2skill_config
        if cfg is None or not cfg.enabled or not self._skill_store:
            return []
        if not self.llm_provider:
            return []

        listing = self._skill_store.format_listing()
        if not listing:
            return []

        max_k = cfg.skill_max_select

        prompt = (
            "You are a skill selector. Given the task below and the available skills, "
            "select which skills (if any) should be applied. A skill captures reusable "
            "procedural knowledge that may help solve this type of task.\n\n"
            f"Available skills:\n{listing}\n\n"
            f"Task: {task_description}\n\n"
            "Instructions:\n"
            f"- Select 0 to {max_k} skills that are relevant to this task\n"
            "- Output ONLY the skill numbers, comma-separated (e.g., \"1,3\")\n"
            "- Output \"NONE\" if no skills are relevant"
        )

        try:
            response = self.llm_provider.generate(
                [{"role": "user", "content": prompt}]
            )
        except Exception as e:
            logger.warning(f"[Mem2Skill] Skill selection LLM call failed: {e}")
            return []

        # Parse response: expect comma-separated numbers or "NONE"
        text = response.strip().upper()
        if text == "NONE" or not text:
            return []

        selected: List[Dict[str, Any]] = []
        for token in text.replace(" ", "").split(","):
            try:
                idx = int(token)
            except ValueError:
                continue
            skill = self._skill_store.skill_at_index(idx)
            if skill is not None and len(selected) < max_k:
                selected.append({
                    "skill_id": skill.skill_id,
                    "name": skill.name,
                    "description": skill.description,
                    "when_to_use": skill.when_to_use,
                    "content": skill.content,
                    "constituent_ids": skill.constituent_ids,
                })

        if selected:
            logger.info(
                f"[Mem2Skill] Selected {len(selected)} skill(s) for task: "
                + ", ".join(s["name"] for s in selected)
            )

        return selected

    def save_mem2skill_report(self, output_dir: str, epoch: Optional[int] = None) -> Optional[str]:
        """Write accumulated mem2skill records and skill hit stats.

        Called once per epoch. Appends new skill records to JSONL and updates
        the cumulative summary JSON (including skill retrieval hit rates).

        Args:
            output_dir: Directory to write the report file.
            epoch: Current epoch number.

        Returns:
            Path to the summary file, or None if nothing to write.
        """
        import json as _json
        from pathlib import Path

        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        # 1. Append new skill creation records to JSONL
        if self._mem2skill_records:
            out_path = out_dir / "mem2skill_log.jsonl"
            with open(out_path, "a", encoding="utf-8") as f:
                for record in self._mem2skill_records:
                    f.write(_json.dumps(record, ensure_ascii=False, default=str) + "\n")
            logger.info(
                f"[Mem2Skill] Appended {len(self._mem2skill_records)} records to {out_path}"
            )

        # 2. Compute epoch skill hit rate
        epoch_hit_rate = (
            self._skill_hits_epoch / self._skill_total_epoch
            if self._skill_total_epoch > 0
            else 0.0
        )

        logger.info(
            f"[Mem2Skill] Epoch {epoch} skill hit rate: "
            f"{self._skill_hits_epoch}/{self._skill_total_epoch} "
            f"= {epoch_hit_rate:.2%}"
        )

        # 3. Build per-skill hit stats snapshot
        per_skill_stats: List[Dict[str, Any]] = []
        for sid, hits in sorted(self._per_skill_hits.items(), key=lambda x: -x[1]):
            succ = self._per_skill_successes.get(sid, 0)
            per_skill_stats.append({
                "skill_id": sid,
                "total_hits": hits,
                "total_successes": succ,
                "success_rate": succ / hits if hits > 0 else 0.0,
            })

        # 4. Update cumulative summary JSON
        summary_path = out_dir / "mem2skill_summary.json"
        summary: Dict[str, Any] = {}
        if summary_path.exists():
            try:
                with open(summary_path, "r", encoding="utf-8") as f:
                    summary = _json.load(f)
            except Exception:
                summary = {}

        total_skills = summary.get("total_skills", 0) + len(self._mem2skill_records)
        total_constituents = summary.get("total_constituents", 0) + sum(
            r["num_constituents"] for r in self._mem2skill_records
        )
        epoch_history = summary.get("epoch_history", [])
        epoch_history.append({
            "epoch": epoch,
            "skills_created": len(self._mem2skill_records),
            "constituents_covered": sum(
                r["num_constituents"] for r in self._mem2skill_records
            ),
            "skill_ids": [r["skill_id"] for r in self._mem2skill_records],
            "skill_hit_rate": round(epoch_hit_rate, 4),
            "skill_hits": self._skill_hits_epoch,
            "skill_retrievals_total": self._skill_total_epoch,
        })
        summary = {
            "total_skills": total_skills,
            "total_constituents": total_constituents,
            "epoch_history": epoch_history,
            "per_skill_stats": per_skill_stats,
        }
        with open(summary_path, "w", encoding="utf-8") as f:
            _json.dump(summary, f, ensure_ascii=False, indent=2)

        # 5. Reset epoch counters and clear record buffer
        self._skill_hits_epoch = 0
        self._skill_total_epoch = 0
        self._mem2skill_records.clear()

        return str(summary_path)

    def update_values_chain_rl(
        self,
        des_id_list: list,
        memid_pair: dict,
        successes: list,
    ) -> Dict[str, Optional[float]]:
        """Update Q-values for direct (single-hop) memory references via RL.

        Uses get_chain_single to find depth-1 references and applies
        standard single-step Q-learning updates.
        """
        if not getattr(self, "enable_value_driven", False):
            return {}

        result_chains = []
        for idx, des_id in enumerate(des_id_list):
            memid = des_id[1]
            result_chain = self.get_chain_single(memid, memid_pair)
            for chain_id in result_chain:
                reward = (
                    self.rl_config.success_reward
                    if successes[idx]
                    else self.rl_config.failure_reward
                )
                result_chains.append((chain_id, reward, None))

        results: Dict[str, Optional[float]] = {}
        with ThreadPoolExecutor(max_workers=1) as executor:
            future_to_mem = {
                executor.submit(self._apply_q_update, mem_id, reward, next_max_q): mem_id
                for mem_id, reward, next_max_q in result_chains
            }
            for future in as_completed(future_to_mem):
                mem_id = future_to_mem[future]
                try:
                    new_q_value = future.result()
                    results[mem_id] = new_q_value
                except Exception as e:
                    results[mem_id] = None
                    logger.info(f"Failed to update Q-value for {mem_id}: {e}")
        logger.info(f"[Chain RL] Updated {len(results)} Q-values. Store size: {len(self._store)}")
        return results

    def _process_mem_id_memp(self, mem_id: str) -> Optional[tuple]:
        """Read existing Q-value for a memory and refresh its last_used_at timestamp."""
        try:
            item = self._store.get(mem_id)
        except Exception as e:
            raise RuntimeError(f"Unable to fetch memory {mem_id}: {e}")
        if item is None:
            return None
        old_meta = _meta_to_dict(item.get("metadata"))
        old_q = float(old_meta.get("q_value", 0))
        new_meta = old_meta | {
            "q_value": old_q,
            "q_visits": 0,
            "last_used_at": _now_iso(),
        }
        self._store.update(mem_id, {"id": mem_id, "memory": item.get("memory", ""), "metadata": new_meta})
        return (mem_id, old_q)

    def update_values_chain_memp(
        self,
        des_id_list: list,
        memid_pair: dict,
        successes: list,
    ) -> Dict[str, Optional[float]]:
        """Touch (refresh) all referenced memories without changing Q-values (memp baseline)."""
        if not getattr(self, "enable_value_driven", False):
            return {}

        all_mem_ids = []
        for des_id in des_id_list:
            memid = des_id[1]
            result_chain = self.get_chain(memid, memid_pair)
            for chain in result_chain:
                all_mem_ids.extend(chain)

        unique_mem_ids = list(set(all_mem_ids))
        results: Dict[str, Optional[float]] = {}

        with ThreadPoolExecutor(max_workers=4) as executor:
            future_to_mem_id = {
                executor.submit(self._process_mem_id_memp, mem_id): mem_id
                for mem_id in unique_mem_ids
            }
            for future in as_completed(future_to_mem_id):
                mem_id = future_to_mem_id[future]
                try:
                    result = future.result()
                    if result is not None:
                        mem_id, old_q = result
                        results[mem_id] = old_q
                except Exception as exc:
                    logger.error(f"Memory ID {mem_id} failed with exception: {exc}")

        return results

    def update_memory(
        self,
        task_description: str,
        trajectory: str,
        success: bool,
        retrieved_memory_ids: Optional[List[str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Optional[str]:
        """
        Update memory based on new task experience using the configured update strategy.

        Args:
            task_description: Natural language description of the task
            trajectory: Detailed step-by-step trajectory of task execution
            success: Whether the task was completed successfully
            retrieved_memory_ids: IDs of memories that were retrieved for this task
            metadata: Optional additional metadata

        Returns:
            Memory ID if new memory was created or updated, None otherwise

        Raises:
            RuntimeError: If memory update fails
        """

        updater = get_updater(
            self.strategy_config.update,
            store=self._store,
            num_workers=self.num_workers,
            user_id=self.user_id,
            strategies=self.strategy_config,
            llm=self.llm_provider,
            embedder=self.embedding_provider,
            memory_confidence=self.memory_confidence,
            adjustment_mode=getattr(self, "adjustment_mode", "append"),
            adjustment_confidence_factor=0.8,
            adjustment_include_failed_trajectory=getattr(
                self, "adjustment_include_failed_trajectory", False
            ),
        )
        return updater.update(
            task_description=task_description,
            trajectory=trajectory,
            success=success,
            retrieved_memory_ids=retrieved_memory_ids,
            metadata=metadata,
        )

    def _prepare_memory_item(
        self,
        task_description: str,
        trajectory: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        [NEW HELPER METHOD]
        This is the "thinking" part of build_memory. It performs all CPU/IO-bound
        operations (LLM calls, embedding) to create a memory item dict, but does NOT
        write it to the store. This method is safe to run in parallel.

        Args:
            task_description: Natural language description of the task.
            trajectory: Detailed step-by-step trajectory of task execution.
            metadata: Optional additional metadata.

        Returns:
            A fully prepared memory item dict ready for insertion.
        """
        # This code is a direct copy of the logic inside `build_memory`, but stops before store.add

        # Extract source benchmark from metadata
        source_benchmark = (metadata or {}).get("source_benchmark", "unknown")
        raw_success = (metadata or {}).get("success", None)
        success = _coerce_success(raw_success)
        # Use Builder pattern to generate memory content
        builder = get_builder(self.strategy_config.build, self.llm_provider)
        memory_content = builder.build(task_description, trajectory)

        # Create procedural memory based on build strategy
        if self.strategy_config.build == BuildStrategy.TRAJECTORY:
            procedural_memory = ProceduralMemory.create_trajectory_memory(
                task_description=task_description,
                trajectory=memory_content,  # Use builder output
                build_strategy=self.strategy_config.build,
                retrieve_strategy=self.strategy_config.retrieve,
                update_strategy=self.strategy_config.update,
                source_benchmark=source_benchmark,
                confidence_score=self.memory_confidence,
            )

        elif self.strategy_config.build == BuildStrategy.SCRIPT:
            procedural_memory = ProceduralMemory.create_script_memory(
                task_description=task_description,
                script=memory_content,  # Use builder output
                trajectory=trajectory,  # Keep original trajectory for reference
                build_strategy=self.strategy_config.build,
                retrieve_strategy=self.strategy_config.retrieve,
                update_strategy=self.strategy_config.update,
                source_benchmark=source_benchmark,
                confidence_score=self.memory_confidence,
            )

        else:  # BuildStrategy.PROCEDURALIZATION
            # For proceduralization, the builder returns combined content
            # Extract script from the combined content for metadata
            lines = memory_content.split("\n")
            script_start = None
            trajectory_start = None

            for i, line in enumerate(lines):
                if line.strip() == "SCRIPT:":
                    script_start = i + 1
                elif line.strip() == "TRAJECTORY:":
                    trajectory_start = i + 1
                    break

            if script_start is not None and trajectory_start is not None:
                script = "\n".join(lines[script_start : trajectory_start - 2]).strip()
            else:
                # Fallback: generate script separately if parsing fails
                script = self.llm_provider.generate_script(trajectory)

            procedural_memory = ProceduralMemory.create_procedural_memory(
                task_description=task_description,
                script=script,
                trajectory=trajectory,
                build_strategy=self.strategy_config.build,
                retrieve_strategy=self.strategy_config.retrieve,
                update_strategy=self.strategy_config.update,
                source_benchmark=source_benchmark,
                confidence_score=self.memory_confidence,
            )

        # Generate retrieval keys if needed
        if self.strategy_config.retrieve == RetrieveStrategy.AVEFACT:
            keywords = self.llm_provider.extract_keywords(
                task_description, self.max_keywords
            )
            avefact_vector = self.avefact_keyer.generate_key(task_description)
            procedural_memory.memp_metadata.avefact_keywords = keywords
            procedural_memory.memp_metadata.avefact_vector = avefact_vector
        elif self.strategy_config.retrieve == RetrieveStrategy.QUERY:
            query_vector = self.simple_keyer.generate_key(task_description)
            procedural_memory.memp_metadata.query_vector = query_vector

        # Write using _store with retrieval key = task_description (embedding),
        # and full content stored in metadata.full_content
        full_content = f"Task: {task_description}\n\n{procedural_memory.memory_content}"

        base_meta = {
            "type": "procedure",
            "source": "conversation",
            "source_benchmark": source_benchmark,
            "success": success,
            "strategy_build": self.strategy_config.build.value,
            "strategy_retrieve": self.strategy_config.retrieve.value,
            "strategy_update": self.strategy_config.update.value,
            "confidence": self.memory_confidence,
            "full_content": full_content,
        }
        if (
            getattr(self, "enable_value_driven", False)
            and getattr(self, "rl_config", None) is not None
        ):
            # User-selected behavior: unknown success defaults to q_init_pos.
            is_success = True if success is None else bool(success)
            base_meta |= {
                "q_value": (
                    float(self.rl_config.q_init_pos)
                    if is_success
                    else float(self.rl_config.q_init_neg)
                ),
                "q_visits": 0,
                "retrieval_count": 0,
                "q_updated_at": datetime.now().isoformat(),
                "last_used_at": datetime.now().isoformat(),
                "reward_ma": 0.0,
            }

        import uuid
        mem_id = str(uuid.uuid4())
        vector = self.embedding_provider.embed([task_description])[0]
        item = {"id": mem_id, "memory": task_description, "metadata": base_meta, "_vector": vector}
        return item

    def build_memories(
        self,
        task_descriptions: List[str],
        trajectories: List[str],
        metadatas: Optional[List[Dict]] = None,
    ) -> Dict[str, str]:
        """
        Builds memories in a batch from lists of data.
        Returns a dict mapping task_description -> memory_id.
        """
        logger.info(f"Starting parallel build for {len(task_descriptions)} memories...")

        items_to_add = []
        metadatas = metadatas or [{} for _ in task_descriptions]

        # --- Phase 1: Parallel "Thinking" ---
        with ThreadPoolExecutor(max_workers=self.num_workers) as executor:
            # Use zip to iterate through all lists in parallel
            tasks = [
                executor.submit(self._prepare_memory_item, td, traj, meta)
                for td, traj, meta in zip(task_descriptions, trajectories, metadatas)
            ]

            for future in tqdm(tasks, desc="Building memories (Parallel Processing)"):
                try:
                    items_to_add.append(future.result())
                except Exception as e:
                    logger.error(f"Failed to prepare a memory item in parallel: {e}")

        if not items_to_add:
            logger.warning(
                "No memory items were successfully prepared. Aborting build."
            )
            return {}

        # --- Phase 2: Serial "Writing" ---
        # Now, add all the prepared items to the store in a single, safe, serial operation.
        logger.info(
            f"Writing {len(items_to_add)} prepared memory items to the store..."
        )

        # The actual store write operation
        for item in tqdm(items_to_add):
            mem_id = item["id"]
            vector = item.pop("_vector")
            self._store.add(mem_id, vector, item)

        # Create the results map
        results: Dict[str, str] = {
            str(item["memory"]): str(item["id"]) for item in items_to_add
        }
        logger.info("Batch memory build complete.")
        return results

    def update_memories(
        self,
        task_descriptions: List[str],
        trajectories: List[str],
        successes: List[bool],
        retrieved_ids_list: List[List[str]],
        metadatas: Optional[List[Dict]] = None,
        images_list: Optional[List[Optional[List[Dict[str, Any]]]]] = None,
    ) -> List[Optional[str]]:
        """
        Updates memories in a batch by delegating to the parallel-capable
        updater's `update_batch` method.
        """
        logger.info("Delegating batch update to the configured updater...")

        # 1. Get the appropriate updater instance
        updater = get_updater(
            self.strategy_config.update,
            store=self._store,
            num_workers=self.num_workers,
            user_id=self.user_id,
            strategies=self.strategy_config,
            llm=self.llm_provider,
            embedder=self.embedding_provider,
            memory_confidence=self.memory_confidence,
            adjustment_mode=getattr(self, "adjustment_mode", "append"),
            adjustment_confidence_factor=0.8,
            adjustment_include_failed_trajectory=getattr(
                self, "adjustment_include_failed_trajectory", False
            ),
        )

        # 2. Call its parallel-capable batch method
        return updater.update_batch(
            task_descriptions=task_descriptions,
            trajectories=trajectories,
            successes=successes,
            retrieved_ids_list=retrieved_ids_list,
            metadatas=metadatas,
            images_list=images_list,
        )

    def prepare_memory_candidates(
        self,
        task_descriptions: List[str],
        trajectories: List[str],
        successes: List[bool],
        retrieved_ids_list: List[List[str]],
        metadatas: Optional[List[Dict[str, Any]]] = None,
        images_list: Optional[List[Optional[List[Dict[str, Any]]]]] = None,
    ) -> List[Optional[Dict[str, Any]]]:
        """Run the configured updater's candidate construction without writing.

        RAG and VPI can therefore share exactly the same candidate-memory
        generator while differing only in whether every candidate is accepted or
        a value-aware filter is applied before insertion.
        """
        updater = get_updater(
            self.strategy_config.update,
            store=self._store,
            num_workers=self.num_workers,
            user_id=self.user_id,
            strategies=self.strategy_config,
            llm=self.llm_provider,
            embedder=self.embedding_provider,
            memory_confidence=self.memory_confidence,
            adjustment_mode=getattr(self, "adjustment_mode", "append"),
            adjustment_confidence_factor=0.8,
            adjustment_include_failed_trajectory=getattr(
                self, "adjustment_include_failed_trajectory", False
            ),
        )
        metadatas = metadatas or [{} for _ in task_descriptions]
        images_list = images_list or [None for _ in task_descriptions]
        candidates: List[Optional[Dict[str, Any]]] = [None] * len(task_descriptions)
        with ThreadPoolExecutor(max_workers=self.num_workers) as executor:
            futures = {
                executor.submit(
                    updater.prepare_update_op,
                    task_description,
                    trajectory,
                    success,
                    retrieved_ids,
                    metadata,
                    images,
                ): index
                for index, (
                    task_description,
                    trajectory,
                    success,
                    retrieved_ids,
                    metadata,
                    images,
                ) in enumerate(zip(
                    task_descriptions,
                    trajectories,
                    successes,
                    retrieved_ids_list,
                    metadatas,
                    images_list,
                ))
            }
            for future in as_completed(futures):
                index = futures[future]
                try:
                    candidates[index] = future.result()
                except Exception:
                    logger.error(
                        "Failed to prepare memory candidate for task %s",
                        task_descriptions[index],
                        exc_info=True,
                    )
        return candidates

    def add_memory(
        self,
        task_description: str,
        trajectory: str,
        success: bool,
        retrieved_memory_query: Optional[List[Tuple[str, float]]] = None,
        retrieved_memory_ids: Optional[List[str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Optional[str]:
        """
        Add a single memory entry into the system.

        This is a thin wrapper around `add_memories()` to avoid maintaining two
        divergent implementations. It preserves the historical single-item API
        while reusing the batch-safe update/write path.
        """
        try:
            results = self.add_memories(
                task_descriptions=[task_description],
                trajectories=[trajectory],
                successes=[bool(success)],
                retrieved_memory_queries=[retrieved_memory_query],
                retrieved_memory_ids_list=[retrieved_memory_ids],
                metadatas=[metadata],
            )
            if not results:
                return None
            first = results[0]
            if isinstance(first, (list, tuple)) and len(first) >= 2:
                return first[1]
            return None
        except Exception as e:
            import traceback

            print(f"[add_memory] Error: {e}\n{traceback.format_exc()}")
            return None


    def _normalize_sim_score(self, sim: float) -> float:
        """Z-score normalize similarity using corpus-level stats."""
        if not self.normalize_sim:
            return float(sim)
        std = self.sim_norm_std if self.sim_norm_std > 1e-9 else 1.0
        return (sim - self.sim_norm_mean) / std

    def set_epoch_info(self, current_epoch: int, total_epochs: int) -> None:
        """Called by runners at the start of each epoch."""
        self._current_epoch = current_epoch
        self._total_epochs = max(total_epochs, 1)

    def get_alpha(self) -> float:
        """Return scheduled alpha based on current epoch progress."""
        cfg = self.rl_config
        if cfg is None:
            return 0.1
        if cfg.alpha_schedule != "cosine":
            return cfg.alpha
        import math
        t = self._current_epoch
        T = self._total_epochs
        return cfg.alpha_min + 0.5 * (cfg.alpha - cfg.alpha_min) * (1.0 + math.cos(math.pi * t / T))

    def _normalize_q_score(self, q: float) -> float:
        """Max-scale Q value to [0, 1]."""
        if not self.normalize_q:
            return float(q)
        if self._q_max < 1e-9:
            self._update_q_max()
        q_max = self._q_max if self._q_max > 1e-9 else 1.0
        return float(q) / q_max

    def _update_q_max(self) -> None:
        """Recompute max Q-value from all memories in the store."""
        all_items = self._store.get_all()
        q_max = 0.0
        for item in all_items:
            meta = item.get("metadata")
            if isinstance(meta, dict) and "q_value" in meta:
                try:
                    q_max = max(q_max, float(meta["q_value"]))
                except (TypeError, ValueError):
                    pass
        self._q_max = q_max
        if q_max > 0:
            logger.info(f"[Q-Norm] Updated q_max={self._q_max:.4f}, n={len(all_items)}")

    def retrieve_query(
        self,
        task_description: str,
        k: int = 5,
        threshold: float = 0.0,
        metadata_filter: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Unified retrieval using similarity-Q hybrid weighting.
        No two-stage retrieval; directly scores candidates by sim and Q mixture.

        Returns:
            {
                "actions": [...],
                "selected": [...],
                "candidates": [...],
                "simmax": float
            }
        """

        try:
            # -------- Basic checks --------
            if not hasattr(self, "dict_memory") or not self.dict_memory:
                return {"actions": [], "selected": [], "candidates": [], "simmax": 0.0}

            if not getattr(self, "embedding_provider", None):
                raise RuntimeError("embedding_provider is required for local retrieval")

            embed = getattr(self.embedding_provider, "embed", None)
            if not callable(embed):
                raise RuntimeError("embedding_provider.embed() not callable")

            # -------- Compute query embedding --------
            queries = list(self.dict_memory.keys())
            if not queries:
                return {"actions": [], "selected": [], "candidates": [], "simmax": 0.0}

            query_vec = get_embedding_with_retry(embed, [task_description])[0]
            query_norm = math.sqrt(sum(x * x for x in query_vec)) or 1e-8

            query_embeddings = getattr(self, "query_embeddings", {})
            missing_queries = [q for q in queries if q not in query_embeddings]

            if missing_queries:
                logger.info(
                    f"Missing embeddings for {len(missing_queries)} queries, fetching..."
                )
                new_vecs = get_embedding_with_retry(embed, missing_queries)
                for q, v in zip(missing_queries, new_vecs):
                    query_embeddings[q] = v
                self.query_embeddings.update(query_embeddings)

            # -------- Compute similarity for all queries --------
            sim_list = []
            for q in queries:
                qv = query_embeddings[q]
                q_norm = math.sqrt(sum(x * x for x in qv)) or 1e-8
                sim = sum(a * b for a, b in zip(query_vec, qv)) / (query_norm * q_norm)
                if sim >= threshold:
                    sim_list.append((q, sim))
            sim_list.sort(key=lambda x: x[1], reverse=True)

            if metadata_filter is None and k is not None:
                sim_list = sim_list[:k]
            if not sim_list:
                return {"actions": [], "selected": [], "candidates": [], "simmax": 0.0}

            # -------- Fetch memory objects, build candidate list --------
            candidates = []
            filtered_sim_list = []
            seen_candidate_ids: set[str] = set()
            for q, sim in sim_list:
                mem_ids = self.dict_memory.get(q, [])
                matched_query = False
                for mid in mem_ids:
                    if mid in seen_candidate_ids:
                        continue
                    seen_candidate_ids.add(mid)
                    try:
                        mem_obj = self._store.get(mid)

                        if mem_obj is not None:
                            md = mem_obj.get("metadata", {})
                            md_dict = _meta_to_dict(md)
                            if metadata_filter is not None and any(
                                md_dict.get(key) != expected
                                for key, expected in metadata_filter.items()
                            ):
                                continue
                            content = None
                            try:
                                if isinstance(md, dict):
                                    content = md.get("full_content")
                            except Exception:
                                content = None

                            candidates.append(
                                {
                                    "memory_id": mid,
                                    "content": content,
                                    "similarity": float(sim),
                                    "metadata": md,
                                    "memory_item": mem_obj,
                                }
                            )
                            matched_query = True
                    except Exception:
                        logger.info(f"Failed to load memory {mid}", exc_info=True)

                if matched_query:
                    filtered_sim_list.append((q, sim))
                    if (
                        metadata_filter is not None
                        and k is not None
                        and len(filtered_sim_list) >= k
                    ):
                        break

            if metadata_filter is not None:
                sim_list = filtered_sim_list

            if not candidates:
                return {"actions": [], "selected": [], "candidates": [], "simmax": 0.0}

            # -------- Compute Q value for each candidate --------
            enriched = []
            simmax = 0.0
            q_values = []
            for c in candidates:
                sim = c["similarity"]
                simmax = max(simmax, sim)

                # Read Q-value from store payload metadata
                mem_id = c.get("memory_id")
                md = _meta_to_dict(c.get("metadata"))
                # Stable "task" identifier for de-dup (LLB-only usage).
                # NOTE: task_id can legally be 0, so avoid truthiness-based fallbacks.
                task_id = extract_task_id(md)

                has_meta_q = isinstance(md, dict) and ("q_value" in md)
                q = md.get("q_value", self.rl_config.q_init_pos)
                try:
                    q = float(q)
                except Exception:
                    q = self.rl_config.q_init_pos

                # recency boost
                if self.rl_config.recency_boost > 0 and md.get("last_used_at"):
                    ts = md["last_used_at"]
                    if isinstance(ts, str) and len(ts) >= 10:
                        q += self.rl_config.recency_boost

                # Optional Q floor (LLB may set this via experiment.llb_q_floor).
                q_floor = getattr(self.rl_config, "q_floor", None)
                if q_floor is not None:
                    try:
                        q = max(float(q_floor), float(q))
                    except Exception:
                        pass

                c_local = dict(c)
                c_local["q_estimate"] = q
                c_local["task_id"] = (str(task_id) if task_id is not None else None)
                q_values.append(q)
                enriched.append(c_local)

            # -------- Optional Q threshold --------
            q_min = getattr(self.rl_config, "q_min_threshold", None)
            if q_min is not None:
                enriched = [c for c in enriched if c["q_estimate"] >= q_min]

            if not enriched:
                return {
                    "actions": [],
                    "selected": [],
                    "candidates": [],
                    "simmax": simmax,
                }

            # -------- Hybrid scoring (similarity + Q) --------
            w_sim = self.weight_sim
            w_q = self.weight_q

            sim_zs, q_zs, scores = [], [], []
            for c in enriched:
                sim = c["similarity"]
                q = c["q_estimate"]

                sim_z = self._normalize_sim_score(sim)
                q_z = self._normalize_q_score(q)

                c["similarity_z"] = sim_z
                c["q_z"] = q_z
                c["score"] = sim_z * w_sim + q_z * w_q

                sim_zs.append(sim_z)
                q_zs.append(q_z)
                scores.append(c["score"])

                logger.debug(
                    f"[Scoring] sim={sim:.4f} sim_z={sim_z:.4f} | q={q:.4f} q_z={q_z:.4f} | "
                    f"score={c['score']:.4f} (w_sim={w_sim}, w_q={w_q}) | "
                    f"q_max={self._q_max:.4f}"
                )

            if sim_zs:
                logger.info(
                    f"[Scoring Summary] candidates={len(enriched)}, "
                    f"sim_z: [{min(sim_zs):.2f}, {max(sim_zs):.2f}], "
                    f"q_z: [{min(q_zs):.2f}, {max(q_zs):.2f}], "
                    f"score: [{min(scores):.2f}, {max(scores):.2f}]"
                )

            # -------- Sort by hybrid score --------
            enriched_sorted = sorted(enriched, key=lambda x: x["score"], reverse=True)

            # -------- epsilon-greedy sampling --------
            topk = min(self.rl_config.topk, len(enriched_sorted))
            if not getattr(self, "dedup_by_task_id", False):
                if random.random() < self.rl_config.epsilon:
                    selected = random.sample(enriched_sorted, topk)
                else:
                    selected = enriched_sorted[:topk]
            else:
                # LLB-only: de-dup by task_id while keeping epsilon-greedy behavior.
                # - greedy: iterate score-desc
                # - epsilon: shuffle before taking unique tasks
                pool = list(enriched_sorted)
                if random.random() < self.rl_config.epsilon:
                    random.shuffle(pool)

                selected = []
                seen_tasks: set[str] = set()
                for cand in pool:
                    tid = cand.get("task_id")
                    # If task_id missing, treat as unique by memory_id to avoid collapsing unrelated entries.
                    key = str(tid) if tid else f"__missing_task_id__:{cand.get('memory_id')}"
                    if key in seen_tasks:
                        continue
                    seen_tasks.add(key)
                    selected.append(cand)
                    if len(selected) >= topk:
                        break

            # -------- mem2skill: cap skills in natural retrieval --------
            m2s_cfg = getattr(self, "_mem2skill_config", None)
            max_skill_cap = (
                getattr(m2s_cfg, "max_skill_in_retrieval", None)
                if m2s_cfg is not None and getattr(m2s_cfg, "enabled", False)
                else None
            )
            if max_skill_cap is not None and selected:
                skill_indices = [
                    i for i, c in enumerate(selected)
                    if _meta_to_dict(c.get("metadata")).get("is_skill")
                ]
                if len(skill_indices) > max_skill_cap:
                    # Keep the first max_skill_cap skills (highest score), remove rest
                    to_remove = set(skill_indices[max_skill_cap:])
                    kept = [c for i, c in enumerate(selected) if i not in to_remove]
                    # Back-fill from enriched_sorted with non-skill, non-selected candidates
                    selected_ids = {c["memory_id"] for c in kept}
                    for c in enriched_sorted:
                        if len(kept) >= topk:
                            break
                        if c["memory_id"] not in selected_ids and not _meta_to_dict(c.get("metadata")).get("is_skill"):
                            kept.append(c)
                            selected_ids.add(c["memory_id"])
                    selected = kept

            # Increment retrieval count for selected memories
            for s in selected:
                mid = s.get("memory_id")
                if mid:
                    item = self._store.get(mid)
                    if item is not None:
                        md = item.get("metadata", {})
                        if isinstance(md, dict):
                            md["retrieval_count"] = md.get("retrieval_count", 0) + 1
                            md["last_used_at"] = _now_iso()

            return {
                "actions": [s["memory_id"] for s in selected],
                "selected": selected,
                "candidates": enriched_sorted,
                "simmax": simmax,
            }, sim_list

        except Exception as e:
            logger.info(
                f"Local retrieve failed, task_desc: {task_description}", exc_info=True
            )
            raise RuntimeError(f"Local retrieve failed: {e}")

    def add_memories(
        self,
        task_descriptions: List[str],
        trajectories: List[str],
        successes: List[bool],
        retrieved_memory_queries: Optional[List[List[Tuple[str, float]]]] = None,
        retrieved_memory_ids_list: Optional[List[Optional[List[str]]]] = None,
        metadatas: Optional[List[Optional[Dict[str, Any]]]] = None,
        images_list: Optional[List[Optional[List[Dict[str, Any]]]]] = None,
    ) -> Dict[str, Optional[str]]:
        """
        Batch version of `add_memory`.

        For each (task_description, trajectory, success), determine if a similar query already exists.
        If yes, attach the trajectory to that query; otherwise, create a new query entry.
        Stores query embeddings for new queries to avoid recomputation during retrieval.

        Args:
            task_descriptions: List of task descriptions.
            trajectories: List of trajectories corresponding to each task.
            successes: List of success flags.
            retrieved_memory_queries: Optional list of lists, each containing (query, score) pairs.
            retrieved_memory_ids_list: Optional list of retrieved memory ID lists for each task.
            metadatas: Optional list of metadata dicts.

        Returns:
            Dict mapping task_description → memory_id (or None if failed).
        """
        try:
            if not hasattr(self, "dict_memory"):
                self.dict_memory = {}
            if not hasattr(self, "query_embeddings"):
                self.query_embeddings = {}

            similarity_threshold = getattr(self, "add_similarity_threshold", 0.8)
            n = len(task_descriptions)

            if retrieved_memory_queries is None:
                retrieved_memory_queries = [None] * n
            if retrieved_memory_ids_list is None:
                retrieved_memory_ids_list = [None] * n
            if metadatas is None:
                metadatas = [None] * n
            if images_list is None:
                images_list = [None] * n
            td_list = []
            traj_list = []
            succ_list = []
            retrieved_ids_payload = []
            metadata_list = []
            imgs_list = []

            for i in range(n):
                td = task_descriptions[i]
                traj = trajectories[i]
                succ = successes[i]
                retrieved_ids = retrieved_memory_ids_list[i]
                meta = dict(metadatas[i] or {})

                # 记录本次检索到的记忆，以便成功样本也能追溯引用链路
                if retrieved_ids:
                    meta["related_memory_ids"] = [
                        str(rid) for rid in retrieved_ids if rid
                    ]

                # Attach RL-style meta defaults.
                #
                # IMPORTANT: do NOT blindly override upstream metadata (runner may
                # provide q_value based on success/failure). Only fill missing
                # fields, and when q_value is missing/invalid, initialize from
                # q_init_pos/q_init_neg according to the success flag.
                meta.setdefault("success", bool(succ))

                rl_cfg = getattr(self, "rl_config", None)
                try:
                    q_init_pos = float(getattr(rl_cfg, "q_init_pos", 0.0))
                except Exception:
                    q_init_pos = 0.0
                try:
                    q_init_neg = float(getattr(rl_cfg, "q_init_neg", 0.0))
                except Exception:
                    q_init_neg = 0.0

                default_q = q_init_pos if bool(succ) else q_init_neg

                # Adaptive Q init: use mean Q of retrieved neighbors (overrides upstream default)
                use_adaptive = getattr(rl_cfg, "q_init_adaptive", False)
                adaptive_q = None
                if use_adaptive and retrieved_ids:
                    neighbor_qs = []
                    for rid in retrieved_ids:
                        item = self._store.get(rid)
                        if item is not None:
                            meta_d = _meta_to_dict(item.get("metadata"))
                            try:
                                neighbor_qs.append(float(meta_d["q_value"]))
                            except (KeyError, TypeError, ValueError):
                                pass
                    if neighbor_qs:
                        adaptive_q = sum(neighbor_qs) / len(neighbor_qs)

                if adaptive_q is not None:
                    # Adaptive overrides any upstream q_value
                    meta["q_value"] = adaptive_q
                elif "q_value" not in meta or meta.get("q_value") is None:
                    meta["q_value"] = default_q
                else:
                    # If provided but not castable, fall back to the default.
                    try:
                        meta["q_value"] = float(meta["q_value"])
                    except Exception:
                        meta["q_value"] = default_q

                meta.setdefault("q_visits", 0)
                meta.setdefault("retrieval_count", 0)
                meta.setdefault("q_updated_at", datetime.now().isoformat())
                meta.setdefault("last_used_at", datetime.now().isoformat())
                meta.setdefault("reward_ma", 0.0)

                # append to parallel lists
                td_list.append(td[:4096])  # Truncate to avoid excessive length)
                traj_list.append(traj)
                succ_list.append(succ)
                retrieved_ids_payload.append(retrieved_ids)
                metadata_list.append(meta)
                imgs_list.append(images_list[i])

            results = self.update_memories(
                task_descriptions=td_list,
                trajectories=traj_list,
                successes=succ_list,
                retrieved_ids_list=retrieved_ids_payload,
                metadatas=metadata_list,
                images_list=imgs_list,
            )

            for i, task_description in enumerate(task_descriptions):
                if i < len(results):
                    recorded_task, mem_id = results[i]
                    if recorded_task != task_description:
                        logger.warning(
                            f"Task description mismatch at index {i}: expected '{task_description}', got '{recorded_task}'"
                        )
                    mem_id = mem_id
                else:
                    logger.warning(f"No result found for task {task_description}")
                    mem_id = None

                retrieved_qs = retrieved_memory_queries[i]
                matched_query = None
                best_score = -1.0
                if retrieved_qs:
                    for query, score in retrieved_qs:
                        if score >= similarity_threshold and score > best_score:
                            matched_query, best_score = query, score

                index_query = matched_query or task_description
                if mem_id:
                    self.index_memory_for_query(index_query, mem_id)

                if not matched_query:

                    if getattr(self, "embedding_provider", None):
                        embed = getattr(self.embedding_provider, "embed", None)
                        if callable(embed):
                            try:
                                vec = embed([task_description])[0]
                                self.query_embeddings[task_description] = vec
                                logger.info(
                                    f"Cached embedding for new query: {task_description[:40]}..."
                                )
                            except Exception:
                                logger.info(
                                    f"Failed to embed query '{task_description}'",
                                    exc_info=True,
                                )

            return results

        except Exception as e:
            import traceback

            print(f"[add_memories] Error: {e}\n{traceback.format_exc()}")
            return {}

    def save_checkpoint_snapshot(self, target_ck_dir: str, ckpt_id: str) -> dict:
        """Save a snapshot of the current MemoryStore to the checkpoint directory.

        Directory structure:
            <ck_dir>/snapshot/<ckpt_id>/
                - vectors.npy + payloads.json   (MemoryStore native format)
                - snapshot_meta.json
                - local_cache/                   (dict_memory, query_embeddings, skill_store)

        Returns:
            Metadata dict with checkpoint info.
        """
        import json
        import os

        os.makedirs(target_ck_dir, exist_ok=True)
        snapshot_root = os.path.join(target_ck_dir, f"snapshot/{ckpt_id}")
        os.makedirs(snapshot_root, exist_ok=True)

        # Save memory store
        self._store.save(snapshot_root)

        # Count and metadata
        total_count = len(self._store)
        meta = {
            "user_id": self.user_id,
            "checkpoint_id": ckpt_id,
            "visible_memories": total_count,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        with open(os.path.join(snapshot_root, "snapshot_meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
        try:
            self._persist_local_caches(snapshot_root)
        except Exception:
            logger.warning("Failed to persist local caches during snapshot save", exc_info=True)
        return meta

    def load_checkpoint_snapshot(
        self, snapshot_root: str, *, mem_cube_id: str | None = None
    ) -> int:
        """Load a snapshot from the checkpoint directory into the current MemoryStore.

        - If snapshot_root doesn't contain a specific epoch number, auto-finds the latest.
        - Tries MemoryStore.load() (handles both native and legacy formats).
        - Rebuilds local memory index from loaded data.

        Returns:
            int: The checkpoint_id (epoch number) from the loaded snapshot.
        """
        import json
        import os

        # If snapshot_root is not a specific epoch directory, auto-find the latest
        if os.path.isdir(snapshot_root) and not os.path.isfile(
            os.path.join(snapshot_root, "snapshot_meta.json")
        ):
            try:
                epoch_dirs = []
                for item in os.listdir(snapshot_root):
                    item_path = os.path.join(snapshot_root, item)
                    if os.path.isdir(item_path) and item.isdigit():
                        epoch_dirs.append(int(item))

                if epoch_dirs:
                    max_epoch = max(epoch_dirs)
                    snapshot_root = os.path.join(snapshot_root, str(max_epoch))
                    logger.info(
                        f"Auto-selected latest checkpoint: epoch {max_epoch} from {snapshot_root}"
                    )
            except Exception as e:
                logger.warning(f"Failed to auto-detect epoch directory: {e}")

        # Read snapshot metadata for checkpoint_id
        meta_path = os.path.join(snapshot_root, "snapshot_meta.json")
        checkpoint_id = 0
        if os.path.isfile(meta_path):
            try:
                with open(meta_path, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                checkpoint_id = int(meta.get("checkpoint_id", 0))
            except Exception:
                pass

        # Load store from snapshot
        try:
            self._store = MemoryStore.load(snapshot_root)
        except FileNotFoundError:
            raise ValueError(f"No loadable snapshot data found in {snapshot_root}")

        # Try restoring local caches from snapshot
        cache_dir = os.path.join(snapshot_root, "local_cache")
        restored_cache = False
        if os.path.isdir(cache_dir):
            try:
                restored_cache = self._restore_local_caches(cache_dir)
            except Exception:
                logger.warning(
                    "Failed to restore local caches from %s", cache_dir, exc_info=True
                )

        if not restored_cache or not getattr(self, "dict_memory", None):
            # Rebuild from store data
            all_items = self._store.get_all()
            text_epochs = [{"memories": all_items}]
            logger.info("Rebuilding local memory")
            rebuilt = self._rebuild_local_memory_index(text_epochs)
            logger.info("Local memory index rebuilt with %s entries", rebuilt)
        else:
            logger.info(
                "Local caches restored from snapshot cache directory %s", cache_dir
            )

        logger.info(f"Checkpoint loaded from epoch {checkpoint_id}")
        return checkpoint_id

    def _rebuild_local_memory_index(
        self,
        text_epochs: List[Dict[str, Any]],
        *,
        cutoff_before: datetime | None = None,
    ) -> int:
        """Reconstruct dict_memory from store data."""
        if not hasattr(self, "dict_memory") or not isinstance(self.dict_memory, dict):
            self.dict_memory = {}
        else:
            self.dict_memory.clear()

        if not hasattr(self, "query_embeddings") or not isinstance(
            self.query_embeddings, dict
        ):
            self.query_embeddings = {}
        else:
            self.query_embeddings.clear()

        added = 0
        for sec in text_epochs or []:
            mems = sec.get("memories", [])
            if not isinstance(mems, list):
                continue
            for mem in mems:
                # Support both plain dicts and objects with attributes
                if isinstance(mem, dict):
                    mem_id = mem.get("id")
                    query = mem.get("memory")
                    md = mem.get("metadata")
                else:
                    mem_id = getattr(mem, "id", None)
                    query = getattr(mem, "memory", None)
                    md = getattr(mem, "metadata", None)
                if not mem_id or not query:
                    continue

                md_dict = _meta_to_dict(md)

                # Trajectory-Q memories store Q_TEXT as payload.memory. Their
                # retrieval key is the original task query kept in metadata.
                # Prefer it when rebuilding without a persisted local cache so
                # histories from one task cannot reappear as separate query keys.
                source_query = md_dict.get("vpi_source_query")
                if source_query:
                    query = str(source_query)

                # Skip legacy skill items -- skills are now stored in SkillStore
                if md_dict.get("is_skill"):
                    continue

                mem_time_value = md_dict.get("memory_time")
                mem_dt = _parse_datetime(mem_time_value)
                if cutoff_before:
                    if mem_dt is None:
                        # If we cannot determine the timestamp, skip to keep filtering explicit.
                        continue
                    if mem_dt >= cutoff_before:
                        continue

                self.index_memory_for_query(query, mem_id)
                added += 1

        query_embeddings = getattr(self, "query_embeddings", {})
        queries = list(self.dict_memory.keys())
        missing_queries = [q for q in queries if q not in query_embeddings]
        embed = getattr(self.embedding_provider, "embed", None)
        if missing_queries and callable(embed):
            batch_size = getattr(self, "embedding_batch_size", 256)
            for start in tqdm(
                range(0, len(missing_queries), batch_size),
                desc="Rebuilding query embeddings",
            ):
                batch_queries = missing_queries[start : start + batch_size]
                batch_vecs = get_embedding_with_retry(embed, batch_queries)
                for q, v in zip(batch_queries, batch_vecs):
                    query_embeddings[q] = v
            self.query_embeddings.update(query_embeddings)

        return added

    def _persist_local_caches(self, snapshot_root: str) -> None:
        """Persist local cache dictionaries alongside the store snapshot."""
        import json
        import os

        cache_dir = os.path.join(snapshot_root, "local_cache")
        os.makedirs(cache_dir, exist_ok=True)

        def _write_json(path: str, payload: dict) -> None:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False)

        dict_mem = getattr(self, "dict_memory", {}) or {}
        dict_payload: Dict[str, List[str]] = {}
        if isinstance(dict_mem, dict):
            for query, mem_ids in dict_mem.items():
                if not isinstance(mem_ids, list):
                    continue
                cleaned_ids = [str(mid) for mid in mem_ids if mid]
                if cleaned_ids:
                    dict_payload[str(query)] = cleaned_ids
        _write_json(os.path.join(cache_dir, "dict_memory.json"), dict_payload)

        query_embeddings = getattr(self, "query_embeddings", {}) or {}
        emb_payload: Dict[str, List[float]] = {}
        if isinstance(query_embeddings, dict):
            for query, vec in query_embeddings.items():
                if vec is None:
                    continue
                if hasattr(vec, "tolist"):
                    vec = vec.tolist()
                try:
                    emb_payload[str(query)] = [float(x) for x in vec]
                except Exception:
                    continue
        _write_json(os.path.join(cache_dir, "query_embeddings.json"), emb_payload)

        # Persist skill store (separate from MemoryStore)
        if self._skill_store:
            skill_store_path = os.path.join(cache_dir, "skill_store.json")
            try:
                self._skill_store.save_to_json(skill_store_path)
            except Exception:
                logger.warning("Failed to persist skill store", exc_info=True)

        # Persist mem2skill co-retrieval counters (frozenset keys → sorted list pairs)
        co_count = getattr(self, "_co_retrieval_count", {}) or {}
        co_success = getattr(self, "_co_retrieval_success", {}) or {}
        co_count_payload = [[sorted(pair), cnt] for pair, cnt in co_count.items()]
        co_success_payload = [[sorted(pair), cnt] for pair, cnt in co_success.items()]
        _write_json(os.path.join(cache_dir, "co_retrieval_count.json"), {"data": co_count_payload})
        _write_json(os.path.join(cache_dir, "co_retrieval_success.json"), {"data": co_success_payload})

        # Persist per-skill hit counters
        per_skill_hits = getattr(self, "_per_skill_hits", {}) or {}
        per_skill_succ = getattr(self, "_per_skill_successes", {}) or {}
        _write_json(os.path.join(cache_dir, "per_skill_hits.json"), dict(per_skill_hits))
        _write_json(os.path.join(cache_dir, "per_skill_successes.json"), dict(per_skill_succ))

        logger.info(
            "Persisted local caches to %s (dict=%d, embeddings=%d, skills=%d, "
            "co_retrieval_pairs=%d, per_skill=%d)",
            cache_dir,
            len(dict_payload),
            len(emb_payload),
            len(self._skill_store) if self._skill_store else 0,
            len(co_count_payload),
            len(per_skill_hits),
        )

    def _restore_local_caches(self, cache_dir: str) -> bool:
        """Restore dict_memory/query_embeddings/skill_store if cache files exist."""
        import json
        import os

        restored_any = False
        dict_path = os.path.join(cache_dir, "dict_memory.json")
        if os.path.isfile(dict_path):
            try:
                with open(dict_path, "r", encoding="utf-8") as f:
                    raw = json.load(f)
                if isinstance(raw, dict):
                    self.dict_memory = {
                        str(k): [str(x) for x in (v or []) if x] for k, v in raw.items()
                    }
                    if self.latest_memory_per_query:
                        self.dict_memory = {
                            query: [memory_ids[-1]]
                            for query, memory_ids in self.dict_memory.items()
                            if memory_ids
                        }
                    restored_any = True
            except Exception:
                logger.warning(
                    "Failed to restore dict_memory cache from %s",
                    dict_path,
                    exc_info=True,
                )

        emb_path = os.path.join(cache_dir, "query_embeddings.json")
        if os.path.isfile(emb_path):
            try:
                with open(emb_path, "r", encoding="utf-8") as f:
                    raw = json.load(f)
                if isinstance(raw, dict):
                    self.query_embeddings = {}
                    for k, vec in raw.items():
                        if isinstance(vec, list):
                            try:
                                self.query_embeddings[str(k)] = [float(x) for x in vec]
                            except Exception:
                                continue
                    restored_any = True
            except Exception:
                logger.warning(
                    "Failed to restore query embeddings cache from %s",
                    emb_path,
                    exc_info=True,
                )

        # Restore skill store
        skill_store_path = os.path.join(cache_dir, "skill_store.json")
        if os.path.isfile(skill_store_path):
            try:
                self._skill_store = SkillStore()
                count = self._skill_store.load_from_json(skill_store_path)
                if count > 0:
                    restored_any = True
            except Exception:
                logger.warning(
                    "Failed to restore skill store from %s", skill_store_path, exc_info=True
                )

        # Restore mem2skill co-retrieval counters
        for fname, attr in [
            ("co_retrieval_count.json", "_co_retrieval_count"),
            ("co_retrieval_success.json", "_co_retrieval_success"),
        ]:
            fpath = os.path.join(cache_dir, fname)
            if os.path.isfile(fpath):
                try:
                    with open(fpath, "r", encoding="utf-8") as f:
                        raw = json.load(f)
                    restored: dict = {}
                    for pair_ids, cnt in raw.get("data", []):
                        try:
                            restored[frozenset(str(x) for x in pair_ids)] = int(cnt)
                        except Exception:
                            continue
                    setattr(self, attr, restored)
                    restored_any = True
                    logger.info("Restored %s (%d pairs) from %s", attr, len(restored), fpath)
                except Exception:
                    logger.warning("Failed to restore %s from %s", attr, fpath, exc_info=True)

        # Restore per-skill hit counters
        for fname, attr in [
            ("per_skill_hits.json", "_per_skill_hits"),
            ("per_skill_successes.json", "_per_skill_successes"),
        ]:
            fpath = os.path.join(cache_dir, fname)
            if os.path.isfile(fpath):
                try:
                    with open(fpath, "r", encoding="utf-8") as f:
                        raw = json.load(f)
                    if isinstance(raw, dict):
                        setattr(self, attr, {str(k): int(v) for k, v in raw.items()})
                        restored_any = True
                        logger.info("Restored %s (%d entries) from %s", attr, len(raw), fpath)
                except Exception:
                    logger.warning("Failed to restore %s from %s", attr, fpath, exc_info=True)

        return restored_any
