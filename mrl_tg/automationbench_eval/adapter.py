"""Dataset, client, and trajectory adapters for AutomationBench."""

from __future__ import annotations

import asyncio
import json
import logging
import random
import re
import time
from collections import Counter, deque
from pathlib import Path
from typing import Any, Iterable, Mapping

import openai
from automationbench.clients import (
    RetryingOpenAIChatCompletionsClient,
    _record_model_call,
)
from automationbench.domains import get_domain_dataset
from datasets import Dataset, concatenate_datasets
from verifiers.types import ClientConfig

from mrl_tg.run.selfrag_utils import (
    is_selfrag_sampling_algorithm,
    plan_self_rag_retrieval,
    rerank_self_rag_memories,
)

logger = logging.getLogger(__name__)

MEMORY_REFERENCE_POLICY = (
    "Reference memories may come from different tasks and may be not guaranteed "
    "solutions. Do not copy their actions or answers directly. Your goal is to "
    "solve the current task completely. Use each Q_TEXT, historical evaluator "
    "feedback, and trajectory that is present as reflection evidence: reuse useful "
    "decisions, avoid observed mistakes, and adapt the approach to the current "
    "task. If no memory provides a clearly sufficient path, take targeted exploratory "
    "actions to resolve the remaining uncertainty before making consequential changes."
)


def retry_delay(attempt: int, max_delay: float) -> float:
    """Return bounded exponential backoff with jitter to avoid retry storms."""
    base = min(max_delay, float(2**attempt))
    return random.uniform(base * 0.75, base) if base else 0.0


class AsyncRequestRateLimiter:
    """Sliding-window limiter shared by every actor worker in this process."""

    def __init__(self, requests_per_minute: int) -> None:
        self.limit = max(1, int(requests_per_minute))
        self._starts: deque[float] = deque()
        self._lock = asyncio.Lock()

    async def acquire(self) -> None:
        while True:
            async with self._lock:
                now = time.monotonic()
                cutoff = now - 60.0
                while self._starts and self._starts[0] <= cutoff:
                    self._starts.popleft()
                if len(self._starts) < self.limit:
                    self._starts.append(now)
                    return
                delay = max(0.001, self._starts[0] + 60.0 - now)
            await asyncio.sleep(delay)


def _is_empty_native_response(response: Any) -> bool:
    choices = getattr(response, "choices", None)
    if not choices:
        return False
    message = choices[0].message
    return not (
        getattr(message, "content", None)
        or getattr(message, "tool_calls", None)
        or getattr(message, "reasoning_content", None)
    )


def _is_non_retryable_client_error(error: Exception) -> bool:
    if isinstance(
        error,
        (
            openai.AuthenticationError,
            openai.BadRequestError,
            openai.ConflictError,
            openai.NotFoundError,
            openai.PermissionDeniedError,
            openai.UnprocessableEntityError,
        ),
    ):
        return True
    if isinstance(error, openai.APIStatusError):
        return error.status_code < 500 and error.status_code != 429
    text = str(error).lower()
    return "safety classifier" in text or "content policy" in text


def _plain_message(message: Any) -> dict[str, Any]:
    if hasattr(message, "model_dump"):
        return message.model_dump(exclude_none=True)
    if isinstance(message, dict):
        return dict(message)
    return {"role": "unknown", "content": str(message)}


def _message_text(message: Any) -> str:
    content = _plain_message(message).get("content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        chunks: list[str] = []
        for item in content:
            if isinstance(item, dict):
                text = item.get("text") or item.get("content")
                if text:
                    chunks.append(str(text))
            elif hasattr(item, "text"):
                chunks.append(str(item.text))
        return "\n".join(chunks)
    return str(content)


def build_task_description(state_or_row: dict[str, Any]) -> str:
    """Build a retrieval query without verifier assertions or target state."""
    prompt = state_or_row.get("prompt") or []
    user_text = [
        _message_text(message)
        for message in prompt
        if _plain_message(message).get("role") == "user"
    ]
    info = state_or_row.get("info") or {}
    if isinstance(info, str):
        import json

        info = json.loads(info)
    initial_state = info.get("initial_state") or {}
    services = sorted(key for key in initial_state if key != "meta")
    task_name = str(info.get("task_name") or state_or_row.get("example_id") or "")
    parts = [f"Task: {' '.join(user_text).strip()}"]
    if task_name:
        parts.append(f"Domain task: {task_name.split('.', 1)[0]}")
    if services:
        parts.append("Available business services: " + ", ".join(services))
    return "\n".join(parts)


def _balanced_cap(parts: list[Dataset], cap: int) -> Dataset:
    total = sum(len(part) for part in parts)
    if total == 0:
        return concatenate_datasets(parts)
    target = total if cap <= 0 else min(cap, total)
    rows: list[dict[str, Any]] = []
    cursor = 0
    while len(rows) < target:
        advanced = False
        for part in parts:
            if cursor < len(part) and len(rows) < target:
                rows.append(part[cursor])
                advanced = True
        if not advanced:
            break
        cursor += 1
    return Dataset.from_list(rows)


def _selected_split_audit(
    train: Dataset,
    heldout: Dataset,
) -> dict[str, Any]:
    def task_name(row: Mapping[str, Any]) -> str:
        info = row.get("info") or {}
        if isinstance(info, str):
            info = json.loads(info)
        return str(info.get("task_name") or row.get("example_id") or "unknown")

    train_ids = [task_name(row) for row in train]
    eval_ids = [task_name(row) for row in heldout]
    return {
        "selected_train_task_ids": train_ids,
        "selected_eval_task_ids": eval_ids,
        "selected_train_domain_counts": dict(sorted(Counter(
            task_id.split(".", 1)[0] for task_id in train_ids
        ).items())),
        "selected_eval_domain_counts": dict(sorted(Counter(
            task_id.split(".", 1)[0] for task_id in eval_ids
        ).items())),
    }


def split_public_datasets(
    domains: Iterable[str],
    train_ratio: float,
    seed: int,
    max_train_tasks: int = 0,
    max_eval_tasks: int = 0,
) -> tuple[Dataset, Dataset, dict[str, Any]]:
    """Create a deterministic per-domain stratified split."""
    train_parts: list[Dataset] = []
    eval_parts: list[Dataset] = []
    manifest: dict[str, Any] = {"seed": seed, "train_ratio": train_ratio, "domains": {}}
    for domain_index, domain in enumerate(domains):
        dataset = get_domain_dataset(domain)
        indices = list(range(len(dataset)))
        random.Random(seed + domain_index).shuffle(indices)
        cut = int(len(indices) * train_ratio)
        train_indices, eval_indices = indices[:cut], indices[cut:]
        train_part = dataset.select(train_indices)
        eval_part = dataset.select(eval_indices)
        train_parts.append(train_part)
        eval_parts.append(eval_part)
        manifest["domains"][domain] = {
            "train_indices": train_indices,
            "eval_indices": eval_indices,
        }
    train = _balanced_cap(train_parts, max_train_tasks)
    heldout = _balanced_cap(eval_parts, max_eval_tasks)
    manifest["selected_train"] = len(train)
    manifest["selected_eval"] = len(heldout)
    manifest.update(_selected_split_audit(train, heldout))
    return train, heldout, manifest


def load_public_split_manifest(
    domains: Iterable[str],
    manifest_path: str | Path,
    max_train_tasks: int = 0,
    max_eval_tasks: int = 0,
) -> tuple[Dataset, Dataset, dict[str, Any]]:
    """Load and strictly validate a fixed per-domain split manifest."""
    path = Path(manifest_path)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    domain_manifest = manifest.get("domains") or {}
    train_parts: list[Dataset] = []
    eval_parts: list[Dataset] = []
    requested_domains = list(domains)
    if set(domain_manifest) != set(requested_domains):
        raise ValueError(
            "Split manifest domains do not match config: "
            f"manifest={sorted(domain_manifest)}, config={sorted(requested_domains)}"
        )
    for domain in requested_domains:
        dataset = get_domain_dataset(domain)
        split = domain_manifest[domain]
        train_indices = [int(value) for value in split.get("train_indices", [])]
        eval_indices = [int(value) for value in split.get("eval_indices", [])]
        combined = train_indices + eval_indices
        expected = list(range(len(dataset)))
        if len(combined) != len(set(combined)) or sorted(combined) != expected:
            raise ValueError(
                f"Split manifest for {domain!r} must cover each dataset index exactly once"
            )
        train_parts.append(dataset.select(train_indices))
        eval_parts.append(dataset.select(eval_indices))
    train = _balanced_cap(train_parts, max_train_tasks)
    heldout = _balanced_cap(eval_parts, max_eval_tasks)
    manifest["selected_train"] = len(train)
    manifest["selected_eval"] = len(heldout)
    manifest.update(_selected_split_audit(train, heldout))
    manifest["loaded_from"] = str(path.resolve())
    return train, heldout, manifest


def _selected_memories(result: Any) -> list[dict[str, Any]]:
    if isinstance(result, tuple):
        result = result[0]
    if not isinstance(result, dict):
        return []
    selected = result.get("selected") or []
    return [item for item in selected if isinstance(item, dict)]


def _retrieval_records(
    memories: Iterable[dict[str, Any]], *, include_value_scores: bool = True
) -> list[dict[str, Any]]:
    """Keep compact retrieval-time scores for post-outcome quality analysis."""
    records: list[dict[str, Any]] = []
    for item in memories:
        memory_id = item.get("memory_id") or item.get("id")
        if not memory_id:
            continue
        metadata = item.get("metadata") or {}
        if hasattr(metadata, "model_dump"):
            metadata = metadata.model_dump()
        if not isinstance(metadata, dict):
            metadata = {}
        record = {
                "memory_id": str(memory_id),
                "similarity": item.get("similarity"),
                "combined_score": item.get("score"),
                "source_epoch": metadata.get("epoch"),
                "source_task_id": metadata.get("task_id"),
            }
        if include_value_scores:
            record.update({
                "q_estimate": item.get("q_estimate", metadata.get("q_value")),
                "q_normalized": item.get("q_z"),
                "source_success": metadata.get("success"),
            })
        records.append(record)
    return records


def deduplicate_memories_by_task_id(
    memories: Iterable[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Keep the first dense-ranked candidate for each historical task."""
    selected: list[dict[str, Any]] = []
    seen: set[str] = set()
    for memory in memories:
        metadata = memory.get("metadata") or {}
        task_id = str(metadata.get("task_id") or "").strip()
        memory_id = str(memory.get("memory_id") or memory.get("id") or "")
        key = task_id or f"memory:{memory_id}"
        if key in seen:
            continue
        seen.add(key)
        selected.append(memory)
    return selected


def format_memory_context(
    memories: list[dict[str, Any]],
    strip_trajectory: bool,
    *,
    include_textgrad_trajectory: bool = True,
    include_partial_credit: bool = True,
    include_benchmark_assertions: bool = False,
) -> str:
    if not memories:
        return ""
    lines = ["[Reference Memories]"]
    for index, memory in enumerate(memories, 1):
        metadata = memory.get("metadata") or {}
        source_algorithm = str(metadata.get("source_algorithm") or "")
        is_vpi_q_text = source_algorithm in {
            "vpi_trajectory_q_text",
            "memrl_textgrad_rerank",
        }
        success = bool(metadata.get("success"))
        content = str(memory.get("content") or metadata.get("full_content") or "")
        if is_vpi_q_text:
            q_text = str(
                metadata.get("textual_guidance")
                or metadata.get("textual_value")
                or metadata.get("critic_value")
                or metadata.get("full_content")
                or memory.get("memory")
                or ""
            ).strip()
            historical_response = str(
                metadata.get("vpi_source_trajectory")
                or metadata.get("vpi_actor_response")
                or ""
            ).strip()
            q_block = (
                q_text
                if q_text.lstrip().upper().startswith("Q_TEXT:")
                else f"Q_TEXT:\n{q_text}"
            )
            diagnostics = dict(metadata.get("reflection_diagnostics") or {})
            feedback: dict[str, Any] = {}
            if include_partial_credit:
                exact_success = diagnostics.get(
                    "exact_success",
                    metadata.get(
                        "actor_memory_exact_success",
                        metadata.get("success"),
                    ),
                )
                if exact_success is not None:
                    feedback["exact_success"] = bool(exact_success)
                feedback["partial_credit"] = float(
                    diagnostics.get(
                        "partial_credit",
                        metadata.get(
                            "actor_memory_partial_credit",
                            metadata.get("partial_credit_diagnostic", 0.0),
                        ),
                    )
                    or 0.0
                )
            if include_benchmark_assertions:
                feedback["benchmark_assertions"] = list(
                    diagnostics.get("benchmark_assertions") or []
                )
            block = (
                f"[TEXTUAL MEMORY {index}]\n"
                f"{q_block}"
            )
            if feedback:
                block += (
                    "\n\nHISTORICAL EVALUATOR FEEDBACK:\n"
                    f"{json.dumps(feedback, ensure_ascii=False, indent=2)}"
                )
            if include_textgrad_trajectory and historical_response:
                block += f"\n\nHISTORICAL RESPONSE:\n{historical_response}"
            lines.append(block)
            continue
        if source_algorithm in {"memrl", "memrl_q_guide"}:
            diagnostics = dict(metadata.get("reflection_diagnostics") or {})
            feedback: dict[str, Any] = {}
            if include_partial_credit:
                exact_success = diagnostics.get(
                    "exact_success",
                    metadata.get(
                        "actor_memory_exact_success",
                        metadata.get("success"),
                    ),
                )
                if exact_success is not None:
                    feedback["exact_success"] = bool(exact_success)
                feedback["partial_credit"] = float(
                    diagnostics.get(
                        "partial_credit",
                        metadata.get("partial_credit_diagnostic", 0.0),
                    )
                    or 0.0
                )
            if include_benchmark_assertions:
                feedback["benchmark_assertions"] = list(
                    diagnostics.get("benchmark_assertions") or []
                )
            block = f"[MEMRL MEMORY {index}]\n{content}"
            if feedback:
                block += (
                    "\n\nHISTORICAL EVALUATOR FEEDBACK:\n"
                    f"{json.dumps(feedback, ensure_ascii=False, indent=2)}"
                )
            lines.append(block)
            continue
        if strip_trajectory:
            marker = content.find("TRAJECTORY:")
            if marker >= 0:
                content = content[:marker].rstrip()
        if not content:
            content = str(memory.get("memory") or "")
        label = (
            "TEXTUAL GUIDANCE"
            if is_vpi_q_text
            else ("SUCCESS" if success else "FAILURE")
        )
        lines.append(f"[{label} {index}]\n{content}")
    return "\n\n".join(lines)


def compose_prompt_with_memory(prompt: Iterable[Any], context: str) -> list[Any]:
    """Use one system policy and a separate LCB-style memory reference message."""
    messages = list(prompt)
    if not context:
        return messages

    system_index = next(
        (
            index
            for index, message in enumerate(messages)
            if _plain_message(message).get("role") == "system"
        ),
        None,
    )
    if system_index is None:
        messages.insert(0, {"role": "system", "content": MEMORY_REFERENCE_POLICY})
        insert_at = 1
    else:
        system_message = _plain_message(messages[system_index])
        original_content = str(system_message.get("content") or "").rstrip()
        system_message["content"] = (
            f"{original_content}\n\n{MEMORY_REFERENCE_POLICY}"
            if original_content
            else MEMORY_REFERENCE_POLICY
        )
        messages[system_index] = system_message
        insert_at = system_index + 1

    messages.insert(insert_at, {"role": "user", "content": context})
    return messages


class MemQRetryingOpenAIChatClient(RetryingOpenAIChatCompletionsClient):
    """AutomationBench chat client with per-task MemQ retrieval and prompt injection."""

    def __init__(
        self,
        config: ClientConfig,
        *,
        memory_service: Any,
        retrieve_k: int,
        sim_threshold: float,
        strip_success_trajectory: bool,
        call_max_attempts: int,
        call_retry_max_delay: float,
        actor_requests_per_minute: int,
        algorithm: str = "memq",
        self_rag_llm_provider: Any = None,
        self_rag_threshold: float = 0.5,
        self_rag_planner_max_tokens: int = 4096,
        self_rag_reranker_max_tokens: int = 8192,
        self_rag_max_retries: int = 1,
        vpi_controller: Any = None,
        textual_rerank_candidate_k: int = 8,
        textual_rerank_k: int = 3,
        textual_task_dedup: bool = True,
        memrl_q_guide_enabled: bool = False,
        memrl_q_guide_candidate_k: int = 8,
        memrl_q_guide_topk: int = 3,
        memrl_q_guide_task_dedup: bool = True,
        textgrad_actor_include_trajectory: bool = True,
        actor_include_partial_credit: bool = True,
        actor_include_benchmark_assertions: bool = False,
    ) -> None:
        super().__init__(config)
        self.memory_service = memory_service
        self.retrieve_k = retrieve_k
        self.sim_threshold = sim_threshold
        self.strip_success_trajectory = strip_success_trajectory
        self.call_max_attempts = call_max_attempts
        self.call_retry_max_delay = call_retry_max_delay
        self.rate_limiter = AsyncRequestRateLimiter(actor_requests_per_minute)
        self.algorithm = str(algorithm or "").lower()
        self.self_rag_llm_provider = self_rag_llm_provider
        self.self_rag_threshold = float(self_rag_threshold)
        self.self_rag_planner_max_tokens = int(self_rag_planner_max_tokens)
        self.self_rag_reranker_max_tokens = int(self_rag_reranker_max_tokens)
        self.self_rag_max_retries = int(self_rag_max_retries)
        self.vpi_controller = vpi_controller
        self.textual_rerank_candidate_k = int(textual_rerank_candidate_k)
        self.textual_rerank_k = int(textual_rerank_k)
        self.textual_task_dedup = bool(textual_task_dedup)
        self.memrl_q_guide_enabled = bool(memrl_q_guide_enabled)
        self.memrl_q_guide_candidate_k = int(memrl_q_guide_candidate_k)
        self.memrl_q_guide_topk = int(memrl_q_guide_topk)
        self.memrl_q_guide_task_dedup = bool(memrl_q_guide_task_dedup)
        self.textgrad_actor_include_trajectory = bool(
            textgrad_actor_include_trajectory
        )
        self.actor_include_partial_credit = bool(actor_include_partial_credit)
        self.actor_include_benchmark_assertions = bool(
            actor_include_benchmark_assertions
        )
        self._api_counts: Counter[str] = Counter()

    def api_metrics_snapshot(self) -> dict[str, int]:
        return {str(key): int(value) for key, value in self._api_counts.items()}

    def _ensure_retrieval(self, state: dict[str, Any]) -> None:
        if state.get("_memq_retrieval_done"):
            return
        query = build_task_description(state)
        memories: list[dict[str, Any]] = []
        retrieval_query = query
        retrieval_k = self.retrieve_k
        selfrag_mode = is_selfrag_sampling_algorithm(self.algorithm)
        textual_q_rerank_mode = self.algorithm in {
            "vpi",
            "memrl_textgrad_rerank",
        }
        diagnostics: dict[str, Any] = {
            "use_retrieval": None,
            "retrieval_score": None,
            "rationale": None,
            "plan_fallback": None,
            "plan_attempts": None,
            "retrieved_before_rerank": None,
            "selected_after_rerank": None,
            "rerank": [],
        }
        if selfrag_mode:
            if self.self_rag_llm_provider is None:
                raise ValueError("Self-RAG requires a controller LLM provider")
            plan = plan_self_rag_retrieval(
                llm_provider=self.self_rag_llm_provider,
                task_description=query,
                default_k=max(1, retrieval_k),
                threshold=self.self_rag_threshold,
                sample_index=state.get("example_id"),
                logger_obj=logger,
                max_tokens=self.self_rag_planner_max_tokens,
                max_retries=self.self_rag_max_retries,
            )
            diagnostics.update(
                {
                    "use_retrieval": bool(plan.use_retrieval),
                    "retrieval_score": float(plan.retrieval_score),
                    "rationale": plan.rationale,
                    "plan_fallback": bool(getattr(plan, "fallback", False)),
                    "plan_attempts": int(getattr(plan, "attempts", 1)),
                }
            )
            retrieval_query = plan.query
            retrieval_k = plan.top_k if plan.use_retrieval else 0
        textual_rerank_diagnostics: dict[str, Any] | None = None
        if textual_q_rerank_mode and retrieval_k > 0:
            if self.vpi_controller is None:
                raise ValueError(
                    "AutomationBench TextGrad retrieval requires the shared VPI controller"
                )
            raw_candidates = self.vpi_controller.retrieve_textual_dense_candidates(
                query,
                region_id=None,
                k=self.textual_rerank_candidate_k,
                live_only=True,
            )
            candidates = (
                deduplicate_memories_by_task_id(raw_candidates)
                if self.textual_task_dedup
                else list(raw_candidates)
            )
            memories = self.vpi_controller.rerank_textual_memories(
                query,
                candidates,
                task_id=state.get("example_id"),
            )[: self.textual_rerank_k]
            textual_rerank_diagnostics = {
                "candidate_source": "textual_dense",
                "raw_candidates": len(raw_candidates),
                "after_task_dedup": len(candidates),
                "selected": len(memories),
                "selected_ids": [
                    str(item.get("memory_id") or item.get("id") or "")
                    for item in memories
                ],
            }
        elif (
            self.memory_service is not None
            and retrieval_k > 0
            and self.algorithm in {"memrl", "memrl_textgrad"}
            and self.memrl_q_guide_enabled
        ):
            result = self.memory_service.retrieve_query(
                task_description=retrieval_query,
                k=self.memrl_q_guide_candidate_k,
                threshold=self.sim_threshold,
            )
            ranked = _selected_memories(result)
            if self.memrl_q_guide_task_dedup:
                ranked = deduplicate_memories_by_task_id(ranked)
            memories = ranked[: self.memrl_q_guide_topk]
        elif self.memory_service is not None and retrieval_k > 0:
            result = self.memory_service.retrieve_query(
                task_description=retrieval_query,
                k=retrieval_k,
                threshold=self.sim_threshold,
            )
            memories = _selected_memories(result)
        if selfrag_mode:
            diagnostics["retrieved_before_rerank"] = len(memories)
            if memories:
                memories, rerank = rerank_self_rag_memories(
                    llm_provider=self.self_rag_llm_provider,
                    task_description=query,
                    retrieved_mems=memories,
                    top_k=retrieval_k,
                    sample_index=state.get("example_id"),
                    logger_obj=logger,
                    max_tokens=self.self_rag_reranker_max_tokens,
                    max_retries=self.self_rag_max_retries,
                )
                diagnostics["rerank"] = rerank
            diagnostics["selected_after_rerank"] = len(memories)
        state["_memq_retrieval_done"] = True
        state["_memq_task_description"] = query
        state["_memq_retrieved_ids"] = [
            str(item.get("memory_id") or item.get("id"))
            for item in memories
            if item.get("memory_id") or item.get("id")
        ]
        state["_memq_retrieval_records"] = _retrieval_records(
            memories,
            include_value_scores=not textual_q_rerank_mode,
        )
        state["_memq_context"] = format_memory_context(
            memories,
            self.strip_success_trajectory,
            include_textgrad_trajectory=bool(getattr(
                self, "textgrad_actor_include_trajectory", True
            )),
            include_partial_credit=bool(getattr(
                self, "actor_include_partial_credit", True
            )),
            include_benchmark_assertions=bool(getattr(
                self, "actor_include_benchmark_assertions", False
            )),
        )
        state["_self_rag"] = diagnostics if selfrag_mode else None
        state["_textual_q_rerank"] = textual_rerank_diagnostics

    async def get_native_response(self, prompt, *args, **kwargs):
        state = kwargs.get("state")
        if isinstance(state, dict):
            self._ensure_retrieval(state)
            context = state.get("_memq_context")
            if context:
                prompt = compose_prompt_with_memory(prompt, context)
        state = kwargs.get("state")
        for attempt in range(self.call_max_attempts):
            self._api_counts["attempted"] += 1
            try:
                await self.rate_limiter.acquire()
                started = time.monotonic()
                # Skip AutomationBench's fixed 40-attempt wrapper. The stock
                # client call is wrapped here so the experiment owns the cap.
                response = await super(
                    RetryingOpenAIChatCompletionsClient, self
                ).get_native_response(prompt, *args, **kwargs)
                _record_model_call(state, time.monotonic() - started, response)
                if not _is_empty_native_response(response):
                    self._api_counts["succeeded"] += 1
                    return response
                error: Exception = RuntimeError("empty model response")
                self._api_counts["empty_response"] += 1
            except Exception as caught:  # noqa: BLE001
                error = caught
                status = getattr(
                    getattr(error, "response", None), "status_code", None
                )
                if status is None:
                    match = re.search(r"\b(400|429|502|503)\b", str(error))
                    status = int(match.group(1)) if match else None
                if status is not None:
                    self._api_counts[f"http_{status}"] += 1
                else:
                    self._api_counts[type(error).__name__] += 1
                if _is_non_retryable_client_error(error):
                    raise
            if attempt + 1 >= self.call_max_attempts:
                self._api_counts["retry_exhausted"] += 1
                raise error
            self._api_counts["retries"] += 1
            delay = retry_delay(attempt, self.call_retry_max_delay)
            logger.warning(
                "Transient actor call failure; retry %d/%d in %.1fs: %s: %s",
                attempt + 1,
                self.call_max_attempts,
                delay,
                type(error).__name__,
                str(error)[:300],
            )
            await asyncio.sleep(delay)
        raise RuntimeError("unreachable")


def serialize_trajectory(output: dict[str, Any]) -> str:
    """Serialize public prompt/completion messages without verifier internals."""
    import json

    messages = list(output.get("prompt") or []) + list(output.get("completion") or [])
    rows = []
    for message in messages:
        plain = _plain_message(message)
        rows.append(
            {
                "role": plain.get("role"),
                "content": plain.get("content"),
                "tool_calls": plain.get("tool_calls"),
                "tool_call_id": plain.get("tool_call_id"),
                "reasoning_content": plain.get("reasoning_content"),
            }
        )
    return "\n".join(json.dumps(row, ensure_ascii=False) for row in rows)


def is_aborted_output(output: dict[str, Any], max_steps: int) -> bool:
    """Distinguish infrastructure aborts from legitimate benchmark failures."""
    debug = output.get("_debug") or {}
    errors = debug.get("errors") or []
    for error in errors:
        text = str(error).lower()
        if "safety_classifier" in text or "refusal" in text:
            continue
        if any(
            token in text
            for token in ("timeout", "connection", "rate", "server", "abort")
        ):
            return True
    messages = [_plain_message(m) for m in list(output.get("completion") or [])]
    assistant_steps = sum(
        1 for message in messages if message.get("role") == "assistant"
    )
    if not messages:
        return True
    if assistant_steps >= max_steps - 2:
        return False
    last = messages[-1]
    return bool(last.get("role") == "assistant" and last.get("tool_calls"))
