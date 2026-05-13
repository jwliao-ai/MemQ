"""Shared Self-RAG helpers for runner-level adaptive retrieval."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

_SELF_RAG_ALGORITHMS = {
    "selfrag",
    "self-rag",
    "self_rag",
}


@dataclass
class SelfRAGRetrievalPlan:
    """Self-RAG retrieval controller output."""

    use_retrieval: bool
    query: str
    top_k: int
    retrieval_score: float
    rationale: str


def is_selfrag_sampling_algorithm(algorithm: str) -> bool:
    """Return whether an algorithm name enables Self-RAG-style sampling."""
    return str(algorithm or "").strip().lower() in _SELF_RAG_ALGORITHMS


def _sample_label(sample_index: Any) -> str:
    if sample_index is None:
        return "unknown"
    return str(sample_index)


def _truncate_text(value: str, limit: int = 1200) -> str:
    text = str(value or "")
    if len(text) <= limit:
        return text
    return f"{text[:limit]} ...[truncated:{len(text) - limit} chars]"


def summarize_messages_for_log(
    messages: Sequence[Dict[str, Any]],
    *,
    max_items: int = 16,
    max_text_chars: int = 1200,
) -> str:
    """Summarize chat messages for logging without dumping huge payloads."""
    summarized: List[Dict[str, Any]] = []
    for msg in list(messages)[:max_items]:
        role = str(msg.get("role", "unknown") or "unknown")
        content = msg.get("content", "")
        if isinstance(content, str):
            content_summary: Any = _truncate_text(content, max_text_chars)
        elif isinstance(content, list):
            parts: List[Dict[str, Any]] = []
            for item in content[:max_items]:
                if not isinstance(item, dict):
                    parts.append({"type": "unknown", "value": _truncate_text(str(item), 160)})
                    continue
                item_type = str(item.get("type", "unknown"))
                if item_type == "text":
                    parts.append(
                        {
                            "type": "text",
                            "text": _truncate_text(str(item.get("text", "") or ""), max_text_chars),
                        }
                    )
                    continue
                if item_type == "image_url":
                    image_url = item.get("image_url")
                    if isinstance(image_url, dict):
                        url = str(image_url.get("url", "") or "")
                    else:
                        url = str(image_url or "")
                    if url.startswith("data:"):
                        url_summary = f"{url[:32]}...[len={len(url)}]"
                    else:
                        url_summary = _truncate_text(url, 180)
                    parts.append({"type": "image_url", "url": url_summary})
                    continue
                parts.append({"type": item_type, "value": _truncate_text(str(item), 180)})
            content_summary = parts
        else:
            content_summary = _truncate_text(str(content), 400)

        summarized.append({"role": role, "content": content_summary})

    return json.dumps(summarized, ensure_ascii=False)


def log_self_rag_prompt_messages(
    logger_obj: logging.Logger,
    sample_index: Any,
    phase: str,
    messages: Sequence[Dict[str, Any]],
) -> None:
    """Log Self-RAG prompt messages for debugging."""
    sid = _sample_label(sample_index)
    logger_obj.info(f"[Self-RAG Prompt][sample={sid}][phase={phase}] BEGIN")
    for idx, msg in enumerate(messages):
        role = str(msg.get("role", "unknown") or "unknown")
        content = msg.get("content", "")
        if isinstance(content, str):
            payload = content
        else:
            payload = summarize_messages_for_log([msg], max_items=8, max_text_chars=1000)
        logger_obj.info(
            f"[Self-RAG Prompt][sample={sid}][phase={phase}] "
            f"[msg={idx}][role={role}]\n{payload}"
        )
    logger_obj.info(f"[Self-RAG Prompt][sample={sid}][phase={phase}] END")


def log_self_rag_prompt_text(
    logger_obj: logging.Logger,
    sample_index: Any,
    phase: str,
    text: str,
) -> None:
    """Log Self-RAG prompt text payload for debugging."""
    sid = _sample_label(sample_index)
    logger_obj.info(
        f"[Self-RAG Prompt][sample={sid}][phase={phase}] BEGIN\n"
        f"{str(text or '')}\n"
        f"[Self-RAG Prompt][sample={sid}][phase={phase}] END"
    )


def parse_json_object(raw: str) -> Dict[str, Any]:
    """Parse JSON object with a regex fallback for wrapped outputs."""
    text = str(raw or "").strip()
    if not text:
        raise ValueError("Empty JSON text")
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        pass

    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError(f"Cannot parse JSON object from: {text[:220]!r}")
    parsed = json.loads(match.group(0))
    if not isinstance(parsed, dict):
        raise ValueError("Parsed JSON is not an object")
    return parsed


def plan_self_rag_retrieval(
    *,
    llm_provider: Any,
    task_description: str,
    default_k: int,
    threshold: float = 0.5,
    sample_index: Any = None,
    logger_obj: Optional[logging.Logger] = None,
) -> SelfRAGRetrievalPlan:
    """Plan whether retrieval should be used for one sample."""
    safe_k = max(1, int(default_k))
    safe_threshold = max(0.0, min(1.0, float(threshold)))

    system_prompt = (
        "You are a retrieval controller. Decide whether external memory retrieval "
        "is needed before solving the task. Respond with JSON only."
    )
    user_prompt = (
        "Task description:\n"
        f"{task_description}\n\n"
        "Return a JSON object with keys:\n"
        '- "use_retrieval": boolean\n'
        '- "retrieval_score": number in [0,1]\n'
        '- "query": string (refined retrieval query; can equal task)\n'
        f'- "top_k": integer in [1, {safe_k}]\n'
        '- "rationale": short string\n'
        "Do not include markdown or extra text."
    )
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    if logger_obj is not None:
        log_self_rag_prompt_messages(
            logger_obj=logger_obj,
            sample_index=sample_index,
            phase="retrieval_plan",
            messages=messages,
        )

    try:
        raw = llm_provider.generate(
            messages=messages,
            temperature=0.0,
            max_tokens=180,
        ).strip()
        parsed = parse_json_object(raw)

        use_retrieval_raw = parsed.get("use_retrieval", True)
        if isinstance(use_retrieval_raw, str):
            use_retrieval = use_retrieval_raw.strip().lower() in ("1", "true", "yes")
        else:
            use_retrieval = bool(use_retrieval_raw)

        score_raw = parsed.get("retrieval_score", 0.5)
        try:
            retrieval_score = float(score_raw)
        except Exception:
            retrieval_score = 0.5
        retrieval_score = max(0.0, min(1.0, retrieval_score))

        query = str(parsed.get("query", "") or "").strip() or task_description
        top_k_raw = parsed.get("top_k", safe_k)
        try:
            top_k = int(top_k_raw)
        except Exception:
            top_k = safe_k
        top_k = max(1, min(safe_k, top_k))
        rationale = str(parsed.get("rationale", "") or "").strip()

        use_retrieval = bool(use_retrieval) and retrieval_score >= safe_threshold
        return SelfRAGRetrievalPlan(
            use_retrieval=use_retrieval,
            query=query,
            top_k=top_k,
            retrieval_score=retrieval_score,
            rationale=rationale,
        )
    except Exception as e:
        if logger_obj is not None:
            logger_obj.warning(f"[Self-RAG] Retrieval planning fallback: {e}")
        return SelfRAGRetrievalPlan(
            use_retrieval=True,
            query=task_description,
            top_k=safe_k,
            retrieval_score=1.0,
            rationale="fallback_default",
        )


def rerank_self_rag_memories(
    *,
    llm_provider: Any,
    task_description: str,
    retrieved_mems: List[Dict[str, Any]],
    top_k: int,
    sample_index: Any = None,
    logger_obj: Optional[logging.Logger] = None,
    w_rel: float = 1.0,
    w_sup: float = 1.0,
    w_use: float = 0.5,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Rerank candidate memories using Self-RAG-style critique scoring."""
    if not retrieved_mems:
        return [], []

    candidates: List[Dict[str, Any]] = []
    for idx, mem in enumerate(retrieved_mems):
        mem_id = str(mem.get("memory_id", "") or f"idx_{idx}")
        metadata = mem.get("metadata")
        metadata_dict: Dict[str, Any] = {}
        try:
            if hasattr(metadata, "model_dump"):
                metadata_dict = metadata.model_dump()
            elif isinstance(metadata, dict):
                metadata_dict = dict(metadata)
        except Exception:
            metadata_dict = {}

        content = str(mem.get("content", "") or "").strip()
        if not content:
            content = str(metadata_dict.get("full_content", "") or "").strip()
        if not content:
            memory_item = mem.get("memory_item")
            if isinstance(memory_item, dict):
                content = str(memory_item.get("memory", "") or "").strip()
        content = content[:1400] if len(content) > 1400 else content

        candidates.append({"memory_id": mem_id, "content": content})

    payload = json.dumps(candidates, ensure_ascii=False)
    system_prompt = (
        "You are a strict memory critic for retrieval-augmented agents. "
        "Return JSON only."
    )
    user_prompt = (
        "Task description:\n"
        f"{task_description}\n\n"
        "Candidate memories (JSON list):\n"
        f"{payload}\n\n"
        "For each candidate, score:\n"
        "- relevance: number in [0,1]\n"
        "- support: number in [0,1]\n"
        "- utility: number in [1,5]\n\n"
        "Return exactly this JSON object:\n"
        '{"scores":[{"memory_id":"...", "relevance":0.0, "support":0.0, "utility":3.0, "reason":"..."}]}'
    )
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    if logger_obj is not None:
        log_self_rag_prompt_messages(
            logger_obj=logger_obj,
            sample_index=sample_index,
            phase="rerank",
            messages=messages,
        )

    try:
        raw = llm_provider.generate(
            messages=messages,
            temperature=0.0,
            max_tokens=max(320, min(1600, 140 * len(candidates))),
        )
        parsed = parse_json_object(raw)
        rows = parsed.get("scores", [])
        if not isinstance(rows, list):
            rows = []

        score_by_mem_id: Dict[str, float] = {}
        diag_by_mem_id: Dict[str, Dict[str, Any]] = {}
        for row in rows:
            if not isinstance(row, dict):
                continue
            mem_id = str(row.get("memory_id", "") or "").strip()
            if not mem_id:
                continue
            try:
                relevance_raw = float(row.get("relevance", 0.0) or 0.0)
            except Exception:
                relevance_raw = 0.0
            relevance = max(0.0, min(1.0, relevance_raw))

            try:
                support_raw = float(row.get("support", 0.0) or 0.0)
            except Exception:
                support_raw = 0.0
            support = max(0.0, min(1.0, support_raw))

            try:
                utility_raw = float(row.get("utility", 3.0) or 3.0)
            except Exception:
                utility_raw = 3.0
            utility = max(1.0, min(5.0, utility_raw))

            utility_norm = (utility - 1.0) / 4.0
            final_score = (
                float(w_rel) * relevance
                + float(w_sup) * support
                + float(w_use) * utility_norm
            )
            score_by_mem_id[mem_id] = final_score
            diag_by_mem_id[mem_id] = {
                "memory_id": mem_id,
                "relevance": relevance,
                "support": support,
                "utility": utility,
                "utility_norm": utility_norm,
                "final_score": final_score,
                "reason": str(row.get("reason", "") or ""),
            }

        scored_with_fallback: List[Tuple[float, Dict[str, Any]]] = []
        diagnostics: List[Dict[str, Any]] = []
        for mem in retrieved_mems:
            mem_id = str(mem.get("memory_id", "") or "")
            fallback_score = float(mem.get("score", 0.0) or 0.0)
            final_score = score_by_mem_id.get(mem_id, fallback_score)
            scored_with_fallback.append((final_score, mem))
            diagnostics.append(
                diag_by_mem_id.get(
                    mem_id,
                    {
                        "memory_id": mem_id,
                        "relevance": None,
                        "support": None,
                        "utility": None,
                        "utility_norm": None,
                        "final_score": final_score,
                        "reason": "fallback_to_retrieval_score",
                    },
                )
            )

        scored_with_fallback.sort(key=lambda x: x[0], reverse=True)
        keep_k = max(1, min(int(top_k), len(scored_with_fallback)))
        reranked = [mem for _, mem in scored_with_fallback[:keep_k]]
        return reranked, diagnostics
    except Exception as e:
        if logger_obj is not None:
            logger_obj.warning(f"[Self-RAG] Memory rerank fallback: {e}")
        keep_k = max(1, min(int(top_k), len(retrieved_mems)))
        fallback = retrieved_mems[:keep_k]
        fallback_diag = [
            {
                "memory_id": str(m.get("memory_id", "") or ""),
                "relevance": None,
                "support": None,
                "utility": None,
                "utility_norm": None,
                "final_score": float(m.get("score", 0.0) or 0.0),
                "reason": "rerank_error_fallback",
            }
            for m in fallback
        ]
        return fallback, fallback_diag
