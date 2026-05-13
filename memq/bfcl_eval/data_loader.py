"""Load BFCL multi-turn test data, ground truth, and function docs."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

MULTI_TURN_CATEGORIES = [
    "multi_turn_base",
    "multi_turn_miss_func",
    "multi_turn_miss_param",
    "multi_turn_long_context",
]

# Map involved_class name -> function doc filename (without .json)
_CLASS_TO_FUNC_DOC = {
    "GorillaFileSystem": "gorilla_file_system",
    "MathAPI": "math_api",
    "MessageAPI": "message_api",
    "TwitterAPI": "posting_api",
    "TicketAPI": "ticket_api",
    "TradingBot": "trading_bot",
    "TravelAPI": "travel_booking",
    "VehicleControlAPI": "vehicle_control",
    "MemoryAPI_kv": "memory_kv",
    "MemoryAPI_vector": "memory_vector",
    "MemoryAPI_rec_sum": "memory_rec_sum",
    "WebSearchAPI": "web_search",
}


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    """Load a JSONL file (one JSON object per line)."""
    items = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def _load_function_docs(
    involved_classes: List[str], func_doc_dir: Path
) -> List[Dict[str, Any]]:
    """Load and merge function documentation for all involved classes."""
    docs: List[Dict[str, Any]] = []
    for cls_name in involved_classes:
        fname = _CLASS_TO_FUNC_DOC.get(cls_name)
        if fname is None:
            continue
        doc_path = func_doc_dir / f"{fname}.json"
        if doc_path.exists():
            docs.extend(_load_jsonl(doc_path))
    return docs


def load_bfcl_multi_turn_dataset(
    categories: Optional[List[str]] = None,
    data_root: str = "3rdparty/gorilla/berkeley-function-call-leaderboard/bfcl_eval/data",
) -> List[Dict[str, Any]]:
    """Load BFCL multi-turn dataset with ground truth and function docs merged.

    Args:
        categories: List of category names. Defaults to all 4 multi-turn categories.
        data_root: Path to BFCL data directory.

    Returns:
        List of test entries, each augmented with 'ground_truth', 'category', and 'function'.
    """
    if categories is None:
        categories = MULTI_TURN_CATEGORIES

    root = Path(data_root)
    answer_dir = root / "possible_answer"
    func_doc_dir = root / "multi_turn_func_doc"

    dataset: List[Dict[str, Any]] = []

    for cat in categories:
        data_path = root / f"BFCL_v4_{cat}.json"
        ans_path = answer_dir / f"BFCL_v4_{cat}.json"

        if not data_path.exists():
            logger.warning(f"Data file not found: {data_path}")
            continue

        entries = _load_jsonl(data_path)
        answers = _load_jsonl(ans_path) if ans_path.exists() else []

        # Build id->ground_truth lookup
        gt_map = {a["id"]: a["ground_truth"] for a in answers}

        for entry in entries:
            entry_id = entry["id"]
            entry["ground_truth"] = gt_map.get(entry_id, [])
            entry["category"] = cat

            # Load function docs into entry["function"] — same field name as official BFCL
            involved = entry.get("involved_classes", [])
            entry["function"] = _load_function_docs(involved, func_doc_dir)

            # Exclude functions if specified (multi_turn_miss_func)
            excluded = entry.get("excluded_function", [])
            if excluded:
                entry["function"] = [
                    d for d in entry["function"]
                    if d.get("name") not in excluded
                ]

            # Handle missed_function: replicate official populate_test_cases_with_predefined_functions.
            # For each missed function name, find its doc in entry["function"], move it to
            # missed_function[turn_idx] (as a full doc object), and REMOVE it from entry["function"].
            # At runtime, BFCL framework will add them back at the specified turn.
            if "missed_function" in entry:
                for turn_idx, missed_names in entry["missed_function"].items():
                    missed_docs = []
                    for missed_name in missed_names:
                        for i, func_doc in enumerate(entry["function"]):
                            if func_doc.get("name") == missed_name:
                                missed_docs.append(func_doc)
                                entry["function"].pop(i)
                                break
                    entry["missed_function"][turn_idx] = missed_docs

            dataset.append(entry)

        logger.info(f"Loaded {len(entries)} entries from {cat}")

    logger.info(f"Total BFCL multi-turn entries: {len(dataset)}")
    return dataset


def extract_task_description(entry: Dict[str, Any]) -> str:
    """Extract a concise task description from all turns' user messages.

    This is used as the retrieval key for memory embedding.
    """
    parts = []
    for turn in entry.get("question", []):
        for msg in turn:
            if msg.get("role") == "user":
                parts.append(msg["content"])
    # Join all turns; first turn is most descriptive
    combined = " | ".join(parts)
    # Truncate if very long (embedding models have limits)
    if len(combined) > 1500:
        combined = combined[:1500]
    return combined
