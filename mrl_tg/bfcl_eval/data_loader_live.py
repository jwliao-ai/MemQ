"""Load BFCL live (single-turn) test data and ground truth."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

LIVE_CATEGORIES = [
    "live_simple",
    "live_multiple",
    "live_parallel",
    "live_parallel_multiple",
    "live_irrelevance",
    "live_relevance",
]


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    """Load a JSONL file (one JSON object per line)."""
    items = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def load_bfcl_live_dataset(
    categories: Optional[List[str]] = None,
    data_root: str = "3rdparty/gorilla/berkeley-function-call-leaderboard/bfcl_eval/data",
) -> List[Dict[str, Any]]:
    """Load BFCL live (single-turn) dataset with ground truth merged.

    Unlike multi-turn, live entries have function docs directly in the `function`
    field — no need to look up external func_doc files.

    Args:
        categories: List of category names. Defaults to ["live_multiple"].
        data_root: Path to BFCL data directory.

    Returns:
        List of test entries, each augmented with 'ground_truth' and 'category'.
    """
    if categories is None:
        categories = ["live_multiple"]

    root = Path(data_root)
    answer_dir = root / "possible_answer"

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
            dataset.append(entry)

        logger.info(f"Loaded {len(entries)} entries from {cat}")

    logger.info(f"Total BFCL live entries: {len(dataset)}")
    return dataset


def extract_live_task_description(entry: Dict[str, Any]) -> str:
    """Extract task description from a single-turn live entry.

    Takes the user message from question[0].
    """
    for msg in entry.get("question", [[]])[0]:
        if msg.get("role") == "user":
            content = msg["content"]
            if len(content) > 1500:
                content = content[:1500]
            return content
    return ""
