"""Dataset validation and occupation routing for the GDPval gold subset."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List

import pandas as pd


REQUIRED_COLUMNS = {
    "task_id",
    "sector",
    "occupation",
    "prompt",
    "reference_files",
    "deliverable_files",
    "rubric_json",
}


def load_tasks(dataset_root: str | Path) -> List[Dict[str, Any]]:
    root = Path(dataset_root).resolve()
    parquet = root / "data" / "train-00000-of-00001.parquet"
    if not parquet.is_file():
        raise FileNotFoundError(f"GDPval parquet not found: {parquet}")
    frame = pd.read_parquet(parquet)
    missing = REQUIRED_COLUMNS - set(frame.columns)
    if missing:
        raise ValueError(f"GDPval parquet is missing columns: {sorted(missing)}")
    return frame.to_dict(orient="records")


def occupation_regions(tasks: Iterable[Dict[str, Any]]) -> Dict[str, int]:
    occupations = sorted({str(task["occupation"]).strip() for task in tasks})
    return {occupation: index for index, occupation in enumerate(occupations)}


def _paths(task: Dict[str, Any], field: str) -> List[str]:
    value = task.get(field)
    if value is None:
        return []
    if hasattr(value, "tolist"):
        value = value.tolist()
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"{field} must be a list for task {task.get('task_id')}")
    return [str(item) for item in value]


def validate_dataset(
    dataset_root: str | Path,
    *,
    expected_tasks: int = 220,
    expected_occupations: int = 44,
    tasks_per_occupation: int = 5,
) -> Dict[str, Any]:
    root = Path(dataset_root).resolve()
    tasks = load_tasks(root)
    task_ids = [str(task["task_id"]) for task in tasks]
    if len(tasks) != expected_tasks or len(set(task_ids)) != expected_tasks:
        raise ValueError(
            f"GDPval requires {expected_tasks} unique tasks; got "
            f"rows={len(tasks)} unique={len(set(task_ids))}"
        )

    occupation_counts = Counter(str(task["occupation"]).strip() for task in tasks)
    if len(occupation_counts) != expected_occupations:
        raise ValueError(
            f"GDPval requires {expected_occupations} occupations; "
            f"got {len(occupation_counts)}"
        )
    bad_occupations = {
        occupation: count
        for occupation, count in occupation_counts.items()
        if count != tasks_per_occupation
    }
    if bad_occupations:
        raise ValueError(
            f"GDPval occupations must have {tasks_per_occupation} tasks: "
            f"{bad_occupations}"
        )

    missing_files: List[str] = []
    extension_counts: Counter[str] = Counter()
    rubric_items = 0
    reference_count = 0
    deliverable_count = 0
    for task in tasks:
        try:
            rubrics = json.loads(str(task["rubric_json"]))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid rubric_json for {task['task_id']}: {exc}") from exc
        if not isinstance(rubrics, list) or not rubrics:
            raise ValueError(f"Empty rubric_json for {task['task_id']}")
        rubric_items += len(rubrics)
        for field in ("reference_files", "deliverable_files"):
            paths = _paths(task, field)
            if field == "reference_files":
                reference_count += len(paths)
            else:
                deliverable_count += len(paths)
            for relative in paths:
                path = root / relative
                if not path.is_file():
                    missing_files.append(relative)
                extension_counts[path.suffix.lower() or "<none>"] += 1

    if missing_files:
        preview = missing_files[:20]
        raise FileNotFoundError(
            f"GDPval snapshot is incomplete: missing={len(missing_files)} "
            f"examples={preview}"
        )

    sectors = Counter(str(task["sector"]).strip() for task in tasks)
    return {
        "dataset_root": str(root),
        "tasks": len(tasks),
        "occupations": len(occupation_counts),
        "regions": len(occupation_counts),
        "tasks_per_region": dict(sorted(Counter(occupation_counts.values()).items())),
        "sectors": dict(sorted(sectors.items())),
        "reference_files": reference_count,
        "deliverable_files": deliverable_count,
        "rubric_items": rubric_items,
        "file_extensions": dict(sorted(extension_counts.items())),
        "missing_files": 0,
    }


def write_routing_manifest(
    dataset_root: str | Path,
    output_path: str | Path,
) -> Path:
    root = Path(dataset_root).resolve()
    tasks = load_tasks(root)
    region_by_occupation = occupation_regions(tasks)
    output = Path(output_path).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for task in sorted(tasks, key=lambda item: str(item["task_id"])):
            occupation = str(task["occupation"]).strip()
            record = {
                "task_id": str(task["task_id"]),
                "sector": str(task["sector"]).strip(),
                "occupation": occupation,
                "region_id": region_by_occupation[occupation],
                "prompt": str(task["prompt"]),
                "reference_files": _paths(task, "reference_files"),
                "deliverable_files": _paths(task, "deliverable_files"),
            }
            # JSONL readers iterate physical lines. Encode Unicode line
            # separators (for example U+2028 in source prompts) so one task
            # always occupies exactly one line.
            handle.write(json.dumps(record, ensure_ascii=True) + "\n")
    return output
