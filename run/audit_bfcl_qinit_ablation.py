#!/usr/bin/env python3
"""Audit shared, complete epochs from the BFCL Q-init ablation."""

from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean, pstdev
from typing import Any


REQUIRED_FILES = (
    "snapshot_meta.json",
    "runner_metrics.json",
    "payloads.json",
    "vectors.npy",
)


def load_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def logged_epochs(log_path: Path | None) -> set[int] | None:
    if log_path is None:
        return None
    if not log_path.is_file():
        return set()
    epochs: set[int] = set()
    for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if "Saved checkpoint:" not in line or "checkpoint_id" not in line:
            continue
        tail = line.split("checkpoint_id", 1)[1]
        digits = ""
        for character in tail:
            if character.isdigit():
                digits += character
            elif digits:
                break
        if digits:
            epochs.add(int(digits))
    return epochs


def complete_epochs(run_dir: Path, log_path: Path | None = None) -> set[int]:
    snapshot_dir = run_dir / "snapshot"
    if not snapshot_dir.is_dir():
        return set()
    epochs: set[int] = set()
    for child in snapshot_dir.iterdir():
        if not child.is_dir() or not child.name.isdigit():
            continue
        if not all((child / name).is_file() and (child / name).stat().st_size for name in REQUIRED_FILES):
            continue
        try:
            load_json(child / "snapshot_meta.json")
            load_json(child / "runner_metrics.json")
            load_json(child / "payloads.json")
        except (OSError, json.JSONDecodeError):
            continue
        epochs.add(int(child.name))
    saved = logged_epochs(log_path)
    return epochs if saved is None else epochs & saved


def payload_records(snapshot_dir: Path) -> list[dict[str, Any]]:
    raw = load_json(snapshot_dir / "payloads.json").get("payloads", {})
    if isinstance(raw, dict):
        return [value for value in raw.values() if isinstance(value, dict)]
    return [value for value in raw if isinstance(value, dict)]


def memory_source_map(snapshot_dir: Path) -> dict[str, str]:
    sources: dict[str, str] = {}
    for record in payload_records(snapshot_dir):
        memory_id = str(record.get("id", ""))
        metadata = record.get("metadata", {}) or {}
        source = metadata.get("task_id")
        if source is None:
            source = metadata.get("sample_index")
        if source is None:
            source = memory_id
        if memory_id:
            sources[memory_id] = str(source)
    return sources


def retrieval_sources(run_dir: Path, epoch: int, snapshot_dir: Path) -> dict[str, list[str]]:
    trace_path = run_dir / "traces_train" / f"trace_epoch_{epoch}.jsonl"
    if not trace_path.is_file():
        return {}
    source_map = memory_source_map(snapshot_dir)
    result: dict[str, list[str]] = {}
    with trace_path.open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            task_id = str(row.get("id", ""))
            if not task_id:
                continue
            result[task_id] = [
                source_map.get(str(memory_id), f"MISSING:{memory_id}")
                for memory_id in (row.get("retrieved_memory_ids") or [])
            ]
    return result


def task_batches(run_dir: Path, epoch: int, batch_size: int = 24) -> list[set[str]]:
    """Recover batch membership from trace order; completion order within a batch is irrelevant."""
    trace_path = run_dir / "traces_train" / f"trace_epoch_{epoch}.jsonl"
    if not trace_path.is_file():
        return []
    task_ids: list[str] = []
    with trace_path.open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            task_ids.append(str(row.get("id", "")))
    return [set(task_ids[index:index + batch_size]) for index in range(0, len(task_ids), batch_size)]


def finite_float(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return result if math.isfinite(result) else default


def pearson(left: list[float], right: list[float]) -> float | None:
    if len(left) != len(right) or len(left) < 2:
        return None
    left_mean = fmean(left)
    right_mean = fmean(right)
    numerator = sum((x - left_mean) * (y - right_mean) for x, y in zip(left, right))
    left_ss = sum((x - left_mean) ** 2 for x in left)
    right_ss = sum((y - right_mean) ** 2 for y in right)
    denominator = math.sqrt(left_ss * right_ss)
    return numerator / denominator if denominator > 0 else None


def epoch_summary(run_dir: Path, epoch: int) -> dict[str, Any]:
    snapshot_dir = run_dir / "snapshot" / str(epoch)
    metrics = load_json(snapshot_dir / "runner_metrics.json")
    records = payload_records(snapshot_dir)
    metadata = [record.get("metadata", {}) for record in records]
    q_values = [finite_float(item.get("q_value")) for item in metadata]
    q_visits = [int(item.get("q_visits", 0) or 0) for item in metadata]
    retrieval_counts = [int(item.get("retrieval_count", 0) or 0) for item in metadata]
    q_values_by_source: dict[str, list[float]] = defaultdict(list)
    for record in records:
        item = record.get("metadata", {}) or {}
        source = item.get("task_id")
        if source is None:
            source = item.get("sample_index")
        if source is None:
            continue
        key = str(source)
        q_values_by_source[key].append(finite_float(item.get("q_value")))
    q_mean_by_source = {
        source: fmean(values)
        for source, values in q_values_by_source.items()
    }
    duplicate_q_sources = {
        source for source, values in q_values_by_source.items() if len(values) > 1
    }
    epoch_results = [row for row in metrics.get("results_log", []) if int(row.get("epoch", -1)) == epoch]
    success_ids = {str(row.get("id")) for row in epoch_results if row.get("success")}
    all_ids = {str(row.get("id")) for row in epoch_results}
    retrieval = retrieval_sources(run_dir, epoch, snapshot_dir)
    batches = task_batches(run_dir, epoch)
    return {
        "epoch_index": epoch,
        "task_count": len(epoch_results),
        "success_count": len(success_ids),
        "success_rate": len(success_ids) / len(epoch_results) if epoch_results else None,
        "success_ids": success_ids,
        "all_task_ids": all_ids,
        "cumulative_success_count": len(metrics.get("cum_success_ids", [])),
        "results_log_count": len(metrics.get("results_log", [])),
        "memory_count": len(records),
        "q_mean": fmean(q_values) if q_values else None,
        "q_std": pstdev(q_values) if len(q_values) > 1 else 0.0 if q_values else None,
        "q_min": min(q_values) if q_values else None,
        "q_max": max(q_values) if q_values else None,
        "q_unique_rounded": len({round(value, 8) for value in q_values}),
        "q_visits_sum": sum(q_visits),
        "q_visited_memories": sum(value > 0 for value in q_visits),
        "retrieval_count_sum": sum(retrieval_counts),
        "retrieved_memories": sum(value > 0 for value in retrieval_counts),
        "error_types": dict(Counter(str(row.get("error_type")) for row in epoch_results if row.get("error_type"))),
        "retrieval_sources": retrieval,
        "task_batches": batches,
        "q_mean_by_source": q_mean_by_source,
        "duplicate_q_sources": duplicate_q_sources,
    }


def public_summary(summary: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in summary.items()
        if key not in {
            "success_ids", "all_task_ids", "retrieval_sources", "task_batches",
            "q_mean_by_source", "duplicate_q_sources",
        }
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--qinit0", type=Path, required=True)
    parser.add_argument("--qinit05", type=Path, required=True)
    parser.add_argument("--qinit0-log", type=Path)
    parser.add_argument("--qinit05-log", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    shared_epochs = sorted(
        complete_epochs(args.qinit0, args.qinit0_log)
        & complete_epochs(args.qinit05, args.qinit05_log)
    )
    report: dict[str, Any] = {"shared_complete_epochs": shared_epochs, "epochs": []}
    for epoch in shared_epochs:
        zero = epoch_summary(args.qinit0, epoch)
        half = epoch_summary(args.qinit05, epoch)
        union = zero["success_ids"] | half["success_ids"]
        task_union = zero["all_task_ids"] | half["all_task_ids"]
        retrieval_ids = set(zero["retrieval_sources"]) & set(half["retrieval_sources"])
        paired_batches = list(zip(zero["task_batches"], half["task_batches"]))
        batch_jaccards = [
            len(left & right) / len(left | right) if left | right else 1.0
            for left, right in paired_batches
        ]
        paired_q_sources = sorted(
            set(zero["q_mean_by_source"]) & set(half["q_mean_by_source"])
        )
        zero_paired_q = [zero["q_mean_by_source"][source] for source in paired_q_sources]
        half_paired_q = [half["q_mean_by_source"][source] for source in paired_q_sources]
        q_deltas = [right - left for left, right in zip(zero_paired_q, half_paired_q)]
        q_delta_mean = fmean(q_deltas) if q_deltas else None
        retrieval_jaccards: list[float] = []
        retrieval_position_matches: list[float] = []
        retrieval_exact = 0
        retrieval_ordered_exact = 0
        retrieval_reordered_same_set = 0
        retrieval_missing = 0
        for task_id in retrieval_ids:
            zero_ordered = zero["retrieval_sources"][task_id]
            half_ordered = half["retrieval_sources"][task_id]
            zero_sources = set(zero_ordered)
            half_sources = set(half_ordered)
            source_union = zero_sources | half_sources
            retrieval_jaccards.append(
                len(zero_sources & half_sources) / len(source_union) if source_union else 1.0
            )
            same_set = zero_sources == half_sources
            same_order = zero_ordered == half_ordered
            retrieval_exact += same_set
            retrieval_ordered_exact += same_order
            retrieval_reordered_same_set += same_set and not same_order
            max_length = max(len(zero_ordered), len(half_ordered))
            retrieval_position_matches.append(
                sum(left == right for left, right in zip(zero_ordered, half_ordered)) / max_length
                if max_length else 1.0
            )
            retrieval_missing += sum(
                source.startswith("MISSING:") for source in source_union
            )
        report["epochs"].append(
            {
                "epoch_index": epoch,
                "qinit0": public_summary(zero),
                "qinit05": public_summary(half),
                "comparison": {
                    "success_rate_delta_qinit05_minus_qinit0": (
                        half["success_rate"] - zero["success_rate"]
                        if half["success_rate"] is not None and zero["success_rate"] is not None
                        else None
                    ),
                    "success_id_jaccard": len(zero["success_ids"] & half["success_ids"]) / len(union) if union else 1.0,
                    "task_id_jaccard": len(zero["all_task_ids"] & half["all_task_ids"]) / len(task_union) if task_union else 1.0,
                    "task_batches_qinit0": len(zero["task_batches"]),
                    "task_batches_qinit05": len(half["task_batches"]),
                    "task_batch_exact_count": sum(left == right for left, right in paired_batches),
                    "task_batch_exact_rate": (
                        sum(left == right for left, right in paired_batches) / len(paired_batches)
                        if paired_batches else None
                    ),
                    "task_batch_mean_jaccard": fmean(batch_jaccards) if batch_jaccards else None,
                    "q_mean_delta_qinit05_minus_qinit0": (
                        half["q_mean"] - zero["q_mean"]
                        if half["q_mean"] is not None and zero["q_mean"] is not None
                        else None
                    ),
                    "paired_q_source_count": len(paired_q_sources),
                    "paired_q_aggregation": "mean_over_memories_with_same_source_task",
                    "paired_q_duplicate_source_count_qinit0": len(zero["duplicate_q_sources"]),
                    "paired_q_duplicate_source_count_qinit05": len(half["duplicate_q_sources"]),
                    "paired_q_pearson": pearson(zero_paired_q, half_paired_q),
                    "paired_q_mean_delta_qinit05_minus_qinit0": q_delta_mean,
                    "paired_q_mae": fmean(abs(value) for value in q_deltas) if q_deltas else None,
                    "paired_q_rmse": (
                        math.sqrt(fmean(value * value for value in q_deltas)) if q_deltas else None
                    ),
                    "paired_q_delta_std": pstdev(q_deltas) if len(q_deltas) > 1 else 0.0 if q_deltas else None,
                    "paired_q_centered_rmse": (
                        math.sqrt(fmean((value - q_delta_mean) ** 2 for value in q_deltas))
                        if q_deltas and q_delta_mean is not None else None
                    ),
                    "memory_count_delta_qinit05_minus_qinit0": half["memory_count"] - zero["memory_count"],
                    "retrieval_tasks_compared": len(retrieval_ids),
                    "retrieval_source_exact_rate": (
                        retrieval_exact / len(retrieval_ids) if retrieval_ids else None
                    ),
                    "retrieval_source_ordered_exact_rate": (
                        retrieval_ordered_exact / len(retrieval_ids) if retrieval_ids else None
                    ),
                    "retrieval_source_reordered_same_set_count": retrieval_reordered_same_set,
                    "retrieval_source_mean_position_match": (
                        fmean(retrieval_position_matches) if retrieval_position_matches else None
                    ),
                    "retrieval_source_mean_jaccard": (
                        fmean(retrieval_jaccards) if retrieval_jaccards else None
                    ),
                    "retrieval_source_zero_overlap_count": sum(
                        value == 0.0 for value in retrieval_jaccards
                    ),
                    "retrieval_source_missing_id_count": retrieval_missing,
                },
            }
        )

    encoded = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        # Multiple read-only monitors may refresh the same report concurrently.
        # Atomic replacement prevents readers from observing a truncated JSON file.
        file_descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{args.output.name}.",
            suffix=".tmp",
            dir=args.output.parent,
            text=True,
        )
        try:
            with os.fdopen(file_descriptor, "w", encoding="utf-8") as handle:
                handle.write(encoded + "\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary_name, args.output)
        except Exception:
            try:
                os.unlink(temporary_name)
            except FileNotFoundError:
                pass
            raise
    print(encoded)


if __name__ == "__main__":
    main()
