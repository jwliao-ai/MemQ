#!/usr/bin/env python3
"""Read-only audit for a committed HealthBench Self-Batch VPI epoch."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


AXES = (
    "accuracy",
    "completeness",
    "communication_quality",
    "context_awareness",
    "instruction_following",
)
FORBIDDEN_FORWARD_PATTERNS = {
    "support_heading": re.compile(r"(?im)^\s*SUPPORT\s*:"),
    "score_delta": re.compile(r"(?i)score[_ -]?delta"),
    "task_id": re.compile(r"(?i)task[_ -]?id"),
    "epoch": re.compile(r"(?i)\bepoch\b"),
    "axis_score": re.compile(r"(?i)axis[_ -]?score"),
}


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def add_check(
    checks: list[dict[str, Any]],
    name: str,
    status: str,
    detail: Any,
) -> None:
    checks.append({"name": name, "status": status, "detail": detail})


def audit(run_dir: Path, epoch: int, max_versions: int, max_chars: int) -> dict[str, Any]:
    committed = run_dir / "checkpoints" / f"epoch_{epoch}" / "COMMITTED.json"
    snapshot = run_dir / "vpi" / f"vpi_critic_epoch_{epoch}.json"
    if not committed.exists():
        raise FileNotFoundError(f"epoch {epoch} is not committed: {committed}")
    if not snapshot.exists():
        raise FileNotFoundError(f"critic snapshot is missing: {snapshot}")

    state = load_json(snapshot)
    histories = dict(state.get("trajectory_versions_by_task_id") or {})
    critics = dict(state.get("critics") or {})
    checks: list[dict[str, Any]] = []

    version_counts = {str(task): len(versions) for task, versions in histories.items()}
    overflow = {task: count for task, count in version_counts.items() if count > max_versions}
    add_check(
        checks,
        "same_task_version_cache_bound",
        "PASS" if not overflow else "FAIL",
        {
            "tasks_cached": len(histories),
            "versions_cached": sum(version_counts.values()),
            "max_observed_versions": max(version_counts.values(), default=0),
            "overflow_tasks": overflow,
        },
    )

    event_count = 0
    axis_event_counts: Counter[str] = Counter()
    contrast_task_ids: set[str] = set()
    spreads: list[float] = []
    missing_metadata = 0
    field_lengths: dict[str, int] = {}
    leaks: list[dict[str, Any]] = []
    for region_id, critic in critics.items():
        fields = dict(critic.get("axis_fields") or {})
        metadata = dict(critic.get("axis_metadata") or {})
        for axis in AXES:
            field = str(fields.get(axis) or "")
            field_lengths[f"{region_id}:{axis}"] = len(field)
            for label, pattern in FORBIDDEN_FORWARD_PATTERNS.items():
                if pattern.search(field):
                    leaks.append({"region_id": region_id, "axis": axis, "pattern": label})
            for event in (metadata.get(axis) or {}).get("update_events") or []:
                if int(event.get("epoch") or -1) != epoch:
                    continue
                event_count += 1
                axis_event_counts[axis] += 1
                if "self_batch_signal_count" not in event:
                    missing_metadata += 1
                contrast_task_ids.update(str(x) for x in event.get("self_batch_task_ids") or [])
                spreads.extend(float(x) for x in (event.get("self_batch_spreads") or {}).values())

    add_check(
        checks,
        "self_batch_updates_present",
        "PASS" if event_count > 0 else ("WARN" if epoch <= 1 else "FAIL"),
        {"events": event_count, "by_axis": dict(axis_event_counts)},
    )
    add_check(
        checks,
        "self_batch_update_metadata_complete",
        "PASS" if event_count > 0 and missing_metadata == 0 else ("WARN" if event_count == 0 else "FAIL"),
        {
            "events": event_count,
            "events_missing_metadata": missing_metadata,
            "distinct_contrast_tasks": len(contrast_task_ids),
        },
    )
    low_spreads = [value for value in spreads if value < 0.05]
    add_check(
        checks,
        "axis_spread_distribution",
        "WARN" if spreads and len(low_spreads) / len(spreads) > 0.25 else "PASS",
        {
            "count": len(spreads),
            "min": min(spreads, default=None),
            "median": sorted(spreads)[len(spreads) // 2] if spreads else None,
            "max": max(spreads, default=None),
            "below_0.05": len(low_spreads),
        },
    )
    add_check(
        checks,
        "forward_criterion_reward_firewall",
        "PASS" if not leaks else "FAIL",
        {"violations": leaks},
    )
    oversized = {key: size for key, size in field_lengths.items() if size > max_chars}
    add_check(
        checks,
        "axis_criterion_size_bound",
        "PASS" if not oversized else "FAIL",
        {
            "max_chars": max_chars,
            "max_observed_chars": max(field_lengths.values(), default=0),
            "oversized_fields": oversized,
        },
    )

    stages = sorted((run_dir / "stages" / f"epoch_{epoch}").glob("*.json"))
    low_score_written: list[str] = []
    positive_written = 0
    scored = 0
    for path in stages:
        stage = load_json(path)
        feedback = stage.get("vpi_outcome_feedback")
        if not isinstance(feedback, dict):
            continue
        scored += 1
        score = feedback.get("clipped_score")
        try:
            score = float(score)
        except (TypeError, ValueError):
            continue
        memory_id = stage.get("memory_id")
        if score < 0.5 and memory_id:
            low_score_written.append(str(stage.get("prompt_id") or path.stem))
        if score >= 0.5 and memory_id:
            positive_written += 1
    add_check(
        checks,
        "negative_episode_memory_firewall",
        "PASS" if not low_score_written else "FAIL",
        {
            "stage_files": len(stages),
            "scored": scored,
            "positive_memories_written": positive_written,
            "low_score_memories_written": low_score_written,
        },
    )

    status_counts = Counter(check["status"] for check in checks)
    overall = "FAIL" if status_counts["FAIL"] else ("WARN" if status_counts["WARN"] else "PASS")
    return {
        "schema": "healthbench_self_batch_audit_v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "run_dir": str(run_dir.resolve()),
        "epoch": epoch,
        "overall_status": overall,
        "status_counts": dict(status_counts),
        "checks": checks,
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        f"# Self-Batch-4 Epoch {report['epoch']} Audit",
        "",
        f"- Overall: **{report['overall_status']}**",
        f"- Run: `{report['run_dir']}`",
        f"- Generated: `{report['generated_at']}`",
        "",
        "| Check | Status | Detail |",
        "|---|---:|---|",
    ]
    for check in report["checks"]:
        detail = json.dumps(check["detail"], ensure_ascii=False, sort_keys=True)
        lines.append(f"| `{check['name']}` | **{check['status']}** | `{detail}` |")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--epoch", type=int, default=2)
    parser.add_argument("--max-versions", type=int, default=4)
    parser.add_argument("--max-chars", type=int, default=4096)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    report = audit(args.run_dir, args.epoch, args.max_versions, args.max_chars)
    output_dir = args.output_dir or args.run_dir / "audits"
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"self_batch_epoch_{args.epoch}_audit"
    json_path = output_dir / f"{stem}.json"
    md_path = output_dir / f"{stem}.md"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(render_markdown(report), encoding="utf-8")
    print(json.dumps({
        "overall_status": report["overall_status"],
        "json": str(json_path),
        "markdown": str(md_path),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
