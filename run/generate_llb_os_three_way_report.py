"""Generate a live visual comparison for RAG, numeric VPI, and textual VPI."""

from __future__ import annotations

import argparse
import ast
import html
import json
import math
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np


TIMESTAMP = r"(?P<ts>\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d{3})"
BATCH_START = re.compile(
    TIMESTAMP + r".*Processing mini-batch (?P<batch>\d+)/(?P<total>\d+) in epoch (?P<epoch>\d+)"
)
BATCH_DONE = re.compile(TIMESTAMP + r".*Mini-batch (?P<batch>\d+) memory update complete")
TOKEN_TOTAL = re.compile(r"LLM Total Tokens:\s+(?P<value>\d+)")
EPOCH_STATS = re.compile(
    TIMESTAMP
    + r".*Epoch (?P<epoch>\d+) Training Stats: Success Rate=(?P<success>[\d.]+)%, "
    + r"Avg Steps=(?P<steps>[\d.]+), Progress Rate/Step=(?P<progress>[\d.]+)"
)
VPI_STATS = re.compile(r"\[VPI\] Mini-batch stats: (?P<payload>\{.*\})")
CONTEXT_OVERFLOW = re.compile(
    r"The input \((?P<input_tokens>[\d,]+) tokens\) is longer than the model's "
    r"context length \((?P<context_tokens>[\d,]+) tokens\)"
)

COLORS = {
    "rag": "#D45B38",
    "numeric": "#176B87",
    "textual": "#5C8E4F",
    "neutral": "#72777D",
    "good": "#2E8B57",
    "bad": "#B33A3A",
    "grid": "#D9DEE3",
}
LABELS = {"rag": "RAG", "numeric": "Value VPI", "textual": "Text VPI"}


def iter_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    if not path.exists():
        return
    with path.open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(item, dict):
                yield item


def parse_timestamp(value: str) -> datetime:
    return datetime.strptime(value, "%Y-%m-%d %H:%M:%S,%f")


def parse_vpi_payload(raw: str) -> Dict[str, Any]:
    try:
        value = ast.literal_eval(raw)
    except (ValueError, SyntaxError):
        return {}
    return value if isinstance(value, dict) else {}


def parse_log(path: Path) -> Dict[str, Any]:
    result: Dict[str, Any] = {
        "epochs": {},
        "batch_seconds": [],
        "tokens": [],
        "vpi_batches": [],
        "current": None,
        "errors": [],
        "context_overflows": [],
    }
    if not path.exists():
        return result

    starts: Dict[Tuple[int, int], datetime] = {}
    current_epoch: Optional[int] = None
    completed_batches = 0
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if " - ERROR - " in line:
            result["errors"].append(line[-500:])
            overflow = CONTEXT_OVERFLOW.search(line)
            if overflow:
                result["context_overflows"].append(
                    {
                        "input_tokens": int(overflow.group("input_tokens").replace(",", "")),
                        "context_tokens": int(overflow.group("context_tokens").replace(",", "")),
                    }
                )
        match = BATCH_START.search(line)
        if match:
            current_epoch = int(match.group("epoch"))
            batch = int(match.group("batch"))
            starts[(current_epoch, batch)] = parse_timestamp(match.group("ts"))
            result["current"] = {
                "epoch": current_epoch,
                "batch": batch,
                "total_batches": int(match.group("total")),
            }
            continue
        match = BATCH_DONE.search(line)
        if match and current_epoch is not None:
            completed_batches += 1
            batch = int(match.group("batch"))
            start = starts.get((current_epoch, batch))
            if start is not None:
                result["batch_seconds"].append(
                    {
                        "sequence": completed_batches,
                        "epoch": current_epoch,
                        "batch": batch,
                        "seconds": (parse_timestamp(match.group("ts")) - start).total_seconds(),
                    }
                )
            continue
        match = TOKEN_TOTAL.search(line)
        if match:
            result["tokens"].append(
                {"sequence": completed_batches, "tokens": int(match.group("value"))}
            )
            continue
        match = EPOCH_STATS.search(line)
        if match:
            epoch = int(match.group("epoch"))
            result["epochs"][epoch] = {
                "success_rate": float(match.group("success")) / 100.0,
                "avg_steps": float(match.group("steps")),
                "progress_per_step": float(match.group("progress")),
            }
            continue
        match = VPI_STATS.search(line)
        if match:
            payload = parse_vpi_payload(match.group("payload"))
            if payload:
                payload["sequence"] = len(result["vpi_batches"]) + 1
                payload["epoch"] = current_epoch
                result["vpi_batches"].append(payload)
    return result


def parse_metrics(path: Path) -> List[Dict[str, Any]]:
    rows = []
    for item in iter_jsonl(path):
        if "mini_batch" not in item or "epoch" not in item:
            continue
        rows.append(item)
    return rows


def session_correct(item: Dict[str, Any]) -> Optional[bool]:
    record = item.get("evaluation_record") or {}
    outcome = str(record.get("outcome", "")).lower()
    if outcome == "correct":
        return True
    if outcome == "incorrect":
        return False
    return None


def snapshot_epoch_metrics(result_dir: Path, tasks_per_epoch: int) -> List[Dict[str, Any]]:
    snapshots = result_dir / "snapshot"
    rows = []
    if not snapshots.exists():
        return rows
    for child in sorted(snapshots.iterdir(), key=lambda item: int(item.name) if item.name.isdigit() else -1):
        if not child.is_dir() or not child.name.isdigit():
            continue
        metric_path = child / "runner_metrics.json"
        if not metric_path.exists():
            continue
        try:
            partials = json.loads(metric_path.read_text(encoding="utf-8")).get(
                "all_session_partials", []
            )
        except (json.JSONDecodeError, OSError):
            continue
        epoch = int(child.name)
        # Newer snapshots may retain only that epoch's partials; older ones retain
        # all history. Support both layouts without misplacing the epoch window.
        begin = 0 if len(partials) <= tasks_per_epoch else max(0, (epoch - 1) * tasks_per_epoch)
        outcomes = [session_correct(item) for item in partials[begin : begin + tasks_per_epoch]]
        observed = [value for value in outcomes if value is not None]
        if observed:
            rows.append(
                {
                    "epoch": epoch,
                    "success_rate": float(np.mean(observed)),
                    "n": len(observed),
                }
            )
    return rows


def snapshot_memory_points(result_dir: Path) -> List[Dict[str, Any]]:
    snapshots = result_dir / "snapshot"
    points = []
    if not snapshots.exists():
        return points
    for child in sorted(snapshots.iterdir(), key=lambda item: int(item.name) if item.name.isdigit() else -1):
        if not child.is_dir() or not child.name.isdigit():
            continue
        payload_path = child / "payloads.json"
        if not payload_path.exists():
            continue
        try:
            payload = json.loads(payload_path.read_text(encoding="utf-8"))
            # MemoryStore persists the records under ``payloads``; ``items`` is
            # retained for older checkpoint formats.
            count = (
                len(payload)
                if isinstance(payload, list)
                else len(payload.get("payloads", payload.get("items", [])))
            )
        except (json.JSONDecodeError, OSError, AttributeError):
            continue
        points.append({"epoch": int(child.name), "memory_count": count})
    return points


def critic_telemetry(vpi_dir: Path) -> Dict[str, Any]:
    """Read live controller counters, falling back to append-only audit events."""
    telemetry_path = vpi_dir / "vpi" / "critic_telemetry.json"
    if telemetry_path.exists():
        try:
            telemetry = json.loads(telemetry_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            telemetry = None
        if isinstance(telemetry, dict):
            return {
                "source": "runtime_telemetry",
                "critic_update_rounds": int(
                    telemetry.get("critic_update_rounds", 0) or 0
                ),
                "critic_update_events": int(
                    telemetry.get("critic_update_events", 0) or 0
                ),
                "updates_by_region": {
                    int(region): int(count)
                    for region, count in (
                        telemetry.get("critic_update_events_by_region") or {}
                    ).items()
                },
                "updates_by_mechanism": dict(
                    telemetry.get("critic_update_events_by_mechanism") or {}
                ),
            }

    evolution = list(iter_jsonl(vpi_dir / "vpi" / "critic_evolution.jsonl"))
    return {
        "source": "audit_fallback",
        "critic_update_rounds": None,
        "critic_update_events": len(evolution),
        "updates_by_region": dict(
            Counter(int(event.get("region_id", -1)) for event in evolution)
        ),
        "updates_by_mechanism": {},
    }


def summarize_prompts(vpi_dir: Path, mode: str) -> Dict[str, Any]:
    prompt_counts: Counter[str] = Counter()
    packet_chars: List[int] = []
    rerank_events = []
    for event in iter_jsonl(vpi_dir / "vpi" / "critic_prompts.jsonl"):
        prompt_type = str(event.get("prompt_type", "unknown"))
        prompt_counts[prompt_type] += 1
        if prompt_type == "textual_value_estimate":
            packet_chars.append(len(str(event.get("response", ""))))
        if prompt_type == "textual_memory_rerank":
            context = event.get("context") or {}
            rerank_events.append(
                {
                    "candidate_count": int(context.get("candidate_count", 0) or 0),
                    "selected_count": int(context.get("selected_count", 0) or 0),
                }
            )
    telemetry = critic_telemetry(vpi_dir)
    return {
        "mode": mode,
        "prompt_counts": dict(prompt_counts),
        "critic_update_source": telemetry["source"],
        "critic_update_rounds": telemetry["critic_update_rounds"],
        "critic_update_events": telemetry["critic_update_events"],
        "updates_by_region": telemetry["updates_by_region"],
        "updates_by_mechanism": telemetry["updates_by_mechanism"],
        "packet_median_chars": float(np.median(packet_chars)) if packet_chars else None,
        "packet_p90_chars": float(np.quantile(packet_chars, 0.9)) if packet_chars else None,
        "rerank_events": len(rerank_events),
        "rerank_candidates": int(sum(event["candidate_count"] for event in rerank_events)),
        "rerank_selected": int(sum(event["selected_count"] for event in rerank_events)),
    }


def numeric_value_summary(vpi_dir: Path) -> Dict[str, Any]:
    count = 0
    squared_error = 0.0
    pred: List[float] = []
    obs: List[float] = []
    for event in iter_jsonl(vpi_dir / "vpi" / "retrieval_outcomes.jsonl"):
        try:
            prediction = float(event["predicted_value"])
            outcome = float(event["outcome"])
        except (KeyError, TypeError, ValueError):
            continue
        pred.append(prediction)
        obs.append(outcome)
        squared_error += (prediction - outcome) ** 2
        count += 1
    return {
        "retrieval_events": count,
        "brier_score": squared_error / count if count else None,
        "running_brier": list(np.cumsum((np.asarray(pred) - np.asarray(obs)) ** 2) / np.arange(1, count + 1)) if count else [],
    }


def configure_axes(ax: plt.Axes, title: str, ylabel: str = "") -> None:
    ax.set_title(title, loc="left", fontsize=11, fontweight="semibold")
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", color=COLORS["grid"], linewidth=0.7, alpha=0.85)
    ax.spines[["top", "right"]].set_visible(False)


def plot_overview(
    runs: Dict[str, Dict[str, Any]], path: Path, batches_per_epoch: int
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
    for key, run in runs.items():
        label, color = LABELS[key], COLORS[key]
        metrics = run["metrics"]
        if metrics:
            axes[0, 0].plot(
                range(1, len(metrics) + 1),
                [float(row.get("accuracy", np.nan)) for row in metrics],
                marker="o", markersize=3, linewidth=1.5, color=color, label=label,
            )
        for row in run["snapshot_epochs"]:
            axes[0, 0].scatter(
                row["epoch"] * batches_per_epoch,
                row["success_rate"],
                marker="s", s=42, color=color, zorder=4,
            )
        durations = run["log"]["batch_seconds"]
        if durations:
            axes[0, 1].plot(
                [row["sequence"] for row in durations],
                [row["seconds"] for row in durations],
                linewidth=1.4, color=color, label=label,
            )
        tokens = run["log"]["tokens"]
        if tokens:
            axes[1, 0].plot(
                [row["sequence"] for row in tokens],
                [row["tokens"] / 1_000_000 for row in tokens],
                linewidth=1.6, color=color, label=label,
            )
        vpi_batches = run["log"]["vpi_batches"]
        if vpi_batches:
            axes[1, 1].plot(
                [row["sequence"] for row in vpi_batches],
                [float(row.get("memory_count", np.nan)) for row in vpi_batches],
                marker="o", markersize=3, linewidth=1.4, color=color, label=label,
            )
        elif run["snapshot_memory"]:
            axes[1, 1].plot(
                [row["epoch"] * batches_per_epoch for row in run["snapshot_memory"]],
                [row["memory_count"] for row in run["snapshot_memory"]],
                marker="s", linewidth=1.4, color=color, label=label,
            )
    configure_axes(axes[0, 0], "Online Task Accuracy", "Batch accuracy")
    configure_axes(axes[0, 1], "Wall-Clock Cost", "Seconds / mini-batch")
    configure_axes(axes[1, 0], "Cumulative Chat Tokens", "Millions of tokens")
    configure_axes(axes[1, 1], "Memory Bank Growth", "Stored memories")
    for ax in axes.flat:
        ax.set_xlabel("Completed mini-batch")
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            ax.legend(frameon=False)
    fig.suptitle("LLB OS: RAG vs Value VPI vs Text VPI", fontsize=15, fontweight="bold")
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_vpi_mechanisms(runs: Dict[str, Dict[str, Any]], path: Path) -> None:
    numeric, textual = runs["numeric"], runs["textual"]
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)

    batches = numeric["log"]["vpi_batches"]
    if batches:
        x = [row["sequence"] for row in batches]
        axes[0, 0].plot(x, [row.get("memory_candidates", 0) for row in batches], label="Candidates", color="#88949A")
        axes[0, 0].plot(x, [row.get("written", 0) for row in batches], label="Written", color=COLORS["numeric"])
        axes[0, 0].plot(x, [row.get("rejected_by_advantage", 0) + row.get("rejected_by_value", 0) for row in batches], label="Rejected", color=COLORS["bad"])
        axes[0, 0].legend(frameon=False)
    else:
        axes[0, 0].text(0.5, 0.5, "Waiting for numeric VPI batches", ha="center", va="center")
    configure_axes(axes[0, 0], "Value VPI: Scalar-Memory Filtering", "Memories / batch")
    axes[0, 0].set_xlabel("Completed mini-batch")

    value = numeric["numeric_value"]
    running = value["running_brier"]
    if running:
        axes[0, 1].plot(range(1, len(running) + 1), running, color=COLORS["numeric"])
        axes[0, 1].axhline(0.25, linestyle="--", color="#777", linewidth=1, label="0.25 reference")
        axes[0, 1].legend(frameon=False)
    else:
        axes[0, 1].text(0.5, 0.5, "Waiting for retrieval outcomes", ha="center", va="center")
    configure_axes(axes[0, 1], "Value VPI: Running Brier Score", "Lower is better")
    axes[0, 1].set_xlabel("Retrieved-memory outcome")

    text_summary = textual["prompt_summary"]
    call_order = [
        "textual_value_estimate",
        "textual_memory_rerank",
        "textual_td_error",
        "textual_backprop_gradient",
        "textgrad_optimizer",
    ]
    counts = text_summary["prompt_counts"]
    labels = [name.replace("textual_", "").replace("_", " ") for name in call_order]
    axes[1, 0].barh(
        labels,
        [counts.get(name, 0) for name in call_order],
        color=COLORS["textual"],
    )
    axes[1, 0].text(
        0.98,
        0.02,
        "Successful critic updates: "
        f"{text_summary['critic_update_events']} "
        f"({text_summary['critic_update_source']})",
        ha="right",
        va="bottom",
        transform=axes[1, 0].transAxes,
        fontsize=8,
        color="#465057",
    )
    configure_axes(axes[1, 0], "Text VPI: Critic and Rerank Calls")
    axes[1, 0].set_xlabel("Completed calls")

    numeric_updates = numeric["prompt_summary"]["updates_by_region"]
    textual_updates = text_summary["updates_by_region"]
    regions = sorted(set(numeric_updates) | set(textual_updates))
    if regions:
        x = np.arange(len(regions))
        axes[1, 1].bar(x - 0.18, [numeric_updates.get(region, 0) for region in regions], 0.35, label="Value VPI", color=COLORS["numeric"])
        axes[1, 1].bar(x + 0.18, [textual_updates.get(region, 0) for region in regions], 0.35, label="Text VPI", color=COLORS["textual"])
        axes[1, 1].set_xticks(x, [str(region) for region in regions])
        axes[1, 1].legend(frameon=False)
    else:
        axes[1, 1].text(0.5, 0.5, "Critic updates begin after batch 5", ha="center", va="center")
    configure_axes(
        axes[1, 1],
        "Regional Critic Evolution",
        "Successful region-level updates",
    )
    axes[1, 1].set_xlabel("Region")
    fig.suptitle("What Changes Between the Two VPI Mechanisms", fontsize=15, fontweight="bold")
    fig.savefig(path, dpi=180)
    plt.close(fig)


def draw_box(ax: plt.Axes, xy: Tuple[float, float], text: str, color: str, width: float = 0.25) -> None:
    box = FancyBboxPatch(
        xy, width, 0.18, boxstyle="round,pad=0.012,rounding_size=0.012",
        linewidth=1.2, edgecolor=color, facecolor="#FFFFFF",
    )
    ax.add_patch(box)
    ax.text(xy[0] + width / 2, xy[1] + 0.09, text, ha="center", va="center", fontsize=9, wrap=True)


def arrow(ax: plt.Axes, start: Tuple[float, float], end: Tuple[float, float], color: str) -> None:
    ax.annotate("", xy=end, xytext=start, arrowprops={"arrowstyle": "->", "color": color, "lw": 1.4})


def plot_retrieval_flow(text_summary: Dict[str, Any], path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), constrained_layout=True)
    panels = [
        ("RAG", COLORS["rag"], ["Task", "Embedding similarity\ntop-k", "Memory text\nto actor"]),
        ("Value VPI", COLORS["numeric"], ["Task", "Similarity +\nscalar q_value", "Filtered memory\nto actor"]),
        ("Text VPI", COLORS["textual"], ["Task", "Embedding top-8", "LLM rerank with\nfull textual values", "Top-3 memory text\nto actor"]),
    ]
    for ax, (title, color, nodes) in zip(axes, panels):
        ax.set_axis_off()
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_title(title, loc="left", fontsize=13, fontweight="bold", color=color)
        count = len(nodes)
        positions = np.linspace(0.78, 0.12, count)
        for idx, (label, y) in enumerate(zip(nodes, positions)):
            draw_box(ax, (0.37, y), label, color)
            if idx:
                arrow(ax, (0.495, positions[idx - 1]), (0.495, y + 0.18), color)
        if title == "Text VPI":
            event_note = (
                f"Observed: {text_summary['rerank_events']} reranks, "
                f"{text_summary['rerank_candidates']} candidates -> "
                f"{text_summary['rerank_selected']} selected"
            )
            ax.text(0.5, 0.015, event_note, ha="center", va="bottom", fontsize=8, color="#465057")
    fig.suptitle("Retrieval Is the Main Behavioral Difference", fontsize=15, fontweight="bold")
    fig.savefig(path, dpi=180)
    plt.close(fig)


def scalar(value: Any, digits: int = 3) -> str:
    if value is None:
        return "pending"
    if isinstance(value, float):
        if math.isnan(value):
            return "pending"
        return f"{value:.{digits}f}"
    return str(value)


def latest_metric(run: Dict[str, Any]) -> Dict[str, Any]:
    if run["metrics"]:
        return run["metrics"][-1]
    return run["snapshot_epochs"][-1] if run["snapshot_epochs"] else {}


def run_summary(name: str, run: Dict[str, Any]) -> Dict[str, Any]:
    metric = latest_metric(run)
    tokens = run["log"]["tokens"]
    memory = run["log"]["vpi_batches"]
    return {
        "label": LABELS[name],
        "result_dir": str(run["dir"]),
        "progress": run["log"].get("current"),
        "latest_accuracy": metric.get("accuracy", metric.get("success_rate")),
        "latest_memory_count": memory[-1].get("memory_count") if memory else (
            run["snapshot_memory"][-1].get("memory_count") if run["snapshot_memory"] else None
        ),
        "latest_llm_tokens": tokens[-1]["tokens"] if tokens else None,
        "completed_batches": len(run["log"]["batch_seconds"]),
        "detected_errors": len(run["log"]["errors"]),
        "context_overflows": run["log"]["context_overflows"],
    }


def write_html(output: Path, summary: Dict[str, Any]) -> None:
    cards = []
    for name in ("rag", "numeric", "textual"):
        item = summary["runs"][name]
        progress = item["progress"] or {}
        value = "pending" if not progress else f"epoch {progress['epoch']}, batch {progress['batch']}/{progress['total_batches']}"
        cards.append((f"{item['label']} progress", value))
        cards.append((f"{item['label']} accuracy", scalar(item["latest_accuracy"])))
        cards.append((f"{item['label']} chat tokens", scalar(item["latest_llm_tokens"] / 1_000_000 if item["latest_llm_tokens"] else None, 2) + " M"))
    cards.extend([
        (
            "Value VPI critic updates",
            str(summary["numeric"]["critic_update_events"]),
        ),
        (
            "Text VPI critic updates",
            str(summary["textual"]["critic_update_events"]),
        ),
        ("Numeric retrieval outcomes", str(summary["numeric_value"]["retrieval_events"])),
        ("Text rerank events", str(summary["textual"]["rerank_events"])),
        ("Text packet median", scalar(summary["textual"]["packet_median_chars"], 0) + " chars"),
    ])
    textual_overflows = summary["runs"]["textual"]["context_overflows"]
    if textual_overflows:
        latest = textual_overflows[-1]
        cards.append(
            (
                "Text VPI context overflow",
                f"{len(textual_overflows)} event: {latest['input_tokens']:,} / {latest['context_tokens']:,} tokens",
            )
        )
    card_html = "".join(
        f'<div class="metric"><span>{html.escape(label)}</span><strong>{html.escape(value)}</strong></div>'
        for label, value in cards
    )
    sections = "".join(
        f'<section><h2>{html.escape(title)}</h2><img data-live-src="{filename}" src="{filename}" alt="{html.escape(title)}"></section>'
        for title, filename in (
            ("Experiment Overview", "overview.png"),
            ("VPI Mechanism Diagnostics", "vpi_mechanisms.png"),
            ("Retrieval Data Flow", "retrieval_flow.png"),
        )
    )
    warning_style = "" if textual_overflows else "display:none"
    warning_text = ""
    if textual_overflows:
        latest = textual_overflows[-1]
        warning_text = (
            "Text VPI retained complete inputs and hit "
            f"{len(textual_overflows)} context-overflow event(s). Latest: "
            f"{latest['input_tokens']:,} input tokens / {latest['context_tokens']:,} context tokens. "
            "The affected critic update did not apply."
        )
    dashboard = f"""<!doctype html>
<html><head><meta charset="utf-8"><title>LLB OS Three-Way Comparison</title>
<style>
body{{font-family:Arial,sans-serif;margin:0;background:#F3F5F6;color:#1F2529}}
header{{background:#173B46;color:#FFF;padding:24px 5vw}} header h1{{margin:0;font-size:25px}} header p{{margin:8px 0 0}}
main{{max-width:1360px;margin:auto;padding:24px}} .live{{font-size:12px;color:#D7ECE2}}
.metrics{{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin-bottom:22px}}
.metric{{background:#FFF;border:1px solid #DCE1E4;padding:14px;border-radius:6px;min-height:52px}}
.metric span{{display:block;color:#687178;font-size:12px;margin-bottom:7px}} .metric strong{{font-size:17px}}
section{{background:#FFF;border:1px solid #DCE1E4;margin:14px 0;padding:16px;border-radius:6px}}
section h2{{font-size:17px;margin:0 0 12px}} img{{display:block;width:100%;height:auto}}
.warning{{background:#FFF2E8;color:#7A3215;border-left:3px solid #C85A28;padding:9px 12px;font-size:13px}}
@media(max-width:900px){{.metrics{{grid-template-columns:repeat(2,1fr)}}}}
</style></head><body>
<header><h1>LLB OS: RAG vs Value VPI vs Text VPI</h1><p>Same 350 OS tasks, seed 42, independent memory stores</p>
<p class="live">Live report. Updated <span id="updated-at">{summary['generated_at']}</span></p></header>
<main><p id="context-warning" class="warning" style="{warning_style}">{html.escape(warning_text)}</p><div class="metrics">{card_html}</div>{sections}</main>
<script>
function updateContextWarning(data) {{
  const events = (data.runs && data.runs.textual && data.runs.textual.context_overflows) || [];
  const node = document.getElementById('context-warning');
  if (!events.length) {{ node.style.display = 'none'; return; }}
  const latest = events[events.length - 1];
  node.textContent = `Text VPI retained complete inputs and hit ${{events.length}} context-overflow event(s). Latest: ${{latest.input_tokens.toLocaleString()}} input tokens / ${{latest.context_tokens.toLocaleString()}} context tokens. The affected critic update did not apply.`;
  node.style.display = 'block';
}}
async function refresh() {{
  try {{
    const response = await fetch(`summary.json?t=${{Date.now()}}`, {{cache: 'no-store'}});
    if (!response.ok) return;
    const data = await response.json();
    document.getElementById('updated-at').textContent = data.generated_at;
    updateContextWarning(data);
    document.querySelectorAll('img[data-live-src]').forEach(img => {{ img.src = `${{img.dataset.liveSrc}}?t=${{Date.now()}}`; }});
  }} catch (_) {{}}
}}
setInterval(refresh, 30000); refresh();
</script></body></html>"""
    (output / "index.html").write_text(dashboard, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a three-way LLB OS report")
    parser.add_argument("--rag-log", type=Path, required=True)
    parser.add_argument("--numeric-log", type=Path, required=True)
    parser.add_argument("--textual-log", type=Path, required=True)
    parser.add_argument("--rag-dir", type=Path, required=True)
    parser.add_argument("--numeric-dir", type=Path, required=True)
    parser.add_argument("--textual-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tasks-per-epoch", type=int, default=350)
    parser.add_argument("--batches-per-epoch", type=int, default=44)
    args = parser.parse_args()

    runs: Dict[str, Dict[str, Any]] = {}
    for key, log_path, result_dir in (
        ("rag", args.rag_log, args.rag_dir),
        ("numeric", args.numeric_log, args.numeric_dir),
        ("textual", args.textual_log, args.textual_dir),
    ):
        runs[key] = {
            "dir": result_dir,
            "log": parse_log(log_path),
            "metrics": parse_metrics(result_dir / "metrics.jsonl"),
            "snapshot_epochs": snapshot_epoch_metrics(result_dir, args.tasks_per_epoch),
            "snapshot_memory": snapshot_memory_points(result_dir),
            "prompt_summary": summarize_prompts(result_dir, key),
        }
    runs["numeric"]["numeric_value"] = numeric_value_summary(args.numeric_dir)

    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    plot_overview(runs, output / "overview.png", args.batches_per_epoch)
    plot_vpi_mechanisms(runs, output / "vpi_mechanisms.png")
    plot_retrieval_flow(runs["textual"]["prompt_summary"], output / "retrieval_flow.png")

    summary = {
        "generated_at": datetime.now().isoformat(),
        "runs": {key: run_summary(key, run) for key, run in runs.items()},
        "numeric_value": runs["numeric"]["numeric_value"],
        "numeric": runs["numeric"]["prompt_summary"],
        "textual": runs["textual"]["prompt_summary"],
        "note": (
            "Online metrics describe repeated-task adaptation. Use frozen checkpoint "
            "evaluation for final generalization claims."
        ),
    }
    (output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_html(output, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
