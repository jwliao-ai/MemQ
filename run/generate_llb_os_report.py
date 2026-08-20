from __future__ import annotations

import argparse
import csv
import difflib
import html
import json
import math
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


TIMESTAMP = r"(?P<ts>\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d{3})"
EPOCH_STATS = re.compile(
    TIMESTAMP
    + r".*Epoch (?P<epoch>\d+) Training Stats: Success Rate=(?P<success>[\d.]+)%, "
    + r"Avg Steps=(?P<steps>[\d.]+), Progress Rate/Step=(?P<progress>[\d.]+)"
)
CUMULATIVE = re.compile(
    TIMESTAMP + r".*Epoch (?P<epoch>\d+) Cumulative Success Rate: (?P<value>[\d.]+)%"
)
BATCH_START = re.compile(
    TIMESTAMP + r".*Processing mini-batch (?P<batch>\d+)/(?P<total>\d+) in epoch (?P<epoch>\d+)"
)
BATCH_DONE = re.compile(TIMESTAMP + r".*Mini-batch (?P<batch>\d+) memory update complete")
VPI_STATS = re.compile(r"\[VPI\] Mini-batch stats: (?P<payload>\{.*\})")
TOKEN_TOTAL = re.compile(r"LLM Total Tokens:\s+(?P<value>\d+)")

COLORS = {
    "vpi": "#176B87",
    "rag": "#D45B38",
    "neutral": "#72777D",
    "good": "#2E8B57",
    "bad": "#B33A3A",
}


def parse_ts(value: str) -> datetime:
    return datetime.strptime(value, "%Y-%m-%d %H:%M:%S,%f")


def iter_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    if not path.exists():
        return
    with path.open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            try:
                value = json.loads(line)
            except (json.JSONDecodeError, OSError):
                continue
            if isinstance(value, dict):
                yield value


def parse_log(path: Path) -> Dict[str, Any]:
    result: Dict[str, Any] = {
        "epochs": {},
        "batch_seconds": [],
        "vpi_batches": [],
        "latest_tokens": None,
        "errors": [],
    }
    if not path.exists():
        return result

    starts: Dict[Tuple[int, int], datetime] = {}
    current_epoch: Optional[int] = None
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if " - ERROR - " in line or line.startswith("Traceback (most recent call last):"):
            result["errors"].append(line[-500:])
        match = EPOCH_STATS.search(line)
        if match:
            epoch = int(match.group("epoch"))
            current_epoch = epoch
            result["epochs"].setdefault(epoch, {}).update({
                "success_rate": float(match.group("success")) / 100.0,
                "avg_steps": float(match.group("steps")),
                "progress_per_step": float(match.group("progress")),
            })
            continue
        match = CUMULATIVE.search(line)
        if match:
            epoch = int(match.group("epoch"))
            result["epochs"].setdefault(epoch, {})["cumulative_success"] = (
                float(match.group("value")) / 100.0
            )
            continue
        match = BATCH_START.search(line)
        if match:
            current_epoch = int(match.group("epoch"))
            starts[(current_epoch, int(match.group("batch")))] = parse_ts(match.group("ts"))
            result["current"] = {
                "epoch": current_epoch,
                "batch": int(match.group("batch")),
                "total_batches": int(match.group("total")),
            }
            continue
        match = BATCH_DONE.search(line)
        if match and current_epoch is not None:
            batch = int(match.group("batch"))
            start = starts.get((current_epoch, batch))
            if start is not None:
                result["batch_seconds"].append({
                    "epoch": current_epoch,
                    "batch": batch,
                    "seconds": (parse_ts(match.group("ts")) - start).total_seconds(),
                })
            continue
        match = VPI_STATS.search(line)
        if match:
            try:
                result["vpi_batches"].append(
                    json.loads(match.group("payload").replace("'", '"').replace("None", "null"))
                )
            except json.JSONDecodeError:
                pass
            continue
        match = TOKEN_TOTAL.search(line)
        if match:
            result["latest_tokens"] = int(match.group("value"))
    return result


def session_outcome(item: Dict[str, Any]) -> bool:
    record = item.get("evaluation_record") or {}
    return str(record.get("outcome", "")).lower() == "correct"


def load_epoch_outcomes(result_dir: Path, tasks_per_epoch: int) -> Dict[int, Dict[str, bool]]:
    snapshots = result_dir / "snapshot"
    output: Dict[int, Dict[str, bool]] = {}
    if not snapshots.exists():
        return output
    for child in snapshots.iterdir():
        if not child.is_dir() or not child.name.isdigit():
            continue
        epoch = int(child.name)
        metrics_path = child / "runner_metrics.json"
        if not metrics_path.exists():
            continue
        try:
            items = json.loads(metrics_path.read_text(encoding="utf-8")).get(
                "all_session_partials", []
            )
        except (json.JSONDecodeError, OSError):
            continue
        start = max(0, (epoch - 1) * tasks_per_epoch)
        current = items[start : start + tasks_per_epoch]
        output[epoch] = {
            str(item.get("sample_index")): session_outcome(item)
            for item in current
            if item.get("sample_index") is not None
        }
    return output


def paired_rows(
    vpi: Dict[int, Dict[str, bool]],
    rag: Dict[int, Dict[str, bool]],
) -> List[Dict[str, Any]]:
    rows = []
    for epoch in sorted(set(vpi) & set(rag)):
        ids = sorted(set(vpi[epoch]) & set(rag[epoch]))
        counts = Counter()
        for task_id in ids:
            left, right = vpi[epoch][task_id], rag[epoch][task_id]
            if left and right:
                counts["both"] += 1
            elif left:
                counts["vpi_only"] += 1
            elif right:
                counts["rag_only"] += 1
            else:
                counts["neither"] += 1
        rows.append({"epoch": epoch, "n": len(ids), **counts})
    return rows


def exact_mcnemar(vpi_only: int, rag_only: int) -> Optional[float]:
    discordant = vpi_only + rag_only
    if discordant == 0:
        return None
    smaller = min(vpi_only, rag_only)
    tail = sum(math.comb(discordant, k) for k in range(smaller + 1)) / (2 ** discordant)
    return min(1.0, 2.0 * tail)


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = sorted({key for row in rows for key in row})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def configure_axes(ax: plt.Axes, title: str, ylabel: str = "") -> None:
    ax.set_title(title, loc="left", fontsize=11, fontweight="semibold")
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", color="#D9DEE3", linewidth=0.7, alpha=0.8)
    ax.spines[["top", "right"]].set_visible(False)


def plot_performance(vpi: Dict[str, Any], rag: Dict[str, Any], path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5), constrained_layout=True)
    for name, data in (("VPI", vpi), ("RAG", rag)):
        color = COLORS[name.lower()]
        epochs = sorted(data["epochs"])
        axes[0, 0].plot(
            epochs,
            [data["epochs"][e].get("success_rate", np.nan) for e in epochs],
            marker="o", label=name, color=color,
        )
        axes[0, 1].plot(
            epochs,
            [data["epochs"][e].get("cumulative_success", np.nan) for e in epochs],
            marker="o", label=name, color=color,
        )
        axes[1, 0].plot(
            epochs,
            [data["epochs"][e].get("avg_steps", np.nan) for e in epochs],
            marker="o", label=name, color=color,
        )
        durations = [item["seconds"] for item in data["batch_seconds"]]
        if durations:
            axes[1, 1].plot(
                range(1, len(durations) + 1), durations,
                label=name, color=color, alpha=0.85,
            )
    configure_axes(axes[0, 0], "Per-Epoch Success", "Success rate")
    configure_axes(axes[0, 1], "Cumulative Unique Tasks Solved", "Fraction of 350")
    configure_axes(axes[1, 0], "Interaction Efficiency", "Average steps")
    configure_axes(axes[1, 1], "Wall-Clock Cost", "Seconds per mini-batch")
    for ax in axes.flat:
        ax.set_xlabel("Epoch" if ax is not axes[1, 1] else "Completed mini-batch")
        ax.legend(frameon=False)
    fig.suptitle("LLB OS: VPI vs RAG", fontsize=15, fontweight="bold")
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_paired(rows: List[Dict[str, Any]], path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.7), constrained_layout=True)
    if not rows:
        for ax in axes:
            ax.axis("off")
        axes[0].text(0.5, 0.5, "Paired results unlock after both epoch-1 checkpoints exist.",
                     ha="center", va="center", fontsize=12)
    else:
        epochs = [row["epoch"] for row in rows]
        bottoms = np.zeros(len(rows))
        for key, label, color in (
            ("both", "Both solve", "#679C76"),
            ("vpi_only", "VPI only", COLORS["vpi"]),
            ("rag_only", "RAG only", COLORS["rag"]),
            ("neither", "Neither", "#AEB4BA"),
        ):
            values = np.array([row.get(key, 0) / max(1, row["n"]) for row in rows])
            axes[0].bar(epochs, values, bottom=bottoms, label=label, color=color)
            bottoms += values
        net = [row.get("vpi_only", 0) - row.get("rag_only", 0) for row in rows]
        axes[1].bar(
            epochs, net,
            color=[COLORS["good"] if value >= 0 else COLORS["bad"] for value in net],
        )
        axes[1].axhline(0, color="#444", linewidth=0.8)
        configure_axes(axes[0], "Paired Outcome Composition", "Fraction of paired tasks")
        configure_axes(axes[1], "Net Paired Wins", "VPI-only minus RAG-only")
        axes[0].legend(frameon=False, ncol=2)
        for ax in axes:
            ax.set_xlabel("Epoch")
    fig.suptitle("Same-Task Comparison", fontsize=15, fontweight="bold")
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_value_quality(vpi_dir: Path, path: Path) -> Dict[str, Any]:
    events = list(iter_jsonl(vpi_dir / "vpi" / "retrieval_outcomes.jsonl"))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.7), constrained_layout=True)
    summary: Dict[str, Any] = {"count": len(events), "brier": None}
    if not events:
        for ax in axes:
            ax.axis("off")
        axes[0].text(0.5, 0.5, "No retrieval outcomes yet.", ha="center", va="center")
    else:
        pred = np.asarray([float(x["predicted_value"]) for x in events])
        obs = np.asarray([float(x["outcome"]) for x in events])
        summary["brier"] = float(np.mean((pred - obs) ** 2))
        bins = np.linspace(0, 1, 6)
        centers, empirical, sizes = [], [], []
        for low, high in zip(bins[:-1], bins[1:]):
            mask = (pred >= low) & (pred <= high if high == 1 else pred < high)
            if mask.any():
                centers.append(float(pred[mask].mean()))
                empirical.append(float(obs[mask].mean()))
                sizes.append(int(mask.sum()))
        axes[0].plot([0, 1], [0, 1], linestyle="--", color="#777", label="Ideal")
        axes[0].plot(centers, empirical, marker="o", color=COLORS["vpi"], label="Observed")
        for x, y, n in zip(centers, empirical, sizes):
            axes[0].annotate(f"n={n}", (x, y), xytext=(4, 5), textcoords="offset points", fontsize=8)
        running = np.cumsum((pred - obs) ** 2) / np.arange(1, len(events) + 1)
        axes[1].plot(range(1, len(events) + 1), running, color=COLORS["vpi"])
        configure_axes(axes[0], "Value Calibration", "Observed downstream success")
        configure_axes(axes[1], "Running Brier Score", "Lower is better")
        axes[0].set_xlabel("Critic memory value")
        axes[1].set_xlabel("Retrieval event")
        axes[0].legend(frameon=False)
    fig.suptitle("Does Critic Value Predict Memory Utility?", fontsize=15, fontweight="bold")
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return summary


def plot_critic(vpi_dir: Path, path: Path) -> Dict[str, Any]:
    prompt_events = list(iter_jsonl(vpi_dir / "vpi" / "critic_prompts.jsonl"))
    evolution = list(iter_jsonl(vpi_dir / "vpi" / "critic_evolution.jsonl"))
    prompt_counts = Counter(str(x.get("prompt_type")) for x in prompt_events)
    region_counts = Counter(int(x.get("region_id", -1)) for x in evolution)
    edit_ratios = []
    for item in evolution:
        before = str(item.get("criterion_before", ""))
        after = str(item.get("criterion_after", ""))
        similarity = difflib.SequenceMatcher(None, before, after).ratio()
        edit_ratios.append(1.0 - similarity)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.7), constrained_layout=True)
    labels = sorted(prompt_counts)
    axes[0].barh(labels, [prompt_counts[x] for x in labels], color=COLORS["neutral"])
    configure_axes(axes[0], "Critic Call Mix", "")
    regions = sorted(region_counts)
    axes[1].bar(regions, [region_counts[x] for x in regions], color=COLORS["vpi"])
    configure_axes(axes[1], "Updates by Region", "TextGrad updates")
    axes[1].set_xlabel("Region")
    axes[2].plot(range(1, len(edit_ratios) + 1), edit_ratios, marker="o", color=COLORS["vpi"])
    configure_axes(axes[2], "Criterion Edit Magnitude", "1 - text similarity")
    axes[2].set_xlabel("Update sequence")
    fig.suptitle("Critic Evolution Audit", fontsize=15, fontweight="bold")
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return {
        "prompt_counts": dict(prompt_counts),
        "critic_updates": len(evolution),
        "regions_updated": len(region_counts),
        "mean_edit_magnitude": float(np.mean(edit_ratios)) if edit_ratios else None,
    }


def newest_result(root: Path, pattern: str) -> Path:
    matches = sorted(root.glob(pattern), key=lambda item: item.stat().st_mtime)
    return matches[-1] if matches else root / "missing"


def scalar(value: Any, digits: int = 3) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "pending"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate LLB OS VPI vs RAG report")
    parser.add_argument("--vpi-log", type=Path, required=True)
    parser.add_argument("--rag-log", type=Path, required=True)
    parser.add_argument("--vpi-dir", type=Path)
    parser.add_argument("--rag-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tasks-per-epoch", type=int, default=350)
    args = parser.parse_args()

    result_root = Path("results/llb")
    vpi_dir = args.vpi_dir or newest_result(result_root, "exp_llb_os_vpi_full_10epoch*")
    rag_dir = args.rag_dir or newest_result(result_root, "exp_llb_os_rag_10epoch_20260711_*")
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)

    vpi_log, rag_log = parse_log(args.vpi_log), parse_log(args.rag_log)
    vpi_outcomes = load_epoch_outcomes(vpi_dir, args.tasks_per_epoch)
    rag_outcomes = load_epoch_outcomes(rag_dir, args.tasks_per_epoch)
    paired = paired_rows(vpi_outcomes, rag_outcomes)
    for row in paired:
        row["net_paired_wins"] = row.get("vpi_only", 0) - row.get("rag_only", 0)
        row["mcnemar_exact_p"] = exact_mcnemar(
            row.get("vpi_only", 0), row.get("rag_only", 0)
        )

    epoch_rows: List[Dict[str, Any]] = []
    for algorithm, data in (("vpi", vpi_log), ("rag", rag_log)):
        for epoch, values in sorted(data["epochs"].items()):
            epoch_rows.append({"algorithm": algorithm, "epoch": epoch, **values})
    write_csv(output / "epoch_metrics.csv", epoch_rows)
    write_csv(output / "paired_metrics.csv", paired)

    plot_performance(vpi_log, rag_log, output / "performance.png")
    plot_paired(paired, output / "paired_comparison.png")
    value_summary = plot_value_quality(vpi_dir, output / "memory_value.png")
    critic_summary = plot_critic(vpi_dir, output / "critic_evolution.png")

    summary = {
        "generated_at": datetime.now().isoformat(),
        "vpi_result_dir": str(vpi_dir),
        "rag_result_dir": str(rag_dir),
        "vpi_progress": vpi_log.get("current"),
        "rag_progress": rag_log.get("current"),
        "vpi_completed_epochs": sorted(vpi_log["epochs"]),
        "rag_completed_epochs": sorted(rag_log["epochs"]),
        "paired_epochs": paired,
        "value_quality": value_summary,
        "critic": critic_summary,
        "vpi_latest_tokens": vpi_log.get("latest_tokens"),
        "rag_latest_tokens": rag_log.get("latest_tokens"),
        "vpi_errors": len(vpi_log["errors"]),
        "rag_errors": len(rag_log["errors"]),
        "evaluation_note": (
            "Online train metrics measure adaptation on repeated tasks. Primary "
            "generalization claims require frozen-checkpoint evaluation on the "
            "fixed 150-task OS validation split."
        ),
    }
    (output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    cards = [
        ("VPI progress", "vpi-progress", scalar(vpi_log.get("current"))),
        ("RAG progress", "rag-progress", scalar(rag_log.get("current"))),
        ("Paired epochs", "paired-epochs", str(len(paired))),
        ("Retrieval events", "retrieval-events", str(value_summary["count"])),
        ("Brier score", "brier-score", scalar(value_summary["brier"])),
        ("Critic updates", "critic-updates", str(critic_summary["critic_updates"])),
        ("Regions updated", "regions-updated", str(critic_summary["regions_updated"])),
        ("Detected errors", "detected-errors", f"VPI {len(vpi_log['errors'])} / RAG {len(rag_log['errors'])}"),
    ]
    card_html = "".join(
        f'<div class="metric"><span>{html.escape(label)}</span><strong id="{element_id}">{html.escape(value)}</strong></div>'
        for label, element_id, value in cards
    )
    image_html = "".join(
        f'<section><h2>{html.escape(title)}</h2><img data-live-src="{filename}" src="{filename}" alt="{html.escape(title)}"></section>'
        for title, filename in (
            ("Performance", "performance.png"),
            ("Paired Comparison", "paired_comparison.png"),
            ("Memory Value", "memory_value.png"),
            ("Critic Evolution", "critic_evolution.png"),
        )
    )
    dashboard = f"""<!doctype html>
<html><head><meta charset="utf-8"><title>LLB OS Experiment Dashboard</title>
<style>
body{{font-family:Arial,sans-serif;margin:0;background:#f3f5f6;color:#1f2529}}
header{{background:#16343f;color:white;padding:24px 5vw}} header p{{margin-bottom:0}} main{{max-width:1320px;margin:auto;padding:24px}}
.live{{display:inline-flex;align-items:center;gap:7px;font-size:12px;background:#245564;padding:5px 9px;border-radius:4px}}
.dot{{width:8px;height:8px;background:#62cf8a;border-radius:50%}}
.metrics{{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin-bottom:22px}}
.metric{{background:white;border:1px solid #dce1e4;padding:14px;border-radius:6px}}
.metric span{{display:block;color:#687178;font-size:12px;margin-bottom:7px}} .metric strong{{font-size:18px}}
section{{background:white;border:1px solid #dce1e4;margin:14px 0;padding:16px;border-radius:6px}}
section h2{{font-size:17px;margin:0 0 12px}} img{{display:block;width:100%;height:auto}}
@media(max-width:800px){{.metrics{{grid-template-columns:repeat(2,1fr)}}}}
</style></head><body><header><h1>LLB OS: VPI vs RAG</h1><p>350 paired tasks, 10 epochs, seed 42</p>
<p><span class="live"><span class="dot"></span><span id="live-status">Live</span></span> Updated <span id="updated-at">{summary['generated_at']}</span></p></header>
<main><div class="metrics">{card_html}</div>{image_html}</main>
<script>
function progress(value) {{
  if (!value) return 'pending';
  return `epoch ${{value.epoch}}, batch ${{value.batch}}/${{value.total_batches}}`;
}}
async function refresh() {{
  try {{
    const response = await fetch(`summary.json?t=${{Date.now()}}`, {{cache: 'no-store'}});
    if (!response.ok) throw new Error(`HTTP ${{response.status}}`);
    const data = await response.json();
    document.getElementById('vpi-progress').textContent = progress(data.vpi_progress);
    document.getElementById('rag-progress').textContent = progress(data.rag_progress);
    document.getElementById('paired-epochs').textContent = data.paired_epochs.length;
    document.getElementById('retrieval-events').textContent = data.value_quality.count;
    document.getElementById('brier-score').textContent = data.value_quality.brier == null ? 'pending' : data.value_quality.brier.toFixed(3);
    document.getElementById('critic-updates').textContent = data.critic.critic_updates;
    document.getElementById('regions-updated').textContent = data.critic.regions_updated;
    document.getElementById('detected-errors').textContent = `VPI ${{data.vpi_errors}} / RAG ${{data.rag_errors}}`;
    document.getElementById('updated-at').textContent = data.generated_at;
    document.getElementById('live-status').textContent = 'Live';
    document.querySelectorAll('img[data-live-src]').forEach(img => {{
      img.src = `${{img.dataset.liveSrc}}?t=${{Date.now()}}`;
    }});
  }} catch (error) {{
    document.getElementById('live-status').textContent = `Disconnected: ${{error.message}}`;
  }}
}}
setInterval(refresh, 30000);
refresh();
</script></body></html>"""
    (output / "index.html").write_text(dashboard, encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
