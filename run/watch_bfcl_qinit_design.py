#!/usr/bin/env python3
"""Continuously validate shared BFCL Q-init epochs and emit design alerts."""

from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path("/inspire/hdd/project/multi-agent/liaojunwei-p-liaojunwei/haotin/memrl2")
LOG_DIR = ROOT / "logs/bfcl-qinit-ablation-20260725"
COMPARISON = LOG_DIR / "formal_epoch_comparison.json"
STATUS = LOG_DIR / "formal_design_status.json"
ALERT = LOG_DIR / "formal_design_alerts.out"
RUNS = {
    "qinit0": ROOT / "results/bfcl-qinit-ablation-20260725/qinit0/exp_bfcl_memrl_mean_qinit0_qwen35_seed42_20260725_20260724-195312",
    "qinit05": ROOT / "results/bfcl-qinit-ablation-20260725/qinit05/exp_bfcl_memrl_mean_qinit05_qwen35_seed42_20260725_20260724-195312",
}
LOGS = {name: LOG_DIR / f"{name}_formal.out" for name in RUNS}


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def alive(pid_file: Path) -> bool:
    try:
        os.kill(int(pid_file.read_text().strip()), 0)
    except (OSError, ValueError):
        return False
    return True


def stop_invalid_runs(status: dict) -> None:
    """Stop only these BFCL runs after a confirmed paired-design violation."""
    if status.get("status") != "ALERT":
        return
    for name in RUNS:
        pid_file = LOG_DIR / f"{name}_formal.pid"
        try:
            pid = int(pid_file.read_text().strip())
            cmdline = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ")
            if b"run/run_bfcl.py" not in cmdline or b"qinit" not in cmdline:
                raise RuntimeError(f"refusing unexpected pid {pid}: {cmdline!r}")
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            continue
        except Exception as exc:
            with ALERT.open("a", encoding="utf-8") as handle:
                handle.write(f"{now()} FAIL_FAST_ERROR {name}: {exc}\n")


def run_audit() -> dict:
    python = "/inspire/hdd/project/multi-agent/liaojunwei-p-liaojunwei/haotin/.venvs/memrl2/bin/python"
    subprocess.run(
        [
            python, str(ROOT / "run/audit_bfcl_qinit_ablation.py"),
            "--qinit0", str(RUNS["qinit0"]),
            "--qinit05", str(RUNS["qinit05"]),
            "--qinit0-log", str(LOG_DIR / "qinit0_formal.out"),
            "--qinit05-log", str(LOG_DIR / "qinit05_formal.out"),
            "--output", str(COMPARISON),
        ],
        cwd=ROOT,
        check=True,
        stdout=subprocess.DEVNULL,
    )
    return json.loads(COMPARISON.read_text(encoding="utf-8"))


def completed_log_batches(log_path: Path) -> tuple[int | None, dict[int, set[str]]]:
    text = log_path.read_text(encoding="utf-8", errors="replace")
    epoch_matches = list(re.finditer(r"=== Epoch (\d+)/20 ===", text))
    if not epoch_matches:
        return None, {}
    epoch_number = int(epoch_matches[-1].group(1))
    current = text[epoch_matches[-1].start():]
    starts = list(re.finditer(r"Mini-batch (\d+)/17", current))
    batches: dict[int, set[str]] = {}
    for index, match in enumerate(starts):
        end = starts[index + 1].start() if index + 1 < len(starts) else len(current)
        task_ids = re.findall(
            r"\[Task\] ([^:]+): (?:PASS|FAIL)",
            current[match.end():end],
        )
        expected_count = 16 if int(match.group(1)) == 17 else 24
        if len(task_ids) == expected_count and len(set(task_ids)) == expected_count:
            batches[int(match.group(1))] = set(task_ids)
    return epoch_number, batches


def partial_epoch_status() -> dict:
    zero_epoch, zero_batches = completed_log_batches(LOGS["qinit0"])
    half_epoch, half_batches = completed_log_batches(LOGS["qinit05"])
    shared_batches = sorted(set(zero_batches) & set(half_batches)) if zero_epoch == half_epoch else []
    exact = [batch for batch in shared_batches if zero_batches[batch] == half_batches[batch]]
    mismatched = [batch for batch in shared_batches if zero_batches[batch] != half_batches[batch]]
    return {
        "epoch_number": zero_epoch if zero_epoch == half_epoch else None,
        "qinit0_epoch_number": zero_epoch,
        "qinit05_epoch_number": half_epoch,
        "qinit0_complete_batches": sorted(zero_batches),
        "qinit05_complete_batches": sorted(half_batches),
        "shared_complete_batches": shared_batches,
        "exact_batch_count": len(exact),
        "mismatched_batches": mismatched,
        "status": "ALERT" if mismatched else "OK",
    }


def classify(report: dict) -> dict:
    epochs = []
    for item in report.get("epochs", []):
        comp = item.get("comparison", {})
        reasons = []
        if comp.get("task_id_jaccard") != 1.0:
            reasons.append("task_id_mismatch")
        if comp.get("task_batch_exact_rate") != 1.0:
            reasons.append("batch_membership_mismatch")
        if comp.get("retrieval_source_missing_id_count", 0) != 0:
            reasons.append("missing_retrieval_source_ids")
        epochs.append({
            "epoch_index": item.get("epoch_index"),
            "status": "ALERT" if reasons else "OK",
            "reasons": reasons,
            "task_id_jaccard": comp.get("task_id_jaccard"),
            "task_batch_exact_rate": comp.get("task_batch_exact_rate"),
            "task_batch_mean_jaccard": comp.get("task_batch_mean_jaccard"),
        })
    partial = partial_epoch_status()
    return {
        "checked_at": now(),
        "status": "ALERT" if (
            any(item["status"] == "ALERT" for item in epochs)
            or partial["status"] == "ALERT"
        ) else "OK",
        "shared_complete_epochs": report.get("shared_complete_epochs", []),
        "epochs": epochs,
        "partial_epoch": partial,
    }


def main() -> None:
    previous = None
    while True:
        try:
            status = classify(run_audit())
            STATUS.write_text(json.dumps(status, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            signature = json.dumps({
                "status": status["status"],
                "epochs": status["epochs"],
                "partial_epoch": status["partial_epoch"],
            }, sort_keys=True)
            if signature != previous:
                with ALERT.open("a", encoding="utf-8") as handle:
                    handle.write(f"{status['checked_at']} {status['status']} shared={status['shared_complete_epochs']}\n")
                    for epoch in status["epochs"]:
                        handle.write(json.dumps(epoch, sort_keys=True) + "\n")
                    handle.write(json.dumps(status["partial_epoch"], sort_keys=True) + "\n")
                previous = signature
            stop_invalid_runs(status)
        except Exception as exc:
            with ALERT.open("a", encoding="utf-8") as handle:
                handle.write(f"{now()} WATCHER_ERROR {type(exc).__name__}: {exc}\n")
        if not any(alive(LOG_DIR / f"{name}_formal.pid") for name in RUNS):
            break
        time.sleep(300)


if __name__ == "__main__":
    main()
