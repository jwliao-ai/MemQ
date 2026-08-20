#!/usr/bin/env python3
"""Continuously validate completed BFCL Q-init checkpoint contents."""

from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


ROOT = Path("/inspire/hdd/project/multi-agent/liaojunwei-p-liaojunwei/haotin/memrl2")
LOG_DIR = ROOT / "logs/bfcl-qinit-ablation-20260725"
RUNS = {
    "qinit0": ROOT / "results/bfcl-qinit-ablation-20260725/qinit0/exp_bfcl_memrl_mean_qinit0_qwen35_seed42_20260725_20260724-195312",
    "qinit05": ROOT / "results/bfcl-qinit-ablation-20260725/qinit05/exp_bfcl_memrl_mean_qinit05_qwen35_seed42_20260725_20260724-195312",
}
OUTPUT = LOG_DIR / "formal_checkpoint_status.json"


def alive(name: str) -> bool:
    try:
        pid = int((LOG_DIR / f"{name}_formal.pid").read_text().strip())
        os.kill(pid, 0)
        return True
    except (OSError, ValueError):
        return False


def audit_snapshot(path: Path, epoch: int) -> dict[str, object]:
    required = ("snapshot_meta.json", "runner_metrics.json", "payloads.json", "vectors.npy")
    missing = [name for name in required if not (path / name).is_file()]
    if missing:
        return {"status": "PENDING", "missing": missing}
    problems: list[str] = []
    try:
        meta = json.loads((path / "snapshot_meta.json").read_text())
        metrics = json.loads((path / "runner_metrics.json").read_text())
        json.loads((path / "payloads.json").read_text())
        vectors = np.load(path / "vectors.npy", mmap_mode="r")
        rows = metrics.get("results_log", [])
        epoch_rows = [row for row in rows if int(row.get("epoch", -1)) == epoch]
        expected = (epoch + 1) * 400
        if int(meta.get("checkpoint_id", -1)) != epoch:
            problems.append("checkpoint_id_mismatch")
        if len(rows) != expected:
            problems.append(f"cumulative_rows:{len(rows)}!=expected:{expected}")
        if len(epoch_rows) != 400:
            problems.append(f"epoch_rows:{len(epoch_rows)}!=400")
        if tuple(vectors.shape) != (expected, 4096):
            problems.append(f"vectors_shape:{tuple(vectors.shape)}!=expected:{(expected, 4096)}")
    except Exception as exc:
        problems.append(f"parse_error:{type(exc).__name__}:{exc}")
    return {"status": "ALERT" if problems else "OK", "problems": problems}


def audit() -> dict[str, object]:
    runs: dict[str, object] = {}
    overall = "OK"
    for name, run in RUNS.items():
        snapshots: dict[str, object] = {}
        parent = run / "snapshot"
        for path in sorted(parent.glob("*"), key=lambda item: int(item.name)):
            if path.is_dir() and path.name.isdigit():
                result = audit_snapshot(path, int(path.name))
                snapshots[path.name] = result
                if result["status"] == "ALERT":
                    overall = "ALERT"
        runs[name] = {"alive": alive(name), "snapshots": snapshots}
    return {
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "status": overall,
        "runs": runs,
    }


def main() -> None:
    while True:
        report = audit()
        OUTPUT.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
        print(json.dumps(report, sort_keys=True), flush=True)
        if not any(alive(name) for name in RUNS):
            break
        time.sleep(300)


if __name__ == "__main__":
    main()
