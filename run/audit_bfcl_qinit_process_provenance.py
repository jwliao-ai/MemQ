#!/usr/bin/env python3
"""Capture evidence that live BFCL processes loaded the registered resume code."""

from __future__ import annotations

import hashlib
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path("/inspire/hdd/project/multi-agent/liaojunwei-p-liaojunwei/haotin/memrl2")
LOG_DIR = ROOT / "logs/bfcl-qinit-ablation-20260725"
RUNNER = ROOT / "memq/run/bfcl_rl_runner.py"
ENTRY = ROOT / "run/run_bfcl.py"
RUNS = {
    "qinit0": {
        "config": ROOT / "configs/bfcl_memrl_mean_qinit0_qwen35_20260725.local.yaml",
        "q_init": 0.0,
    },
    "qinit05": {
        "config": ROOT / "configs/bfcl_memrl_mean_qinit05_qwen35_20260725.local.yaml",
        "q_init": 0.5,
    },
}
OUTPUT = LOG_DIR / "formal_process_provenance.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    files = {"runner": RUNNER, "entry": ENTRY}
    report_runs = {}
    all_ok = True
    for name, spec in RUNS.items():
        pid = int((LOG_DIR / f"{name}_formal.pid").read_text().strip())
        proc = Path(f"/proc/{pid}")
        cmdline = (proc / "cmdline").read_bytes().replace(b"\0", b" ").decode()
        process_start = proc.stat().st_ctime
        config = spec["config"]
        relevant = {**files, "config": config}
        files_precede_process = all(path.stat().st_mtime < process_start for path in relevant.values())
        log = (LOG_DIR / f"{name}_formal.out").read_text(errors="replace")
        resume = log[log.rfind("=== RESUME AFTER DETERMINISTIC SHUFFLE FIX"):]
        q_init = spec["q_init"]
        evidence = {
            "checkpoint_2_loaded": "Checkpoint loaded successfully from epoch 2" in resume,
            "restored_1200_rows": bool(re.search(r"Restored \d+ cum_success_ids, 1200 results_log entries", resume)),
            "start_epoch_3": "start_epoch=3" in resume,
            "epoch_4_started": "=== Epoch 4/20 ===" in resume,
            "q_init_logged": f"q_init_pos={q_init} q_init_neg={q_init}" in resume,
        }
        ok = (
            proc.exists()
            and "run/run_bfcl.py" in cmdline
            and config.name in cmdline
            and files_precede_process
            and all(evidence.values())
        )
        all_ok = all_ok and ok
        report_runs[name] = {
            "status": "PASS" if ok else "FAIL",
            "pid": pid,
            "cmdline": cmdline.strip(),
            "process_start_epoch": process_start,
            "files_precede_process": files_precede_process,
            "evidence": evidence,
            "file_mtimes": {key: path.stat().st_mtime for key, path in relevant.items()},
            "file_sha256": {key: sha256(path) for key, path in relevant.items()},
        }
    report = {
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "status": "PASS" if all_ok else "FAIL",
        "runs": report_runs,
    }
    OUTPUT.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))
    raise SystemExit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
