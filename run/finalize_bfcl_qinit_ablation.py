#!/usr/bin/env python3
"""Wait for both BFCL Q-init runs and emit a strict completion-gate report."""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path("/inspire/hdd/project/multi-agent/liaojunwei-p-liaojunwei/haotin/memrl2")
LOG_DIR = ROOT / "logs/bfcl-qinit-ablation-20260725"
RUNS = {
    "qinit0": ROOT / "results/bfcl-qinit-ablation-20260725/qinit0/exp_bfcl_memrl_mean_qinit0_qwen35_seed42_20260725_20260724-195312",
    "qinit05": ROOT / "results/bfcl-qinit-ablation-20260725/qinit05/exp_bfcl_memrl_mean_qinit05_qwen35_seed42_20260725_20260724-195312",
}
LOGS = {name: LOG_DIR / f"{name}_formal.out" for name in RUNS}
PID_FILES = {name: LOG_DIR / f"{name}_formal.pid" for name in RUNS}
OUTPUT = LOG_DIR / "formal_completion_gate.json"
SUMMARY = LOG_DIR / "formal_final_summary.md"
COMPARISON = LOG_DIR / "formal_epoch_comparison.json"
CONFIG_CONTRACT = LOG_DIR / "formal_config_contract.json"
PROCESS_PROVENANCE = LOG_DIR / "formal_process_provenance.json"
EXPECTED_EPOCHS = set(range(20))
REQUIRED_FILES = ("snapshot_meta.json", "runner_metrics.json", "payloads.json", "vectors.npy")
FATAL_PATTERN = re.compile(
    r"Traceback|out of memory|\bOOM\b|Too many open files|Memory add failed|Q-value update failed",
    re.IGNORECASE,
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def read_pid(path: Path) -> int:
    return int(path.read_text(encoding="utf-8").strip())


def load_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def audit_run(name: str, run_dir: Path, log_path: Path) -> dict[str, Any]:
    log_text = log_path.read_text(encoding="utf-8", errors="replace")
    saved_ids = {
        int(match) for match in re.findall(r"checkpoint_id['\"]?\s*:\s*(\d+)", log_text)
    }
    valid_epochs: set[int] = set()
    invalid: dict[str, list[str]] = {}
    for epoch in sorted(EXPECTED_EPOCHS):
        snapshot = run_dir / "snapshot" / str(epoch)
        problems: list[str] = []
        for filename in REQUIRED_FILES:
            path = snapshot / filename
            if not path.is_file() or path.stat().st_size == 0:
                problems.append(f"missing_or_empty:{filename}")
        if not problems:
            try:
                load_json(snapshot / "snapshot_meta.json")
                metrics = load_json(snapshot / "runner_metrics.json")
                load_json(snapshot / "payloads.json")
                vectors = np.load(snapshot / "vectors.npy", mmap_mode="r")
                expected_rows = (epoch + 1) * 400
                all_rows = metrics.get("results_log", [])
                epoch_rows = [
                    row for row in all_rows
                    if int(row.get("epoch", -1)) == epoch
                ]
                if int(load_json(snapshot / "snapshot_meta.json").get("checkpoint_id", -1)) != epoch:
                    problems.append("checkpoint_id_mismatch")
                if len(all_rows) != expected_rows:
                    problems.append(
                        f"cumulative_task_count:{len(all_rows)}!=expected:{expected_rows}"
                    )
                if len(epoch_rows) != 400:
                    problems.append(f"epoch_task_count:{len(epoch_rows)}")
                if tuple(vectors.shape) != (expected_rows, 4096):
                    problems.append(
                        f"vectors_shape:{tuple(vectors.shape)}!=expected:{(expected_rows, 4096)}"
                    )
            except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
                problems.append(f"parse_error:{type(exc).__name__}")
        if epoch not in saved_ids:
            problems.append("missing_saved_checkpoint_log")
        if problems:
            invalid[str(epoch)] = problems
        else:
            valid_epochs.add(epoch)

    final_metrics_path = run_dir / "metric.json"
    final_metrics = load_json(final_metrics_path) if final_metrics_path.is_file() else {}
    overall = final_metrics.get("overall", {}) if isinstance(final_metrics, dict) else {}
    fatal_lines = [line for line in log_text.splitlines() if FATAL_PATTERN.search(line)]
    complete_marker = "Experiment complete." in log_text
    passed = (
        valid_epochs == EXPECTED_EPOCHS
        and saved_ids >= EXPECTED_EPOCHS
        and complete_marker
        and not fatal_lines
        and int(overall.get("total_tasks", -1)) == 8000
    )
    return {
        "name": name,
        "passed": passed,
        "pid": read_pid(PID_FILES[name]),
        "valid_epochs": sorted(valid_epochs),
        "invalid_epochs": invalid,
        "saved_checkpoint_ids": sorted(saved_ids),
        "experiment_complete_marker": complete_marker,
        "fatal_error_count": len(fatal_lines),
        "fatal_error_tail": fatal_lines[-20:],
        "final_metric_overall": overall,
    }


def format_number(value: Any, digits: int = 4) -> str:
    if value is None:
        return "NA"
    return f"{float(value):.{digits}f}"


def write_markdown(report: dict[str, Any], comparison: dict[str, Any]) -> None:
    lines = [
        "# BFCL Mean-Q Q-init Ablation Final Summary",
        "",
        f"- Completion gate: **{report['status']}**",
        f"- Structural completion: **{report['structural_status']}**",
        f"- Design validity: **{report['design_validity_status']}**",
        f"- Configuration contract: **{report['config_contract_status']}**",
        f"- Process provenance: **{report['process_provenance_status']}**",
        f"- Checked at: `{report['checked_at']}`",
        f"- Shared complete epochs: `{len(report['shared_complete_epochs'])}/20`",
        "- Treatments: `q_init_pos=q_init_neg=0.0` vs `0.5`",
        "- Design: one seed; all differences are descriptive.",
        "- Paired Q metrics aggregate all memories sharing a source task by their mean Q value.",
        "",
        "| Epoch | Q=0 success | Q=0.5 success | Delta (pp) | Batch exact | Q mean 0 | Q mean 0.5 | Source-mean Q r | Source-mean centered RMSE | Set exact | Ordered exact | Position match |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for item in comparison.get("epochs", []):
        zero = item["qinit0"]
        half = item["qinit05"]
        comp = item["comparison"]
        delta = comp.get("success_rate_delta_qinit05_minus_qinit0")
        lines.append(
            "| {epoch} | {zero_success} | {half_success} | {delta} | {batch_exact} | {zero_q} | {half_q} | {paired_q_r} | {centered_q_rmse} | {set_exact} | {ordered_exact} | {position} |".format(
                epoch=int(item["epoch_index"]) + 1,
                zero_success=format_number(zero.get("success_rate"), 4),
                half_success=format_number(half.get("success_rate"), 4),
                delta=format_number(float(delta) * 100 if delta is not None else None, 2),
                batch_exact=format_number(comp.get("task_batch_exact_rate"), 4),
                zero_q=format_number(zero.get("q_mean"), 4),
                half_q=format_number(half.get("q_mean"), 4),
                paired_q_r=format_number(comp.get("paired_q_pearson"), 4),
                centered_q_rmse=format_number(comp.get("paired_q_centered_rmse"), 4),
                set_exact=format_number(comp.get("retrieval_source_exact_rate"), 4),
                ordered_exact=format_number(comp.get("retrieval_source_ordered_exact_rate"), 4),
                position=format_number(comp.get("retrieval_source_mean_position_match"), 4),
            )
        )
    lines.extend([
        "",
        "## Completion Audit",
        "",
    ])
    for name, run in report["runs"].items():
        overall = run.get("final_metric_overall", {})
        lines.append(
            f"- `{name}`: passed={run['passed']}, valid_epochs={len(run['valid_epochs'])}/20, "
            f"tasks={overall.get('total_tasks', 'NA')}, fatal_errors={run['fatal_error_count']}"
        )
    lines.extend([
        "",
        "## Interpretation Limits",
        "",
        "- The implementation similarity-prefilters candidates before Q-based reranking.",
        "- Shared-backend runtime differences are not causal Q-init effects.",
        "- This run does not isolate single-versus-joint memory interaction value.",
        "- It does not test action-dependent future task distributions.",
    ])
    SUMMARY.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    pids = {name: read_pid(path) for name, path in PID_FILES.items()}
    while any(pid_alive(pid) for pid in pids.values()):
        print(f"{utc_now()} waiting " + " ".join(
            f"{name}={'RUN' if pid_alive(pid) else 'STOP'}" for name, pid in pids.items()
        ), flush=True)
        time.sleep(300)

    time.sleep(10)
    python = Path("/inspire/hdd/project/multi-agent/liaojunwei-p-liaojunwei/haotin/.venvs/memrl2/bin/python")
    subprocess.run(
        [
            str(python), str(ROOT / "run/audit_bfcl_qinit_ablation.py"),
            "--qinit0", str(RUNS["qinit0"]),
            "--qinit05", str(RUNS["qinit05"]),
            "--qinit0-log", str(LOGS["qinit0"]),
            "--qinit05-log", str(LOGS["qinit05"]),
            "--output", str(COMPARISON),
        ],
        cwd=ROOT,
        check=True,
        stdout=subprocess.DEVNULL,
    )
    if CONFIG_CONTRACT.exists():
        CONFIG_CONTRACT.unlink()
    config_audit = subprocess.run(
        [str(python), str(ROOT / "run/audit_bfcl_qinit_config.py")],
        cwd=ROOT,
        check=False,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )
    comparison = load_json(COMPARISON)
    runs = {name: audit_run(name, run_dir, LOGS[name]) for name, run_dir in RUNS.items()}
    shared_epochs = comparison.get("shared_complete_epochs", [])
    structural_pass = all(item["passed"] for item in runs.values()) and shared_epochs == list(range(20))
    epoch_comparisons = [item.get("comparison", {}) for item in comparison.get("epochs", [])]
    design_validity_pass = (
        len(epoch_comparisons) == 20
        and all(item.get("task_id_jaccard") == 1.0 for item in epoch_comparisons)
        and all(item.get("task_batch_exact_rate") == 1.0 for item in epoch_comparisons)
    )
    config_contract = load_json(CONFIG_CONTRACT) if CONFIG_CONTRACT.is_file() else {}
    config_contract_pass = (
        config_audit.returncode == 0
        and config_contract.get("status") == "PASS"
        and not config_contract.get("unexpected_differences")
    )
    process_provenance = (
        load_json(PROCESS_PROVENANCE) if PROCESS_PROVENANCE.is_file() else {}
    )
    process_provenance_pass = (
        process_provenance.get("status") == "PASS"
        and all(
            process_provenance.get("runs", {}).get(name, {}).get("pid")
            == read_pid(PID_FILES[name])
            for name in RUNS
        )
    )
    report = {
        "checked_at": utc_now(),
        "status": "PASS" if (
            structural_pass
            and design_validity_pass
            and config_contract_pass
            and process_provenance_pass
        ) else "FAIL",
        "structural_status": "PASS" if structural_pass else "FAIL",
        "design_validity_status": "PASS" if design_validity_pass else "FAIL",
        "config_contract_status": "PASS" if config_contract_pass else "FAIL",
        "config_contract": config_contract,
        "config_contract_audit_returncode": config_audit.returncode,
        "config_contract_audit_stderr": config_audit.stderr[-4000:],
        "process_provenance_status": "PASS" if process_provenance_pass else "FAIL",
        "process_provenance": process_provenance,
        "expected_epochs": list(range(20)),
        "shared_complete_epochs": shared_epochs,
        "comparison_epoch_count": len(comparison.get("epochs", [])),
        "runs": runs,
    }
    OUTPUT.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_markdown(report, comparison)
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
