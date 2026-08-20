#!/usr/bin/env python3
"""Protect paired BFCL Q-init runs from asymmetric or sustained API failures."""

from __future__ import annotations

import json
import os
import signal
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path("/inspire/hdd/project/multi-agent/liaojunwei-p-liaojunwei/haotin/memrl2")
LOG_DIR = ROOT / "logs/bfcl-qinit-ablation-20260725"
RUNS = ("qinit0", "qinit05")
EXPECTED_MODELS = {8001: "qwen3-embedding-8b", 8008: "qwen3.5-35b-a3b"}
PORTS = tuple(EXPECTED_MODELS)
OUTPUT = LOG_DIR / "formal_health_status.json"


def pid_for(name: str) -> int:
    return int((LOG_DIR / f"{name}_formal.pid").read_text().strip())


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False


def completed(name: str) -> bool:
    path = LOG_DIR / f"{name}_formal.out"
    return "Experiment complete." in path.read_text(errors="replace")


def api_status(port: int) -> tuple[bool, str | None]:
    try:
        with urllib.request.urlopen(
            f"http://127.0.0.1:{port}/v1/models", timeout=8
        ) as response:
            payload = json.load(response)
            models = [item.get("id") for item in payload.get("data", [])]
            expected = EXPECTED_MODELS[port]
            return response.status == 200 and expected in models, models[0] if models else None
    except Exception:
        return False, None


def stop_run(name: str, reason: str) -> None:
    pid = pid_for(name)
    if not alive(pid):
        return
    cmdline = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ")
    if b"run/run_bfcl.py" not in cmdline or b"qinit" not in cmdline:
        raise RuntimeError(f"refusing unexpected pid {pid}: {cmdline!r}")
    os.kill(pid, signal.SIGTERM)
    with (LOG_DIR / "formal_health_alerts.out").open("a") as handle:
        handle.write(
            f"{datetime.now(timezone.utc).isoformat()} STOP {name} pid={pid} reason={reason}\n"
        )


def main() -> None:
    failures = {port: 0 for port in PORTS}
    while True:
        pids = {name: pid_for(name) for name in RUNS}
        running = {name: alive(pid) for name, pid in pids.items()}
        complete = {name: completed(name) for name in RUNS}
        api_results = {port: api_status(port) for port in PORTS}
        for port, (ok, _) in api_results.items():
            failures[port] = 0 if ok else failures[port] + 1

        # Preserve pairing if one treatment crashes before a valid completion.
        for stopped in RUNS:
            peer = RUNS[1] if stopped == RUNS[0] else RUNS[0]
            if not running[stopped] and not complete[stopped] and running[peer]:
                stop_run(peer, f"paired_run_{stopped}_stopped_without_completion")
                running[peer] = False

        bad_ports = [port for port, count in failures.items() if count >= 3]
        if bad_ports:
            for name in RUNS:
                stop_run(name, f"api_consecutive_failures:{bad_ports}")
                running[name] = False

        report = {
            "checked_at": datetime.now(timezone.utc).isoformat(),
            "status": "ALERT" if bad_ports or any(
                not running[name] and not complete[name] for name in RUNS
            ) else "OK",
            "runs": {
                name: {
                    "pid": pids[name],
                    "alive": running[name],
                    "complete": complete[name],
                    "fd_count": len(list(Path(f"/proc/{pids[name]}/fd").glob("*")))
                    if running[name] else 0,
                }
                for name in RUNS
            },
            "apis": {
                str(port): {
                    "ok": api_results[port][0],
                    "model": api_results[port][1],
                    "expected_model": EXPECTED_MODELS[port],
                    "consecutive_failures": failures[port],
                }
                for port in PORTS
            },
        }
        OUTPUT.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
        print(json.dumps(report, sort_keys=True), flush=True)
        if not any(running.values()):
            break
        time.sleep(60)


if __name__ == "__main__":
    main()
