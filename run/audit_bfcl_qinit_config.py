#!/usr/bin/env python3
"""Verify that the BFCL Q-init treatments differ only in allowed fields."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import yaml


ROOT = Path("/inspire/hdd/project/multi-agent/liaojunwei-p-liaojunwei/haotin/memrl2")
CONFIGS = {
    "qinit0": ROOT / "configs/bfcl_memrl_mean_qinit0_qwen35_20260725.local.yaml",
    "qinit05": ROOT / "configs/bfcl_memrl_mean_qinit05_qwen35_20260725.local.yaml",
}
OUTPUT = ROOT / "logs/bfcl-qinit-ablation-20260725/formal_config_contract.json"
EXPECTED_HASHES = {
    "split_sha256": "20056544ecbf74c84a4f66c317ca95c79993990da3fe3f931fe79aec907a4675",
    "runner_sha256": "617873bb808cb20e997487f8fb9f901e6dcae9abeec59b518a8e2170acbd1429",
    "run_entry_sha256": "3724572f681ec2d4bf943f0ce033fe052de499a09046beb556dc3ff93dad7a76",
    "qinit0_config_sha256": "b747f5f7dfa4a3db5e67932e48301f6f5d5676d48b36b047a1e1b149b8daf7e1",
    "qinit05_config_sha256": "64493894e78a7732ddfb82be6d77bc7a02cd3eda2d155da374131e6f9a5e462f",
}
ALLOWED = {
    "memory.user_id",
    "memory.checkpoint_path",
    "experiment.experiment_name",
    "experiment.output_dir",
    "rl_config.q_init_pos",
    "rl_config.q_init_neg",
}
EXPECTED_SHARED = {
    "llm.base_url": "http://127.0.0.1:8008/v1",
    "llm.model": "qwen3.5-35b-a3b",
    "llm.temperature": 0.0,
    "embedding.base_url": "http://127.0.0.1:8001/v1",
    "embedding.model": "qwen3-embedding-8b",
    "memory.k_retrieve": 5,
    "experiment.algorithm": "memrl",
    "experiment.memrl_update_mode": "epoch",
    "experiment.memq_update_mode": "epoch",
    "experiment.enable_value_driven": True,
    "experiment.normalize_sim": False,
    "experiment.normalize_q": True,
    "experiment.random_seed": 42,
    "experiment.num_epochs": 20,
    "experiment.batch_size": 24,
    "rl_config.topk": 5,
    "rl_config.weight_sim": 0.7,
    "rl_config.weight_q": 0.3,
    "rl_config.q_init_adaptive": True,
}


def flatten(value: object, prefix: str = "") -> dict[str, object]:
    if not isinstance(value, dict):
        return {prefix: value}
    result: dict[str, object] = {}
    for key, item in value.items():
        child = f"{prefix}.{key}" if prefix else str(key)
        result.update(flatten(item, child))
    return result


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    configs = {
        name: yaml.safe_load(path.read_text(encoding="utf-8"))
        for name, path in CONFIGS.items()
    }
    zero = flatten(configs["qinit0"])
    half = flatten(configs["qinit05"])
    differences = {
        key: {"qinit0": zero.get(key), "qinit05": half.get(key)}
        for key in sorted(set(zero) | set(half))
        if zero.get(key) != half.get(key)
    }
    unexpected = sorted(set(differences) - ALLOWED)
    expected_values_ok = (
        zero.get("rl_config.q_init_pos") == 0.0
        and zero.get("rl_config.q_init_neg") == 0.0
        and half.get("rl_config.q_init_pos") == 0.5
        and half.get("rl_config.q_init_neg") == 0.5
    )
    shared_protocol_mismatches = {
        field: {
            "expected": expected,
            "qinit0": zero.get(field),
            "qinit05": half.get(field),
        }
        for field, expected in EXPECTED_SHARED.items()
        if zero.get(field) != expected or half.get(field) != expected
    }
    protocol_ok = not shared_protocol_mismatches
    observed_hashes = {
        "split_sha256": sha256(ROOT / "configs/bfcl/bfcl_train_test_split_seed42.json"),
        "runner_sha256": sha256(ROOT / "memq/run/bfcl_rl_runner.py"),
        "run_entry_sha256": sha256(ROOT / "run/run_bfcl.py"),
        "qinit0_config_sha256": sha256(CONFIGS["qinit0"]),
        "qinit05_config_sha256": sha256(CONFIGS["qinit05"]),
    }
    hash_mismatches = {
        name: {"expected": expected, "observed": observed_hashes.get(name)}
        for name, expected in EXPECTED_HASHES.items()
        if observed_hashes.get(name) != expected
    }
    hashes_ok = not hash_mismatches
    report = {
        "status": "PASS" if (
            not unexpected and expected_values_ok and protocol_ok and hashes_ok
        ) else "FAIL",
        "expected_q_init_values_ok": expected_values_ok,
        "shared_protocol_ok": protocol_ok,
        "expected_shared_protocol": EXPECTED_SHARED,
        "shared_protocol_mismatches": shared_protocol_mismatches,
        "hashes_ok": hashes_ok,
        "expected_hashes": EXPECTED_HASHES,
        "observed_hashes": observed_hashes,
        "hash_mismatches": hash_mismatches,
        "allowed_difference_fields": sorted(ALLOWED),
        "actual_differences": differences,
        "unexpected_differences": unexpected,
        "split_sha256": observed_hashes["split_sha256"],
        "runner_sha256": observed_hashes["runner_sha256"],
        "run_entry_sha256": observed_hashes["run_entry_sha256"],
        "config_sha256": {
            "qinit0": observed_hashes["qinit0_config_sha256"],
            "qinit05": observed_hashes["qinit05_config_sha256"],
        },
    }
    OUTPUT.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    raise SystemExit(0 if report["status"] == "PASS" else 1)


if __name__ == "__main__":
    main()
