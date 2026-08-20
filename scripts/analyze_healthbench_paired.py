#!/usr/bin/env python3
"""Paired per-prompt analysis for frozen-memory HealthBench experiments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def load_epoch(run_dir: Path, epoch: int) -> dict[str, dict[str, float]]:
    rows: dict[str, dict[str, float]] = {}
    stage_dir = run_dir / "stages" / f"epoch_{epoch}"
    for path in stage_dir.glob("*.json"):
        payload = json.loads(path.read_text(encoding="utf-8"))
        feedback = payload.get("vpi_outcome_feedback")
        if not isinstance(feedback, dict):
            continue
        axis_scores = dict(feedback.get("axis_scores") or {})
        rows[str(payload["prompt_id"])] = {
            "overall": float(feedback["clipped_score"]),
            **{
                str(axis): float(value)
                for axis, value in axis_scores.items()
                if value is not None
            },
        }
    return rows


def paired_bootstrap(
    left: dict[str, dict[str, float]],
    right: dict[str, dict[str, float]],
    *,
    seed: int,
    samples: int,
    minimum_meaningful_delta: float,
) -> dict[str, object]:
    prompt_ids = sorted(set(left) & set(right))
    if len(prompt_ids) < 590:
        raise ValueError(
            f"Expected at least 590 paired prompts, found {len(prompt_ids)}"
        )
    axes = sorted(set.intersection(*(
        set(left[prompt_id]) & set(right[prompt_id])
        for prompt_id in prompt_ids
    )))
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(prompt_ids), size=(samples, len(prompt_ids)))
    output: dict[str, object] = {"paired_prompts": len(prompt_ids), "axes": {}}
    for axis in axes:
        delta = np.asarray([
            left[prompt_id][axis] - right[prompt_id][axis]
            for prompt_id in prompt_ids
        ])
        boot = delta[indices].mean(axis=1)
        lower, upper = np.quantile(boot, [0.025, 0.975])
        output["axes"][axis] = {
            "mean_delta": float(delta.mean()),
            "ci95": [float(lower), float(upper)],
            "wins": int((delta > 0).sum()),
            "ties": int((delta == 0).sum()),
            "losses": int((delta < 0).sum()),
            "statistically_positive": bool(lower > 0),
            "practically_meaningful": bool(delta.mean() >= minimum_meaningful_delta),
        }
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", type=Path, required=True)
    parser.add_argument("--single", type=Path, required=True)
    parser.add_argument("--no-learning", type=Path, required=True)
    parser.add_argument("--epoch", type=int, default=20)
    parser.add_argument("--samples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--minimum-meaningful-delta", type=float, default=0.01)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    arms = {
        "group": load_epoch(args.group, args.epoch),
        "single": load_epoch(args.single, args.epoch),
        "no_learning": load_epoch(args.no_learning, args.epoch),
    }
    report = {
        "epoch": args.epoch,
        "bootstrap_samples": args.samples,
        "minimum_meaningful_delta": args.minimum_meaningful_delta,
        "comparisons": {
            "group_minus_single": paired_bootstrap(
                arms["group"], arms["single"], seed=args.seed,
                samples=args.samples,
                minimum_meaningful_delta=args.minimum_meaningful_delta,
            ),
            "single_minus_no_learning": paired_bootstrap(
                arms["single"], arms["no_learning"], seed=args.seed + 1,
                samples=args.samples,
                minimum_meaningful_delta=args.minimum_meaningful_delta,
            ),
            "group_minus_no_learning": paired_bootstrap(
                arms["group"], arms["no_learning"], seed=args.seed + 2,
                samples=args.samples,
                minimum_meaningful_delta=args.minimum_meaningful_delta,
            ),
        },
    }
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
