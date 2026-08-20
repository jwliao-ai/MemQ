"""Online diagnostics for value-aware memory retrieval.

The tracker evaluates the Q estimate that was visible *when a memory was
retrieved* against the reward observed on the consuming trajectory.  Keeping
the retrieval-time value is important: checkpoint Q values are updated after
the outcome and would otherwise leak the target into the diagnostic.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable


def _finite(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _mean(values: Iterable[float]) -> float | None:
    items = list(values)
    return sum(items) / len(items) if items else None


def _pearson(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 2 or len(xs) != len(ys):
        return None
    x_mean = sum(xs) / len(xs)
    y_mean = sum(ys) / len(ys)
    x_var = sum((value - x_mean) ** 2 for value in xs)
    y_var = sum((value - y_mean) ** 2 for value in ys)
    if x_var <= 0.0 or y_var <= 0.0:
        return None
    covariance = sum(
        (x_value - x_mean) * (y_value - y_mean)
        for x_value, y_value in zip(xs, ys)
    )
    return covariance / math.sqrt(x_var * y_var)


def _ranks(values: list[float]) -> list[float]:
    """Return one-based average ranks, including ties."""
    order = sorted(range(len(values)), key=values.__getitem__)
    result = [0.0] * len(values)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[end]] == values[order[start]]:
            end += 1
        average_rank = ((start + 1) + end) / 2.0
        for index in order[start:end]:
            result[index] = average_rank
        start = end
    return result


def _spearman(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 2 or len(xs) != len(ys):
        return None
    return _pearson(_ranks(xs), _ranks(ys))


def _roc_auc(labels: list[int], scores: list[float]) -> float | None:
    """Tie-aware binary ROC AUC via the Mann-Whitney rank statistic."""
    if len(labels) != len(scores) or not labels:
        return None
    positives = sum(labels)
    negatives = len(labels) - positives
    if positives == 0 or negatives == 0:
        return None
    ranks = _ranks(scores)
    positive_rank_sum = sum(
        rank for rank, label in zip(ranks, labels) if label == 1
    )
    return (
        positive_rank_sum - positives * (positives + 1) / 2.0
    ) / (positives * negatives)


class MemoryQualityTracker:
    """Accumulate retrieval/outcome observations and report DSBench metrics."""

    STATE_VERSION = 1

    def __init__(self, state_path: str | Path | None = None) -> None:
        self.state_path = Path(state_path) if state_path is not None else None
        self.events: list[dict[str, Any]] = []
        if self.state_path is not None and self.state_path.is_file():
            payload = json.loads(self.state_path.read_text(encoding="utf-8"))
            if int(payload.get("version", 0)) != self.STATE_VERSION:
                raise ValueError(
                    f"Unsupported memory-quality state: {self.state_path}"
                )
            events = payload.get("events") or []
            if not isinstance(events, list):
                raise ValueError(f"Invalid memory-quality state: {self.state_path}")
            self.events = [event for event in events if isinstance(event, dict)]

    def update(
        self,
        outputs: Iterable[dict[str, Any]],
        *,
        epoch: int,
        success_reward: float,
        failure_reward: float,
    ) -> dict[str, Any]:
        for output in outputs:
            success = float(
                (output.get("metrics") or {}).get("task_completed_correctly", 0.0)
            ) == 1.0
            reward = float(success_reward if success else failure_reward)
            for record in output.get("_memq_retrieval_records") or []:
                if not isinstance(record, dict):
                    continue
                memory_id = record.get("memory_id") or record.get("id")
                q_value = _finite(record.get("q_estimate"))
                similarity = _finite(record.get("similarity"))
                combined_score = _finite(record.get("combined_score"))
                if combined_score is None:
                    combined_score = _finite(record.get("score"))
                if not memory_id or q_value is None:
                    continue
                self.events.append(
                    {
                        "epoch": int(epoch),
                        "memory_id": str(memory_id),
                        "q": q_value,
                        "similarity": similarity,
                        "combined_score": combined_score,
                        "reward": reward,
                        "success": bool(success),
                        "source_epoch": record.get("source_epoch"),
                    }
                )
        return self.metrics()

    def metrics(self) -> dict[str, Any]:
        events = self.events
        positive_q = [event["q"] for event in events if event["success"]]
        negative_q = [event["q"] for event in events if not event["success"]]
        q_separation = None
        if positive_q and negative_q:
            q_separation = _mean(positive_q) - _mean(negative_q)

        top_bottom_lift = None
        if len(events) >= 2 and len({event["q"] for event in events}) == 1:
            top_bottom_lift = 0.0
        elif len(events) >= 2:
            ordered = sorted(events, key=lambda event: event["q"])
            group_size = max(1, len(ordered) // 5)
            bottom_reward = _mean(
                event["reward"] for event in ordered[:group_size]
            )
            top_reward = _mean(
                event["reward"] for event in ordered[-group_size:]
            )
            if bottom_reward is not None and top_reward is not None:
                top_bottom_lift = top_reward - bottom_reward

        auc_events = [
            event
            for event in events
            if event["similarity"] is not None
            and event["combined_score"] is not None
        ]
        labels = [int(event["success"]) for event in auc_events]
        auc_sim = _roc_auc(
            labels, [float(event["similarity"]) for event in auc_events]
        )
        auc_sim_q = _roc_auc(
            labels, [float(event["combined_score"]) for event in auc_events]
        )
        delta_auc = (
            auc_sim_q - auc_sim
            if auc_sim is not None and auc_sim_q is not None
            else None
        )

        per_memory: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for event in events:
            per_memory[event["memory_id"]].append(event)
        memory_q: list[float] = []
        future_rewards: list[float] = []
        for observations in per_memory.values():
            q_value = _mean(event["q"] for event in observations)
            future_reward = _mean(event["reward"] for event in observations)
            if q_value is not None and future_reward is not None:
                memory_q.append(q_value)
                future_rewards.append(future_reward)

        return {
            "QOutcome": {
                "QSeparation": q_separation,
                "TopBottomRewardLift": top_bottom_lift,
                "PositiveEventCount": len(positive_q),
                "NegativeEventCount": len(negative_q),
            },
            "Incremental": {
                "AUC_SimOnly": auc_sim,
                "AUC_SimPlusQ": auc_sim_q,
                "DeltaAUC": delta_auc,
                "EvaluableEventCount": len(auc_events),
            },
            "PerMemory": {
                "EvaluableCount": len(memory_q),
                "MeanFutureReward": _mean(future_rewards),
                "Spearman": _spearman(memory_q, future_rewards),
                "Pearson": _pearson(memory_q, future_rewards),
            },
        }

    def save(self) -> None:
        if self.state_path is None:
            return
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.state_path.with_suffix(self.state_path.suffix + ".tmp")
        temporary.write_text(
            json.dumps(
                {"version": self.STATE_VERSION, "events": self.events},
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        temporary.replace(self.state_path)
