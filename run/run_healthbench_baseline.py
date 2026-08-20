#!/usr/bin/env python3
"""Resumable one-epoch, no-memory HealthBench Hard baseline."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, Sequence

import numpy as np
from memq.run.healthbench_retry import run_until_complete

from memq.configs.config import MempConfig
from memq.healthbench import (
    AXES,
    BATCHED_GRADER_SYSTEM,
    batched_grader_prompt,
    calculate_feedback,
    grader_prompt_hash,
    load_healthbench,
    parse_grader_response,
)
from memq.providers.llm import OpenAILLM


def atomic_json(path: Path, payload: Dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(path)


def make_llm(config: Any, base_url: str) -> OpenAILLM:
    return OpenAILLM(
        api_key=config.api_key,
        base_url=base_url,
        model=config.model,
        default_temperature=0.0,
        default_max_tokens=config.max_tokens,
        provider=config.provider,
        api_version=config.api_version,
    )


class HealthBenchBaseline:
    def __init__(
        self,
        *,
        config: MempConfig,
        output_dir: Path,
    ) -> None:
        self.rows = load_healthbench(config.experiment.healthbench_data_path)
        self.batch_size = int(config.experiment.batch_size)
        if self.batch_size != 100:
            raise ValueError("HealthBench baseline batch size must be exactly 100")
        self.actor_workers = int(config.experiment.healthbench_actor_max_inflight)
        self.grader_workers = int(config.experiment.healthbench_grader_max_inflight)
        self.grader_model = str(config.experiment.healthbench_grader_model)
        pool_urls = [
            "http://127.0.0.1:8000/v1",
            config.experiment.healthbench_grader_base_url,
        ]
        self.actor_pool = [make_llm(config.llm, url) for url in pool_urls]
        self.grader_pool = [make_llm(config.llm, url) for url in pool_urls]
        self.output_dir = output_dir
        self.stage_dir = output_dir / "stages"
        self.batch_dir = output_dir / "batches"
        self.stage_dir.mkdir(parents=True, exist_ok=True)
        self.batch_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _safe_name(prompt_id: str) -> str:
        return hashlib.sha256(prompt_id.encode()).hexdigest()

    def _stage_path(self, prompt_id: str) -> Path:
        return self.stage_dir / f"{self._safe_name(prompt_id)}.json"

    @staticmethod
    def _provider(prompt_id: str, pool: Sequence[OpenAILLM]) -> OpenAILLM:
        slot = int(hashlib.sha256(prompt_id.encode()).hexdigest(), 16) % len(pool)
        return pool[slot]

    def _actor_one(self, row: Dict[str, Any]) -> Dict[str, Any]:
        prompt_id = str(row["prompt_id"])
        path = self._stage_path(prompt_id)
        payload: Dict[str, Any] = {}
        if path.exists():
            payload = json.loads(path.read_text(encoding="utf-8"))
            if (
                payload.get("actor_complete")
                and str(payload.get("actor_response") or "").strip()
            ):
                return payload

        answer = self._provider(prompt_id, self.actor_pool).generate(
            list(row["prompt"]),
            temperature=0.0,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        payload = {
            "prompt_id": prompt_id,
            "actor_response": answer,
            "actor_complete": True,
        }
        atomic_json(path, payload)
        return payload

    def _grade_one(self, row: Dict[str, Any]) -> Dict[str, Any]:
        prompt_id = str(row["prompt_id"])
        path = self._stage_path(prompt_id)
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("grader_complete") and payload.get("feedback") is not None:
            return payload

        prompt = batched_grader_prompt(
            row["prompt"], payload["actor_response"], row["rubrics"]
        )
        last_error = ""
        for attempt in range(3):
            response = self._provider(prompt_id, self.grader_pool).generate(
                [
                    {"role": "system", "content": BATCHED_GRADER_SYSTEM},
                    {
                        "role": "user",
                        "content": prompt
                        + (
                            f"\nPrevious output was invalid: {last_error}"
                            if last_error
                            else ""
                        ),
                    },
                ],
                temperature=0.0,
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            )
            try:
                grades = parse_grader_response(response)
                feedback = calculate_feedback(
                    row["rubrics"],
                    grades,
                    grader_model=self.grader_model,
                    grader_prompt_hash=grader_prompt_hash(),
                )
                break
            except Exception as exc:
                last_error = str(exc)
        else:
            raise ValueError(
                f"HealthBench baseline grader failed for {prompt_id}: {last_error}"
            )
        payload["feedback"] = feedback
        payload["grader_complete"] = True
        atomic_json(path, payload)
        return payload

    @staticmethod
    def _parallel(fn, rows: Sequence[Dict[str, Any]], workers: int):
        results = []
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {executor.submit(fn, row): row for row in rows}
            for future in as_completed(futures):
                results.append(future.result())
        return results

    def run(self) -> Dict[str, Any]:
        started = time.time()
        for offset in range(0, len(self.rows), self.batch_size):
            batch_index = offset // self.batch_size + 1
            rows = self.rows[offset : offset + self.batch_size]
            batch_started = time.time()
            actors = run_until_complete(
                self._actor_one,
                rows,
                workers=self.actor_workers,
                is_complete=lambda item: bool(
                    item.get("actor_complete")
                    and str(item.get("actor_response") or "").strip()
                ),
                item_id=lambda row: str(row["prompt_id"]),
                label=f"baseline actor batch={batch_index}",
            )
            if len(actors) != self.batch_size or any(
                not result.get("actor_complete") for result in actors
            ):
                raise RuntimeError(
                    f"Incomplete baseline actor batch {batch_index}: {len(actors)}/100"
                )
            results = run_until_complete(
                self._grade_one,
                rows,
                workers=self.grader_workers,
                is_complete=lambda item: bool(
                    item.get("grader_complete") and item.get("feedback") is not None
                ),
                item_id=lambda row: str(row["prompt_id"]),
                label=f"baseline grader batch={batch_index}",
            )
            if len(results) != self.batch_size or any(
                not result.get("grader_complete") for result in results
            ):
                raise RuntimeError(
                    f"Incomplete baseline batch {batch_index}: {len(results)}/100"
                )
            atomic_json(
                self.batch_dir / f"batch_{batch_index}_COMMITTED.json",
                {
                    "batch": batch_index,
                    "prompt_ids": sorted(result["prompt_id"] for result in results),
                    "elapsed_seconds": time.time() - batch_started,
                },
            )
            logging.info(
                "HealthBench baseline batch=%s/6 complete trajectories=100",
                batch_index,
            )

        payloads = [
            json.loads(self._stage_path(str(row["prompt_id"])).read_text())
            for row in self.rows
        ]
        if len(payloads) != 600 or any(
            not payload.get("grader_complete") for payload in payloads
        ):
            raise RuntimeError("Baseline epoch is not complete at 600/600")
        feedbacks = [payload["feedback"] for payload in payloads]
        metrics = {
            "method": "qwen3.5-27b_no_memory_baseline",
            "trajectories": len(feedbacks),
            "batch_size": self.batch_size,
            "batches": 6,
            "mean_raw_score": float(np.mean([x["raw_score"] for x in feedbacks])),
            "mean_clipped_score": float(
                np.mean([x["clipped_score"] for x in feedbacks])
            ),
            "axis_scores": {
                axis: (
                    float(np.mean(values))
                    if (
                        values := [
                            x["axis_scores"][axis]
                            for x in feedbacks
                            if x["axis_scores"].get(axis) is not None
                        ]
                    )
                    else None
                )
                for axis in AXES
            },
            "elapsed_seconds": time.time() - started,
            "grader_model": self.grader_model,
            "grader_prompt_hash": grader_prompt_hash(),
        }
        atomic_json(self.output_dir / "baseline_metrics.json", metrics)
        atomic_json(
            self.output_dir / "COMMITTED.json",
            {"trajectories": 600, "metrics": metrics},
        )
        return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    config = MempConfig.from_yaml(args.config)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(output_dir / "baseline.log"),
        ],
    )
    print(json.dumps(HealthBenchBaseline(config=config, output_dir=output_dir).run()))


if __name__ == "__main__":
    main()
