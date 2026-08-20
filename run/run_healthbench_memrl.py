#!/usr/bin/env python3
"""Launch continuous-normalized MemRL on HealthBench Hard."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from memq.configs.config import MempConfig
from memq.providers.embedding import OpenAIEmbedder
from memq.providers.llm import OpenAILLM
from memq.run.healthbench_heldout_runner import HealthBenchFrozenEvaluator
from memq.run.healthbench_memrl_runner import HealthBenchMemRLRunner
from memq.service.memory_service import MemoryService
from memq.service.strategies import BuildStrategy, RetrieveStrategy, StrategyConfiguration, UpdateStrategy


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def make_llm(
    config,
    base_url: str,
    *,
    token_log_path: Path,
    api_key: str | None = None,
    model: str | None = None,
    provider: str | None = None,
    api_version: str | None = None,
    max_tokens: int | None = None,
):
    return OpenAILLM(
        api_key=api_key or config.api_key,
        base_url=base_url,
        model=model or config.model,
        default_temperature=0.0,
        default_max_tokens=max_tokens or config.max_tokens,
        provider=provider or config.provider,
        api_version=api_version if api_version is not None else config.api_version,
        token_log_path=str(token_log_path),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--heldout-data")
    parser.add_argument("--heldout-split", choices=("dev", "test"))
    parser.add_argument("--heldout-output-dir")
    args = parser.parse_args()
    heldout_values = (
        args.heldout_data,
        args.heldout_split,
        args.heldout_output_dir,
    )
    if any(heldout_values) and not all(heldout_values):
        parser.error(
            "--heldout-data, --heldout-split, and --heldout-output-dir "
            "must be provided together"
        )
    config = MempConfig.from_yaml(args.config)
    if config.experiment.healthbench_memrl_answer_only_memory:
        if (
            config.memory.build_strategy != "trajectory"
            or config.memory.update_strategy != "vanilla"
        ):
            raise ValueError(
                "healthbench_memrl_answer_only_memory requires "
                "memory.build_strategy=trajectory and "
                "memory.update_strategy=vanilla"
            )
    output_dir = Path(config.experiment.output_dir)
    if not output_dir.is_absolute():
        output_dir = PROJECT_ROOT / output_dir
    run_dir = output_dir / config.experiment.experiment_name
    run_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=getattr(logging, config.experiment.log_level.upper(), logging.INFO),
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(run_dir / "healthbench_memrl.log")],
    )
    token_dir = run_dir / "token_usage"
    token_dir.mkdir(parents=True, exist_ok=True)
    actor = make_llm(
        config.llm,
        config.llm.base_url,
        token_log_path=token_dir / "actor.jsonl",
    )
    grader = make_llm(
        config.llm,
        config.experiment.healthbench_grader_base_url,
        api_key=(
            config.experiment.healthbench_grader_api_key
            or config.llm.api_key
        ),
        model=config.experiment.healthbench_grader_model,
        provider=config.experiment.healthbench_grader_provider,
        api_version=config.experiment.healthbench_grader_api_version,
        max_tokens=config.experiment.healthbench_grader_max_tokens,
        token_log_path=token_dir / "grader.jsonl",
    )
    memory_llm = make_llm(
        config.llm,
        config.llm.base_url,
        token_log_path=token_dir / "memory.jsonl",
    )
    embedding = OpenAIEmbedder(
        api_key=config.embedding.api_key,
        base_url=config.embedding.base_url,
        model=config.embedding.model,
        provider=config.embedding.provider,
        api_version=config.embedding.api_version,
        token_log_path=str(token_dir / "embedding.jsonl"),
    )
    vector_dim = len(embedding.embed_single("HealthBench MemRL dimension probe"))
    memory = MemoryService(
        llm_provider=memory_llm,
        embedding_provider=embedding,
        strategy_config=StrategyConfiguration(
            BuildStrategy(config.memory.build_strategy),
            RetrieveStrategy(config.memory.retrieve_strategy),
            UpdateStrategy(config.memory.update_strategy),
        ),
        user_id=config.memory.user_id,
        num_workers=config.experiment.healthbench_actor_max_inflight,
        max_keywords=config.memory.max_keywords,
        add_similarity_threshold=1.01,
        enable_value_driven=True,
        rl_config=config.rl_config,
        normalize_sim=False,
        normalize_q=False,
        vector_dim=vector_dim,
        latest_memory_per_query=(
            config.experiment.healthbench_memrl_latest_memory_per_query
        ),
        dedup_by_task_id=False,
        adjustment_include_failed_trajectory=(
            config.memory.adjustment_include_failed_trajectory
        ),
    )
    runner = HealthBenchMemRLRunner(
        memory_service=memory,
        actor_provider=actor,
        grader_provider=grader,
        data_path=config.experiment.healthbench_data_path,
        run_dir=run_dir,
        num_epochs=config.experiment.num_epochs,
        batch_size=config.experiment.batch_size,
        actor_max_inflight=config.experiment.healthbench_actor_max_inflight,
        grader_max_inflight=config.experiment.healthbench_grader_max_inflight,
        success_threshold=config.experiment.healthbench_rag_success_threshold,
        seed=config.experiment.random_seed,
        grader_model=config.experiment.healthbench_grader_model,
        answer_only_memory=(
            config.experiment.healthbench_memrl_answer_only_memory
        ),
    )
    if args.heldout_data:
        evaluator = HealthBenchFrozenEvaluator(
            source_runner=runner,
            actor_provider=actor,
            grader_provider=grader,
            data_path=args.heldout_data,
            split=args.heldout_split,
            run_dir=args.heldout_output_dir,
            batch_size=config.experiment.batch_size,
            actor_max_inflight=config.experiment.healthbench_actor_max_inflight,
            grader_max_inflight=config.experiment.healthbench_grader_max_inflight,
            grader_model=config.experiment.healthbench_grader_model,
        )
        print(json.dumps(evaluator.run(), ensure_ascii=False, indent=2))
        return
    runner.run()


if __name__ == "__main__":
    main()
