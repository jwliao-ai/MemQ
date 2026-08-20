#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import threading
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

import textgrad

from memq.configs.config import MempConfig
from memq.providers.embedding import OpenAIEmbedder
from memq.providers.llm import OpenAILLM
from memq.run.healthbench_heldout_runner import HealthBenchFrozenEvaluator
from memq.run.healthbench_runner import HealthBenchRunner
from memq.service.memory_service import MemoryService
from memq.service.strategies import (
    BuildStrategy,
    RetrieveStrategy,
    StrategyConfiguration,
    UpdateStrategy,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--heldout-data")
    parser.add_argument("--heldout-split", choices=("dev", "test", "train_replay"))
    parser.add_argument("--heldout-output-dir")
    parser.add_argument("--heldout-expected-count", type=int, default=200)
    parser.add_argument("--heldout-allow-training-overlap", action="store_true")
    parser.add_argument("--heldout-hide-q-text", action="store_true")
    return parser.parse_args()


def make_llm(config, *, base_url: str | None = None, model: str | None = None):
    return OpenAILLM(
        api_key=config.api_key,
        base_url=base_url or config.base_url,
        model=model or config.model,
        default_temperature=0.0,
        default_max_tokens=config.max_tokens,
        provider=config.provider,
        api_version=config.api_version,
    )


class RoundRobinLLM:
    """Distribute one logical 100-request phase over independent model servers."""

    def __init__(self, providers):
        if not providers:
            raise ValueError("RoundRobinLLM requires at least one provider")
        self.providers = list(providers)
        self.model = self.providers[0].model
        self.base_url = ",".join(str(provider.base_url) for provider in self.providers)
        self._next = 0
        self._lock = threading.Lock()

    def generate(self, messages, **kwargs):
        with self._lock:
            provider = self.providers[self._next % len(self.providers)]
            self._next += 1
        return provider.generate(messages, **kwargs)


def make_llm_pool(config, urls, *, model: str | None = None):
    return RoundRobinLLM([
        make_llm(config, base_url=url, model=model) for url in urls
    ])


def make_grader(config):
    """Build the grader from its dedicated credentials and endpoint."""
    experiment = config.experiment
    return OpenAILLM(
        api_key=experiment.healthbench_grader_api_key or config.llm.api_key,
        base_url=experiment.healthbench_grader_base_url,
        model=experiment.healthbench_grader_model,
        default_temperature=0.0,
        default_max_tokens=experiment.healthbench_grader_max_tokens,
        provider=experiment.healthbench_grader_provider,
        api_version=experiment.healthbench_grader_api_version,
    )


def main() -> None:
    args = parse_args()
    heldout_values = (
        args.heldout_data,
        args.heldout_split,
        args.heldout_output_dir,
    )
    if any(heldout_values) and not all(heldout_values):
        raise SystemExit(
            "--heldout-data, --heldout-split, and --heldout-output-dir "
            "must be provided together"
        )
    config = MempConfig.from_yaml(args.config)
    output_dir = Path(config.experiment.output_dir)
    if not output_dir.is_absolute():
        output_dir = PROJECT_ROOT / output_dir
    run_dir = output_dir / config.experiment.experiment_name
    run_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=getattr(logging, config.experiment.log_level.upper(), logging.INFO),
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(run_dir / "healthbench_vpi.log"),
        ],
    )
    # Keep this independent strict-feedback run off the active rubric-teacher pool.
    health_pool_urls = [config.llm.base_url]
    actor = make_llm_pool(config.llm, health_pool_urls)
    critic = make_llm_pool(config.llm, health_pool_urls)
    grader = make_grader(config)
    embedding = OpenAIEmbedder(
        api_key=config.embedding.api_key,
        base_url=config.embedding.base_url,
        model=config.embedding.model,
        provider=config.embedding.provider,
        api_version=config.embedding.api_version,
    )
    vector_dim = len(embedding.embed_single("HealthBench dimension probe"))
    memory = MemoryService(
        llm_provider=critic,
        embedding_provider=embedding,
        strategy_config=StrategyConfiguration(
            BuildStrategy(config.memory.build_strategy),
            RetrieveStrategy(config.memory.retrieve_strategy),
            UpdateStrategy(config.memory.update_strategy),
        ),
        user_id=config.memory.user_id,
        num_workers=5,
        max_keywords=config.memory.max_keywords,
        add_similarity_threshold=config.memory.add_similarity_threshold,
        enable_value_driven=True,
        rl_config=config.rl_config,
        normalize_sim=False,
        normalize_q=False,
        vector_dim=vector_dim,
        latest_memory_per_query=True,
        dedup_by_task_id=False,
    )
    runner = HealthBenchRunner(
        memory_service=memory,
        actor_provider=actor,
        grader_provider=grader,
        critic_provider=critic,
        embedding_provider=embedding,
        data_path=config.experiment.healthbench_data_path,
        run_dir=run_dir,
        vpi_config=config.vpi,
        num_epochs=config.experiment.num_epochs,
        batch_size=config.experiment.batch_size,
        actor_max_inflight=config.experiment.healthbench_actor_max_inflight,
        grader_max_inflight=config.experiment.healthbench_grader_max_inflight,
        seed=config.experiment.random_seed,
        grader_model=config.experiment.healthbench_grader_model,
        actor_include_q_text=config.vpi.healthbench_actor_include_q_text,
    )
    if args.preflight:
        print(
            "healthbench_preflight_ok "
            f"tasks={len(runner.rows)} regions={len(runner.vpi.critics)} "
            f"batch_size={runner.batch_size} textgrad={textgrad.__version__} "
            f"textgrad_path={textgrad.__file__}"
        )
        return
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
            expected_count=args.heldout_expected_count,
            allow_training_overlap=args.heldout_allow_training_overlap,
            include_q_text=not args.heldout_hide_q_text,
        )
        print(json.dumps(evaluator.run(), ensure_ascii=False, indent=2))
        return
    runner.run()


if __name__ == "__main__":
    main()
