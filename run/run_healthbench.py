#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import logging
import os
import subprocess
import sys
import threading
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

import textgrad

if importlib.metadata.version("textgrad") != "0.1.8":
    raise RuntimeError("HealthBench VPI requires official textgrad==0.1.8")
if PROJECT_ROOT in Path(textgrad.__file__).resolve().parents:
    raise RuntimeError(
        f"Refusing vendored TextGrad at {textgrad.__file__}; use official site-packages"
    )

from memq.configs.config import MempConfig
from memq.providers.embedding import OpenAIEmbedder
from memq.providers.llm import OpenAILLM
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
    return parser.parse_args()


def make_llm(
    config,
    *,
    base_url: str | None = None,
    model: str | None = None,
    api_key: str | None = None,
    provider: str | None = None,
    api_version: str | None = None,
    max_tokens: int | None = None,
    token_log_path: Path | None = None,
    request_timeout: float = 180.0,
):
    return OpenAILLM(
        api_key=api_key or config.api_key,
        base_url=base_url or config.base_url,
        model=model or config.model,
        default_temperature=0.0,
        default_max_tokens=max_tokens or config.max_tokens,
        provider=provider or config.provider,
        api_version=api_version if api_version is not None else config.api_version,
        token_log_path=str(token_log_path) if token_log_path else None,
        request_timeout=request_timeout,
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

    def usage_snapshot(self):
        snapshots = [provider.usage_snapshot() for provider in self.providers]
        keys = set().union(*(snapshot.keys() for snapshot in snapshots))
        return {
            key: sum(int(snapshot.get(key, 0)) for snapshot in snapshots)
            for key in keys
        }


def make_llm_pool(config, urls, *, model: str | None = None):
    return RoundRobinLLM([
        make_llm(config, base_url=url, model=model) for url in urls
    ])


def main() -> None:
    args = parse_args()
    config = MempConfig.from_yaml(args.config)
    output_dir = Path(config.experiment.output_dir)
    if not output_dir.is_absolute():
        output_dir = PROJECT_ROOT / output_dir
    run_dir = output_dir / config.experiment.experiment_name
    run_dir.mkdir(parents=True, exist_ok=True)
    config_path = Path(args.config).resolve()
    try:
        source_commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True
        ).strip()
        tracked_dirty = bool(subprocess.check_output(
            ["git", "status", "--short", "--untracked-files=no"],
            cwd=PROJECT_ROOT,
            text=True,
        ).strip())
    except (OSError, subprocess.CalledProcessError):
        source_commit = "unknown"
        tracked_dirty = True
    provenance = {
        "source_commit": source_commit,
        "tracked_worktree_dirty": tracked_dirty,
        "config_path": str(config_path),
        "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
    }
    (run_dir / "run_provenance.json").write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    logging.basicConfig(
        level=getattr(logging, config.experiment.log_level.upper(), logging.INFO),
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(run_dir / "healthbench_vpi.log"),
        ],
    )
    token_dir = run_dir / "token_usage"
    token_dir.mkdir(parents=True, exist_ok=True)
    request_timeout = config.experiment.healthbench_request_timeout_seconds
    actor = make_llm(
        config.llm,
        token_log_path=token_dir / "actor.jsonl",
        request_timeout=request_timeout,
    )
    critic = make_llm(
        config.llm,
        base_url=config.experiment.healthbench_critic_base_url,
        token_log_path=token_dir / "critic.jsonl",
        request_timeout=request_timeout,
    )
    grader = make_llm(
        config.llm,
        api_key=(
            config.experiment.healthbench_grader_api_key
            or config.llm.api_key
        ),
        base_url=config.experiment.healthbench_grader_base_url,
        model=config.experiment.healthbench_grader_model,
        provider=config.experiment.healthbench_grader_provider,
        api_version=config.experiment.healthbench_grader_api_version,
        max_tokens=config.experiment.healthbench_grader_max_tokens,
        token_log_path=token_dir / "grader.jsonl",
        request_timeout=request_timeout,
    )
    embedding = OpenAIEmbedder(
        api_key=config.embedding.api_key,
        base_url=config.embedding.base_url,
        model=config.embedding.model,
        provider=config.embedding.provider,
        api_version=config.embedding.api_version,
        token_log_path=str(token_dir / "embedding.jsonl"),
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
        expected_count=config.experiment.healthbench_expected_count,
        actor_max_inflight=config.experiment.healthbench_actor_max_inflight,
        grader_max_inflight=config.experiment.healthbench_grader_max_inflight,
        seed=config.experiment.random_seed,
        grader_model=config.experiment.healthbench_grader_model,
        actor_include_q_text=config.vpi.healthbench_actor_include_q_text,
        actor_temperature=config.experiment.healthbench_actor_temperature,
        disable_actor_thinking=config.vpi.disable_actor_thinking,
    )
    if args.preflight:
        print(
            "healthbench_preflight_ok "
            f"tasks={len(runner.rows)} regions={len(runner.vpi.critics)} "
            f"batch_size={runner.batch_size} textgrad={textgrad.__version__} "
            f"textgrad_path={textgrad.__file__}"
        )
        return
    runner.run()


if __name__ == "__main__":
    main()
