"""Run MemRL or MemQ on AutomationBench."""

# ruff: noqa: E402

from __future__ import annotations

import argparse
import importlib.metadata
import json
import logging
import os
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from mrl_tg.configs.config import MempConfig
from mrl_tg.providers.embedding import OpenAIEmbedder
from mrl_tg.providers.llm import OpenAILLM
from mrl_tg.run.automationbench_runner import AutomationBenchRunner
from mrl_tg.service.memory_service import MemoryService
from mrl_tg.service.strategies import (
    BuildStrategy,
    RetrieveStrategy,
    StrategyConfiguration,
    UpdateStrategy,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run MemRL/MemQ on AutomationBench")
    parser.add_argument("--config", required=True)
    return parser.parse_args()


def setup_logging(name: str) -> Path:
    log_dir = PROJECT_ROOT / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    path = log_dir / f"{name}_{time.strftime('%Y%m%d-%H%M%S')}.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[logging.FileHandler(path), logging.StreamHandler(sys.stdout)],
        force=True,
    )
    for noisy in ("httpx", "httpcore", "openai", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    return path


def sanitized_config(config: MempConfig) -> dict:
    payload = config.model_dump(mode="json")

    def scrub(value):
        if isinstance(value, dict):
            return {
                key: (
                    "***REDACTED***"
                    if any(token in key.lower() for token in ("api_key", "secret"))
                    else scrub(child)
                )
                for key, child in value.items()
            }
        if isinstance(value, list):
            return [scrub(child) for child in value]
        return value

    return scrub(payload)


def load_official_textgrad() -> None:
    """Pin official TextGrad before lazy-importing the VPI implementation."""
    original_path = list(sys.path)
    try:
        sys.path = [
            entry
            for entry in sys.path
            if Path(entry or os.getcwd()).resolve() != PROJECT_ROOT
        ]
        import textgrad
    finally:
        sys.path = original_path
    if importlib.metadata.version("textgrad") != "0.1.8":
        raise RuntimeError("AutomationBench VPI requires official textgrad==0.1.8")
    if PROJECT_ROOT in Path(textgrad.__file__).resolve().parents:
        raise RuntimeError(
            f"Refusing vendored TextGrad at {textgrad.__file__}; use official site-packages"
        )


def main() -> None:
    args = parse_args()
    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = (PROJECT_ROOT / config_path).resolve()
    config = MempConfig.from_yaml(str(config_path))
    log_path = setup_logging(config.experiment.experiment_name)
    logger = logging.getLogger(__name__)
    if not os.environ.get(config.automationbench.actor_api_key_env):
        os.environ[config.automationbench.actor_api_key_env] = config.llm.api_key
    logger.info("Log file: %s", log_path)
    logger.info(
        "Config:\n%s",
        json.dumps(sanitized_config(config), ensure_ascii=False, indent=2),
    )
    output_dir = Path(config.experiment.output_dir)
    if not output_dir.is_absolute():
        output_dir = PROJECT_ROOT / output_dir
    telemetry_dir = output_dir / "telemetry"
    telemetry_dir.mkdir(parents=True, exist_ok=True)
    if str(config.experiment.algorithm).lower() in {
        "vpi",
        "memrl_textgrad",
        "memrl_textgrad_rerank",
    }:
        load_official_textgrad()
    llm_provider = OpenAILLM(
        api_key=config.llm.api_key,
        base_url=config.llm.base_url,
        model=config.llm.model,
        default_temperature=config.llm.temperature,
        default_max_tokens=config.llm.memory_max_tokens or config.llm.max_tokens,
        provider=config.llm.provider,
        api_version=config.llm.api_version,
        token_log_path=str(
            telemetry_dir / "memory_tokens.jsonl"
        ),
        request_timeout=float(config.automationbench.call_timeout),
    )
    embedding_provider = OpenAIEmbedder(
        api_key=config.embedding.api_key,
        base_url=config.embedding.base_url,
        model=config.embedding.model,
        max_text_len=config.embedding.max_text_len,
        max_token_len=config.embedding.max_token_len,
        provider=config.embedding.provider,
        api_version=config.embedding.api_version,
        token_log_path=str(
            telemetry_dir / "embedding_tokens.jsonl"
        ),
    )
    vector_dim = len(embedding_provider.embed_single("dimension probe"))
    memory_service = MemoryService(
        llm_provider=llm_provider,
        embedding_provider=embedding_provider,
        strategy_config=StrategyConfiguration(
            BuildStrategy(config.memory.build_strategy),
            RetrieveStrategy(config.memory.retrieve_strategy),
            UpdateStrategy(config.memory.update_strategy),
        ),
        user_id=f"automationbench_{config.experiment.algorithm}_{os.getpid()}",
        num_workers=min(
            config.experiment.batch_size, config.automationbench.max_concurrent
        ),
        max_keywords=config.memory.max_keywords,
        add_similarity_threshold=config.memory.add_similarity_threshold,
        enable_value_driven=config.experiment.enable_value_driven,
        rl_config=config.rl_config,
        vector_dim=vector_dim,
        normalize_sim=config.experiment.normalize_sim,
        normalize_q=config.experiment.normalize_q,
        sim_norm_mean=config.memory.sim_norm_mean,
        sim_norm_std=config.memory.sim_norm_std,
    )
    loaded_checkpoint_id = None
    if config.memory.load_from_checkpoint:
        if not config.memory.checkpoint_path:
            raise ValueError(
                "memory.checkpoint_path is required when load_from_checkpoint=true"
            )
        loaded_checkpoint_id = memory_service.load_checkpoint_snapshot(
            config.memory.checkpoint_path
        )
        logger.info(
            "Loaded memory checkpoint epoch=%s from %s",
            loaded_checkpoint_id,
            config.memory.checkpoint_path,
        )
        expected_previous_epoch = int(config.experiment.start_epoch) - 1
        if loaded_checkpoint_id != expected_previous_epoch:
            raise ValueError(
                "Continuation mismatch: loaded checkpoint epoch "
                f"{loaded_checkpoint_id}, but start_epoch={config.experiment.start_epoch}"
            )
    runner = AutomationBenchRunner(
        memory_service=memory_service,
        config=config,
        output_dir=output_dir,
    )
    runner.run()


if __name__ == "__main__":
    main()
