"""Entry point for BFCL Multi-Turn experiments with MemRL2."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

# Project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from memq.configs.config import MemQConfig
from memq.providers.llm import OpenAILLM
from memq.providers.circuit_breaker import build_shared_llm_circuit_breaker
from memq.providers.embedding import OpenAIEmbedder
from memq.service.memory_service import MemoryService
from memq.service.strategies import (
    StrategyConfiguration,
    BuildStrategy,
    RetrieveStrategy,
    UpdateStrategy,
)
from memq.run.bfcl_rl_runner import BFCLRunner
from memq.run.experiment_logger import sanitize_experiment_config
from memq.trace.llb_jsonl import apply_trace_env_from_experiment_config


def setup_logging(project_root: Path, name: str):
    log_dir = project_root / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_filename = f"{name}_{time.strftime('%Y%m%d-%H%M%S')}.log"
    log_filepath = log_dir / log_filename
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)
    if root_logger.hasHandlers():
        root_logger.handlers.clear()
    formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )
    file_handler = logging.FileHandler(log_filepath)
    file_handler.setFormatter(formatter)
    root_logger.addHandler(file_handler)
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)
    # Silence noisy third-party loggers on console (still written to file)
    for noisy in ("httpx", "httpcore", "openai", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    logging.info(f"Logging configured. Log file: {log_filepath}")


logger = logging.getLogger(__name__)


def _default_bfcl_config_path(project_root: Path) -> Path:
    """Prefer a gitignored local config when present."""
    local_path = project_root / "configs" / "rl_bfcl_config.local.yaml"
    if local_path.exists():
        return local_path
    return project_root / "configs" / "rl_bfcl_config.yaml"


def parse_args(project_root: Path) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run BFCL Multi-Turn with MemRL2")
    parser.add_argument(
        "--config",
        type=str,
        default=str(_default_bfcl_config_path(project_root)),
        help=(
            "Path to YAML config. If omitted, prefers configs/rl_bfcl_config.local.yaml "
            "when it exists, otherwise uses configs/rl_bfcl_config.yaml."
        ),
    )
    parser.add_argument(
        "--categories",
        type=str,
        default="multi_turn_base,multi_turn_miss_func,multi_turn_miss_param,multi_turn_long_context",
        help="Comma-separated BFCL categories to run",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Override num_epochs from config",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Limit number of tasks (0 = all)",
    )
    return parser.parse_args()


def main() -> None:
    try:
        logger.info("Initializing all components...")

        # Load Config and Providers
        args = parse_args(PROJECT_ROOT)
        config_path = Path(args.config)
        if not config_path.is_absolute():
            config_path = (PROJECT_ROOT / config_path).resolve()
        config = MemQConfig.from_yaml(str(config_path))
        setup_logging(PROJECT_ROOT, config.experiment.experiment_name)

        # Optional JSONL tracing config (env vars take precedence).
        apply_trace_env_from_experiment_config(config.experiment)

        categories = [c.strip() for c in args.categories.split(",")]
        logger.info(f"Categories: {categories}")
        logger.info(f"Algorithm: {config.experiment.algorithm}")

        # Create providers (aligned with run_llb.py)
        circuit_breaker = build_shared_llm_circuit_breaker(
            config.llm_circuit_breaker,
            logger_obj=logger,
        )
        # llm_provider is used for memory operations (reflection),
        # NOT for BFCL inference (which uses its own handler with max_tokens).
        memory_max_tokens = config.llm.memory_max_tokens or config.llm.max_tokens
        llm_provider = OpenAILLM(
            api_key=config.llm.api_key,
            base_url=config.llm.base_url,
            model=config.llm.model,
            default_temperature=config.llm.temperature,
            default_max_tokens=memory_max_tokens,
            provider=config.llm.provider,
            api_version=config.llm.api_version,
            circuit_breaker=circuit_breaker,
        )
        embedding_provider = OpenAIEmbedder(
            api_key=config.embedding.api_key,
            base_url=config.embedding.base_url,
            model=config.embedding.model,
            max_text_len=config.embedding.max_text_len,
            provider=config.embedding.provider,
            api_version=config.embedding.api_version,
        )

        # Azure env vars
        if config.llm.provider == "azure":
            os.environ["OPENAI_API_TYPE"] = "azure"
        if config.llm.api_version:
            os.environ["OPENAI_API_VERSION"] = config.llm.api_version

        # Build MemoryService
        user_id = f"bfcl_agent_exp_{os.getpid()}"
        build_strategy = BuildStrategy(config.memory.build_strategy)
        retrieve_strategy = RetrieveStrategy(config.memory.retrieve_strategy)
        update_strategy = UpdateStrategy(config.memory.update_strategy)

        # rl_config
        enable_value_driven = config.experiment.enable_value_driven
        rl_config = config.rl_config

        logger.info(
            "Config:\n%s",
            json.dumps(
                sanitize_experiment_config(config),
                ensure_ascii=False,
                indent=2,
            ),
        )

        # Probe embedding dimension from the provider
        probe_vec = embedding_provider.embed_single("dimension probe")
        vector_dim = len(probe_vec)
        logger.info(f"Detected embedding dimension: {vector_dim}")

        # Initialize MemoryService
        memory_service = MemoryService(
            llm_provider=llm_provider,
            embedding_provider=embedding_provider,
            strategy_config=StrategyConfiguration(
                build_strategy, retrieve_strategy, update_strategy
            ),
            user_id=user_id,
            num_workers=config.experiment.batch_size,
            max_keywords=config.memory.max_keywords,
            add_similarity_threshold=config.memory.add_similarity_threshold,
            enable_value_driven=enable_value_driven,
            rl_config=rl_config,
            normalize_q=bool(getattr(config.experiment, "normalize_q", True)),
            dedup_by_task_id=bool(getattr(config.experiment, "llb_dedup_by_task_id", False)),
            vector_dim=vector_dim,
        )

        # Load from checkpoint if configured
        resumed_epoch = 0
        resume_checkpoint_dir: str | None = None
        if config.memory.load_from_checkpoint and config.memory.checkpoint_path:
            checkpoint_path = Path(config.memory.checkpoint_path)
            if not checkpoint_path.is_absolute():
                checkpoint_path = PROJECT_ROOT / checkpoint_path

            if checkpoint_path.exists():
                logger.info(f"Loading memory from checkpoint: {checkpoint_path}")
                try:
                    resumed_epoch = memory_service.load_checkpoint_snapshot(
                        str(checkpoint_path)
                    )
                    # Resolve the snapshot directory for runner_metrics restoration.
                    # checkpoint_path may be the snapshot/ parent or a specific epoch dir.
                    _cp = checkpoint_path
                    if (_cp / "snapshot_meta.json").exists():
                        # Specific epoch dir — parent is the snapshot/ root
                        resume_checkpoint_dir = str(_cp.parent)
                    elif _cp.is_dir():
                        # snapshot/ parent dir — keep as-is
                        resume_checkpoint_dir = str(_cp)
                    logger.info(
                        f"Checkpoint loaded successfully from epoch {resumed_epoch}"
                    )
                except Exception as e:
                    logger.error(f"Failed to load checkpoint: {e}", exc_info=True)
                    raise
            else:
                logger.warning(f"Checkpoint path does not exist: {checkpoint_path}")
                logger.warning("Starting with fresh memory service")

        logger.info("All components initialized successfully.")

        # Create runner
        num_epochs = args.epochs or config.experiment.num_epochs
        runner = BFCLRunner(
            root=PROJECT_ROOT,
            memory_service=memory_service,
            llm_provider=llm_provider,
            embedding_provider=embedding_provider,
            exp_name=config.experiment.experiment_name,
            categories=categories,
            data_root=str(
                PROJECT_ROOT
                / "3rdparty"
                / "gorilla"
                / "berkeley-function-call-leaderboard"
                / "bfcl_eval"
                / "data"
            ),
            num_epoch=num_epochs,
            batch_size=config.experiment.batch_size,
            retrieve_k=config.memory.k_retrieve,
            limit=args.limit,
            rl_config=rl_config,
            algorithm=config.experiment.algorithm,
            memrl_update_mode=getattr(config.experiment, "memrl_update_mode", "batch"),
            memq_update_mode=getattr(config.experiment, "memq_update_mode", "epoch"),
            random_seed=config.experiment.random_seed,
            start_epoch=resumed_epoch + 1 if resumed_epoch > 0 else 0,
            mode=config.experiment.mode,
            llm_api_key=config.llm.api_key,
            llm_base_url=config.llm.base_url or "",
            llm_model=config.llm.model,
            llm_temperature=config.llm.temperature,
            llm_max_tokens=config.llm.max_tokens,
            split_file=str(PROJECT_ROOT / config.experiment.split_file) if config.experiment.split_file else "",
            valid_interval=config.experiment.valid_interval,
            val_before_train=config.experiment.val_before_train,
            valid_file=config.experiment.valid_file,
            logger_backend=config.experiment.logger,
            swanlab_project=config.experiment.swanlab_project,
            swanlab_workspace=config.experiment.swanlab_workspace,
            experiment_config=config.model_dump(mode="json"),
            output_dir=str(PROJECT_ROOT / config.experiment.output_dir) if config.experiment.output_dir else None,
            resume_checkpoint_dir=resume_checkpoint_dir,
            strip_success_trajectory=getattr(config.experiment, "strip_success_trajectory", False),
        )

        # Run
        logger.info("Starting BFCL Multi-Turn experiment...")
        runner.run()
        logger.info("Experiment complete.")

    except Exception as e:
        logger.error(
            f"An unhandled error occurred during the experiment: {e}", exc_info=True
        )


if __name__ == "__main__":
    main()
