# run/run_lcb.py
"""Entry point for running LiveCodeBench benchmark with MemRL."""

import sys
import os
import json
import time
import logging
import argparse
from pathlib import Path

# --- Setup Project Path ---
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from mrl_tg.configs.config import MempConfig
from mrl_tg.service.memory_service import MemoryService
from mrl_tg.service.strategies import (
    BuildStrategy,
    RetrieveStrategy,
    UpdateStrategy,
    StrategyConfiguration,
)
from mrl_tg.providers.llm import OpenAILLM
from mrl_tg.providers.embedding import OpenAIEmbedder
from mrl_tg.run.lcb_runner import LCBRunner


def setup_logging(project_root: Path, name: str):
    log_dir = project_root / "logs" / name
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
    logging.info(f"Logging configured. Log file: {log_filepath}")


logger = logging.getLogger(__name__)


def _default_config_path(project_root: Path) -> Path:
    local = project_root / "configs" / "rl_lcb_config.local.yaml"
    if local.exists():
        return local
    return project_root / "configs" / "rl_lcb_config.yaml"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run LiveCodeBench with MemRL")
    p.add_argument(
        "--config",
        type=str,
        default=str(_default_config_path(project_root)),
        help="Path to YAML config (default: configs/rl_lcb_config[.local].yaml)",
    )
    p.add_argument("--temperature", type=float, default=None, help="Override LLM temperature")
    p.add_argument("--max_tokens", type=int, default=None, help="Override LLM max_tokens")
    p.add_argument("--eval_timeout", type=int, default=None, help="Per-test timeout seconds")
    p.add_argument("--tb_log_dir", type=str, default=None, help="TensorBoard log directory")
    p.add_argument("--tb_overwrite", action="store_true", default=True, help="Overwrite existing TB logs")
    return p.parse_args()


def main():
    args = parse_args()
    try:
        cfg = MempConfig.from_yaml(args.config)
        setup_logging(project_root, cfg.experiment.experiment_name)

        # Log configuration
        cfg_dict = cfg.model_dump()
        for section in ("llm", "embedding"):
            if section in cfg_dict and "api_key" in cfg_dict[section]:
                cfg_dict[section]["api_key"] = cfg_dict[section]["api_key"][:8] + "..."
        logger.info("Configuration:\n%s", json.dumps(cfg_dict, indent=2, default=str))

        # Providers
        llm_provider = OpenAILLM(
            api_key=cfg.llm.api_key,
            base_url=cfg.llm.base_url,
            model=cfg.llm.model,
            default_temperature=(args.temperature if args.temperature is not None else cfg.llm.temperature),
            default_max_tokens=(args.max_tokens if args.max_tokens is not None else cfg.llm.max_tokens),
            stream=True,
        )
        embedding_provider = OpenAIEmbedder(
            api_key=cfg.embedding.api_key,
            base_url=cfg.embedding.base_url,
            model=cfg.embedding.model,
            max_text_len=getattr(cfg.embedding, "max_text_len", 8196),
            max_token_len=getattr(cfg.embedding, "max_token_len", 0),
        )

        # Probe embedding dimension
        probe_vec = embedding_provider.embed_single("dimension probe")
        vector_dim = len(probe_vec)
        logger.info(f"Detected embedding dimension: {vector_dim}")

        # Strategies
        build_strategy = BuildStrategy(cfg.memory.build_strategy)
        retrieve_strategy = RetrieveStrategy(cfg.memory.retrieve_strategy)
        update_strategy = UpdateStrategy(cfg.memory.update_strategy)

        rl_config = cfg.rl_config

        # MemoryService
        memory_service = MemoryService(
            llm_provider=llm_provider,
            embedding_provider=embedding_provider,
            strategy_config=StrategyConfiguration(build_strategy, retrieve_strategy, update_strategy),
            user_id=f"lcb_{os.getpid()}",
            num_workers=cfg.experiment.batch_size,
            max_keywords=cfg.memory.max_keywords,
            add_similarity_threshold=getattr(cfg.memory, "add_similarity_threshold", 0.9),
            enable_value_driven=cfg.experiment.enable_value_driven,
            rl_config=rl_config,
            db_max_concurrency=4,
            sim_norm_mean=getattr(cfg.memory, "sim_norm_mean", None),
            sim_norm_std=getattr(cfg.memory, "sim_norm_std", None),
            normalize_sim=bool(cfg.experiment.normalize_sim),
            normalize_q=bool(cfg.experiment.normalize_q),
            vector_dim=vector_dim,
        )

        # Load checkpoint if configured
        resumed_epoch = 0
        resume_snapshot_path = None
        if cfg.memory.load_from_checkpoint and cfg.memory.checkpoint_path:
            checkpoint_path = Path(cfg.memory.checkpoint_path)
            if not checkpoint_path.is_absolute():
                checkpoint_path = project_root / checkpoint_path
            if checkpoint_path.exists():
                logger.info(f"Loading memory from checkpoint: {checkpoint_path}")
                resumed_epoch = memory_service.load_checkpoint_snapshot(str(checkpoint_path))
                resume_snapshot_path = str(checkpoint_path)
                logger.info(f"Checkpoint loaded from epoch {resumed_epoch}")
            else:
                logger.warning(f"Checkpoint path does not exist: {checkpoint_path}")

        # Resolve data file path
        data_file = cfg.experiment.split_file
        if not Path(data_file).is_absolute():
            data_file = str(project_root / data_file)

        # Runner
        runner = LCBRunner(
            root=project_root,
            memory_service=memory_service,
            llm_provider=llm_provider,
            embedding_provider=embedding_provider,
            exp_name=cfg.experiment.experiment_name,
            data_file=data_file,
            num_epochs=cfg.experiment.num_epochs,
            batch_size=cfg.experiment.batch_size,
            rl_config=rl_config,
            retrieve_k=cfg.memory.k_retrieve,
            mode=cfg.experiment.mode,
            random_seed=cfg.experiment.random_seed,
            valid_interval=cfg.experiment.valid_interval,
            train_valid_split=cfg.experiment.train_valid_split,
            start_epoch=resumed_epoch,
            algorithm=cfg.experiment.algorithm,
            memrl_update_mode=getattr(cfg.experiment, "memrl_update_mode", "batch"),
            memq_update_mode=getattr(cfg.experiment, "memq_update_mode", "epoch"),
            val_before_train=cfg.experiment.val_before_train,
            mem2skill_config=getattr(cfg, "mem2skill", None),
            tb_log_dir=args.tb_log_dir,
            tb_overwrite=args.tb_overwrite,
            temperature=(args.temperature if args.temperature is not None else cfg.llm.temperature),
            max_tokens=(args.max_tokens if args.max_tokens is not None else (cfg.llm.max_tokens or 4096)),
            eval_timeout=(args.eval_timeout if args.eval_timeout is not None else 6),
            resume_checkpoint_path=resume_snapshot_path,
        )
        runner.run()

    except Exception as e:
        logger.error(f"LiveCodeBench experiment failed: {e}", exc_info=True)


if __name__ == "__main__":
    main()
