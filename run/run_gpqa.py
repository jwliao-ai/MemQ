import sys
import os
from pathlib import Path
import logging
import argparse

# --- Setup Project Path ---
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

# --- Import all our components ---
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
from mrl_tg.run.gpqa_runner import GPQARunner


def setup_logging(project_root: Path, name: str) -> None:
    log_dir = project_root / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    import time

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
    """Prefer a gitignored local config when present."""
    local = project_root / "configs" / "rl_gpqa_config.local.yaml"
    if local.exists():
        return local
    return project_root / "configs" / "rl_gpqa_config.yaml"


def parse_args(project_root: Path) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run GPQA with MemRL")
    p.add_argument(
        "--config",
        type=str,
        default=str(_default_config_path(project_root)),
        help=(
            "Path to YAML config. If omitted, prefers configs/rl_gpqa_config.local.yaml "
            "when it exists, otherwise uses configs/rl_gpqa_config.yaml."
        ),
    )
    p.add_argument(
        "--tb_log_dir",
        type=str,
        default=None,
        help="Path to an existing TensorBoard log dir to continue from on resume",
    )
    p.add_argument(
        "--tb_overwrite",
        action="store_true",
        default=True,
        help="Write directly into tb_log_dir (default when tb_log_dir is given)",
    )
    p.add_argument(
        "--no_tb_overwrite",
        dest="tb_overwrite",
        action="store_false",
        help="Copy events from tb_log_dir to a new dir instead of writing in-place",
    )
    return p.parse_args()


def main() -> None:
    """
    Main entry point: wire config -> providers -> MemoryService -> GPQARunner and run.
    """
    try:
        # --- 1. Parse args and load config ---
        args = parse_args(project_root)
        config_path = Path(args.config)
        if not config_path.is_absolute():
            config_path = (project_root / config_path).resolve()
        config = MempConfig.from_yaml(str(config_path))

        # --- 2. Setup logging ---
        setup_logging(project_root, config.experiment.experiment_name)
        logger.info("Initializing all components...")
        logger.info("Config:\n%s", config.model_dump_json(indent=2))

        # --- 3. Create LLM provider ---
        llm_provider = OpenAILLM(
            api_key=config.llm.api_key,
            base_url=config.llm.base_url,
            model=config.llm.model,
            default_temperature=config.llm.temperature,
            default_max_tokens=config.llm.max_tokens,
            provider=config.llm.provider,
            api_version=config.llm.api_version,
        )

        # --- 4. Create Embedding provider ---
        embedding_provider = OpenAIEmbedder(
            api_key=config.embedding.api_key,
            base_url=config.embedding.base_url,
            model=config.embedding.model,
            provider=config.embedding.provider,
            api_version=config.embedding.api_version,
        )

        # --- 5. Build strategies and create MemoryService ---
        logger.info("Configuring and initializing MemoryService...")

        # Propagate Azure API version through env vars (MemOS config validation
        # does not accept api_version directly).
        if config.llm.provider == "azure":
            os.environ["OPENAI_API_TYPE"] = "azure"
        if config.llm.api_version:
            os.environ["OPENAI_API_VERSION"] = config.llm.api_version

        enable_value_driven = config.experiment.enable_value_driven
        rl_config = config.rl_config

        build_strategy = BuildStrategy(config.memory.build_strategy)
        retrieve_strategy = RetrieveStrategy(config.memory.retrieve_strategy)
        update_strategy = UpdateStrategy(config.memory.update_strategy)

        # --- 6. Probe embedding dimension ---
        probe_vec = embedding_provider.embed_single("dimension probe")
        vector_dim = len(probe_vec)
        logger.info(f"Detected embedding dimension: {vector_dim}")

        memory_service = MemoryService(
            llm_provider=llm_provider,
            embedding_provider=embedding_provider,
            strategy_config=StrategyConfiguration(
                build_strategy, retrieve_strategy, update_strategy
            ),
            user_id=config.memory.user_id,
            num_workers=config.experiment.batch_size,
            max_keywords=config.memory.max_keywords,
            add_similarity_threshold=config.memory.add_similarity_threshold,
            enable_value_driven=enable_value_driven,
            rl_config=rl_config,
            normalize_sim=bool(config.experiment.normalize_sim),
            normalize_q=bool(config.experiment.normalize_q),
            vector_dim=vector_dim,
        )

        # --- 7. Handle checkpoint resume ---
        resumed_epoch = 0
        resume_checkpoint_dir: str | None = None
        vpi_resume_path: str | None = None
        if config.memory.load_from_checkpoint and config.memory.checkpoint_path:
            checkpoint_path = Path(config.memory.checkpoint_path)
            if not checkpoint_path.is_absolute():
                checkpoint_path = project_root / checkpoint_path

            if checkpoint_path.exists():
                logger.info(f"Loading memory from checkpoint: {checkpoint_path}")
                try:
                    resumed_epoch = memory_service.load_checkpoint_snapshot(
                        str(checkpoint_path)
                    )
                    # Resolve snapshot dir for eval-only sweep
                    _cp = checkpoint_path
                    if (_cp / "snapshot_meta.json").exists():
                        resume_checkpoint_dir = str(_cp.parent)
                    elif _cp.is_dir():
                        resume_checkpoint_dir = str(_cp)
                    logger.info(
                        f"Checkpoint loaded successfully from epoch {resumed_epoch}"
                    )
                    search_roots = [
                        checkpoint_path,
                        checkpoint_path.parent,
                        checkpoint_path.parent.parent,
                    ]
                    candidates = []
                    for root in search_roots:
                        candidates.extend(root.glob("vpi/vpi_critic_epoch_*.json"))
                    if candidates:
                        vpi_resume_path = str(
                            max(candidates, key=lambda path: path.stat().st_mtime)
                        )
                        logger.info("Found VPI critic snapshot: %s", vpi_resume_path)
                except Exception as e:
                    logger.error(f"Failed to load checkpoint: {e}", exc_info=True)
                    raise
            else:
                logger.warning(f"Checkpoint path does not exist: {checkpoint_path}")
                logger.warning("Starting with fresh memory service")

        logger.info("All components initialized successfully.")

        # --- 8. Create GPQARunner ---
        runner = GPQARunner(
            root=project_root,
            memory_service=memory_service,
            llm_provider=llm_provider,
            embedding_provider=embedding_provider,
            exp_name=config.experiment.experiment_name,
            gpqa_data_dir=config.experiment.gpqa_data_path or "",
            gpqa_variant=config.experiment.gpqa_dataset,
            gpqa_prompt_type=config.experiment.gpqa_prompt_type,
            gpqa_use_few_shot=getattr(config.experiment, "gpqa_use_few_shot", False),
            num_epochs=config.experiment.num_epochs,
            batch_size=config.experiment.batch_size,
            rl_config=rl_config,
            retrieve_k=config.memory.k_retrieve,
            random_seed=config.experiment.random_seed,
            dataset_ratio=getattr(config.experiment, "dataset_ratio", 1.0),
            train_valid_split=config.experiment.train_valid_split,
            start_epoch=resumed_epoch,
            algorithm=config.experiment.algorithm,
            memrl_update_mode=config.experiment.memrl_update_mode,
            memq_update_mode=config.experiment.memq_update_mode,
            val_before_train=config.experiment.val_before_train,
            valid_interval=config.experiment.valid_interval,
            mem2skill_config=config.mem2skill,
            tb_log_dir=args.tb_log_dir,
            tb_overwrite=args.tb_overwrite,
            split_file=str(project_root / config.experiment.split_file) if getattr(config.experiment, "split_file", "") else "",
            mode=config.experiment.mode,
            resume_checkpoint_dir=resume_checkpoint_dir,
            strip_success_trajectory=getattr(config.experiment, "strip_success_trajectory", False),
            vpi_config=config.vpi,
            vpi_resume_path=vpi_resume_path,
        )

        # --- 9. Run ---
        runner.run()

    except Exception as e:
        logger.error(
            f"An unhandled error occurred during the experiment: {e}", exc_info=True
        )


if __name__ == "__main__":
    main()
