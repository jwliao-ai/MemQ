# scripts/run_agent_experiment.py
import sys
import os
from pathlib import Path
import logging
import argparse
import json

# --- Setup Project Path ---
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

# --- Setup LLB Path ---
# 确保 LLB 在 sys.path 中，以便导入其组件
LLB_ROOT = project_root / "3rdparty" / "LifelongAgentBench"
if not LLB_ROOT.exists():
    raise RuntimeError(f"LLB directory not found: {LLB_ROOT}")

# Python 3.10 兼容：为 enum.StrEnum 提供兜底实现
try:
    import enum as _enum

    if not hasattr(_enum, "StrEnum"):

        class _StrEnum(str, _enum.Enum):
            pass

        _enum.StrEnum = _StrEnum  # type: ignore[attr-defined]
    import typing as _typing

    if not hasattr(_typing, "reveal_type"):

        def _noop_reveal_type(x):
            return x

        _typing.reveal_type = _noop_reveal_type  # type: ignore[attr-defined]
    if not hasattr(_typing, "Self"):
        _typing.Self = object  # type: ignore[attr-defined]
except Exception:
    pass

if str(LLB_ROOT) not in sys.path:
    sys.path.insert(0, str(LLB_ROOT))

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
from mrl_tg.run.llb_rl_runner import LLBRunner
from mrl_tg.trace.llb_jsonl import apply_trace_env_from_experiment_config


# (The setup_logging function remains the same)
def setup_logging(project_root: Path, name: str):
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

def _default_llb_config_path(project_root: Path) -> Path:
    """Prefer a gitignored local config when present."""
    local_path = project_root / "configs" / "rl_llb_config.local.yaml"
    if local_path.exists():
        return local_path
    return project_root / "configs" / "rl_llb_config.yaml"


def parse_args(project_root: Path) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run LifelongAgentBench (LLB) with MemRL")
    p.add_argument(
        "--resume-run-dir",
        type=str,
        default=None,
        help=(
            "Resume from the latest complete epoch checkpoint in an existing "
            "LLB result directory. The current in-progress epoch is replayed."
        ),
    )
    p.add_argument(
        "--config",
        type=str,
        default=str(_default_llb_config_path(project_root)),
        help=(
            "Path to YAML config. If omitted, prefers configs/rl_llb_config.local.yaml "
            "when it exists, otherwise uses configs/rl_llb_config.yaml."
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


def resolve_resume_checkpoint(run_dir: Path, *, require_vpi: bool) -> dict:
    """Select the newest structurally complete epoch checkpoint."""
    run_dir = run_dir.expanduser().resolve()
    snapshot_root = run_dir / "snapshot"
    if not snapshot_root.is_dir():
        raise ValueError(f"Resume run has no snapshot directory: {snapshot_root}")
    candidates = sorted(
        (
            (int(path.name), path)
            for path in snapshot_root.iterdir()
            if path.is_dir() and path.name.isdigit()
        ),
        reverse=True,
    )
    rejected = []
    for epoch, snapshot_dir in candidates:
        required = [
            snapshot_dir / "snapshot_meta.json",
            snapshot_dir / "vectors.npy",
            snapshot_dir / "payloads.json",
            snapshot_dir / "runner_metrics.json",
        ]
        missing = [path.name for path in required if not path.is_file()]
        vpi_path = run_dir / "vpi" / f"vpi_critic_epoch_{epoch}.json"
        if require_vpi and not vpi_path.is_file():
            missing.append(vpi_path.name)
        if missing:
            rejected.append({"epoch": epoch, "missing": missing})
            continue
        try:
            snapshot_meta = json.loads(
                (snapshot_dir / "snapshot_meta.json").read_text(encoding="utf-8")
            )
            if int(snapshot_meta.get("checkpoint_id", -1)) != epoch:
                raise ValueError("snapshot checkpoint_id mismatch")
            if require_vpi:
                vpi_meta = json.loads(vpi_path.read_text(encoding="utf-8"))
                if int(vpi_meta.get("epoch", -1)) != epoch:
                    raise ValueError("VPI snapshot epoch mismatch")
        except Exception as exc:
            rejected.append({"epoch": epoch, "invalid": str(exc)})
            continue
        marker_path = snapshot_dir / "COMMITTED.json"
        committed = marker_path.is_file()
        if committed:
            marker = json.loads(marker_path.read_text(encoding="utf-8"))
            if int(marker.get("epoch", -1)) != epoch:
                rejected.append({"epoch": epoch, "missing": ["valid COMMITTED.json"]})
                continue
        return {
            "run_dir": run_dir,
            "snapshot_dir": snapshot_dir,
            "epoch": epoch,
            "vpi_path": vpi_path if require_vpi else None,
            "committed": committed,
            "rejected": rejected,
        }
    raise ValueError(
        f"No complete epoch checkpoint found in {snapshot_root}; rejected={rejected}"
    )


def main():
    """
    Main function to initialize all components and start the runner,
    using the correct MemoryService initialization method.
    """
    # --- Experiment Configuration ---

    try:
        # --- 1. INITIALIZE ALL COMPONENTS ---
        logger.info("Initializing all components...")

        # Load Config and Providers
        args = parse_args(project_root)
        config_path = Path(args.config)
        if not config_path.is_absolute():
            config_path = (project_root / config_path).resolve()
        config = MempConfig.from_yaml(str(config_path))
        setup_logging(project_root, config.experiment.experiment_name)
        resume_info = None
        if args.resume_run_dir:
            resume_info = resolve_resume_checkpoint(
                Path(args.resume_run_dir),
                require_vpi=(
                    str(config.experiment.algorithm).lower() == "vpi"
                    and bool(config.vpi.enabled)
                ),
            )
            logger.warning(
                "RESUME selected epoch=%s committed=%s source=%s; any partial "
                "work after that epoch will be replayed",
                resume_info["epoch"],
                resume_info["committed"],
                resume_info["run_dir"],
            )
            if not resume_info["committed"]:
                logger.warning(
                    "RESUME source predates COMMITTED.json; structural file checks "
                    "passed, but this is a legacy checkpoint"
                )

        # Optional JSONL tracing config (env vars take precedence).
        apply_trace_env_from_experiment_config(config.experiment)

        llm_provider = OpenAILLM(
            api_key=config.llm.api_key,
            base_url=config.llm.base_url,
            model=config.llm.model,
            default_temperature=config.llm.temperature,
            default_max_tokens=config.llm.max_tokens,
            stream=True,
            provider=config.llm.provider,
            api_version=config.llm.api_version,
        )
        embedding_provider = OpenAIEmbedder(
            api_key=config.embedding.api_key,
            base_url=config.embedding.base_url,
            model=config.embedding.model,
            provider=config.embedding.provider,
            api_version=config.embedding.api_version,
        )

        # --- Use the detailed MemoryService setup from your demo script ---
        logger.info("Configuring and initializing MemoryService...")
        user_id = f"live_agent_exp_{os.getpid()}"
        build_strategy = BuildStrategy(config.memory.build_strategy)
        retrieve_strategy = RetrieveStrategy(config.memory.retrieve_strategy)
        update_strategy = UpdateStrategy(config.memory.update_strategy)

        # Note: MemOS config validation does not allow 'api_version', so we rely on env vars.
        if config.llm.provider == "azure":
            os.environ["OPENAI_API_TYPE"] = "azure"
        if config.llm.api_version:
            os.environ["OPENAI_API_VERSION"] = config.llm.api_version

        # rl_config:

        enable_value_driven = config.experiment.enable_value_driven
        rl_config = config.rl_config
        # LLB-only: optionally enforce a Q-value floor (memory_rl-style).
        # Keep the knob under experiment.* so other benchmarks are unaffected.
        if getattr(config.experiment, "llb_q_floor", None) is not None:
            try:
                # pydantic v2
                rl_config = rl_config.model_copy(
                    update={"q_floor": float(config.experiment.llb_q_floor)}
                )
            except Exception:
                # best-effort fallback for non-pydantic configs
                try:
                    setattr(rl_config, "q_floor", float(config.experiment.llb_q_floor))
                except Exception:
                    pass
        logger.info(
            "LLB effective q_floor=%s (experiment.llb_q_floor=%s)",
            getattr(rl_config, "q_floor", None),
            getattr(config.experiment, "llb_q_floor", None),
        )

        logger.info("Config:\n%s", config.model_dump_json(indent=2))

        # Probe embedding dimension from the provider
        probe_vec = embedding_provider.embed_single("dimension probe")
        vector_dim = len(probe_vec)
        logger.info(f"Detected embedding dimension: {vector_dim}")

        # Initialize MemoryService with providers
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
            adjustment_include_failed_trajectory=bool(
                config.memory.adjustment_include_failed_trajectory
            ),
            enable_value_driven=enable_value_driven,
            rl_config=rl_config,
            # Optionally normalize similarity (z-score) and/or Q (max-scaling) for retrieval scoring.
            normalize_sim=bool(config.experiment.normalize_sim),
            normalize_q=bool(config.experiment.normalize_q),
            # LLB-only: optionally deduplicate final top-k retrieved memories by task_id.
            dedup_by_task_id=bool(
                getattr(config.experiment, "llb_dedup_by_task_id", False)
                or getattr(
                    config.experiment,
                    "llb_latest_memory_per_query",
                    False,
                )
            ),
            latest_memory_per_query=bool(getattr(
                config.experiment,
                "llb_latest_memory_per_query",
                False,
            )),
            vector_dim=vector_dim,
        )

        # Load from checkpoint if configured
        resumed_epoch = 0  # Default: start from beginning
        loaded_checkpoint_path = None
        checkpoint_value = (
            str(resume_info["snapshot_dir"])
            if resume_info is not None
            else config.memory.checkpoint_path
        )
        should_load_checkpoint = bool(
            resume_info is not None or config.memory.load_from_checkpoint
        )
        if should_load_checkpoint and checkpoint_value:
            checkpoint_path = Path(checkpoint_value)
            if not checkpoint_path.is_absolute():
                checkpoint_path = project_root / checkpoint_path

            if checkpoint_path.exists():
                logger.info(f"Loading memory from checkpoint: {checkpoint_path}")
                try:
                    resumed_epoch = memory_service.load_checkpoint_snapshot(
                        str(checkpoint_path)
                    )
                    loaded_checkpoint_path = checkpoint_path
                    logger.info(
                        f"✓ Checkpoint loaded successfully from epoch {resumed_epoch}"
                    )
                except Exception as e:
                    logger.error(f"Failed to load checkpoint: {e}", exc_info=True)
                    raise
            else:
                logger.warning(f"Checkpoint path does not exist: {checkpoint_path}")
                logger.warning("Starting with fresh memory service")

        logger.info("All components initialized successfully.")

        # Initialize the Runner with the fully constructed components
        # Note: LLBRunner will create LanguageModelAgent instances internally using the adapter
        runner = LLBRunner(
            root=project_root,
            memory_service=memory_service,
            llm_provider=llm_provider,
            embedding_provider=embedding_provider,
            exp_name=config.experiment.experiment_name,
            random_seed=config.experiment.random_seed,
            num_epochs=config.experiment.num_epochs,
            batch_size=config.experiment.batch_size,
            max_steps=config.experiment.max_steps,
            rl_config=rl_config,
            bon=config.experiment.bon,
            retrieve_k=config.memory.k_retrieve,
            mode=config.experiment.mode,
            # enable_value_driven=enable_value_driven,
            task=config.experiment.task,
            split_file=config.experiment.split_file,
            valid_interval=config.experiment.valid_interval,
            # Backwards/forwards compatible naming across configs:
            # - older code used "train_set_ratio"
            # - current configs use "dataset_ratio"
            train_set_ratio=getattr(
                config.experiment,
                "train_set_ratio",
                getattr(config.experiment, "dataset_ratio", 1.0),
            ),
            start_epoch=resumed_epoch,  # Resume from the checkpoint epoch
            algorithm=config.experiment.algorithm,
            memrl_update_mode=config.experiment.memrl_update_mode,
            memq_update_mode=config.experiment.memq_update_mode,
            val_before_train=config.experiment.val_before_train,
            valid_file=config.experiment.valid_file,  # Get from config
            mem2skill_config=config.mem2skill,
            tb_log_dir=args.tb_log_dir,
            tb_overwrite=args.tb_overwrite,
            limit=getattr(config.experiment, "limit", None),
            os_timeout=int(getattr(config.experiment, "os_timeout", 20)),
            vpi_config=config.vpi,
            vpi_resume_path=(
                str(resume_info["vpi_path"])
                if resume_info is not None and resume_info["vpi_path"] is not None
                else getattr(config.experiment, "vpi_resume_path", None)
            ),
            resume_checkpoint_dir=(
                str(loaded_checkpoint_path)
                if loaded_checkpoint_path is not None
                else None
            ),
            strict_trajectory_count=bool(
                getattr(config.experiment, "strict_trajectory_count", False)
            ),
            trajectory_retry_attempts=int(
                getattr(config.experiment, "trajectory_retry_attempts", 0)
            ),
            trajectory_retry_backoff_seconds=float(
                getattr(config.experiment, "trajectory_retry_backoff_seconds", 3.0)
            ),
        )
        # --- RUN THE EXPERIMENT ---
        runner.run()

    except Exception as e:
        logger.error(
            f"An unhandled error occurred during the experiment: {e}", exc_info=True
        )
        raise


if __name__ == "__main__":
    main()
