"""Entry point for running DSBench Data Analysis with MemQ."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from memq.configs.config import MemQConfig
from memq.providers.circuit_breaker import build_shared_llm_circuit_breaker
from memq.providers.embedding import OpenAIEmbedder
from memq.providers.llm import OpenAILLM
from memq.run.dsbench_runner import DSBenchRunner
from memq.run.experiment_logger import sanitize_experiment_config
from memq.service.memory_service import MemoryService
from memq.service.strategies import (
    BuildStrategy,
    RetrieveStrategy,
    StrategyConfiguration,
    UpdateStrategy,
)


logger = logging.getLogger(__name__)


def setup_logging(name: str) -> None:
    log_dir = project_root / "logs" / name
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{name}_{time.strftime('%Y%m%d-%H%M%S')}.log"
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)
    root_logger.handlers.clear()
    formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )
    file_handler = logging.FileHandler(log_path)
    file_handler.setFormatter(formatter)
    root_logger.addHandler(file_handler)
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)
    logger.info("Logging configured: %s", log_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run DSBench Data Analysis with MemQ"
    )
    parser.add_argument(
        "--config",
        default=str(project_root / "configs" / "dsbench_template.yaml"),
    )
    parser.add_argument("--max-train-tasks", type=int, default=None)
    parser.add_argument("--max-eval-tasks", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--executor-timeout", type=int, default=None)
    return parser.parse_args()


def _resolve_optional_path(value: str) -> str:
    if not value:
        return ""
    path = Path(value)
    return str(path if path.is_absolute() else project_root / path)


def main() -> None:
    args = parse_args()
    cfg = MemQConfig.from_yaml(args.config)
    setup_logging(cfg.experiment.experiment_name)
    logger.info(
        "Configuration:\n%s",
        json.dumps(
            sanitize_experiment_config(cfg),
            indent=2,
            ensure_ascii=False,
            default=str,
        ),
    )
    if not cfg.experiment.dsbench_root:
        raise ValueError("experiment.dsbench_root is required")

    circuit_breaker = build_shared_llm_circuit_breaker(
        cfg.llm_circuit_breaker,
        logger_obj=logger,
    )

    llm_provider = OpenAILLM(
        api_key=cfg.llm.api_key,
        base_url=cfg.llm.base_url,
        model=cfg.llm.model,
        default_temperature=cfg.llm.temperature,
        default_max_tokens=cfg.llm.max_tokens,
        stream=True,
        circuit_breaker=circuit_breaker,
    )
    memory_max_tokens = cfg.llm.memory_max_tokens or cfg.llm.max_tokens
    memory_llm_provider = OpenAILLM(
        api_key=cfg.llm.api_key,
        base_url=cfg.llm.base_url,
        model=cfg.llm.model,
        default_temperature=cfg.llm.temperature,
        default_max_tokens=memory_max_tokens,
        stream=True,
        circuit_breaker=circuit_breaker,
    )
    logger.info(
        "DSBench token limits: agent=%s memory=%s",
        cfg.llm.max_tokens,
        memory_max_tokens,
    )
    embedding_provider = OpenAIEmbedder(
        api_key=cfg.embedding.api_key,
        base_url=cfg.embedding.base_url,
        model=cfg.embedding.model,
        max_text_len=getattr(cfg.embedding, "max_text_len", 8196),
        max_token_len=getattr(cfg.embedding, "max_token_len", 0),
    )
    vector_dim = len(embedding_provider.embed_single("dimension probe"))
    logger.info("Detected embedding dimension: %d", vector_dim)

    strategy_config = StrategyConfiguration(
        BuildStrategy(cfg.memory.build_strategy),
        RetrieveStrategy(cfg.memory.retrieve_strategy),
        UpdateStrategy(cfg.memory.update_strategy),
    )
    memory_service = MemoryService(
        llm_provider=memory_llm_provider,
        embedding_provider=embedding_provider,
        strategy_config=strategy_config,
        user_id=cfg.memory.user_id,
        num_workers=cfg.experiment.batch_size,
        max_keywords=cfg.memory.max_keywords,
        add_similarity_threshold=cfg.memory.add_similarity_threshold,
        enable_value_driven=cfg.experiment.enable_value_driven,
        rl_config=cfg.rl_config,
        db_max_concurrency=4,
        normalize_q=bool(cfg.experiment.normalize_q),
        vector_dim=vector_dim,
    )

    resumed_epoch = 0
    resume_path = None
    if cfg.memory.load_from_checkpoint and cfg.memory.checkpoint_path:
        resume_path = _resolve_optional_path(cfg.memory.checkpoint_path)
        resumed_epoch = memory_service.load_checkpoint_snapshot(resume_path)
        logger.info("Loaded checkpoint at epoch %d from %s", resumed_epoch, resume_path)

    runner = DSBenchRunner(
        root=project_root,
        memory_service=memory_service,
        llm_provider=llm_provider,
        embedding_provider=embedding_provider,
        exp_name=cfg.experiment.experiment_name,
        dsbench_root=_resolve_optional_path(cfg.experiment.dsbench_root),
        docker_image=cfg.experiment.dsbench_docker_image,
        num_epochs=cfg.experiment.num_epochs,
        batch_size=cfg.experiment.batch_size,
        rl_config=cfg.rl_config,
        retrieve_k=cfg.memory.k_retrieve,
        mode=cfg.experiment.mode,
        random_seed=cfg.experiment.random_seed or 42,
        valid_interval=cfg.experiment.valid_interval,
        train_valid_split=cfg.experiment.train_valid_split,
        split_file=_resolve_optional_path(cfg.experiment.split_file),
        start_epoch=resumed_epoch,
        algorithm=cfg.experiment.algorithm,
        memrl_update_mode=cfg.experiment.memrl_update_mode,
        memq_update_mode=cfg.experiment.memq_update_mode,
        val_before_train=cfg.experiment.val_before_train,
        max_steps=(
            args.max_steps
            if args.max_steps is not None
            else cfg.experiment.max_steps
        ),
        temperature=cfg.llm.temperature,
        max_tokens=cfg.llm.max_tokens or 4096,
        executor_timeout=(
            args.executor_timeout
            if args.executor_timeout is not None
            else cfg.experiment.dsbench_executor_timeout
        ),
        max_output_chars=cfg.experiment.dsbench_max_output_chars,
        judge_max_tokens=cfg.experiment.dsbench_judge_max_tokens,
        self_rag_planner_max_tokens=(
            cfg.experiment.self_rag_planner_max_tokens
        ),
        self_rag_reranker_max_tokens=(
            cfg.experiment.self_rag_reranker_max_tokens
        ),
        self_rag_max_retries=cfg.experiment.self_rag_max_retries,
        self_rag_log_max_chars=cfg.experiment.self_rag_log_max_chars,
        task_max_retries=cfg.experiment.dsbench_task_max_retries,
        task_retry_backoff=cfg.experiment.dsbench_task_retry_backoff,
        max_train_tasks=(
            args.max_train_tasks
            if args.max_train_tasks is not None
            else cfg.experiment.dsbench_max_train_tasks
        ),
        max_eval_tasks=(
            args.max_eval_tasks
            if args.max_eval_tasks is not None
            else cfg.experiment.dsbench_max_eval_tasks
        ),
        train_task_ids=cfg.experiment.dsbench_train_task_ids,
        eval_task_ids=cfg.experiment.dsbench_eval_task_ids,
        logger_backend=cfg.experiment.logger,
        swanlab_project=cfg.experiment.swanlab_project,
        swanlab_workspace=cfg.experiment.swanlab_workspace,
        experiment_config=cfg.model_dump(mode="json"),
        resume_checkpoint_path=resume_path,
        output_dir=_resolve_optional_path(cfg.experiment.output_dir),
    )
    try:
        runner.run()
    finally:
        logger.info(
            "Shared LLM circuit breaker final snapshot: %s",
            circuit_breaker.snapshot(),
        )


if __name__ == "__main__":
    main()
