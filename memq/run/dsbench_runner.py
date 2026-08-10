"""MemQ runner for the DSBench data-analysis benchmark."""

from __future__ import annotations

import json
import logging
import os
import time
from collections import OrderedDict, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from .base_runner import BaseRunner
from .experiment_logger import init_experiment_writer
from .selfrag_utils import (
    is_selfrag_sampling_algorithm,
    log_self_rag_prompt_text,
    plan_self_rag_retrieval,
    rerank_self_rag_memories,
)
from ..dsbench_eval import (
    DSBenchTask,
    DockerExecutor,
    format_memory_context,
    judge_answer,
    load_data_analysis_tasks,
    run_data_analysis_agent,
    split_by_challenge,
)
from ..providers.circuit_breaker import LLMCircuitBreakerFatalError
from ..service.memory_service import MemoryService
from ..service.value_driven import RLConfig

logger = logging.getLogger(__name__)


class DSBenchRunner(BaseRunner):
    """Train and evaluate MemQ on challenge-disjoint DSBench questions."""

    def __init__(
        self,
        *,
        root: Path,
        memory_service: MemoryService,
        llm_provider: Any,
        embedding_provider: Any,
        exp_name: str,
        dsbench_root: str,
        docker_image: str,
        num_epochs: int,
        batch_size: int,
        rl_config: Optional[RLConfig],
        retrieve_k: int = 5,
        mode: str = "train",
        random_seed: int = 42,
        valid_interval: int = 1,
        train_valid_split: float = 0.8,
        split_file: str = "",
        start_epoch: int = 0,
        algorithm: str = "memq",
        memrl_update_mode: str = "batch",
        memq_update_mode: str = "epoch",
        val_before_train: bool = True,
        max_steps: int = 10,
        temperature: float = 0.0,
        max_tokens: int = 4096,
        executor_timeout: int = 300,
        max_output_chars: int = 8000,
        judge_max_tokens: int = 2048,
        self_rag_planner_max_tokens: int = 4096,
        self_rag_reranker_max_tokens: int = 8192,
        self_rag_max_retries: int = 1,
        self_rag_log_max_chars: int = 2000,
        task_max_retries: int = 2,
        task_retry_backoff: float = 2.0,
        max_train_tasks: int = 0,
        max_eval_tasks: int = 0,
        train_task_ids: Optional[list[str]] = None,
        eval_task_ids: Optional[list[str]] = None,
        tb_log_dir: Optional[str] = None,
        tb_overwrite: bool = True,
        logger_backend: str = "tensorboard",
        swanlab_project: str = "MemQ",
        swanlab_workspace: Optional[str] = None,
        experiment_config: Optional[dict[str, Any]] = None,
        resume_checkpoint_path: Optional[str] = None,
        output_dir: Optional[str] = None,
    ) -> None:
        self.root = Path(root)
        self.memory_service = memory_service
        self.llm_provider = llm_provider
        self.embedding_provider = embedding_provider
        self.exp_name = exp_name
        self.num_epochs = max(1, int(num_epochs))
        self.batch_size = max(1, int(batch_size))
        self.rl_config = rl_config
        self.retrieve_k = max(0, int(retrieve_k))
        self.mode = mode.lower().strip()
        self.random_seed = int(random_seed)
        self.valid_interval = int(valid_interval)
        self.start_epoch = int(start_epoch)
        self.algorithm = algorithm.lower().strip()
        self.memrl_update_mode = memrl_update_mode.lower().strip()
        self.memq_update_mode = memq_update_mode.lower().strip()
        if self.memrl_update_mode not in {"batch", "epoch"}:
            raise ValueError("memrl_update_mode must be 'batch' or 'epoch'")
        if self.memq_update_mode not in {"batch", "epoch"}:
            raise ValueError("memq_update_mode must be 'batch' or 'epoch'")
        self.val_before_train = bool(val_before_train)
        self.max_steps = max(1, int(max_steps))
        self.temperature = float(temperature)
        self.max_tokens = max(1, int(max_tokens))
        self.judge_max_tokens = max(1, int(judge_max_tokens))
        self.self_rag_planner_max_tokens = max(
            4096, int(self_rag_planner_max_tokens)
        )
        self.self_rag_reranker_max_tokens = max(
            8192, int(self_rag_reranker_max_tokens)
        )
        self.self_rag_max_retries = max(0, int(self_rag_max_retries))
        self.self_rag_log_max_chars = max(0, int(self_rag_log_max_chars))
        self.task_max_retries = max(0, int(task_max_retries))
        self.task_retry_backoff = max(0.0, float(task_retry_backoff))
        self._resume_checkpoint_path = resume_checkpoint_path

        all_tasks = load_data_analysis_tasks(dsbench_root)
        train_tasks, valid_tasks = split_by_challenge(
            all_tasks,
            train_ratio=train_valid_split,
            random_seed=random_seed,
            split_file=split_file or None,
        )
        if train_task_ids:
            requested = set(train_task_ids)
            train_tasks = [
                task for task in train_tasks if task.sample_id in requested
            ]
            found = {task.sample_id for task in train_tasks}
            if found != requested:
                raise ValueError(
                    "Requested train task IDs are absent from the training "
                    f"challenge split: {sorted(requested - found)}"
                )
        if eval_task_ids:
            requested = set(eval_task_ids)
            valid_tasks = [
                task for task in valid_tasks if task.sample_id in requested
            ]
            found = {task.sample_id for task in valid_tasks}
            if found != requested:
                raise ValueError(
                    "Requested eval task IDs are absent from the validation "
                    f"challenge split: {sorted(requested - found)}"
                )
        if max_train_tasks > 0:
            train_tasks = train_tasks[: int(max_train_tasks)]
        if max_eval_tasks > 0:
            valid_tasks = valid_tasks[: int(max_eval_tasks)]
        self.train_tasks = train_tasks
        self.valid_tasks = valid_tasks
        self.epoch_splits = [list(train_tasks) for _ in range(self.num_epochs)]

        run_id = time.strftime("%Y%m%d-%H%M%S")
        result_root = (
            Path(output_dir)
            if output_dir
            else self.root / "results" / "dsbench"
        )
        self.ck_dir = result_root / f"exp_{self.exp_name}_{run_id}"
        self.ck_dir.mkdir(parents=True, exist_ok=True)
        self.executor = DockerExecutor(
            image=docker_image,
            timeout_seconds=executor_timeout,
            max_output_chars=max_output_chars,
        )

        default_log_dir = (
            self.root
            / "logs"
            / "tensorboard"
            / f"dsbench_{self.exp_name}_{run_id}"
        )
        self.writer, logger_destination = init_experiment_writer(
            backend=logger_backend,
            default_dir=default_log_dir,
            experiment_name=exp_name,
            experiment_config=experiment_config,
            tb_log_dir=tb_log_dir,
            tb_overwrite=tb_overwrite,
            swanlab_project=swanlab_project,
            swanlab_workspace=swanlab_workspace,
        )
        logger.info(
            "DSBench logger=%s destination=%s", logger_backend, logger_destination
        )
        logger.info(
            "DSBench challenge-disjoint split: train=%d tasks/%d challenges, "
            "valid=%d tasks/%d challenges",
            len(self.train_tasks),
            len({task.challenge_id for task in self.train_tasks}),
            len(self.valid_tasks),
            len({task.challenge_id for task in self.valid_tasks}),
        )

    def _retrieve(
        self, task: DSBenchTask
    ) -> tuple[list[dict[str, Any]], list, dict[str, Any]]:
        """Retrieve memories, optionally using the frozen Self-RAG controller."""
        selfrag_mode = is_selfrag_sampling_algorithm(self.algorithm)
        retrieval_query = task.task_description
        retrieval_k = self.retrieve_k
        diagnostics: dict[str, Any] = {
            "self_rag_use_retrieval": None,
            "self_rag_retrieval_score": None,
            "self_rag_rationale": None,
            "self_rag_plan_fallback": None,
            "self_rag_plan_attempts": None,
            "self_rag_rerank": [],
            "self_rag_rerank_fallback": None,
            "self_rag_rerank_attempts": None,
            "self_rag_retrieved_before_rerank": None,
            "self_rag_selected_after_rerank": None,
        }

        if retrieval_k <= 0:
            if selfrag_mode:
                diagnostics["self_rag_use_retrieval"] = False
                diagnostics["self_rag_retrieved_before_rerank"] = 0
                diagnostics["self_rag_selected_after_rerank"] = 0
            return [], [], diagnostics

        if selfrag_mode:
            plan_threshold = (
                float(getattr(self.rl_config, "tau", 0.5))
                if self.rl_config is not None
                else 0.5
            )
            plan = plan_self_rag_retrieval(
                llm_provider=self.llm_provider,
                task_description=task.task_description,
                default_k=retrieval_k,
                threshold=plan_threshold,
                sample_index=task.sample_id,
                logger_obj=logger,
                max_tokens=self.self_rag_planner_max_tokens,
                max_retries=self.self_rag_max_retries,
            )
            diagnostics.update(
                {
                    "self_rag_use_retrieval": bool(plan.use_retrieval),
                    "self_rag_retrieval_score": float(plan.retrieval_score),
                    "self_rag_rationale": plan.rationale,
                    "self_rag_plan_fallback": bool(plan.fallback),
                    "self_rag_plan_attempts": int(plan.attempts),
                }
            )
            if not plan.use_retrieval:
                diagnostics["self_rag_retrieved_before_rerank"] = 0
                diagnostics["self_rag_selected_after_rerank"] = 0
                return [], [], diagnostics
            retrieval_query = plan.query
            retrieval_k = plan.top_k

        threshold = getattr(
            self.rl_config,
            "sim_threshold",
            getattr(self.rl_config, "tau", 0.0),
        )
        result = self.memory_service.retrieve_query(
            retrieval_query,
            k=retrieval_k,
            threshold=threshold,
        )
        if not isinstance(result, tuple):
            return [], [], diagnostics

        selected = list(result[0].get("selected", []))
        retrieved_queries = list(result[1])
        if selfrag_mode:
            diagnostics["self_rag_retrieved_before_rerank"] = len(selected)
            if selected:
                selected, rerank_diagnostics = rerank_self_rag_memories(
                    llm_provider=self.llm_provider,
                    task_description=task.task_description,
                    retrieved_mems=selected,
                    top_k=retrieval_k,
                    sample_index=task.sample_id,
                    logger_obj=logger,
                    max_tokens=self.self_rag_reranker_max_tokens,
                    max_retries=self.self_rag_max_retries,
                )
                diagnostics["self_rag_rerank"] = rerank_diagnostics
                diagnostics["self_rag_rerank_fallback"] = any(
                    bool(item.get("fallback"))
                    for item in rerank_diagnostics
                )
                diagnostics["self_rag_rerank_attempts"] = max(
                    (
                        int(item.get("attempts", 1))
                        for item in rerank_diagnostics
                    ),
                    default=1,
                )
            diagnostics["self_rag_selected_after_rerank"] = len(selected)
        return selected, retrieved_queries, diagnostics

    def _sample_task(self, task: DSBenchTask, phase: str) -> dict[str, Any]:
        selected_memories, retrieved_queries, retrieval_diagnostics = (
            self._retrieve(task)
        )
        memory_context = format_memory_context(selected_memories)
        if is_selfrag_sampling_algorithm(self.algorithm):
            log_self_rag_prompt_text(
                logger_obj=logger,
                sample_index=task.sample_id,
                phase="trajectory_memory_context",
                text=memory_context,
                max_chars=self.self_rag_log_max_chars,
            )
        phase_dir = phase.replace("/", "_")
        work_dir = (
            self.ck_dir
            / "executor"
            / phase_dir
            / task.challenge_id
            / task.question_id
        )
        agent_result = run_data_analysis_agent(
            task=task,
            llm_provider=self.llm_provider,
            executor=self.executor,
            work_dir=work_dir,
            memory_context=memory_context,
            max_steps=self.max_steps,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        success, judge_method = judge_answer(
            predicted=agent_result.predicted_answer,
            reference=task.answer,
            llm_provider=self.llm_provider,
            max_tokens=self.judge_max_tokens,
        )
        retrieved_ids = [
            str(memory["memory_id"])
            for memory in selected_memories
            if memory.get("memory_id")
        ]
        return {
            "sample_index": task.sample_id,
            "challenge_id": task.challenge_id,
            "challenge_name": task.challenge_name,
            "question_id": task.question_id,
            "task_description": task.task_description,
            "question": task.question,
            "reference_answer": task.answer,
            "predicted_answer": agent_result.predicted_answer,
            "success": bool(success),
            "judge_method": judge_method,
            "steps": agent_result.steps,
            "terminated": agent_result.terminated,
            "turns": agent_result.turns,
            "trajectory": agent_result.trajectory_text(task),
            "retrieved_mems": selected_memories,
            "retrieved_ids": retrieved_ids,
            "retrieved_queries": retrieved_queries,
            **retrieval_diagnostics,
        }

    @staticmethod
    def _exception_chain_text(exc: BaseException) -> str:
        parts: list[str] = []
        current: Optional[BaseException] = exc
        seen: set[int] = set()
        while current is not None and id(current) not in seen:
            seen.add(id(current))
            parts.append(f"{type(current).__name__}: {current}")
            current = current.__cause__ or current.__context__
        return " | ".join(parts)

    @classmethod
    def _is_transient_task_error(cls, exc: BaseException) -> bool:
        text = cls._exception_chain_text(exc).lower()
        transient_markers = (
            "buffer overflow",
            "inference abort",
            "status code: 429",
            "status code: 500",
            "status code: 502",
            "status code: 503",
            "status code: 504",
            "http/1.1 429",
            "http/1.1 500",
            "http/1.1 502",
            "http/1.1 503",
            "http/1.1 504",
            "service unavailable",
            "no available channel",
            "model_not_found",
            "timeout",
            "timed out",
            "connection reset",
            "connection error",
            "temporarily unavailable",
            "failed to generate response",
        )
        return any(marker in text for marker in transient_markers)

    @staticmethod
    def _find_circuit_breaker_fatal(
        exc: BaseException,
    ) -> Optional[LLMCircuitBreakerFatalError]:
        current: Optional[BaseException] = exc
        seen: set[int] = set()
        while current is not None and id(current) not in seen:
            seen.add(id(current))
            if isinstance(current, LLMCircuitBreakerFatalError):
                return current
            current = current.__cause__ or current.__context__
        return None

    def _task_error_trajectory(
        self,
        task: DSBenchTask,
        phase: str,
        exc: BaseException,
        attempts: int,
    ) -> dict[str, Any]:
        error_text = self._exception_chain_text(exc)
        return {
            "sample_index": task.sample_id,
            "challenge_id": task.challenge_id,
            "challenge_name": task.challenge_name,
            "question_id": task.question_id,
            "task_description": task.task_description,
            "question": task.question,
            "reference_answer": task.answer,
            "predicted_answer": "UNKNOWN",
            "success": False,
            "judge_method": "task_error",
            "steps": 0,
            "terminated": False,
            "turns": [],
            "trajectory": (
                f"TASK\n{task.task_description}\n\n"
                f"RESULT\nTRANSIENT TASK FAILURE AFTER {attempts} ATTEMPTS\n"
            ),
            "retrieved_mems": [],
            "retrieved_ids": [],
            "retrieved_queries": [],
            "task_error": True,
            "task_error_phase": phase,
            "task_error_attempts": attempts,
            "task_error_message": error_text[:2000],
            "exclude_from_memory": True,
            "self_rag_use_retrieval": None,
            "self_rag_retrieval_score": None,
            "self_rag_rationale": None,
            "self_rag_plan_fallback": None,
            "self_rag_plan_attempts": None,
            "self_rag_rerank": [],
            "self_rag_rerank_fallback": None,
            "self_rag_rerank_attempts": None,
            "self_rag_retrieved_before_rerank": None,
            "self_rag_selected_after_rerank": None,
        }

    def _sample_task_with_retry(
        self, task: DSBenchTask, phase: str
    ) -> dict[str, Any]:
        total_attempts = self.task_max_retries + 1
        last_error: Optional[BaseException] = None
        for attempt_index in range(total_attempts):
            try:
                result = self._sample_task(task, phase)
                result["task_error"] = False
                result["task_error_attempts"] = attempt_index + 1
                return result
            except Exception as exc:
                fatal = self._find_circuit_breaker_fatal(exc)
                if fatal is not None:
                    raise fatal
                last_error = exc
                transient = self._is_transient_task_error(exc)
                can_retry = transient and attempt_index + 1 < total_attempts
                logger.warning(
                    "DSBench task attempt failed sample=%s phase=%s "
                    "attempt=%d/%d transient=%s retry=%s error=%s",
                    task.sample_id,
                    phase,
                    attempt_index + 1,
                    total_attempts,
                    transient,
                    can_retry,
                    self._exception_chain_text(exc)[:1000].replace("\n", " "),
                )
                if not can_retry:
                    break
                delay = self.task_retry_backoff * (2**attempt_index)
                if delay > 0:
                    time.sleep(delay)

        assert last_error is not None
        attempts = attempt_index + 1
        logger.error(
            "DSBench task permanently failed but retained in denominator: "
            "sample=%s phase=%s attempts=%d error=%s",
            task.sample_id,
            phase,
            attempts,
            self._exception_chain_text(last_error)[:1000].replace("\n", " "),
        )
        return self._task_error_trajectory(
            task,
            phase,
            last_error,
            attempts,
        )

    def _sample_tasks(
        self, tasks: list[DSBenchTask], phase: str
    ) -> list[dict[str, Any]]:
        trajectories: list[dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=self.batch_size) as pool:
            futures = {
                pool.submit(self._sample_task_with_retry, task, phase): task
                for task in tasks
            }
            for future in as_completed(futures):
                task = futures[future]
                try:
                    trajectories.append(future.result())
                except Exception as exc:
                    fatal = self._find_circuit_breaker_fatal(exc)
                    if fatal is not None:
                        for pending in futures:
                            pending.cancel()
                        logger.critical(
                            "DSBench stopping on LLM infrastructure fatal; "
                            "current batch and partial epoch will not be saved: %s",
                            fatal,
                        )
                        raise fatal
                    logger.exception(
                        "DSBench retry wrapper failed unexpectedly: %s",
                        task.sample_id,
                    )
                    trajectories.append(
                        self._task_error_trajectory(task, phase, exc, 1)
                    )
        if len(trajectories) != len(tasks):
            raise RuntimeError(
                "DSBench sampling violated denominator invariant: "
                f"expected={len(tasks)} actual={len(trajectories)}"
            )
        return trajectories

    def _save_trajectories(
        self, trajectories: list[dict[str, Any]], name: str
    ) -> Path:
        output_dir = self.ck_dir / "trajectories"
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / f"{name}.jsonl"
        with output_path.open("w", encoding="utf-8") as handle:
            for trajectory in trajectories:
                handle.write(
                    json.dumps(trajectory, ensure_ascii=False, default=str) + "\n"
                )
        return output_path

    @staticmethod
    def _accuracy_metrics(
        trajectories: list[dict[str, Any]],
    ) -> tuple[float, float]:
        if not trajectories:
            return 0.0, 0.0
        question_accuracy = sum(
            bool(item["success"]) for item in trajectories
        ) / len(trajectories)
        challenge_stats: dict[str, list[bool]] = defaultdict(list)
        for item in trajectories:
            challenge_stats[str(item["challenge_id"])].append(
                bool(item["success"])
            )
        competition_accuracy = sum(
            sum(values) / len(values) for values in challenge_stats.values()
        ) / len(challenge_stats)
        return question_accuracy, competition_accuracy

    def _evaluate(self, after_epoch: int) -> list[dict[str, Any]]:
        if not self.valid_tasks:
            return []
        trajectories = self._sample_tasks(
            self.valid_tasks, phase=f"eval_epoch_{after_epoch}"
        )
        if not trajectories:
            raise RuntimeError(
                "All DSBench evaluation tasks failed before producing trajectories"
            )
        question_acc, challenge_acc = self._accuracy_metrics(trajectories)
        avg_steps = (
            sum(item["steps"] for item in trajectories) / len(trajectories)
            if trajectories
            else 0.0
        )
        self.writer.add_scalar(
            "Evaluation/Question_Accuracy", question_acc, after_epoch
        )
        self.writer.add_scalar(
            "Evaluation/Competition_Accuracy", challenge_acc, after_epoch
        )
        self.writer.add_scalar("Evaluation/Average_Steps", avg_steps, after_epoch)
        output = self._save_trajectories(
            trajectories, f"eval_epoch_{after_epoch}"
        )
        logger.info(
            "DSBench eval epoch=%d question_acc=%.4f competition_acc=%.4f "
            "avg_steps=%.2f output=%s",
            after_epoch,
            question_acc,
            challenge_acc,
            avg_steps,
            output,
        )
        return trajectories

    @staticmethod
    def _new_memory_ids(
        add_result: Any,
        task_descriptions: list[str],
    ) -> list[Optional[str]]:
        if isinstance(add_result, dict):
            return [add_result.get(description) for description in task_descriptions]
        ids: list[Optional[str]] = []
        if isinstance(add_result, (list, tuple)):
            for item in add_result:
                if isinstance(item, (list, tuple)) and len(item) >= 2:
                    ids.append(item[1])
                else:
                    ids.append(None)
        return (ids + [None] * len(task_descriptions))[: len(task_descriptions)]

    def _add_training_memories(
        self,
        trajectories: list[dict[str, Any]],
        *,
        epoch_num: int,
        memid_pair: OrderedDict,
    ) -> list[dict[str, Any]]:
        trajectories = [
            item
            for item in trajectories
            if not bool(item.get("exclude_from_memory", False))
        ]
        if not trajectories:
            return []
        task_descriptions = [item["task_description"] for item in trajectories]
        trajectory_texts = [item["trajectory"] for item in trajectories]
        successes = [bool(item["success"]) for item in trajectories]
        retrieved_ids = [item["retrieved_ids"] for item in trajectories]
        retrieved_queries = [item["retrieved_queries"] for item in trajectories]

        edges: list[dict[str, Any]] = []
        if self.algorithm == "memq":
            self.memory_service.decay_traces()
            self.memory_service.record_retrieval_traces(retrieved_ids)
            edges = [
                {
                    "reward": (
                        self.rl_config.success_reward
                        if item["success"]
                        else self.rl_config.failure_reward
                    ),
                    "retrieved_ids": item["retrieved_ids"],
                    "new_mem_id": None,
                }
                for item in trajectories
            ]

        metadatas = [
            {
                "source_benchmark": "dsbench_data_analysis",
                "phase": "train",
                "epoch": epoch_num,
                "sample_index": item["sample_index"],
                "task_id": item["sample_index"],
                "challenge_id": item["challenge_id"],
                "question_id": item["question_id"],
                "success": bool(item["success"]),
                "judge_method": item["judge_method"],
                "steps": int(item["steps"]),
                "q_value": (
                    float(self.rl_config.q_init_pos)
                    if item["success"]
                    else float(self.rl_config.q_init_neg)
                ),
                "q_visits": 0,
                "q_updated_at": datetime.now().isoformat(),
                "last_used_at": datetime.now().isoformat(),
                "reward_ma": 0.0,
            }
            for item in trajectories
        ]
        add_result = self.memory_service.add_memories(
            task_descriptions=task_descriptions,
            trajectories=trajectory_texts,
            successes=successes,
            retrieved_memory_queries=retrieved_queries,
            retrieved_memory_ids_list=retrieved_ids,
            metadatas=metadatas,
        )
        new_ids = self._new_memory_ids(add_result, task_descriptions)
        for index, new_id in enumerate(new_ids):
            if not new_id:
                continue
            if retrieved_ids[index]:
                memid_pair.setdefault(new_id, []).extend(retrieved_ids[index])
            if index < len(edges):
                edges[index]["new_mem_id"] = new_id
        return edges

    def run(self, num_episodes: int = 0) -> None:
        del num_episodes
        logger.info(
            "Starting DSBench: mode=%s train=%d valid=%d epochs=%d batch=%d "
            "max_steps=%d",
            self.mode,
            len(self.train_tasks),
            len(self.valid_tasks),
            self.num_epochs,
            self.batch_size,
            self.max_steps,
        )
        memid_pair: OrderedDict = OrderedDict()
        self.memory_service.set_memid_pair(memid_pair)

        completed = False
        try:
            if self.mode == "test":
                self._evaluate(self.start_epoch)
                completed = True
                return
            if self.start_epoch == 0 and self.val_before_train:
                self._evaluate(0)

            for epoch_index in range(self.start_epoch, self.num_epochs):
                epoch_num = epoch_index + 1
                self.memory_service.set_epoch_info(epoch_index, self.num_epochs)
                tasks = self.epoch_splits[epoch_index]
                epoch_trajectories: list[dict[str, Any]] = []
                epoch_edges: list[dict[str, Any]] = []
                epoch_value_successes: list[bool] = []
                epoch_value_retrieved_ids: list[list[str]] = []

                for batch_start in range(0, len(tasks), self.batch_size):
                    batch = tasks[batch_start : batch_start + self.batch_size]
                    trajectories = self._sample_tasks(
                        batch, phase=f"train_epoch_{epoch_num}"
                    )
                    if not trajectories:
                        sample_ids = ", ".join(task.sample_id for task in batch)
                        raise RuntimeError(
                            "All DSBench training tasks failed before producing "
                            f"trajectories: {sample_ids}"
                        )
                    epoch_trajectories.extend(trajectories)
                    if self.algorithm in {"memrl", "memq"}:
                        successes = [
                            bool(item["success"]) for item in trajectories
                        ]
                        retrieved_ids = [
                            item["retrieved_ids"] for item in trajectories
                        ]
                        if self.memrl_update_mode == "batch":
                            self.memory_service.update_values(
                                successes, retrieved_ids
                            )
                            self.memory_service._update_q_max()
                        else:
                            epoch_value_successes.extend(successes)
                            epoch_value_retrieved_ids.extend(retrieved_ids)
                    batch_edges = self._add_training_memories(
                        trajectories,
                        epoch_num=epoch_num,
                        memid_pair=memid_pair,
                    )
                    if self.algorithm == "memq":
                        if self.memq_update_mode == "batch":
                            if batch_edges:
                                self.memory_service.compute_bellman_td_and_accumulate(
                                    batch_edges, memid_pair
                                )
                            self.memory_service.flush_memq_updates()
                            self.memory_service.reset_traces(keep_eligibility=True)
                            self.memory_service._update_q_max()
                        else:
                            epoch_edges.extend(batch_edges)

                if (
                    self.algorithm in {"memrl", "memq"}
                    and self.memrl_update_mode == "epoch"
                    and epoch_value_successes
                ):
                    self.memory_service.update_values(
                        epoch_value_successes,
                        epoch_value_retrieved_ids,
                    )
                    self.memory_service._update_q_max()

                if self.algorithm == "memq" and self.memq_update_mode == "epoch":
                    if epoch_edges:
                        _, td_error_sq, td_error_count = (
                            self.memory_service.compute_bellman_td_and_accumulate(
                                epoch_edges, memid_pair
                            )
                        )
                        if td_error_count:
                            self.writer.add_scalar(
                                "Train/TD_Error",
                                td_error_sq / td_error_count,
                                epoch_num,
                            )
                    self.memory_service.flush_memq_updates()
                    self.memory_service.reset_traces(keep_eligibility=True)
                    self.memory_service._update_q_max()

                question_acc, challenge_acc = self._accuracy_metrics(
                    epoch_trajectories
                )
                avg_steps = (
                    sum(item["steps"] for item in epoch_trajectories)
                    / len(epoch_trajectories)
                    if epoch_trajectories
                    else 0.0
                )
                self.writer.add_scalar(
                    "Train/Question_Accuracy", question_acc, epoch_num
                )
                self.writer.add_scalar(
                    "Train/Competition_Accuracy", challenge_acc, epoch_num
                )
                self.writer.add_scalar("Train/Average_Steps", avg_steps, epoch_num)
                trajectory_path = self._save_trajectories(
                    epoch_trajectories, f"train_epoch_{epoch_num}"
                )
                checkpoint = self.memory_service.save_checkpoint_snapshot(
                    str(self.ck_dir), ckpt_id=str(epoch_num)
                )
                logger.info(
                    "DSBench train epoch=%d question_acc=%.4f "
                    "competition_acc=%.4f avg_steps=%.2f output=%s checkpoint=%s",
                    epoch_num,
                    question_acc,
                    challenge_acc,
                    avg_steps,
                    trajectory_path,
                    checkpoint,
                )

                if (
                    self.valid_interval > 0
                    and epoch_num % self.valid_interval == 0
                ):
                    self._evaluate(epoch_num)
            completed = True
        except LLMCircuitBreakerFatalError as fatal:
            snapshot_root = self.ck_dir / "snapshot"
            completed_epochs = sorted(
                (
                    int(path.name)
                    for path in snapshot_root.iterdir()
                    if path.is_dir() and path.name.isdigit()
                ),
                reverse=True,
            ) if snapshot_root.is_dir() else []
            if completed_epochs:
                fatal.resume_epoch = completed_epochs[0]
                fatal.resume_checkpoint_path = str(
                    snapshot_root / str(fatal.resume_epoch)
                )
                logger.critical(
                    "DSBench infrastructure fatal after %.1fs; partial epoch was "
                    "not saved. Resume from completed epoch=%d checkpoint=%s",
                    fatal.paused_seconds,
                    fatal.resume_epoch,
                    fatal.resume_checkpoint_path,
                )
            else:
                logger.critical(
                    "DSBench infrastructure fatal after %.1fs during epoch 1; "
                    "no complete checkpoint exists, so resume from scratch",
                    fatal.paused_seconds,
                )
            raise
        finally:
            self.writer.close()
            logger.info(
                "DSBench experiment %s",
                "complete" if completed else "terminated without partial epoch save",
            )
