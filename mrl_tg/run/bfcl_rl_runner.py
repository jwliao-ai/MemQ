"""BFCL Multi-Turn RL Runner for MemRL2.

Follows the same architecture as LLBRunner: multi-epoch training
with memory retrieval, Q-value updates, and mem2skill support.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import random
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from tqdm import tqdm

from mrl_tg.run.base_runner import BaseRunner
from mrl_tg.run.tb_utils import init_metric_writer
from mrl_tg.service.memory_service import MemoryService
from mrl_tg.bfcl_eval.data_loader import (
    load_bfcl_multi_turn_dataset,
    extract_task_description,
)
from mrl_tg.bfcl_eval.executor import execute_bfcl_task, _get_handler
from mrl_tg.bfcl_eval.prompts import (
    format_bfcl_memory_context,
)
from .selfrag_utils import (
    is_selfrag_sampling_algorithm,
    log_self_rag_prompt_text,
    plan_self_rag_retrieval,
    rerank_self_rag_memories,
)

logger = logging.getLogger(__name__)


class BFCLRunner(BaseRunner):
    """BFCL Multi-Turn RL Runner.

    Orchestrates multi-epoch training over BFCL multi-turn tasks with:
    - Memory retrieval (Two-Phase: similarity -> Q-value selection)
    - Q-learning updates (memrl, memq)
    - mem2skill consolidation
    - Checkpoint saving/loading
    """

    def __init__(
        self,
        root: Path,
        memory_service: MemoryService,
        llm_provider: Any,
        embedding_provider: Any,
        exp_name: str,
        categories: Optional[List[str]] = None,
        data_root: str = "3rdparty/gorilla/berkeley-function-call-leaderboard/bfcl_eval/data",
        num_epoch: int = 10,
        batch_size: int = 5,
        max_retries: int = 2,
        retrieve_k: int = 5,
        limit: int = 0,
        rl_config: Optional[Any] = None,
        algorithm: str = "memq",
        memrl_update_mode: str = "batch",
        memq_update_mode: str = "epoch",
        random_seed: int = 42,
        start_epoch: int = 0,
        mode: str = "train",
        mem2skill_config: Optional[Any] = None,
        llm_api_key: str = "",
        llm_base_url: str = "",
        llm_model: str = "gpt-4o-mini",
        llm_temperature: float = 0.0,
        llm_max_tokens: Optional[int] = None,
        split_file: str = "",
        valid_interval: int = 1,
        val_before_train: bool = True,
        valid_file: Optional[str] = None,
        metric_backend: str = "swanlab",
        metric_config: Optional[Dict[str, Any]] = None,
        swanlab_project: str = "BFCL-Memory",
        swanlab_workspace: Optional[str] = None,
        swanlab_mode: str = "online",
        swanlab_run_id: Optional[str] = None,
        swanlab_resume: str = "never",
        tb_log_dir: Optional[str] = None,
        tb_overwrite: bool = True,
        output_dir: Optional[str] = None,
        resume_checkpoint_dir: Optional[str] = None,
        strip_success_trajectory: bool = False,
    ):
        self.root = Path(root)
        self._output_dir = Path(output_dir) if output_dir else None
        self._resume_checkpoint_dir = resume_checkpoint_dir
        self.memory_service = memory_service
        self.llm_provider = llm_provider
        self.embedding_provider = embedding_provider
        self.exp_name = exp_name
        self.num_epoch = num_epoch
        self.batch_size = batch_size
        self.max_retries = max_retries
        self.retrieve_k = retrieve_k
        self.rl_config = rl_config
        self.algorithm = algorithm.lower()
        self.memrl_update_mode = memrl_update_mode.lower().strip()
        self.memq_update_mode = memq_update_mode.lower().strip()
        self.random_seed = random_seed
        self.start_epoch = start_epoch
        self.mode = mode
        self.strip_success_trajectory = strip_success_trajectory
        self.valid_interval = valid_interval
        self.val_before_train = val_before_train

        random.seed(random_seed)

        # Load full dataset
        full_dataset = load_bfcl_multi_turn_dataset(
            categories=categories, data_root=data_root,
        )

        # Apply train/test split if provided
        if split_file:
            with open(split_file) as f:
                split = json.load(f)
            train_ids = set(split["train"])
            test_ids = set(split["test"])
            valid_ids = set(split.get("valid", []))
            self.dataset = [e for e in full_dataset if e["id"] in train_ids]
            self.test_dataset = [e for e in full_dataset if e["id"] in test_ids]
            self.valid_dataset = [e for e in full_dataset if e["id"] in valid_ids]
            logger.info(
                f"Split loaded: {len(self.dataset)} train, "
                f"{len(self.test_dataset)} test, "
                f"{len(self.valid_dataset)} valid"
            )
        else:
            self.dataset = full_dataset
            self.test_dataset = []
            self.valid_dataset = []
            logger.info(f"No split file — using all {len(self.dataset)} tasks for training")

        # Apply limit after split (so --limit controls training set size, not full dataset)
        if limit > 0:
            self.dataset = self.dataset[:limit]
            logger.info(f"Limit applied: using {len(self.dataset)} train tasks")

        # Load separate valid file if provided (overrides split-based valid)
        if valid_file:
            try:
                with open(valid_file) as f:
                    valid_data = json.load(f)
                # valid_file can be a list of entries or a dict of {id: entry}
                if isinstance(valid_data, list):
                    self.valid_dataset = valid_data
                elif isinstance(valid_data, dict):
                    self.valid_dataset = list(valid_data.values())
                logger.info(f"Loaded {len(self.valid_dataset)} validation samples from {valid_file}")
            except Exception as e:
                logger.warning(f"Failed to load valid_file {valid_file}: {e}")

        logger.info(f"Loaded {len(self.dataset)} BFCL multi-turn tasks")

        # Resume into the source run so checkpoints and metrics remain contiguous.
        ts = datetime.now().strftime("%Y%m%d-%H%M%S")
        _base = self._output_dir if self._output_dir else self.root / "results" / "bfcl"
        if self.start_epoch > 0 and self._resume_checkpoint_dir:
            self.ck_dir = Path(self._resume_checkpoint_dir).resolve().parent
        else:
            self.ck_dir = _base / f"exp_{exp_name}_{ts}"
        self.ck_dir.mkdir(parents=True, exist_ok=True)

        # Setup file logging to experiment dir
        file_handler = logging.FileHandler(self.ck_dir / "run.log")
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(logging.Formatter("%(asctime)s %(name)s %(levelname)s %(message)s"))
        logging.getLogger().addHandler(file_handler)

        # Log experiment config
        logger.info(f"=== BFCL Experiment Config ===")
        logger.info(f"exp_name={exp_name}, categories={categories}")
        logger.info(f"num_epoch={num_epoch}, batch_size={batch_size}, limit={limit}")
        logger.info(f"algorithm={algorithm}, retrieve_k={retrieve_k}")
        logger.info(f"llm_model={llm_model}, llm_temperature={llm_temperature}")
        logger.info(f"rl_config={rl_config}")
        logger.info(f"mem2skill_config={mem2skill_config}")
        logger.info(f"valid_interval={valid_interval}, val_before_train={val_before_train}")
        logger.info(f"NOTE: BFCL FC handler does NOT set max_tokens (API default)")

        # Unified metric tracking (SwanLab by default, TensorBoard optional).
        _default_metrics = self.ck_dir / "metrics"
        (
            self.writer,
            self.logger_destination,
            self.metric_backend,
        ) = init_metric_writer(
            _default_metrics,
            backend=metric_backend,
            experiment_name=exp_name,
            config=metric_config or {},
            swanlab_project=swanlab_project,
            swanlab_workspace=swanlab_workspace,
            swanlab_mode=swanlab_mode,
            swanlab_run_id=swanlab_run_id,
            swanlab_resume=swanlab_resume,
            tb_log_dir=tb_log_dir,
            tb_overwrite=tb_overwrite,
        )
        logger.info(
            "Metric backend=%s destination=%s",
            self.metric_backend,
            self.logger_destination,
        )

        # mem2skill
        if mem2skill_config is not None:
            self.memory_service._mem2skill_config = mem2skill_config

        # Optional per-task JSONL tracing (activated via TRACE_JSONL_PATH env var)
        from mrl_tg.trace.llb_jsonl import LLBJsonlTracer

        self._trace = LLBJsonlTracer.from_env()

        # Results tracking
        self.results_log: List[Dict[str, Any]] = []
        self._cum_success_ids: Set[str] = set()
        self._cum_total: int = len(self.dataset)
        self._test_cum_success_ids: Set[str] = set()
        self._test_cum_total: int = len(self.test_dataset)

        # Create official BFCL handler for inference
        self.bfcl_handler = _get_handler(
            model_name=llm_model,
            api_key=llm_api_key,
            base_url=llm_base_url,
            temperature=llm_temperature,
            max_tokens=llm_max_tokens,
        )

    def process_retrieve_mems(
        self, retrieved_mems: List[dict]
    ) -> Dict[str, List[dict]]:
        """Process retrieved memories into success/failed categories."""
        success_mems = []
        failed_mems = []

        for mem in retrieved_mems:
            metadata = mem["metadata"]
            is_success = metadata.get("success", False) if isinstance(metadata, dict) else getattr(metadata, "success", False)

            if is_success:
                success_mems.append(mem)
            else:
                failed_mems.append(mem)

        final_mems = {}
        if success_mems:
            final_mems["successful"] = success_mems
        if failed_mems:
            final_mems["failed"] = failed_mems

        return final_mems

    def _update_cum_success(self, trajectories: List[Dict[str, Any]]) -> None:
        """Mark tasks as cumulatively solved if they succeeded in this section."""
        for traj in trajectories:
            key = traj.get("sample_index") or traj.get("id")
            if key is not None and traj.get("success"):
                self._cum_success_ids.add(str(key))

    def _current_cum_acc(self) -> float:
        """Return fraction of unique tasks solved in any epoch so far."""
        if self._cum_total <= 0:
            return 0.0
        return len(self._cum_success_ids) / self._cum_total

    def _execute_single_task(
        self, entry: Dict[str, Any], phase: str = "train"
    ) -> Dict[str, Any]:
        """Execute a single BFCL task with memory retrieval."""
        task_description = extract_task_description(entry)

        # Build tracing context manager (no-op when tracing is disabled)
        run_meta = {
            "exp_name": self.exp_name,
            "mode": self.mode,
            "random_seed": int(self.random_seed),
            "retrieve_k": int(self.retrieve_k),
            "algorithm": str(self.algorithm),
        }
        cm = (
            self._trace.task(
                sample_index=str(entry.get("id", "")),
                run_meta=run_meta,
                task_description=task_description,
            )
            if self._trace is not None
            else contextlib.nullcontext(None)
        )

        with cm as trace_ctx:
            t0 = time.time()

            # 0. LLM-driven skill selection (before memory retrieval)
            selected_skills: list = []
            m2s_cfg = getattr(self.memory_service, "_mem2skill_config", None) if self.memory_service else None
            if m2s_cfg and getattr(m2s_cfg, "enabled", False) and getattr(self.memory_service, "_skill_store", None):
                try:
                    selected_skills = self.memory_service.select_skills(task_description)
                except Exception:
                    logger.warning("[Mem2Skill] Skill selection failed", exc_info=True)

            # 1. Retrieve memories
            retrieved_mems: List[dict] = []
            topk_queries: list = []
            processed_mems: Dict[str, List[dict]] = {}
            memory_context = ""
            selfrag_mode = is_selfrag_sampling_algorithm(self.algorithm)
            retrieval_query = task_description
            retrieval_k = max(0, int(self.retrieve_k))
            disable_retrieval = retrieval_k <= 0
            self_rag_score = 0.0
            self_rag_rationale = ""
            self_rag_rerank: List[Dict[str, Any]] = []
            retrieved_before_rerank_count = 0
            selected_after_rerank_count = 0

            if selfrag_mode and retrieval_k > 0:
                plan_threshold = (
                    float(getattr(self.rl_config, "tau", 0.5))
                    if self.rl_config is not None
                    else 0.5
                )
                plan = plan_self_rag_retrieval(
                    llm_provider=self.llm_provider,
                    task_description=task_description,
                    default_k=retrieval_k,
                    threshold=plan_threshold,
                    sample_index=entry.get("id", ""),
                    logger_obj=logger,
                )
                retrieval_query = plan.query
                retrieval_k = plan.top_k
                self_rag_score = float(plan.retrieval_score)
                self_rag_rationale = plan.rationale
                disable_retrieval = not bool(plan.use_retrieval)
                logger.info(
                    f"[Self-RAG] sample={entry.get('id', '')} "
                    f"use_retrieval={not disable_retrieval} "
                    f"score={self_rag_score:.3f} top_k={retrieval_k} "
                    f"query={retrieval_query[:120]!r}"
                )

            t_retrieve_start = time.time()
            if self.memory_service is not None and not disable_retrieval and retrieval_k > 0:
                try:
                    thr = (
                        getattr(self.rl_config, "sim_threshold",
                                getattr(self.rl_config, "tau", 0.0))
                        if self.rl_config else 0.0
                    )
                    results = self.memory_service.retrieve_query(
                        task_description=retrieval_query,
                        k=retrieval_k,
                        threshold=thr,
                    )
                    if isinstance(results, tuple):
                        retrieved_mems = results[0]["selected"]
                        topk_queries = results[1]
                    else:
                        retrieved_mems = []
                        topk_queries = []

                    if selfrag_mode:
                        retrieved_before_rerank_count = len(retrieved_mems)

                    if selfrag_mode and retrieved_mems:
                        retrieved_mems, self_rag_rerank = rerank_self_rag_memories(
                            llm_provider=self.llm_provider,
                            task_description=task_description,
                            retrieved_mems=retrieved_mems,
                            top_k=retrieval_k,
                            sample_index=entry.get("id", ""),
                            logger_obj=logger,
                        )

                    if selfrag_mode:
                        selected_after_rerank_count = len(retrieved_mems)
                        logger.info(
                            f"[Self-RAG] sample={entry.get('id', '')} "
                            f"retrieved_before_rerank={retrieved_before_rerank_count} "
                            f"selected_after_rerank={selected_after_rerank_count}"
                        )

                    processed_mems = self.process_retrieve_mems(retrieved_mems)
                    if processed_mems:
                        # Collect constituent IDs to omit when skill is selected
                        omit_ids: set = set()
                        if selected_skills and m2s_cfg and getattr(m2s_cfg, "omit_constituents_in_prompt", False):
                            for sk in selected_skills:
                                omit_ids.update(sk.get("constituent_ids", []))
                        memory_context = format_bfcl_memory_context(
                            processed_mems,
                            omit_memory_ids=omit_ids or None,
                            strip_success_trajectory=self.strip_success_trajectory,
                        )

                    if trace_ctx is not None:
                        trace_ctx.retrieval = {
                            "params": {
                                "k_retrieve": int(retrieval_k),
                                "threshold": float(thr),
                                "retrieval_query": str(retrieval_query),
                                "self_rag_use_retrieval": (
                                    bool(not disable_retrieval) if selfrag_mode else None
                                ),
                                "self_rag_retrieval_score": (
                                    float(self_rag_score) if selfrag_mode else None
                                ),
                                "self_rag_rationale": (
                                    self_rag_rationale if selfrag_mode else None
                                ),
                                "self_rag_retrieved_before_rerank": (
                                    int(retrieved_before_rerank_count) if selfrag_mode else None
                                ),
                                "self_rag_selected_after_rerank": (
                                    int(selected_after_rerank_count) if selfrag_mode else None
                                ),
                            },
                            "topk_queries": [
                                {"query": str(q), "similarity": float(sim)}
                                for (q, sim) in (topk_queries or [])
                            ],
                            "selected_memories_by_bucket": {
                                str(k): [
                                    {
                                        "memory_id": m.get("memory_id"),
                                        "similarity": float(m.get("similarity", 0.0) or 0.0),
                                        "q_estimate": float(m.get("q_estimate", 0.0) or 0.0),
                                    }
                                    for m in v
                                ]
                                for k, v in (processed_mems or {}).items()
                            },
                            "self_rag_rerank": self_rag_rerank if selfrag_mode else [],
                        }
                except Exception as e:
                    logger.warning(f"Memory retrieval failed for {entry['id']}: {e}")
            elif selfrag_mode:
                logger.info(
                    f"[Self-RAG] sample={entry.get('id', '')} "
                    "retrieved_before_rerank=0 selected_after_rerank=0"
                )
            t_retrieve = time.time() - t_retrieve_start

            # 2. Combine skill context with memory context
            combined_context = ""
            if selected_skills:
                from mrl_tg.lifelongbench_eval.memory_context import format_skill_context
                skill_ctx_str = format_skill_context(selected_skills)
                if skill_ctx_str:
                    combined_context = skill_ctx_str
            if memory_context:
                combined_context = (combined_context + "\n\n" + memory_context) if combined_context else memory_context

            if selfrag_mode:
                log_self_rag_prompt_text(
                    logger_obj=logger,
                    sample_index=entry.get("id", ""),
                    phase="trajectory_memory_context",
                    text=memory_context or "[EMPTY_MEMORY_CONTEXT]",
                )

            # 3. Execute task using official BFCL handler
            t_exec_start = time.time()
            result = execute_bfcl_task(
                handler=self.bfcl_handler,
                entry=entry,
                memory_context=combined_context if combined_context else None,
                transfer_mode=(self.mode == "test"),
            )
            t_exec = time.time() - t_exec_start

            if trace_ctx is not None:
                trace_ctx.outcome = {
                    "success": bool(result["success"]),
                    "turns": int(result["turns"]),
                    "calls_total": int(result["calls_total"]),
                    "error_type": result.get("error_type"),
                }

            t_total = time.time() - t0
            n_success_mems = len(processed_mems.get("successful", []))
            n_failed_mems = len(processed_mems.get("failed", []))
            err = result.get("error_type", "")
            in_tok = result.get("input_tokens", 0)
            out_tok = result.get("output_tokens", 0)
            logger.info(
                f"[Task] {entry['id']}: "
                f"{'PASS' if result['success'] else 'FAIL'} "
                f"| turns={result['turns']} calls={result['calls_total']} "
                f"| retrieve={t_retrieve:.1f}s exec={t_exec:.1f}s total={t_total:.1f}s "
                f"| mems={n_success_mems}s+{n_failed_mems}f "
                f"| tok={in_tok}+{out_tok}"
                f"{f' | err={err}' if err else ''}"
            )

            # 4. Attach memory metadata
            result["task_description"] = task_description
            result["retrieved_mems"] = processed_mems
            result["retrieved_queries"] = topk_queries
            result["sample_index"] = entry.get("id", "")
            result["selected_skills"] = selected_skills
            result["self_rag_use_retrieval"] = (
                bool(not disable_retrieval) if selfrag_mode else None
            )
            result["self_rag_retrieval_score"] = (
                float(self_rag_score) if selfrag_mode else None
            )
            result["self_rag_rationale"] = self_rag_rationale if selfrag_mode else None
            result["self_rag_rerank"] = self_rag_rerank if selfrag_mode else []
            result["self_rag_retrieved_before_rerank"] = (
                int(retrieved_before_rerank_count) if selfrag_mode else None
            )
            result["self_rag_selected_after_rerank"] = (
                int(selected_after_rerank_count) if selfrag_mode else None
            )

            return result

    def _sample_mini_batch(
        self, indices: List[int], phase: str = "train", dataset: Optional[List] = None,
        max_workers: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """Execute a mini-batch of tasks in parallel."""
        src = dataset if dataset is not None else self.dataset
        workers = max_workers or min(self.batch_size, len(indices))
        collected: List[Dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(self._execute_single_task, src[i], phase): i
                for i in indices
            }
            for future in tqdm(as_completed(futures), total=len(futures), desc="Mini-batch"):
                try:
                    result = future.result()
                    collected.append(result)
                except Exception as e:
                    idx = futures[future]
                    logger.error(f"Task {idx} failed: {e}")
        return collected

    def _add_to_memid_pair_fifo(
        self,
        memid_pair: OrderedDict,
        key: str,
        values: List[str],
        max_capacity: int = 10000,
    ):
        """Add memory reference to memid_pair with FIFO eviction policy."""
        if key not in memid_pair:
            if len(memid_pair) >= max_capacity:
                oldest_key = next(iter(memid_pair))
                memid_pair.pop(oldest_key)
            memid_pair[key] = []

        memid_pair[key].extend(values)
        memid_pair.move_to_end(key)
        return memid_pair

    def _evaluate(
        self, eval_dataset: List[Dict[str, Any]], eval_type: str, after_epoch: int
    ) -> None:
        """Run evaluation on validation or test set.

        Args:
            eval_dataset: List of evaluation entries
            eval_type: String identifier ('Validation' or 'Test')
            after_epoch: Current epoch number for logging
        """
        if not eval_dataset:
            logger.warning(f"No {eval_type} dataset available for evaluation.")
            return

        logger.info(
            f"\n--- Starting {eval_type} Evaluation (after Epoch {after_epoch}) ---"
        )
        logger.info(f"Evaluating on {len(eval_dataset)} {eval_type.lower()} samples...")

        eval_indices = list(range(len(eval_dataset)))
        eval_trajs = self._sample_mini_batch(
            eval_indices, phase="eval", dataset=eval_dataset,
            max_workers=len(eval_dataset),
        )

        if not eval_trajs:
            logger.warning(f"No trajectories collected during {eval_type} evaluation.")
            if self.writer:
                self.writer.add_scalar(f"Evaluation/Success_Rate/{eval_type}", 0.0, after_epoch)
            return

        successes = sum(1 for traj in eval_trajs if traj["success"])
        success_rate = successes / len(eval_trajs) if eval_trajs else 0.0

        # Cumulative SR: track which test tasks have been solved in any epoch
        cum_sr: Optional[float] = None
        if eval_type == "Test":
            for traj in eval_trajs:
                key = traj.get("id") or traj.get("sample_index")
                if key is not None and traj.get("success"):
                    self._test_cum_success_ids.add(str(key))
            cum_sr = (
                len(self._test_cum_success_ids) / self._test_cum_total
                if self._test_cum_total > 0 else 0.0
            )

        logger.info(
            f"--- {eval_type} Evaluation Complete (after Epoch {after_epoch}) ---"
        )
        logger.info(
            f"Success Rate: {success_rate:.2%} ({successes}/{len(eval_trajs)})"
        )
        if cum_sr is not None:
            logger.info(
                f"Cumulative Test SR: {cum_sr:.2%} "
                f"({len(self._test_cum_success_ids)}/{self._test_cum_total})"
            )

        # TensorBoard
        if self.writer:
            self.writer.add_scalar(
                f"Evaluation/Success_Rate/{eval_type}", success_rate, after_epoch
            )
            if eval_type == "Test" and cum_sr is not None:
                self.writer.add_scalar(
                    "Evaluation/Cumulative_Success_Rate/Test", cum_sr, after_epoch
                )

        # Log to results
        self.results_log.append({
            "epoch": f"eval_s{after_epoch}",
            "after_epoch": after_epoch,
            "mode": eval_type,
            "success": success_rate,
            "cum_success": cum_sr,
        })

        # Save eval traces
        traces_test_dir = self.ck_dir / "traces_test"
        traces_test_dir.mkdir(exist_ok=True)
        eval_trace_path = traces_test_dir / f"trace_epoch_{after_epoch}.jsonl"
        with open(eval_trace_path, "w") as f:
            for traj in eval_trajs:
                f.write(json.dumps({
                    "id": traj["id"],
                    "success": traj["success"],
                    "error_type": traj.get("error_type"),
                    "input_tokens": traj.get("input_tokens", 0),
                    "output_tokens": traj.get("output_tokens", 0),
                    "system_prompt_length": traj.get("system_prompt_length", 0),
                    "n_retrieved_success": len(traj.get("retrieved_mems", {}).get("successful", [])),
                    "n_retrieved_failed": len(traj.get("retrieved_mems", {}).get("failed", [])),
                    "calls_total": traj.get("calls_total", 0),
                    "turns": traj.get("turns", 0),
                    "trajectory": traj.get("trajectory", ""),
                    "task_description": traj.get("task_description", ""),
                }, ensure_ascii=False) + "\n")

        # Save step_prompts for 1 task (first with non-empty steps) for debugging
        eval_prompt_dir = self.ck_dir / "step_prompts" / f"{eval_type.lower()}_epoch_{after_epoch}"
        eval_prompt_dir.mkdir(parents=True, exist_ok=True)
        for traj in eval_trajs:
            sp = traj.get("step_prompts")
            if sp:
                p = eval_prompt_dir / f"{traj['id']}.json"
                with open(p, "w") as f:
                    json.dump({
                        "id": traj["id"],
                        "success": traj["success"],
                        "error_type": traj.get("error_type"),
                        "step_prompts": sp,
                    }, f, ensure_ascii=False, indent=2)
                break  # only save 1 for debugging

    def run(self, num_episodes: int = 0) -> None:
        """Main training loop: iterate epochs (epochs) over the dataset."""
        num_epochs = num_episodes if num_episodes > 0 else self.num_epoch
        all_indices = list(range(len(self.dataset)))

        # Track memory references for chain MDP
        memid_pair: OrderedDict = OrderedDict()
        self.memory_service.set_memid_pair(memid_pair)
        des_id_list: List[tuple] = []  # For chain MDP: [(task_desc, mem_id), ...]

        # On resume, restore prior metrics from checkpoint
        if self.start_epoch > 0:
            # Prefer the source checkpoint dir (original experiment), fall back to new ck_dir
            if self._resume_checkpoint_dir:
                snapshot_dir = os.path.join(
                    self._resume_checkpoint_dir, str(self.start_epoch - 1)
                )
            else:
                snapshot_dir = os.path.join(
                    str(self.ck_dir), "snapshot", str(self.start_epoch - 1)
                )
            extras = self._load_runner_metrics(snapshot_dir)
            # Restore memid_pair and des_id_list for chain MDP / memq
            if "memid_pair" in extras:
                for k, v in extras["memid_pair"].items():
                    memid_pair[k] = v
                logger.info(f"Restored memid_pair with {len(memid_pair)} entries")
            if "des_id_list" in extras:
                des_id_list.extend(
                    (desc, mid) for desc, mid in extras["des_id_list"]
                )
                logger.info(f"Restored des_id_list with {len(des_id_list)} entries")

        # Eval-only mode: load checkpoint(s) → run test/valid → exit (no training)
        if self.mode == "test":
            logger.info("=== Eval-only mode (mode=test) ===")
            if not self.test_dataset and not self.valid_dataset:
                logger.warning("No test or validation dataset available for eval-only mode.")
                return

            # Discover all epoch snapshots to sweep through
            snapshot_parent = self._resume_checkpoint_dir
            if not snapshot_parent:
                snapshot_parent = str(self.ck_dir / "snapshot")

            epoch_dirs: List[int] = []
            if os.path.isdir(snapshot_parent):
                for item in os.listdir(snapshot_parent):
                    item_path = os.path.join(snapshot_parent, item)
                    if os.path.isdir(item_path) and item.isdigit():
                        epoch_dirs.append(int(item))
            epoch_dirs.sort()

            if not epoch_dirs:
                # Fallback: single eval at the currently loaded checkpoint
                logger.info("No snapshot epochs found, evaluating current memory state.")
                epoch_dirs = [max(self.start_epoch - 1, 0)]
                skip_reload = True
            else:
                skip_reload = False
                logger.info(f"Found {len(epoch_dirs)} snapshot epochs to evaluate: {epoch_dirs}")

            for ep in epoch_dirs:
                if not skip_reload:
                    ep_path = os.path.join(snapshot_parent, str(ep))
                    logger.info(f"\n--- Loading snapshot epoch {ep} from {ep_path} ---")
                    try:
                        self.memory_service.load_checkpoint_snapshot(ep_path)
                    except Exception as e:
                        logger.error(f"Failed to load snapshot epoch {ep}: {e}")
                        continue

                eval_label = ep + 1  # display as 1-based
                if self.test_dataset:
                    self._evaluate(self.test_dataset, "Test", eval_label)
                if self.valid_dataset:
                    self._evaluate(self.valid_dataset, "Validation", eval_label)

            self._save_metrics()
            if self.writer:
                self.writer.close()
            logger.info("Eval-only mode complete.")
            return

        # Initial evaluation before training (if not resuming from checkpoint)
        if self.start_epoch == 0 and self.val_before_train:
            if self.valid_dataset:
                logger.info("\n" + "=" * 50)
                logger.info("Running initial validation evaluation before training...")
                logger.info("=" * 50)
                self._evaluate(self.valid_dataset, "Validation", 0)
            else:
                logger.info("Skipping initial validation (no validation dataset)")
        else:
            logger.info(
                f"Skipping initial validation (start_epoch={self.start_epoch}, "
                f"val_before_train={self.val_before_train})"
            )

        for epoch_num in range(self.start_epoch, num_epochs):
            # Per-epoch dir for step-level prompt debug logs
            step_prompt_dir = self.ck_dir / "step_prompts" / f"epoch_{epoch_num}"
            step_prompt_dir.mkdir(parents=True, exist_ok=True)
            logger.info(f"=== Epoch {epoch_num + 1}/{num_epochs} ===")
            epoch_start = time.time()

            # Keep task ordering independent from treatment-specific exploration draws.
            epoch_indices = list(range(len(self.dataset)))
            random.Random(self.random_seed + epoch_num).shuffle(epoch_indices)

            # Split into mini-batches
            batches = [
                epoch_indices[i : i + self.batch_size]
                for i in range(0, len(epoch_indices), self.batch_size)
            ]

            epoch_successes = 0
            epoch_total = 0
            epoch_input_tokens = 0
            epoch_output_tokens = 0
            epoch_traces: List[Dict[str, Any]] = []
            debug_prompts: List[Dict[str, Any]] = []
            epoch_trajectories: List[Dict[str, Any]] = []
            epoch_td_error_sq = 0.0
            epoch_td_error_count = 0
            epoch_memq_edges: list = []
            epoch_rl_successes: List[bool] = []
            epoch_rl_retrieved_ids: List[List[str]] = []

            for batch_idx, batch_indices in enumerate(batches):
                logger.info(
                    f"  Mini-batch {batch_idx + 1}/{len(batches)} "
                    f"({len(batch_indices)} tasks)"
                )

                # 1. Execute tasks
                t_batch_start = time.time()
                collected_trajs = self._sample_mini_batch(batch_indices)
                t_batch_exec = time.time() - t_batch_start

                epoch_trajectories.extend(collected_trajs)

                # Save 1 prompt per minibatch for debugging
                if collected_trajs:
                    sample = collected_trajs[0]
                    debug_prompts.append({
                        "epoch": epoch_num,
                        "batch": batch_idx,
                        "id": sample["id"],
                        "success": sample["success"],
                        "system_prompt": sample.get("system_prompt", ""),
                        "system_prompt_length": sample.get("system_prompt_length", 0),
                        "n_retrieved_success": len(sample.get("retrieved_mems", {}).get("successful", [])),
                        "n_retrieved_failed": len(sample.get("retrieved_mems", {}).get("failed", [])),
                        "input_tokens": sample.get("input_tokens", 0),
                    })

                # 2. Extract results
                successes = [t["success"] for t in collected_trajs]
                task_descriptions = [t["task_description"] for t in collected_trajs]
                trajectories = [t["trajectory"] for t in collected_trajs]

                retrieved_ids_list = [
                    [
                        mem.get("memory_id", "")
                        for mem_list in t["retrieved_mems"].values()
                        for mem in mem_list
                    ]
                    for t in collected_trajs
                ]

                epoch_successes += sum(successes)
                epoch_total += len(successes)
                batch_input_tokens = sum(t.get("input_tokens", 0) for t in collected_trajs)
                batch_output_tokens = sum(t.get("output_tokens", 0) for t in collected_trajs)
                epoch_input_tokens += batch_input_tokens
                epoch_output_tokens += batch_output_tokens

                # 3a. Q-value updates (batch mode = per mini-batch)
                t_rl_start = time.time()
                if self.algorithm.lower() in ("memrl", "memq") and self.memrl_update_mode == "batch":
                    try:
                        updated_q_list = self.memory_service.update_values(
                            successes, retrieved_ids_list
                        )
                        self.memory_service._update_q_max()
                        logger.info(
                            f"[RL] Updated Q-values for mini-batch {batch_idx + 1}: {len(updated_q_list)} memories"
                        )
                    except Exception as e:
                        logger.warning(f"Q-value update failed: {e}")
                elif "memrl" in self.algorithm.lower() and self.memrl_update_mode == "epoch":
                    epoch_rl_successes.extend(successes)
                    epoch_rl_retrieved_ids.extend(retrieved_ids_list)

                # 3b. TD(λ) eligibility trace — defer TD to section end (backward Bellman)
                if self.algorithm.lower() == "memq":
                    try:
                        # Step B: decay traces from previous mini-batch
                        self.memory_service.decay_traces()

                        # Step A: activate traces for this mini-batch's retrieved memories
                        self.memory_service.record_retrieval_traces(retrieved_ids_list)

                        # Collect per-task edge data for deferred backward-pass TD computation
                        for traj_idx, traj in enumerate(collected_trajs):
                            reward = (
                                self.rl_config.success_reward
                                if traj["success"]
                                else self.rl_config.failure_reward
                            )
                            r_ids = retrieved_ids_list[traj_idx] if traj_idx < len(retrieved_ids_list) else []
                            epoch_memq_edges.append({
                                "reward": reward,
                                "retrieved_ids": r_ids,
                                "new_mem_id": None,  # backfilled after add_memories
                            })

                        logger.info(
                            f"[MemQ] Collected {len(collected_trajs)} edges for deferred Bellman TD "
                            f"(mini-batch {batch_idx + 1}), "
                            f"traces={len(self.memory_service._eligibility_traces)}"
                        )
                    except Exception as e:
                        logger.warning(f"Etrace update failed: {e}")

                # 3c. mem2skill co-retrieval tracking
                m2s_cfg = getattr(self.memory_service, "_mem2skill_config", None)
                if m2s_cfg is not None and getattr(m2s_cfg, "enabled", False):
                    self.memory_service.track_co_retrieval(retrieved_ids_list, successes)
                    # Collect selected skill IDs per task for tracking
                    selected_skill_ids_list = [
                        [s["skill_id"] for s in traj.get("selected_skills", [])]
                        for traj in collected_trajs
                    ]
                    self.memory_service.track_skill_retrievals(selected_skill_ids_list, successes)

                # 4. Build new memories (batch operation with deduplication)
                t_rl_total = time.time() - t_rl_start
                t_mem_start = time.time()
                metadatas_update: List[Dict[str, Any]] = []
                for traj in collected_trajs:
                    raw_sid = traj.get("sample_index", "")
                    task_id: Any = raw_sid
                    try:
                        if raw_sid is not None and str(raw_sid).strip().isdigit():
                            task_id = int(str(raw_sid).strip())
                    except Exception:
                        task_id = raw_sid

                    metadatas_update.append({
                        "source_benchmark": "BFCL",
                        "phase": "train",
                        "lb_epoch": epoch_num,
                        "sample_index": task_id,
                        "task_id": task_id,
                        "success": traj["success"],
                        "q_value": (
                            float(self.rl_config.q_init_pos) if traj["success"]
                            else float(self.rl_config.q_init_neg)
                        ) if self.rl_config else 0.5,
                        "q_visits": 0,
                        "q_updated_at": datetime.now().isoformat(),
                        "last_used_at": datetime.now().isoformat(),
                        "reward_ma": 0.0,
                    })

                retrieved_queries = [
                    traj.get("retrieved_queries", []) for traj in collected_trajs
                ]

                try:
                    result_vis = self.memory_service.add_memories(
                        task_descriptions=task_descriptions,
                        trajectories=trajectories,
                        successes=successes,
                        retrieved_memory_queries=retrieved_queries,
                        retrieved_memory_ids_list=retrieved_ids_list,
                        metadatas=metadatas_update,
                    )

                    # Track memory references for chain MDP
                    for i, (task_desc, mem_id) in enumerate(result_vis):
                        if mem_id:
                            des_id_list.append((task_desc, mem_id))
                            if retrieved_ids_list[i]:
                                self._add_to_memid_pair_fifo(
                                    memid_pair,
                                    key=mem_id,
                                    values=retrieved_ids_list[i],
                                    max_capacity=10000,
                                )

                    # Backfill new_mem_id into deferred memq edges
                    if self.algorithm == "memq" and epoch_memq_edges:
                        offset = len(epoch_memq_edges) - len(result_vis)
                        for i, (task_desc, mem_id) in enumerate(result_vis):
                            if mem_id and 0 <= offset + i < len(epoch_memq_edges):
                                epoch_memq_edges[offset + i]["new_mem_id"] = mem_id
                except Exception as e:
                    logger.warning(f"Memory add failed: {e}")

                # Log per-task results
                t_mem_total = time.time() - t_mem_start
                batch_pass = sum(successes)
                batch_total = len(successes)
                logger.info(
                    f"[Batch {batch_idx+1}/{len(batches)}] "
                    f"pass={batch_pass}/{batch_total} "
                    f"| exec={t_batch_exec:.1f}s rl={t_rl_total:.1f}s mem={t_mem_total:.1f}s "
                    f"| tok={batch_input_tokens}in+{batch_output_tokens}out "
                    f"| epoch_so_far={epoch_successes}/{epoch_total}"
                )
                for traj in collected_trajs:
                    self.results_log.append({
                        "epoch": epoch_num,
                        "id": traj["id"],
                        "success": traj["success"],
                        "turns": traj["turns"],
                        "calls": traj["calls_total"],
                        "error_type": traj.get("error_type"),
                    })
                    # Collect trace for JSONL dump
                    trace_rec: Dict[str, Any] = {
                        "id": traj["id"],
                        "success": traj["success"],
                        "turns": traj["turns"],
                        "calls_total": traj["calls_total"],
                        "input_tokens": traj.get("input_tokens", 0),
                        "output_tokens": traj.get("output_tokens", 0),
                        "error_type": traj.get("error_type"),
                        "error_message": traj.get("error_message"),
                        "trajectory": traj.get("trajectory", ""),
                        "task_description": traj.get("task_description", ""),
                        "system_prompt_length": traj.get("system_prompt_length", 0),
                        "n_retrieved_success": len(traj.get("retrieved_mems", {}).get("successful", [])),
                        "n_retrieved_failed": len(traj.get("retrieved_mems", {}).get("failed", [])),
                        "retrieved_memory_ids": [
                            mem.get("memory_id", "")
                            for mem_list in traj.get("retrieved_mems", {}).values()
                            for mem in mem_list
                        ],
                    }
                    # Save full prompt for first task of each epoch (for debug)
                    if len(epoch_traces) == 0:
                        trace_rec["system_prompt_full"] = traj.get("system_prompt", "")
                    epoch_traces.append(trace_rec)

            # Cumulative success rate (solved in any epoch up to current)
            self._update_cum_success(epoch_trajectories)
            cum_acc = self._current_cum_acc()
            logger.info(
                f"Epoch {epoch_num + 1} Cumulative Success Rate: {cum_acc:.2%}"
            )

            # Epoch end: deferred memrl Q-value update (epoch mode)
            if "memrl" in self.algorithm and self.memrl_update_mode == "epoch" and epoch_rl_successes:
                updated_q_list = self.memory_service.update_values(
                    epoch_rl_successes, epoch_rl_retrieved_ids
                )
                self.memory_service._update_q_max()
                logger.info(
                    f"[RL] Epoch-deferred Q-value update for epoch {epoch_num + 1}: {len(updated_q_list)} memories"
                )

            # Epoch end: backward-pass Bellman TD + flush (memq)
            if self.algorithm == "memq":
                # Backward pass: compute per-edge δ = R + γ·Q(child) - Q(parent)
                if epoch_memq_edges:
                    td_sum, td_sq, td_cnt = self.memory_service.compute_bellman_td_and_accumulate(
                        epoch_memq_edges, memid_pair
                    )
                    epoch_td_error_sq = td_sq
                    epoch_td_error_count = td_cnt

                # Flush accumulated ΔQ to store
                memq_results = self.memory_service.flush_memq_updates()
                logger.info(
                    f"[MemQ] Flushed {len(memq_results)} Q-value updates for epoch {epoch_num + 1}"
                )
                self.memory_service.reset_traces(keep_eligibility=True)

                # Log TD_Error to TensorBoard
                if self.writer:
                    self.writer.add_scalar(
                        "Train/TD_Error",
                        epoch_td_error_sq / epoch_td_error_count if epoch_td_error_count > 0 else 0.0,
                        epoch_num,
                    )

            # Update max Q for max-scaling normalization in next epoch's retrievals
            # Must run AFTER both MDP and memq have finished modifying Q-values
            self.memory_service._update_q_max()

            # Epoch end: mem2skill consolidation
            m2s_cfg = getattr(self.memory_service, "_mem2skill_config", None)
            if m2s_cfg is not None and getattr(m2s_cfg, "enabled", False):
                self.memory_service.consolidate_skills(epoch=epoch_num)
                self.memory_service.save_mem2skill_report(
                    str(self.ck_dir), epoch=epoch_num
                )

            # Epoch end: periodic validation evaluation
            if self.mode != "test":
                if self.valid_interval > 0 and (epoch_num + 1) % self.valid_interval == 0:
                    if self.valid_dataset:
                        self._evaluate(self.valid_dataset, "Validation", epoch_num + 1)
                    else:
                        logger.info("Validation evaluation skipped (no validation dataset)")
                    if self.test_dataset:
                        self._evaluate(self.test_dataset, "Test", epoch_num + 1)

            # Checkpoint
            ckpt_meta = self.memory_service.save_checkpoint_snapshot(
                str(self.ck_dir), ckpt_id=epoch_num
            )
            logger.info(f"Saved checkpoint: {ckpt_meta}")

            # Save runner metrics (cumulative success IDs + results_log) alongside checkpoint
            snapshot_dir = os.path.join(str(self.ck_dir), "snapshot", str(epoch_num))
            self._save_runner_metrics(
                snapshot_dir,
                memid_pair=memid_pair,
                des_id_list=des_id_list,
            )

            # Provider-level token usage (includes inference + memory ops + mem2skill)
            provider_llm_tokens = 0
            provider_emb_tokens = 0
            try:
                if hasattr(self.llm_provider, "get_token_usage"):
                    llm_usage = self.llm_provider.get_token_usage()
                    provider_llm_tokens = llm_usage.get("total_tokens", 0)
                if hasattr(self.embedding_provider, "get_token_usage"):
                    emb_usage = self.embedding_provider.get_token_usage()
                    provider_emb_tokens = emb_usage.get("total_tokens", 0)
            except Exception:
                pass

            # Epoch metrics
            epoch_rate = epoch_successes / epoch_total if epoch_total else 0
            elapsed = time.time() - epoch_start

            inference_total = epoch_input_tokens + epoch_output_tokens
            grand_total = inference_total + provider_llm_tokens + provider_emb_tokens

            # gpt-5-nano pricing: 0.28 CNY/Mtoken input, 2.24 CNY/Mtoken output
            est_cost_inference = epoch_input_tokens / 1e6 * 0.28 + epoch_output_tokens / 1e6 * 2.24
            # Memory LLM rough estimate (assume ~50% input, ~50% output by token count)
            est_cost_memory = provider_llm_tokens / 1e6 * 0.28 * 0.5 + provider_llm_tokens / 1e6 * 2.24 * 0.5
            est_cost_embed = provider_emb_tokens / 1e6 * 0.28  # embedding is input-only pricing
            est_cost_total = est_cost_inference + est_cost_memory + est_cost_embed

            logger.info(
                f"\n{'='*60}\n"
                f"[Epoch {epoch_num + 1}/{num_epochs} DONE] "
                f"train={epoch_rate:.1%} ({epoch_successes}/{epoch_total})"
                + f" time={elapsed:.0f}s ({elapsed/60:.1f}min)\n"
                f"Tokens: inference={inference_total/1e6:.2f}M "
                f"+ memory_llm={provider_llm_tokens/1e6:.2f}M "
                f"+ embed={provider_emb_tokens/1e6:.2f}M "
                f"= total {grand_total/1e6:.2f}M\n"
                f"Est. cost: ¥{est_cost_total:.2f} "
                f"(inference=¥{est_cost_inference:.2f} "
                f"memory=¥{est_cost_memory:.2f} "
                f"embed=¥{est_cost_embed:.2f})\n"
                f"{'='*60}"
            )
            logger.info(
                f"Epoch {epoch_num + 1} complete: "
                f"success_rate={epoch_rate:.3f} "
                f"({epoch_successes}/{epoch_total}) "
                f"time={elapsed:.1f}s"
            )

            # Write per-task trace JSONL for this epoch
            traces_train_dir = self.ck_dir / "traces_train"
            traces_train_dir.mkdir(exist_ok=True)
            trace_path = traces_train_dir / f"trace_epoch_{epoch_num}.jsonl"
            with open(trace_path, "w") as f:
                for rec in epoch_traces:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            logger.info(f"Trace saved: {trace_path} ({len(epoch_traces)} tasks)")

            # Write debug prompts (1 per minibatch) for this epoch
            debug_prompts_dir = self.ck_dir / "debug_prompts"
            debug_prompts_dir.mkdir(exist_ok=True)
            debug_path = debug_prompts_dir / f"epoch_{epoch_num}.jsonl"
            with open(debug_path, "w") as f:
                for rec in debug_prompts:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            logger.info(f"Debug prompts saved: {debug_path} ({len(debug_prompts)} batches)")

            if self.writer:
                self.writer.add_scalar("Train/Epoch_Success_Rate", epoch_rate, epoch_num)
                self.writer.add_scalar("Train/Epoch_Successes", epoch_successes, epoch_num)
                self.writer.add_scalar("Train/Epoch_Total", epoch_total, epoch_num)
                self.writer.add_scalar("Train/Cumulative_Success_Rate", cum_acc, epoch_num)
                # Per-source token usage
                self.writer.add_scalar("Token_Usage/Inference_Input", epoch_input_tokens, epoch_num)
                self.writer.add_scalar("Token_Usage/Inference_Output", epoch_output_tokens, epoch_num)
                self.writer.add_scalar("Token_Usage/Inference_Total", inference_total, epoch_num)
                self.writer.add_scalar("Token_Usage/Memory_LLM", provider_llm_tokens, epoch_num)
                self.writer.add_scalar("Token_Usage/Embedding", provider_emb_tokens, epoch_num)
                # Grand total
                self.writer.add_scalar("Token_Usage/Grand_Total", grand_total, epoch_num)
                # Cost
                self.writer.add_scalar("Cost_CNY/Inference", est_cost_inference, epoch_num)
                self.writer.add_scalar("Cost_CNY/Memory", est_cost_memory, epoch_num)
                self.writer.add_scalar("Cost_CNY/Embedding", est_cost_embed, epoch_num)
                self.writer.add_scalar("Cost_CNY/Total", est_cost_total, epoch_num)

        # Save final metrics
        self._save_metrics()
        if self.writer:
            self.writer.close()

    def _save_runner_metrics(self, snapshot_dir: str, **kwargs: Any) -> None:
        """Persist cumulative success tracking alongside checkpoint snapshot."""
        os.makedirs(snapshot_dir, exist_ok=True)
        payload: Dict[str, Any] = {
            "cum_success_ids": sorted(self._cum_success_ids),
            "test_cum_success_ids": sorted(self._test_cum_success_ids),
            "results_log": self.results_log,
        }
        # Save memid_pair and des_id_list for chain MDP / memq resume
        if "memid_pair" in kwargs:
            payload["memid_pair"] = {
                k: v for k, v in kwargs["memid_pair"].items()
            }
        if "des_id_list" in kwargs:
            payload["des_id_list"] = kwargs["des_id_list"]
        path = os.path.join(snapshot_dir, "runner_metrics.json")
        with open(path, "w") as f:
            json.dump(payload, f)
        logger.info(
            f"Saved runner metrics: {len(self._cum_success_ids)} cum_success_ids, "
            f"{len(self.results_log)} results_log entries"
        )

    def _load_runner_metrics(self, snapshot_dir: str) -> Dict[str, Any]:
        """Restore cumulative success tracking from a checkpoint snapshot.

        Returns:
            Dict with optional 'memid_pair' and 'des_id_list' for caller to restore.
        """
        path = os.path.join(snapshot_dir, "runner_metrics.json")
        extras: Dict[str, Any] = {}
        if not os.path.isfile(path):
            logger.warning(
                f"No runner_metrics.json at {snapshot_dir}, cumulative metrics will reset"
            )
            return extras
        with open(path) as f:
            payload = json.load(f)
        self._cum_success_ids = set(payload.get("cum_success_ids", []))
        self._test_cum_success_ids = set(payload.get("test_cum_success_ids", []))
        self.results_log = payload.get("results_log", [])
        if "memid_pair" in payload:
            extras["memid_pair"] = payload["memid_pair"]
        if "des_id_list" in payload:
            extras["des_id_list"] = payload["des_id_list"]
        logger.info(
            f"Restored {len(self._cum_success_ids)} cum_success_ids, "
            f"{len(self.results_log)} results_log entries from checkpoint"
            f"{', memid_pair' if 'memid_pair' in extras else ''}"
            f"{', des_id_list' if 'des_id_list' in extras else ''}"
        )
        return extras

    def _save_metrics(self) -> None:
        """Save aggregated metrics to JSON."""
        metrics_path = self.ck_dir / "metric.json"
        total = len(self.results_log)
        correct = sum(1 for r in self.results_log if r.get("success") is True)
        metrics: Dict[str, Any] = {
            "overall": {
                "total_tasks": total,
                "correct": correct,
                "accuracy": correct / total if total else 0,
            },
            "per_epoch": {},
        }
        # Per-epoch breakdown
        for entry in self.results_log:
            sec = str(entry["epoch"])
            if sec.startswith("eval_"):
                continue  # Skip eval entries
            if sec not in metrics["per_epoch"]:
                metrics["per_epoch"][sec] = {"total": 0, "correct": 0}
            metrics["per_epoch"][sec]["total"] += 1
            if entry.get("success") is True:
                metrics["per_epoch"][sec]["correct"] += 1

        for sec, data in metrics["per_epoch"].items():
            data["accuracy"] = data["correct"] / data["total"] if data["total"] else 0

        with open(metrics_path, "w") as f:
            json.dump(metrics, f, indent=2)
        logger.info(f"Saved metrics to {metrics_path}")
