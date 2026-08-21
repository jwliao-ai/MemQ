"""GPQA RL Runner for MemRL2.

Handles Graduate-level QA benchmark evaluation with memory-driven RL.
Single-turn QA with deterministic letter-matching answer checking.

Follows the same architecture as LLBRunner: multi-epoch training
with memory retrieval, Q-value updates, and mem2skill support.
"""

from __future__ import annotations

import json
import logging
import os
import random
import time
from collections import OrderedDict, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
from tqdm import tqdm

try:
    from torch.utils.tensorboard import SummaryWriter
except Exception:  # pragma: no cover - optional dependency
    SummaryWriter = None  # type: ignore[assignment]

from .base_runner import BaseRunner
from mrl_tg.service.memory_service import MemoryService
from mrl_tg.service.value_driven import RLConfig
from mrl_tg.providers.llm import OpenAILLM
from mrl_tg.providers.embedding import OpenAIEmbedder

from mrl_tg.gpqa_eval.data_loader import GPQAItem, load_gpqa_dataset
from mrl_tg.gpqa_eval.prompts import build_gpqa_messages, format_question_prompt, format_trajectory
from mrl_tg.gpqa_eval.answer_parser import parse_answer, check_correct
from mrl_tg.gpqa_eval.memory_context import format_gpqa_memory_context
from .selfrag_utils import (
    is_selfrag_sampling_algorithm,
    log_self_rag_prompt_text,
    plan_self_rag_retrieval,
    rerank_self_rag_memories,
)
from mrl_tg import VPIController

logger = logging.getLogger(__name__)


class GPQARunner(BaseRunner):
    """Runner for GPQA (Graduate-level QA) benchmark evaluation.

    Orchestrates multi-epoch training over GPQA questions with:
    - Memory retrieval (Two-Phase: similarity -> Q-value selection)
    - Q-learning updates (memrl, memq)
    - mem2skill consolidation
    - Checkpoint saving/loading
    """

    def __init__(
        self,
        root: Path,
        memory_service: MemoryService,
        llm_provider: OpenAILLM,
        embedding_provider: OpenAIEmbedder,
        exp_name: str,
        gpqa_data_dir: str,
        gpqa_variant: str = "diamond",
        gpqa_prompt_type: str = "chain_of_thought",
        gpqa_use_few_shot: bool = False,
        num_epochs: int = 10,
        batch_size: int = 5,
        rl_config: Optional[RLConfig] = None,
        retrieve_k: int = 5,
        random_seed: int = 42,
        dataset_ratio: float = 1.0,
        train_valid_split: float = 0.8,
        start_epoch: int = 0,
        algorithm: str = "memq",
        memrl_update_mode: str = "batch",
        memq_update_mode: str = "epoch",
        val_before_train: bool = True,
        valid_interval: int = 2,
        mem2skill_config: Optional[Any] = None,
        tb_log_dir: Optional[str] = None,
        tb_overwrite: bool = True,
        split_file: str = "",
        mode: str = "train",
        resume_checkpoint_dir: Optional[str] = None,
        strip_success_trajectory: bool = False,
        vpi_config: Optional[Any] = None,
        vpi_resume_path: Optional[str] = None,
    ):
        self.root = Path(root)
        self.memory_service = memory_service
        self.llm_provider = llm_provider
        self.embedding_provider = embedding_provider
        self.exp_name = exp_name
        self.gpqa_data_dir = gpqa_data_dir
        self.gpqa_variant = gpqa_variant
        self.gpqa_prompt_type = gpqa_prompt_type
        self.gpqa_use_few_shot = gpqa_use_few_shot
        self.num_epochs = num_epochs
        self.batch_size = batch_size
        self.rl_config = rl_config
        self.retrieve_k = retrieve_k
        self.random_seed = random_seed
        self.dataset_ratio = dataset_ratio
        self.train_valid_split = train_valid_split
        self.start_epoch = start_epoch
        self.algorithm = algorithm.lower()
        self.memrl_update_mode = memrl_update_mode.lower().strip()
        self.memq_update_mode = memq_update_mode.lower().strip()
        self.val_before_train = val_before_train
        self.valid_interval = valid_interval
        self.mode = mode
        self.strip_success_trajectory = strip_success_trajectory
        self._resume_checkpoint_dir = resume_checkpoint_dir
        self.vpi_config = vpi_config
        self.vpi_resume_path = vpi_resume_path
        self.vpi_controller: Optional[VPIController] = None

        self.results_log: List[Dict[str, Any]] = []
        self._cum_success_ids: Set[int] = set()
        self._cum_total: int = 0

        random.seed(random_seed)

        # mem2skill: pass config to memory_service
        if mem2skill_config is not None:
            self.memory_service._mem2skill_config = mem2skill_config

        # --- TensorBoard ---
        from .tb_utils import init_tb_writer

        ts = time.strftime("%Y%m%d-%H%M%S")
        _default_tb = (
            self.root / "logs" / "tensorboard"
            / f"gpqa_{self.exp_name}_{ts}"
        )
        self.writer, _tb_dir = init_tb_writer(
            default_dir=_default_tb,
            tb_log_dir=tb_log_dir,
            tb_overwrite=tb_overwrite,
        )

        # --- Checkpoint directory ---
        self.ck_dir = (
            self.root / "results" / "gpqa"
            / f"exp_{self.exp_name}_{ts}"
        )
        self.ck_dir.mkdir(parents=True, exist_ok=True)

        # --- File logging (same as BFCL) ---
        file_handler = logging.FileHandler(self.ck_dir / "run.log")
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(logging.Formatter("%(asctime)s %(name)s %(levelname)s %(message)s"))
        logging.getLogger().addHandler(file_handler)

        # --- Load dataset ---
        if split_file:
            # Fixed split from JSON file (like BFCL)
            all_items, _ = load_gpqa_dataset(
                data_dir=gpqa_data_dir,
                variant=gpqa_variant,
                seed=random_seed,
                dataset_ratio=dataset_ratio,
                train_valid_split=1.0,  # load all, split manually
            )
            with open(split_file) as f:
                split_data = json.load(f)
            train_ids = set(split_data["train"])
            test_ids = set(split_data["test"])
            self.train_items = [it for it in all_items if it.record_id in train_ids]
            self.valid_items = [it for it in all_items if it.record_id in test_ids]
            logger.info(
                f"Split file loaded: {len(self.train_items)} train, "
                f"{len(self.valid_items)} test (from {split_file})"
            )
        else:
            self.train_items, self.valid_items = load_gpqa_dataset(
                data_dir=gpqa_data_dir,
                variant=gpqa_variant,
                seed=random_seed,
                dataset_ratio=dataset_ratio,
                train_valid_split=train_valid_split,
            )

        self._cum_total = len(self.train_items)

        # Create epoch splits: replicate train_items for each epoch (same as LLB)
        self.epoch_splits: List[List[GPQAItem]] = [
            list(self.train_items) for _ in range(self.num_epochs)
        ]

        logger.info(f"GPQA dataset loaded: {len(self.train_items)} train, {len(self.valid_items)} valid")
        logger.info(f"Variant: {self.gpqa_variant}, Prompt: {self.gpqa_prompt_type}")
        logger.info(f"Epochs: {self.num_epochs}, Batch size: {self.batch_size}")
        logger.info(f"Algorithm: {self.algorithm}, memrl_update_mode: {self.memrl_update_mode}")

        if self.algorithm == "vpi":
            if self.vpi_config is None or not bool(getattr(self.vpi_config, "enabled", False)):
                raise ValueError("algorithm=vpi requires vpi.enabled=true")
            self.memory_service.enable_value_driven = True
            self.vpi_controller = VPIController(
                memory_service=self.memory_service,
                llm_provider=self.llm_provider,
                embedding_provider=self.embedding_provider,
                routing_queries=[format_question_prompt(item) for item in self.train_items],
                config=self.vpi_config,
                state_dir=self.ck_dir / "vpi",
                seed=self.random_seed,
                resume_path=self.vpi_resume_path,
            )
            logger.info(
                "VPI initialized with %d fixed regions and vendored TextGrad",
                len(self.vpi_controller.critics),
            )

    # ------------------------------------------------------------------
    # Utility methods
    # ------------------------------------------------------------------

    def _log_token_usage(self, epoch_num: int, mini_batch: Optional[int] = None) -> None:
        """Log current token usage for LLM and Embedding providers (best-effort)."""
        try:
            if not hasattr(self.llm_provider, "get_token_usage") or not hasattr(
                self.embedding_provider, "get_token_usage"
            ):
                return

            llm_usage = self.llm_provider.get_token_usage()
            emb_usage = self.embedding_provider.get_token_usage()

            context = f"Epoch {epoch_num}"
            if mini_batch is not None:
                context += f" Mini-batch {mini_batch}"

            logger.info(f"\n=== Token Usage after {context} ===")
            logger.info(f"LLM Prompt Tokens:     {llm_usage.get('prompt_tokens', 0)}")
            logger.info(f"LLM Completion Tokens: {llm_usage.get('completion_tokens', 0)}")
            logger.info(f"LLM Total Tokens:      {llm_usage.get('total_tokens', 0)}")
            logger.info(f"Embedding Total Tokens: {emb_usage.get('total_tokens', 0)}")
            logger.info(
                f"GRAND TOTAL:           "
                f"{llm_usage.get('total_tokens', 0) + emb_usage.get('total_tokens', 0)}"
            )
            logger.info("==========================================\n")

            # Log to TensorBoard (only for epoch level to avoid clutter)
            if hasattr(self, "writer") and self.writer and mini_batch is None:
                self.writer.add_scalar(
                    "Token_Usage/LLM_Total",
                    llm_usage.get("total_tokens", 0),
                    epoch_num,
                )
                self.writer.add_scalar(
                    "Token_Usage/Embedding_Total",
                    emb_usage.get("total_tokens", 0),
                    epoch_num,
                )
                self.writer.add_scalar(
                    "Token_Usage/Grand_Total",
                    llm_usage.get("total_tokens", 0) + emb_usage.get("total_tokens", 0),
                    epoch_num,
                )

        except Exception as e:
            logger.warning(f"Failed to log token usage: {e}")

    def process_retrieve_mems(
        self, retrieved_mems: List[dict]
    ) -> Dict[str, List[dict]]:
        """Process retrieved memories into success/failed categories.

        Args:
            retrieved_mems: List of retrieved memory dictionaries.

        Returns:
            Dictionary with 'successful' and/or 'failed' keys containing
            categorized memories.
        """
        success_mems = []
        failed_mems = []

        for mem in retrieved_mems:
            metadata = mem["metadata"]
            is_success = (
                metadata.get("success", False)
                if isinstance(metadata, dict)
                else getattr(metadata, "success", False)
            )

            if is_success:
                success_mems.append(mem)
            else:
                failed_mems.append(mem)

        final_mems: Dict[str, List[dict]] = {}
        if success_mems:
            final_mems["successful"] = success_mems
        if failed_mems:
            final_mems["failed"] = failed_mems

        return final_mems

    def _update_cum_success(self, trajectories: List[Dict[str, Any]]) -> None:
        """Mark tasks as cumulatively solved if they succeeded in this epoch."""
        for traj in trajectories:
            key = traj.get("sample_index")
            if key is not None and traj.get("success"):
                self._cum_success_ids.add(key)

    def _current_cum_acc(self) -> float:
        """Return fraction of unique tasks solved in any epoch so far."""
        if self._cum_total <= 0:
            return 0.0
        return len(self._cum_success_ids) / self._cum_total

    @staticmethod
    def _add_to_memid_pair_fifo(
        memid_pair: OrderedDict,
        key: str,
        values: List[str],
        max_capacity: int = 10000,
    ) -> OrderedDict:
        """Add memory reference to memid_pair with FIFO eviction policy.

        Args:
            memid_pair: OrderedDict storing memory references.
            key: New memory ID.
            values: List of referenced memory IDs.
            max_capacity: Maximum number of keys to keep.

        Returns:
            The updated memid_pair.
        """
        if key not in memid_pair:
            if len(memid_pair) >= max_capacity:
                oldest_key = next(iter(memid_pair))
                removed_value = memid_pair.pop(oldest_key)
                logger.debug(
                    f"[FIFO] Evicted oldest memid_pair entry: {oldest_key} "
                    f"(had {len(removed_value)} refs)"
                )
            memid_pair[key] = []

        memid_pair[key].extend(values)
        memid_pair.move_to_end(key)
        return memid_pair

    # ------------------------------------------------------------------
    # Trajectory sampling
    # ------------------------------------------------------------------

    def _sample_single_trajectory(
        self, item: GPQAItem, phase: str = "train"
    ) -> Optional[Dict[str, Any]]:
        """Sample a single trajectory for a GPQA question.

        Args:
            item: A GPQAItem instance.
            phase: Phase name ('train' or 'eval').

        Returns:
            Trajectory dictionary or None if failed.
        """
        try:
            task_description = format_question_prompt(item)

            # 0. LLM-driven skill selection (before memory retrieval)
            selected_skills: list = []
            m2s_cfg = (
                getattr(self.memory_service, "_mem2skill_config", None)
                if self.memory_service
                else None
            )
            if (
                m2s_cfg
                and getattr(m2s_cfg, "enabled", False)
                and getattr(self.memory_service, "_skill_store", None)
            ):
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
                    sample_index=item.index,
                    logger_obj=logger,
                )
                retrieval_query = plan.query
                retrieval_k = plan.top_k
                self_rag_score = float(plan.retrieval_score)
                self_rag_rationale = plan.rationale
                disable_retrieval = not bool(plan.use_retrieval)
                logger.info(
                    f"[Self-RAG] sample={item.index} "
                    f"use_retrieval={not disable_retrieval} "
                    f"score={self_rag_score:.3f} top_k={retrieval_k} "
                    f"query={retrieval_query[:120]!r}"
                )

            if self.memory_service is not None and not disable_retrieval and retrieval_k > 0:
                try:
                    thr = (
                        getattr(
                            self.rl_config,
                            "sim_threshold",
                            getattr(self.rl_config, "tau", 0.0),
                        )
                        if self.rl_config
                        else 0.0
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
                            sample_index=item.index,
                            logger_obj=logger,
                        )

                    if selfrag_mode:
                        selected_after_rerank_count = len(retrieved_mems)
                        logger.info(
                            f"[Self-RAG] sample={item.index} "
                            f"retrieved_before_rerank={retrieved_before_rerank_count} "
                            f"selected_after_rerank={selected_after_rerank_count}"
                        )

                    # Process and categorize memories
                    processed_mems = self.process_retrieve_mems(retrieved_mems)

                    # Collect constituent IDs to omit when skill is selected
                    omit_ids: set = set()
                    if (
                        selected_skills
                        and m2s_cfg
                        and getattr(m2s_cfg, "omit_constituents_in_prompt", False)
                    ):
                        for sk in selected_skills:
                            omit_ids.update(sk.get("constituent_ids", []))

                    # Format memory context
                    if processed_mems:
                        memory_context = format_gpqa_memory_context(
                            processed_mems,
                            omit_memory_ids=omit_ids or None,
                            strip_success_trajectory=self.strip_success_trajectory,
                        )

                except Exception as e:
                    logger.warning(
                        f"Memory retrieval failed for item {item.index}: {e}"
                    )
            elif selfrag_mode:
                logger.info(
                    f"[Self-RAG] sample={item.index} "
                    "retrieved_before_rerank=0 selected_after_rerank=0"
                )

            if selfrag_mode:
                log_self_rag_prompt_text(
                    logger_obj=logger,
                    sample_index=item.index,
                    phase="trajectory_memory_context",
                    text=memory_context or "[EMPTY_MEMORY_CONTEXT]",
                )

            # 2. Format skill context
            skill_ctx_str: Optional[str] = None
            if selected_skills:
                from mrl_tg.lifelongbench_eval.memory_context import format_skill_context
                skill_ctx_str = format_skill_context(selected_skills) or None

            # 3. Build messages
            messages = build_gpqa_messages(
                item=item,
                prompt_type=self.gpqa_prompt_type,
                memory_context=memory_context or None,
                skill_context=skill_ctx_str,
                use_few_shot=self.gpqa_use_few_shot,
                transfer_mode=(self.mode == "test"),
            )
            system_prompt = messages[0]["content"] if messages else ""
            user_prompt = messages[1]["content"] if len(messages) > 1 else ""

            # 4. Call LLM
            try:
                generation_kwargs: Dict[str, Any] = {}
                if (
                    self.algorithm == "vpi"
                    and self.vpi_config is not None
                    and bool(getattr(self.vpi_config, "disable_actor_thinking", False))
                ):
                    generation_kwargs["extra_body"] = {
                        "chat_template_kwargs": {"enable_thinking": False}
                    }
                model_output = self.llm_provider.generate(
                    messages, temperature=0.0,
                    **generation_kwargs,
                )
            except Exception as e:
                logger.error(
                    f"LLM call failed after all retries for item {item.index} "
                    f"({item.domain}): {e}",
                    exc_info=True,
                )
                model_output = ""

            # 5. Parse answer and check correctness
            parsed_answer = parse_answer(model_output)
            success = check_correct(parsed_answer, item.correct_index)

            # 6. Format trajectory string for memory building
            #    For failures, include the correct answer so the reflection
            #    LLM can produce targeted analysis (matching LLB/BFCL pattern).
            trajectory = format_trajectory(
                item, model_output, include_correct=not success,
            )

            logger.info(
                f"[{phase}] Item {item.index} ({item.domain}): "
                f"parsed={parsed_answer} correct={item.correct_letter} "
                f"{'PASS' if success else 'FAIL'}"
            )

            return {
                "sample_index": item.index,
                "task_description": task_description,
                "trajectory": trajectory,
                "raw_output": model_output,
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
                "retrieved_mems": processed_mems,
                "retrieved_queries": (
                    topk_queries if topk_queries else [(task_description, 1.0)]
                ),
                "selected_skills": selected_skills,
                "success": success,
                "parsed_answer": parsed_answer,
                "domain": item.domain,
                "subdomain": item.subdomain,
                "self_rag_use_retrieval": (
                    bool(not disable_retrieval) if selfrag_mode else None
                ),
                "self_rag_retrieval_score": (
                    float(self_rag_score) if selfrag_mode else None
                ),
                "self_rag_rationale": self_rag_rationale if selfrag_mode else None,
                "self_rag_rerank": self_rag_rerank if selfrag_mode else [],
                "self_rag_retrieved_before_rerank": (
                    int(retrieved_before_rerank_count) if selfrag_mode else None
                ),
                "self_rag_selected_after_rerank": (
                    int(selected_after_rerank_count) if selfrag_mode else None
                ),
            }

        except Exception as e:
            logger.error(
                f"Failed to sample trajectory for item {item.index}: {e}",
                exc_info=True,
            )
            return None

    def _sample_from_indices(
        self, items: List[GPQAItem], phase: str = "train"
    ) -> List[Dict[str, Any]]:
        """Sample trajectories for given GPQA items in parallel.

        Args:
            items: List of GPQAItem instances to process.
            phase: Phase name ('train' or 'eval').

        Returns:
            List of trajectory dictionaries.
        """
        completed_trajectories: List[Dict[str, Any]] = []

        logger.info(f"Sampling {len(items)} trajectories in parallel...")

        with ThreadPoolExecutor(max_workers=self.batch_size) as executor:
            future_to_item = {}
            for item in items:
                future = executor.submit(
                    self._sample_single_trajectory, item, phase
                )
                future_to_item[future] = item

            for future in tqdm(
                as_completed(future_to_item),
                total=len(items),
                desc=f"Sampling {phase}",
            ):
                item = future_to_item[future]
                try:
                    traj = future.result()
                    if traj is not None:
                        completed_trajectories.append(traj)
                except Exception as e:
                    logger.error(
                        f"Error sampling trajectory for item {item.index}: {e}",
                        exc_info=True,
                    )

        logger.info(
            f"Completed {len(completed_trajectories)}/{len(items)} trajectories"
        )
        return completed_trajectories

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    def _evaluate(
        self,
        items: List[GPQAItem],
        eval_type: str,
        after_epoch: int,
    ) -> None:
        """Run evaluation on validation or test set.

        Args:
            items: List of GPQAItem instances to evaluate.
            eval_type: String identifier ('Validation' or 'Test').
            after_epoch: Current epoch number for logging.
        """
        if not items:
            logger.warning(f"No {eval_type} dataset available for evaluation.")
            return

        logger.info(
            f"\n--- Starting {eval_type} Evaluation (after Epoch {after_epoch}) ---"
        )
        logger.info(f"Evaluating on {len(items)} {eval_type.lower()} samples...")

        eval_trajs = self._sample_from_indices(items, phase="eval")

        if not eval_trajs:
            logger.warning(f"No trajectories collected during {eval_type} evaluation.")
            self.writer.add_scalar(
                f"Evaluation/Accuracy/{eval_type}", 0.0, after_epoch
            )
            return

        # Overall accuracy
        successes = sum(1 for traj in eval_trajs if traj["success"])
        accuracy = successes / len(eval_trajs) if eval_trajs else 0.0

        # Per-domain accuracy
        domain_correct: Dict[str, int] = defaultdict(int)
        domain_total: Dict[str, int] = defaultdict(int)
        for traj in eval_trajs:
            domain = traj.get("domain", "Unknown")
            domain_total[domain] += 1
            if traj["success"]:
                domain_correct[domain] += 1

        logger.info(
            f"--- {eval_type} Evaluation Complete (after Epoch {after_epoch}) ---"
        )
        logger.info(
            f"Overall Accuracy: {accuracy:.2%} ({successes}/{len(eval_trajs)})"
        )
        for domain in sorted(domain_total.keys()):
            d_acc = domain_correct[domain] / domain_total[domain]
            logger.info(
                f"  {domain}: {d_acc:.2%} ({domain_correct[domain]}/{domain_total[domain]})"
            )

        # TensorBoard logging
        self.writer.add_scalar(
            f"Evaluation/Accuracy/{eval_type}", accuracy, after_epoch
        )
        for domain in sorted(domain_total.keys()):
            d_acc = domain_correct[domain] / domain_total[domain]
            self.writer.add_scalar(
                f"Evaluation/Accuracy_{eval_type}/{domain}", d_acc, after_epoch
            )

        # Parse failure rate
        parse_failures = sum(
            1 for traj in eval_trajs if traj.get("parsed_answer") is None
        )
        if parse_failures > 0:
            self.writer.add_scalar(
                f"Evaluation/Parse_Failure_Rate/{eval_type}",
                parse_failures / len(eval_trajs),
                after_epoch,
            )

        # Log to results
        self.results_log.append(
            {
                "epoch": f"eval_s{after_epoch}",
                "after_epoch": after_epoch,
                "mode": eval_type,
                "success": accuracy,
            }
        )

        # Save eval traces
        traces_eval_dir = self.ck_dir / f"traces_{eval_type.lower()}"
        traces_eval_dir.mkdir(exist_ok=True)
        eval_trace_path = traces_eval_dir / f"trace_epoch_{after_epoch}.jsonl"
        with open(eval_trace_path, "w") as f:
            for traj in eval_trajs:
                rec = {
                    "sample_index": traj["sample_index"],
                    "domain": traj.get("domain", ""),
                    "success": traj["success"],
                    "parsed_answer": traj.get("parsed_answer"),
                    "raw_output": traj.get("raw_output", ""),
                    "task_description": traj.get("task_description", ""),
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        logger.info(f"Eval trace saved: {eval_trace_path} ({len(eval_trajs)} tasks)")

        # Log token usage
        self._log_token_usage(after_epoch)

    # ------------------------------------------------------------------
    # Main run loop
    # ------------------------------------------------------------------

    def run(self, num_episodes: int = 0) -> None:
        """Main entry point for running GPQA evaluation with RL training.

        Supports multiple algorithms through a single unified run flow:
        - 'memrl': Direct Q-value updates (batch or epoch mode)
        - 'memq': Eligibility-trace delta-Q with backward-pass Bellman TD

        Args:
            num_episodes: Unused (kept for BaseRunner interface compatibility).
        """
        logger.info("Starting GPQA RL evaluation...")
        logger.info(f"Variant: {self.gpqa_variant}")
        logger.info(f"Train items: {len(self.train_items)}, Valid items: {len(self.valid_items)}")
        logger.info(f"Num epochs: {self.num_epochs}")
        logger.info(f"Batch size: {self.batch_size}")
        logger.info(f"Algorithm: {self.algorithm}")
        logger.info(f"memrl_update_mode: {self.memrl_update_mode}")
        logger.info(f"memq_update_mode: {self.memq_update_mode}")

        # Track memory references for chain MDP
        memid_pair: OrderedDict = OrderedDict()
        self.memory_service.set_memid_pair(memid_pair)

        # Eval-only mode: load checkpoint(s) → run valid → exit (no training)
        if self.mode == "test":
            logger.info("=== Eval-only mode (mode=test) ===")
            if not self.valid_items:
                logger.warning("No validation dataset available for eval-only mode.")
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
                self._evaluate(self.valid_items, "Validation", eval_label)

            self._analyze_and_report_results()
            self.writer.close()
            logger.info("Eval-only mode complete.")
            return

        # Initial evaluation before training (if not resuming from checkpoint)
        if self.start_epoch == 0 and self.val_before_train:
            if self.valid_items:
                logger.info("\n" + "=" * 50)
                logger.info("Running initial validation evaluation before training...")
                logger.info("=" * 50)
                self._evaluate(self.valid_items, "Validation", 0)
            else:
                logger.info("Skipping initial validation (no validation items)")
        else:
            logger.info(
                f"Skipping initial validation (start_epoch={self.start_epoch}, "
                f"val_before_train={self.val_before_train})"
            )

        # Main training loop
        for epoch_idx in range(self.start_epoch, len(self.epoch_splits)):
            epoch_num = epoch_idx + 1
            epoch_items = self.epoch_splits[epoch_idx]

            # Shuffle epoch items for diversity
            random.shuffle(epoch_items)

            logger.info(
                "\n" + "#" * 20
                + f" STARTING EPOCH {epoch_num}/{self.num_epochs} "
                + "#" * 20
            )
            logger.info(f"Total samples in epoch {epoch_num}: {len(epoch_items)}")

            # Split epoch into mini-batches
            num_mini_batches = int(np.ceil(len(epoch_items) / self.batch_size))
            epoch_mini_batches = [
                epoch_items[i * self.batch_size : (i + 1) * self.batch_size]
                for i in range(num_mini_batches)
            ]
            logger.info(
                f"Split into {len(epoch_mini_batches)} mini-batches "
                f"of size <= {self.batch_size}"
            )

            epoch_trajectories: List[Dict[str, Any]] = []
            des_id_list: List[Tuple[str, str]] = []
            epoch_memq_edges: list = []
            epoch_td_error_sq = 0.0
            epoch_td_error_count = 0
            epoch_traces: List[Dict[str, Any]] = []
            debug_prompts: List[Dict[str, Any]] = []

            # Deferred memrl Q updates (collected per mini-batch, applied at epoch end)
            deferred_successes: List[bool] = []
            deferred_retrieved_ids: List[List[str]] = []

            # Inner loop: iterate through mini-batches
            for mini_batch_idx, mini_batch_items in enumerate(
                tqdm(epoch_mini_batches, desc=f"Epoch {epoch_num}")
            ):
                logger.info(
                    f"Processing mini-batch {mini_batch_idx + 1}/"
                    f"{len(epoch_mini_batches)} in epoch {epoch_num}..."
                )

                # 1. Sample trajectories for this mini-batch
                collected_trajs = self._sample_from_indices(
                    mini_batch_items, phase="train"
                )

                if not collected_trajs:
                    logger.warning(
                        f"No trajectories collected for mini-batch {mini_batch_idx + 1}"
                    )
                    continue

                logger.info(
                    f"Mini-batch {mini_batch_idx + 1} collected "
                    f"{len(collected_trajs)} trajectories."
                )
                epoch_trajectories.extend(collected_trajs)

                # Save 1 prompt per mini-batch for debugging
                if collected_trajs:
                    sample = collected_trajs[0]
                    debug_prompts.append({
                        "epoch": epoch_num,
                        "batch": mini_batch_idx,
                        "sample_index": sample["sample_index"],
                        "success": sample["success"],
                        "system_prompt": sample.get("system_prompt", ""),
                        "user_prompt": sample.get("user_prompt", ""),
                        "n_retrieved_success": len(sample.get("retrieved_mems", {}).get("successful", [])),
                        "n_retrieved_failed": len(sample.get("retrieved_mems", {}).get("failed", [])),
                    })

                # Collect per-task trace records
                for traj in collected_trajs:
                    trace_rec: Dict[str, Any] = {
                        "sample_index": traj["sample_index"],
                        "domain": traj.get("domain", ""),
                        "subdomain": traj.get("subdomain", ""),
                        "success": traj["success"],
                        "parsed_answer": traj.get("parsed_answer"),
                        "task_description": traj.get("task_description", ""),
                        "raw_output": traj.get("raw_output", ""),
                        "n_retrieved_success": len(traj.get("retrieved_mems", {}).get("successful", [])),
                        "n_retrieved_failed": len(traj.get("retrieved_mems", {}).get("failed", [])),
                        "retrieved_memory_ids": [
                            mem.get("memory_id", "")
                            for mem_list in traj.get("retrieved_mems", {}).values()
                            for mem in mem_list
                        ],
                    }
                    # Save full system prompt for first task of each epoch (for debug)
                    if len(epoch_traces) == 0:
                        trace_rec["system_prompt_full"] = traj.get("system_prompt", "")
                    epoch_traces.append(trace_rec)

                # 2. Extract data for memory processing
                task_descriptions = [
                    traj["task_description"] for traj in collected_trajs
                ]
                trajectories = [
                    traj["trajectory"] for traj in collected_trajs
                ]
                successes = [traj["success"] for traj in collected_trajs]

                # Extract retrieved memory IDs
                retrieved_ids_list = [
                    [
                        mem["memory_id"]
                        for mem_list in traj["retrieved_mems"].values()
                        for mem in mem_list
                        if "memory_id" in mem
                    ]
                    for traj in collected_trajs
                ]

                retrieved_queries = [
                    traj["retrieved_queries"] for traj in collected_trajs
                ]

                # 3a. memrl Q-value update
                if "memrl" in self.algorithm and self.memrl_update_mode == "batch":
                    try:
                        updated_q_list = self.memory_service.update_values(
                            successes, retrieved_ids_list
                        )
                        self.memory_service._update_q_max()
                        logger.info(
                            f"[RL] Updated Q-values for mini-batch {mini_batch_idx + 1}: "
                            f"{len(updated_q_list)} memories"
                        )
                    except Exception as e:
                        logger.warning(f"Q-value update failed: {e}")
                elif "memrl" in self.algorithm and self.memrl_update_mode == "epoch":
                    deferred_successes.extend(successes)
                    deferred_retrieved_ids.extend(retrieved_ids_list)

                # 3b. TD(lambda) eligibility trace -- defer TD to epoch end
                if self.algorithm == "memq":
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
                        r_ids = (
                            retrieved_ids_list[traj_idx]
                            if traj_idx < len(retrieved_ids_list)
                            else []
                        )
                        epoch_memq_edges.append({
                            "reward": reward,
                            "retrieved_ids": r_ids,
                            "new_mem_id": None,  # backfilled after add_memories
                        })

                    logger.info(
                        f"[MemQ] Collected {len(collected_trajs)} edges for deferred "
                        f"Bellman TD (mini-batch {mini_batch_idx + 1}), "
                        f"traces={len(self.memory_service._eligibility_traces)}"
                    )

                # 3c. mem2skill co-retrieval tracking
                m2s_cfg = getattr(self.memory_service, "_mem2skill_config", None)
                if m2s_cfg is not None and getattr(m2s_cfg, "enabled", False):
                    self.memory_service.track_co_retrieval(retrieved_ids_list, successes)
                    selected_skill_ids_list = [
                        [s["skill_id"] for s in traj.get("selected_skills", [])]
                        for traj in collected_trajs
                    ]
                    self.memory_service.track_skill_retrievals(
                        selected_skill_ids_list, successes
                    )

                if self.algorithm == "vpi":
                    if self.vpi_controller is None:
                        raise RuntimeError("VPI controller was not initialized")
                    result_vis, vpi_stats = self.vpi_controller.process_batch(
                        collected_trajs,
                        epoch=epoch_num,
                    )
                    logger.info("[VPI] Mini-batch stats: %s", vpi_stats)
                    self.writer.add_scalar(
                        "VPI/Mean_Abs_Advantage",
                        vpi_stats["mean_abs_advantage"],
                        self.vpi_controller.batch_count,
                    )
                    self.writer.add_scalar(
                        "VPI/Memory_Count",
                        vpi_stats["memory_count"],
                        self.vpi_controller.batch_count,
                    )
                else:
                    # 4. Prepare metadata for the existing MemQ/MemRL methods.
                    metadatas_update: List[Dict[str, Any]] = []
                    for traj in collected_trajs:
                        raw_sid = traj.get("sample_index")
                        task_id: Any = raw_sid
                        try:
                            if raw_sid is not None and str(raw_sid).strip().isdigit():
                                task_id = int(str(raw_sid).strip())
                        except Exception:
                            task_id = raw_sid

                        metadatas_update.append(
                            {
                                "source_benchmark": "gpqa",
                                "phase": "train",
                                "lb_epoch": int(epoch_num),
                                "sample_index": task_id,
                                "task_id": task_id,
                                "domain": traj.get("domain", ""),
                                "subdomain": traj.get("subdomain", ""),
                                "parsed_answer": traj.get("parsed_answer"),
                                "success": traj["success"],
                                "q_value": (
                                    float(self.rl_config.q_init_pos)
                                    if traj["success"]
                                    else float(self.rl_config.q_init_neg)
                                )
                                if self.rl_config
                                else 0.5,
                                "q_visits": 0,
                                "q_updated_at": datetime.now().isoformat(),
                                "last_used_at": datetime.now().isoformat(),
                                "reward_ma": 0.0,
                            }
                        )

                    # 5. Add memories using the existing batch update.
                    result_vis = self.memory_service.add_memories(
                        task_descriptions=task_descriptions,
                        trajectories=trajectories,
                        successes=successes,
                        retrieved_memory_queries=retrieved_queries,
                        retrieved_memory_ids_list=retrieved_ids_list,
                        metadatas=metadatas_update,
                    )

                # 6. Track memory references (memid_pair for structural trace)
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
                    for i, (_, mem_id) in enumerate(result_vis):
                        if mem_id and 0 <= offset + i < len(epoch_memq_edges):
                            epoch_memq_edges[offset + i]["new_mem_id"] = mem_id

                # 7. Batch-mode memq: flush after each mini-batch
                if self.algorithm == "memq" and self.memq_update_mode == "batch":
                    if epoch_memq_edges:
                        _, td_sq, td_cnt = (
                            self.memory_service.compute_bellman_td_and_accumulate(
                                epoch_memq_edges, memid_pair
                            )
                        )
                        epoch_td_error_sq += td_sq
                        epoch_td_error_count += td_cnt
                        epoch_memq_edges.clear()
                    memq_results = self.memory_service.flush_memq_updates()
                    logger.info(
                        f"[MemQ] Batch flush: {len(memq_results)} Q-value updates "
                        f"(mini-batch {mini_batch_idx + 1})"
                    )
                    self.memory_service.reset_traces(keep_eligibility=True)

                logger.info(
                    f"Mini-batch {mini_batch_idx + 1} memory update complete."
                )
                self._log_token_usage(epoch_num, mini_batch=mini_batch_idx + 1)

            # ============================================================
            # Post-epoch processing
            # ============================================================
            logger.info(
                f"Epoch {epoch_num} complete. "
                f"Total {len(epoch_trajectories)} trajectories collected."
            )

            # Calculate and log epoch metrics
            if epoch_trajectories:
                epoch_success = sum(
                    1 for traj in epoch_trajectories if traj["success"]
                )
                epoch_accuracy = (
                    epoch_success / len(epoch_trajectories)
                    if epoch_trajectories
                    else 0.0
                )

                # Per-domain accuracy
                domain_correct: Dict[str, int] = defaultdict(int)
                domain_total: Dict[str, int] = defaultdict(int)
                for traj in epoch_trajectories:
                    domain = traj.get("domain", "Unknown")
                    domain_total[domain] += 1
                    if traj["success"]:
                        domain_correct[domain] += 1

                # Parse failure count
                parse_failures = sum(
                    1
                    for traj in epoch_trajectories
                    if traj.get("parsed_answer") is None
                )

                logger.info(
                    f"Epoch {epoch_num} Training Stats: "
                    f"Accuracy={epoch_accuracy:.2%} "
                    f"({epoch_success}/{len(epoch_trajectories)}), "
                    f"Parse Failures={parse_failures}"
                )
                for domain in sorted(domain_total.keys()):
                    d_acc = domain_correct[domain] / domain_total[domain]
                    logger.info(
                        f"  {domain}: {d_acc:.2%} "
                        f"({domain_correct[domain]}/{domain_total[domain]})"
                    )

                # TensorBoard logging
                self.writer.add_scalar(
                    "Train/Epoch_Accuracy", epoch_accuracy, epoch_num
                )
                for domain in sorted(domain_total.keys()):
                    d_acc = domain_correct[domain] / domain_total[domain]
                    self.writer.add_scalar(
                        f"Train/Domain_Accuracy/{domain}", d_acc, epoch_num
                    )
                if parse_failures > 0:
                    self.writer.add_scalar(
                        "Train/Parse_Failure_Rate",
                        parse_failures / len(epoch_trajectories),
                        epoch_num,
                    )

                # Log individual results
                for traj_data in epoch_trajectories:
                    self.results_log.append(
                        {
                            "epoch": epoch_num,
                            "mode": "train",
                            "sample_index": traj_data["sample_index"],
                            "domain": traj_data.get("domain", ""),
                            "success": traj_data["success"],
                            "parsed_answer": traj_data.get("parsed_answer"),
                        }
                    )

                # Cumulative success rate (solved in any epoch up to current)
                self._update_cum_success(epoch_trajectories)
                cum_acc = self._current_cum_acc()
                logger.info(
                    f"Epoch {epoch_num} Cumulative Success Rate: {cum_acc:.2%}"
                )
                self.writer.add_scalar(
                    "Train/Cumulative_Success_Rate", cum_acc, epoch_num
                )

            # 6b. Deferred memrl Q-value update (epoch mode)
            if "memrl" in self.algorithm and self.memrl_update_mode == "epoch" and deferred_successes:
                try:
                    updated_q_list = self.memory_service.update_values(
                        deferred_successes, deferred_retrieved_ids
                    )
                    self.memory_service._update_q_max()
                    logger.info(
                        f"[RL] Epoch-end Q-value update: {len(updated_q_list)} memories "
                        f"({len(deferred_successes)} tasks deferred)"
                    )
                except Exception as e:
                    logger.warning(f"Epoch Q-value update failed: {e}")

            # 7. After epoch: backward-pass Bellman TD + flush (memq epoch mode)
            if self.algorithm == "memq" and self.memq_update_mode == "epoch":
                if epoch_memq_edges:
                    _, td_sq, td_cnt = (
                        self.memory_service.compute_bellman_td_and_accumulate(
                            epoch_memq_edges, memid_pair
                        )
                    )
                    epoch_td_error_sq = td_sq
                    epoch_td_error_count = td_cnt

                memq_results = self.memory_service.flush_memq_updates()
                logger.info(
                    f"[MemQ] Flushed {len(memq_results)} Q-value updates "
                    f"for epoch {epoch_num}"
                )
                self.memory_service.reset_traces(keep_eligibility=True)

                # Log TD_Error to TensorBoard
                self.writer.add_scalar(
                    "Train/TD_Error",
                    (
                        epoch_td_error_sq / epoch_td_error_count
                        if epoch_td_error_count > 0
                        else 0.0
                    ),
                    epoch_num,
                )

            # Update max Q for max-scaling normalization in next epoch's retrievals
            # Must run AFTER both MDP and memq have finished modifying Q-values
            self.memory_service._update_q_max()

            # 8. After epoch: mem2skill consolidation
            m2s_cfg = getattr(self.memory_service, "_mem2skill_config", None)
            if m2s_cfg is not None and getattr(m2s_cfg, "enabled", False):
                self.memory_service.consolidate_skills(epoch=epoch_num)
                self.memory_service.save_mem2skill_report(
                    str(self.ck_dir), epoch=epoch_num
                )

            # Save checkpoint
            ckpt_meta = self.memory_service.save_checkpoint_snapshot(
                self.ck_dir, ckpt_id=epoch_num
            )
            logger.info(f"Saved checkpoint: {ckpt_meta}")
            if self.vpi_controller is not None:
                vpi_snapshot = self.vpi_controller.save_snapshot(epoch_num)
                logger.info("Saved VPI critic snapshot: %s", vpi_snapshot)

            # Save runner metrics alongside checkpoint
            snapshot_dir = os.path.join(str(self.ck_dir), "snapshot", str(epoch_num))
            self._save_runner_metrics(snapshot_dir)

            # Write per-task trace JSONL for this epoch
            traces_train_dir = self.ck_dir / "traces_train"
            traces_train_dir.mkdir(exist_ok=True)
            trace_path = traces_train_dir / f"trace_epoch_{epoch_num}.jsonl"
            with open(trace_path, "w") as f:
                for rec in epoch_traces:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            logger.info(f"Trace saved: {trace_path} ({len(epoch_traces)} tasks)")

            # Write debug prompts (1 per mini-batch) for this epoch
            debug_prompts_dir = self.ck_dir / "debug_prompts"
            debug_prompts_dir.mkdir(exist_ok=True)
            debug_path = debug_prompts_dir / f"epoch_{epoch_num}.jsonl"
            with open(debug_path, "w") as f:
                for rec in debug_prompts:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            logger.info(f"Debug prompts saved: {debug_path} ({len(debug_prompts)} batches)")

            # Log token usage for epoch
            self._log_token_usage(epoch_num)

            # Periodic validation
            if self.valid_interval > 0 and epoch_num % self.valid_interval == 0:
                if self.valid_items:
                    self._evaluate(self.valid_items, "Validation", epoch_num)
                else:
                    logger.info("Validation evaluation skipped (no validation items)")

        # Final analysis
        self._analyze_and_report_results()

        # Close TensorBoard writer
        self.writer.close()
        logger.info("\nGPQA Training completed!")

    # ------------------------------------------------------------------
    # Checkpointing helpers
    # ------------------------------------------------------------------

    def _save_runner_metrics(self, snapshot_dir: str) -> None:
        """Persist cumulative success tracking alongside checkpoint snapshot."""
        os.makedirs(snapshot_dir, exist_ok=True)
        payload = {
            "cum_success_ids": sorted(self._cum_success_ids),
            "results_log": self.results_log,
        }
        path = os.path.join(snapshot_dir, "runner_metrics.json")
        with open(path, "w") as f:
            json.dump(payload, f)
        logger.info(
            f"Saved runner metrics: {len(self._cum_success_ids)} cum_success_ids, "
            f"{len(self.results_log)} results_log entries"
        )

    def _load_runner_metrics(self, snapshot_dir: str) -> None:
        """Restore cumulative success tracking from a checkpoint snapshot."""
        path = os.path.join(snapshot_dir, "runner_metrics.json")
        if not os.path.isfile(path):
            logger.warning(
                f"No runner_metrics.json at {snapshot_dir}, "
                f"cumulative metrics will reset"
            )
            return
        with open(path) as f:
            payload = json.load(f)
        self._cum_success_ids = set(payload.get("cum_success_ids", []))
        self.results_log = payload.get("results_log", [])
        logger.info(
            f"Restored {len(self._cum_success_ids)} cum_success_ids, "
            f"{len(self.results_log)} results_log entries from checkpoint"
        )

    # ------------------------------------------------------------------
    # Final analysis
    # ------------------------------------------------------------------

    def _analyze_and_report_results(self) -> None:
        """Analyze and report epoch-by-epoch performance including per-domain breakdown."""
        if not self.results_log:
            logger.warning("No results were logged. Cannot perform analysis.")
            return

        logger.info(
            "\n" + "#" * 20
            + " FULL EXPERIMENT FINISHED - FINAL RESULTS "
            + "#" * 20
        )
        results_df = pd.DataFrame(self.results_log)

        if "mode" not in results_df.columns:
            results_df["mode"] = "train"

        # --- Training Performance ---
        train_df = results_df[results_df["mode"] == "train"]
        if not train_df.empty:
            overall_accuracy = train_df["success"].mean()
            logger.info("\n--- Training Performance (on Train Set) ---")
            logger.info(f"Total Training Trajectories: {len(train_df)}")
            logger.info(f"Overall Accuracy: {overall_accuracy:.2%}")

            # Epoch-level performance
            epoch_performance = (
                train_df.groupby("epoch")
                .agg(accuracy=("success", "mean"), count=("success", "count"))
                .reset_index()
            )
            logger.info("\n>>> Training Accuracy by Epoch <<<")
            logger.info(
                epoch_performance.to_string(
                    index=False,
                    formatters={"accuracy": "{:.2%}".format},
                )
            )

            # Per-domain breakdown (if domain column exists)
            if "domain" in train_df.columns:
                logger.info("\n>>> Per-Domain Accuracy by Epoch <<<")
                domain_epoch = (
                    train_df.groupby(["epoch", "domain"])
                    .agg(accuracy=("success", "mean"), count=("success", "count"))
                    .reset_index()
                )
                domain_pivot = domain_epoch.pivot_table(
                    index="epoch", columns="domain", values="accuracy"
                )
                with pd.option_context("display.float_format", "{:.2%}".format):
                    logger.info(f"\n{domain_pivot}")

        # --- Evaluation Performance ---
        eval_df = results_df[results_df["mode"] != "train"]
        if not eval_df.empty:
            logger.info("\n--- Evaluation Performance Summary ---")
            logger.info("\n>>> Accuracy (%) by Evaluation Set <<<")
            eval_summary = eval_df.pivot_table(
                index="after_epoch", columns="mode", values="success"
            )
            with pd.option_context("display.float_format", "{:.2%}".format):
                logger.info(f"\n{eval_summary}")

        # --- Save results to CSV ---
        log_dir = self.root / "logs"
        log_dir.mkdir(exist_ok=True)
        results_csv_path = (
            log_dir
            / f"gpqa_results_{self.exp_name}_{time.strftime('%Y%m%d-%H%M%S')}.csv"
        )
        results_df.to_csv(results_csv_path, index=False)
        logger.info(f"\nDetailed results saved to: {results_csv_path}")

        # --- Save metrics JSON ---
        metrics_path = self.ck_dir / "metric.json"
        if not train_df.empty:
            per_epoch: Dict[str, Any] = {}
            for epoch_num, grp in train_df.groupby("epoch"):
                per_epoch[str(epoch_num)] = {
                    "total": len(grp),
                    "correct": int(grp["success"].sum()),
                    "accuracy": float(grp["success"].mean()),
                }
            metrics: Dict[str, Any] = {
                "overall": {
                    "total_tasks": len(train_df),
                    "correct": int(train_df["success"].sum()),
                    "accuracy": float(train_df["success"].mean()),
                },
                "per_epoch": per_epoch,
                "cumulative_unique_solved": len(self._cum_success_ids),
                "cumulative_unique_total": self._cum_total,
                "cumulative_accuracy": self._current_cum_acc(),
            }
            with open(metrics_path, "w") as f:
                json.dump(metrics, f, indent=2)
            logger.info(f"Metrics saved to {metrics_path}")
