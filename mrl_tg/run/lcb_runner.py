# memrl/run/lcb_runner.py
"""LiveCodeBench (LCB) benchmark runner.

Single-turn code generation runner following the ERQA runner's full RL
integration architecture.  Each task is one LLM call producing Python code
that is evaluated against test cases via subprocess isolation.  Supports
algorithm variants including memrl/memq/memp and Self-RAG
sampling modes (self_rag).
"""

import json
import logging
import os
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
from tqdm import tqdm

from ..lcb_eval.lcb_adapter import (
    LCB_MEMORY_SYSTEM_PROMPT,
    LCB_SYSTEM_PROMPT,
    extract_code,
    format_lcb_prompt,
    load_lcb_problems,
)
from ..lcb_eval.eval_utils import evaluate_code
from ..providers.llm import OpenAILLM
from ..providers.embedding import OpenAIEmbedder
from ..service.memory_service import MemoryService
from ..service.value_driven import RLConfig
from .base_runner import BaseRunner
from .selfrag_utils import (
    is_selfrag_sampling_algorithm,
    log_self_rag_prompt_text,
    plan_self_rag_retrieval,
    rerank_self_rag_memories,
    summarize_messages_for_log,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------


class LCBRunner(BaseRunner):
    """Runner for LiveCodeBench with full RL integration."""

    # ------------------------------------------------------------------ init

    def __init__(
        self,
        root: Path,
        memory_service: MemoryService,
        llm_provider: OpenAILLM,
        embedding_provider: OpenAIEmbedder,
        exp_name: str,
        data_file: str,
        num_epochs: int,
        batch_size: int,
        rl_config: Optional[RLConfig],
        retrieve_k: int = 5,
        mode: str = "train",
        random_seed: int = 42,
        valid_interval: int = 1,
        train_valid_split: float = 0.8,
        start_epoch: int = 0,
        algorithm: str = "memq",
        memrl_update_mode: str = "batch",
        memq_update_mode: str = "epoch",
        val_before_train: bool = True,
        mem2skill_config: Optional[Any] = None,
        tb_log_dir: Optional[str] = None,
        tb_overwrite: bool = True,
        temperature: float = 0.0,
        max_tokens: int = 4096,
        eval_timeout: int = 6,
        resume_checkpoint_path: Optional[str] = None,
    ):
        self.root = Path(root)
        self.memory_service = memory_service
        self.llm_provider = llm_provider
        self.embedding_provider = embedding_provider
        self.exp_name = exp_name
        self.data_file = data_file
        self.num_epochs = num_epochs
        self.batch_size = batch_size
        self.rl_config = rl_config
        self.retrieve_k = retrieve_k
        self.mode = mode
        self.random_seed = random_seed
        self.valid_interval = valid_interval
        self.train_valid_split = train_valid_split
        self.start_epoch = start_epoch
        self._resume_checkpoint_path = resume_checkpoint_path
        self.algorithm = algorithm
        self.memrl_update_mode = memrl_update_mode.lower().strip()
        self.memq_update_mode = memq_update_mode.lower().strip()
        self.val_before_train = val_before_train
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.eval_timeout = eval_timeout
        self.results_log: List[Dict[str, Any]] = []

        # mem2skill
        if mem2skill_config is not None:
            self.memory_service._mem2skill_config = mem2skill_config

        # Load data and split
        self._load_data()

        # Epoch splits: each epoch sees the full train set
        self.epoch_splits = [list(self.train_indices) for _ in range(self.num_epochs)]

        # Checkpoint / output dirs
        out_dir = self.root / "results" / "livecodebench"
        run_id = time.strftime("%Y%m%d-%H%M%S")
        self.ck_dir = out_dir / f"exp_{self.exp_name}_{run_id}"
        self.ck_dir.mkdir(parents=True, exist_ok=True)

        # TensorBoard
        from .tb_utils import init_tb_writer

        _default_tb = (
            self.root / "logs" / "tensorboard" / f"exp_{self.exp_name}_{run_id}"
        )
        self.writer, _tb_dir = init_tb_writer(
            default_dir=_default_tb,
            tb_log_dir=tb_log_dir,
            tb_overwrite=tb_overwrite,
        )
        logger.info(f"TensorBoard logs: {_tb_dir}")

        # Cumulative success tracking
        self._cum_success_ids: Set[str] = set()
        self._cum_total = len(self.train_indices)

    # --------------------------------------------------------------- data I/O

    def _load_data(self) -> None:
        """Load JSONL, split into train/valid."""
        all_problems = load_lcb_problems(self.data_file)

        # Build lookup by question_id
        self._all_lookup: Dict[str, Dict[str, Any]] = {}
        for p in all_problems:
            self._all_lookup[p["question_id"]] = p

        all_ids = list(self._all_lookup.keys())

        # Train/valid split
        np.random.seed(self.random_seed)
        np.random.shuffle(all_ids)
        split_idx = int(len(all_ids) * self.train_valid_split)
        train_ids = all_ids[:split_idx]
        valid_ids = all_ids[split_idx:]

        self._train_lookup = {qid: self._all_lookup[qid] for qid in train_ids}
        self._valid_lookup = {qid: self._all_lookup[qid] for qid in valid_ids}
        self.train_indices = train_ids

        logger.info(
            f"Split: {len(train_ids)} train, {len(valid_ids)} valid "
            f"(ratio={self.train_valid_split})"
        )
        # Log difficulty distribution
        from collections import Counter

        diff_counts = Counter(p["difficulty"] for p in all_problems)
        plat_counts = Counter(p["platform"] for p in all_problems)
        logger.info(f"Difficulties: {dict(diff_counts)}")
        logger.info(f"Platforms: {dict(plat_counts)}")

    # -------------------------------------------------------- memory formatting

    @staticmethod
    def _strip_memory_code(content: str) -> str:
        """Optionally strip code from memory to avoid direct copying."""
        # Keep full content — past solutions are valuable for code gen
        return content

    def _format_memory_context(
        self, processed_mems: Dict[str, List[dict]]
    ) -> Optional[str]:
        """Format retrieved memories into context string."""
        success_mems = processed_mems.get("successed", [])
        failed_mems = processed_mems.get("failed", [])
        if not success_mems and not failed_mems:
            return None

        parts = [
            "Below are solution references from past similar coding problems:"
        ]
        if success_mems:
            formatted = [
                m.get("content", "") for m in success_mems if m.get("content")
            ]
            if formatted:
                parts.append(
                    "--- SUCCESSFUL APPROACHES ---\n" + "\n\n".join(formatted)
                )
        if failed_mems:
            formatted = [
                m.get("content", "") for m in failed_mems if m.get("content")
            ]
            if formatted:
                parts.append(
                    "--- FAILED APPROACHES (avoid these mistakes) ---\n"
                    + "\n\n".join(formatted)
                )
        return "\n\n".join(parts)

    def process_retrieve_mems(
        self, retrieved_mems: List[dict]
    ) -> Dict[str, List[dict]]:
        """Categorize retrieved memories into success/failed."""
        success_mems = []
        failed_mems = []
        for mem in retrieved_mems:
            metadata = mem.get("metadata", {})
            if isinstance(metadata, dict):
                is_success = metadata.get("success", False)
            else:
                is_success = getattr(metadata, "success", False)
            if is_success:
                success_mems.append(mem)
            else:
                failed_mems.append(mem)
        result: Dict[str, List[dict]] = {}
        if success_mems:
            result["successed"] = success_mems
        if failed_mems:
            result["failed"] = failed_mems
        return result

    # ---------------------------------------------------- single-task sampling

    def _sample_single(
        self,
        sample_id: str,
        phase: str = "train",
        custom_lookup: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """Run one LCB problem: retrieve -> prompt -> LLM -> evaluate."""
        lookup = custom_lookup or self._train_lookup
        problem = lookup[sample_id]
        question_content = problem["question_content"]
        difficulty = problem.get("difficulty", "")
        platform = problem.get("platform", "")

        selfrag_mode = is_selfrag_sampling_algorithm(self.algorithm)
        retrieval_query = question_content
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
                task_description=question_content,
                default_k=retrieval_k,
                threshold=plan_threshold,
                sample_index=sample_id,
                logger_obj=logger,
            )
            retrieval_query = plan.query
            retrieval_k = plan.top_k
            self_rag_score = float(plan.retrieval_score)
            self_rag_rationale = plan.rationale
            disable_retrieval = not bool(plan.use_retrieval)

        # 1. Retrieve memories
        tau = getattr(
            self.rl_config,
            "sim_threshold",
            getattr(self.rl_config, "tau", 0.0),
        )
        selected_mems: List[Dict[str, Any]] = []
        topk_queries: List[Tuple[str, float]] = []
        if not disable_retrieval and retrieval_k > 0:
            ret = self.memory_service.retrieve_query(
                retrieval_query,
                k=retrieval_k,
                threshold=tau,
            )
            if isinstance(ret, tuple):
                selected_mems = ret[0].get("selected", [])
                topk_queries = ret[1]
            else:
                selected_mems, topk_queries = [], []

            if selfrag_mode:
                retrieved_before_rerank_count = len(selected_mems)

            if selfrag_mode and selected_mems:
                selected_mems, self_rag_rerank = rerank_self_rag_memories(
                    llm_provider=self.llm_provider,
                    task_description=question_content,
                    retrieved_mems=selected_mems,
                    top_k=retrieval_k,
                    sample_index=sample_id,
                    logger_obj=logger,
                )

            if selfrag_mode:
                selected_after_rerank_count = len(selected_mems)

        processed_mems = self.process_retrieve_mems(selected_mems)

        # 2. Select skills (mem2skill)
        selected_skills: list = []
        skill_context: Optional[str] = None
        m2s_cfg = getattr(self.memory_service, "_mem2skill_config", None)
        if m2s_cfg is not None and getattr(m2s_cfg, "enabled", False):
            try:
                selected_skills = (
                    self.memory_service.select_skills(question_content) or []
                )
                if selected_skills:
                    skill_text = "\n".join(
                        s.get("content", "")
                        for s in selected_skills
                        if s.get("content")
                    )
                    if skill_text.strip():
                        skill_context = f"[Relevant Skills]\n{skill_text}"
            except Exception as e:
                logger.warning(f"Skill selection failed: {e}")

        # 3. Build messages
        memory_context = self._format_memory_context(processed_mems)
        user_prompt = format_lcb_prompt(problem)

        system_prompt = (
            LCB_MEMORY_SYSTEM_PROMPT if memory_context else LCB_SYSTEM_PROMPT
        )
        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": system_prompt}
        ]
        if skill_context:
            messages.append({"role": "user", "content": skill_context})
        if memory_context:
            messages.append({"role": "user", "content": memory_context})
        messages.append({"role": "user", "content": user_prompt})

        if selfrag_mode:
            log_self_rag_prompt_text(
                logger_obj=logger,
                sample_index=sample_id,
                phase="trajectory_messages",
                text=summarize_messages_for_log(messages),
            )

        # 4. Call LLM
        llm_output = ""
        try:
            llm_output = self.llm_provider.generate(
                messages,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
        except Exception as e:
            logger.error(f"LLM generation failed for {sample_id}: {e}")

        # 5. Extract code
        code = extract_code(llm_output)

        # 6. Evaluate
        eval_result = evaluate_code(
            problem, code, timeout=self.eval_timeout
        )
        success = eval_result["passed"]

        # 7. Build trajectory text
        result_summary = (
            f"PASSED ({eval_result['num_passed']}/{eval_result['num_total']})"
            if success
            else f"FAILED ({eval_result['num_passed']}/{eval_result['num_total']}"
            + (f", error={eval_result['error']}" if eval_result.get("error") else "")
            + ")"
        )
        trajectory_text = (
            f"PROBLEM\n{question_content}\n\n"
            f"CODE\n{code}\n\n"
            f"RESULT\n{result_summary}\n"
        )

        return {
            "sample_index": sample_id,
            "task_description": question_content,
            "trajectory": trajectory_text,
            "success": success,
            "steps": 1,
            "predicted_code": code,
            "llm_output": llm_output,
            "difficulty": difficulty,
            "platform": platform,
            "question_title": problem.get("question_title", ""),
            "num_passed": eval_result["num_passed"],
            "num_total": eval_result["num_total"],
            "eval_error": eval_result.get("error"),
            "retrieved_mems": processed_mems,
            "retrieved_queries": topk_queries,
            "selected_skills": selected_skills,
            "self_rag_use_retrieval": (
                (not disable_retrieval) if selfrag_mode else None
            ),
            "self_rag_retrieval_score": (
                float(self_rag_score) if selfrag_mode else None
            ),
            "self_rag_rationale": (
                self_rag_rationale if selfrag_mode else None
            ),
            "self_rag_rerank": self_rag_rerank if selfrag_mode else [],
            "self_rag_retrieved_before_rerank": (
                int(retrieved_before_rerank_count) if selfrag_mode else None
            ),
            "self_rag_selected_after_rerank": (
                int(selected_after_rerank_count) if selfrag_mode else None
            ),
        }

    # --------------------------------------------------- batch-level sampling

    def _sample_from_indices(
        self,
        indices: List[str],
        phase: str = "train",
        custom_lookup: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> List[Dict[str, Any]]:
        """Parallel trajectory collection."""
        results: List[Dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=self.batch_size) as executor:
            future_to_idx = {
                executor.submit(
                    self._sample_single, idx, phase, custom_lookup
                ): idx
                for idx in indices
            }
            for future in as_completed(future_to_idx):
                idx = future_to_idx[future]
                try:
                    traj = future.result()
                    results.append(traj)
                except Exception as e:
                    logger.error(
                        f"Failed to sample {idx}: {e}", exc_info=True
                    )
        return results

    # ------------------------------------------------------------ evaluation

    def _evaluate(
        self,
        eval_lookup: Dict[str, Dict[str, Any]],
        eval_type: str,
        after_epoch: int,
    ) -> None:
        """Run evaluation on validation set."""
        if not eval_lookup:
            logger.warning(f"No {eval_type} dataset for evaluation.")
            return

        logger.info(
            f"\n--- Starting {eval_type} Evaluation "
            f"(after Epoch {after_epoch}) ---"
        )
        eval_keys = sorted(eval_lookup.keys())
        logger.info(
            f"Evaluating on {len(eval_keys)} {eval_type.lower()} samples..."
        )

        num_mb = int(np.ceil(len(eval_keys) / self.batch_size))
        eval_mini_batches = [
            eval_keys[i * self.batch_size : (i + 1) * self.batch_size]
            for i in range(num_mb)
        ]

        eval_trajs: List[Dict[str, Any]] = []
        for mb_keys in tqdm(eval_mini_batches, desc=f"{eval_type} Evaluation"):
            trajs = self._sample_from_indices(
                mb_keys, phase="eval", custom_lookup=eval_lookup
            )
            eval_trajs.extend(trajs)

        if not eval_trajs:
            logger.warning(
                f"No trajectories collected during {eval_type} evaluation."
            )
            self.writer.add_scalar(
                f"Evaluation/Success_Rate/{eval_type}", 0.0, after_epoch
            )
            return

        successes = sum(1 for t in eval_trajs if t["success"])
        success_rate = successes / len(eval_trajs)

        logger.info(
            f"--- {eval_type} Evaluation Complete "
            f"(after Epoch {after_epoch}) ---"
        )
        logger.info(
            f"Success Rate: {success_rate:.2%} ({successes}/{len(eval_trajs)})"
        )

        # Per-difficulty breakdown
        from collections import defaultdict

        diff_stats = defaultdict(lambda: {"total": 0, "correct": 0})
        for t in eval_trajs:
            d = t.get("difficulty", "unknown")
            diff_stats[d]["total"] += 1
            if t["success"]:
                diff_stats[d]["correct"] += 1
        for d, stats in sorted(diff_stats.items()):
            rate = (
                stats["correct"] / stats["total"]
                if stats["total"] > 0
                else 0
            )
            logger.info(
                f"  {d}: {rate:.2%} ({stats['correct']}/{stats['total']})"
            )

        self.writer.add_scalar(
            f"Evaluation/Success_Rate/{eval_type}", success_rate, after_epoch
        )
        self.results_log.append(
            {
                "epoch": f"eval_s{after_epoch}",
                "after_epoch": after_epoch,
                "mode": eval_type,
                "success": success_rate,
                "steps": 1.0,
            }
        )

        # Save per-sample evaluation trajectories as JSONL
        eval_dir = self.ck_dir / "eval_trajectories"
        eval_dir.mkdir(parents=True, exist_ok=True)
        eval_path = eval_dir / f"eval_epoch_{after_epoch}.jsonl"
        with open(eval_path, "w", encoding="utf-8") as f:
            for t in eval_trajs:
                record = {
                    "sample_index": t.get("sample_index"),
                    "difficulty": t.get("difficulty"),
                    "platform": t.get("platform"),
                    "success": t.get("success"),
                    "num_passed": t.get("num_passed"),
                    "num_total": t.get("num_total"),
                    "eval_error": t.get("eval_error"),
                    "question_title": t.get("question_title"),
                    "predicted_code": t.get("predicted_code"),
                    "n_retrieved_success": len(
                        t.get("retrieved_mems", {}).get("successed", [])
                    ),
                    "n_retrieved_failed": len(
                        t.get("retrieved_mems", {}).get("failed", [])
                    ),
                    "retrieved_mem_ids": [
                        m.get("memory_id", "")
                        for mems in t.get("retrieved_mems", {}).values()
                        for m in mems
                    ],
                }
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        logger.info(
            f"Saved {len(eval_trajs)} eval trajectories to {eval_path}"
        )
        self._log_token_usage(after_epoch)

    # ------------------------------------------------------ cumulative tracking

    def _update_cum_success(
        self, trajectories: List[Dict[str, Any]]
    ) -> None:
        for traj in trajectories:
            key = traj.get("sample_index")
            if key is not None and traj.get("success"):
                self._cum_success_ids.add(str(key))

    def _current_cum_acc(self) -> float:
        if self._cum_total <= 0:
            return 0.0
        return len(self._cum_success_ids) / self._cum_total

    # --------------------------------------------------- checkpoint persistence

    def _save_runner_metrics(self, snapshot_dir: str) -> None:
        payload = {"cum_success_ids": sorted(self._cum_success_ids)}
        path = os.path.join(snapshot_dir, "runner_metrics.json")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            json.dump(payload, f)
        logger.info(
            f"Saved runner metrics: {len(self._cum_success_ids)} cum_success_ids"
        )

    def _load_runner_metrics(self, snapshot_dir: str) -> None:
        path = os.path.join(snapshot_dir, "runner_metrics.json")
        if not os.path.isfile(path):
            logger.warning(f"No runner_metrics.json at {snapshot_dir}")
            return
        with open(path) as f:
            payload = json.load(f)
        self._cum_success_ids = set(payload.get("cum_success_ids", []))
        logger.info(
            f"Restored {len(self._cum_success_ids)} cum_success_ids "
            "from checkpoint"
        )

    # ------------------------------------------------------- memid_pair helper

    @staticmethod
    def _add_to_memid_pair_fifo(
        memid_pair: OrderedDict,
        key: str,
        values: List[str],
        max_capacity: int = 10000,
    ) -> OrderedDict:
        if key not in memid_pair:
            if len(memid_pair) >= max_capacity:
                oldest = next(iter(memid_pair))
                memid_pair.pop(oldest)
            memid_pair[key] = []
        memid_pair[key].extend(values)
        memid_pair.move_to_end(key)
        return memid_pair

    # ----------------------------------------------------------- token logging

    def _log_token_usage(
        self, epoch_num: int, mini_batch: Optional[int] = None
    ) -> None:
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
            logger.info(
                f"LLM Total Tokens:      {llm_usage.get('total_tokens', 0)}"
            )
            logger.info(
                f"Embedding Total Tokens: {emb_usage.get('total_tokens', 0)}"
            )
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
        except Exception as e:
            logger.warning(f"Failed to log token usage: {e}")

    # ----------------------------------------------------------- final report

    def _analyze_and_report_results(self) -> None:
        if not self.results_log:
            logger.warning("No results logged.")
            return
        logger.info(
            "\n"
            + "#" * 20
            + " FULL EXPERIMENT FINISHED - FINAL RESULTS "
            + "#" * 20
        )

        import pandas as pd

        results_df = pd.DataFrame(self.results_log)
        if "mode" not in results_df.columns:
            results_df["mode"] = "train"

        train_modes = {"build", "update", "train", "test"}
        train_df = results_df[results_df["mode"].isin(train_modes)]
        if not train_df.empty:
            logger.info("\n--- Training Performance ---")
            logger.info(f"Total Trajectories: {len(train_df)}")
            logger.info(
                f"Overall Success Rate: {train_df['success'].mean():.2%}"
            )
            epoch_perf = train_df.groupby("epoch").agg(
                success_rate=("success", "mean"),
            ).reset_index()
            logger.info("\n>>> Performance by Epoch <<<")
            print(
                epoch_perf.to_string(
                    index=False,
                    formatters={"success_rate": "{:.2%}".format},
                )
            )

        eval_df = results_df[~results_df["mode"].isin(train_modes)]
        if not eval_df.empty:
            logger.info("\n--- Evaluation Performance ---")
            eval_summary = eval_df.pivot_table(
                index="after_epoch", columns="mode", values="success"
            )
            with pd.option_context("display.float_format", "{:.2%}".format):
                print(eval_summary)

        csv_path = (
            self.root
            / "logs"
            / f"lcb_results_{self.exp_name}_{time.strftime('%Y%m%d-%H%M%S')}.csv"
        )
        csv_path.parent.mkdir(exist_ok=True)
        results_df.to_csv(csv_path, index=False)
        logger.info(f"\nResults saved to: {csv_path}")

    # ================================================================= run()

    def run(self, num_episodes: int = 0) -> None:
        """Main entry point - full RL training loop."""
        logger.info("Starting LiveCodeBench experiment...")
        logger.info(
            f"Train: {len(self.train_indices)}, "
            f"Valid: {len(self._valid_lookup)}"
        )
        logger.info(
            f"Epochs: {self.num_epochs}, Batch: {self.batch_size}"
        )
        logger.info(f"Algorithm: {self.algorithm}")

        # Initial validation
        if (
            self.start_epoch == 0
            and self.val_before_train
            and self._valid_lookup
        ):
            logger.info("\n" + "=" * 50)
            logger.info("Running initial validation before training...")
            logger.info("=" * 50)
            self._evaluate(self._valid_lookup, "Validation", 0)
        elif self.start_epoch > 0:
            logger.info(
                f"Skipping initial validation "
                f"(resuming from epoch {self.start_epoch})"
            )

        # Memory reference DAG
        memid_pair: OrderedDict = OrderedDict()
        self.memory_service.set_memid_pair(memid_pair)

        # Restore cumulative state on resume
        if self.start_epoch > 0:
            metrics_dir = (
                self._resume_checkpoint_path
                if self._resume_checkpoint_path
                else os.path.join(
                    str(self.ck_dir), "snapshot", str(self.start_epoch)
                )
            )
            if os.path.isdir(metrics_dir):
                self._load_runner_metrics(metrics_dir)

        # ========================= EPOCH LOOP =========================
        for epoch_idx in range(self.start_epoch, len(self.epoch_splits)):
            epoch_num = epoch_idx + 1
            epoch_keys = self.epoch_splits[epoch_idx]
            self.memory_service.set_epoch_info(epoch_idx, self.num_epochs)

            logger.info(
                "\n"
                + "#" * 20
                + f" STARTING EPOCH {epoch_num}/{self.num_epochs}"
                + "#" * 20
            )
            logger.info(f"Samples in epoch: {len(epoch_keys)}")

            num_mb = int(np.ceil(len(epoch_keys) / self.batch_size))
            epoch_mini_batches = [
                epoch_keys[i * self.batch_size : (i + 1) * self.batch_size]
                for i in range(num_mb)
            ]
            logger.info(
                f"Split into {len(epoch_mini_batches)} mini-batches "
                f"of size <= {self.batch_size}"
            )

            epoch_trajectories: List[Dict[str, Any]] = []
            epoch_td_error_sq = 0.0
            epoch_td_error_count = 0
            deferred_successes: list = []
            deferred_retrieved_ids: list = []
            epoch_memq_edges: list = []

            # Track pass rate (fraction of test cases passed)
            epoch_total_passed = 0
            epoch_total_tests = 0

            # ===================== MINI-BATCH LOOP =====================
            for mb_idx, mb_keys in enumerate(
                tqdm(epoch_mini_batches, desc=f"Epoch {epoch_num}")
            ):
                logger.info(
                    f"Processing mini-batch {mb_idx + 1}/"
                    f"{len(epoch_mini_batches)} in epoch {epoch_num}..."
                )

                collected_trajs = self._sample_from_indices(
                    mb_keys, phase="train"
                )
                if not collected_trajs:
                    logger.warning(
                        f"No trajectories for mini-batch {mb_idx + 1}"
                    )
                    continue
                logger.info(
                    f"Mini-batch {mb_idx + 1} collected "
                    f"{len(collected_trajs)} trajectories."
                )
                epoch_trajectories.extend(collected_trajs)

                # Track pass rate
                for t in collected_trajs:
                    epoch_total_passed += t.get("num_passed", 0)
                    epoch_total_tests += t.get("num_total", 0)

                # Extract fields
                task_descriptions = [
                    t["task_description"] for t in collected_trajs
                ]
                trajectories = [t["trajectory"] for t in collected_trajs]
                successes = [t["success"] for t in collected_trajs]
                retrieved_ids_list = [
                    [
                        mem["memory_id"]
                        for mem_list in t["retrieved_mems"].values()
                        for mem in mem_list
                        if "memory_id" in mem
                    ]
                    for t in collected_trajs
                ]
                retrieved_queries = [
                    t["retrieved_queries"] for t in collected_trajs
                ]

                # [MemRL] Q-value update
                if self.algorithm.lower() in ("memrl", "memq"):
                    if self.memrl_update_mode == "batch":
                        updated = self.memory_service.update_values(
                            successes, retrieved_ids_list
                        )
                        logger.info(
                            f"[RL] Updated Q-values for mini-batch "
                            f"{mb_idx + 1}: {len(updated)} memories"
                        )
                        self.memory_service._update_q_max()
                    elif self.memrl_update_mode == "epoch":
                        deferred_successes.extend(successes)
                        deferred_retrieved_ids.extend(retrieved_ids_list)

                # [MemQ] Eligibility traces + edge collection
                if self.algorithm.lower() == "memq":
                    self.memory_service.decay_traces()
                    self.memory_service.record_retrieval_traces(
                        retrieved_ids_list
                    )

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
                        epoch_memq_edges.append(
                            {
                                "reward": reward,
                                "retrieved_ids": r_ids,
                                "new_mem_id": None,
                            }
                        )
                    logger.info(
                        f"[MemQ] Collected {len(collected_trajs)} edges "
                        f"(mini-batch {mb_idx + 1}), "
                        f"traces={len(self.memory_service._eligibility_traces)}"
                    )

                # [Mem2Skill] co-retrieval tracking
                m2s_cfg = getattr(
                    self.memory_service, "_mem2skill_config", None
                )
                if m2s_cfg is not None and getattr(m2s_cfg, "enabled", False):
                    self.memory_service.track_co_retrieval(
                        retrieved_ids_list, successes
                    )
                    selected_skill_ids_list = [
                        [s["skill_id"] for s in t.get("selected_skills", [])]
                        for t in collected_trajs
                    ]
                    self.memory_service.track_skill_retrievals(
                        selected_skill_ids_list, successes
                    )

                # Metadata
                metadatas_update: List[Dict[str, Any]] = []
                for traj in collected_trajs:
                    metadatas_update.append(
                        {
                            "source_benchmark": "livecodebench",
                            "phase": "train",
                            "epoch": int(epoch_num),
                            "sample_index": traj["sample_index"],
                            "task_id": traj["sample_index"],
                            "difficulty": traj.get("difficulty", ""),
                            "platform": traj.get("platform", ""),
                            "question_title": traj.get("question_title", ""),
                            "success": traj["success"],
                            "num_passed": traj.get("num_passed", 0),
                            "num_total": traj.get("num_total", 0),
                            "q_value": (
                                float(self.rl_config.q_init_pos)
                                if traj["success"]
                                else float(self.rl_config.q_init_neg)
                            ),
                            "q_visits": 0,
                            "q_updated_at": datetime.now().isoformat(),
                            "last_used_at": datetime.now().isoformat(),
                            "reward_ma": 0.0,
                        }
                    )

                # Add memories
                result_vis = self.memory_service.add_memories(
                    task_descriptions=task_descriptions,
                    trajectories=trajectories,
                    successes=successes,
                    retrieved_memory_queries=retrieved_queries,
                    retrieved_memory_ids_list=retrieved_ids_list,
                    metadatas=metadatas_update,
                )

                # Track memory references (memid_pair for structural trace)
                for i, (_, mem_id) in enumerate(result_vis):
                    if mem_id and retrieved_ids_list[i]:
                        self._add_to_memid_pair_fifo(
                            memid_pair,
                            key=mem_id,
                            values=retrieved_ids_list[i],
                        )

                # Backfill new_mem_id
                if (
                    self.algorithm.lower() == "memq"
                    and epoch_memq_edges
                ):
                    offset = len(epoch_memq_edges) - len(result_vis)
                    for i, (_, mem_id) in enumerate(result_vis):
                        if mem_id and 0 <= offset + i < len(epoch_memq_edges):
                            epoch_memq_edges[offset + i]["new_mem_id"] = (
                                mem_id
                            )

                # [MemQ batch] flush per mini-batch
                if (
                    self.algorithm.lower() == "memq"
                    and self.memq_update_mode == "batch"
                ):
                    if epoch_memq_edges:
                        td_sq, td_cnt = (
                            self.memory_service.compute_bellman_td_and_accumulate(
                                epoch_memq_edges, memid_pair
                            )
                        )
                        epoch_td_error_sq += td_sq
                        epoch_td_error_count += td_cnt
                        epoch_memq_edges.clear()
                    memq_results = self.memory_service.flush_memq_updates()
                    logger.info(
                        f"[MemQ] Batch flush: {len(memq_results)} "
                        f"Q-value updates (mini-batch {mb_idx + 1})"
                    )
                    self.memory_service._update_q_max()
                    self.memory_service.reset_traces(keep_eligibility=True)

                logger.info(
                    f"Mini-batch {mb_idx + 1} memory update complete."
                )
                self._log_token_usage(epoch_num, mini_batch=mb_idx + 1)

            # =================== EPOCH POST-PROCESSING ===================

            logger.info(
                f"Epoch {epoch_num} complete. "
                f"{len(epoch_trajectories)} trajectories."
            )

            if epoch_trajectories:
                epoch_success = sum(
                    1 for t in epoch_trajectories if t["success"]
                )
                epoch_success_rate = epoch_success / len(epoch_trajectories)
                logger.info(
                    f"Epoch {epoch_num} Training: "
                    f"Success Rate={epoch_success_rate:.2%}"
                )
                self.writer.add_scalar(
                    "Train/Epoch_Success_Rate",
                    epoch_success_rate,
                    epoch_num,
                )
                self.writer.add_scalar(
                    "Train/alpha",
                    self.memory_service.get_alpha(),
                    epoch_num,
                )

                # Test pass rate
                if epoch_total_tests > 0:
                    pass_rate = epoch_total_passed / epoch_total_tests
                    self.writer.add_scalar(
                        "Train/Pass_Rate", pass_rate, epoch_num
                    )

                for traj in epoch_trajectories:
                    self.results_log.append(
                        {
                            "epoch": epoch_num,
                            "mode": self.mode,
                            "success": traj["success"],
                            "steps": traj["steps"],
                        }
                    )

                self._update_cum_success(epoch_trajectories)
                cum_acc = self._current_cum_acc()
                logger.info(
                    f"Epoch {epoch_num} "
                    f"Cumulative Success Rate: {cum_acc:.2%}"
                )
                self.writer.add_scalar(
                    "Train/Cumulative_Success_Rate", cum_acc, epoch_num
                )

            # [MemRL epoch] deferred Q-value update
            if (
                self.algorithm.lower() in ("memrl", "memq")
                and self.memrl_update_mode == "epoch"
                and deferred_successes
            ):
                updated_q_list = self.memory_service.update_values(
                    deferred_successes, deferred_retrieved_ids
                )
                logger.info(
                    f"[RL] Epoch-end Q-value update: "
                    f"{len(updated_q_list)} memories "
                    f"({len(deferred_successes)} tasks deferred)"
                )
                self.memory_service._update_q_max()

            # [MemQ epoch] backward-pass Bellman TD + flush
            if (
                self.algorithm.lower() == "memq"
                and self.memq_update_mode == "epoch"
            ):
                if epoch_memq_edges:
                    td_sq, td_cnt = (
                        self.memory_service.compute_bellman_td_and_accumulate(
                            epoch_memq_edges, memid_pair
                        )
                    )
                    epoch_td_error_sq += td_sq
                    epoch_td_error_count += td_cnt

                memq_results = self.memory_service.flush_memq_updates()
                logger.info(
                    f"[MemQ] Flushed {len(memq_results)} Q-value updates "
                    f"for epoch {epoch_num}"
                )
                self.memory_service.reset_traces(keep_eligibility=True)
                self.memory_service._update_q_max()

            # Log TD error
            if epoch_td_error_count > 0:
                self.writer.add_scalar(
                    "Train/TD_Error",
                    epoch_td_error_sq / epoch_td_error_count,
                    epoch_num,
                )

            # [Mem2Skill] consolidation
            m2s_cfg = getattr(
                self.memory_service, "_mem2skill_config", None
            )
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

            snapshot_dir = os.path.join(
                str(self.ck_dir), "snapshot", str(epoch_num)
            )
            self._save_runner_metrics(snapshot_dir)

            self._log_token_usage(epoch_num)

            # Periodic validation
            if (
                self.mode != "test"
                and self.valid_interval > 0
                and epoch_num % self.valid_interval == 0
            ):
                if self._valid_lookup:
                    self._evaluate(
                        self._valid_lookup, "Validation", epoch_num
                    )

        # ========================= DONE =========================
        self._analyze_and_report_results()
        self.writer.close()
        logger.info("LiveCodeBench experiment complete.")
