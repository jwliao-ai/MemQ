# memp/run/llb_rl_runner.py
import logging
import os
import sys
import yaml
import time
import json
import random
import re
import hashlib
from pathlib import Path
from typing import Dict, List, Any, Optional, Sequence, Set, Tuple
from datetime import datetime
from collections import defaultdict, OrderedDict
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

import numpy as np
import pandas as pd
import psutil

try:
    from torch.utils.tensorboard import SummaryWriter
except Exception:  # pragma: no cover - optional dependency
    SummaryWriter = None  # type: ignore[assignment]

import contextlib

from .base_runner import BaseRunner
from memq.service.memory_service import MemoryService
from memq.service.value_driven import RLConfig
from memq.providers.llm import OpenAILLM
from memq.providers.embedding import OpenAIEmbedder
from memq.utils.task_id import extract_task_id
from memq.vpi import VPIController

from memq.lifelongbench_eval.prompts import (
    DEFAULT_SYSTEM_PROMPT as LLB_DEFAULT_SYSTEM_PROMPT,
    build_llb_prompt_with_memory,
    build_llb_system_prompt,
)
from memq.lifelongbench_eval.memory_context import format_llb_memory_context

# --- Setup LLB Path ---
# 动态查找项目根目录和 LLB 路径
_current_file = Path(__file__).resolve()
_project_root = _current_file.parent.parent.parent  # memp/run/llb_rl_runner.py -> memp/
LLB_ROOT = _project_root / "3rdparty" / "LifelongAgentBench"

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

# 导入 LLB 组件
from src.agents.instance.language_model_agent import LanguageModelAgent  # type: ignore
from src.typings import (  # type: ignore
    Session,
    SampleStatus,
    SessionMetricCalculationPartial,
    TaskName,
    SessionEvaluationOutcome,
)
from src.tasks.task import Task as LLBTask  # type: ignore

MAX_RETRIES = 4
RETRY_DELAY = 2

logger = logging.getLogger(__name__)

DEFAULT_SYSTEM_PROMPT = LLB_DEFAULT_SYSTEM_PROMPT


class LLBRunner(BaseRunner):
    """
    Runner for LifelongAgentBench tasks (DB, OS, KG).
    Handles memory-driven agent evaluation and training.
    """

    def __init__(
        self,
        root: Path,
        memory_service: MemoryService,
        llm_provider: OpenAILLM,
        embedding_provider: OpenAIEmbedder,
        exp_name: str,
        task: str,
        split_file: str,
        num_epochs: int,
        batch_size: int,
        max_steps: int,
        rl_config: Optional[RLConfig],
        retrieve_k: int = 1,
        mode: str = "train",
        bon: int = 0,
        random_seed: int = 42,
        valid_interval: int = 2,
        train_set_ratio: float = 1.0,
        start_epoch: int = 0,
        algorithm: str = "memq",
        memrl_update_mode: str = "batch",
        memq_update_mode: str = "epoch",
        val_before_train: bool = True,
        system_prompt: str = "",
        os_timeout: int = 20,
        sparql_url: Optional[str] = None,
        ontology_dir: Optional[str] = None,
        kg_offline_fallback: bool = False,
        limit: Optional[int] = None,
        valid_file: Optional[str] = None,
        mem2skill_config: Optional[Any] = None,
        tb_log_dir: Optional[str] = None,
        tb_overwrite: bool = True,
        resume_checkpoint_dir: Optional[str] = None,
        vpi_config: Optional[Any] = None,
        vpi_resume_path: Optional[str] = None,
        strict_trajectory_count: bool = False,
        trajectory_retry_attempts: int = 0,
        trajectory_retry_backoff_seconds: float = 3.0,
    ):
        self.root = root
        self.memory_service = memory_service
        self.llm_provider = llm_provider
        self.embedding_provider = embedding_provider
        self.exp_name = exp_name
        self.task = task
        self.split_file = split_file
        self.random_seed = random_seed
        self.num_epochs = num_epochs
        self.batch_size = batch_size
        self.max_steps = max_steps
        self.retrieve_k = retrieve_k
        self.mode = mode
        self.valid_interval = valid_interval
        self.train_set_ratio = train_set_ratio
        self.start_epoch = start_epoch
        self.resume_checkpoint_dir = resume_checkpoint_dir
        self.bon = bon
        self.algorithm = algorithm
        self.memrl_update_mode = memrl_update_mode.lower().strip()
        self.memq_update_mode = memq_update_mode.lower().strip()
        self.val_before_train = val_before_train
        self._base_system_prompt = (system_prompt or DEFAULT_SYSTEM_PROMPT).strip()
        self.system_prompt = build_llb_system_prompt(
            task=self.task,
            base_prompt=self._base_system_prompt,
        )
        self.os_timeout = os_timeout
        self.sparql_url = sparql_url
        self.ontology_dir = ontology_dir
        self.kg_offline_fallback = kg_offline_fallback
        self.limit = limit
        self.vpi_config = vpi_config
        self.vpi_resume_path = vpi_resume_path
        self.strict_trajectory_count = bool(strict_trajectory_count)
        self.trajectory_retry_attempts = max(0, int(trajectory_retry_attempts))
        self.trajectory_retry_backoff_seconds = max(
            0.0, float(trajectory_retry_backoff_seconds)
        )
        self.vpi_controller: Optional[VPIController] = None
        self.results_log = []
        self.valid_file = valid_file
        self._cum_success_ids: Set[str] = set()
        self._cum_total: int = 0  # set after dataset load in _split_dataset()
        self._prior_session_partials: List[SessionMetricCalculationPartial] = []

        self.rl_config: Optional[RLConfig] = rl_config

        # mem2skill: pass config to memory_service
        if mem2skill_config is not None:
            self.memory_service._mem2skill_config = mem2skill_config

        # Optional per-task JSONL tracing (activated via TRACE_JSONL_PATH).
        from memq.trace.llb_jsonl import LLBJsonlTracer
        from memq.trace.tracing_llm import TracingLLMProvider

        self._trace = LLBJsonlTracer.from_env()

        # Create LLM adapter for LLB LanguageModelAgent (optionally wrapped for tracing)
        from memq.lifelongbench_eval.lm_adapter import MempOpenAIAdapter

        provider_for_adapter = self.llm_provider
        if self._trace is not None:
            provider_for_adapter = TracingLLMProvider(
                self.llm_provider, tracer=self._trace
            )
        self.adapter = MempOpenAIAdapter(
            provider_for_adapter,
            disable_thinking=bool(
                self.algorithm.lower() == "vpi"
                and self.vpi_config is not None
                and getattr(self.vpi_config, "disable_actor_thinking", False)
            ),
        )

        # --- [TENSORBOARD] Initialize SummaryWriter ---
        from .tb_utils import init_tb_writer

        _default_tb = (
            self.root / "logs" / "tensorboard"
            / f"exp_{self.exp_name}_{time.strftime('%Y%m%d-%H%M%S')}"
        )
        self.writer, _tb_dir = init_tb_writer(
            default_dir=_default_tb,
            tb_log_dir=tb_log_dir,
            tb_overwrite=tb_overwrite,
        )
        self.ck_dir = (
            self.root
            / "results"
            / "llb"
            / f"exp_{self.exp_name}_{time.strftime('%Y%m%d-%H%M%S')}"
        )
        self.ck_dir.mkdir(parents=True, exist_ok=True)
        self._compat_episode_count = 0
        self._compat_transition_count = 0
        self._compat_correct_history: List[bool] = []
        self._compat_reward_history: List[float] = []
        self._compat_retrieval_counts: List[int] = []
        self._compat_memory_written: List[bool] = []
        self._compat_episodes_path = self.ck_dir / "episodes.jsonl"
        self._compat_metrics_path = self.ck_dir / "metrics.jsonl"

        # Build LLB task and load datasets
        self._build_llb_task()
        self._preflight_task_runtime()
        self._load_eval_datasets()
        if self.algorithm.lower() == "vpi":
            if self.vpi_config is None or not bool(
                getattr(self.vpi_config, "enabled", False)
            ):
                raise ValueError("algorithm=vpi requires vpi.enabled=true")
            self.memory_service.enable_value_driven = True
            routing_task_ids = sorted(self.dataset, key=lambda value: str(value))
            routing_queries = [
                self._task_description_from_entry(self.dataset[key])
                for key in routing_task_ids
            ]
            self.vpi_controller = VPIController(
                memory_service=self.memory_service,
                llm_provider=self.llm_provider,
                embedding_provider=self.embedding_provider,
                routing_queries=routing_queries,
                config=self.vpi_config,
                state_dir=self.ck_dir / "vpi",
                seed=self.random_seed,
                resume_path=self.vpi_resume_path,
                source_benchmark=f"llb_{self.task}",
                routing_task_ids=routing_task_ids,
            )
            logger.info(
                "VPI initialized for LLB with %d fixed regions over %d tasks",
                len(self.vpi_controller.critics),
                len(routing_queries),
            )

    def _write_compatibility_traces(
        self,
        trajectories: Sequence[Dict[str, Any]],
        result_vis: Sequence[Tuple[str, Optional[str]]],
        *,
        epoch: int,
        mini_batch: int,
        vpi_stats: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Emit the original trainer's episodes.jsonl and metrics.jsonl schema."""
        records: List[Dict[str, Any]] = []
        for index, trajectory in enumerate(trajectories):
            self._compat_episode_count += 1
            episode = self._compat_episode_count
            success = bool(trajectory.get("success"))
            reward = 1.0 if success else 0.0
            retrieved_ids = [
                str(memory.get("memory_id"))
                for memory_list in trajectory.get("retrieved_mems", {}).values()
                for memory in memory_list
                if memory.get("memory_id")
            ]
            memory_id = result_vis[index][1] if index < len(result_vis) else None
            steps = list(trajectory.get("vpi_steps") or [])
            if not steps:
                steps = [{
                    "state_text": trajectory.get("task_description", ""),
                    "action_text": trajectory.get("trajectory", ""),
                    "observation_text": "",
                }]
            values = list(trajectory.get("vpi_step_values") or [])
            returns = list(trajectory.get("vpi_step_returns") or [])
            advantages = list(trajectory.get("vpi_step_advantages") or [])
            for step_index, step in enumerate(steps):
                self._compat_transition_count += 1
                final_step = step_index == len(steps) - 1
                records.append({
                    "phase": "train",
                    "epoch": int(epoch),
                    "mini_batch": int(mini_batch),
                    "episode": episode,
                    "episode_id": f"train-{epoch}-{trajectory.get('sample_index')}",
                    "step": step_index,
                    "timestamp": datetime.now().isoformat(),
                    "method_mode": self.algorithm.lower(),
                    "credit_mode": (
                        "mc_terminal_discounted"
                        if self.algorithm.lower() == "vpi"
                        else "terminal"
                    ),
                    "env_type": f"llb_{self.task}",
                    "sample_id": trajectory.get("sample_index"),
                    "task_description": trajectory.get("task_description", ""),
                    "observation": step.get("state_text", ""),
                    "raw_action": step.get("action_text", ""),
                    "action": step.get("action_text", ""),
                    "next_action": (
                        steps[step_index + 1].get("action_text", "")
                        if not final_step else None
                    ),
                    "environment_feedback": step.get("observation_text", ""),
                    "reward": reward if final_step else 0.0,
                    "episode_return": reward,
                    "episode_success": success,
                    "done": final_step,
                    "correct": success,
                    "memory_written": bool(memory_id) if final_step else False,
                    "memory_id": memory_id if final_step else None,
                    "with_memory": bool(retrieved_ids),
                    "retrieved_memory_ids": retrieved_ids,
                    "retrieved_memories": sum(
                        (list(items) for items in trajectory.get("retrieved_mems", {}).values()),
                        [],
                    ),
                    "critic_value": values[step_index] if step_index < len(values) else None,
                    "mc_return": returns[step_index] if step_index < len(returns) else reward,
                    "vpi_advantage": (
                        advantages[step_index] if step_index < len(advantages) else None
                    ),
                    "vpi_region_id": trajectory.get("vpi_region_id"),
                    "vpi_critic_version": trajectory.get("vpi_critic_version"),
                    "td_target_type": "mc_terminal",
                    "bootstrap_used": False,
                    "has_image": False,
                    "truncated": False,
                })

            self._compat_correct_history.append(success)
            self._compat_reward_history.append(reward)
            self._compat_retrieval_counts.append(len(retrieved_ids))
            self._compat_memory_written.append(bool(memory_id))

        with self._compat_episodes_path.open("a", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")

        recent = self._compat_correct_history[-10:]
        critic_updates = (
            self.vpi_controller.update_count if self.vpi_controller is not None else 0
        )
        metrics = {
            "episode": self._compat_episode_count,
            "epoch": int(epoch),
            "mini_batch": int(mini_batch),
            "timestamp": datetime.now().isoformat(),
            "method_mode": self.algorithm.lower(),
            "credit_mode": (
                "mc_terminal_discounted"
                if self.algorithm.lower() == "vpi"
                else "terminal"
            ),
            "avg_reward": float(np.mean(self._compat_reward_history)),
            "accuracy": float(np.mean(self._compat_correct_history)),
            "recent_accuracy": float(np.mean(recent)) if recent else 0.0,
            "total_trajectories": self._compat_episode_count,
            "total_transitions": self._compat_transition_count,
            "critic_updates": critic_updates,
            "avg_retrieved_memories": float(np.mean(self._compat_retrieval_counts)),
            "retrieval_coverage": float(np.mean([
                count > 0 for count in self._compat_retrieval_counts
            ])),
            "memory_write_rate": float(np.mean(self._compat_memory_written)),
            "cumulative_unique_success": self._current_cum_acc(),
        }
        if vpi_stats is not None:
            metrics.update({
                "critic_update_rounds": int(
                    vpi_stats.get("critic_update_rounds", critic_updates)
                ),
                "critic_update_events": int(
                    vpi_stats.get("critic_update_events", critic_updates)
                ),
                "critic_updates_this_batch": int(
                    vpi_stats.get("critic_updates_this_batch", 0)
                ),
                "critic_update_round_this_batch": int(
                    vpi_stats.get("critic_update_round_this_batch", 0)
                ),
                "critic_update_events_by_region": vpi_stats.get(
                    "critic_update_events_by_region", {}
                ),
                "critic_update_events_by_mechanism": vpi_stats.get(
                    "critic_update_events_by_mechanism", {}
                ),
            })
        with self._compat_metrics_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(metrics, ensure_ascii=False) + "\n")

    def _preflight_task_runtime(self) -> None:
        """Fail before embedding/router setup when LLB isolation is unavailable."""
        if self.task not in ("os", "os_interaction", "db", "db_bench"):
            return
        if os.environ.get("LLB_SKIP_RUNTIME_PREFLIGHT") == "1":
            return
        try:
            import docker

            client = docker.from_env(timeout=10)
            client.ping()
        except Exception as exc:
            raise RuntimeError(
                "LLB OS/DB requires an accessible Docker daemon for per-task "
                "isolation. Mount /var/run/docker.sock or set DOCKER_HOST to a "
                "reachable daemon; refusing to run benchmark commands directly "
                "inside the Qizhi container."
            ) from exc

    def _log_token_usage(self, epoch_num: int, mini_batch: Optional[int] = None):
        """Log current token usage for LLM and Embedding providers."""
        try:
            # Token usage logging is best-effort. Not all provider implementations
            # expose get_token_usage() (e.g., some OpenAI-compatible clients).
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
            logger.info(
                f"LLM Completion Tokens: {llm_usage.get('completion_tokens', 0)}"
            )
            logger.info(f"LLM Total Tokens:      {llm_usage.get('total_tokens', 0)}")
            logger.info(f"Embedding Total Tokens: {emb_usage.get('total_tokens', 0)}")
            logger.info(
                f"GRAND TOTAL:           {llm_usage.get('total_tokens', 0) + emb_usage.get('total_tokens', 0)}"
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

    def _check_memory_usage(self, context: str = ""):
        """Monitor memory usage to detect memory leaks."""
        try:
            process = psutil.Process(os.getpid())
            mem_info = process.memory_info()
            mem_mb = mem_info.rss / 1024 / 1024
            logger.info(f"[Memory Monitor] {context}: {mem_mb:.2f} MB")
        except Exception as e:
            logger.warning(f"Failed to check memory usage: {e}")

    def _build_llb_task(self):
        """Build LLB task object and load dataset."""
        from memq.lifelongbench_eval.task_wrappers import (
            build_task,
            ensure_standard_prompts,
        )

        # Ensure standard prompts are generated
        ensure_standard_prompts()

        # Build task object
        self.task_obj, self.task_name = build_task(
            task=self.task,
            data_file_path=self.split_file,
            max_round=self.max_steps,
            os_timeout=self.os_timeout,
            kg_sparql_url=self.sparql_url,
            kg_ontology_dir=self.ontology_dir,
            kg_offline_fallback=self.kg_offline_fallback,
        )

        # Load dataset
        with open(self.split_file, "r", encoding="utf-8") as f:
            self.dataset = json.load(f)

        logger.info(f"Loaded {len(self.dataset)} samples from {self.split_file}")

        # Split dataset into epochs
        self._split_dataset()

    def _split_dataset(self):
        """Split dataset into epochs based on num_epochs and train_set_ratio."""
        # Get all sample keys
        all_keys = sorted(list(self.dataset.keys()), key=lambda x: str(x))

        # Apply train_set_ratio
        if self.train_set_ratio < 1.0:
            num_total = len(all_keys)
            num_to_sample = int(num_total * self.train_set_ratio)
            logger.info(
                f"Sampling {num_to_sample} from {num_total} total samples ({self.train_set_ratio:.2%})"
            )
            random.seed(self.random_seed)
            all_keys = random.sample(all_keys, k=num_to_sample)

        # Apply limit if specified
        if self.limit is not None:
            all_keys = all_keys[: self.limit]
            logger.info(f"Limited to {len(all_keys)} samples")

        # Split into epochs
        if self.num_epochs == 1:
            self.epoch_splits = [all_keys]
        else:
            # Copy all keys for each epoch instead of splitting
            self.epoch_splits = [list(all_keys) for _ in range(self.num_epochs)]

        self._cum_total = len(all_keys)

        logger.info(
            f"Split {len(all_keys)} samples into {len(self.epoch_splits)} epochs"
        )
        for i, epoch_keys in enumerate(self.epoch_splits):
            logger.info(f"  Epoch {i}: {len(epoch_keys)} samples")

    def _update_cum_success(self, trajectories: List[Dict[str, Any]]) -> None:
        """Mark tasks as cumulatively solved if they succeeded in this epoch."""
        for traj in trajectories:
            key = traj.get("sample_index")
            if key is not None and traj.get("success"):
                self._cum_success_ids.add(str(key))

    def _current_cum_acc(self) -> float:
        """Return fraction of unique tasks solved in any epoch so far."""
        if self._cum_total <= 0:
            return 0.0
        return len(self._cum_success_ids) / self._cum_total

    def _load_eval_datasets(self):
        """Load validation dataset."""
        self.valid_dataset = {}

        if self.valid_file and os.path.exists(self.valid_file):
            with open(self.valid_file, "r", encoding="utf-8") as f:
                self.valid_dataset = json.load(f)
            logger.info(
                f"Loaded {len(self.valid_dataset)} validation samples from {self.valid_file}"
            )
        else:
            logger.info("No validation dataset specified or file not found")

    def _create_llb_agent(
        self, memory_context: Optional[str] = None, skill_context: Optional[str] = None,
    ) -> LanguageModelAgent:
        """Create a LanguageModelAgent instance for LLB task execution.

        Args:
            memory_context: Optional memory context to prepend to system prompt
            skill_context: Optional skill context to prepend before memory context

        Returns:
            LanguageModelAgent instance configured with system prompt
        """
        full_prompt = self._build_llb_full_prompt(memory_context=memory_context, skill_context=skill_context)

        # Create and return agent
        return LanguageModelAgent(
            language_model=self.adapter, system_prompt=full_prompt
        )

    def _build_llb_full_prompt(self, *, memory_context: Optional[str], skill_context: Optional[str] = None) -> str:
        """Build the exact system prompt used by LanguageModelAgent."""
        # Prompt assembly ordering:
        # system prompt -> (optional) skill context -> (optional) memory context -> strict output constraints.
        if memory_context or skill_context:
            return build_llb_prompt_with_memory(
                task=self.task,
                base_prompt=self._base_system_prompt,
                memory_context=memory_context,
                skill_context=skill_context,
            )
        return self.system_prompt

    def _is_selfrag_sampling_algorithm(self) -> bool:
        """Return whether current algorithm enables Self-RAG-style sampling."""
        return self.algorithm.lower() in (
            "self_rag",
            "selfrag-memp",
            "self_rag",   # backward-compatible alias
            "self-rag",   # backward-compatible alias
        )

    def _log_self_rag_prompt_messages(
        self,
        sample_index: Optional[int],
        phase: str,
        messages: List[Dict[str, str]],
    ) -> None:
        """Log phase prompt messages for Self-RAG debugging."""
        if not self._is_selfrag_sampling_algorithm():
            return
        sid = (
            str(sample_index)
            if sample_index is not None
            else "unknown"
        )
        logger.info(
            f"[Self-RAG Prompt][sample={sid}][phase={phase}] BEGIN"
        )
        for idx, msg in enumerate(messages):
            role = str(msg.get("role", "unknown") or "unknown")
            content = str(msg.get("content", "") or "")
            logger.info(
                f"[Self-RAG Prompt][sample={sid}][phase={phase}] "
                f"[msg={idx}][role={role}]\n{content}"
            )
        logger.info(
            f"[Self-RAG Prompt][sample={sid}][phase={phase}] END"
        )

    def _log_self_rag_prompt_text(
        self,
        sample_index: Optional[int],
        phase: str,
        text: str,
    ) -> None:
        """Log single text prompt payload for Self-RAG debugging."""
        if not self._is_selfrag_sampling_algorithm():
            return
        sid = (
            str(sample_index)
            if sample_index is not None
            else "unknown"
        )
        logger.info(
            f"[Self-RAG Prompt][sample={sid}][phase={phase}] BEGIN\n"
            f"{str(text or '')}\n"
            f"[Self-RAG Prompt][sample={sid}][phase={phase}] END"
        )

    @staticmethod
    def _parse_json_object(raw: str) -> Dict[str, Any]:
        """Parse JSON object with regex fallback."""
        text = str(raw or "").strip()
        if not text:
            raise ValueError("Empty JSON text")
        try:
            parsed = json.loads(text)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            pass

        match = re.search(r"\{.*\}", text, re.DOTALL)
        if not match:
            raise ValueError(f"Cannot parse JSON object from: {text[:220]!r}")
        parsed = json.loads(match.group(0))
        if not isinstance(parsed, dict):
            raise ValueError("Parsed JSON is not an object")
        return parsed

    def _self_rag_retrieval_plan(
        self,
        task_description: str,
        sample_index: Optional[int] = None,
    ) -> Tuple[bool, str, int, float, str]:
        """Plan retrieval for Self-RAG style adaptive retrieval."""
        default_k = max(1, int(self.retrieve_k))
        threshold = (
            float(getattr(self.rl_config, "tau", 0.5))
            if self.rl_config is not None
            else 0.5
        )
        threshold = max(0.0, min(1.0, threshold))
        system_prompt = (
            "You are a retrieval controller. Decide whether external memory retrieval "
            "is needed before solving the task. Respond with JSON only."
        )
        user_prompt = (
            "Task description:\n"
            f"{task_description}\n\n"
            "Return a JSON object with keys:\n"
            '- "use_retrieval": boolean\n'
            '- "retrieval_score": number in [0,1]\n'
            '- "query": string (refined retrieval query; can equal task)\n'
            f'- "top_k": integer in [1, {default_k}]\n'
            '- "rationale": short string\n'
            "Do not include markdown or extra text."
        )
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        self._log_self_rag_prompt_messages(
            sample_index=sample_index,
            phase="retrieval_plan",
            messages=messages,
        )

        try:
            raw = self.llm_provider.generate(
                messages=messages, temperature=0.0, max_tokens=180
            ).strip()

            parsed = self._parse_json_object(raw)

            use_retrieval_raw = parsed.get("use_retrieval", True)
            if isinstance(use_retrieval_raw, str):
                use_retrieval = use_retrieval_raw.strip().lower() in (
                    "1",
                    "true",
                    "yes",
                )
            else:
                use_retrieval = bool(use_retrieval_raw)

            score_raw = parsed.get("retrieval_score", 0.5)
            try:
                retrieval_score = float(score_raw)
            except Exception:
                retrieval_score = 0.5
            retrieval_score = max(0.0, min(1.0, retrieval_score))
            use_retrieval = bool(use_retrieval) and retrieval_score >= threshold

            query = str(parsed.get("query", "") or "").strip() or task_description
            top_k_raw = parsed.get("top_k", default_k)
            try:
                top_k = int(top_k_raw)
            except Exception:
                top_k = default_k
            top_k = max(1, min(default_k, top_k))
            rationale = str(parsed.get("rationale", "") or "").strip()

            return use_retrieval, query, top_k, retrieval_score, rationale
        except Exception as e:
            logger.warning(f"[Self-RAG] Retrieval planning fallback: {e}")
            return True, task_description, default_k, 1.0, "fallback_default"

    def _self_rag_rerank_memories(
        self,
        task_description: str,
        retrieved_mems: List[Dict[str, Any]],
        top_k: int,
        sample_index: Optional[int] = None,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Rerank retrieved memories with Self-RAG-inspired critique scores.

        The scoring follows an API-friendly approximation:
            final = w_rel * relevance + w_sup * support + w_use * utility_norm
        where utility_norm = (utility - 1) / 4, utility in [1, 5].
        """
        if not retrieved_mems:
            return [], []

        candidates: List[Dict[str, Any]] = []
        for idx, mem in enumerate(retrieved_mems):
            mem_id = str(mem.get("memory_id", "") or f"idx_{idx}")
            metadata = mem.get("metadata")
            metadata_dict: Dict[str, Any] = {}
            try:
                if hasattr(metadata, "model_dump"):
                    metadata_dict = metadata.model_dump()
                elif isinstance(metadata, dict):
                    metadata_dict = dict(metadata)
            except Exception:
                metadata_dict = {}

            content = str(mem.get("content", "") or "").strip()
            if not content:
                content = str(metadata_dict.get("full_content", "") or "").strip()
            if not content:
                memory_item = mem.get("memory_item")
                if isinstance(memory_item, dict):
                    content = str(memory_item.get("memory", "") or "").strip()

            content = content[:1400] if len(content) > 1400 else content
            candidates.append(
                {
                    "memory_id": mem_id,
                    "content": content,
                }
            )

        # Self-RAG default scoring weights (short-form defaults in paper code).
        w_rel = 1.0
        w_sup = 1.0
        w_use = 0.5
        prompt_payload = json.dumps(candidates, ensure_ascii=False)
        system_prompt = (
            "You are a strict memory critic for retrieval-augmented agents. "
            "Return JSON only."
        )
        user_prompt = (
            "Task description:\n"
            f"{task_description}\n\n"
            "Candidate memories (JSON list):\n"
            f"{prompt_payload}\n\n"
            "For each candidate, score:\n"
            "- relevance: number in [0,1]\n"
            "- support: number in [0,1]\n"
            "- utility: number in [1,5]\n\n"
            "Return exactly this JSON object:\n"
            '{"scores":[{"memory_id":"...", "relevance":0.0, "support":0.0, "utility":3.0, "reason":"..."}]}'
        )
        rerank_messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        self._log_self_rag_prompt_messages(
            sample_index=sample_index,
            phase="rerank",
            messages=rerank_messages,
        )

        diagnostics: List[Dict[str, Any]] = []
        try:
            raw = self.llm_provider.generate(
                messages=rerank_messages,
                temperature=0.0,
                max_tokens=max(320, min(1600, 140 * len(candidates))),
            )
            parsed = self._parse_json_object(raw)
            rows = parsed.get("scores", [])
            if not isinstance(rows, list):
                rows = []

            score_by_mem_id: Dict[str, float] = {}
            diag_by_mem_id: Dict[str, Dict[str, Any]] = {}
            for row in rows:
                if not isinstance(row, dict):
                    continue
                mem_id = str(row.get("memory_id", "") or "").strip()
                if not mem_id:
                    continue
                try:
                    relevance_raw = float(row.get("relevance", 0.0) or 0.0)
                except Exception:
                    relevance_raw = 0.0
                relevance = max(0.0, min(1.0, relevance_raw))

                try:
                    support_raw = float(row.get("support", 0.0) or 0.0)
                except Exception:
                    support_raw = 0.0
                support = max(0.0, min(1.0, support_raw))

                try:
                    utility_raw = float(row.get("utility", 3.0) or 3.0)
                except Exception:
                    utility_raw = 3.0
                utility = max(1.0, min(5.0, utility_raw))
                utility_norm = (utility - 1.0) / 4.0
                final_score = w_rel * relevance + w_sup * support + w_use * utility_norm
                score_by_mem_id[mem_id] = final_score
                diag_by_mem_id[mem_id] = {
                    "memory_id": mem_id,
                    "relevance": relevance,
                    "support": support,
                    "utility": utility,
                    "utility_norm": utility_norm,
                    "final_score": final_score,
                    "reason": str(row.get("reason", "") or ""),
                }

            scored_with_fallback: List[Tuple[float, Dict[str, Any]]] = []
            for mem in retrieved_mems:
                mem_id = str(mem.get("memory_id", "") or "")
                fallback_score = float(mem.get("score", 0.0) or 0.0)
                final_score = score_by_mem_id.get(mem_id, fallback_score)
                scored_with_fallback.append((final_score, mem))
                diagnostics.append(
                    diag_by_mem_id.get(
                        mem_id,
                        {
                            "memory_id": mem_id,
                            "relevance": None,
                            "support": None,
                            "utility": None,
                            "utility_norm": None,
                            "final_score": final_score,
                            "reason": "fallback_to_retrieval_score",
                        },
                    )
                )

            scored_with_fallback.sort(key=lambda x: x[0], reverse=True)
            new_top_k = max(1, min(int(top_k), len(scored_with_fallback)))
            reranked = [mem for _, mem in scored_with_fallback[:new_top_k]]
            return reranked, diagnostics
        except Exception as e:
            logger.warning(f"[Self-RAG] Memory rerank fallback: {e}")
            fallback_top_k = max(1, min(int(top_k), len(retrieved_mems)))
            fallback = retrieved_mems[:fallback_top_k]
            fallback_diag = [
                {
                    "memory_id": str(m.get("memory_id", "") or ""),
                    "relevance": None,
                    "support": None,
                    "utility": None,
                    "utility_norm": None,
                    "final_score": float(m.get("score", 0.0) or 0.0),
                    "reason": "rerank_error_fallback",
                }
                for m in fallback
            ]
            return fallback, fallback_diag

    def _session_to_chat_messages(self, session: Session) -> List[Dict[str, str]]:
        """Best-effort extraction of full chat history as [{role, content}, ...]."""
        if session is None:
            return []

        ch = getattr(session, "chat_history", None)
        if ch is None and isinstance(session, dict):
            ch = session.get("chat_history")

        if not ch:
            return []

        # LLB ChatHistory type: has get_value_length/get_item_deep_copy.
        if hasattr(ch, "get_value_length") and hasattr(ch, "get_item_deep_copy"):
            msgs: List[Dict[str, str]] = []
            n = int(ch.get_value_length())
            for i in range(n):
                item = ch.get_item_deep_copy(i)
                role = getattr(item, "role", None)
                content = getattr(item, "content", "")
                role_s = str(role)
                # normalize common role strings for readability
                up = role_s.upper()
                if "USER" in up:
                    role_s = "user"
                elif "AGENT" in up or "ASSISTANT" in up:
                    role_s = "assistant"
                msgs.append({"role": role_s, "content": str(content or "")})
            return msgs

        # Fallback: list[dict] or list[object]
        msgs2: List[Dict[str, str]] = []
        if isinstance(ch, list):
            for m in ch:
                if isinstance(m, dict):
                    role = m.get("role") or m.get("speaker") or "unknown"
                    content = m.get("content") or m.get("text") or ""
                else:
                    role = getattr(m, "role", "unknown")
                    content = getattr(m, "content", str(m))
                msgs2.append({"role": str(role), "content": str(content or "")})
        return msgs2

    def _session_to_vpi_steps(
        self,
        session: Session,
        *,
        task_description: str,
        memory_context: str,
        retrieved_memory_ids: Sequence[str],
    ) -> List[Dict[str, Any]]:
        """Convert LLB chat history into pre-action states and action outcomes."""
        messages = self._session_to_chat_messages(session)
        steps: List[Dict[str, Any]] = []
        for index, message in enumerate(messages):
            if message.get("role") != "assistant":
                continue
            prior = messages[:index]
            state_parts = [f"Task:\n{task_description}"]
            if memory_context:
                state_parts.append(f"Retrieved memory:\n{memory_context}")
            if prior:
                history = "\n".join(
                    f"{item.get('role', 'unknown')}: {item.get('content', '')}"
                    for item in prior
                )
                state_parts.append(f"Interaction so far:\n{history}")
            observation = ""
            if index + 1 < len(messages) and messages[index + 1].get("role") == "user":
                observation = str(messages[index + 1].get("content") or "")
            steps.append({
                "state_text": "\n\n".join(state_parts),
                "action_text": str(message.get("content") or ""),
                "observation_text": observation,
                "retrieved_memory_ids": list(retrieved_memory_ids),
            })
        return steps

    def process_retrieve_mems(
        self, retrieved_mems: List[dict]
    ) -> Dict[str, List[dict]]:
        """Process retrieved memories into success/failed categories.

        Args:
            retrieved_mems: List of retrieved memory dictionaries

        Returns:
            Dictionary with 'successed' and/or 'failed' keys containing categorized memories
        """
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

    def _sample_from_indices_once(
        self,
        sample_indices: List[str],
        phase: str = "train",
        custom_dataset: Optional[Dict[str, Any]] = None,
        custom_data_file: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Sample trajectories for given sample indices.

        Args:
            sample_indices: List of sample keys to process
            phase: Phase name ('train', 'eval', etc.)
            custom_dataset: Optional custom dataset to use for evaluation
            custom_data_file: Optional custom data file path for building task_obj

        Returns:
            List of trajectory dictionaries with keys:
                - sample_index: str
                - task_description: str
                - retrieved_memories: List[dict]
                - retrieved_ids: List[str]
                - session: Session object
                - success: bool
                - steps: int (number of rounds)
        """
        completed_trajectories = []

        logger.info(f"Sampling {len(sample_indices)} trajectories in parallel...")

        # Process samples in parallel
        with ThreadPoolExecutor(max_workers=self.batch_size) as executor:
            future_to_idx = {}

            for i, idx in enumerate(sample_indices):
                future = executor.submit(
                    self._sample_single_trajectory,
                    idx,
                    phase,
                    custom_dataset,
                    custom_data_file,
                )
                future_to_idx[future] = idx

            # Collect results
            for future in tqdm(
                as_completed(future_to_idx),
                total=len(sample_indices),
                desc=f"Sampling {phase}",
            ):
                idx = future_to_idx[future]
                try:
                    traj = future.result()
                    if traj is not None:
                        completed_trajectories.append(traj)
                except Exception as e:
                    logger.error(
                        f"Error sampling trajectory for {idx}: {e}", exc_info=True
                    )

        logger.info(
            f"Completed {len(completed_trajectories)}/{len(sample_indices)} trajectories"
        )
        return completed_trajectories

    def _sample_from_indices(
        self,
        sample_indices: List[str],
        phase: str = "train",
        custom_dataset: Optional[Dict[str, Any]] = None,
        custom_data_file: Optional[str] = None,
        *,
        retry_attempts: int = 0,
        require_complete: bool = False,
        context_label: str = "",
    ) -> List[Dict[str, Any]]:
        """Sample trajectories and optionally retry only missing sample IDs."""
        expected_keys = [str(idx) for idx in sample_indices]
        completed_by_key: Dict[str, Dict[str, Any]] = {}
        pending_indices = list(sample_indices)
        label = f" ({context_label})" if context_label else ""

        for attempt in range(max(0, retry_attempts) + 1):
            if attempt > 0:
                logger.warning(
                    "Retrying %d missing trajectories%s, retry pass %d/%d: %s",
                    len(pending_indices),
                    label,
                    attempt,
                    retry_attempts,
                    ", ".join(str(idx) for idx in pending_indices[:20])
                    + ("..." if len(pending_indices) > 20 else ""),
                )
                if self.trajectory_retry_backoff_seconds > 0:
                    time.sleep(self.trajectory_retry_backoff_seconds)

            sampled = self._sample_from_indices_once(
                pending_indices,
                phase=phase,
                custom_dataset=custom_dataset,
                custom_data_file=custom_data_file,
            )
            for traj in sampled:
                key = str(traj.get("sample_index", ""))
                if key in expected_keys:
                    completed_by_key[key] = traj
                else:
                    logger.warning(
                        "Ignoring trajectory with unexpected sample_index=%r%s",
                        key,
                        label,
                    )

            pending_indices = [
                idx for idx in sample_indices if str(idx) not in completed_by_key
            ]
            if not pending_indices:
                break

        completed = [
            completed_by_key[str(idx)]
            for idx in sample_indices
            if str(idx) in completed_by_key
        ]
        if pending_indices:
            message = (
                f"Missing {len(pending_indices)}/{len(sample_indices)} trajectories"
                f"{label} after {retry_attempts} retry pass(es): "
                f"{', '.join(str(idx) for idx in pending_indices[:50])}"
                f"{'...' if len(pending_indices) > 50 else ''}"
            )
            if require_complete:
                raise RuntimeError(message)
            logger.warning(message)
        return completed

    def _sample_single_trajectory(
        self,
        sample_index: str,
        phase: str = "train",
        custom_dataset: Optional[Dict[str, Any]] = None,
        custom_data_file: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """Sample a single trajectory.

        Args:
            sample_index: Sample key
            phase: Phase name
            custom_dataset: Optional custom dataset to use instead of self.dataset
            custom_data_file: Optional custom data file path for building task_obj

        Returns:
            Trajectory dictionary or None if failed
        """
        run_meta = {
            "exp_name": self.exp_name,
            "task": self.task,
            "mode": self.mode,
            "split_file": str(self.split_file),
            "random_seed": int(self.random_seed),
            "max_steps": int(self.max_steps),
            "retrieve_k": int(self.retrieve_k),
            "algorithm": str(self.algorithm),
        }
        cm = (
            self._trace.task(
                sample_index=str(sample_index),
                run_meta=run_meta,
                task_description="",  # filled once we parse entry
            )
            if self._trace is not None
            else contextlib.nullcontext(None)
        )

        with cm as trace_ctx:
            _DOCKER_RETRY_MAX = 2
            for _docker_attempt in range(1, _DOCKER_RETRY_MAX + 1):
                try:
                    # Use custom dataset if provided, otherwise use self.dataset
                    dataset = custom_dataset if custom_dataset is not None else self.dataset
                    data_file = (
                        custom_data_file
                        if custom_data_file is not None
                        else self.split_file
                    )

                    # Get task entry
                    entry = dataset[sample_index]
                    task_description = self._task_description_from_entry(entry)

                    if trace_ctx is not None:
                        trace_ctx.task_description = task_description

                    retrieval_query = task_description
                    retrieval_k = self.retrieve_k
                    disable_retrieval = False
                    self_rag_rationale = ""
                    self_rag_retrieval_score = 0.0
                    self_rag_rerank: List[Dict[str, Any]] = []
                    retrieved_before_rerank_count = 0
                    selected_after_rerank_count = 0
                    selfrag_mode = self._is_selfrag_sampling_algorithm()

                    if selfrag_mode:
                        (
                            use_retrieval,
                            retrieval_query,
                            retrieval_k,
                            self_rag_retrieval_score,
                            self_rag_rationale,
                        ) = self._self_rag_retrieval_plan(
                            task_description=task_description,
                            sample_index=sample_index,
                        )
                        disable_retrieval = not use_retrieval
                        logger.info(
                            f"[Self-RAG] sample={sample_index} use_retrieval={use_retrieval} "
                            f"score={self_rag_retrieval_score:.3f} top_k={retrieval_k} "
                            f"query={retrieval_query[:120]!r}"
                        )

                    # LLM-driven skill selection (before memory retrieval)
                    selected_skills: list = []
                    m2s_cfg = getattr(self.memory_service, "_mem2skill_config", None) if self.memory_service else None
                    if m2s_cfg and getattr(m2s_cfg, "enabled", False) and self.memory_service._skill_store:
                        try:
                            selected_skills = self.memory_service.select_skills(task_description)
                        except Exception:
                            logger.warning("[Mem2Skill] Skill selection failed", exc_info=True)

                    # Retrieve memories
                    retrieved_mems = []
                    topk_queries = []
                    processed_mems = {}
                    memory_context = ""

                    if self.memory_service is not None and not disable_retrieval:
                        try:
                            # Keep retrieval threshold aligned with memory_rl:
                            # prefer rl_config.sim_threshold; fall back to rl_config.tau; else 0.0.
                            thr = (
                                getattr(
                                    self.rl_config,
                                    "sim_threshold",
                                    getattr(self.rl_config, "tau", 0.0),
                                )
                                if self.rl_config
                                else 0.0
                            )
                            textual_vpi = bool(
                                self.algorithm.lower() == "vpi"
                                and self.vpi_controller is not None
                                and str(
                                    getattr(self.vpi_config, "value_mode", "numeric_dynamic")
                                ).lower() == "textual_dynamic"
                            )
                            candidate_k = retrieval_k
                            retrieval_metadata_filter = None
                            retrieval_region_id = None
                            if textual_vpi:
                                candidate_k = max(
                                    candidate_k,
                                    int(getattr(
                                        self.vpi_config,
                                        "textual_rerank_candidate_k",
                                        candidate_k,
                                    )),
                                )
                                if bool(getattr(
                                    self.vpi_config,
                                    "textual_region_constrained_retrieval",
                                    False,
                                )):
                                    retrieval_region_id = int(
                                        self.vpi_controller.router.route(task_description)
                                    )
                                    retrieval_metadata_filter = {
                                        "vpi_region_id": retrieval_region_id,
                                    }
                            results = self.memory_service.retrieve_query(
                                task_description=retrieval_query,
                                k=candidate_k,
                                threshold=thr,
                                metadata_filter=retrieval_metadata_filter,
                            )
                            # retrieve_query returns tuple: (dict with 'selected' key, topk_queries)
                            if isinstance(results, tuple):
                                retrieved_mems = results[0]["selected"]
                                topk_queries = results[1]
                            else:
                                retrieved_mems = []
                                topk_queries = []

                            if (
                                textual_vpi
                                and retrieval_metadata_filter is not None
                                and bool(getattr(
                                    self.vpi_config,
                                    "textual_region_history_backfill",
                                    True,
                                ))
                                and len(retrieved_mems) < candidate_k
                            ):
                                existing_ids = {
                                    str(memory.get("memory_id"))
                                    for memory in retrieved_mems
                                    if memory.get("memory_id")
                                }
                                history = self.memory_service.retrieve_region_history_candidates(
                                    retrieval_query,
                                    region_id=int(retrieval_region_id),
                                    k=candidate_k - len(retrieved_mems),
                                    exclude_memory_ids=existing_ids,
                                    exclude_task_id=sample_index,
                                )
                                retrieved_mems.extend(history)
                                topk_queries.extend(
                                    (item["source_query"], item["similarity"])
                                    for item in history
                                )
                                logger.info(
                                    "[VPI Retrieval] same-region history backfill "
                                    "region=%s added=%s candidates=%s",
                                    retrieval_region_id,
                                    len(history),
                                    len(retrieved_mems),
                                )

                            if textual_vpi and retrieved_mems:
                                retrieved_mems = self.vpi_controller.rerank_textual_memories(
                                    task_description,
                                    retrieved_mems,
                                    task_id=sample_index,
                                )

                            if selfrag_mode:
                                retrieved_before_rerank_count = len(retrieved_mems)

                            if selfrag_mode and retrieved_mems:
                                retrieved_mems, self_rag_rerank = (
                                    self._self_rag_rerank_memories(
                                        task_description=task_description,
                                        retrieved_mems=retrieved_mems,
                                        top_k=retrieval_k,
                                        sample_index=sample_index,
                                    )
                                )

                            if selfrag_mode:
                                selected_after_rerank_count = len(retrieved_mems)
                                logger.info(
                                    f"[Self-RAG] sample={sample_index} "
                                    f"retrieved_before_rerank={retrieved_before_rerank_count} "
                                    f"selected_after_rerank={selected_after_rerank_count}"
                                )

                            # Process and categorize memories
                            processed_mems = self.process_retrieve_mems(retrieved_mems)

                            # Collect constituent IDs to omit when skill is selected
                            omit_ids: set = set()
                            if selected_skills and m2s_cfg and getattr(m2s_cfg, "omit_constituents_in_prompt", False):
                                for sk in selected_skills:
                                    omit_ids.update(sk.get("constituent_ids", []))

                            # Format memory context from categorized memories
                            if processed_mems:
                                memory_context = self._format_memory_context(
                                    processed_mems, omit_memory_ids=omit_ids or None,
                                )

                            if trace_ctx is not None:
                                from memq.trace.llb_jsonl import summarize_text

                                def _mem_summary(m: Dict[str, Any]) -> Dict[str, Any]:
                                    md = m.get("metadata")
                                    md_summary = None
                                    try:
                                        if hasattr(md, "model_dump"):
                                            md_summary = md.model_dump()
                                        elif isinstance(md, dict):
                                            md_summary = dict(md)
                                        elif md is not None:
                                            md_summary = {"repr": str(md)}
                                    except Exception:
                                        md_summary = {"repr": str(md)}

                                    # Align with retrieval task_id de-dup (task_id -> sample_index -> id).
                                    # NOTE: task_id can legally be 0, so avoid truthiness-based fallbacks.
                                    task_id = extract_task_id(
                                        md_summary if isinstance(md_summary, dict) else None
                                    )

                                    return {
                                        "memory_id": m.get("memory_id"),
                                        "task_id": (
                                            str(task_id) if task_id is not None else None
                                        ),
                                        "similarity": float(
                                            m.get("similarity", 0.0) or 0.0
                                        ),
                                        "similarity_z": float(
                                            m.get("similarity_z", 0.0) or 0.0
                                        ),
                                        "q_estimate": float(
                                            m.get("q_estimate", 0.0) or 0.0
                                        ),
                                        "q_z": float(m.get("q_z", 0.0) or 0.0),
                                        "score": float(m.get("score", 0.0) or 0.0),
                                        "metadata": md_summary,
                                    }

                                trace_ctx.retrieval = {
                                    "params": {
                                        "k_retrieve": int(retrieval_k),
                                        "threshold": float(thr),
                                        "retrieval_query": str(retrieval_query),
                                        "vpi_region_constrained": bool(
                                            retrieval_metadata_filter
                                        ),
                                        "vpi_region_id": retrieval_region_id,
                                        "self_rag_use_retrieval": (
                                            None
                                            if not selfrag_mode
                                            else True
                                        ),
                                        "self_rag_rationale": (
                                            self_rag_rationale
                                            if selfrag_mode
                                            else None
                                        ),
                                        "self_rag_retrieval_score": (
                                            float(self_rag_retrieval_score)
                                            if selfrag_mode
                                            else None
                                        ),
                                        "self_rag_rerank_size": (
                                            len(self_rag_rerank)
                                            if selfrag_mode
                                            else 0
                                        ),
                                        "self_rag_retrieved_before_rerank": (
                                            int(retrieved_before_rerank_count)
                                            if selfrag_mode
                                            else None
                                        ),
                                        "self_rag_selected_after_rerank": (
                                            int(selected_after_rerank_count)
                                            if selfrag_mode
                                            else None
                                        ),
                                        "rl_topk": int(
                                            getattr(self.rl_config, "topk", 0) or 0
                                        )
                                        if self.rl_config
                                        else None,
                                        "dedup_by_task_id": bool(
                                            getattr(
                                                self.memory_service,
                                                "dedup_by_task_id",
                                                False,
                                            )
                                        )
                                        if self.memory_service is not None
                                        else None,
                                        "weight_sim": float(
                                            getattr(self.rl_config, "weight_sim", 0.0)
                                            or 0.0
                                        )
                                        if self.rl_config
                                        else None,
                                        "weight_q": float(
                                            getattr(self.rl_config, "weight_q", 0.0) or 0.0
                                        )
                                        if self.rl_config
                                        else None,
                                    },
                                    "topk_queries": [
                                        {
                                            "query": summarize_text(str(q)),
                                            "similarity": float(sim),
                                        }
                                        for (q, sim) in (topk_queries or [])
                                    ],
                                    "selected_memories_by_bucket": {
                                        str(k): [_mem_summary(m) for m in v]
                                        for k, v in (processed_mems or {}).items()
                                    },
                                    "self_rag_rerank": (
                                        self_rag_rerank if selfrag_mode else []
                                    ),
                                }
                        except Exception as e:
                            logger.warning(
                                f"Memory retrieval failed for {sample_index}: {e}"
                            )
                            if selfrag_mode:
                                logger.info(
                                    f"[Self-RAG] sample={sample_index} "
                                    "retrieved_before_rerank=0 "
                                    "selected_after_rerank=0"
                                )
                    elif self.memory_service is not None and disable_retrieval:
                        if selfrag_mode:
                            logger.info(
                                f"[Self-RAG] sample={sample_index} "
                                "retrieved_before_rerank=0 "
                                "selected_after_rerank=0"
                            )
                        if trace_ctx is not None:
                            trace_ctx.retrieval = {
                                "params": {
                                    "k_retrieve": int(retrieval_k),
                                    "threshold": None,
                                    "retrieval_query": str(retrieval_query),
                                    "self_rag_use_retrieval": False,
                                    "self_rag_retrieval_score": float(
                                        self_rag_retrieval_score
                                    ),
                                    "self_rag_rationale": self_rag_rationale,
                                    "self_rag_rerank_size": 0,
                                    "self_rag_retrieved_before_rerank": 0,
                                    "self_rag_selected_after_rerank": 0,
                                },
                                "topk_queries": [],
                                "selected_memories_by_bucket": {},
                                "self_rag_rerank": [],
                            }

                    # Create agent with skill + memory context
                    skill_ctx_str = ""
                    if selected_skills:
                        from memq.lifelongbench_eval.memory_context import format_skill_context
                        skill_ctx_str = format_skill_context(selected_skills)
                    full_prompt = self._build_llb_full_prompt(
                        memory_context=memory_context,
                        skill_context=skill_ctx_str or None,
                    )
                    if selfrag_mode:
                        self._log_self_rag_prompt_text(
                            sample_index=sample_index,
                            phase="trajectory_system_prompt",
                            text=full_prompt,
                        )
                    if trace_ctx is not None:
                        trace_ctx.set_full_system_prompt(full_prompt)
                    agent = LanguageModelAgent(
                        language_model=self.adapter, system_prompt=full_prompt
                    )

                    # Create new task instance for this sample (avoid state pollution)
                    from memq.lifelongbench_eval.task_wrappers import build_task

                    task_obj, _ = build_task(
                        task=self.task,
                        data_file_path=data_file,
                        max_round=self.max_steps,
                        os_timeout=self.os_timeout,
                        kg_sparql_url=self.sparql_url,
                        kg_ontology_dir=self.ontology_dir,
                        kg_offline_fallback=self.kg_offline_fallback,
                    )

                    try:
                        # Create session
                        session = Session(task_name=self.task_name, sample_index=sample_index)

                        # Reset task
                        task_obj.reset(session)
                        if selfrag_mode:
                            init_msgs = self._session_to_chat_messages(session)
                            if init_msgs:
                                self._log_self_rag_prompt_messages(
                                    sample_index=sample_index,
                                    phase="trajectory_initial_chat",
                                    messages=init_msgs,
                                )
                            else:
                                logger.info(
                                    f"[Self-RAG Prompt][sample={sample_index}] "
                                    "[phase=trajectory_initial_chat] EMPTY"
                                )

                        # Run inference loop
                        step_count = 0
                        while session.sample_status == SampleStatus.RUNNING:
                            agent.inference(session)
                            task_obj.interact(session)
                            step_count += 1

                            # Safety check
                            if step_count > self.max_steps * 2:
                                logger.warning(
                                    f"Sample {sample_index} exceeded max steps, terminating"
                                )
                                break

                        # Freeze the reward-blind actor/environment transcript
                        # before complete() can attach evaluator-side information.
                        trajectory_for_critic = self._session_to_critic_trajectory(
                            session,
                        )

                        # Complete the session and reveal the evaluator outcome.
                        task_obj.complete(session)

                        # Check success
                        success = self._session_success(session)

                        # Convert session to trajectory string
                        trajectory = self._session_to_trajectory(session)
                        if not trajectory:
                            trajectory = ""  # Fallback to empty string
                        if not trajectory_for_critic:
                            logger.warning(
                                "Critic trajectory is empty for sample %s; refusing "
                                "to fall back to the post-evaluation transcript",
                                sample_index,
                            )
                            trajectory_for_critic = "(no actor/environment interaction recorded)"

                        if trace_ctx is not None:
                            trace_ctx.interaction = {
                                "chat_history_final": self._session_to_chat_messages(session),
                            }
                            trace_ctx.outcome = {
                                "success": bool(success),
                                "steps": int(step_count),
                            }

                        retrieved_memory_ids = [
                            str(memory.get("memory_id"))
                            for memory_list in processed_mems.values()
                            for memory in memory_list
                            if memory.get("memory_id")
                        ]
                        vpi_steps = self._session_to_vpi_steps(
                            session,
                            task_description=task_description,
                            memory_context=memory_context,
                            retrieved_memory_ids=retrieved_memory_ids,
                        )

                        return {
                            "sample_index": sample_index,
                            "task_description": task_description,
                            "trajectory": trajectory,  # String for add_memories
                            # Reward-blind actor/environment transcript. In particular,
                            # this never serializes the actor system prompt or M3.
                            "trajectory_for_critic": trajectory_for_critic,
                            "retrieved_mems": processed_mems,  # Categorized selected memories
                            "retrieved_queries": (
                                topk_queries if topk_queries else [(retrieval_query, 1.0)]
                            ),
                            "selected_skills": selected_skills,  # LLM-selected skills (may be empty)
                            "session": session,
                            "success": success,
                            "steps": step_count,
                            "vpi_steps": vpi_steps,
                        }
                    finally:
                        try:
                            task_obj.release()
                        except Exception:
                            pass

                except Exception as e:
                    _is_docker_timeout = "ReadTimeout" in type(e).__name__ or "Read timed out" in str(e)
                    if _is_docker_timeout and _docker_attempt < _DOCKER_RETRY_MAX:
                        _sleep = 10 + random.uniform(0, 10)
                        logger.warning(
                            f"[DockerRetry] Trajectory {sample_index} attempt {_docker_attempt}/{_DOCKER_RETRY_MAX} "
                            f"hit Docker timeout, retrying in {_sleep:.1f}s..."
                        )
                        time.sleep(_sleep)
                        continue
                    if trace_ctx is not None:
                        trace_ctx.error = {"type": type(e).__name__, "message": str(e)}
                    logger.error(
                        f"Failed to sample trajectory for {sample_index}: {e}",
                        exc_info=True,
                    )
                    return None

    def _format_memory_context(
        self,
        processed_mems: Dict[str, List[dict]],
        budget_tokens: Optional[int] = None,
        omit_memory_ids: Optional[set] = None,
    ) -> str:
        actor_memory_view = "stored_content"
        if self.algorithm.lower() == "vpi" and self.vpi_config is not None:
            actor_memory_view = str(getattr(
                self.vpi_config,
                "textual_actor_memory_view",
                "q_text_only",
            )).lower()
        return format_llb_memory_context(
            processed_mems,
            task=self.task,
            budget_tokens=budget_tokens,
            omit_memory_ids=omit_memory_ids,
            actor_memory_view=actor_memory_view,
        )

    def _session_to_trajectory(self, session: Any) -> Optional[str]:
        """
        将 LLB Session 的 chat_history 序列化为可用于记忆构建的 trajectory 文本。

        返回:
            多行字符串，每行形如 "<role>: <content>"；若无法提取则返回 None。
        """
        if session is None:
            return None

        # 兼容属性形式与 dict 形式
        ch = getattr(session, "chat_history", None)
        if ch is None and isinstance(session, dict):
            ch = session.get("chat_history")

        # 优先处理 LLB 自带的 ChatHistory 类型（带有 get_value_str / get_value_length）。
        # 该类型禁止直接访问 .value 属性，因此不能用 hasattr(x, "value") / getattr(x, "value")。
        try:
            from src.typings import ChatHistory as _LLBChatHistory, Role as _LLBRole  # type: ignore
        except Exception:
            _LLBChatHistory = None  # type: ignore
            _LLBRole = None  # type: ignore

        if _LLBChatHistory is not None and isinstance(ch, _LLBChatHistory):
            try:
                role_dict = {}
                if _LLBRole is not None:
                    try:
                        role_dict = {
                            _LLBRole.USER: "user",
                            _LLBRole.AGENT: "assistant",
                        }
                    except Exception:
                        role_dict = {}
                # 当 role_dict 为空时，LLB 的实现仍会正常工作，只是 role 文本会保持原样。
                traj = ch.get_value_str(
                    role_dict=role_dict, start_index=None, end_index=None
                )
            except Exception:
                traj = None
            return traj or None

        # 兜底：兼容老版本或非 LLB 的结构（list / dict）。
        msgs: Optional[list[Any]] = None
        if isinstance(ch, dict):
            v = ch.get("value") or ch.get("messages")
            if isinstance(v, list):
                msgs = v
        elif isinstance(ch, list):
            msgs = ch

        if not msgs:
            return None

        lines: list[str] = []
        for m in msgs:
            if isinstance(m, dict):
                role = m.get("role") or m.get("speaker") or "unknown"
                content = m.get("content") or m.get("text") or ""
            else:
                role, content = "unknown", str(m)
            lines.append(f"{role}: {content}")

        return "\n".join(lines)

    def _session_to_critic_trajectory(self, session: Any) -> Optional[str]:
        """Serialize only actor actions and environment observations for Q_TEXT."""
        messages = self._session_to_chat_messages(session)
        lines = [
            f"{message['role']}: {message['content']}"
            for message in messages
            if message.get("role") in {"assistant", "user"}
        ]
        return "\n".join(lines) or None

    def _session_to_message_list(self, session: Session) -> List[str]:
        """Convert LLB Session's chat_history to list of message strings.

        Returns:
            List of formatted messages like ['role: content', ...]
        """
        if session is None:
            return []

        ch = getattr(session, "chat_history", None)
        if ch is None and isinstance(session, dict):
            ch = session.get("chat_history")

        if not ch:
            return []

        messages = []
        for msg in ch:
            role = msg.get("role", "unknown")
            content = msg.get("content", "")
            messages.append(f"{role}: {content}")

        return messages

    def _task_description_from_entry(self, entry: Dict[str, Any]) -> str:
        if self.task in ("db_bench", "os_interaction", "db", "os"):
            return entry.get("instruction", "")
        return entry.get("question", "")

    def _session_success(self, session: Session) -> bool:
        """Check if session was successful."""
        if session is None:
            return False
        outcome = getattr(session, "evaluation_record", None)
        if outcome:
            outcome = getattr(outcome, "outcome", None)
            return outcome == SessionEvaluationOutcome.CORRECT
        return False

    def _add_to_memid_pair_fifo(
        self,
        memid_pair: OrderedDict,
        key: str,
        values: List[str],
        max_capacity: int = 10000,
    ):
        """
        Add memory reference to memid_pair with FIFO eviction policy.

        Args:
            memid_pair: OrderedDict storing memory references
            key: New memory ID
            values: List of referenced memory IDs
            max_capacity: Maximum number of keys to keep (default 10000)
        """
        if key not in memid_pair:
            # Check capacity before adding
            if len(memid_pair) >= max_capacity:
                # Remove oldest entry (FIFO)
                oldest_key = next(iter(memid_pair))
                removed_value = memid_pair.pop(oldest_key)
                logger.debug(
                    f"[FIFO] Evicted oldest memid_pair entry: {oldest_key} (had {len(removed_value)} refs)"
                )

            memid_pair[key] = []

        # Extend with new values
        memid_pair[key].extend(values)

        # Move to end (mark as recently used)
        memid_pair.move_to_end(key)

        return memid_pair

    def _analyze_and_report_results(self):
        """
        Analyzes and reports the final results for both training and evaluation,
        including success rates and average steps for all phases.
        """
        if not self.results_log:
            logger.warning("No results were logged. Cannot perform analysis.")
            return

        logger.info(
            "\n" + "#" * 20 + " FULL EXPERIMENT FINISHED - FINAL RESULTS " + "#" * 20
        )
        results_df = pd.DataFrame(self.results_log)

        # Backwards-compatible schema handling:
        # Older / different logging paths may not have included a 'mode' field.
        # The analysis below expects it.
        if "mode" not in results_df.columns:
            results_df["mode"] = "train"

        train_modes = {"build", "update", "train", "test"}

        # --- Training Performance ---
        train_df = results_df[results_df["mode"].isin(train_modes)]
        if not train_df.empty:
            overall_success_rate = train_df["success"].mean()
            logger.info("\n--- Training Performance (on Train Set) ---")
            logger.info(f"Total Training Trajectories: {len(train_df)}")
            logger.info(f"Overall Success Rate: {overall_success_rate:.2%}")

            epoch_performance = (
                train_df.groupby("epoch")
                .agg(success_rate=("success", "mean"), avg_steps=("steps", "mean"))
                .reset_index()
            )
            epoch_performance["progress_rate_per_step"] = epoch_performance.apply(
                lambda r: r["success_rate"] / r["avg_steps"] if r["avg_steps"] > 0 else 0.0, axis=1
            )
            logger.info("\n>>> Training Performance by Epoch <<<")
            print(
                epoch_performance.to_string(
                    index=False, formatters={
                        "success_rate": "{:.2%}".format,
                        "progress_rate_per_step": "{:.4f}".format,
                    }
                )
            )

        # --- Evaluation Performance ---
        eval_df = results_df[~results_df["mode"].isin(train_modes)]
        if not eval_df.empty:
            logger.info("\n--- Evaluation Performance Summary ---")

            # Pivot table for Success Rate on Eval Sets
            logger.info("\n>>> Success Rate (%) by Evaluation Set <<<")
            # In eval logs, the 'success' column already holds the rate
            eval_success_summary = eval_df.pivot_table(
                index="after_epoch", columns="mode", values="success"
            )
            with pd.option_context("display.float_format", "{:.2%}".format):
                print(eval_success_summary)

            # Pivot table for Average Steps on Success on Eval Sets
            logger.info("\n>>> Average Steps on Success by Evaluation Set <<<")
            # In eval logs, the 'steps' column holds the average steps on success
            eval_steps_summary = eval_df.pivot_table(
                index="after_epoch", columns="mode", values="steps"
            )
            with pd.option_context("display.float_format", "{:.2f}".format):
                print(eval_steps_summary)

            if "progress_rate_per_step" in eval_df.columns:
                logger.info("\n>>> Progress Rate Per Step by Evaluation Set <<<")
                eval_progress_summary = eval_df.pivot_table(
                    index="after_epoch", columns="mode", values="progress_rate_per_step"
                )
                with pd.option_context("display.float_format", "{:.4f}".format):
                    print(eval_progress_summary)

        # --- Save results to a CSV file ---
        log_dir = self.root / "logs"
        log_dir.mkdir(exist_ok=True)
        results_csv_path = (
            log_dir
            / f"experiment_results_{self.exp_name}_{time.strftime('%Y%m%d-%H%M%S')}.csv"
        )
        results_df.to_csv(results_csv_path, index=False)
        logger.info(f"\nDetailed results saved to: {results_csv_path}")

    def _evaluate(
        self, eval_dataset: Dict[str, Any], eval_type: str, after_epoch: int
    ) -> None:
        """Run evaluation on validation or test set.

        Args:
            eval_dataset: Dictionary of evaluation samples
            eval_type: String identifier ('Validation' or 'Test')
            after_epoch: Current epoch number for logging
        """
        if not eval_dataset:
            logger.warning(f"No {eval_type} dataset available for evaluation.")
            return

        logger.info(
            f"\n--- Starting {eval_type} Evaluation (after Epoch {after_epoch}) ---"
        )

        # Get all sample keys
        eval_keys = sorted(list(eval_dataset.keys()), key=lambda x: str(x))
        logger.info(f"Evaluating on {len(eval_keys)} {eval_type.lower()} samples...")

        # Split into mini-batches
        num_mini_batches = int(np.ceil(len(eval_keys) / self.batch_size))
        eval_mini_batches = [
            eval_keys[i * self.batch_size : (i + 1) * self.batch_size]
            for i in range(num_mini_batches)
        ]

        # Sample trajectories from all mini-batches using custom dataset
        # This creates separate task_obj instances for evaluation
        eval_trajectories = []
        for mini_batch_idx, mini_batch_keys in enumerate(
            tqdm(eval_mini_batches, desc=f"{eval_type} Evaluation")
        ):
            collected_trajs = self._sample_from_indices(
                sample_indices=mini_batch_keys,
                phase="eval",
                custom_dataset=eval_dataset,
                custom_data_file=self.valid_file,
            )
            eval_trajectories.extend(collected_trajs)

        if not eval_trajectories:
            logger.warning(f"No trajectories collected during {eval_type} evaluation.")
            self.writer.add_scalar(
                f"Evaluation/Success_Rate/{eval_type}", 0.0, after_epoch
            )
            self.writer.add_scalar(
                f"Evaluation/Avg_Steps/{eval_type}", 0.0, after_epoch
            )
            self.writer.add_scalar(
                f"Evaluation/Progress_Rate_Per_Step/{eval_type}", 0.0, after_epoch
            )
            return

        # Calculate metrics
        successes = sum(1 for traj in eval_trajectories if traj["success"])
        success_rate = successes / len(eval_trajectories) if eval_trajectories else 0.0
        avg_steps = np.mean([traj["steps"] for traj in eval_trajectories])
        progress_rate = success_rate / avg_steps if avg_steps > 0 else 0.0

        logger.info(
            f"--- {eval_type} Evaluation Complete (after Epoch {after_epoch}) ---"
        )
        logger.info(
            f"Success Rate: {success_rate:.2%} ({successes}/{len(eval_trajectories)})"
        )
        logger.info(f"Average Steps: {avg_steps:.2f}")
        logger.info(f"Progress Rate Per Step: {progress_rate:.4f}")

        # Log to TensorBoard
        self.writer.add_scalar(
            f"Evaluation/Success_Rate/{eval_type}", success_rate, after_epoch
        )
        self.writer.add_scalar(
            f"Evaluation/Avg_Steps/{eval_type}", avg_steps, after_epoch
        )
        self.writer.add_scalar(
            f"Evaluation/Progress_Rate_Per_Step/{eval_type}", progress_rate, after_epoch
        )

        # Log to results
        self.results_log.append(
            {
                "epoch": f"eval_s{after_epoch}",
                "after_epoch": after_epoch,
                "mode": eval_type,
                "success": success_rate,
                "steps": avg_steps,
                "progress_rate_per_step": progress_rate,
            }
        )

        # Save per-sample evaluation trajectories as JSONL
        eval_dir = Path(self.ck_dir) / "eval_trajectories"
        eval_dir.mkdir(parents=True, exist_ok=True)
        eval_path = eval_dir / f"eval_epoch_{after_epoch}.jsonl"
        with open(eval_path, "w", encoding="utf-8") as f:
            for t in eval_trajectories:
                record = {
                    "sample_index": t.get("sample_index"),
                    "task_description": t.get("task_description"),
                    "success": t.get("success"),
                    "steps": t.get("steps"),
                    "trajectory": t.get("trajectory"),
                    "n_retrieved_success": len(t.get("retrieved_mems", {}).get("successed", [])),
                    "n_retrieved_failed": len(t.get("retrieved_mems", {}).get("failed", [])),
                    "retrieved_mem_ids": [
                        m.get("memory_id", "")
                        for mems in t.get("retrieved_mems", {}).values()
                        for m in mems
                    ],
                }
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        logger.info(f"Saved {len(eval_trajectories)} eval trajectories to {eval_path}")

        # Log token usage
        self._log_token_usage(after_epoch)

    def run(self):
        """Main entry point for running LLB evaluation with RL training.

        Supports multiple algorithms through a single unified run flow:
        - 'memrl': Direct Q-value updates (batch or epoch mode)
        - 'memq': Eligibility-trace ΔQ with backward-pass Bellman TD
        - 'self_rag': Self-RAG-inspired retrieval + no RL Q updates

        Flow:
        1. Epoch loop
        2. Mini-batch loop within each epoch
        3. Sample mini-batch trajectories
        4. [RL] Update Q-values for retrieved memories
        5. Add memories using add_memories()
        """
        logger.info("Starting LLB RL evaluation...")
        logger.info(f"Task: {self.task}")
        logger.info(f"Dataset: {self.split_file}")
        logger.info(f"Num epochs: {self.num_epochs}")
        logger.info(f"Batch size: {self.batch_size}")
        logger.info(f"Algorithm: {self.algorithm}")
        logger.info(f"Max steps per task: {self.max_steps}")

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
                f"Skipping initial validation (start_epoch={self.start_epoch}, val_before_train={self.val_before_train})"
            )

        # Track memory references for chain MDP
        memid_pair = OrderedDict()  # new_id -> [referenced_ids]
        self.memory_service.set_memid_pair(memid_pair)

        # Accumulate all sessions for final metric calculation
        # On resume, restore prior sessions and cumulative success IDs from checkpoint
        if self.start_epoch > 0:
            snapshot_dir = os.path.join(str(self.ck_dir), "snapshot", str(self.start_epoch))
            # Fall back to the original checkpoint directory if metrics aren't in the new dir
            if self.resume_checkpoint_dir and not os.path.isfile(
                os.path.join(snapshot_dir, "runner_metrics.json")
            ):
                snapshot_dir = self.resume_checkpoint_dir
            self._load_runner_metrics(snapshot_dir)
        all_session_partials: List[SessionMetricCalculationPartial] = list(
            self._prior_session_partials
        )

        # Main training loop: iterate through epochs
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
            logger.info(f"Total samples in epoch {epoch_num}: {len(epoch_keys)}")

            # Split epoch into mini-batches
            num_mini_batches = int(np.ceil(len(epoch_keys) / self.batch_size))
            epoch_mini_batches = [
                epoch_keys[i * self.batch_size : (i + 1) * self.batch_size]
                for i in range(num_mini_batches)
            ]

            logger.info(
                f"Split into {len(epoch_mini_batches)} mini-batches of size <= {self.batch_size}"
            )

            epoch_trajectories = []
            epoch_td_error_sq = 0.0  # accumulated sum of td_error^2 for this epoch
            epoch_td_error_count = 0  # number of TD errors accumulated
            # Deferred memrl Q updates (collected per mini-batch, applied at epoch end)
            deferred_successes: list = []
            deferred_retrieved_ids: list = []
            # Deferred Bellman TD edges (collected per mini-batch, processed at epoch end)
            epoch_memq_edges: list = []

            # Inner loop: iterate through mini-batches
            for mini_batch_idx, mini_batch_keys in enumerate(
                tqdm(epoch_mini_batches, desc=f"Epoch {epoch_num}")
            ):
                self._write_batch_journal(
                    epoch_num,
                    mini_batch_idx + 1,
                    mini_batch_keys,
                    status="STARTED",
                )
                logger.info(
                    f"Processing mini-batch {mini_batch_idx + 1}/{len(epoch_mini_batches)} in epoch {epoch_num}..."
                )

                # 1. Sample trajectories for this mini-batch
                collected_trajs = self._sample_from_indices(
                    sample_indices=mini_batch_keys,
                    phase="train",
                    retry_attempts=self.trajectory_retry_attempts,
                    require_complete=self.strict_trajectory_count,
                    context_label=(
                        f"epoch {epoch_num} mini-batch "
                        f"{mini_batch_idx + 1}/{len(epoch_mini_batches)}"
                    ),
                )

                if not collected_trajs:
                    logger.warning(
                        f"No trajectories collected for mini-batch {mini_batch_idx + 1}"
                    )
                    continue

                logger.info(
                    f"Mini-batch {mini_batch_idx + 1} collected {len(collected_trajs)} trajectories."
                )
                epoch_trajectories.extend(collected_trajs)

                # 2. Extract data for memory processing
                task_descriptions = [
                    traj["task_description"] for traj in collected_trajs
                ]
                trajectories = [
                    traj["trajectory"] for traj in collected_trajs
                ]  # Trajectory strings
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

                # 3. Update Q-values for retrieved memories (immediate feedback)
                if self.algorithm.lower() in ("memrl", "memq"):
                    if self.memrl_update_mode == "batch":
                        updated_q_list = self.memory_service.update_values(
                            successes, retrieved_ids_list
                        )
                        logger.info(
                            f"[RL] Updated Q-values for mini-batch {mini_batch_idx + 1}: {len(updated_q_list)} memories"
                        )
                        self.memory_service._update_q_max()
                    elif self.memrl_update_mode == "epoch":
                        deferred_successes.extend(successes)
                        deferred_retrieved_ids.extend(retrieved_ids_list)

                # 3b. TD(λ) eligibility trace — defer TD to epoch end (backward Bellman)
                if self.algorithm.lower() == "memq":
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
                        f"(mini-batch {mini_batch_idx + 1}), "
                        f"traces={len(self.memory_service._eligibility_traces)}"
                    )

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

                if self.algorithm.lower() == "vpi":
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
                        "VPI/Value_Signal_Count",
                        vpi_stats["value_signals"],
                        self.vpi_controller.batch_count,
                    )
                    self.writer.add_scalar(
                        "VPI/Critic_Update_Events_This_Batch",
                        vpi_stats["critic_updates_this_batch"],
                        self.vpi_controller.batch_count,
                    )
                    self.writer.add_scalar(
                        "VPI/Critic_Update_Events_Cumulative",
                        vpi_stats["critic_update_events"],
                        self.vpi_controller.batch_count,
                    )
                    self.writer.add_scalar(
                        "VPI/Critic_Update_Rounds_Cumulative",
                        vpi_stats["critic_update_rounds"],
                        self.vpi_controller.batch_count,
                    )
                    for region_id, count in vpi_stats[
                        "critic_update_events_by_region"
                    ].items():
                        self.writer.add_scalar(
                            f"VPI/Critic_Update_Events_Region_{region_id}",
                            count,
                            self.vpi_controller.batch_count,
                        )
                    calibration = vpi_stats.get("retrieval_calibration") or {}
                    if calibration.get("brier_score") is not None:
                        self.writer.add_scalar(
                            "VPI/Retrieval_Brier_Score",
                            calibration["brier_score"],
                            self.vpi_controller.batch_count,
                        )
                else:
                    # Persist task IDs so retrieval de-dup works across epochs.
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
                                "source_benchmark": f"llb_{self.task}",
                                "phase": "train",
                                "lb_epoch": int(epoch_num),
                                "sample_index": task_id,
                                "task_id": task_id,
                                "success": traj["success"],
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
                            max_capacity=10000,
                        )

                # Backfill new_mem_id into deferred memq edges
                if self.algorithm.lower() == "memq" and epoch_memq_edges:
                    offset = len(epoch_memq_edges) - len(result_vis)
                    for i, (_, mem_id) in enumerate(result_vis):
                        if mem_id and 0 <= offset + i < len(epoch_memq_edges):
                            epoch_memq_edges[offset + i]["new_mem_id"] = mem_id

                # Batch-mode memq: flush after each mini-batch
                if self.algorithm.lower() == "memq" and self.memq_update_mode == "batch":
                    if epoch_memq_edges:
                        td_sum, td_sq, td_cnt = self.memory_service.compute_bellman_td_and_accumulate(
                            epoch_memq_edges, memid_pair
                        )
                        epoch_td_error_sq += td_sq
                        epoch_td_error_count += td_cnt
                        epoch_memq_edges.clear()
                    memq_results = self.memory_service.flush_memq_updates()
                    logger.info(
                        f"[MemQ] Batch flush: {len(memq_results)} Q-value updates (mini-batch {mini_batch_idx + 1})"
                    )
                    self.memory_service._update_q_max()
                    self.memory_service.reset_traces(keep_eligibility=True)

                self._write_compatibility_traces(
                    collected_trajs,
                    result_vis,
                    epoch=epoch_num,
                    mini_batch=mini_batch_idx + 1,
                    vpi_stats=vpi_stats if self.algorithm.lower() == "vpi" else None,
                )
                logger.info(f"Mini-batch {mini_batch_idx + 1} memory update complete.")
                self._write_batch_journal(
                    epoch_num,
                    mini_batch_idx + 1,
                    mini_batch_keys,
                    status="COMMITTED",
                    trajectory_count=len(collected_trajs),
                )
                self._log_token_usage(epoch_num, mini_batch=mini_batch_idx + 1)

            if self.vpi_controller is not None:
                flush_stats = (
                    self.vpi_controller.flush_pending_textual_memory_critics(
                        epoch=epoch_num
                    )
                )
                if flush_stats:
                    logger.info(
                        "[VPI] Epoch-end partial memory flush: %s",
                        flush_stats,
                    )

            # Epoch complete - log epoch-level metrics
            logger.info(
                f"Epoch {epoch_num} complete. Total {len(epoch_trajectories)} trajectories collected."
            )

            # Calculate and log epoch metrics
            if epoch_trajectories:
                epoch_success = sum(
                    1 for traj in epoch_trajectories if traj["success"]
                )
                epoch_success_rate = epoch_success / len(epoch_trajectories)
                epoch_avg_steps = np.mean(
                    [traj["steps"] for traj in epoch_trajectories]
                )
                epoch_progress_rate = epoch_success_rate / epoch_avg_steps if epoch_avg_steps > 0 else 0.0

                logger.info(
                    f"Epoch {epoch_num} Training Stats: Success Rate={epoch_success_rate:.2%}, Avg Steps={epoch_avg_steps:.2f}, Progress Rate/Step={epoch_progress_rate:.4f}"
                )

                # TensorBoard logging
                self.writer.add_scalar(
                    "Train/Epoch_Success_Rate", epoch_success_rate, epoch_num
                )
                self.writer.add_scalar("Train/alpha", self.memory_service.get_alpha(), epoch_num)
                self.writer.add_scalar(
                    "Train/Epoch_Avg_Steps", epoch_avg_steps, epoch_num
                )
                self.writer.add_scalar(
                    "Train/Epoch_Progress_Rate_Per_Step", epoch_progress_rate, epoch_num
                )
                # TD_Error logged after backward-pass Bellman TD (below)

                # Log individual results
                for traj_data in epoch_trajectories:
                    traj_progress_rate = float(traj_data["success"]) / traj_data["steps"] if traj_data["steps"] > 0 else 0.0
                    self.results_log.append(
                        {
                            "epoch": epoch_num,
                            "mode": self.mode,
                            "success": traj_data["success"],
                            "steps": traj_data["steps"],
                            "progress_rate_per_step": traj_progress_rate,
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

                # Collect session partials for final metric.json
                for traj_data in epoch_trajectories:
                    session = traj_data.get("session")
                    if session is not None:
                        all_session_partials.append(
                            SessionMetricCalculationPartial(
                                sample_index=session.sample_index,
                                sample_status=session.sample_status,
                                evaluation_record=session.evaluation_record,
                            )
                        )


            # 6b. After epoch: deferred memrl Q-value update (epoch mode)
            if self.algorithm.lower() in ("memrl", "memq") and self.memrl_update_mode == "epoch" and deferred_successes:
                updated_q_list = self.memory_service.update_values(
                    deferred_successes, deferred_retrieved_ids
                )
                logger.info(
                    f"[RL] Epoch-end Q-value update: {len(updated_q_list)} memories "
                    f"({len(deferred_successes)} tasks deferred)"
                )
                self.memory_service._update_q_max()

            # 7. After epoch: backward-pass Bellman TD + flush (memq epoch mode)
            if self.algorithm.lower() == "memq" and self.memq_update_mode == "epoch":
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
                    f"[MemQ] Flushed {len(memq_results)} Q-value updates for epoch {epoch_num}"
                )
                self.memory_service.reset_traces(keep_eligibility=True)

                # Update max Q for max-scaling normalization in next epoch's retrievals
                self.memory_service._update_q_max()

                # Log TD_Error to TensorBoard (after backward pass computed it)
                self.writer.add_scalar(
                    "Train/TD_Error",
                    epoch_td_error_sq / epoch_td_error_count if epoch_td_error_count > 0 else 0.0,
                    epoch_num,
                )

            # 8. After epoch: mem2skill consolidation
            m2s_cfg = getattr(self.memory_service, "_mem2skill_config", None)
            if m2s_cfg is not None and getattr(m2s_cfg, "enabled", False):
                new_skills = self.memory_service.consolidate_skills(epoch=epoch_num)
                self.memory_service.save_mem2skill_report(
                    str(self.ck_dir), epoch=epoch_num
                )

            # Save checkpoint
            ckpt_meta = self.memory_service.save_checkpoint_snapshot(
                self.ck_dir, ckpt_id=epoch_num
            )
            logger.info(f"Saved checkpoint: {ckpt_meta}")
            vpi_snapshot = None
            if self.vpi_controller is not None:
                vpi_snapshot = self.vpi_controller.save_snapshot(epoch_num)
                logger.info("Saved VPI critic snapshot: %s", vpi_snapshot)

            # Save runner metrics (cumulative success IDs + session partials) alongside checkpoint
            snapshot_dir = os.path.join(str(self.ck_dir), "snapshot", str(epoch_num))
            self._save_runner_metrics(snapshot_dir, all_session_partials)
            self._commit_epoch_checkpoint(epoch_num, vpi_snapshot)

            # Save cumulative metric.json (overwrites each epoch)
            self._save_metric_json(all_session_partials, epoch_num)

            # Log token usage for epoch
            self._log_token_usage(epoch_num)
            self._check_memory_usage(f"After epoch {epoch_num}")

            # Periodic evaluation
            if self.mode != "test":
                if self.valid_interval > 0 and epoch_num % self.valid_interval == 0:
                    if self.valid_dataset:
                        self._evaluate(self.valid_dataset, "Validation", epoch_num)
                    else:
                        logger.info(
                            f"Validation evaluation skipped (no validation dataset)"
                        )

        # Save LLB-compatible metric.json
        self._save_metric_json(all_session_partials)

        # Final analysis
        self._analyze_and_report_results()

        # Close TensorBoard writer
        self.writer.close()
        logger.info("\nTraining completed!")

    # Removed _update_memory_from_trajectories - now using add_memories() directly in run()

    def _save_metric_json(
        self,
        session_partials: List[SessionMetricCalculationPartial],
        epoch_num: Optional[int] = None,
    ) -> None:
        """Compute and save LLB-compatible metric.json.

        Called after each epoch with cumulative stats (overwrites each time)
        and once more at the end of training.
        """
        if not session_partials:
            logger.warning("No sessions collected — skipping metric.json")
            return

        overall_metric = LLBTask._calculate_overall_metric(session_partials)
        metric_dict = {
            "overall": overall_metric,
            "sessions_counted": len(session_partials),
        }
        if epoch_num is not None:
            metric_dict["through_epoch"] = epoch_num

        metric_path = self.ck_dir / "metric.json"
        metric_path.parent.mkdir(parents=True, exist_ok=True)
        with open(metric_path, "w") as f:
            json.dump(metric_dict, f, indent=2)
        logger.info(
            f"LLB metric saved to {metric_path} (cumulative through epoch {epoch_num})"
        )

    def _save_runner_metrics(
        self, snapshot_dir: str, all_session_partials: List[SessionMetricCalculationPartial]
    ) -> None:
        """Persist cumulative success tracking alongside checkpoint snapshot."""
        payload = {
            "cum_success_ids": sorted(self._cum_success_ids),
            "all_session_partials": [
                sp.model_dump(mode="json") for sp in all_session_partials
            ],
            "results_log": list(self.results_log),
            "compatibility_state": {
                "episode_count": self._compat_episode_count,
                "transition_count": self._compat_transition_count,
                "correct_history": self._compat_correct_history,
                "reward_history": self._compat_reward_history,
                "retrieval_counts": self._compat_retrieval_counts,
                "memory_written": self._compat_memory_written,
            },
            "resume_contract": self._resume_contract(),
        }
        path = os.path.join(snapshot_dir, "runner_metrics.json")
        tmp_path = path + ".tmp"
        with open(tmp_path, "w") as f:
            json.dump(payload, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
        logger.info(
            f"Saved runner metrics: {len(self._cum_success_ids)} cum_success_ids, "
            f"{len(all_session_partials)} session_partials"
        )

    def _load_runner_metrics(self, snapshot_dir: str) -> None:
        """Restore cumulative success tracking from a checkpoint snapshot."""
        path = os.path.join(snapshot_dir, "runner_metrics.json")
        if not os.path.isfile(path):
            logger.warning(
                f"No runner_metrics.json at {snapshot_dir}, cumulative metrics will reset"
            )
            return
        with open(path) as f:
            payload = json.load(f)
        saved_contract = payload.get("resume_contract")
        if saved_contract is not None and saved_contract != self._resume_contract():
            raise ValueError(
                "Resume contract mismatch: dataset or critical experiment settings changed"
            )
        if saved_contract is None:
            logger.warning(
                "Checkpoint has no resume_contract; accepting legacy checkpoint after "
                "structural validation"
            )
        self._cum_success_ids = set(payload.get("cum_success_ids", []))
        partials = [
            SessionMetricCalculationPartial.model_validate(d)
            for d in payload.get("all_session_partials", [])
        ]
        self._prior_session_partials = partials
        self.results_log = list(payload.get("results_log", []))
        compat = payload.get("compatibility_state") or {}
        self._compat_episode_count = int(compat.get("episode_count", 0))
        self._compat_transition_count = int(compat.get("transition_count", 0))
        self._compat_correct_history = list(compat.get("correct_history", []))
        self._compat_reward_history = list(compat.get("reward_history", []))
        self._compat_retrieval_counts = list(compat.get("retrieval_counts", []))
        self._compat_memory_written = list(compat.get("memory_written", []))
        logger.info(
            f"Restored {len(self._cum_success_ids)} cum_success_ids, "
            f"{len(partials)} session_partials from checkpoint"
        )

    def _resume_contract(self) -> Dict[str, Any]:
        """Critical settings that must remain identical across a resume."""
        dataset_payload = json.dumps(
            self.dataset, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        vpi_payload: Any = None
        if self.vpi_config is not None:
            if hasattr(self.vpi_config, "model_dump"):
                vpi_payload = self.vpi_config.model_dump(mode="json")
                # This field was introduced for HealthBench after existing LLB
                # checkpoints were created. Its default preserves the legacy
                # scalar behavior, so omit it to keep old resume contracts exact.
                if vpi_payload.get("textual_feedback_mode") == "scalar_outcome":
                    vpi_payload.pop("textual_feedback_mode", None)
            else:
                vpi_payload = str(self.vpi_config)
        return {
            "schema_version": 1,
            "dataset_sha256": hashlib.sha256(dataset_payload).hexdigest(),
            "task": self.task,
            "algorithm": self.algorithm,
            "random_seed": int(self.random_seed),
            "num_epochs": int(self.num_epochs),
            "batch_size": int(self.batch_size),
            "max_steps": int(self.max_steps),
            "retrieve_k": int(self.retrieve_k),
            "llm_model": getattr(self.llm_provider, "model", None),
            "embedding_model": getattr(self.embedding_provider, "model", None),
            "train_set_ratio": float(self.train_set_ratio),
            "limit": self.limit,
            "vpi": vpi_payload,
        }

    def _write_batch_journal(
        self,
        epoch_num: int,
        mini_batch: int,
        task_ids: Sequence[Any],
        *,
        status: str,
        trajectory_count: Optional[int] = None,
    ) -> None:
        """Append a durable batch boundary record for recovery diagnostics."""
        normalized_ids = [str(task_id) for task_id in task_ids]
        payload = {
            "schema_version": 1,
            "timestamp": datetime.now().isoformat(),
            "epoch": int(epoch_num),
            "mini_batch": int(mini_batch),
            "status": str(status),
            "task_count": len(normalized_ids),
            "task_ids": normalized_ids,
            "task_ids_sha256": hashlib.sha256(
                json.dumps(normalized_ids, separators=(",", ":")).encode("utf-8")
            ).hexdigest(),
            "trajectory_count": trajectory_count,
        }
        path = Path(self.ck_dir) / "batch_journal.jsonl"
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())

    def _commit_epoch_checkpoint(self, epoch_num: int, vpi_snapshot: Any) -> None:
        """Atomically mark a multi-component epoch snapshot as resumable."""
        snapshot_dir = Path(self.ck_dir) / "snapshot" / str(epoch_num)
        payload = {
            "schema_version": 1,
            "epoch": int(epoch_num),
            "created_at": datetime.now().isoformat(),
            "memory_snapshot": str(snapshot_dir),
            "vpi_snapshot": str(vpi_snapshot) if vpi_snapshot is not None else None,
            "resume_contract": self._resume_contract(),
        }
        marker = snapshot_dir / "COMMITTED.json"
        tmp_marker = marker.with_suffix(".json.tmp")
        tmp_marker.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        os.replace(tmp_marker, marker)
        logger.info("Committed resumable epoch checkpoint: %s", marker)

    def _save_checkpoint(self, epoch_idx: int):
        """Save memory checkpoint.

        Args:
            epoch_idx: Current epoch index
        """
        try:
            ckpt_path = self.ck_dir / f"epoch_{epoch_idx}.pkl"
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            self.memory_service.save_checkpoint_snapshot(str(ckpt_path))
            logger.info(f"Saved checkpoint to {ckpt_path}")
        except Exception as e:
            logger.error(f"Failed to save checkpoint: {e}", exc_info=True)
