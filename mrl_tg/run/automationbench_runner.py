"""MemRL/MemQ training loop over AutomationBench."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import shutil
import subprocess
import time
import uuid
from collections import Counter, OrderedDict
from datetime import datetime
from pathlib import Path
from typing import Any

from automationbench.rubric import create_rubric
from automationbench.runner import AutomationBenchEnv
from datasets import Dataset
from verifiers.types import ClientConfig

from mrl_tg.automationbench_eval.adapter import (
    MemQRetryingOpenAIChatClient,
    build_task_description,
    is_aborted_output,
    load_public_split_manifest,
    serialize_trajectory,
    split_public_datasets,
)
from mrl_tg.automationbench_eval.reflection_diagnostics import (
    build_reflection_diagnostics,
)
from mrl_tg.run.memory_quality import MemoryQualityTracker
from mrl_tg.run.tb_utils import init_metric_writer

logger = logging.getLogger(__name__)


def _sanitized_metric_config(config: Any) -> dict[str, Any]:
    payload = config.model_dump(mode="json")

    def scrub(value: Any) -> Any:
        if isinstance(value, dict):
            return {
                key: (
                    "***REDACTED***"
                    if any(
                        token in key.lower()
                        for token in ("api_key", "secret", "password")
                    )
                    else scrub(child)
                )
                for key, child in value.items()
            }
        if isinstance(value, list):
            return [scrub(child) for child in value]
        return value

    return scrub(payload)


class AutomationBenchRunner:
    """Run deterministic AutomationBench splits with MemRL or MemQ learning."""

    def __init__(
        self,
        *,
        memory_service: Any,
        config: Any,
        output_dir: str | Path,
    ) -> None:
        self.memory_service = memory_service
        self.config = config
        self.exp = config.experiment
        self.ab = config.automationbench
        self.rl = config.rl_config
        self.algorithm = str(self.exp.algorithm).lower()
        if self.algorithm not in {
            "memp",
            "memrl",
            "memrl_textgrad",
            "memrl_textgrad_rerank",
            "memq",
            "rag",
            "self_rag",
            "vpi",
        }:
            raise ValueError(
                "AutomationBench runner supports memp, memrl, memrl_textgrad, "
                "memrl_textgrad_rerank, memq, rag, self_rag, and vpi"
            )
        self.uses_memrl = self.algorithm in {
            "memrl",
            "memrl_textgrad",
            "memrl_textgrad_rerank",
        }
        self.uses_numeric_q = self.algorithm in {"memrl", "memrl_textgrad"}
        self.uses_textgrad = self.algorithm in {
            "vpi",
            "memrl_textgrad",
            "memrl_textgrad_rerank",
        }
        if bool(self.ab.memrl_q_guide_enabled):
            guide_invariants = {
                "experiment.algorithm": self.algorithm in {
                    "memrl",
                    "memrl_textgrad",
                },
                "experiment.enable_value_driven": bool(
                    self.exp.enable_value_driven
                ),
                "rl_config.weight_q": float(self.rl.weight_q) > 0.0,
                "automationbench.memrl_actor_positive_memory_only": not bool(
                    self.ab.memrl_actor_positive_memory_only
                ),
                "candidate_k>=topk": int(self.ab.memrl_q_guide_candidate_k)
                >= int(self.ab.memrl_q_guide_topk),
            }
            invalid = [name for name, valid in guide_invariants.items() if not valid]
            if invalid:
                raise ValueError(
                    "AutomationBench MemRL-Q guide invariant violation: "
                    + ", ".join(invalid)
                )
        if self.algorithm == "memp":
            memp_invariants = {
                "memory.build_strategy": self.config.memory.build_strategy
                == "proceduralization",
                "memory.retrieve_strategy": self.config.memory.retrieve_strategy
                == "query",
                "memory.update_strategy": self.config.memory.update_strategy
                == "adjustment",
                "experiment.enable_value_driven": not self.exp.enable_value_driven,
                "rl_config.weight_q": float(self.rl.weight_q) == 0.0,
            }
            invalid = [name for name, valid in memp_invariants.items() if not valid]
            if invalid:
                raise ValueError("MemP invariant violation: " + ", ".join(invalid))
        if self.algorithm == "memrl_textgrad":
            hybrid_invariants = {
                "memory.build_strategy": self.config.memory.build_strategy
                == "trajectory",
                "memory.retrieve_strategy": self.config.memory.retrieve_strategy
                == "query",
                "memory.update_strategy": self.config.memory.update_strategy
                == "vanilla",
                "experiment.enable_value_driven": bool(
                    self.exp.enable_value_driven
                ),
                "rl_config.weight_q": float(self.rl.weight_q) > 0.0,
                "automationbench.memrl_q_guide_enabled": bool(
                    self.ab.memrl_q_guide_enabled
                ),
                "vpi.automationbench_unified_textgrad_update": bool(
                    self.config.vpi.automationbench_unified_textgrad_update
                ),
                "vpi.automationbench_write_qtext_memory": bool(
                    self.config.vpi.automationbench_write_qtext_memory
                ),
            }
            invalid = [
                name for name, valid in hybrid_invariants.items() if not valid
            ]
            if invalid:
                raise ValueError(
                    "MemRL+TextGrad invariant violation: " + ", ".join(invalid)
                )
        if self.algorithm == "memrl_textgrad_rerank":
            rerank_invariants = {
                "memory.build_strategy": self.config.memory.build_strategy
                == "trajectory",
                "memory.retrieve_strategy": self.config.memory.retrieve_strategy
                == "query",
                "memory.update_strategy": self.config.memory.update_strategy
                == "vanilla",
                "experiment.enable_value_driven": not self.exp.enable_value_driven,
                "experiment.strip_success_trajectory": not bool(
                    self.exp.strip_success_trajectory
                ),
                "rl_config.weight_q": float(self.rl.weight_q) == 0.0,
                "vpi.automationbench_unified_textgrad_update": bool(
                    self.config.vpi.automationbench_unified_textgrad_update
                ),
                "vpi.automationbench_actor_positive_memory_only": bool(
                    not self.config.vpi.automationbench_actor_positive_memory_only
                ),
                "vpi.automationbench_textual_live_retrieval": bool(
                    self.config.vpi.automationbench_textual_live_retrieval
                ),
                "vpi.automationbench_write_qtext_memory": bool(
                    self.config.vpi.automationbench_write_qtext_memory
                ),
                "vpi.textual_reeval_at_epoch_end": bool(
                    self.config.vpi.textual_reeval_at_epoch_end
                ),
                "vpi.reeval_enabled": bool(self.config.vpi.reeval_enabled),
            }
            invalid = [
                name for name, valid in rerank_invariants.items() if not valid
            ]
            if invalid:
                raise ValueError(
                    "AutomationBench TextGrad-rerank invariant violation: "
                    + ", ".join(invalid)
                )
        if self.algorithm in {"rag", "self_rag"}:
            rag_invariants = {
                "memory.build_strategy": self.config.memory.build_strategy
                == "trajectory",
                "memory.update_strategy": self.config.memory.update_strategy
                == "vanilla",
                "experiment.enable_value_driven": not self.exp.enable_value_driven,
                "rl_config.weight_q": float(self.rl.weight_q) == 0.0,
            }
            invalid = [name for name, valid in rag_invariants.items() if not valid]
            if invalid:
                raise ValueError(
                    f"{self.algorithm} invariant violation: " + ", ".join(invalid)
                )
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.memory_quality = MemoryQualityTracker(
            self.output_dir / "memory_quality_state.json"
        )
        self.memid_pair: OrderedDict[str, list[str]] = OrderedDict()
        if self.config.memory.load_from_checkpoint:
            self._restore_provenance(self.config.memory.checkpoint_path)
        self.memory_service.set_memid_pair(self.memid_pair)
        if self.ab.split_manifest_path:
            split_result = load_public_split_manifest(
                self.ab.domains,
                self.ab.split_manifest_path,
                self.ab.max_train_tasks,
                self.ab.max_eval_tasks,
            )
        else:
            split_result = split_public_datasets(
                self.ab.domains,
                self.ab.train_ratio,
                int(self.exp.random_seed or 42),
                self.ab.max_train_tasks,
                self.ab.max_eval_tasks,
            )
        self.train_dataset, self.eval_dataset, self.split_manifest = split_result
        (self.output_dir / "split_manifest.json").write_text(
            json.dumps(self.split_manifest, indent=2), encoding="utf-8"
        )
        (
            self.writer,
            self.logger_destination,
            self.metric_backend,
        ) = init_metric_writer(
            self.output_dir / "metrics",
            backend=str(getattr(self.exp, "logger", "tensorboard")),
            experiment_name=str(self.exp.experiment_name),
            config=_sanitized_metric_config(self.config),
            swanlab_project=str(self.exp.swanlab_project),
            swanlab_workspace=self.exp.swanlab_workspace,
            swanlab_mode=str(self.exp.swanlab_mode),
            swanlab_run_id=self.exp.swanlab_run_id,
            swanlab_resume=str(self.exp.swanlab_resume),
        )
        self._previous_provider_usage: dict[str, int] = {}
        self._memrl_q_updates_epoch = 0
        self.client = MemQRetryingOpenAIChatClient(
            ClientConfig(
                api_key_var=self.ab.actor_api_key_env,
                api_base_url=self.config.llm.base_url,
                timeout=self.ab.call_timeout,
                max_retries=0,
                extra_headers={},
            ),
            memory_service=self.memory_service,
            retrieve_k=self.config.memory.k_retrieve,
            sim_threshold=self.rl.sim_threshold,
            strip_success_trajectory=self.exp.strip_success_trajectory,
            call_max_attempts=self.ab.call_max_attempts,
            call_retry_max_delay=self.ab.call_retry_max_delay,
            actor_requests_per_minute=self.ab.actor_requests_per_minute,
            algorithm=self.algorithm,
            self_rag_llm_provider=self.memory_service.llm_provider,
            self_rag_threshold=float(getattr(self.rl, "tau", 0.5)),
            self_rag_planner_max_tokens=int(
                getattr(self.exp, "self_rag_planner_max_tokens", 4096)
            ),
            self_rag_reranker_max_tokens=int(
                getattr(self.exp, "self_rag_reranker_max_tokens", 8192)
            ),
            self_rag_max_retries=int(
                getattr(self.exp, "self_rag_max_retries", 1)
            ),
            textual_rerank_candidate_k=int(
                getattr(self.config.vpi, "textual_rerank_candidate_k", 8)
            ),
            textual_rerank_k=int(
                getattr(self.config.vpi, "textual_rerank_k", 3)
            ),
            textual_task_dedup=bool(getattr(
                self.config.vpi,
                "automationbench_textual_task_dedup",
                True,
            )),
            memrl_q_guide_enabled=bool(self.ab.memrl_q_guide_enabled),
            memrl_q_guide_candidate_k=int(self.ab.memrl_q_guide_candidate_k),
            memrl_q_guide_topk=int(self.ab.memrl_q_guide_topk),
            memrl_q_guide_task_dedup=bool(
                self.ab.memrl_q_guide_task_dedup
            ),
            textgrad_actor_include_trajectory=bool(getattr(
                self.config.vpi,
                "automationbench_actor_include_trajectory",
                False,
            )),
            actor_include_partial_credit=bool(
                self.ab.actor_include_partial_credit
            ),
            actor_include_benchmark_assertions=bool(getattr(
                self.config.vpi,
                "automationbench_actor_include_assertions",
                False,
            )),
        )
        self.vpi = None
        self._vpi_batch_stats: list[dict[str, Any]] = []
        if self.uses_textgrad:
            from mrl_tg import VPIController

            routing_rows = [dict(row) for row in self.train_dataset]
            self.vpi = VPIController(
                memory_service=self.memory_service,
                llm_provider=self.memory_service.llm_provider,
                embedding_provider=self.memory_service.embedding_provider,
                routing_queries=[build_task_description(row) for row in routing_rows],
                routing_task_ids=[self._task_name(row) for row in routing_rows],
                config=self.config.vpi,
                state_dir=self.output_dir / "vpi",
                seed=int(self.exp.random_seed or 42),
                resume_path=getattr(self.exp, "vpi_resume_path", None),
                source_benchmark="automationbench",
            )
            self.client.vpi_controller = self.vpi

    @staticmethod
    def _resolve_snapshot_dir(checkpoint_path: str | Path) -> Path:
        path = Path(checkpoint_path)
        if (path / "snapshot_meta.json").is_file():
            return path
        numeric = sorted(
            (item for item in path.iterdir() if item.is_dir() and item.name.isdigit()),
            key=lambda item: int(item.name),
        )
        if not numeric:
            raise ValueError(f"No checkpoint snapshot found under {path}")
        return numeric[-1]

    def _restore_provenance(self, checkpoint_path: str | Path) -> None:
        snapshot_dir = self._resolve_snapshot_dir(checkpoint_path)
        path = snapshot_dir / "memid_pair.json"
        if not path.is_file():
            raise ValueError(
                "AutomationBench continuation requires provenance checkpoint: "
                f"{path}"
            )
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or any(
            not isinstance(parents, list) for parents in payload.values()
        ):
            raise ValueError(f"Invalid provenance checkpoint: {path}")
        known_ids = {
            str(item.get("id")) for item in self.memory_service._store.get_all()
        }
        unknown = {
            str(value)
            for child, parents in payload.items()
            for value in [child, *parents]
            if str(value) not in known_ids
        }
        if unknown:
            raise ValueError(
                f"Provenance checkpoint references unknown memories: {sorted(unknown)[:5]}"
            )
        self.memid_pair.update(
            (str(child), [str(parent) for parent in parents])
            for child, parents in payload.items()
        )
        logger.info(
            "Restored provenance DAG: children=%d edges=%d from %s",
            len(self.memid_pair),
            sum(len(value) for value in self.memid_pair.values()),
            path,
        )

    def _save_provenance(self, epoch: int) -> None:
        path = (
            self.output_dir
            / "checkpoints"
            / "snapshot"
            / str(epoch)
            / "memid_pair.json"
        )
        path.write_text(
            json.dumps(self.memid_pair, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def _environment(self, dataset: Dataset) -> AutomationBenchEnv:
        return AutomationBenchEnv(
            dataset=dataset,
            rubric=create_rubric(),
            max_turns=self.exp.max_steps,
            toolset=self.ab.toolset,
            search_top_k=self.ab.search_top_k,
        )

    async def _evaluate_once(self, dataset: Dataset) -> list[dict[str, Any]]:
        env = self._environment(dataset)
        result = await env.evaluate(
            client=self.client,
            model=self.config.llm.model,
            sampling_args={
                "temperature": self.config.llm.temperature,
                "max_tokens": self.config.llm.max_tokens,
            },
            num_examples=-1,
            rollouts_per_example=1,
            max_concurrent=min(self.ab.max_concurrent, len(dataset)),
            state_columns=[
                "_usage",
                "_debug",
                "_assertion_results",
                "_end_state",
                "_perf",
                "_task_contract_schema",
                "_task_contract_sha256",
                "_memq_task_description",
                "_memq_retrieved_ids",
                "_memq_retrieval_records",
                "_memq_context",
                "_self_rag",
                "_textual_q_rerank",
            ],
        )
        return list(result["outputs"])

    async def _evaluate_with_retries(self, dataset: Dataset) -> list[dict[str, Any]]:
        last_error: Exception | None = None
        for attempt in range(self.ab.max_task_retries + 1):
            try:
                outputs = await self._evaluate_once(dataset)
                break
            except Exception as error:  # batch-level infrastructure failure
                last_error = error
                if attempt >= self.ab.max_task_retries:
                    raise
                delay = self.ab.task_retry_backoff * (2**attempt)
                logger.warning(
                    "AutomationBench batch aborted (%s); retry %d/%d in %.1fs",
                    type(error).__name__,
                    attempt + 1,
                    self.ab.max_task_retries,
                    delay,
                )
                await asyncio.sleep(delay)
        else:
            raise RuntimeError(
                "AutomationBench batch retry loop exhausted"
            ) from last_error

        # Concurrent evaluation does not guarantee output order. Resolve retry rows
        # by task identity so an aborted output can never be replaced by another task.
        dataset_indices_by_task: dict[str, list[int]] = {}
        for dataset_index, row in enumerate(dataset):
            dataset_indices_by_task.setdefault(
                self._task_name(dict(row)), []
            ).append(dataset_index)

        # Retry only infrastructure-aborted tasks. A legitimate score of zero is final.
        for index, output in enumerate(outputs):
            if not is_aborted_output(output, self.exp.max_steps):
                output["_memq_aborted"] = False
                continue
            task_name = self._task_name(output)
            source_indices = dataset_indices_by_task.get(task_name, [])
            if len(source_indices) != 1:
                raise RuntimeError(
                    "AutomationBench task retry requires one unique dataset row: "
                    f"task={task_name!r}, matches={source_indices}"
                )
            source_index = source_indices[0]
            replacement = output
            for attempt in range(self.ab.max_task_retries):
                delay = self.ab.task_retry_backoff * (2**attempt)
                logger.warning(
                    "Retrying aborted task task=%s dataset_index=%d in %.1fs",
                    task_name,
                    source_index,
                    delay,
                )
                await asyncio.sleep(delay)
                candidate = (
                    await self._evaluate_once(dataset.select([source_index]))
                )[0]
                candidate_task_name = self._task_name(candidate)
                if candidate_task_name != task_name:
                    raise RuntimeError(
                        "AutomationBench task retry returned the wrong task: "
                        f"expected={task_name!r}, observed={candidate_task_name!r}"
                    )
                replacement = candidate
                if not is_aborted_output(candidate, self.exp.max_steps):
                    break
            replacement["_memq_aborted"] = is_aborted_output(
                replacement, self.exp.max_steps
            )
            outputs[index] = replacement
        return outputs

    @staticmethod
    def _success(output: dict[str, Any]) -> bool:
        metrics = output.get("metrics") or {}
        return float(metrics.get("task_completed_correctly", 0.0)) == 1.0

    @staticmethod
    def _task_name(output: dict[str, Any]) -> str:
        info = output.get("info") or {}
        if isinstance(info, str):
            info = json.loads(info)
        return str(info.get("task_name") or output.get("example_id") or "unknown")

    def _validate_complete_outputs(
        self,
        outputs: list[dict[str, Any]],
        dataset: Dataset,
        *,
        phase: str,
    ) -> None:
        """Reject missing, duplicate, or unexpected task outputs before commit."""
        expected = Counter(self._task_name(dict(row)) for row in dataset)
        observed = Counter(self._task_name(output) for output in outputs)
        if expected == observed:
            return
        missing = sorted((expected - observed).elements())
        unexpected = sorted((observed - expected).elements())
        raise RuntimeError(
            f"AutomationBench {phase} output contract failed: "
            f"expected={sum(expected.values())}, observed={sum(observed.values())}, "
            f"missing={missing[:10]}, unexpected_or_duplicate={unexpected[:10]}"
        )

    def _reflection_diagnostics(self, output: dict[str, Any]) -> dict[str, Any]:
        mode = str(
            getattr(getattr(self, "ab", None), "reflection_diagnostics_mode", "off")
        ).lower()
        if mode == "off":
            return {}
        return build_reflection_diagnostics(
            output=output,
            max_steps=int(getattr(getattr(self, "exp", None), "max_steps", 0)),
            include_benchmark_assertions=mode == "verifier",
        )

    def _uses_partial_credit_q(self) -> bool:
        configured = getattr(self.ab, "memrl_partial_credit_q_enabled", None)
        if configured is not None:
            return bool(configured)
        return bool(getattr(self.ab, "memrl_q_guide_enabled", False))

    def _fingerprint(self) -> str:
        memories = []
        for item in self.memory_service._store.get_all():
            metadata = item.get("metadata") or {}
            memories.append(
                {
                    "id": item.get("id"),
                    "memory": item.get("memory"),
                    # Retrieval may update diagnostic/cache fields such as
                    # last_used_at or q_max. Only learning state belongs in
                    # the held-out immutability fingerprint.
                    "learning_metadata": {
                        key: metadata.get(key)
                        for key in (
                            "success",
                            "q_value",
                            "q_visits",
                            "q_updated_at",
                            "reward_ma",
                        )
                    },
                }
            )
        payload = {
            "memories": sorted(memories, key=lambda item: str(item.get("id"))),
            "dag": {key: list(value) for key, value in self.memid_pair.items()},
        }
        if self.vpi is not None:
            payload["vpi_critics"] = {
                str(region_id): {
                    "version": critic.version,
                    "criterion": str(critic.criterion.value),
                }
                for region_id, critic in self.vpi.critics.items()
            }
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
        ).hexdigest()

    @staticmethod
    def _git_commit() -> str | None:
        try:
            root = Path(__file__).resolve().parents[2]
            return subprocess.check_output(
                ["git", "rev-parse", "HEAD"],
                cwd=root,
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
        except (OSError, subprocess.SubprocessError):
            # The lean experiment image intentionally omits the git binary.
            # Launchers must pass the resolved host commit explicitly so the
            # result provenance remains complete inside that container.
            return os.environ.get("MRL_TG_GIT_COMMIT") or None

    def _log_metrics(
        self, prefix: str, metrics: dict[str, Any], step: int
    ) -> None:
        payload: dict[str, float] = {}
        for key in (
            "pass_rate",
            "question_accuracy",
            "competition_accuracy",
            "average_steps",
            "average_steps_on_success",
            "success_conditioned_step_efficiency",
            "avg_partial_credit",
            "assertion_pass_rate",
            "assertion_count",
            "aborted",
            "memory_count",
            "provenance_edges",
            "td_count",
            "td_error",
            "q_updates",
            "q_value_count",
            "q_mean",
            "q_std",
            "q_min",
            "q_max",
            "elapsed_seconds",
            "actor_input_tokens",
            "actor_output_tokens",
            "actor_total_tokens",
            "actor_model_calls",
            "textual_rerank_attempted",
            "textual_rerank_selected",
            "memory_prompt_tokens_cumulative",
            "memory_completion_tokens_cumulative",
            "memory_total_tokens_cumulative",
            "embedding_total_tokens_cumulative",
            "memory_requests_delta",
            "memory_prompt_tokens_delta",
            "memory_completion_tokens_delta",
            "memory_total_tokens_delta",
            "embedding_total_tokens_delta",
        ):
            value = metrics.get(key)
            if isinstance(value, (int, float)):
                payload[f"{prefix}/{key}"] = float(value)
        canonical_prefix = "Train" if prefix == "train" else "Evaluation"
        for metric_key, canonical_key in (
            ("question_accuracy", "Question_Accuracy"),
            ("competition_accuracy", "Competition_Accuracy"),
            ("average_steps", "Average_Steps"),
            ("td_error", "TD_Error"),
        ):
            value = metrics.get(metric_key)
            if isinstance(value, (int, float)):
                payload[f"{canonical_prefix}/{canonical_key}"] = float(value)
        memory_quality = metrics.get("memory_quality") or {}
        if isinstance(memory_quality, dict):
            for section, section_metrics in memory_quality.items():
                if not isinstance(section_metrics, dict):
                    continue
                for metric_name, value in section_metrics.items():
                    if isinstance(value, (int, float)):
                        payload[
                            f"{canonical_prefix}/MemoryQuality/"
                            f"{section}/{metric_name}"
                        ] = float(value)
        role_usage = metrics.get("memory_usage_by_role") or {}
        if isinstance(role_usage, dict):
            for role, values in role_usage.items():
                if not isinstance(values, dict):
                    continue
                for name, value in values.items():
                    if isinstance(value, (int, float)):
                        payload[f"{prefix}/tokens/{role}/{name}"] = float(value)
        actor_api = metrics.get("actor_api") or {}
        if isinstance(actor_api, dict):
            for name, value in actor_api.items():
                if isinstance(value, (int, float)):
                    payload[f"{prefix}/api/{name}"] = float(value)
        if hasattr(self.writer, "add_scalars"):
            self.writer.add_scalars(payload, step)
        else:
            for name, value in payload.items():
                self.writer.add_scalar(name, value, step)

    @staticmethod
    def _steps(output: dict[str, Any]) -> int:
        perf = output.get("_perf") or {}
        model_calls = perf.get("model_calls")
        if isinstance(model_calls, (int, float)):
            return int(model_calls)
        return sum(
            1
            for message in list(output.get("completion") or [])
            if getattr(message, "role", None) == "assistant"
            or (isinstance(message, dict) and message.get("role") == "assistant")
        )

    def _write_outputs(
        self, path: Path, outputs: list[dict[str, Any]], *, phase: str, epoch: int
    ) -> dict[str, Any]:
        path.parent.mkdir(parents=True, exist_ok=True)
        passed = 0
        partial = 0.0
        aborted = 0
        actor_input_tokens = 0
        actor_output_tokens = 0
        total_steps = 0
        successful_steps = 0
        textual_rerank_attempted = 0
        textual_rerank_selected = 0
        assertion_passed = 0
        assertion_total = 0
        domain_stats: dict[str, list[int]] = {}
        with path.open("w", encoding="utf-8") as stream:
            for output in outputs:
                success = self._success(output)
                passed += int(success)
                partial += float(output.get("reward", 0.0) or 0.0)
                aborted += int(bool(output.get("_memq_aborted")))
                usage = output.get("_usage") or {}
                actor_input_tokens += int(
                    usage.get("input_tokens", usage.get("prompt_tokens", 0)) or 0
                )
                actor_output_tokens += int(
                    usage.get("output_tokens", usage.get("completion_tokens", 0)) or 0
                )
                steps = self._steps(output)
                total_steps += steps
                if success:
                    successful_steps += steps
                domain = self._task_name(output).split(".", 1)[0]
                domain_stats.setdefault(domain, []).append(int(success))
                textual_rerank = output.get("_textual_q_rerank")
                if isinstance(textual_rerank, dict):
                    textual_rerank_attempted += 1
                    textual_rerank_selected += int(
                        textual_rerank.get("selected", 0) or 0
                    )
                diagnostics = self._reflection_diagnostics(output)
                for assertion in diagnostics.get("benchmark_assertions") or []:
                    if not isinstance(assertion, dict) or assertion.get("excluded"):
                        continue
                    assertion_total += 1
                    assertion_passed += int(bool(assertion.get("passed")))
                record = {
                    "phase": phase,
                    "epoch": epoch,
                    "task": self._task_name(output),
                    "task_completed_correctly": int(success),
                    "partial_credit": float(output.get("reward", 0.0) or 0.0),
                    "aborted": bool(output.get("_memq_aborted")),
                    "retrieved_memory_ids": output.get("_memq_retrieved_ids") or [],
                    "retrieval_records": output.get("_memq_retrieval_records") or [],
                    "task_contract_sha256": output.get("_task_contract_sha256"),
                    "usage": output.get("_usage"),
                    "perf": output.get("_perf"),
                    "steps": steps,
                    "domain": domain,
                    "self_rag": output.get("_self_rag"),
                    "textual_q_rerank": textual_rerank,
                    "reflection_diagnostics": diagnostics,
                    "trajectory": serialize_trajectory(output),
                }
                stream.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
        total = len(outputs)
        domain_accuracy = {
            domain: sum(values) / len(values)
            for domain, values in sorted(domain_stats.items())
        }
        competition_accuracy = (
            sum(domain_accuracy.values()) / len(domain_accuracy)
            if domain_accuracy
            else 0.0
        )
        max_steps = int(
            getattr(getattr(self, "exp", None), "max_steps", 0) or 0
        )
        return {
            "total": total,
            "passed": passed,
            "pass_rate": passed / total if total else 0.0,
            "question_accuracy": passed / total if total else 0.0,
            "competition_accuracy": competition_accuracy,
            "average_steps": total_steps / total if total else 0.0,
            "average_steps_on_success": (
                successful_steps / passed if passed else None
            ),
            "success_conditioned_step_efficiency": (
                max(
                    0.0,
                    min(
                        1.0,
                        1.0
                        - successful_steps
                        / (passed * max_steps),
                    ),
                )
                if passed and max_steps > 0
                else None
            ),
            "domain_accuracy": domain_accuracy,
            "avg_partial_credit": partial / total if total else 0.0,
            "aborted": aborted,
            "actor_input_tokens": actor_input_tokens,
            "actor_output_tokens": actor_output_tokens,
            "actor_total_tokens": actor_input_tokens + actor_output_tokens,
            "actor_model_calls": total_steps,
            "assertion_pass_rate": (
                assertion_passed / assertion_total if assertion_total else None
            ),
            "assertion_count": assertion_total,
            "textual_rerank_attempted": textual_rerank_attempted,
            "textual_rerank_selected": textual_rerank_selected,
        }

    def _provider_usage_metrics(self) -> dict[str, Any]:
        llm_usage = self.memory_service.llm_provider.get_token_usage()
        embedding_usage = self.memory_service.embedding_provider.get_token_usage()
        current = {
            "memory_requests_cumulative": int(
                getattr(self.memory_service.llm_provider, "total_requests", 0) or 0
            ),
            "memory_prompt_tokens_cumulative": int(
                llm_usage.get("prompt_tokens", 0) or 0
            ),
            "memory_completion_tokens_cumulative": int(
                llm_usage.get("completion_tokens", 0) or 0
            ),
            "memory_total_tokens_cumulative": int(
                llm_usage.get("total_tokens", 0) or 0
            ),
            "embedding_total_tokens_cumulative": int(
                embedding_usage.get("total_tokens", 0) or 0
            ),
        }
        for key, value in list(current.items()):
            previous = int(self._previous_provider_usage.get(key, 0))
            delta_key = key.replace("_cumulative", "_delta")
            current[delta_key] = max(0, int(value) - previous)
            self._previous_provider_usage[key] = int(value)
        role_snapshot = getattr(
            self.memory_service.llm_provider,
            "usage_by_role_snapshot",
            lambda: {},
        )()
        role_deltas: dict[str, dict[str, int]] = {}
        for role, values in role_snapshot.items():
            clean_role = str(role).replace("/", "_")
            role_deltas[clean_role] = {}
            for name, value in values.items():
                state_key = f"role:{clean_role}:{name}"
                previous = int(self._previous_provider_usage.get(state_key, 0))
                role_deltas[clean_role][name] = max(0, int(value) - previous)
                self._previous_provider_usage[state_key] = int(value)
        current["memory_usage_by_role"] = role_deltas
        api_snapshot = getattr(self.client, "api_metrics_snapshot", lambda: {})()
        actor_api_deltas: dict[str, int] = {}
        for name, value in api_snapshot.items():
            state_key = f"actor_api:{name}"
            previous = int(self._previous_provider_usage.get(state_key, 0))
            actor_api_deltas[str(name)] = max(0, int(value) - previous)
            self._previous_provider_usage[state_key] = int(value)
        current["actor_api"] = actor_api_deltas
        return current

    def _q_value_metrics(self) -> dict[str, float | int | None]:
        values: list[float] = []
        store = getattr(self.memory_service, "_store", None)
        if hasattr(store, "get_all"):
            items = store.get_all()
        elif isinstance(store, dict):
            items = store.values()
        else:
            items = []
        for item in items:
            if not isinstance(item, dict):
                continue
            metadata = dict(item.get("metadata") or {})
            value = metadata.get("q_value")
            if isinstance(value, (int, float)):
                values.append(float(value))
        if not values:
            return {"q_value_count": 0, "q_mean": None, "q_std": None}
        mean = sum(values) / len(values)
        variance = sum((value - mean) ** 2 for value in values) / len(values)
        return {
            "q_value_count": len(values),
            "q_mean": mean,
            "q_std": variance**0.5,
            "q_min": min(values),
            "q_max": max(values),
        }

    async def _run_dataset(self, dataset: Dataset) -> list[dict[str, Any]]:
        outputs: list[dict[str, Any]] = []
        batch_size = max(1, int(self.exp.batch_size))
        for start in range(0, len(dataset), batch_size):
            batch = dataset.select(range(start, min(start + batch_size, len(dataset))))
            outputs.extend(await self._evaluate_with_retries(batch))
        return outputs

    def _learn_batch(
        self, outputs: list[dict[str, Any]], epoch: int
    ) -> list[dict[str, Any]]:
        uses_textgrad = bool(
            getattr(
                self,
                "uses_textgrad",
                self.algorithm in {
                    "vpi",
                    "memrl_textgrad",
                    "memrl_textgrad_rerank",
                },
            )
        )
        uses_memrl = bool(
            getattr(
                self,
                "uses_memrl",
                self.algorithm in {
                    "memrl",
                    "memrl_textgrad",
                    "memrl_textgrad_rerank",
                },
            )
        )
        uses_numeric_q = bool(getattr(self, "uses_numeric_q", uses_memrl))
        learnable = [output for output in outputs if not output.get("_memq_aborted")]
        if not learnable:
            return []
        successes = [float(self._success(output)) for output in learnable]
        outcome_rewards = [
            float(output.get("reward", 0.0) or 0.0) for output in learnable
        ]
        retrieved_ids = [
            [str(value) for value in (output.get("_memq_retrieved_ids") or [])]
            for output in learnable
        ]
        textual_guidance: list[str] = [""] * len(learnable)
        textgrad_trajectories: list[dict[str, Any]] = []
        direct_qtext_memory = False
        if uses_textgrad:
            if self.vpi is None:
                raise RuntimeError(
                    "TextGrad algorithm selected without a VPI controller"
                )
            textgrad_trajectories = []
            for output, memory_ids in zip(learnable, retrieved_ids, strict=True):
                reward = float(output.get("reward", 0.0) or 0.0)
                exact_success = self._success(output)
                task_id = self._task_name(output)
                public_trajectory = serialize_trajectory(output)
                diagnostics = self._reflection_diagnostics(output)
                textgrad_trajectories.append({
                    "sample_index": task_id,
                    "task_description": str(
                        output.get("_memq_task_description")
                        or build_task_description(output)
                    ),
                    "trajectory": public_trajectory,
                    "trajectory_for_critic": public_trajectory,
                    "actor_response": public_trajectory,
                    # Provenance IDs are audit-only. Memory bodies never enter
                    # the AutomationBench TextGrad evidence window.
                    "retrieved_mems": {
                        "automationbench": [
                            {"memory_id": memory_id} for memory_id in memory_ids
                        ]
                    },
                    "vpi_outcome_feedback": {
                        "raw_score": reward,
                        "clipped_score": reward,
                        "normalized_score": reward,
                        "exact_success": exact_success,
                        "reflection_diagnostics": diagnostics,
                    },
                    "success": exact_success,
                    "domain": task_id.split(".", 1)[0],
                    "subdomain": task_id,
                    "vpi_memory_id": str(uuid.uuid5(
                        uuid.NAMESPACE_URL,
                        f"automationbench-vpi:{epoch}:{task_id}",
                    )),
                })
            qtext_results, stats = self.vpi.process_batch(
                textgrad_trajectories, epoch=epoch
            )
            self._vpi_batch_stats.append(dict(stats))
            textual_guidance = [
                str(trajectory.get("vpi_q_text") or "").strip()
                for trajectory in textgrad_trajectories
            ]
            direct_qtext_memory = bool(getattr(
                self.config.vpi,
                "automationbench_write_qtext_memory",
                True,
            ))
            if direct_qtext_memory:
                for index, (_task, memory_id) in enumerate(qtext_results):
                    if not memory_id:
                        continue
                    payload = self.memory_service._store.get(str(memory_id))
                    if payload is None:
                        continue
                    metadata = dict(payload.get("metadata") or {})
                    metadata.update({
                        "automationbench_contract": self.algorithm,
                        "reflection_diagnostics": self._reflection_diagnostics(
                            learnable[index]
                        ),
                        "actor_memory_exact_success": bool(successes[index]),
                        "actor_memory_partial_credit": outcome_rewards[index],
                    })
                    if uses_numeric_q:
                        metadata.update({
                            "q_value": float(
                                self.rl.q_init_pos
                                if successes[index]
                                else self.rl.q_init_neg
                            ),
                            "q_visits": 0,
                            "q_updated_at": datetime.now().isoformat(),
                            "reward_ma": 0.0,
                        })
                    self.memory_service._store.update(
                        str(memory_id), {"metadata": metadata}
                    )
                    self.memid_pair[str(memory_id)] = retrieved_ids[index]
                self.memory_service._update_q_max()
        if uses_numeric_q:
            raw_rewards = self._uses_partial_credit_q()
            if raw_rewards:
                q_results = self.memory_service.update_values(
                    outcome_rewards,
                    retrieved_ids,
                    rewards_are_raw=True,
                )
            else:
                q_results = self.memory_service.update_values(
                    successes,
                    retrieved_ids,
                )
            self._memrl_q_updates_epoch = int(
                getattr(self, "_memrl_q_updates_epoch", 0)
            ) + sum(
                value is not None for value in q_results.values()
            )
            self.memory_service._update_q_max()

        if self.algorithm == "vpi" or direct_qtext_memory:
            return []

        memory_indices = list(range(len(learnable)))
        if (
            self.algorithm == "memrl"
            and getattr(self.ab, "memrl_q_guide_enabled", False) is True
            and getattr(self.ab, "memrl_actor_positive_memory_only", False)
            is True
        ):
            threshold = float(self.ab.memrl_actor_memory_score_threshold)
            memory_indices = [
                index
                for index, reward in enumerate(outcome_rewards)
                if reward >= threshold
            ]
        if not memory_indices:
            return []

        task_descriptions = [
            str(learnable[index].get("_memq_task_description") or "")
            for index in memory_indices
        ]
        stored_trajectories = [
            serialize_trajectory(learnable[index]) for index in memory_indices
        ]
        metadatas = []
        for index in memory_indices:
            output = learnable[index]
            source_query = str(output.get("_memq_task_description") or "")
            source_trajectory = serialize_trajectory(output)
            q_text = textual_guidance[index]
            metadata = {
                "source_benchmark": "AutomationBench",
                "phase": "train",
                "epoch": epoch,
                "task_id": self._task_name(output),
                "success": self._success(output),
                "partial_credit_diagnostic": float(output.get("reward", 0.0) or 0.0),
                "reflection_diagnostics": self._reflection_diagnostics(output),
                "last_used_at": datetime.now().isoformat(),
            }
            if self.algorithm == "memrl":
                metadata["source_algorithm"] = (
                    "memrl_q_guide"
                    if getattr(self.ab, "memrl_q_guide_enabled", False) is True
                    else "memrl"
                )
            if self.algorithm in {
                "memrl_textgrad",
                "memrl_textgrad_rerank",
            }:
                metadata.update(
                    {
                        "source_algorithm": self.algorithm,
                        "textual_guidance": textual_guidance[index],
                        "textual_guidance_reward_blind": True,
                    }
                )
            if self.algorithm == "memrl_textgrad_rerank":
                textgrad_trajectory = textgrad_trajectories[index]
                metadata.update({
                    "full_content": q_text,
                    "textual_value": q_text,
                    "critic_value": q_text,
                    "value_format": "trajectory_q_text",
                    "vpi_source_query": source_query,
                    "vpi_source_trajectory": source_trajectory,
                    "vpi_actor_response": source_trajectory,
                    "vpi_region_id": int(
                        textgrad_trajectory.get("vpi_region_id", 0)
                    ),
                    "vpi_critic_version": int(
                        textgrad_trajectory.get("vpi_critic_version", 0)
                    ),
                    "vpi_retrieval_condition": self.vpi._q_text_condition(q_text),
                    "vpi_retrieval_embedding_text": (
                        self.vpi._trajectory_retrieval_text(
                            source_query, source_trajectory
                        )
                    ),
                    "actor_memory_partial_credit": float(
                        output.get("reward", 0.0) or 0.0
                    ),
                })
            if self.algorithm in {"memrl", "memrl_textgrad", "memq"}:
                metadata.update(
                    {
                        "q_value": float(
                            self.rl.q_init_pos
                            if self._success(output)
                            else self.rl.q_init_neg
                        ),
                        "q_visits": 0,
                        "q_updated_at": datetime.now().isoformat(),
                        "reward_ma": 0.0,
                    }
                )
            metadatas.append(metadata)
        result = self.memory_service.add_memories(
            task_descriptions=task_descriptions,
            trajectories=stored_trajectories,
            successes=[bool(successes[index]) for index in memory_indices],
            retrieved_memory_queries=[[] for _ in memory_indices],
            retrieved_memory_ids_list=[retrieved_ids[index] for index in memory_indices],
            metadatas=metadatas,
        )
        edges: list[dict[str, Any]] = []
        for index, pair in enumerate(result):
            source_index = memory_indices[index]
            mem_id = (
                pair[1] if isinstance(pair, (list, tuple)) and len(pair) > 1 else None
            )
            if mem_id and self.algorithm == "memrl_textgrad_rerank":
                payload = self.memory_service._store.get(str(mem_id))
                if payload is not None:
                    metadata = dict(payload.get("metadata") or {})
                    retrieval_text = str(
                        metadata.get("vpi_retrieval_embedding_text") or ""
                    )
                    if retrieval_text:
                        self.memory_service._store.add(
                            str(mem_id),
                            self.memory_service.embedding_provider.embed_single(
                                retrieval_text
                            ),
                            payload,
                        )
                        self.vpi._remember_raw_query_embedding(
                            task_descriptions[index]
                        )
            if mem_id and self.algorithm not in {"rag", "self_rag"}:
                self.memid_pair[str(mem_id)] = retrieved_ids[source_index]
            if self.algorithm not in {"memrl", "memrl_textgrad", "memq"}:
                continue
            edges.append(
                {
                    "reward": successes[source_index],
                    "retrieved_ids": retrieved_ids[source_index],
                    "new_mem_id": mem_id,
                }
            )
        return edges

    async def _frozen_eval(self, label: str, epoch: int) -> dict[str, Any]:
        before = self._fingerprint()
        outputs = await self._run_dataset(self.eval_dataset)
        self._validate_complete_outputs(
            outputs, self.eval_dataset, phase=f"heldout:{label}"
        )
        after = self._fingerprint()
        if before != after:
            raise RuntimeError(
                "Frozen held-out evaluation mutated memory/Q/provenance state"
            )
        metrics = self._write_outputs(
            self.output_dir / "eval" / f"{label}.jsonl",
            outputs,
            phase="eval",
            epoch=epoch,
        )
        metrics.update(self._provider_usage_metrics())
        metrics["state_fingerprint"] = before
        return metrics

    async def run_async(self) -> None:
        try:
            await self._run_async_impl()
        finally:
            self.writer.close()
            # The OpenAI/httpx client must close on the event loop that owns it.
            await self.client.close()

    async def _run_async_impl(self) -> None:
        os.environ["AUTOMATIONBENCH_STRICT_ASSERTIONS"] = (
            "1" if self.ab.strict_assertions else "0"
        )
        start_epoch = int(self.exp.start_epoch)
        end_epoch = start_epoch + int(self.exp.num_epochs)
        vpi_config = getattr(self.config, "vpi", None)
        split_manifest = dict(getattr(self, "split_manifest", {}) or {})
        run_meta = {
            "algorithm": self.algorithm,
            "git_commit": self._git_commit(),
            "model": self.config.llm.model,
            "train_tasks": len(self.train_dataset),
            "eval_tasks": len(self.eval_dataset),
            "max_steps": self.exp.max_steps,
            "max_concurrent": self.ab.max_concurrent,
            "metric_logger": getattr(
                self,
                "metric_backend",
                str(getattr(self.exp, "logger", "tensorboard")),
            ),
            "metric_destination": str(self.logger_destination),
            "start_epoch": start_epoch,
            "end_epoch_exclusive": end_epoch,
            "valid_interval": int(self.exp.valid_interval),
            "split_contract": {
                "selected_train": split_manifest.get("selected_train"),
                "selected_eval": split_manifest.get("selected_eval"),
                "train_domain_counts": split_manifest.get(
                    "selected_train_domain_counts"
                ),
                "eval_domain_counts": split_manifest.get(
                    "selected_eval_domain_counts"
                ),
            },
            "textgrad": {
                "enabled": bool(getattr(
                    self,
                    "uses_textgrad",
                    self.algorithm in {
                        "vpi",
                        "memrl_textgrad",
                        "memrl_textgrad_rerank",
                    },
                )),
                "n_regions": int(getattr(vpi_config, "n_regions", 0)),
                "task_group": bool(getattr(
                    vpi_config,
                    "automationbench_task_group_textgrad",
                    False,
                )),
                "group_size": int(getattr(
                    vpi_config, "automationbench_group_size", 0
                )),
                "standalone_qtext_memory": bool(getattr(
                    vpi_config,
                    "automationbench_write_qtext_memory",
                    True,
                )),
                "actor_positive_memory_only": bool(getattr(
                    vpi_config,
                    "automationbench_actor_positive_memory_only",
                    False,
                )),
                "actor_memory_score_threshold": float(getattr(
                    vpi_config,
                    "automationbench_actor_memory_score_threshold",
                    0.5,
                )),
            },
            "resume_checkpoint": (
                self.config.memory.checkpoint_path
                if self.config.memory.load_from_checkpoint
                else None
            ),
            "retrieval": {
                "k_retrieve": int(self.config.memory.k_retrieve),
                "topk": int(self.rl.topk),
                "epsilon": float(self.rl.epsilon),
                "weight_sim": float(self.rl.weight_sim),
                "weight_q": float(self.rl.weight_q),
                "normalize_dq": bool(self.rl.normalize_dq),
                "q_init_adaptive": bool(self.rl.q_init_adaptive),
                "global_live_textual": bool(getattr(
                    vpi_config,
                    "automationbench_textual_live_retrieval",
                    False,
                )),
                "candidate_k": int(getattr(
                    vpi_config, "textual_rerank_candidate_k", 0
                )),
                "rerank_k": int(getattr(
                    vpi_config, "textual_rerank_k", 0
                )),
                "task_dedup": bool(getattr(
                    vpi_config,
                    "automationbench_textual_task_dedup",
                    False,
                )),
                "memrl_q_guide": (
                    getattr(self.ab, "memrl_q_guide_enabled", False) is True
                ),
                "memrl_candidate_k": int(
                    getattr(self.ab, "memrl_q_guide_candidate_k", 8)
                ),
                "memrl_topk": int(
                    getattr(self.ab, "memrl_q_guide_topk", 3)
                ),
                "memrl_task_dedup": bool(
                    getattr(self.ab, "memrl_q_guide_task_dedup", True)
                ),
                "memrl_raw_partial_credit_q": bool(
                    self._uses_partial_credit_q()
                ),
                "actor_include_partial_credit": bool(
                    self.ab.actor_include_partial_credit
                ),
                "memrl_partial_credit_q": self._uses_partial_credit_q(),
            },
            "started_at": datetime.now().isoformat(),
        }
        (self.output_dir / "run_meta.json").write_text(
            json.dumps(run_meta, indent=2), encoding="utf-8"
        )
        if self.exp.val_before_train:
            pre_metrics = await self._frozen_eval("before_train", -1)
            self._log_metrics("heldout", pre_metrics, 0)
            (self.output_dir / "eval" / "before_train_metrics.json").write_text(
                json.dumps(pre_metrics, indent=2), encoding="utf-8"
            )

        last_periodic_eval: tuple[int, dict[str, Any]] | None = None
        for epoch in range(start_epoch, end_epoch):
            started = time.time()
            self._vpi_batch_stats = []
            self._memrl_q_updates_epoch = 0
            self.memory_service.set_epoch_info(epoch, end_epoch)
            if self.algorithm == "memq":
                self.memory_service.reset_traces(keep_eligibility=epoch > 0)
            outputs = await self._run_dataset(self.train_dataset)
            self._validate_complete_outputs(
                outputs, self.train_dataset, phase=f"train:epoch_{epoch}"
            )
            aborted_outputs = [
                output
                for output in outputs
                if bool(output.get("_memq_aborted"))
            ]
            if aborted_outputs:
                epoch_dir = self.output_dir / "epochs" / f"epoch_{epoch:03d}"
                failed_metrics = self._write_outputs(
                    epoch_dir / "FAILED_trajectories.jsonl",
                    outputs,
                    phase="train_failed",
                    epoch=epoch,
                )
                (epoch_dir / "FAILED.json").write_text(
                    json.dumps(
                        {
                            "epoch": epoch,
                            "reason": "infrastructure-aborted actor rollouts",
                            "aborted": len(aborted_outputs),
                            "metrics": failed_metrics,
                            "failed_at": datetime.now().isoformat(),
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )
                raise RuntimeError(
                    f"Epoch {epoch} has {len(aborted_outputs)} infrastructure-aborted "
                    "rollouts after retries; refusing memory learning and commit"
                )
            memory_quality_metrics = None
            if self.algorithm in {
                "memq",
                "memrl",
                "memrl_textgrad",
                "memrl_textgrad_rerank",
            }:
                memory_quality_metrics = self.memory_quality.update(
                    outputs,
                    epoch=epoch,
                    success_reward=float(self.rl.success_reward),
                    failure_reward=float(self.rl.failure_reward),
                )
            epoch_edges: list[dict[str, Any]] = []
            for start in range(0, len(outputs), int(self.exp.batch_size)):
                epoch_edges.extend(
                    self._learn_batch(
                        outputs[start : start + int(self.exp.batch_size)], epoch
                    )
                )
            td_count = 0
            td_error = None
            q_updates = 0
            if self.algorithm == "memq":
                _, td_error_sq, td_count = self.memory_service.compute_bellman_td_and_accumulate(
                    epoch_edges, self.memid_pair
                )
                if td_count:
                    td_error = td_error_sq / td_count
                q_updates = len(self.memory_service.flush_memq_updates())
                self.memory_service.reset_traces(keep_eligibility=True)
            elif bool(getattr(
                self,
                "uses_numeric_q",
                self.algorithm in {"memrl", "memrl_textgrad"},
            )):
                q_updates = int(self._memrl_q_updates_epoch)

            vpi_flush: dict[str, Any] = {}
            vpi_snapshot = None
            if bool(getattr(
                    self,
                    "uses_textgrad",
                    self.algorithm in {
                        "vpi",
                        "memrl_textgrad",
                        "memrl_textgrad_rerank",
                    },
            )):
                if self.vpi is None:
                    raise RuntimeError(
                        "TextGrad algorithm selected without controller"
                    )
                vpi_flush = self.vpi.flush_pending_textual_memory_critics(
                    epoch=epoch
                )
                vpi_snapshot = str(self.vpi.save_snapshot(epoch))

            epoch_dir = self.output_dir / "epochs" / f"epoch_{epoch:03d}"
            metrics = self._write_outputs(
                epoch_dir / "trajectories.jsonl", outputs, phase="train", epoch=epoch
            )
            metrics.update(
                {
                    "elapsed_seconds": time.time() - started,
                    "memory_count": len(self.memory_service._store),
                    "provenance_edges": sum(
                        len(value) for value in self.memid_pair.values()
                    ),
                    "td_count": td_count,
                    "td_error": td_error,
                    "q_updates": q_updates,
                    "vpi_batches": list(self._vpi_batch_stats),
                    "vpi_flush": vpi_flush,
                    "vpi_snapshot": vpi_snapshot,
                }
            )
            metrics.update(self._provider_usage_metrics())
            metrics.update(self._q_value_metrics())
            if memory_quality_metrics is not None:
                metrics["memory_quality"] = memory_quality_metrics
            epoch_dir.mkdir(parents=True, exist_ok=True)
            (epoch_dir / "metrics.json").write_text(
                json.dumps(metrics, indent=2), encoding="utf-8"
            )
            self.memory_service.save_checkpoint_snapshot(
                str(self.output_dir / "checkpoints"), str(epoch)
            )
            self._save_provenance(epoch)
            if memory_quality_metrics is not None:
                self.memory_quality.save()
            if (
                int(self.exp.valid_interval) > 0
                and (epoch + 1) % int(self.exp.valid_interval) == 0
            ):
                eval_label = f"epoch_{epoch:03d}"
                heldout_metrics = await self._frozen_eval(eval_label, epoch)
                (self.output_dir / "eval" / f"{eval_label}_metrics.json").write_text(
                    json.dumps(heldout_metrics, indent=2), encoding="utf-8"
                )
                self._log_metrics("heldout", heldout_metrics, epoch + 1)
                last_periodic_eval = (epoch, heldout_metrics)
            (epoch_dir / "COMMITTED.json").write_text(
                json.dumps(
                    {"epoch": epoch, "committed_at": datetime.now().isoformat()},
                    indent=2,
                ),
                encoding="utf-8",
            )
            logger.info("Epoch %d committed: %s", epoch, metrics)
            self._log_metrics("train", metrics, epoch + 1)

        if last_periodic_eval is not None and last_periodic_eval[0] == end_epoch - 1:
            final_metrics = last_periodic_eval[1]
            shutil.copy2(
                self.output_dir
                / "eval"
                / f"epoch_{last_periodic_eval[0]:03d}.jsonl",
                self.output_dir / "eval" / "after_train.jsonl",
            )
        else:
            final_metrics = await self._frozen_eval("after_train", end_epoch - 1)
            self._log_metrics("heldout", final_metrics, end_epoch + 1)
        (self.output_dir / "eval" / "after_train_metrics.json").write_text(
            json.dumps(final_metrics, indent=2), encoding="utf-8"
        )
        run_meta["completed_at"] = datetime.now().isoformat()
        run_meta["final_eval"] = final_metrics
        (self.output_dir / "run_meta.json").write_text(
            json.dumps(run_meta, indent=2), encoding="utf-8"
        )

    def run(self) -> None:
        asyncio.run(self.run_async())
