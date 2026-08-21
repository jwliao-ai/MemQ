"""End-to-end GDPval artifact-learning runners for RAG, MemRL and VPI."""

from __future__ import annotations

import hashlib
import json
import logging
import random
import shutil
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np

from mrl_tg import VPIController
from mrl_tg.gdpval_eval.actor import GDPvalArtifactActor
from mrl_tg.gdpval_eval.artifacts import ArtifactInspector
from mrl_tg.gdpval_eval.dataset import load_tasks
from mrl_tg.gdpval_eval.firewall import task_tokens
from mrl_tg.gdpval_eval.grader import GDPvalLocalRubricGrader, grader_prompt_hash

logger = logging.getLogger(__name__)


def _list_value(value: Any) -> List[str]:
    if value is None:
        return []
    if hasattr(value, "tolist"):
        value = value.tolist()
    return [str(item) for item in value]


def _rubrics(task: Dict[str, Any]) -> List[Dict[str, Any]]:
    value = task.get("rubric_json")
    return list(json.loads(str(value)))


class GDPvalRunner:
    def __init__(
        self,
        *,
        algorithm: str,
        memory_service: Any,
        artifact_actor: GDPvalArtifactActor,
        grader: GDPvalLocalRubricGrader,
        inspector: ArtifactInspector,
        embedding_provider: Any,
        critic_provider: Any,
        dataset_root: str | Path,
        run_dir: str | Path,
        num_epochs: int = 20,
        batch_size: int = 20,
        max_workers: int = 20,
        grader_workers: int = 4,
        success_threshold: float = 0.5,
        seed: int = 42,
        vpi_config: Any | None = None,
        task_limit: int | None = None,
        stratified_smoke: bool = False,
    ) -> None:
        self.algorithm = str(algorithm).lower()
        if self.algorithm not in {"rag", "memrl", "vpi"}:
            raise ValueError(f"unsupported GDPval algorithm: {algorithm}")
        self.dataset_root = Path(dataset_root).resolve()
        self.tasks = load_tasks(self.dataset_root)
        if task_limit is not None:
            self.tasks = (
                self._stratified_tasks(self.tasks, int(task_limit))
                if stratified_smoke else self.tasks[: int(task_limit)]
            )
        self.memory_service = memory_service
        self.actor = artifact_actor
        self.grader = grader
        self.inspector = inspector
        self.embedding_provider = embedding_provider
        self.critic_provider = critic_provider
        self.num_epochs = int(num_epochs)
        self.batch_size = int(batch_size)
        self.max_workers = int(max_workers)
        self.grader_workers = int(grader_workers)
        self.success_threshold = float(success_threshold)
        self.seed = int(seed)
        self.run_dir = Path(run_dir)
        self.stage_dir = self.run_dir / "stages"
        self.cache_dir = self.run_dir / "grader_cache"
        self.checkpoint_dir = self.run_dir / "checkpoints"
        for path in (self.stage_dir, self.cache_dir, self.checkpoint_dir):
            path.mkdir(parents=True, exist_ok=True)

        self.vpi: VPIController | None = None
        if self.algorithm == "vpi":
            if vpi_config is None:
                raise ValueError("VPI algorithm requires vpi_config")
            self.vpi = VPIController(
                memory_service=memory_service,
                llm_provider=critic_provider,
                embedding_provider=embedding_provider,
                routing_queries=[str(task["prompt"]) for task in self.tasks],
                routing_task_ids=[str(task["task_id"]) for task in self.tasks],
                config=vpi_config,
                state_dir=self.run_dir / "vpi",
                seed=self.seed,
                source_benchmark="gdpval_gold",
            )
        self.start_epoch, self.start_batch = self._restore()

    @staticmethod
    def _stratified_tasks(tasks: Sequence[Dict[str, Any]], limit: int) -> List[Dict[str, Any]]:
        preferred = [
            ".xlsx", ".docx", ".pptx", ".pdf", ".png", ".mp3",
            ".mp4", ".zip", ".py", ".ipynb", ".step", ".txt",
        ]
        selected: List[Dict[str, Any]] = []
        used: set[str] = set()
        for extension in preferred:
            for task in tasks:
                task_id = str(task["task_id"])
                paths = _list_value(task.get("deliverable_files"))
                if task_id not in used and any(Path(path).suffix.lower() == extension for path in paths):
                    selected.append(task); used.add(task_id); break
            if len(selected) >= limit:
                return selected
        for task in tasks:
            if str(task["task_id"]) not in used:
                selected.append(task)
            if len(selected) >= limit:
                break
        return selected

    @staticmethod
    def _atomic_json(path: Path, payload: Dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str))
        temporary.replace(path)

    def _stage_path(self, epoch: int, task_id: str) -> Path:
        return self.stage_dir / f"epoch_{epoch}" / f"{task_id}.json"

    def _parallel(
        self,
        fn,
        items: Sequence[Any],
        *,
        max_workers: int | None = None,
    ) -> List[Any]:
        results: List[Any] = []
        worker_limit = self.max_workers if max_workers is None else int(max_workers)
        with ThreadPoolExecutor(max_workers=min(worker_limit, max(1, len(items)))) as executor:
            futures = {executor.submit(fn, item): item for item in items}
            for future in as_completed(futures):
                results.append(future.result())
        return results

    def _restore(self) -> tuple[int, int]:
        epoch_markers = list(self.checkpoint_dir.glob("epoch_*/COMMITTED.json"))
        last_epoch = 0
        if epoch_markers:
            latest_epoch_marker = max(
                epoch_markers,
                key=lambda path: int(path.parent.name.removeprefix("epoch_")),
            )
            marker = json.loads(latest_epoch_marker.read_text())
            last_epoch = int(marker["epoch"])
            self.memory_service.load_checkpoint_snapshot(marker["memory_snapshot"])
            if self.vpi is not None:
                self.vpi.load_snapshot(marker["vpi_snapshot"])
        batch_markers = []
        candidate = self.checkpoint_dir / f"epoch_{last_epoch + 1}"
        if candidate.is_dir():
            batch_markers = list(candidate.glob("batch_*/COMMITTED.json"))
        if batch_markers:
            latest_batch_marker = max(
                batch_markers,
                key=lambda path: int(path.parent.name.removeprefix("batch_")),
            )
            marker = json.loads(latest_batch_marker.read_text())
            self.memory_service.load_checkpoint_snapshot(marker["memory_snapshot"])
            if self.vpi is not None:
                self.vpi.load_snapshot(marker["vpi_snapshot"])
            return int(marker["epoch"]), int(marker["batch"]) + 1
        return last_epoch + 1, 1

    def _commit(self, *, epoch: int, batch: int | None, metrics: Dict[str, Any]) -> None:
        base = self.checkpoint_dir / f"epoch_{epoch}"
        target = base if batch is None else base / f"batch_{batch}"
        checkpoint_id = epoch * 1000 + int(batch or 999)
        self.memory_service.save_checkpoint_snapshot(str(target), str(checkpoint_id))
        marker = {
            "epoch": epoch,
            "batch": batch,
            "algorithm": self.algorithm,
            "memory_snapshot": str(target / "snapshot" / str(checkpoint_id)),
            "metrics": metrics,
        }
        if self.vpi is not None:
            marker["vpi_snapshot"] = str(
                self.vpi.save_snapshot(epoch, checkpoint_tag=(f"batch_{batch}" if batch else "epoch"))
            )
        self._atomic_json(target / "COMMITTED.json", marker)

    def _retrieve(self, task: Dict[str, Any]) -> List[Dict[str, Any]]:
        query = str(task["prompt"])
        if self.vpi is None:
            result = self.memory_service.retrieve_query(query, k=3, threshold=0.0)
            if isinstance(result, tuple):
                result = result[0]
            return list(result.get("selected") or [])[:3] if isinstance(result, dict) else []
        region_id = int(self.vpi.router.route(query))
        result = self.memory_service.retrieve_query(
            query, k=8, threshold=0.0,
            metadata_filter={"vpi_region_id": region_id},
        )
        if isinstance(result, tuple):
            result = result[0]
        candidates = list(result.get("selected") or []) if isinstance(result, dict) else []
        if len(candidates) < 8:
            existing = {str(item.get("memory_id")) for item in candidates}
            candidates.extend(self.memory_service.retrieve_region_history_candidates(
                query, region_id=region_id, k=8 - len(candidates),
                exclude_memory_ids=existing, exclude_task_id=str(task["task_id"]),
            ))
        return self.vpi.rerank_textual_memories(
            query, candidates, task_id=str(task["task_id"])
        )[:3]

    @staticmethod
    def _actor_memory(memories: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
        result = []
        for memory in memories:
            metadata = dict(memory.get("metadata") or {})
            text = metadata.get("full_content") or memory.get("content") or memory.get("memory")
            source_trajectory = metadata.get("vpi_source_trajectory")
            if source_trajectory:
                text = (
                    "SOURCE TRAJECTORY:\n"
                    f"{source_trajectory}\n\n"
                    "LATEST Q_TEXT:\n"
                    f"{text or ''}"
                )
            result.append({
                "memory_id": memory.get("memory_id") or memory.get("id"),
                "text": text,
                "artifact_bundle_path": metadata.get("gdpval_artifact_bundle_path"),
            })
        return result

    def _sample(self, task: Dict[str, Any], epoch: int) -> Dict[str, Any]:
        task_id = str(task["task_id"])
        stage_path = self._stage_path(epoch, task_id)
        if stage_path.exists():
            payload = json.loads(stage_path.read_text())
            if payload.get("actor_complete"):
                return payload
        memories = self._retrieve(task)
        references = [self.dataset_root / relative for relative in _list_value(task.get("reference_files"))]
        # The actor owns two bounded API retries. Retrying the full trajectory
        # here would repeat long tool sequences after a terminal task failure.
        attempt = self.actor.run(
            task_id=task_id,
            task_prompt=str(task["prompt"]),
            reference_paths=references,
            memory_items=self._actor_memory(memories),
            epoch=epoch,
            algorithm=self.algorithm,
        )
        payload = {
            "epoch": epoch,
            "task_id": task_id,
            "sector": str(task.get("sector") or ""),
            "occupation": str(task.get("occupation") or ""),
            "query": str(task["prompt"]),
            "reference_paths": [str(path) for path in references],
            "retrieved_memory_ids": attempt.retrieved_memory_ids,
            "attempt": attempt.to_dict(),
            "actor_complete": True,
            "rubric_visible": False,
        }
        self._atomic_json(stage_path, payload)
        return payload

    def _grade(self, task_by_id: Dict[str, Dict[str, Any]], payload: Dict[str, Any]) -> Dict[str, Any]:
        if payload.get("grader_complete"):
            return payload
        task = task_by_id[payload["task_id"]]
        artifacts = list(payload["attempt"].get("artifact_paths") or [])
        digest = hashlib.sha256(
            (payload["task_id"] + json.dumps(payload["attempt"].get("artifact_sha256", {}), sort_keys=True)
             + self.grader.provider.model + grader_prompt_hash()).encode()
        ).hexdigest()
        cache = self.cache_dir / f"{digest}.json"
        if cache.exists():
            feedback = json.loads(cache.read_text())
        else:
            feedback = self.grader.grade(
                task_id=payload["task_id"], task_prompt=payload["query"],
                rubrics=_rubrics(task), artifact_paths=artifacts,
                reference_paths=payload["reference_paths"],
            )
            self._atomic_json(cache, feedback)
        payload["feedback"] = feedback
        payload["artifact_inspection"] = self.inspector.inspect(artifacts)
        payload["grader_complete"] = True
        self._atomic_json(self._stage_path(payload["epoch"], payload["task_id"]), payload)
        return payload

    @staticmethod
    def _trajectory(payload: Dict[str, Any], *, include_score: bool = False) -> str:
        attempt = payload["attempt"]
        body = {
            "task_id": payload["task_id"],
            "execution_trace": attempt.get("trace", []),
            "artifact_files": [Path(path).name for path in attempt.get("artifact_paths", [])],
            "artifact_sha256": {
                Path(str(path)).name: digest
                for path, digest in (attempt.get("artifact_sha256") or {}).items()
            },
            "artifact_inspection": GDPvalRunner._public_inspection(
                payload.get("artifact_inspection", {})
            ),
        }
        if include_score:
            body["observed_final_score"] = float(payload["feedback"]["local_proxy_score"])
        return json.dumps(body, ensure_ascii=False, default=str)

    @staticmethod
    def _public_inspection(value: Any) -> Any:
        if isinstance(value, dict):
            return {
                key: GDPvalRunner._public_inspection(item)
                for key, item in value.items()
                if key not in {"path", "rendered_files", "artifact_sha256"}
            }
        if isinstance(value, list):
            return [GDPvalRunner._public_inspection(item) for item in value]
        return value

    @staticmethod
    def _vpi_trajectory(payload: Dict[str, Any]) -> str:
        compact_trace = []
        for step in payload["attempt"].get("trace", []):
            action = dict(step.get("action") or {})
            arguments = dict(action.get("arguments") or {})
            for key in ("script", "content"):
                if key in arguments:
                    value = str(arguments[key])
                    arguments[key] = value[:2000] + ("...[truncated]" if len(value) > 2000 else "")
            result = dict(step.get("result") or {})
            if "output" in result:
                value = str(result["output"])
                result["output"] = value[:2000] + ("...[truncated]" if len(value) > 2000 else "")
            compact_trace.append({
                "turn": step.get("turn"),
                "action": {"tool": action.get("tool"), "arguments": arguments, "reason": action.get("reason")},
                "result": result,
            })
        return json.dumps({
            "task_id": payload["task_id"],
            "execution_trace": compact_trace,
            "artifact_files": [Path(path).name for path in payload["attempt"].get("artifact_paths", [])],
            "artifact_inspection": GDPvalRunner._public_inspection(payload.get("artifact_inspection", {})),
        }, ensure_ascii=False, default=str)

    def _learn_rag(self, payloads: Sequence[Dict[str, Any]], epoch: int) -> Dict[str, Any]:
        accepted = [
            item for item in payloads
            if item["feedback"].get("gradable")
            and float(item["feedback"]["local_proxy_score"]) >= self.success_threshold
        ]
        if not accepted:
            return {"memories_written": 0}
        results = self.memory_service.add_memories(
            task_descriptions=[item["query"] for item in accepted],
            trajectories=[self._trajectory(item) for item in accepted],
            successes=[True] * len(accepted),
            retrieved_memory_ids_list=[item["retrieved_memory_ids"] for item in accepted],
            metadatas=[{
                "source_benchmark": "gdpval_gold", "algorithm": "rag",
                "task_id": item["task_id"], "epoch": epoch,
                "gdpval_artifact_bundle_path": str(Path(item["attempt"]["artifact_paths"][0]).parent),
                "rubric_visible": False,
            } for item in accepted],
        )
        return {"memories_written": sum(memory_id is not None for _, memory_id in results)}

    def _learn_memrl(self, payloads: Sequence[Dict[str, Any]], epoch: int) -> Dict[str, Any]:
        gradable = [item for item in payloads if item["feedback"].get("gradable")]
        q_updates = 0
        for item in gradable:
            score = float(item["feedback"]["local_proxy_score"])
            for memory_id in item["retrieved_memory_ids"]:
                if memory_id and self.memory_service.update_value(memory_id, score) is not None:
                    q_updates += 1
        if not gradable:
            return {"memories_written": 0, "q_updates": q_updates}
        successes = [float(item["feedback"]["local_proxy_score"]) >= self.success_threshold for item in gradable]
        results = self.memory_service.add_memories(
            task_descriptions=[item["query"] for item in gradable],
            trajectories=[
                self._trajectory(item, include_score=not success)
                for item, success in zip(gradable, successes)
            ],
            successes=successes,
            retrieved_memory_ids_list=[item["retrieved_memory_ids"] for item in gradable],
            metadatas=[{
                "source_benchmark": "gdpval_gold", "algorithm": "memrl",
                "task_id": item["task_id"], "epoch": epoch,
                "q_value": 0.5,
                "gdpval_artifact_bundle_path": (
                    None if success else str(Path(item["attempt"]["artifact_paths"][0]).parent)
                ),
                "rubric_visible": False,
            } for item, success in zip(gradable, successes)],
        )
        self.memory_service._update_q_max()
        return {
            "memories_written": sum(memory_id is not None for _, memory_id in results),
            "q_updates": q_updates,
            "success_scripts": sum(successes),
            "failure_reflections": len(successes) - sum(successes),
        }

    def _learn_vpi(self, payloads: Sequence[Dict[str, Any]], epoch: int) -> Dict[str, Any]:
        assert self.vpi is not None
        gradable = [item for item in payloads if item["feedback"].get("gradable")]
        trajectories = []
        for item in gradable:
            score = float(item["feedback"]["local_proxy_score"])
            feedback = dict(item["feedback"])
            feedback["raw_score"] = score
            feedback["firewall_task_tokens"] = task_tokens({
                "task_id": item["task_id"],
                "prompt": item["query"],
                "reference_files": item["reference_paths"],
                "deliverable_files": item["attempt"]["artifact_paths"],
            }) + [
                *[Path(path).name for path in item["attempt"]["artifact_paths"]],
            ]
            critic_trajectory = self._vpi_trajectory(item)
            trajectories.append({
                "sample_index": item["task_id"],
                "task_description": item["query"],
                "trajectory": critic_trajectory,
                "trajectory_for_critic": critic_trajectory,
                "actor_response": critic_trajectory,
                "retrieved_mems": {"all": []},
                "vpi_outcome_feedback": feedback,
                "gdpval_artifact_bundle_path": str(Path(item["attempt"]["artifact_paths"][0]).parent),
                "domain": "gdpval",
                "subdomain": item["occupation"],
                "vpi_memory_id": str(uuid.uuid5(uuid.NAMESPACE_URL, f"gdpval-vpi:{epoch}:{item['task_id']}")),
            })
        if not trajectories:
            return {"memories_written": 0}
        results, stats = self.vpi.process_batch(trajectories, epoch=epoch)
        stats = dict(stats)
        stats["memories_written"] = sum(memory_id is not None for _, memory_id in results)
        return stats

    def _learn(self, payloads: Sequence[Dict[str, Any]], epoch: int) -> Dict[str, Any]:
        return getattr(self, f"_learn_{self.algorithm}")(payloads, epoch)

    def run(self) -> None:
        task_by_id = {str(task["task_id"]): task for task in self.tasks}
        for epoch in range(self.start_epoch, self.num_epochs + 1):
            started = time.time()
            tasks = list(self.tasks)
            random.Random(self.seed + epoch).shuffle(tasks)
            epoch_payloads: List[Dict[str, Any]] = []
            learning_totals: Dict[str, float] = {}
            for offset in range(0, len(tasks), self.batch_size):
                batch_index = offset // self.batch_size + 1
                batch = tasks[offset:offset + self.batch_size]
                if epoch == self.start_epoch and batch_index < self.start_batch:
                    epoch_payloads.extend(json.loads(self._stage_path(epoch, str(task["task_id"])).read_text()) for task in batch)
                    continue
                sampled = self._parallel(lambda task: self._sample(task, epoch), batch)
                graded = self._parallel(
                    lambda payload: self._grade(task_by_id, payload),
                    sampled,
                    max_workers=self.grader_workers,
                )
                learned = self._learn(graded, epoch)
                for key, value in learned.items():
                    if isinstance(value, (int, float)):
                        learning_totals[key] = learning_totals.get(key, 0.0) + float(value)
                epoch_payloads.extend(graded)
                batch_metrics = {
                    "attempted": len(graded),
                    "actor_failed": sum(item["attempt"]["status"] != "complete" for item in graded),
                    "gradable": sum(bool(item["feedback"].get("gradable")) for item in graded),
                    **learned,
                }
                self._commit(epoch=epoch, batch=batch_index, metrics=batch_metrics)
                logger.info("GDPval %s epoch=%s batch=%s metrics=%s", self.algorithm, epoch, batch_index, batch_metrics)
            flush: Dict[str, Any] = {}
            if self.vpi is not None:
                flush = self.vpi.flush_pending_textual_memory_critics(epoch=epoch)
            scores = [
                float(item["feedback"]["local_proxy_score"])
                for item in epoch_payloads if item["feedback"].get("gradable")
            ]
            metrics = {
                "epoch": epoch, "algorithm": self.algorithm,
                "attempted": len(epoch_payloads),
                "actor_failed": sum(item["attempt"]["status"] != "complete" for item in epoch_payloads),
                "gradable": len(scores),
                "ungradable": len(epoch_payloads) - len(scores),
                "mean_local_proxy_score": float(np.mean(scores)) if scores else None,
                "mean_coverage": float(np.mean([item["feedback"].get("score_coverage", 0.0) for item in epoch_payloads])),
                "warnings": sum(len(item["attempt"].get("warnings", [])) + len(item["feedback"].get("warnings", [])) for item in epoch_payloads),
                "elapsed_seconds": time.time() - started,
                "learning": learning_totals,
                "critic_flush": flush,
            }
            self._commit(epoch=epoch, batch=None, metrics=metrics)
            with (self.run_dir / "epoch_metrics.jsonl").open("a") as handle:
                handle.write(json.dumps(metrics, ensure_ascii=False) + "\n")
            self.start_batch = 1
