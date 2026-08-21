#!/usr/bin/env python3
from __future__ import annotations

import argparse
import faulthandler
import json
import logging
import os
import sys
import urllib.request
import uuid
from pathlib import Path

import yaml
from requests.adapters import HTTPAdapter

import docker
from mrl_tg.configs.config import RLConfig, VPIConfig
from mrl_tg.gdpval_eval.actor import (
    DockerArtifactPool,
    DockerOfficeRenderer,
    GDPvalArtifactActor,
    RoundRobinActorProvider,
)
from mrl_tg.gdpval_eval.artifacts import ArtifactInspector
from mrl_tg.gdpval_eval.grader import GDPvalLocalRubricGrader
from mrl_tg.providers.embedding import OpenAIEmbedder
from mrl_tg.providers.llm import OpenAILLM
from mrl_tg.run.gdpval_runner import GDPvalRunner
from mrl_tg.service.memory_service import MemoryService
from mrl_tg.service.strategies import (
    BuildStrategy,
    RetrieveStrategy,
    StrategyConfiguration,
    UpdateStrategy,
)

ROOT = Path(__file__).resolve().parents[1]


class DirectLLM:
    """One API attempt; caller owns bounded retries and skip policy."""

    def __init__(self, wrapped: OpenAILLM, *, timeout: float = 180.0) -> None:
        self.wrapped = wrapped
        self.client = wrapped.client
        self.model = wrapped.model
        self.base_url = wrapped.base_url
        self.timeout = float(timeout)

    def generate(self, messages, **kwargs):
        extra_body = dict(kwargs.pop("extra_body", {}) or {})
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": kwargs.pop("temperature", 0.0),
            "max_tokens": kwargs.pop("max_tokens", 8192),
            **kwargs,
            **extra_body,
        }
        request = urllib.request.Request(
            f"{self.base_url.rstrip('/')}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            parsed = json.loads(response.read().decode("utf-8"))
        return str(parsed["choices"][0]["message"].get("content") or "")


def provider(url: str, model: str = "qwen3.5-27b") -> OpenAILLM:
    result = OpenAILLM(
        api_key="muxi-local", base_url=url, model=model,
        default_temperature=0.0, default_max_tokens=8192,
    )
    result.client = result.client.with_options(timeout=120.0, max_retries=0)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--task-limit", type=int)
    parser.add_argument("--stratified-smoke", type=int)
    args = parser.parse_args()
    if os.environ.get("GDPVAL_DEBUG_FAULTHANDLER") == "1":
        faulthandler.enable()
        faulthandler.dump_traceback_later(180, repeat=True)
    config = yaml.safe_load(Path(args.config).read_text())
    algorithm = str(config["algorithm"]).lower()
    runtime = config["runtime"]
    apis = config["apis"]
    dataset_root = Path(config["dataset"]["root"])
    experiment_name = str(runtime["experiment_name"])
    effective_limit = args.stratified_smoke or args.task_limit
    if effective_limit is not None:
        experiment_name += f"_smoke{effective_limit}"
    run_dir = Path(runtime["output_root"]) / experiment_name
    run_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(run_dir / "run.log")],
        force=True,
    )

    actor_urls = list(apis.get("actor_pool") or [apis["actor"]])
    actor_llm = RoundRobinActorProvider([provider(url) for url in actor_urls])
    grader_llm = DirectLLM(provider(apis["grader"]), timeout=600.0)
    critic_llm = provider(apis["critic"])
    critic_llm.client = critic_llm.client.with_options(timeout=600.0, max_retries=0)
    embedding = OpenAIEmbedder(
        api_key="muxi-local", base_url=apis["embedding"],
        model="qwen3-embedding-8b", max_text_len=0, max_token_len=0,
    )
    vector_dim = len(embedding.embed_single("GDPval dimension probe"))
    rl = RLConfig(
        alpha=0.3, gamma=0.0, q_init_pos=0.5, q_init_neg=0.5,
        success_reward=1.0, failure_reward=0.0,
        weight_sim=(1.0 if algorithm == "rag" else 0.5),
        weight_q=(0.0 if algorithm == "rag" else 0.5), topk=(8 if algorithm == "vpi" else 3),
    )
    if algorithm == "rag":
        build, update = BuildStrategy.TRAJECTORY, UpdateStrategy.VALIDATION
    elif algorithm == "memrl":
        build, update = BuildStrategy.SCRIPT, UpdateStrategy.ADJUSTMENT
    else:
        build, update = BuildStrategy.TRAJECTORY, UpdateStrategy.ADJUSTMENT
    memory = MemoryService(
        llm_provider=critic_llm, embedding_provider=embedding,
        strategy_config=StrategyConfiguration(build, RetrieveStrategy.QUERY, update),
        user_id=f"gdpval_{algorithm}_{runtime.get('seed', 42)}",
        num_workers=int(runtime.get("max_workers", 20)), max_keywords=8,
        add_similarity_threshold=1.01, enable_value_driven=True, rl_config=rl,
        normalize_sim=(algorithm == "memrl"), normalize_q=(algorithm == "memrl"),
        vector_dim=vector_dim, latest_memory_per_query=True, dedup_by_task_id=False,
        adjustment_include_failed_trajectory=True,
    )

    run_id = f"{experiment_name}-{uuid.uuid4().hex[:8]}"
    os.environ.setdefault("DOCKER_HOST", "tcp://127.0.0.1:23750")
    configured_artifact_workers = int(runtime.get("artifact_workers", 20))
    # A smoke run cannot usefully consume more containers than its task count.
    # Capping here avoids a long serial pool warm-up before the staged work can
    # resume, while formal runs keep their configured parallelism.
    artifact_workers = min(configured_artifact_workers, effective_limit) if effective_limit else configured_artifact_workers
    docker_client = docker.from_env(
        timeout=120,
        max_pool_size=max(40, artifact_workers * 2),
    )
    docker_pool_size = max(40, artifact_workers * 2)
    if str(docker_client.api.base_url).startswith(("http://", "https://")):
        adapter = HTTPAdapter(
            pool_connections=docker_pool_size,
            pool_maxsize=docker_pool_size,
        )
        docker_client.api.mount("http://", adapter)
        docker_client.api.mount("https://", adapter)
    pool = DockerArtifactPool(
        docker_client, image=runtime.get("toolbox_image", "local-gdpval/toolbox:v1"),
        size=artifact_workers, run_id=run_id,
    )
    try:
        renderer = DockerOfficeRenderer(pool)
        inspector = ArtifactInspector(
            render_root=run_dir / "renders", max_pdf_pages=32,
            office_renderer=renderer,
        )
        grader = GDPvalLocalRubricGrader(
            grader_llm, inspector=inspector,
            max_rubrics_per_call=int(runtime.get("max_rubrics_per_call", 5)),
            max_attempts=3,
            min_score_coverage=0.8,
            max_visuals_per_call=int(runtime.get("max_visuals_per_call", 12)),
        )
        artifact_actor = GDPvalArtifactActor(
            actor_llm,
            pool,
            output_root=run_dir / "artifacts",
            max_turns=int(runtime.get("actor_max_turns", 40)),
            api_timeout=float(runtime.get("actor_api_timeout", 600.0)),
            task_timeout_seconds=float(runtime.get("actor_task_timeout_seconds", 480.0)),
        )
        vpi_config = None
        if algorithm == "vpi":
            vpi_data = dict(config["vpi"])
            if effective_limit is not None:
                vpi_data["routing_manifest_path"] = None
                vpi_data["n_regions"] = min(int(vpi_data["n_regions"]), effective_limit)
            vpi_config = VPIConfig(**vpi_data)
        runner = GDPvalRunner(
            algorithm=algorithm, memory_service=memory, artifact_actor=artifact_actor,
            grader=grader, inspector=inspector, embedding_provider=embedding,
            critic_provider=critic_llm, dataset_root=dataset_root, run_dir=run_dir,
            num_epochs=(args.epochs or int(runtime.get("num_epochs", 20))),
            batch_size=int(runtime.get("task_batch_size", 20)),
            max_workers=int(runtime.get("max_workers", 20)),
            grader_workers=int(runtime.get("grader_workers", 4)),
            success_threshold=0.5, seed=int(runtime.get("seed", 42)),
            vpi_config=vpi_config, task_limit=effective_limit,
            stratified_smoke=args.stratified_smoke is not None,
        )
        runner.run()
    finally:
        pool.close()


if __name__ == "__main__":
    main()
