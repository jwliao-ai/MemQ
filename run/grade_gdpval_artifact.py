#!/usr/bin/env python3
"""Run the local GDPval rubric proxy grader for one submitted artifact."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from mrl_tg.gdpval_eval.artifacts import ArtifactInspector
from mrl_tg.gdpval_eval.dataset import load_tasks
from mrl_tg.gdpval_eval.grader import GDPvalLocalRubricGrader
from mrl_tg.providers.llm import OpenAILLM


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--task-id", required=True)
    parser.add_argument("--artifact", action="append", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--render-root", required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8003/v1")
    parser.add_argument("--model", default="qwen3.5-27b")
    parser.add_argument("--api-key", default="muxi-local")
    args = parser.parse_args()

    tasks = {str(task["task_id"]): task for task in load_tasks(args.dataset_root)}
    if args.task_id not in tasks:
        raise KeyError(f"unknown GDPval task_id: {args.task_id}")
    task = tasks[args.task_id]
    root = Path(args.dataset_root).resolve()
    reference_paths = [str(root / relative) for relative in task["reference_files"]]
    rubrics = json.loads(str(task["rubric_json"]))
    provider = OpenAILLM(
        api_key=args.api_key,
        base_url=args.base_url,
        model=args.model,
        default_temperature=0.0,
        default_max_tokens=8192,
    )
    grader = GDPvalLocalRubricGrader(
        provider,
        inspector=ArtifactInspector(render_root=args.render_root),
    )
    result = grader.grade(
        task_id=args.task_id,
        task_prompt=str(task["prompt"]),
        rubrics=rubrics,
        artifact_paths=args.artifact,
        reference_paths=reference_paths,
    )
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({
        "task_id": result["task_id"],
        "gradable": result["gradable"],
        "local_proxy_score": result["local_proxy_score"],
        "score_coverage": result["score_coverage"],
        "warnings": len(result["warnings"]),
        "output": str(output),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
