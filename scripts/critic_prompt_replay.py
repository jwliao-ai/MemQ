"""Replay real AutomationBench critic prompts with a conservative system prompt."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from memq.configs.config import MempConfig
from memq.providers.llm import OpenAILLM


SIMPLE_SYSTEM_PROMPT = """
You edit one persistent trajectory-value criterion.

First compare the rollout rewards. If every reward is equal, return the current
criterion exactly unchanged. If rewards differ, make at most one small,
transferable edit that states why a higher-reward rollout was better than a
lower-reward rollout. Do not add task entities, field names, IDs, tool names, or
a workflow checklist. Preserve every other character exactly.

Return the complete criterion in the format requested by the user prompt.
""".strip()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--prompts", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--sample",
        action="append",
        required=True,
        help="Exact group task and epoch in TASK@EPOCH form.",
    )
    return parser.parse_args()


def extract_candidate(response: str) -> str:
    match = re.search(
        r"<IMPROVED_VARIABLE>(.*?)</IMPROVED_VARIABLE>",
        response,
        flags=re.DOTALL,
    )
    return (match.group(1) if match else response).strip()


def lexical_tokens(text: str) -> set[str]:
    return set(re.findall(r"[A-Za-z_]+|[\u4e00-\u9fff]+", text.lower()))


def metrics(before: str, candidate: str) -> dict[str, Any]:
    before_tokens = lexical_tokens(before)
    candidate_tokens = lexical_tokens(candidate)
    headings = (
        "TRAJECTORY_VALUE_CRITERION",
        "GOAL_COMPLETION",
        "EVIDENCE_SUFFICIENCY",
        "SUCCESS_CAUSES",
        "FAILURE_CAUSES",
        "CRITICAL_ASSUMPTIONS",
        "VERIFICATION_REQUIREMENTS",
        "EFFICIENCY_AND_RISK",
        "CREDIT_ASSIGNMENT",
    )
    return {
        "changed": candidate != before,
        "chars_before": len(before),
        "chars_after": len(candidate),
        "chars_delta": len(candidate) - len(before),
        "sequence_ratio": SequenceMatcher(None, before, candidate).ratio(),
        "lexical_retention": len(before_tokens & candidate_tokens)
        / max(1, len(before_tokens)),
        "new_token_fraction": len(candidate_tokens - before_tokens)
        / max(1, len(candidate_tokens)),
        "required_heading_counts": {
            heading: candidate.count(heading) for heading in headings
        },
    }


def load_samples(path: Path, requested: set[tuple[str, int]]) -> list[dict[str, Any]]:
    found: dict[tuple[str, int], dict[str, Any]] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row.get("prompt_type") != "automationbench_unified_textgrad_optimizer":
                continue
            context = dict(row.get("context") or {})
            key = (str(context.get("group_task_id")), int(context.get("epoch", -1)))
            if key in requested:
                found[key] = row
    missing = requested - set(found)
    if missing:
        raise ValueError(f"Missing requested prompt samples: {sorted(missing)}")
    return [found[key] for key in sorted(requested)]


def main() -> None:
    args = parse_args()
    requested: set[tuple[str, int]] = set()
    for spec in args.sample:
        task, epoch = spec.rsplit("@", 1)
        requested.add((task, int(epoch)))

    config = MempConfig.from_yaml(args.config)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    provider = OpenAILLM(
        api_key=config.llm.api_key,
        base_url=config.llm.base_url,
        model=config.llm.model,
        default_temperature=0.0,
        default_max_tokens=config.vpi.textgrad_max_tokens,
        token_log_path=str(output / "token_usage.jsonl"),
        request_timeout=float(config.automationbench.call_timeout),
    )

    rows = load_samples(Path(args.prompts), requested)
    result_path = output / "replay_results.jsonl"
    for row in rows:
        context = dict(row.get("context") or {})
        evidence = json.loads(str(row.get("gradient") or "{}"))
        rewards = [
            float(item["outcome"]["partial_credit"])
            for item in evidence.get("rollouts", [])
        ]
        before = str(row.get("criterion_before") or "")
        historical_response = str(row.get("response") or "")
        response = provider.generate_with_role(
            [
                {"role": "system", "content": SIMPLE_SYSTEM_PROMPT},
                {"role": "user", "content": str(row.get("user_prompt") or "")},
            ],
            usage_role="critic_prompt_replay_simple",
            temperature=0.0,
            max_tokens=int(config.vpi.textgrad_max_tokens),
        )
        candidate = extract_candidate(response)
        historical_candidate = extract_candidate(historical_response)
        payload = {
            "task_id": context.get("group_task_id"),
            "epoch": context.get("epoch"),
            "region_id": row.get("region_id"),
            "rewards": rewards,
            "reward_spread": max(rewards) - min(rewards),
            "prompt_chars": len(str(row.get("user_prompt") or "")),
            "prompt_sha256": hashlib.sha256(
                str(row.get("user_prompt") or "").encode("utf-8")
            ).hexdigest(),
            "criterion_before": before,
            "historical_response": historical_response,
            "historical_candidate": historical_candidate,
            "historical_metrics": metrics(before, historical_candidate),
            "simple_system_prompt": SIMPLE_SYSTEM_PROMPT,
            "simple_response": response,
            "simple_candidate": candidate,
            "simple_metrics": metrics(before, candidate),
        }
        with result_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
        print(
            json.dumps(
                {
                    "task_id": payload["task_id"],
                    "epoch": payload["epoch"],
                    "rewards": rewards,
                    "historical": payload["historical_metrics"],
                    "simple": payload["simple_metrics"],
                },
                ensure_ascii=False,
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
