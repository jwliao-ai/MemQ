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

from mrl_tg.configs.config import MempConfig
from mrl_tg.providers.llm import OpenAILLM


SIMPLE_SYSTEM_PROMPT = """
You edit one persistent trajectory-value criterion.

First compare the rollout rewards. If every reward is equal, return the current
criterion exactly unchanged. If rewards differ, make at most one small,
transferable edit that states why a higher-reward rollout was better than a
lower-reward rollout. Do not add task entities, field names, IDs, tool names, or
a workflow checklist. Preserve every other character exactly.

Return the complete criterion in the format requested by the user prompt.
""".strip()

PATCH_SYSTEM_PROMPT = """
You propose one bounded update to a persistent trajectory-value criterion.

Compare the rollout rewards. Explain only a transferable reason that a
higher-reward rollout was better than a lower-reward rollout. Do not write a
task workflow, and do not mention task entities, record names, field names,
IDs, channels, tool names, or application-specific nouns.

Return JSON only, with exactly this schema:
{"action":"replace_credit_assignment","replacement":"..."}

The replacement is the body of CREDIT_ASSIGNMENT, not the heading. It must be
at most 600 characters. The caller preserves every other criterion section.
""".strip()

HEADINGS = (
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--prompts", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--mode",
        choices=("simple", "patch", "compact_patch"),
        default="simple",
    )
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
            heading: candidate.count(heading) for heading in HEADINGS
        },
    }


def parse_json_object(response: str) -> dict[str, Any]:
    text = response.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fenced:
        text = fenced.group(1)
    else:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            text = match.group(0)
    value = json.loads(text)
    if not isinstance(value, dict):
        raise ValueError("Patch response is not a JSON object")
    return value


def apply_credit_assignment_patch(
    before: str, response: str
) -> tuple[str, str, dict[str, Any] | None]:
    try:
        patch = parse_json_object(response)
        if set(patch) != {"action", "replacement"}:
            raise ValueError("Patch has unexpected keys")
        if patch["action"] != "replace_credit_assignment":
            raise ValueError("Patch action is not replace_credit_assignment")
        replacement = patch["replacement"]
        if not isinstance(replacement, str) or not replacement.strip():
            raise ValueError("Patch replacement is empty")
        replacement = replacement.strip()
        if len(replacement) > 600:
            raise ValueError("Patch replacement exceeds 600 characters")
        if any(heading in replacement for heading in HEADINGS):
            raise ValueError("Patch replacement contains a criterion heading")
        heading_match = re.search(r"(?m)^CREDIT_ASSIGNMENT\s*:\s*", before)
        if not heading_match or len(re.findall(r"(?m)^CREDIT_ASSIGNMENT\s*:", before)) != 1:
            raise ValueError("Criterion does not contain exactly one CREDIT_ASSIGNMENT")
        candidate = before[: heading_match.end()] + "\n" + replacement
        return candidate, "applied", patch
    except (json.JSONDecodeError, TypeError, ValueError) as exc:
        return before, f"rejected: {exc}", None


def credit_assignment_section(criterion: str) -> str:
    match = re.search(r"(?ms)^CREDIT_ASSIGNMENT\s*:\s*.*\Z", criterion)
    return match.group(0).strip() if match else "CREDIT_ASSIGNMENT:"


def compact_patch_prompt(before: str, evidence: dict[str, Any]) -> str:
    comparisons = []
    for rollout in evidence.get("rollouts", []):
        outcome = dict(rollout.get("outcome") or {})
        comparisons.append(
            "ROLLOUT {order} — reward={reward}\n{summary}".format(
                order=rollout.get("order"),
                reward=outcome.get("partial_credit"),
                summary=str(rollout.get("q_text") or rollout.get("q_prev") or ""),
            )
        )
    return """
Update only the general credit-assignment principle using the reward contrast.
The rollout summaries are evidence, not wording to copy. Replace every concrete
example with an abstract role such as target object, explicit evidence, required
state, or plausible alternative. Return the JSON patch requested by the system.

CURRENT SECTION
{section}

REWARD-GRADED ROLLOUT SUMMARIES
{comparisons}
""".strip().format(
        section=credit_assignment_section(before),
        comparisons="\n\n".join(comparisons),
    )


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
        reward_spread = max(rewards) - min(rewards)
        patch = None
        if args.mode in {"patch", "compact_patch"} and reward_spread == 0:
            response = "<CODE_NOOP reason=zero_reward_spread>"
            candidate = before
            update_status = "code_noop_zero_spread"
        else:
            is_patch = args.mode in {"patch", "compact_patch"}
            system_prompt = PATCH_SYSTEM_PROMPT if is_patch else SIMPLE_SYSTEM_PROMPT
            user_prompt = (
                compact_patch_prompt(before, evidence)
                if args.mode == "compact_patch"
                else str(row.get("user_prompt") or "")
            )
            response = provider.generate_with_role(
                [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                usage_role=f"critic_prompt_replay_{args.mode}",
                temperature=0.0,
                max_tokens=(
                    2000 if is_patch else int(config.vpi.textgrad_max_tokens)
                ),
            )
            if is_patch:
                candidate, update_status, patch = apply_credit_assignment_patch(
                    before, response
                )
            else:
                candidate = extract_candidate(response)
                update_status = "generated_full_criterion"
        historical_candidate = extract_candidate(historical_response)
        payload = {
            "task_id": context.get("group_task_id"),
            "epoch": context.get("epoch"),
            "region_id": row.get("region_id"),
            "rewards": rewards,
            "reward_spread": reward_spread,
            "prompt_chars": len(str(row.get("user_prompt") or "")),
            "trial_prompt_chars": (
                len(compact_patch_prompt(before, evidence))
                if args.mode == "compact_patch"
                else len(str(row.get("user_prompt") or ""))
            ),
            "prompt_sha256": hashlib.sha256(
                str(row.get("user_prompt") or "").encode("utf-8")
            ).hexdigest(),
            "criterion_before": before,
            "historical_response": historical_response,
            "historical_candidate": historical_candidate,
            "historical_metrics": metrics(before, historical_candidate),
            "mode": args.mode,
            "trial_system_prompt": (
                PATCH_SYSTEM_PROMPT
                if args.mode in {"patch", "compact_patch"}
                else SIMPLE_SYSTEM_PROMPT
            ),
            "trial_response": response,
            "trial_candidate": candidate,
            "trial_metrics": metrics(before, candidate),
            "update_status": update_status,
            "parsed_patch": patch,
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
                    "mode": args.mode,
                    "update_status": update_status,
                    "trial": payload["trial_metrics"],
                },
                ensure_ascii=False,
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
