"""A small multi-turn data-analysis agent used by the DSBench runner."""

from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

from .dataset import DSBenchTask
from .docker_executor import DockerExecutor


_PYTHON_BLOCK = re.compile(
    r"```(?:python|py)\s*\n(?P<code>.*?)```", re.IGNORECASE | re.DOTALL
)
_FINAL_ANSWER = re.compile(
    r"(?:FINAL_ANSWER|FINAL ANSWER|ANSWER)\s*:\s*(?P<answer>.+)",
    re.IGNORECASE | re.DOTALL,
)


@dataclass(frozen=True)
class DSBenchAgentResult:
    predicted_answer: str
    turns: list[dict[str, Any]]
    steps: int
    terminated: bool

    def trajectory_text(self, task: DSBenchTask) -> str:
        sections = [
            f"CHALLENGE\n{task.challenge_name} ({task.year})",
            f"QUESTION\n{task.question}",
        ]
        for turn in self.turns:
            sections.append(
                f"TURN {turn['step']} - ASSISTANT\n{turn.get('assistant', '')}"
            )
            if turn.get("execution"):
                execution = turn["execution"]
                sections.append(
                    f"TURN {turn['step']} - EXECUTION "
                    f"(exit={execution['exit_code']}, "
                    f"timeout={execution['timed_out']})\n"
                    f"{execution['output']}"
                )
        sections.append(f"FINAL ANSWER\n{self.predicted_answer}")
        return "\n\n".join(sections)


def extract_python_code(text: str) -> Optional[str]:
    blocks = list(_PYTHON_BLOCK.finditer(text))
    return blocks[-1].group("code").strip() if blocks else None


def extract_final_answer(text: str) -> Optional[str]:
    match = _FINAL_ANSWER.search(text)
    if not match:
        return None
    answer = match.group("answer").strip()
    answer = answer.split("\n```", 1)[0].strip()
    return answer


def format_memory_context(memories: list[dict[str, Any]]) -> str:
    if not memories:
        return ""
    successful = []
    failed = []
    for memory in memories:
        metadata = memory.get("metadata", {})
        content = str(memory.get("content") or memory.get("memory") or "").strip()
        if not content:
            continue
        if isinstance(metadata, dict) and metadata.get("success"):
            successful.append(content)
        else:
            failed.append(content)
    sections = []
    if successful:
        sections.append("SUCCESSFUL PAST APPROACHES:\n" + "\n\n".join(successful))
    if failed:
        sections.append("PAST FAILURES TO AVOID:\n" + "\n\n".join(failed))
    return "\n\n".join(sections)


def _task_prompt(task: DSBenchTask, memory_context: str) -> str:
    files = "\n".join(f"- /workspace/data/{name}" for name in task.data_files)
    prompt = (
        f"Challenge: {task.challenge_name}\n"
        f"Year: {task.year}\n\n"
        f"Introduction:\n{task.introduction}\n\n"
        f"Question:\n{task.question}\n\n"
        f"Available data files:\n{files or '- none'}\n\n"
        "Use Python to inspect the files and calculate the answer. "
        "The files are read-only. Do not guess values that can be computed."
    )
    if memory_context:
        prompt += f"\n\nRelevant memories:\n{memory_context}"
    return prompt


def _finalization_messages(
    task: DSBenchTask,
    turns: list[dict[str, Any]],
) -> list[dict[str, str]]:
    evidence = []
    for turn in turns:
        execution = turn.get("execution")
        if not execution:
            continue
        evidence.append(
            f"Step {turn['step']} execution "
            f"(exit={execution['exit_code']}, timeout={execution['timed_out']}):\n"
            f"{execution['output']}"
        )
    compact_evidence = "\n\n".join(evidence)[-20_000:]
    return [
        {
            "role": "system",
            "content": (
                "You are a final-answer extractor with no tools. Return exactly "
                "one line in the form `FINAL_ANSWER: <answer>`. Never return code, "
                "a plan, or analysis. Infer the best answer from the execution "
                "evidence. If the evidence is insufficient, return exactly "
                "`FINAL_ANSWER: UNKNOWN`."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Question:\n{task.question}\n\n"
                f"Execution evidence:\n{compact_evidence or '(none)'}"
            ),
        },
    ]


def run_data_analysis_agent(
    *,
    task: DSBenchTask,
    llm_provider: Any,
    executor: DockerExecutor,
    work_dir: str | Path,
    memory_context: str = "",
    max_steps: int = 10,
    temperature: float = 0.0,
    max_tokens: int = 4096,
) -> DSBenchAgentResult:
    system_prompt = (
        "You are an autonomous data-science agent. Work iteratively. On each "
        "turn, either provide one executable Python code block or finish with "
        "exactly `FINAL_ANSWER: <answer>`. Python runs with challenge files at "
        "/workspace/data and a writable directory at /workspace/output. Inspect "
        "workbook sheet names and columns before relying on them. Keep execution "
        "output compact. Be concise, do not repeat plans, and do not print whole "
        "tables when targeted rows or columns suffice. Do not use the network."
    )
    messages: list[dict[str, str]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": _task_prompt(task, memory_context)},
    ]
    turns: list[dict[str, Any]] = []

    for step in range(1, max(1, int(max_steps)) + 1):
        response = llm_provider.generate(
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        code = extract_python_code(response)
        final_answer = extract_final_answer(response)
        turn: dict[str, Any] = {"step": step, "assistant": response}
        messages.append({"role": "assistant", "content": response})

        if code:
            execution = executor.execute(
                code=code,
                data_dir=task.data_dir,
                work_dir=work_dir,
                step=step,
                task_id=task.sample_id,
            )
            execution_payload = asdict(execution)
            execution_payload["output"] = execution.output
            turn["execution"] = execution_payload
            turns.append(turn)
            if final_answer and execution.exit_code == 0:
                return DSBenchAgentResult(
                    predicted_answer=final_answer,
                    turns=turns,
                    steps=step,
                    terminated=True,
                )
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "EXECUTION_RESULT\n"
                        f"exit_code={execution.exit_code}\n"
                        f"timed_out={execution.timed_out}\n"
                        f"{execution.output}\n\n"
                        "Use this result to continue. If the result is sufficient, "
                        "respond with FINAL_ANSWER: <answer>."
                    ),
                }
            )
            continue

        turns.append(turn)
        if final_answer:
            return DSBenchAgentResult(
                predicted_answer=final_answer,
                turns=turns,
                steps=step,
                terminated=True,
            )
        messages.append(
            {
                "role": "user",
                "content": (
                    "Provide executable Python for the next analysis step, or "
                    "finish with FINAL_ANSWER: <answer>."
                ),
            }
        )

    final_response = llm_provider.generate(
        _finalization_messages(task, turns),
        temperature=0.0,
        max_tokens=min(max_tokens, 4096),
    )
    extracted_answer = extract_final_answer(final_response)
    final_answer = extracted_answer or "UNKNOWN"
    turns.append(
        {
            "step": len(turns) + 1,
            "assistant": final_response,
            "finalization": True,
            "finalization_failed": extracted_answer is None,
        }
    )
    return DSBenchAgentResult(
        predicted_answer=final_answer,
        turns=turns,
        steps=len(turns),
        terminated=extracted_answer is not None,
    )


def _normalized_text(value: Any) -> str:
    text = str(value).strip().strip("\"'").casefold()
    return re.sub(r"\s+", " ", text).rstrip(".")


def _as_number(value: Any) -> Optional[float]:
    text = str(value).strip().replace(",", "").replace("$", "")
    text = text.rstrip("%")
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


def judge_answer(
    *,
    predicted: Any,
    reference: Any,
    llm_provider: Any,
    max_tokens: int = 2048,
) -> tuple[bool, str]:
    predicted_text = _normalized_text(predicted)
    reference_text = _normalized_text(reference)
    if predicted_text == reference_text:
        return True, "exact"
    if re.fullmatch(r"[a-z]", predicted_text) and re.fullmatch(
        r"[a-z]", reference_text
    ):
        return False, "choice_exact"

    predicted_number = _as_number(predicted)
    reference_number = _as_number(reference)
    if predicted_number is not None and reference_number is not None:
        if math.isclose(
            predicted_number,
            reference_number,
            rel_tol=1e-6,
            abs_tol=1e-8,
        ):
            return True, "numeric"

    judge_messages = [
        {
            "role": "system",
            "content": (
                "Judge whether a predicted answer is semantically equivalent to "
                "the reference answer. Reply with only CORRECT or INCORRECT. "
                "Do not accept merely related answers."
            ),
        },
        {
            "role": "user",
            "content": json.dumps(
                {"reference": reference, "prediction": predicted},
                ensure_ascii=False,
                default=str,
            ),
        },
    ]
    verdict = llm_provider.generate(
        judge_messages,
        temperature=0.0,
        max_tokens=max(1, int(max_tokens)),
    )
    normalized_verdict = verdict.strip().upper()
    return normalized_verdict.startswith("CORRECT"), "llm"
