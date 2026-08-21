"""Prompt construction for GPQA evaluation (zero-shot, chain-of-thought, memory-augmented)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from .data_loader import GPQAItem

LETTER_CHOICES = ["A", "B", "C", "D"]

# Official GPQA system prompt (from 3rdparty/gpqa/baselines/utils.py line 232)
# Extended with memory-context instructions matching LLB/BFCL pattern.
GPQA_SYSTEM_PROMPT = """You are a very intelligent assistant, who follows instructions directly.

You may receive a [Retrieved Memory Context] block with past experiences from similar problems.
These are **references for learning**, not guaranteed solutions:
- [MEMORY TYPE] SUCCESS_PROCEDURE: A successful approach from a similar task—learn the pattern.
- [MEMORY TYPE] FAILURE_REFLECTION: A failed attempt with lessons—avoid similar mistakes.

Use the memories as inspiration, but always analyze your current task independently and
adapt your approach based on its specific requirements.""".strip()

# Transfer-aware system prompt for test/transfer mode where memories come from
# a different task set.
GPQA_TRANSFER_SYSTEM_PROMPT = """You are a very intelligent assistant, who follows instructions directly.

You may receive a [Retrieved Memory Context] block containing experiences from SIMILAR but DIFFERENT problems.
The retrieved memories are NOT about your current problem — they come from related questions with different
details and answer choices. Use them as follows:

- [SUCCESSFUL EXPERIENCES]: These show reasoning strategies that worked on similar problems. Learn the HIGH-LEVEL
  APPROACH, but your problem will be different.
- [FAILED EXPERIENCES]: These show mistakes and pitfalls from similar problems. Use them as WARNINGS
  to avoid repeating the same type of errors.

When solving your problem, think step by step:
1. Read the current question carefully.
2. Review retrieved memories (if any) for applicable strategies and pitfalls.
3. Reason about YOUR current problem independently, adapting any useful patterns from memories.

Here are the EXPERIENCES:""".strip()

# Strict output format constraint (appended to system prompt)
GPQA_OUTPUT_FORMAT_CONSTRAINT = """
STRICT OUTPUT FORMAT (GPQA, do not violate):
After your reasoning, you MUST end your response with EXACTLY one line in this format:
The correct answer is (X)
where X is one of A, B, C, or D. Do not deviate from this format.""".strip()


def format_question_prompt(item: GPQAItem) -> str:
    """Format a GPQA question with shuffled choices as (A)/(B)/(C)/(D).

    Uses the prompt format from the Scalable Oversight paper:
    https://arxiv.org/abs/2211.03540
    """
    prompt = f"What is the correct answer to this question: {item.question}"
    prompt += "\n\nChoices:"
    for i, choice in enumerate(item.choices):
        prompt += f"\n({LETTER_CHOICES[i]}) {choice}"
    return prompt


def zero_shot_prompt(item: GPQAItem) -> str:
    """Zero-shot prompt: question + answer format instruction."""
    prompt = format_question_prompt(item)
    prompt += '\n\nFormat your response as follows: "The correct answer is (insert answer here)"'
    return prompt


def chain_of_thought_prompt(item: GPQAItem, use_few_shot: bool = False) -> str:
    """Chain-of-thought prompt with optional few-shot examples.

    Args:
        item: The GPQA question item.
        use_few_shot: If True, prepend 5-shot examples from the official
            chain_of_thought_examples.json (matching 3rdparty baseline).
            Defaults to False (zero-shot CoT).
    """
    if use_few_shot:
        return _few_shot_cot_prompt(item)

    prompt = format_question_prompt(item)
    prompt += (
        "\n\nGive step by step reasoning before you answer, and when you're ready "
        'to answer, please use the format "The correct answer is (insert answer here)":'
    )
    return prompt


def _few_shot_cot_prompt(item: GPQAItem) -> str:
    """Official few-shot CoT prompt (from 3rdparty/gpqa/baselines/utils.py:chain_of_thought_prompt).

    Loads 5 expert-level examples with explanations, then appends the actual question.
    """
    import json
    from pathlib import Path

    # Locate the examples JSON relative to the 3rdparty directory
    _current = Path(__file__).resolve()
    _project_root = _current.parent.parent.parent  # memrl2/
    examples_path = _project_root / "3rdparty" / "gpqa" / "prompts" / "chain_of_thought_examples.json"

    prompt = (
        "Here are some example questions from experts. An explanation is given "
        "before the final answer. Answer the final question yourself, giving "
        "your reasoning beforehand.\n"
    )

    if examples_path.exists():
        with open(examples_path, "r") as f:
            json_data = json.load(f)
        for q in json_data["questions"]:
            prompt += f'Question: {q["question"]}\nChoices:\n'
            for choice_letter, value in q["choices"].items():
                prompt += f"({choice_letter}) {value}\n"
            prompt += f"Let's think step by step: \n{q['explanation']}\n"
            prompt += f'The correct answer is ({q["correct_answer"]})\n'

    prompt += f"Question: {item.question}"
    prompt += "\nChoices:"
    for i, choice in enumerate(item.choices):
        prompt += f"\n({LETTER_CHOICES[i]}) {choice}"
    prompt += (
        '\nGive step by step reasoning before you answer, and when you\'re ready '
        'to answer, please use the format "The correct answer is (insert answer here)":\n'
    )
    return prompt


def build_gpqa_messages(
    item: GPQAItem,
    prompt_type: str = "chain_of_thought",
    memory_context: Optional[str] = None,
    skill_context: Optional[str] = None,
    use_few_shot: bool = False,
    transfer_mode: bool = False,
) -> List[Dict[str, Any]]:
    """Build OpenAI-format messages list for a GPQA question.

    Args:
        item: The GPQA question item.
        prompt_type: "zero_shot" or "chain_of_thought".
        memory_context: Optional formatted memory context block.
        skill_context: Optional formatted skill context block.
        use_few_shot: If True and prompt_type is "chain_of_thought",
            include 5-shot examples in the user prompt.
        transfer_mode: If True, use transfer-aware system prompt.

    Returns:
        List of message dicts: [system, user].
    """
    # Build system prompt: base -> skill -> memory -> output constraint
    base_prompt = GPQA_TRANSFER_SYSTEM_PROMPT if transfer_mode else GPQA_SYSTEM_PROMPT
    system_parts = [base_prompt]
    if skill_context:
        system_parts.append(skill_context)
    if memory_context:
        system_parts.append(memory_context)
    system_parts.append(GPQA_OUTPUT_FORMAT_CONSTRAINT)
    system_msg = "\n\n".join(system_parts)

    # Build user prompt
    if prompt_type == "zero_shot":
        user_prompt = zero_shot_prompt(item)
    else:
        user_prompt = chain_of_thought_prompt(item, use_few_shot=use_few_shot)

    return [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": user_prompt},
    ]


def format_trajectory(
    item: GPQAItem,
    model_output: str,
    *,
    include_correct: bool = False,
) -> str:
    """Format a GPQA question + model output into a trajectory string for memory building.

    Args:
        item: The GPQA question item.
        model_output: The LLM's raw output (reasoning + answer).
        include_correct: If True, append the correct answer so failure
            reflections can reference it.  Should only be set for failed
            tasks during training.
    """
    lines = [
        f"Question: {item.question}",
        "Choices:",
    ]
    for i, choice in enumerate(item.choices):
        lines.append(f"({LETTER_CHOICES[i]}) {choice}")
    lines.append(f"\nReasoning:\n{model_output}")
    if include_correct:
        correct_letter = LETTER_CHOICES[item.correct_index]
        correct_text = item.choices[item.correct_index]
        lines.append(
            f"\nCorrect Answer: ({correct_letter}) {correct_text}"
        )
    return "\n".join(lines)
