"""Load the official DSBench data-analysis task format."""

from __future__ import annotations

import ast
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Optional


@dataclass(frozen=True)
class DSBenchTask:
    challenge_id: str
    challenge_name: str
    year: int
    question_id: str
    question: str
    answer: Any
    introduction: str
    data_dir: Path
    data_files: tuple[str, ...]

    @property
    def sample_id(self) -> str:
        return f"{self.challenge_id}/{self.question_id}"

    @property
    def task_description(self) -> str:
        files = ", ".join(self.data_files)
        return (
            f"DSBench data-analysis challenge {self.challenge_name} "
            f"({self.year}). Question: {self.question}. Files: {files}"
        )


def _load_metadata(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                record = ast.literal_eval(line)
            if not isinstance(record, dict):
                raise ValueError(f"Expected a metadata object in {path}")
            records.append(record)
    return records


def load_data_analysis_tasks(dsbench_root: str | Path) -> list[DSBenchTask]:
    root = Path(dsbench_root).expanduser().resolve()
    analysis_root = root / "data_analysis"
    data_root = analysis_root / "data"
    metadata_path = analysis_root / "data.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Missing DSBench metadata: {metadata_path}")
    if not data_root.is_dir():
        raise FileNotFoundError(
            f"Missing processed DSBench data: {data_root}. "
            "Extract data_old.zip or the official processed data first."
        )

    tasks: list[DSBenchTask] = []
    for record in _load_metadata(metadata_path):
        challenge_id = str(record["id"])
        challenge_dir = data_root / challenge_id
        if not challenge_dir.is_dir():
            raise FileNotFoundError(
                f"Missing processed challenge directory: {challenge_dir}"
            )
        introduction_path = challenge_dir / "introduction.txt"
        introduction = (
            introduction_path.read_text(encoding="utf-8", errors="replace").strip()
            if introduction_path.is_file()
            else ""
        )
        data_files = tuple(
            sorted(
                path.name
                for path in challenge_dir.iterdir()
                if path.is_file()
                and not path.name.startswith(".")
                and not path.name.startswith("question")
                and path.name != "introduction.txt"
            )
        )
        questions = list(record.get("questions", []))
        answers = list(record.get("answers", []))
        if len(questions) != len(answers):
            raise ValueError(
                f"Question/answer count mismatch for challenge {challenge_id}: "
                f"{len(questions)} != {len(answers)}"
            )
        for question_id, answer in zip(questions, answers):
            question_path = challenge_dir / f"{question_id}.txt"
            if not question_path.is_file():
                raise FileNotFoundError(f"Missing question file: {question_path}")
            tasks.append(
                DSBenchTask(
                    challenge_id=challenge_id,
                    challenge_name=str(record.get("name", challenge_id)),
                    year=int(record.get("year", 0)),
                    question_id=str(question_id),
                    question=question_path.read_text(
                        encoding="utf-8", errors="replace"
                    ).strip(),
                    answer=answer,
                    introduction=introduction,
                    data_dir=challenge_dir,
                    data_files=data_files,
                )
            )
    return tasks


def _load_split_file(path: Path) -> tuple[set[str], set[str]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    train_ids = {str(item) for item in payload.get("train", [])}
    test_ids = {
        str(item)
        for key in ("validation", "valid", "test")
        for item in payload.get(key, [])
    }
    if not train_ids or not test_ids:
        raise ValueError(
            "DSBench split file must contain non-empty 'train' and "
            "'test'/'validation' challenge ID lists"
        )
    overlap = train_ids & test_ids
    if overlap:
        raise ValueError(f"Challenge leakage across split: {sorted(overlap)}")
    return train_ids, test_ids


def split_by_challenge(
    tasks: Iterable[DSBenchTask],
    *,
    train_ratio: float = 0.8,
    random_seed: int = 42,
    split_file: Optional[str | Path] = None,
) -> tuple[list[DSBenchTask], list[DSBenchTask]]:
    all_tasks = list(tasks)
    challenge_ids = sorted({task.challenge_id for task in all_tasks})
    if split_file:
        train_ids, test_ids = _load_split_file(
            Path(split_file).expanduser().resolve()
        )
        unknown = (train_ids | test_ids) - set(challenge_ids)
        if unknown:
            raise ValueError(f"Unknown challenge IDs in split: {sorted(unknown)}")
    else:
        if not 0.0 < train_ratio < 1.0:
            raise ValueError("train_ratio must be between 0 and 1")
        rng = random.Random(random_seed)
        rng.shuffle(challenge_ids)
        split_at = min(
            len(challenge_ids) - 1,
            max(1, int(len(challenge_ids) * train_ratio)),
        )
        train_ids = set(challenge_ids[:split_at])
        test_ids = set(challenge_ids[split_at:])

    train_tasks = [task for task in all_tasks if task.challenge_id in train_ids]
    test_tasks = [task for task in all_tasks if task.challenge_id in test_ids]
    return train_tasks, test_tasks
