"""GPQA dataset loading and splitting utilities."""

from __future__ import annotations

import random
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import pandas as pd

logger = logging.getLogger(__name__)

VARIANT_FILES = {
    "diamond": "gpqa_diamond.csv",
    "main": "gpqa_main.csv",
    "extended": "gpqa_extended.csv",
}

LETTER_CHOICES = ["A", "B", "C", "D"]


@dataclass
class GPQAItem:
    """A single GPQA question with shuffled answer choices."""

    index: int  # row index in CSV (used as sample_index)
    record_id: str  # CSV Record ID
    question: str  # question text
    choices: List[str]  # 4 shuffled choices (index 0-3 maps to A-D)
    correct_index: int  # 0-3 index of the correct answer after shuffle
    domain: str  # High-level domain (Physics / Chemistry / Biology)
    subdomain: str  # finer subdomain

    @property
    def correct_letter(self) -> str:
        return LETTER_CHOICES[self.correct_index]


def load_gpqa_dataset(
    data_dir: str,
    variant: str = "diamond",
    seed: int = 42,
    dataset_ratio: float = 1.0,
    train_valid_split: float = 0.8,
    domain_filter: Optional[List[str]] = None,
) -> Tuple[List[GPQAItem], List[GPQAItem]]:
    """Load GPQA CSV and split into train / valid sets.

    Args:
        data_dir: Directory containing GPQA CSV files.
        variant: Which dataset variant to load (diamond, main, extended).
        seed: Random seed for shuffle and split reproducibility.
        dataset_ratio: Fraction of dataset to keep (applied before split).
        train_valid_split: Fraction of kept data used for training.
        domain_filter: Optional list of domains to keep (e.g. ["Physics"]).

    Returns:
        (train_items, valid_items)
    """
    if variant not in VARIANT_FILES:
        raise ValueError(f"Unknown GPQA variant '{variant}'. Choose from {list(VARIANT_FILES)}")

    csv_path = Path(data_dir) / VARIANT_FILES[variant]
    if not csv_path.exists():
        raise FileNotFoundError(f"GPQA data file not found: {csv_path}")

    df = pd.read_csv(str(csv_path))
    logger.info(f"Loaded {len(df)} rows from {csv_path}")

    # Optional domain filter
    if domain_filter:
        df = df[df["High-level domain"].isin(domain_filter)].reset_index(drop=True)
        logger.info(f"After domain filter {domain_filter}: {len(df)} rows")

    # Build GPQAItem list with shuffled choices (same logic as 3rdparty utils.load_examples)
    rng = random.Random(seed)
    items: List[GPQAItem] = []
    for row_idx, row in df.iterrows():
        choices = [
            row["Incorrect Answer 1"],
            row["Incorrect Answer 2"],
            row["Incorrect Answer 3"],
            row["Correct Answer"],
        ]
        rng.shuffle(choices)
        correct_index = choices.index(row["Correct Answer"])
        items.append(
            GPQAItem(
                index=int(row_idx),
                record_id=str(row.get("Record ID", f"row_{row_idx}")),
                question=str(row["Question"]),
                choices=choices,
                correct_index=correct_index,
                domain=str(row.get("High-level domain", "Unknown")),
                subdomain=str(row.get("Subdomain", "Unknown")),
            )
        )

    # Apply dataset_ratio
    if dataset_ratio < 1.0:
        n_keep = max(1, int(len(items) * dataset_ratio))
        rng.shuffle(items)
        items = items[:n_keep]
        logger.info(f"After dataset_ratio={dataset_ratio}: {len(items)} items")

    # Split into train / valid
    rng.shuffle(items)
    n_train = max(1, int(len(items) * train_valid_split))
    train_items = items[:n_train]
    valid_items = items[n_train:]

    logger.info(f"Split: {len(train_items)} train, {len(valid_items)} valid")
    return train_items, valid_items
