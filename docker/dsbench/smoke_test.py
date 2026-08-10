"""Validate a DSBench checkout and its processed data inside the runtime image."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import openpyxl
import pandas as pd
import sklearn


ROOT = Path("/workspace/dsbench")


def load_json_lines(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [ast.literal_eval(line) for line in handle if line.strip()]


def main() -> None:
    analysis_metadata = load_json_lines(ROOT / "data_analysis" / "data.json")
    modeling_metadata = load_json_lines(ROOT / "data_modeling" / "data.json")
    data_root = ROOT / "data_analysis" / "data"

    challenge_dirs = sorted(
        path for path in data_root.iterdir() if path.is_dir() and path.name.isdigit()
    )
    excel_files = sorted(data_root.glob("*/*.xlsx"))
    question_files = sorted(data_root.glob("*/question*.txt"))

    if len(analysis_metadata) != 38:
        raise RuntimeError(
            f"Expected 38 analysis challenges, found {len(analysis_metadata)}"
        )
    if len(modeling_metadata) != 74:
        raise RuntimeError(
            f"Expected 74 modeling competitions, found {len(modeling_metadata)}"
        )
    if not challenge_dirs or not excel_files or not question_files:
        raise RuntimeError("Processed data_analysis/data is missing or incomplete")

    workbook = excel_files[0]
    excel = pd.ExcelFile(workbook)
    first_sheet = pd.read_excel(workbook, sheet_name=excel.sheet_names[0])

    result = {
        "status": "ok",
        "analysis_challenges": len(analysis_metadata),
        "modeling_competitions": len(modeling_metadata),
        "processed_challenge_dirs": len(challenge_dirs),
        "question_files": len(question_files),
        "excel_files": len(excel_files),
        "sample_workbook": str(workbook.relative_to(ROOT)),
        "sample_sheet": excel.sheet_names[0],
        "sample_shape": list(first_sheet.shape),
        "pandas": pd.__version__,
        "openpyxl": openpyxl.__version__,
        "scikit_learn": sklearn.__version__,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
