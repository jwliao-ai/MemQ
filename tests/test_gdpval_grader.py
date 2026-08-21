import json
from pathlib import Path

import pytest

from mrl_tg.gdpval_eval.artifacts import ArtifactInspector
from mrl_tg.gdpval_eval.grader import (
    GDPvalLocalRubricGrader,
    _compact_inspection,
    _validate_grades,
    aggregate_local_grades,
    ingest_official_automated_result,
)


def _rubrics():
    return [
        {"rubric_item_id": "positive", "score": 2, "criterion": "Contains title", "tags": []},
        {"rubric_item_id": "penalty", "score": -1, "criterion": "Contains an error", "tags": []},
    ]


def test_local_score_keeps_penalties_and_is_not_official(tmp_path):
    artifact = tmp_path / "answer.txt"
    artifact.write_text("Title\nAnswer")
    inspection = ArtifactInspector().inspect([artifact])
    result = aggregate_local_grades(
        task_id="task",
        rubrics=_rubrics(),
        grades=[
            {"rubric_item_id": "positive", "verdict": "met", "confidence": 1, "evidence": ["Title"], "inspection_method": "text_extract"},
            {"rubric_item_id": "penalty", "verdict": "met", "confidence": 1, "evidence": ["error"], "inspection_method": "content_judge"},
        ],
        inspection=inspection,
        grader_model="judge",
    )
    assert result["raw_points"] == 1
    assert result["local_proxy_score"] == 0.5
    assert result["penalty_points"] == -1
    assert result["is_official"] is False
    assert result["official_preference"] is None


def test_invalid_chunks_become_unknown_without_aborting(tmp_path):
    class BrokenProvider:
        model = "broken"

        @staticmethod
        def generate(*args, **kwargs):
            return "not json"

    artifact = tmp_path / "answer.txt"
    artifact.write_text("answer")
    grader = GDPvalLocalRubricGrader(
        BrokenProvider(),
        inspector=ArtifactInspector(),
        max_attempts=2,
    )
    result = grader.grade(
        task_id="task",
        task_prompt="do work",
        rubrics=_rubrics(),
        artifact_paths=[str(artifact)],
    )
    assert result["gradable"] is False
    assert result["local_proxy_score"] is None
    assert result["summary"]["unknown"] == 2
    assert result["warnings"]


def test_single_object_evidence_is_preserved_as_diagnostic_text():
    grades = _validate_grades(
        {
            "grades": [{
                "rubric_item_id": "positive",
                "verdict": "met",
                "confidence": 0.9,
                "evidence": {"source": "answer.txt", "detail": "title present"},
            }]
        },
        [_rubrics()[0]],
    )
    assert len(grades[0]["evidence"]) == 1
    assert "title present" in grades[0]["evidence"][0]


def test_compact_inspection_bounds_each_file_text():
    compact = _compact_inspection({
        "artifact_valid": True,
        "files": [{
            "name": "answer.txt",
            "extension": ".txt",
            "valid": True,
            "extracted_text": "x" * 10_000,
            "structure": {"cells": list(range(10_000))},
        }],
        "warnings": [],
    }, text_budget=200)
    assert len(compact["files"][0]["extracted_text"]) == 200
    assert len(compact["files"][0]["structure"]) <= 1_500


def test_official_result_namespace_is_separate():
    result = ingest_official_automated_result(task_id="task", preference=0.5)
    assert result["is_official"] is True
    assert result["primary_gdpval_metric"] is False
    assert result["local_proxy_score"] is None


def test_text_and_zip_inspection(tmp_path):
    text = tmp_path / "answer.txt"
    text.write_text("hello")
    inspection = ArtifactInspector().inspect([text])
    assert inspection["artifact_valid"] is True
    assert inspection["files"][0]["extracted_text"] == "hello"


def test_xlsx_scan_budget_applies_to_each_sheet(tmp_path):
    openpyxl = pytest.importorskip("openpyxl")

    path = tmp_path / "workbook.xlsx"
    workbook = openpyxl.Workbook()
    first = workbook.active
    first.title = "Large"
    for row in range(1, 8):
        first.cell(row=row, column=1, value=f"row-{row}")
    second = workbook.create_sheet("Calculation")
    second["A1"] = "90% confidence"
    workbook.save(path)

    inspection = ArtifactInspector(max_sheet_cells=5).inspect([path])

    sheets = inspection["files"][0]["structure"]["sheets"]
    assert sheets[1]["sample_cells"] == ["A1: 90% confidence"]


def test_pdf_rendering_prefers_isolated_renderer(tmp_path):
    rendered = tmp_path / "page.png"
    rendered.write_bytes(b"png")
    calls = []

    def renderer(path, output_dir):
        calls.append((path, output_dir))
        return [str(rendered)]

    inspector = ArtifactInspector(
        render_root=tmp_path / "renders",
        office_renderer=renderer,
    )
    source = tmp_path / "source.pdf"
    source.write_bytes(b"%PDF")

    assert inspector._render_pdf(source) == [str(rendered)]
    assert calls and calls[0][0] == source


def test_invalid_cached_pdf_render_is_replaced(tmp_path):
    render_root = tmp_path / "renders"
    cached_dir = render_root / "source"
    cached_dir.mkdir(parents=True)
    broken = cached_dir / "page-001.png"
    broken.write_bytes(b"not an image")
    replacement = tmp_path / "replacement.png"
    from PIL import Image
    Image.new("RGB", (8, 8), "white").save(replacement)
    calls = []

    def renderer(path, output_dir):
        calls.append((path, output_dir))
        return [str(replacement)]

    inspector = ArtifactInspector(render_root=render_root, office_renderer=renderer)
    source = tmp_path / "source.pdf"
    source.write_bytes(b"%PDF")

    assert inspector._render_pdf(source) == [str(replacement)]
    assert not broken.exists()
    assert calls
