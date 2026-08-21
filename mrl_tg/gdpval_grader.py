"""Local rubric proxy grading and official GDPval result ingestion."""

from __future__ import annotations

import hashlib
import base64
import io
import json
import mimetypes
import re
from pathlib import Path
from typing import Any, Dict, List, Protocol, Sequence

from .gdpval_artifacts import ArtifactInspector


LOCAL_GRADER_SYSTEM = """
You are a strict artifact evaluator for the public GDPval rubrics.
Judge each rubric independently from the task request, supporting reference-file
inspection, and submitted artifact inspection. Do not infer that a criterion is
met without concrete evidence. Use UNKNOWN when the available inspection cannot
establish the answer, especially for visual, audio, executable, or external-data
criteria. A negative rubric weight is still judged the same way: MET means the
undesirable condition occurred. Treat words such as "exactly" and "basename"
literally: version suffixes, extra words, and renamed sheets do not match an
exact requirement (for example, "Sample v2" is not "Sample"). Return valid JSON only.
""".strip()


class LLMProvider(Protocol):
    model: str

    def generate(self, messages: List[Dict[str, Any]], **kwargs: Any) -> str: ...


def _clean_json(text: str) -> Dict[str, Any]:
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", str(text).strip())
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start < 0 or end <= start:
            raise
        return json.loads(cleaned[start : end + 1])


def grader_prompt_hash() -> str:
    return hashlib.sha256(LOCAL_GRADER_SYSTEM.encode()).hexdigest()


def _rubric_prompt(
    *,
    task_prompt: str,
    rubrics: Sequence[Dict[str, Any]],
    artifact_inspection: Dict[str, Any],
    reference_inspection: Dict[str, Any],
) -> str:
    indexed = [{
        "rubric_item_id": str(item["rubric_item_id"]),
        "weight": float(item["score"]),
        "criterion": str(item["criterion"]),
    } for item in rubrics]
    return f"""TASK REQUEST:
{task_prompt}

REFERENCE FILE INSPECTION:
{json.dumps(_compact_inspection(reference_inspection, text_budget=1_500), ensure_ascii=False, default=str)}

SUBMITTED ARTIFACT INSPECTION:
{json.dumps(_compact_inspection(artifact_inspection, text_budget=6_000), ensure_ascii=False, default=str)}

RUBRICS:
{json.dumps(indexed, ensure_ascii=False, indent=2)}

Return exactly one grade for every rubric_item_id:
{{
  "grades": [
    {{
      "rubric_item_id": "id",
      "verdict": "met|not_met|unknown",
      "confidence": 0.0,
      "evidence": ["specific file, sheet, cell, page, slide, or extracted statement"],
      "inspection_method": "xlsx_structural|docx_structural|pptx_structural|pdf_extract_and_render|visual_judge|content_judge|unsupported"
    }}
  ]
}}
"""


def _compact_inspection(
    inspection: Dict[str, Any], *, text_budget: int
) -> Dict[str, Any]:
    """Keep grader requests below the multimodal endpoint's stable context size."""
    files = []
    remaining = int(text_budget) * max(1, len(inspection.get("files", [])))
    for item in inspection.get("files", []):
        text = str(item.get("extracted_text") or "")
        allowed = min(int(text_budget), remaining)
        files.append({
            "name": item.get("name"),
            "extension": item.get("extension"),
            "valid": item.get("valid"),
            "size_bytes": item.get("size_bytes"),
            "inspection_method": item.get("inspection_method"),
            "structure": str(item.get("structure") or "")[:1_500],
            "extracted_text": text[:allowed],
            "warnings": list(item.get("warnings") or [])[:5],
        })
        remaining -= allowed
    return {
        "artifact_valid": inspection.get("artifact_valid"),
        "files": files,
        "warnings": list(inspection.get("warnings") or [])[:20],
    }


def _validate_grades(
    payload: Dict[str, Any], rubrics: Sequence[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    grades = payload.get("grades")
    if not isinstance(grades, list):
        raise ValueError("grader response is missing grades")
    expected = [str(item["rubric_item_id"]) for item in rubrics]
    by_id: Dict[str, Dict[str, Any]] = {}
    for grade in grades:
        rubric_id = str(grade.get("rubric_item_id", ""))
        verdict = str(grade.get("verdict", "")).lower()
        if rubric_id not in expected or rubric_id in by_id:
            raise ValueError(f"unexpected or duplicate rubric_item_id: {rubric_id}")
        if verdict not in {"met", "not_met", "unknown"}:
            raise ValueError(f"invalid verdict for {rubric_id}: {verdict}")
        confidence = float(grade.get("confidence", 0.0))
        if not 0.0 <= confidence <= 1.0:
            raise ValueError(f"invalid confidence for {rubric_id}: {confidence}")
        evidence = grade.get("evidence") or []
        if not isinstance(evidence, list):
            # Models occasionally return a single string or object despite the
            # requested list schema. Evidence is diagnostic only, so preserve
            # the grade rather than discarding an otherwise valid rubric chunk.
            evidence = [evidence]
        by_id[rubric_id] = {
            "rubric_item_id": rubric_id,
            "verdict": verdict,
            "confidence": confidence,
            "evidence": [str(item) for item in evidence],
            "inspection_method": str(grade.get("inspection_method") or "content_judge"),
        }
    missing = [rubric_id for rubric_id in expected if rubric_id not in by_id]
    if missing:
        raise ValueError(f"grader response omitted rubric IDs: {missing}")
    return [by_id[rubric_id] for rubric_id in expected]


def aggregate_local_grades(
    *,
    task_id: str,
    rubrics: Sequence[Dict[str, Any]],
    grades: Sequence[Dict[str, Any]],
    inspection: Dict[str, Any],
    grader_model: str,
    warnings: Sequence[str] = (),
    min_score_coverage: float = 0.8,
) -> Dict[str, Any]:
    if len(rubrics) != len(grades):
        raise ValueError("rubric and grade counts differ")
    combined = []
    for rubric, grade in zip(rubrics, grades, strict=True):
        weight = float(rubric["score"])
        met = grade["verdict"] == "met"
        earned = weight if met else 0.0
        combined.append({
            **grade,
            "criterion": str(rubric["criterion"]),
            "weight": weight,
            "earned_points": earned,
            "tags": list(rubric.get("tags") or []),
        })
    positive_available = sum(max(0.0, item["weight"]) for item in combined)
    positive_earned = sum(
        item["earned_points"] for item in combined if item["weight"] > 0
    )
    penalty_points = sum(
        item["earned_points"] for item in combined if item["weight"] < 0
    )
    raw_points = positive_earned + penalty_points
    provisional = (
        min(1.0, max(0.0, raw_points / positive_available))
        if positive_available > 0 else None
    )
    total_weight = sum(abs(item["weight"]) for item in combined)
    known_weight = sum(
        abs(item["weight"]) for item in combined if item["verdict"] != "unknown"
    )
    coverage = known_weight / total_weight if total_weight else 0.0
    artifact_valid = bool(inspection.get("artifact_valid"))
    gradable = artifact_valid and coverage >= float(min_score_coverage)
    counts = {
        verdict: sum(item["verdict"] == verdict for item in combined)
        for verdict in ("met", "not_met", "unknown")
    }
    critical = [
        item["criterion"]
        for item in combined
        if item["verdict"] == "met" and item["weight"] < 0
    ]
    return {
        "task_id": str(task_id),
        "metric_namespace": "gdpval_local_rubric_proxy",
        "is_official": False,
        "primary_gdpval_metric": False,
        "gradable": gradable,
        "artifact_valid": artifact_valid,
        "artifact_files": [item.get("name") for item in inspection.get("files", [])],
        "artifact_sha256": inspection.get("artifact_sha256"),
        "raw_points": raw_points,
        "positive_points_earned": positive_earned,
        "positive_points_available": positive_available,
        "penalty_points": penalty_points,
        "score_coverage": coverage,
        "provisional_local_proxy_score": provisional,
        "local_proxy_score": provisional if gradable else None,
        "official_preference": None,
        "rubric_grades": combined,
        "summary": {
            "satisfied": counts["met"],
            "unsatisfied": counts["not_met"],
            "unknown": counts["unknown"],
            "critical_failures": critical,
        },
        "warnings": list(inspection.get("warnings", [])) + list(warnings),
        "grader_model": grader_model,
        "grader_prompt_hash": grader_prompt_hash(),
    }


class GDPvalLocalRubricGrader:
    def __init__(
        self,
        provider: LLMProvider,
        *,
        inspector: ArtifactInspector,
        max_rubrics_per_call: int = 20,
        max_attempts: int = 3,
        min_score_coverage: float = 0.8,
        max_visuals_per_call: int = 12,
        max_visual_payload_bytes: int = 8 * 1024 * 1024,
        max_visual_edge: int = 1280,
    ) -> None:
        self.provider = provider
        self.inspector = inspector
        self.max_rubrics_per_call = int(max_rubrics_per_call)
        self.max_attempts = int(max_attempts)
        self.min_score_coverage = float(min_score_coverage)
        self.max_visuals_per_call = int(max_visuals_per_call)
        self.max_visual_payload_bytes = int(max_visual_payload_bytes)
        self.max_visual_edge = int(max_visual_edge)

    def _multimodal_content(
        self,
        prompt: str,
        artifact: Dict[str, Any],
        references: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        candidates: List[Path] = []
        for inspection in (artifact, references):
            for file_info in inspection.get("files", []):
                for rendered in file_info.get("rendered_files", []):
                    path = Path(str(rendered))
                    if path.is_file() and path.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}:
                        candidates.append(path)
        # Submitted artifacts are listed first. Preserve file coverage before
        # filling extra pages from long documents.
        unique: List[Path] = []
        seen = set()
        for path in candidates:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest not in seen:
                seen.add(digest)
                unique.append(path)
        content: List[Dict[str, Any]] = [{"type": "text", "text": prompt}]
        payload_bytes = 0
        selected = 0
        for path in unique:
            if selected >= self.max_visuals_per_call:
                break
            try:
                data_bytes = self._compressed_visual(path)
            except Exception:
                continue
            if payload_bytes + len(data_bytes) > self.max_visual_payload_bytes:
                continue
            payload_bytes += len(data_bytes)
            selected += 1
            data = base64.b64encode(data_bytes).decode()
            content.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{data}"},
            })
        return content

    def _compressed_visual(self, path: Path) -> bytes:
        from PIL import Image

        with Image.open(path) as source:
            image = source.convert("RGB")
            image.thumbnail((self.max_visual_edge, self.max_visual_edge))
            buffer = io.BytesIO()
            image.save(buffer, format="JPEG", quality=72, optimize=True)
        return buffer.getvalue()

    def grade(
        self,
        *,
        task_id: str,
        task_prompt: str,
        rubrics: Sequence[Dict[str, Any]],
        artifact_paths: Sequence[str],
        reference_paths: Sequence[str] = (),
    ) -> Dict[str, Any]:
        artifact = self.inspector.inspect(artifact_paths)
        # Reference files establish facts and constraints, but rendering every
        # source workbook/PDF is both redundant and the dominant grader cost.
        # Keep their bounded structural/text inspection and reserve visual
        # evidence for the submitted artifact under evaluation.
        reference_inspector = ArtifactInspector(
            max_text_chars=self.inspector.max_text_chars,
            max_pdf_pages=self.inspector.max_pdf_pages,
            max_sheet_cells=self.inspector.max_sheet_cells,
        )
        references = reference_inspector.inspect(reference_paths) if reference_paths else {
            "artifact_valid": True,
            "files": [],
            "warnings": [],
        }
        all_grades: List[Dict[str, Any]] = []
        warnings: List[str] = []
        for offset in range(0, len(rubrics), self.max_rubrics_per_call):
            chunk = list(rubrics[offset : offset + self.max_rubrics_per_call])
            prompt = _rubric_prompt(
                task_prompt=task_prompt,
                rubrics=chunk,
                artifact_inspection=artifact,
                reference_inspection=references,
            )
            last_error = ""
            for _ in range(self.max_attempts):
                try:
                    response = self.provider.generate(
                        [
                            {"role": "system", "content": LOCAL_GRADER_SYSTEM},
                            {"role": "user", "content": self._multimodal_content(
                                prompt + (
                                    f"\nPrevious attempt failed: {last_error}"
                                    if last_error else ""
                                ),
                                artifact,
                                references,
                            )},
                        ],
                        temperature=0.0,
                        # Grading is a compact JSON classification task. A
                        # bounded response prevents a malformed chunk from
                        # monopolizing the dedicated judge for minutes.
                        max_tokens=2048,
                        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
                    )
                    all_grades.extend(_validate_grades(_clean_json(response), chunk))
                    break
                except Exception as exc:
                    last_error = f"{type(exc).__name__}: {exc}"
            else:
                warnings.append(
                    f"rubric chunk {offset}:{offset + len(chunk)} skipped after "
                    f"{self.max_attempts} invalid responses: {last_error}"
                )
                all_grades.extend({
                    "rubric_item_id": str(item["rubric_item_id"]),
                    "verdict": "unknown",
                    "confidence": 0.0,
                    "evidence": [],
                    "inspection_method": "unsupported",
                } for item in chunk)
        return aggregate_local_grades(
            task_id=task_id,
            rubrics=rubrics,
            grades=all_grades,
            inspection=artifact,
            grader_model=str(getattr(self.provider, "model", "unknown")),
            warnings=warnings,
            min_score_coverage=self.min_score_coverage,
        )


def ingest_official_automated_result(
    *, task_id: str, preference: float, rationale: str = ""
) -> Dict[str, Any]:
    preference = float(preference)
    if preference not in {0.0, 0.5, 1.0}:
        raise ValueError("official GDPval preference must be 0, 0.5, or 1")
    return {
        "task_id": str(task_id),
        "metric_namespace": "openai_gdpval_experimental_automated_grader",
        "is_official": True,
        "primary_gdpval_metric": False,
        "official_preference": preference,
        "rationale": str(rationale),
        "source": "evals.openai.com",
        "local_proxy_score": None,
    }
