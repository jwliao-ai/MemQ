"""Safe, bounded inspection of GDPval deliverable artifacts."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import zipfile
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List


TEXT_EXTENSIONS = {".txt", ".md", ".py", ".yaml", ".yml", ".json", ".overpassql"}
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}
MEDIA_EXTENSIONS = {".mp3", ".wav", ".mp4", ".mov", ".m4a"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _bounded(text: str, limit: int) -> str:
    text = str(text)
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n...[truncated {len(text) - limit} chars]"


def _verified_images(paths: Iterable[Path]) -> List[Path]:
    from PIL import Image

    valid: List[Path] = []
    for path in paths:
        try:
            with Image.open(path) as image:
                image.verify()
            valid.append(path)
        except Exception:
            path.unlink(missing_ok=True)
    return valid


class ArtifactInspector:
    def __init__(
        self,
        *,
        render_root: str | Path | None = None,
        max_text_chars: int = 30_000,
        max_pdf_pages: int = 8,
        max_sheet_cells: int = 8_000,
        office_renderer: Callable[[Path, Path], List[str]] | None = None,
    ) -> None:
        self.render_root = Path(render_root).resolve() if render_root else None
        self.max_text_chars = int(max_text_chars)
        self.max_pdf_pages = int(max_pdf_pages)
        self.max_sheet_cells = int(max_sheet_cells)
        self.office_renderer = office_renderer

    def inspect(self, artifact_paths: Iterable[str | Path]) -> Dict[str, Any]:
        files = [self.inspect_file(Path(path).resolve()) for path in artifact_paths]
        combined = hashlib.sha256(
            "\n".join(item.get("sha256", "") for item in files).encode()
        ).hexdigest()
        warnings = [
            warning
            for item in files
            for warning in item.get("warnings", [])
        ]
        return {
            "artifact_valid": bool(files) and all(item["valid"] for item in files),
            "artifact_sha256": combined,
            "files": files,
            "warnings": warnings,
            "capabilities": {
                "libreoffice": bool(shutil.which("libreoffice") or shutil.which("soffice")),
                "pdf_renderer": self._has_pdf_renderer(),
                "ffprobe": bool(shutil.which("ffprobe")),
            },
        }

    def inspect_file(self, path: Path) -> Dict[str, Any]:
        base: Dict[str, Any] = {
            "path": str(path),
            "name": path.name,
            "extension": path.suffix.lower(),
            "exists": path.is_file(),
            "valid": False,
            "warnings": [],
            "rendered_files": [],
        }
        if not path.is_file():
            base["warnings"].append("artifact file is missing")
            return base
        base.update({"size_bytes": path.stat().st_size, "sha256": sha256_file(path)})
        try:
            detail = self._inspect_by_type(path)
            base.update(detail)
            base["valid"] = True
        except Exception as exc:
            base["warnings"].append(f"inspection failed: {type(exc).__name__}: {exc}")
        return base

    def _inspect_by_type(self, path: Path) -> Dict[str, Any]:
        extension = path.suffix.lower()
        if extension == ".xlsx":
            return self._inspect_xlsx(path)
        if extension == ".docx":
            return self._inspect_docx(path)
        if extension == ".pptx":
            return self._inspect_pptx(path)
        if extension == ".pdf":
            return self._inspect_pdf(path)
        if extension in IMAGE_EXTENSIONS:
            return self._inspect_image(path)
        if extension in MEDIA_EXTENSIONS:
            return self._inspect_media(path)
        if extension == ".zip":
            return self._inspect_zip(path)
        if extension == ".ipynb":
            return self._inspect_notebook(path)
        if extension in TEXT_EXTENSIONS:
            return {
                "inspection_method": "text_extract",
                "extracted_text": _bounded(
                    path.read_text(encoding="utf-8", errors="replace"),
                    self.max_text_chars,
                ),
            }
        return {
            "inspection_method": "file_manifest_only",
            "warnings": [f"content inspection unavailable for {extension or 'extensionless file'}"],
        }

    def _inspect_xlsx(self, path: Path) -> Dict[str, Any]:
        import openpyxl

        # GDPval contains very large workbooks. Streaming mode keeps a full
        # dataset audit from retaining multiple gigabytes of worksheet cells.
        workbook = openpyxl.load_workbook(
            path, read_only=True, data_only=False, keep_links=True
        )
        sheets: List[Dict[str, Any]] = []
        total_formulas = 0
        error_cells: List[str] = []
        truncated_sheets: List[str] = []
        text: List[str] = []
        for sheet in workbook.worksheets:
            remaining = self.max_sheet_cells
            nonempty = 0
            formulas = 0
            samples: List[str] = []
            for row in sheet.iter_rows():
                for cell in row:
                    if remaining <= 0:
                        break
                    remaining -= 1
                    if cell.value is None:
                        continue
                    nonempty += 1
                    value = str(cell.value)
                    if value.startswith("="):
                        formulas += 1
                    if cell.data_type == "e" or value.startswith(("#DIV/0!", "#VALUE!", "#REF!", "#N/A")):
                        error_cells.append(f"{sheet.title}!{cell.coordinate}={value}")
                    if len(samples) < 200:
                        samples.append(f"{cell.coordinate}: {value}")
                if remaining <= 0:
                    break
            if remaining <= 0:
                truncated_sheets.append(sheet.title)
            total_formulas += formulas
            sheets.append({
                "name": sheet.title,
                "max_row": sheet.max_row,
                "max_column": sheet.max_column,
                "nonempty_cells_scanned": nonempty,
                "formula_cells_scanned": formulas,
                "sample_cells": samples,
            })
            text.append(f"SHEET {sheet.title}\n" + "\n".join(samples))
        external_links = len(getattr(workbook, "_external_links", []) or [])
        rendered = self._render_office(path)
        return {
            "inspection_method": "xlsx_structural",
            "structure": {
                "sheet_names": workbook.sheetnames,
                "sheets": sheets,
                "formula_cells_scanned": total_formulas,
                "error_cells": error_cells[:200],
                "external_links": external_links,
            },
            "extracted_text": _bounded("\n\n".join(text), self.max_text_chars),
            "rendered_files": rendered,
            "warnings": (
                [f"sheet scans truncated at {self.max_sheet_cells} cells: {truncated_sheets}"]
                if truncated_sheets else []
            ),
        }

    def _inspect_docx(self, path: Path) -> Dict[str, Any]:
        from docx import Document

        document = Document(path)
        paragraphs = [paragraph.text for paragraph in document.paragraphs if paragraph.text.strip()]
        table_text: List[str] = []
        for index, table in enumerate(document.tables):
            rows = [" | ".join(cell.text for cell in row.cells) for row in table.rows]
            table_text.append(f"TABLE {index + 1}\n" + "\n".join(rows[:100]))
        sections = [{
            "width": str(section.page_width),
            "height": str(section.page_height),
            "top_margin": str(section.top_margin),
            "bottom_margin": str(section.bottom_margin),
        } for section in document.sections]
        rendered = self._render_office(path)
        warnings = []
        if not rendered:
            warnings.append("DOCX visual rendering unavailable; visual rubrics may be unknown")
        return {
            "inspection_method": "docx_structural",
            "structure": {
                "paragraphs": len(document.paragraphs),
                "tables": len(document.tables),
                "sections": sections,
                "inline_shapes": len(document.inline_shapes),
            },
            "extracted_text": _bounded(
                "\n".join(paragraphs) + "\n\n" + "\n\n".join(table_text),
                self.max_text_chars,
            ),
            "rendered_files": rendered,
            "warnings": warnings,
        }

    def _inspect_pptx(self, path: Path) -> Dict[str, Any]:
        from pptx import Presentation

        presentation = Presentation(path)
        slides: List[Dict[str, Any]] = []
        text: List[str] = []
        for index, slide in enumerate(presentation.slides, 1):
            slide_text = [
                shape.text
                for shape in slide.shapes
                if hasattr(shape, "text") and str(shape.text).strip()
            ]
            slides.append({
                "slide": index,
                "shapes": len(slide.shapes),
                "text": slide_text,
            })
            text.append(f"SLIDE {index}\n" + "\n".join(slide_text))
        rendered = self._render_office(path)
        warnings = []
        if not rendered:
            warnings.append("PPTX visual rendering unavailable; layout rubrics may be unknown")
        return {
            "inspection_method": "pptx_structural",
            "structure": {
                "slides": slides,
                "slide_width": presentation.slide_width,
                "slide_height": presentation.slide_height,
            },
            "extracted_text": _bounded("\n\n".join(text), self.max_text_chars),
            "rendered_files": rendered,
            "warnings": warnings,
        }

    def _has_pdf_renderer(self) -> bool:
        if self.office_renderer is not None:
            return True
        try:
            import pypdfium2  # noqa: F401
            return True
        except Exception:
            return False

    def _render_office(self, path: Path) -> List[str]:
        if self.render_root is None:
            return []
        output_dir = self.render_root / hashlib.sha256(str(path).encode()).hexdigest()[:16]
        existing = _verified_images(sorted(output_dir.glob("*.png"))) if output_dir.is_dir() else []
        if existing:
            return [str(item) for item in existing]
        if self.office_renderer is not None:
            return list(self.office_renderer(path, output_dir))
        executable = shutil.which("libreoffice") or shutil.which("soffice")
        if executable is None:
            return []
        output_dir.mkdir(parents=True, exist_ok=True)
        temporary = output_dir / "office"
        temporary.mkdir(exist_ok=True)
        subprocess.run(
            [executable, "--headless", "--convert-to", "pdf", "--outdir", str(temporary), str(path)],
            capture_output=True, text=True, timeout=180, check=True,
        )
        pdfs = list(temporary.glob("*.pdf"))
        return self._render_pdf(pdfs[0]) if pdfs else []

    def _inspect_pdf(self, path: Path) -> Dict[str, Any]:
        from pypdf import PdfReader

        reader = PdfReader(path)
        text = []
        for page in reader.pages[: self.max_pdf_pages]:
            text.append(page.extract_text() or "")
        rendered = self._render_pdf(path)
        warnings = []
        if len(reader.pages) > self.max_pdf_pages:
            warnings.append(f"PDF inspection limited to first {self.max_pdf_pages} pages")
        if not rendered:
            warnings.append("PDF visual rendering unavailable")
        return {
            "inspection_method": "pdf_extract_and_render",
            "structure": {
                "pages": len(reader.pages),
                "metadata": {str(key): str(value) for key, value in (reader.metadata or {}).items()},
            },
            "extracted_text": _bounded("\n\n".join(text), self.max_text_chars),
            "rendered_files": rendered,
            "warnings": warnings,
        }

    def _render_pdf(self, path: Path) -> List[str]:
        if self.render_root is None:
            return []
        output_dir = self.render_root / path.stem
        existing = _verified_images(sorted(output_dir.glob("*.png"))) if output_dir.is_dir() else []
        if existing:
            return [str(item) for item in existing]
        if self.office_renderer is not None:
            return list(self.office_renderer(path, output_dir))
        if not self._has_pdf_renderer():
            return []
        import pypdfium2

        output_dir.mkdir(parents=True, exist_ok=True)
        pdf = pypdfium2.PdfDocument(str(path))
        rendered = []
        for index in range(min(len(pdf), self.max_pdf_pages)):
            image = pdf[index].render(scale=1.5).to_pil()
            output = output_dir / f"page-{index + 1:03d}.png"
            image.save(output)
            rendered.append(str(output))
        return rendered

    def _inspect_image(self, path: Path) -> Dict[str, Any]:
        from PIL import Image

        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            return {
                "inspection_method": "image_verify",
                "structure": {
                    "width": image.width,
                    "height": image.height,
                    "mode": image.mode,
                    "format": image.format,
                },
                "rendered_files": [str(path)],
            }

    def _inspect_media(self, path: Path) -> Dict[str, Any]:
        if not shutil.which("ffprobe"):
            return {
                "inspection_method": "media_manifest_only",
                "warnings": ["ffprobe unavailable; media content is not inspected"],
            }
        result = subprocess.run(
            ["ffprobe", "-v", "error", "-show_format", "-show_streams", "-of", "json", str(path)],
            capture_output=True,
            text=True,
            timeout=60,
            check=True,
        )
        return {"inspection_method": "ffprobe", "structure": json.loads(result.stdout)}

    def _inspect_zip(self, path: Path) -> Dict[str, Any]:
        with zipfile.ZipFile(path) as archive:
            entries = archive.infolist()
            return {
                "inspection_method": "zip_manifest",
                "structure": {
                    "entries": [item.filename for item in entries[:500]],
                    "entry_count": len(entries),
                    "uncompressed_bytes": sum(item.file_size for item in entries),
                },
                "warnings": (["ZIP entry list truncated"] if len(entries) > 500 else []),
            }

    def _inspect_notebook(self, path: Path) -> Dict[str, Any]:
        notebook = json.loads(path.read_text(encoding="utf-8"))
        cells = notebook.get("cells", [])
        text = []
        for index, cell in enumerate(cells[:200], 1):
            source = "".join(cell.get("source", []))
            text.append(f"CELL {index} [{cell.get('cell_type')}]\n{source}")
        return {
            "inspection_method": "notebook_structural",
            "structure": {
                "cells": len(cells),
                "cell_types": {
                    kind: sum(1 for cell in cells if cell.get("cell_type") == kind)
                    for kind in {cell.get("cell_type") for cell in cells}
                },
            },
            "extracted_text": _bounded("\n\n".join(text), self.max_text_chars),
        }
