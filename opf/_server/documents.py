"""Document extraction helpers for queued document jobs."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .errors import UnprocessableDocumentError, UnsupportedMediaTypeError


SUPPORTED_DOCUMENT_EXTENSIONS = frozenset({".pdf", ".txt", ".docx", ".xlsx", ".pptx"})


@dataclass(frozen=True)
class ExtractedDocument:
    """Normalized document payload passed to the redaction engine."""

    filename: str
    media_type: str
    text: str
    extraction_warnings: tuple[str, ...] = ()

    def source_metadata(self) -> dict[str, object]:
        return {
            "kind": "document",
            "filename": self.filename,
            "media_type": self.media_type,
            "extracted_text_length": len(self.text),
            "extraction_warnings": list(self.extraction_warnings),
        }


def _normalize_text(text: str) -> str:
    normalized_lines = [line.rstrip() for line in text.splitlines()]
    normalized = "\n".join(normalized_lines).strip()
    if not normalized:
        raise UnprocessableDocumentError("The document did not contain extractable text.")
    return normalized


def detect_media_type(path: str | Path) -> str:
    suffix = Path(path).suffix.lower()
    if suffix == ".pdf":
        return "application/pdf"
    if suffix == ".txt":
        return "text/plain"
    if suffix == ".docx":
        return "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    if suffix == ".xlsx":
        return "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    if suffix == ".pptx":
        return "application/vnd.openxmlformats-officedocument.presentationml.presentation"
    raise UnsupportedMediaTypeError(filename=Path(path).name)


def _extract_pdf_text(path: Path) -> str:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    parts: list[str] = []
    for page in reader.pages:
        parts.append(page.extract_text() or "")
    return _normalize_text("\n\n".join(parts))


def _extract_txt_text(path: Path) -> str:
    try:
        return _normalize_text(path.read_text(encoding="utf-8"))
    except UnicodeDecodeError as exc:
        raise UnprocessableDocumentError(
            "TXT documents must be UTF-8 encoded.",
            details={"filename": path.name},
        ) from exc


def _extract_docx_text(path: Path) -> str:
    from docx import Document

    document = Document(str(path))
    paragraphs = [paragraph.text for paragraph in document.paragraphs]
    return _normalize_text("\n".join(paragraphs))


def _extract_xlsx_text(path: Path) -> str:
    from openpyxl import load_workbook

    workbook = load_workbook(filename=str(path), read_only=True, data_only=True)
    parts: list[str] = []
    for worksheet in workbook.worksheets:
        rows: list[str] = []
        for row in worksheet.iter_rows(values_only=True):
            values = [str(cell) for cell in row if cell is not None and str(cell).strip()]
            if values:
                rows.append("\t".join(values))
        if rows:
            parts.append(f"[Sheet: {worksheet.title}]\n" + "\n".join(rows))
    return _normalize_text("\n\n".join(parts))


def _extract_pptx_text(path: Path) -> str:
    from pptx import Presentation

    presentation = Presentation(str(path))
    slides: list[str] = []
    for index, slide in enumerate(presentation.slides, start=1):
        texts: list[str] = []
        for shape in slide.shapes:
            if hasattr(shape, "text") and shape.text:
                texts.append(str(shape.text))
        if texts:
            slides.append(f"[Slide {index}]\n" + "\n".join(texts))
    return _normalize_text("\n\n".join(slides))


def extract_document_text(path: str | Path, media_type: str | None = None) -> ExtractedDocument:
    """Extract normalized text from one supported document."""
    file_path = Path(path)
    detected_media_type = detect_media_type(file_path)
    effective_media_type = detected_media_type if media_type is None else media_type
    suffix = file_path.suffix.lower()
    if suffix not in SUPPORTED_DOCUMENT_EXTENSIONS:
        raise UnsupportedMediaTypeError(filename=file_path.name)
    if suffix == ".pdf":
        text = _extract_pdf_text(file_path)
    elif suffix == ".txt":
        text = _extract_txt_text(file_path)
    elif suffix == ".docx":
        text = _extract_docx_text(file_path)
    elif suffix == ".xlsx":
        text = _extract_xlsx_text(file_path)
    else:
        text = _extract_pptx_text(file_path)
    return ExtractedDocument(
        filename=file_path.name,
        media_type=effective_media_type,
        text=text,
    )
