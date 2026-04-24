from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from opf._server.documents import extract_document_text
from opf._server.errors import UnprocessableDocumentError, UnsupportedMediaTypeError


def test_extract_txt_document(tmp_path: Path):
    path = tmp_path / "sample.txt"
    path.write_text("hello\nworld\n", encoding="utf-8")
    document = extract_document_text(path)
    assert document.text == "hello\nworld"
    assert document.media_type == "text/plain"


def test_extract_pdf_document_with_mock(monkeypatch, tmp_path: Path):
    class FakePage:
        def __init__(self, text: str) -> None:
            self._text = text

        def extract_text(self) -> str:
            return self._text

    class FakeReader:
        def __init__(self, _path: str) -> None:
            self.pages = [FakePage("page one"), FakePage("page two")]

    monkeypatch.setattr("pypdf.PdfReader", FakeReader)
    path = tmp_path / "sample.pdf"
    path.write_bytes(b"%PDF-1.0")
    document = extract_document_text(path)
    assert document.text == "page one\n\npage two"


def test_extract_docx_document_with_mock(monkeypatch, tmp_path: Path):
    fake_document = SimpleNamespace(
        paragraphs=[SimpleNamespace(text="alpha"), SimpleNamespace(text="beta")]
    )
    monkeypatch.setattr("docx.Document", lambda _path: fake_document)
    path = tmp_path / "sample.docx"
    path.write_bytes(b"docx")
    document = extract_document_text(path)
    assert document.text == "alpha\nbeta"


def test_extract_xlsx_document_with_mock(monkeypatch, tmp_path: Path):
    fake_sheet = SimpleNamespace(
        title="Data",
        iter_rows=lambda values_only=True: [("a", "b"), (None, "c")],
    )
    fake_workbook = SimpleNamespace(worksheets=[fake_sheet])
    monkeypatch.setattr(
        "openpyxl.load_workbook",
        lambda filename, read_only, data_only: fake_workbook,
    )
    path = tmp_path / "sample.xlsx"
    path.write_bytes(b"xlsx")
    document = extract_document_text(path)
    assert document.text == "[Sheet: Data]\na\tb\nc"


def test_extract_pptx_document_with_mock(monkeypatch, tmp_path: Path):
    fake_slide = SimpleNamespace(shapes=[SimpleNamespace(text="slide title"), SimpleNamespace(text="body")])
    fake_presentation = SimpleNamespace(slides=[fake_slide])
    monkeypatch.setattr("pptx.Presentation", lambda _path: fake_presentation)
    path = tmp_path / "sample.pptx"
    path.write_bytes(b"pptx")
    document = extract_document_text(path)
    assert document.text == "[Slide 1]\nslide title\nbody"


def test_extract_document_rejects_unsupported_extension(tmp_path: Path):
    path = tmp_path / "sample.bin"
    path.write_bytes(b"data")
    with pytest.raises(UnsupportedMediaTypeError):
        extract_document_text(path)


def test_extract_document_rejects_empty_pdf(monkeypatch, tmp_path: Path):
    class FakeReader:
        def __init__(self, _path: str) -> None:
            self.pages = [SimpleNamespace(extract_text=lambda: "")]

    monkeypatch.setattr("pypdf.PdfReader", FakeReader)
    path = tmp_path / "empty.pdf"
    path.write_bytes(b"%PDF-1.0")
    with pytest.raises(UnprocessableDocumentError):
        extract_document_text(path)
