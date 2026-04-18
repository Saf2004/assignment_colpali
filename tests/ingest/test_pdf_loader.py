from pathlib import Path
import pymupdf
import pytest

from src.ingest.pdf_loader import load_document, PageRecord


@pytest.fixture
def tiny_pdf(tmp_path: Path) -> Path:
    doc = pymupdf.open()
    for i, text in enumerate(["Hello page one.", "Second page here."]):
        page = doc.new_page()
        page.insert_text((72, 100), text, fontsize=14)
    out = tmp_path / "tiny.pdf"
    doc.save(out)
    doc.close()
    return out


def test_load_document_returns_one_record_per_page(tiny_pdf, tmp_path):
    records = load_document(tiny_pdf, pages_out_dir=tmp_path / "pages")
    assert len(records) == 2
    assert all(isinstance(r, PageRecord) for r in records)


def test_page_record_has_markdown_and_png(tiny_pdf, tmp_path):
    records = load_document(tiny_pdf, pages_out_dir=tmp_path / "pages")
    r = records[0]
    assert "Hello page one" in r.markdown
    assert r.png_path.exists()
    assert r.png_path.suffix == ".png"
    assert r.page_number == 1


def test_doc_id_is_content_hash(tiny_pdf, tmp_path):
    records = load_document(tiny_pdf, pages_out_dir=tmp_path / "pages")
    assert len(records[0].doc_id) == 16
    assert records[0].doc_id == records[1].doc_id
