from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import pymupdf
import pymupdf4llm


@dataclass(frozen=True)
class PageRecord:
    doc_id: str
    doc_name: str
    page_number: int
    markdown: str
    png_path: Path


def _doc_id(pdf_path: Path) -> str:
    return sha256(pdf_path.read_bytes()).hexdigest()[:16]


def load_document(pdf_path: Path, pages_out_dir: Path, dpi: int = 150) -> list[PageRecord]:
    pdf_path = Path(pdf_path)
    doc_id = _doc_id(pdf_path)
    doc_name = pdf_path.stem
    out_dir = Path(pages_out_dir) / doc_id
    out_dir.mkdir(parents=True, exist_ok=True)

    md_pages = pymupdf4llm.to_markdown(
        str(pdf_path), page_chunks=True, show_progress=False
    )

    fitz_doc = pymupdf.open(pdf_path)
    zoom = dpi / 72
    matrix = pymupdf.Matrix(zoom, zoom)
    records: list[PageRecord] = []
    try:
        for i, page in enumerate(fitz_doc):
            png_path = out_dir / f"p{i + 1:04d}.png"
            if not png_path.exists():
                pix = page.get_pixmap(matrix=matrix, alpha=False)
                pix.save(png_path)
            md = md_pages[i].get("text", "") if i < len(md_pages) else ""
            records.append(PageRecord(
                doc_id=doc_id,
                doc_name=doc_name,
                page_number=i + 1,
                markdown=md,
                png_path=png_path,
            ))
    finally:
        fitz_doc.close()
    return records
