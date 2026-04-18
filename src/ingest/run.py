from pathlib import Path
from typing import Any, Sequence

import numpy as np
from qdrant_client import QdrantClient

from src.common.logging import get_logger
from src.common.paths import INDEX_DIR, PAGES_DIR, PDFS_DIR, ensure_data_dirs
from src.ingest.index_builder import IndexBuilder
from src.ingest.page_embedder import PageEmbedder
from src.ingest.pdf_loader import load_document
from src.ingest.text_chunker import chunk_markdown
from src.ingest.text_embedder import TextEmbedder

log = get_logger(__name__)

QDRANT_PATH_NAME = "qdrant"


def _open_client(index_dir: Path) -> QdrantClient:
    path = index_dir / QDRANT_PATH_NAME
    path.mkdir(parents=True, exist_ok=True)
    return QdrantClient(path=str(path))


def ingest_all(
    pdf_paths: Sequence[Path],
    pages_dir: Path = PAGES_DIR,
    index_dir: Path = INDEX_DIR,
) -> dict[str, Any]:
    pages_dir = Path(pages_dir)
    index_dir = Path(index_dir)
    pages_dir.mkdir(parents=True, exist_ok=True)
    index_dir.mkdir(parents=True, exist_ok=True)

    client = _open_client(index_dir)
    builder = IndexBuilder(client=client, bm25_path=index_dir / "bm25.pkl")

    text_embedder = TextEmbedder()
    page_embedder = PageEmbedder()

    all_chunks = []
    all_page_records = []
    for pdf in pdf_paths:
        log.info("Ingesting %s", pdf)
        records = load_document(Path(pdf), pages_out_dir=pages_dir)
        all_page_records.extend(records)
        for r in records:
            all_chunks.extend(chunk_markdown(
                r.markdown, doc_id=r.doc_id, doc_name=r.doc_name, page_number=r.page_number,
            ))

    chunk_vecs = (
        text_embedder.embed([c.markdown for c in all_chunks])
        if all_chunks
        else np.zeros((0, 384), dtype=np.float32)
    )
    if all_chunks:
        builder.add_text_chunks(all_chunks, chunk_vecs)

    page_paths = [r.png_path for r in all_page_records]
    page_vecs = page_embedder.embed_pages(page_paths) if page_paths else []
    page_payloads = [
        {
            "doc_id": r.doc_id,
            "doc_name": r.doc_name,
            "page_number": r.page_number,
            "png_path": str(r.png_path),
        }
        for r in all_page_records
    ]
    page_ids = [f"{r.doc_id}:{r.page_number}" for r in all_page_records]
    if page_vecs:
        builder.add_page_vectors(page_ids, page_vecs, page_payloads, patch_dim=page_embedder.patch_dim)

    return {
        "documents": len({r.doc_id for r in all_page_records}),
        "pages": len(all_page_records),
        "chunks": len(all_chunks),
    }


def main() -> None:
    ensure_data_dirs()
    pdfs = sorted(PDFS_DIR.glob("*.pdf"))
    if not pdfs:
        log.error("No PDFs found in %s", PDFS_DIR)
        return
    summary = ingest_all(pdfs)
    log.info("Ingest complete: %s", summary)


if __name__ == "__main__":
    main()
