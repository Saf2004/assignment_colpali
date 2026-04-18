import re
from typing import Any

from src.retrieval.retriever import RetrievalBundle

_CITE_RE = re.compile(r"\[([^\]\s]+)\s+p\.(\d+)\]")


def extract_citations(answer: str, bundle: RetrievalBundle) -> list[dict[str, Any]]:
    page_lookup = {(p["doc_name"], p["page_number"]): p for p in bundle.page_images}
    chunk_lookup = {(c["doc_name"], c["page_number"]): c for c in bundle.text_chunks}
    out: list[dict[str, Any]] = []
    seen: set[tuple[str, int]] = set()
    for m in _CITE_RE.finditer(answer):
        doc_name = m.group(1)
        page = int(m.group(2))
        key = (doc_name, page)
        if key in seen:
            continue
        seen.add(key)
        out.append({
            "doc_name": doc_name,
            "page_number": page,
            "png_path": page_lookup.get(key, {}).get("png_path"),
            "text_excerpt": chunk_lookup.get(key, {}).get("markdown", "")[:240],
        })
    return out
