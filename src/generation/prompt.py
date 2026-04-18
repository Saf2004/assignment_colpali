import base64
from pathlib import Path
from typing import Any

from src.retrieval.retriever import RetrievalBundle

SYSTEM = """You are an expert analyst answering questions about IMF Article IV
reports. Ground every factual claim in the provided context. After each fact,
cite with [doc_name p.N]. If the answer isn't in the context, say
'I cannot find this in the provided documents.' Be concise."""


def _png_to_data_url(path: Path) -> str:
    data = path.read_bytes()
    b64 = base64.b64encode(data).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _format_text_block(chunks: list[dict[str, Any]]) -> str:
    lines = []
    for c in chunks:
        header = f"[{c['doc_name']} p.{c['page_number']}, §{c.get('section_path', '')}]"
        lines.append(header + "\n" + c["markdown"].strip())
    return "\n---\n".join(lines) if lines else "(no text context)"


def build_messages(bundle: RetrievalBundle) -> list[dict[str, Any]]:
    content: list[dict[str, Any]] = []
    text_block = (
        f"Question: {bundle.query}\n\n"
        f"Text context:\n---\n{_format_text_block(bundle.text_chunks)}\n---\n\n"
        f"Page images follow. Use them to read tables and figures."
    )
    content.append({"type": "text", "text": text_block})
    for page in bundle.page_images:
        path = Path(page["png_path"])
        if not path.exists():
            continue
        content.append({
            "type": "image_url",
            "image_url": {"url": _png_to_data_url(path)},
        })
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": content},
    ]
