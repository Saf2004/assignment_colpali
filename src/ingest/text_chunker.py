from dataclasses import dataclass
import re
import tiktoken


@dataclass(frozen=True)
class TextChunk:
    chunk_id: str
    doc_id: str
    doc_name: str
    page_number: int
    section_path: str
    markdown: str
    token_count: int


_ENC = tiktoken.get_encoding("cl100k_base")
_HEADER_RE = re.compile(r"^(#{1,3})\s+(.+)$", re.MULTILINE)


def _split_on_headers(md: str) -> list[tuple[str, str]]:
    matches = list(_HEADER_RE.finditer(md))
    if not matches:
        return [("", md.strip())]
    sections: list[tuple[str, str]] = []
    if matches[0].start() > 0:
        pre = md[: matches[0].start()].strip()
        if pre:
            sections.append(("", pre))
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(md)
        body = md[m.end():end].strip()
        sections.append((m.group(2).strip(), body))
    return sections


def _split_on_tokens(text: str, max_tokens: int, overlap: int) -> list[str]:
    toks = _ENC.encode(text)
    if len(toks) <= max_tokens:
        return [text]
    stride = max_tokens - overlap
    pieces = []
    for start in range(0, len(toks), stride):
        end = min(start + max_tokens, len(toks))
        pieces.append(_ENC.decode(toks[start:end]))
        if end == len(toks):
            break
    return pieces


def chunk_markdown(
    md: str,
    *,
    doc_id: str,
    doc_name: str,
    page_number: int,
    max_tokens: int = 800,
    overlap: int = 120,
) -> list[TextChunk]:
    out: list[TextChunk] = []
    idx = 0
    for section_path, body in _split_on_headers(md):
        if not body:
            continue
        for piece in _split_on_tokens(body, max_tokens, overlap):
            tok_count = len(_ENC.encode(piece))
            out.append(TextChunk(
                chunk_id=f"{doc_id}:{page_number}:{idx:03d}",
                doc_id=doc_id,
                doc_name=doc_name,
                page_number=page_number,
                section_path=section_path or "(no section)",
                markdown=piece,
                token_count=tok_count,
            ))
            idx += 1
    return out
