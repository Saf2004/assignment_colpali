from dataclasses import dataclass, field
from typing import Any

from qdrant_client import QdrantClient

from src.common.config import load_yaml
from src.ingest.index_builder import IndexBuilder
from src.retrieval.text_search import TextSearcher
from src.retrieval.visual_search import VisualSearcher


@dataclass(frozen=True)
class RetrievalBundle:
    query: str
    text_chunks: list[dict[str, Any]] = field(default_factory=list)
    page_images: list[dict[str, Any]] = field(default_factory=list)


def fuse_channels(
    text_hits: list[dict[str, Any]],
    page_hits: list[dict[str, Any]],
    *,
    query: str,
    boost: float = 0.5,
) -> RetrievalBundle:
    page_keys = {(p["doc_id"], p["page_number"]) for p in page_hits}
    boosted = []
    for h in text_hits:
        score = h.get("rrf_score", 0.0)
        if (h["doc_id"], h["page_number"]) in page_keys:
            score += boost
        boosted.append({**h, "final_score": score})
    boosted.sort(key=lambda x: -x["final_score"])
    return RetrievalBundle(query=query, text_chunks=boosted, page_images=page_hits)


class Retriever:
    def __init__(
        self,
        client: QdrantClient,
        bm25: IndexBuilder,
        text_searcher: TextSearcher | None = None,
        visual_searcher: VisualSearcher | None = None,
    ):
        self.cfg = load_yaml("retrieval.yaml")
        self.text = text_searcher or TextSearcher(client=client, bm25=bm25)
        self.visual = visual_searcher or VisualSearcher(client=client)

    def retrieve(self, query: str) -> RetrievalBundle:
        text_hits = self.text.search(query)
        page_hits = self.visual.search(query)
        return fuse_channels(
            text_hits,
            page_hits,
            query=query,
            boost=self.cfg["visual_reinforcement_boost"],
        )
