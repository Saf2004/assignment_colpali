from typing import Any

from qdrant_client import QdrantClient

from src.common.config import load_yaml
from src.ingest.index_builder import PAGE_COLLECTION
from src.ingest.page_embedder import PageEmbedder


class VisualSearcher:
    def __init__(self, client: QdrantClient, embedder: PageEmbedder | None = None):
        self.client = client
        self.embedder = embedder or PageEmbedder()
        self.cfg = load_yaml("retrieval.yaml")

    def search(self, query: str, top_k: int | None = None) -> list[dict[str, Any]]:
        top_k = top_k or self.cfg["top_k_pages"]
        qvec = self.embedder.embed_queries([query])[0]
        hits = self.client.query_points(
            collection_name=PAGE_COLLECTION,
            query=qvec.tolist(),
            limit=top_k,
            with_payload=True,
        ).points
        return [{"score": float(h.score), **h.payload} for h in hits]
