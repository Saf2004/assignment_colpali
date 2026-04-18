from typing import Any

import numpy as np
from qdrant_client import QdrantClient

from src.common.config import load_yaml
from src.ingest.index_builder import IndexBuilder, TEXT_COLLECTION
from src.ingest.text_embedder import TextEmbedder


def rrf_fuse(rankings: list[list[dict[str, Any]]], k: int = 60) -> list[dict[str, Any]]:
    scores: dict[str, float] = {}
    payloads: dict[str, dict[str, Any]] = {}
    for rank_list in rankings:
        for pos, item in enumerate(rank_list):
            cid = item["chunk_id"]
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + pos + 1)
            payloads.setdefault(cid, item)
    fused = sorted(scores.items(), key=lambda x: -x[1])
    return [{**payloads[cid], "rrf_score": s} for cid, s in fused]


class TextSearcher:
    def __init__(self, client: QdrantClient, bm25: IndexBuilder,
                 embedder: TextEmbedder | None = None):
        self.client = client
        self.bm25 = bm25
        self.embedder = embedder or TextEmbedder()
        self.cfg = load_yaml("retrieval.yaml")

    def _dense_search(self, query: str, k: int) -> list[dict[str, Any]]:
        qvec = self.embedder.embed([query])[0]
        hits = self.client.query_points(
            collection_name=TEXT_COLLECTION,
            query=qvec.tolist(),
            limit=k,
            with_payload=True,
        ).points
        return [{"score": float(h.score), **h.payload} for h in hits]

    def search(self, query: str, top_k: int | None = None) -> list[dict[str, Any]]:
        top_k = top_k or self.cfg["top_k_text"]
        dense = self._dense_search(query, self.cfg["top_k_dense"])
        sparse = self.bm25.bm25_search(query, k=self.cfg["top_k_bm25"])
        fused = rrf_fuse([dense, sparse], k=self.cfg["rrf_k"])
        return fused[:top_k]
