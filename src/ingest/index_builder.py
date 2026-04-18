import pickle
from dataclasses import asdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.http import models as qm
from rank_bm25 import BM25Okapi

from src.common.logging import get_logger
from src.ingest.text_chunker import TextChunk

log = get_logger(__name__)

TEXT_COLLECTION = "text_chunks"
PAGE_COLLECTION = "page_images"


def _tokenize(text: str) -> list[str]:
    return [t.lower() for t in text.split() if t.strip()]


class IndexBuilder:
    def __init__(self, client: QdrantClient, bm25_path: Path):
        self.client = client
        self.bm25_path = Path(bm25_path)
        self._bm25_corpus: list[list[str]] = []
        self._bm25_payloads: list[dict[str, Any]] = []
        self._page_count: int = 0

    def add_text_chunks(self, chunks: Sequence[TextChunk], vectors: np.ndarray) -> None:
        if not self.client.collection_exists(TEXT_COLLECTION):
            self.client.create_collection(
                TEXT_COLLECTION,
                vectors_config=qm.VectorParams(size=vectors.shape[1], distance=qm.Distance.COSINE),
            )
        start_id = len(self._bm25_payloads)
        points = [
            qm.PointStruct(
                id=start_id + i,
                vector=vectors[i].tolist(),
                payload={**asdict(c)},
            )
            for i, c in enumerate(chunks)
        ]
        self.client.upsert(TEXT_COLLECTION, points=points)

        self._bm25_corpus.extend(_tokenize(c.markdown) for c in chunks)
        self._bm25_payloads.extend(asdict(c) for c in chunks)
        self._save_bm25()

    def add_page_vectors(
        self,
        page_ids: Sequence[str],
        multi_vectors: Sequence[np.ndarray],
        payloads: Sequence[dict[str, Any]],
        patch_dim: int,
    ) -> None:
        if not self.client.collection_exists(PAGE_COLLECTION):
            self.client.create_collection(
                PAGE_COLLECTION,
                vectors_config=qm.VectorParams(
                    size=patch_dim,
                    distance=qm.Distance.COSINE,
                    multivector_config=qm.MultiVectorConfig(
                        comparator=qm.MultiVectorComparator.MAX_SIM,
                    ),
                ),
            )
        start_id = self._page_count
        points = [
            qm.PointStruct(
                id=start_id + i,
                vector=multi_vectors[i].tolist(),
                payload={**payloads[i], "page_id": page_ids[i]},
            )
            for i in range(len(page_ids))
        ]
        self.client.upsert(PAGE_COLLECTION, points=points)
        self._page_count += len(page_ids)

    def _save_bm25(self) -> None:
        bm25 = BM25Okapi(self._bm25_corpus) if self._bm25_corpus else None
        with self.bm25_path.open("wb") as f:
            pickle.dump({"bm25": bm25, "payloads": self._bm25_payloads}, f)

    def bm25_search(self, query: str, k: int = 20) -> list[dict[str, Any]]:
        with self.bm25_path.open("rb") as f:
            state = pickle.load(f)
        bm25: BM25Okapi = state["bm25"]
        payloads: list[dict[str, Any]] = state["payloads"]
        if bm25 is None:
            return []
        scores = bm25.get_scores(_tokenize(query))
        order = np.argsort(-scores)[:k]
        return [{"score": float(scores[i]), **payloads[i]} for i in order if scores[i] > 0]
