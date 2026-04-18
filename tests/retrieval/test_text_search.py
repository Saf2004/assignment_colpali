import numpy as np
import pytest
from qdrant_client import QdrantClient

from src.ingest.index_builder import IndexBuilder, TEXT_COLLECTION
from src.ingest.text_chunker import TextChunk
from src.retrieval.text_search import TextSearcher


@pytest.fixture
def populated(tmp_path):
    client = QdrantClient(":memory:")
    b = IndexBuilder(client=client, bm25_path=tmp_path / "bm25.pkl")
    chunks = [
        TextChunk("d:1:0", "d", "N", 1, "S", "fiscal policy and deficit targets", 5),
        TextChunk("d:2:0", "d", "N", 2, "S", "inflation reached 5 percent in 2024", 8),
        TextChunk("d:3:0", "d", "N", 3, "S", "agriculture and food security", 5),
    ]
    vecs = np.random.rand(3, 384).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    b.add_text_chunks(chunks, vecs)
    return client, b


def test_bm25_only_surfaces_keyword_match(populated):
    _, b = populated
    hits = b.bm25_search("inflation", k=3)
    assert hits[0]["chunk_id"] == "d:2:0"


def test_text_searcher_rrf_fuses_both(populated, monkeypatch):
    client, b = populated
    searcher = TextSearcher(client=client, bm25=b)
    monkeypatch.setattr(searcher, "_dense_search",
                        lambda q, k: [{"chunk_id": "d:1:0", "score": 0.9},
                                      {"chunk_id": "d:3:0", "score": 0.4}])
    hits = searcher.search("inflation fiscal", top_k=3)
    ids = [h["chunk_id"] for h in hits]
    assert "d:1:0" in ids
    assert "d:2:0" in ids
