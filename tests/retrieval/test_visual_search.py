import numpy as np
import pytest
from qdrant_client import QdrantClient

from src.ingest.index_builder import IndexBuilder
from src.retrieval.visual_search import VisualSearcher


class FakePageEmbedder:
    patch_dim = 128

    def embed_queries(self, qs):
        return [np.random.rand(16, 128).astype(np.float32) for _ in qs]


@pytest.fixture
def populated(tmp_path):
    client = QdrantClient(":memory:")
    b = IndexBuilder(client=client, bm25_path=tmp_path / "bm25.pkl")
    rng = np.random.default_rng(0)
    page_ids = [f"d:{i}" for i in range(3)]
    vecs = [rng.random((32, 128), dtype=np.float32) for _ in range(3)]
    payloads = [
        {"doc_id": "d", "doc_name": "n", "page_number": i + 1, "png_path": f"/tmp/p{i}.png"}
        for i in range(3)
    ]
    b.add_page_vectors(page_ids, vecs, payloads, patch_dim=128)
    return client


def test_visual_search_returns_top_k(populated):
    s = VisualSearcher(client=populated, embedder=FakePageEmbedder())
    hits = s.search("anything", top_k=2)
    assert len(hits) == 2
    assert all("png_path" in h for h in hits)
