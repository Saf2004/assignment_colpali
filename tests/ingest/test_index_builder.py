import numpy as np
import pytest
from qdrant_client import QdrantClient

from src.ingest.index_builder import IndexBuilder
from src.ingest.text_chunker import TextChunk


@pytest.fixture
def chunks():
    return [
        TextChunk("a:1:0", "a", "docA", 1, "S1", "text one about fiscal policy", 6),
        TextChunk("a:2:0", "a", "docA", 2, "S2", "text two about inflation targets", 6),
    ]


@pytest.fixture
def builder(tmp_path):
    client = QdrantClient(":memory:")
    return IndexBuilder(client=client, bm25_path=tmp_path / "bm25.pkl")


def test_add_text_chunks_creates_collection(builder, chunks):
    vecs = np.random.rand(2, 384).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    builder.add_text_chunks(chunks, vecs)
    assert builder.client.collection_exists("text_chunks")


def test_bm25_retrieval_surfaces_matching_chunk(builder, chunks):
    vecs = np.random.rand(2, 384).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    builder.add_text_chunks(chunks, vecs)
    hits = builder.bm25_search("inflation", k=1)
    assert len(hits) == 1
    assert hits[0]["chunk_id"] == "a:2:0"


def test_add_text_chunks_accumulates_across_calls(builder):
    chunks_a = [TextChunk("a:1:0", "a", "A", 1, "S", "fiscal policy alpha", 3)]
    chunks_b = [TextChunk("b:1:0", "b", "B", 1, "S", "inflation beta", 2)]
    vecs_a = np.eye(1, 384, dtype=np.float32)
    vecs_b = np.eye(1, 384, k=1, dtype=np.float32)
    builder.add_text_chunks(chunks_a, vecs_a)
    builder.add_text_chunks(chunks_b, vecs_b)
    hits_a = builder.bm25_search("fiscal", k=5)
    hits_b = builder.bm25_search("inflation", k=5)
    assert any(h["chunk_id"] == "a:1:0" for h in hits_a)
    assert any(h["chunk_id"] == "b:1:0" for h in hits_b)
