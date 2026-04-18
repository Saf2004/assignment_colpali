import numpy as np
import pytest

from src.ingest.text_embedder import TextEmbedder


@pytest.fixture(scope="module")
def embedder():
    return TextEmbedder()


@pytest.mark.slow
def test_embed_returns_correct_shape(embedder):
    vecs = embedder.embed(["hello world", "another sentence"])
    assert vecs.shape == (2, 384)
    assert vecs.dtype == np.float32


@pytest.mark.slow
def test_embeddings_are_normalized(embedder):
    vecs = embedder.embed(["test"])
    norm = np.linalg.norm(vecs[0])
    assert abs(norm - 1.0) < 1e-3


@pytest.mark.slow
def test_similar_sentences_have_high_cosine(embedder):
    vecs = embedder.embed([
        "The economy grew 3% in 2024.",
        "GDP expanded by 3 percent in 2024.",
        "The cat sat on the mat.",
    ])
    sim_pos = float(vecs[0] @ vecs[1])
    sim_neg = float(vecs[0] @ vecs[2])
    assert sim_pos > sim_neg + 0.1
