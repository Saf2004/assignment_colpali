import numpy as np
import pytest
from PIL import Image

from src.ingest.page_embedder import PageEmbedder


@pytest.fixture(scope="module")
def embedder():
    return PageEmbedder()


@pytest.fixture
def sample_image(tmp_path):
    img = Image.new("RGB", (448, 640), color="white")
    path = tmp_path / "p.png"
    img.save(path)
    return path


@pytest.mark.slow
def test_embed_pages_returns_multi_vector(embedder, sample_image):
    vecs = embedder.embed_pages([sample_image])
    assert len(vecs) == 1
    assert vecs[0].ndim == 2
    assert vecs[0].shape[1] == embedder.patch_dim
    assert vecs[0].shape[0] > 100


@pytest.mark.slow
def test_embed_query_returns_multi_vector(embedder):
    qvec = embedder.embed_queries(["what is the GDP?"])[0]
    assert qvec.ndim == 2
    assert qvec.shape[1] == embedder.patch_dim
