from unittest.mock import MagicMock

import numpy as np
import pymupdf
import pytest
from qdrant_client import QdrantClient

from src.generation.answerer import Answerer
from src.ingest.index_builder import IndexBuilder
from src.ingest.run import QDRANT_PATH_NAME, ingest_all
from src.retrieval.retriever import Retriever


def _synth_pdf(path):
    doc = pymupdf.open()
    for t in ["Fiscal deficit was 5.2% in 2024.",
              "Inflation stood at 3.1% end of year."]:
        p = doc.new_page()
        p.insert_text((72, 100), t, fontsize=14)
    doc.save(path)
    doc.close()


class _FakePageEmbedder:
    patch_dim = 128

    def embed_pages(self, paths):
        return [np.random.rand(32, 128).astype(np.float32) for _ in paths]

    def embed_queries(self, qs):
        return [np.random.rand(8, 128).astype(np.float32) for _ in qs]


@pytest.mark.slow
def test_end_to_end(tmp_path, monkeypatch):
    pdf = tmp_path / "tiny.pdf"
    _synth_pdf(pdf)

    import src.ingest.run as runmod
    import src.retrieval.visual_search as vs
    monkeypatch.setattr(runmod, "PageEmbedder", lambda: _FakePageEmbedder())
    monkeypatch.setattr(vs, "PageEmbedder", lambda: _FakePageEmbedder())

    pages_dir = tmp_path / "pages"
    idx_dir = tmp_path / "idx"
    ingest_all([pdf], pages_dir=pages_dir, index_dir=idx_dir)

    client = QdrantClient(path=str(idx_dir / QDRANT_PATH_NAME))
    builder = IndexBuilder(client=client, bm25_path=idx_dir / "bm25.pkl")

    retriever = Retriever(client=client, bm25=builder)

    fake_llm = MagicMock()
    fake_llm.complete.return_value = "The deficit was 5.2% [tiny p.1]."
    answerer = Answerer(llm=fake_llm)

    bundle = retriever.retrieve("What was the fiscal deficit?")
    result = answerer.answer(bundle)
    assert "5.2%" in result["answer"]
    assert len(result["citations"]) >= 1
