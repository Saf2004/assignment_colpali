from pathlib import Path

import numpy as np
import pymupdf
import pytest

from src.ingest.run import ingest_all


@pytest.fixture
def tiny_pdf(tmp_path):
    doc = pymupdf.open()
    for t in ["Fiscal policy page.", "Inflation data page."]:
        p = doc.new_page()
        p.insert_text((72, 100), t, fontsize=14)
    out = tmp_path / "mini.pdf"
    doc.save(out)
    doc.close()
    return out


def test_ingest_all_writes_collections(tiny_pdf, tmp_path, monkeypatch):
    class FakePageEmbedder:
        patch_dim = 128

        def embed_pages(self, paths):
            return [np.random.rand(32, 128).astype(np.float32) for _ in paths]

    import src.ingest.run as run_mod
    monkeypatch.setattr(run_mod, "PageEmbedder", lambda: FakePageEmbedder())

    summary = ingest_all(
        pdf_paths=[tiny_pdf],
        pages_dir=tmp_path / "pages",
        index_dir=tmp_path / "idx",
    )
    assert summary["documents"] == 1
    assert summary["pages"] == 2
    assert summary["chunks"] >= 1
