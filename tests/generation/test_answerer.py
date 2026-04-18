from unittest.mock import MagicMock

from src.generation.answerer import Answerer
from src.retrieval.retriever import RetrievalBundle


def test_answerer_returns_answer_and_citations():
    fake_client = MagicMock()
    fake_client.complete.return_value = "The deficit is 5% [doc p.1]."
    ans = Answerer(llm=fake_client)
    bundle = RetrievalBundle(
        query="deficit?",
        text_chunks=[{"doc_name": "doc", "page_number": 1, "doc_id": "d",
                      "markdown": "5%", "section_path": "s"}],
        page_images=[{"doc_name": "doc", "page_number": 1, "doc_id": "d",
                      "png_path": "/x.png"}],
    )
    out = ans.answer(bundle)
    assert "5%" in out["answer"]
    assert len(out["citations"]) == 1
    assert out["citations"][0]["png_path"] == "/x.png"
