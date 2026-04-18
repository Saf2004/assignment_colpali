from unittest.mock import MagicMock
import json

from src.ui.cli import run_question


def test_cli_run_question_emits_json():
    fake_bundle = MagicMock()
    fake_retriever = MagicMock()
    fake_retriever.retrieve.return_value = fake_bundle
    fake_answerer = MagicMock()
    fake_answerer.answer.return_value = {
        "answer": "5% [doc p.1]",
        "citations": [{"doc_name": "doc", "page_number": 1, "png_path": "/x.png",
                        "text_excerpt": "body"}],
        "query": "q",
    }
    out = run_question("q", retriever=fake_retriever, answerer=fake_answerer)
    parsed = json.loads(out)
    assert parsed["answer"] == "5% [doc p.1]"
    assert parsed["citations"][0]["page_number"] == 1
