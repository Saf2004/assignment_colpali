from unittest.mock import patch
import pandas as pd

from src.eval.ragas_runner import score_faithfulness


def test_score_faithfulness_invokes_ragas():
    df = pd.DataFrame([
        {"id": "q1", "question": "q", "answer": "a",
         "context_texts": ["ctx"], "expected_answer": "a"}
    ])
    with patch("src.eval.ragas_runner._ragas_evaluate") as ev:
        ev.return_value = pd.DataFrame({"faithfulness": [1.0], "answer_relevancy": [0.9],
                                         "context_precision": [0.8]})
        out = score_faithfulness(df)
    assert "faithfulness" in out.columns
    assert out["faithfulness"].iloc[0] == 1.0
