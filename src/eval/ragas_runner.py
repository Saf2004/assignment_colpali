import pandas as pd


def _ragas_evaluate(dataset) -> pd.DataFrame:
    from ragas import evaluate
    from ragas.metrics import answer_relevancy, context_precision, faithfulness

    result = evaluate(dataset, metrics=[faithfulness, answer_relevancy, context_precision])
    return result.to_pandas()


def score_faithfulness(df: pd.DataFrame) -> pd.DataFrame:
    from datasets import Dataset

    records = [
        {
            "question": r["question"],
            "answer": r["answer"],
            "contexts": r["context_texts"],
            "ground_truth": r.get("expected_answer", ""),
        }
        for _, r in df.iterrows()
    ]
    ds = Dataset.from_list(records)
    scored = _ragas_evaluate(ds)
    return pd.concat([df.reset_index(drop=True), scored.reset_index(drop=True)], axis=1)
