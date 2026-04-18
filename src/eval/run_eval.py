from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from src.common.paths import project_root


def recall_at_k(retrieved_pages: list[int], expected: list[int], k: int = 5) -> float:
    hits = set(retrieved_pages[:k]) & set(expected)
    return 1.0 if hits else 0.0


def mrr(retrieved_pages: list[int], expected: list[int]) -> float:
    for i, p in enumerate(retrieved_pages):
        if p in expected:
            return 1.0 / (i + 1)
    return 0.0


def load_questions(path: Path | None = None) -> list[dict[str, Any]]:
    p = Path(path) if path else project_root() / "src" / "eval" / "questions.yaml"
    with p.open() as f:
        return yaml.safe_load(f)


def run_eval(retriever, answerer, questions: list[dict[str, Any]]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for q in questions:
        bundle = retriever.retrieve(q["question"])
        retrieved_pages = [h["page_number"] for h in bundle.text_chunks[:5]]
        retrieved_pages_visual = [h["page_number"] for h in bundle.page_images[:5]]
        combined = list(dict.fromkeys(retrieved_pages + retrieved_pages_visual))
        result = answerer.answer(bundle)
        rows.append({
            "id": q["id"],
            "modality": q["modality"],
            "question": q["question"],
            "expected_answer": q["expected_answer"],
            "answer": result["answer"],
            "recall@5": recall_at_k(combined, q["expected_context_pages"]),
            "mrr": mrr(combined, q["expected_context_pages"]),
            "citations": [f"p.{c['page_number']}" for c in result["citations"]],
        })
    return pd.DataFrame(rows)
