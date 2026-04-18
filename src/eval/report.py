import argparse
from pathlib import Path

import pandas as pd

from src.common.paths import project_root
from src.eval.run_eval import load_questions, run_eval
from src.ui.cli import _open_retriever


def _write_markdown(df: pd.DataFrame, out_md: Path) -> None:
    lines = ["# Eval Results\n"]
    lines.append("## Per-question\n")
    lines.append(df[["id", "modality", "question", "expected_answer", "answer",
                     "recall@5", "mrr"]].to_markdown(index=False))
    lines.append("\n\n## Summary by modality\n")
    summary = df.groupby("modality")[["recall@5", "mrr"]].mean().round(3)
    lines.append(summary.to_markdown())
    out_md.write_text("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(project_root() / "docs" / "report" / "eval.md"))
    args = ap.parse_args()

    from src.generation.answerer import Answerer
    retriever = _open_retriever(project_root() / "data" / "index")
    answerer = Answerer()
    questions = load_questions()
    df = run_eval(retriever, answerer, questions)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path.with_suffix(".csv"), index=False)
    _write_markdown(df, out_path)
    print(f"Wrote {out_path} and {out_path.with_suffix('.csv')}")


if __name__ == "__main__":
    main()
