import argparse
import json
import time
from pathlib import Path

from qdrant_client import QdrantClient

from src.common.paths import INDEX_DIR
from src.generation.answerer import Answerer
from src.ingest.index_builder import IndexBuilder
from src.ingest.run import QDRANT_PATH_NAME
from src.retrieval.retriever import Retriever


def _open_retriever(index_dir: Path) -> Retriever:
    client = QdrantClient(path=str(index_dir / QDRANT_PATH_NAME))
    builder = IndexBuilder(client=client, bm25_path=index_dir / "bm25.pkl")
    return Retriever(client=client, bm25=builder)


def run_question(question: str, retriever=None, answerer=None) -> str:
    retriever = retriever or _open_retriever(INDEX_DIR)
    answerer = answerer or Answerer()
    t0 = time.time()
    bundle = retriever.retrieve(question)
    t_ret = int((time.time() - t0) * 1000)
    t1 = time.time()
    result = answerer.answer(bundle)
    t_gen = int((time.time() - t1) * 1000)
    return json.dumps({
        **result,
        "retrieval_latency_ms": t_ret,
        "generation_latency_ms": t_gen,
    }, indent=2)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--question", "-q", required=True)
    args = p.parse_args()
    print(run_question(args.question))


if __name__ == "__main__":
    main()
