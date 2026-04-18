from typing import Any

from src.generation.citation import extract_citations
from src.generation.openrouter_client import OpenRouterClient
from src.generation.prompt import build_messages
from src.retrieval.retriever import RetrievalBundle


class Answerer:
    def __init__(self, llm: OpenRouterClient | None = None):
        self.llm = llm or OpenRouterClient()

    def answer(self, bundle: RetrievalBundle) -> dict[str, Any]:
        messages = build_messages(bundle)
        text = self.llm.complete(messages)
        cites = extract_citations(text, bundle)
        return {"answer": text, "citations": cites, "query": bundle.query}
