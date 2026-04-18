from pathlib import Path

import gradio as gr
from qdrant_client import QdrantClient

from src.common.paths import INDEX_DIR
from src.generation.answerer import Answerer
from src.ingest.index_builder import IndexBuilder
from src.ingest.run import QDRANT_PATH_NAME
from src.retrieval.retriever import Retriever


def _build():
    client = QdrantClient(path=str(INDEX_DIR / QDRANT_PATH_NAME))
    builder = IndexBuilder(client=client, bm25_path=INDEX_DIR / "bm25.pkl")
    retriever = Retriever(client=client, bm25=builder)
    answerer = Answerer()
    return retriever, answerer


def _render_citations(citations: list[dict]) -> str:
    if not citations:
        return "_No citations extracted._"
    rows = []
    for c in citations:
        rows.append(
            f"- **{c['doc_name']} · p.{c['page_number']}** — "
            f"{c.get('text_excerpt', '')[:160]}…"
        )
    return "\n".join(rows)


def _build_ui():
    retriever, answerer = _build()

    def chat_fn(message, history):
        bundle = retriever.retrieve(message)
        result = answerer.answer(bundle)
        cites_md = _render_citations(result["citations"])
        images = [Path(p["png_path"]) for p in bundle.page_images
                  if Path(p["png_path"]).exists()]
        reply = f"{result['answer']}\n\n---\n**Sources**\n{cites_md}"
        return reply, images

    with gr.Blocks(title="IMF Article IV — Multi-Modal RAG") as app:
        gr.Markdown("# IMF Article IV — Multi-Modal RAG\nAsk questions across text, tables, and figures.")
        with gr.Row():
            with gr.Column(scale=3):
                chatbot = gr.Chatbot(height=520, type="messages")
                msg = gr.Textbox(label="Ask a question", placeholder="e.g., What's the projected deficit for 2026?")
                submit = gr.Button("Send", variant="primary")
            with gr.Column(scale=2):
                gallery = gr.Gallery(label="Retrieved pages", columns=2, height=520)

        def on_submit(user_msg, chat_history):
            reply, images = chat_fn(user_msg, chat_history)
            chat_history = chat_history + [
                {"role": "user", "content": user_msg},
                {"role": "assistant", "content": reply},
            ]
            return "", chat_history, images

        submit.click(on_submit, [msg, chatbot], [msg, chatbot, gallery])
        msg.submit(on_submit, [msg, chatbot], [msg, chatbot, gallery])

    return app


def main():
    app = _build_ui()
    app.launch(server_name="127.0.0.1", server_port=7860, share=False)


if __name__ == "__main__":
    main()
