from src.generation.prompt import build_messages
from src.retrieval.retriever import RetrievalBundle


def test_messages_contain_system_and_user_roles():
    bundle = RetrievalBundle(
        query="What is GDP?",
        text_chunks=[
            {"doc_id": "d", "doc_name": "n", "page_number": 3, "section_path": "Macro",
             "markdown": "GDP grew 3%."}
        ],
        page_images=[
            {"doc_id": "d", "doc_name": "n", "page_number": 3, "png_path": "/tmp/nonexistent.png"}
        ],
    )
    msgs = build_messages(bundle)
    roles = [m["role"] for m in msgs]
    assert roles == ["system", "user"]
    text_content = msgs[1]["content"][0]["text"]
    assert "What is GDP?" in text_content
    assert "GDP grew 3%" in text_content
    assert "[n p.3]" in text_content or "p.3" in text_content


def test_system_prompt_demands_citations():
    bundle = RetrievalBundle(query="q")
    msgs = build_messages(bundle)
    sys_text = msgs[0]["content"]
    assert "cite" in sys_text.lower() or "citation" in sys_text.lower()
