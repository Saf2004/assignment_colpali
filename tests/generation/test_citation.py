from src.generation.citation import extract_citations
from src.retrieval.retriever import RetrievalBundle


def test_extract_citation_matches_bundle():
    answer = "GDP grew 3% [EGY_2024 p.12]. Inflation fell [EGY_2024 p.18]."
    bundle = RetrievalBundle(
        query="q",
        text_chunks=[
            {"doc_name": "EGY_2024", "page_number": 12, "doc_id": "d",
             "markdown": "GDP...", "section_path": "M"},
            {"doc_name": "EGY_2024", "page_number": 18, "doc_id": "d",
             "markdown": "Infl...", "section_path": "M"},
        ],
        page_images=[
            {"doc_name": "EGY_2024", "page_number": 12, "png_path": "/a.png", "doc_id": "d"},
        ],
    )
    cites = extract_citations(answer, bundle)
    assert len(cites) == 2
    assert cites[0]["doc_name"] == "EGY_2024"
    assert cites[0]["page_number"] == 12
    assert cites[0]["png_path"] == "/a.png"
    assert cites[1]["png_path"] is None
