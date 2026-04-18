from src.retrieval.retriever import fuse_channels, RetrievalBundle


def test_cross_channel_boost_reranks_text_when_pages_agree():
    text_hits = [
        {"chunk_id": "x:1:0", "page_number": 1, "doc_id": "x", "rrf_score": 0.1,
         "markdown": "a", "section_path": "s", "doc_name": "n"},
        {"chunk_id": "x:5:0", "page_number": 5, "doc_id": "x", "rrf_score": 0.2,
         "markdown": "b", "section_path": "s", "doc_name": "n"},
    ]
    page_hits = [
        {"doc_id": "x", "page_number": 1, "png_path": "/p1.png", "score": 0.9, "doc_name": "n"},
    ]
    bundle = fuse_channels(text_hits, page_hits, query="q", boost=0.5)
    assert isinstance(bundle, RetrievalBundle)
    assert bundle.text_chunks[0]["chunk_id"] == "x:1:0"
    assert bundle.page_images[0]["page_number"] == 1
