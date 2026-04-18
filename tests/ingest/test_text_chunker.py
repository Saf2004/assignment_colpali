from src.ingest.text_chunker import chunk_markdown, TextChunk


def test_chunk_small_markdown_returns_one_chunk():
    md = "# Intro\n\nShort paragraph of text."
    chunks = chunk_markdown(md, doc_id="abc", doc_name="X", page_number=1)
    assert len(chunks) == 1
    assert chunks[0].section_path == "Intro"
    assert "Short paragraph" in chunks[0].markdown


def test_chunk_splits_on_headers():
    md = "# A\n\ntext a\n\n# B\n\ntext b"
    chunks = chunk_markdown(md, doc_id="abc", doc_name="X", page_number=1)
    assert len(chunks) == 2
    assert chunks[0].section_path == "A"
    assert chunks[1].section_path == "B"


def test_chunk_preserves_metadata():
    md = "# Sec\n\nbody"
    chunks = chunk_markdown(md, doc_id="did", doc_name="Name", page_number=7)
    c = chunks[0]
    assert c.doc_id == "did"
    assert c.doc_name == "Name"
    assert c.page_number == 7
    assert c.chunk_id.startswith("did:7:")
    assert c.token_count > 0


def test_chunk_secondary_splits_long_sections():
    long_text = "word " * 2000
    md = f"# Big\n\n{long_text}"
    chunks = chunk_markdown(
        md, doc_id="abc", doc_name="X", page_number=1,
        max_tokens=800, overlap=120,
    )
    assert len(chunks) >= 2
    assert all(c.token_count <= 800 for c in chunks)
