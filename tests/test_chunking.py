from src.features.ingestion.chunking import chunk_text

def test_chunk_creation():
    pages = [{"page_num": 1, "text": "This is a test document. " * 50, "source": "test.pdf"}]
    chunks = chunk_text(pages, chunk_size=100)
    assert len(chunks) > 0
    assert chunks[0]["metadata"]["page_num"] == 1
    assert "text" in chunks[0]

