import pytest

from chunker import build_document_chunks, chunk_text, clean_text


def test_clean_text_normalizes_whitespace():
    raw = "Hello\x00   world\r\n\r\n\r\n\r\nNext\t\tline  "
    assert clean_text(raw) == "Hello world\n\nNext line"


def test_chunk_text_short_input_single_chunk():
    chunks = chunk_text("A short sentence with a few words.", chunk_size=50, chunk_overlap=10)
    assert len(chunks) == 1
    assert chunks[0] == "A short sentence with a few words."


def test_chunk_text_overlapping_windows():
    words = [f"w{i}" for i in range(100)]
    text = " ".join(words)
    chunks = chunk_text(text, chunk_size=40, chunk_overlap=10)
    assert len(chunks) == 3
    # Verify overlap between chunk 0 and chunk 1
    c0_words = chunks[0].split()
    c1_words = chunks[1].split()
    assert c0_words[-10:] == c1_words[:10]


def test_chunk_text_invalid_parameters():
    with pytest.raises(ValueError):
        chunk_text("hello world", chunk_size=0, chunk_overlap=0)
    with pytest.raises(ValueError):
        chunk_text("hello world", chunk_size=10, chunk_overlap=10)
    with pytest.raises(ValueError):
        chunk_text("hello world", chunk_size=10, chunk_overlap=-1)


def test_build_document_chunks_markdown():
    content = b"# Title\n\nFAISS enables fast inner-product search over normalized dense vectors."
    records = build_document_chunks("notes.md", content, chunk_size=50, chunk_overlap=10)
    assert len(records) == 1
    assert records[0]["filename"] == "notes.md"
    assert records[0]["page"] == 1
    assert "FAISS" in records[0]["content"]


def test_build_document_chunks_unsupported_extension():
    with pytest.raises(ValueError, match="Unsupported file format"):
        build_document_chunks("archive.zip", b"1234")
