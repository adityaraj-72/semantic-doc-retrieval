import hashlib
import io
import re
from typing import Any, Dict, List

import pypdf

SUPPORTED_EXTENSIONS = (".pdf", ".txt", ".md")


def compute_content_hash(content: bytes) -> str:
    """Return SHA-256 hex digest for deduplicating uploaded documents."""
    return hashlib.sha256(content).hexdigest()


def clean_text(text: str) -> str:
    """Normalize whitespace and strip null bytes extracted from PDFs."""
    if not text:
        return ""
    text = text.replace("\x00", " ").replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def chunk_text(
    text: str,
    chunk_size: int = 180,
    chunk_overlap: int = 40,
    min_chunk_words: int = 8,
) -> List[str]:
    """
    Split text into overlapping word-window chunks.

    Raises ValueError if chunk_size <= 0 or chunk_overlap is outside [0, chunk_size).
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and < chunk_size")

    cleaned = clean_text(text)
    if not cleaned:
        return []

    words = cleaned.split()
    if len(words) <= chunk_size:
        return [cleaned]

    step = chunk_size - chunk_overlap
    chunks: List[str] = []
    start = 0

    while start < len(words):
        window = words[start : start + chunk_size]
        if not window:
            break
        if chunks and len(window) < min_chunk_words:
            break
        chunks.append(" ".join(window))
        if start + chunk_size >= len(words):
            break
        start += step

    return chunks


def extract_pages_from_bytes(filename: str, content: bytes) -> List[Dict[str, Any]]:
    """
    Extract text sections with page numbers from PDF, TXT, or Markdown bytes.
    """
    lower = filename.lower()
    if lower.endswith(".pdf"):
        reader = pypdf.PdfReader(io.BytesIO(content))
        pages: List[Dict[str, Any]] = []
        for page_idx, page in enumerate(reader.pages):
            extracted = clean_text(page.extract_text() or "")
            if extracted:
                pages.append({"page": page_idx + 1, "text": extracted})
        return pages

    if lower.endswith((".txt", ".md")):
        decoded = clean_text(content.decode("utf-8", errors="ignore"))
        return [{"page": 1, "text": decoded}] if decoded else []

    raise ValueError(
        f"Unsupported file format for '{filename}'. Allowed: {', '.join(SUPPORTED_EXTENSIONS)}"
    )


def build_document_chunks(
    filename: str,
    content: bytes,
    chunk_size: int = 180,
    chunk_overlap: int = 40,
    start_id: int = 0,
) -> List[Dict[str, Any]]:
    """Extract and chunk an uploaded document into indexed metadata records."""
    content_hash = compute_content_hash(content)
    pages = extract_pages_from_bytes(filename=filename, content=content)
    records: List[Dict[str, Any]] = []
    next_id = start_id

    for entry in pages:
        page_num = entry["page"]
        chunks = chunk_text(
            entry["text"],
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        for chunk_idx, chunk in enumerate(chunks):
            records.append(
                {
                    "id": next_id,
                    "filename": filename,
                    "content_hash": content_hash,
                    "page": page_num,
                    "chunk_index": chunk_idx,
                    "source": f"{filename} (Page {page_num}, Chunk {chunk_idx + 1})",
                    "content": chunk,
                    "word_count": len(chunk.split()),
                }
            )
            next_id += 1

    return records
