import os
from contextlib import asynccontextmanager
from typing import List, Optional

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from chunker import SUPPORTED_EXTENSIONS, build_document_chunks, chunk_text, compute_content_hash
from config import settings
from qa import generate_answer
from retriever import VectorSearchEngine

_engine: Optional[VectorSearchEngine] = None


def get_engine() -> VectorSearchEngine:
    """Lazy-load the VectorSearchEngine so tests can inject a lightweight mock."""
    global _engine
    if _engine is None:
        _engine = VectorSearchEngine(
            model_name=settings.model_name,
            index_dir=settings.index_dir,
        )
    return _engine


def set_engine(engine: Optional[VectorSearchEngine]) -> None:
    """Override the global search engine instance (primarily for testing)."""
    global _engine
    _engine = engine


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Pre-warm vector index only when not running under unit tests
    if os.getenv("SKIP_MODEL_INIT", "0") != "1":
        get_engine()
    yield


app = FastAPI(
    title="Intelligent Document Retrieval & Semantic Q&A API",
    description=(
        "End-to-end semantic document search and Retrieval-Augmented Generation (RAG) "
        "API built with Sentence-Transformers, FAISS (IndexIDMap2), and FastAPI."
    ),
    version="1.2.0",
    lifespan=lifespan,
)

origins = [o.strip() for o in settings.cors_origins.split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins or ["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000, description="Natural language query")
    top_k: int = Field(default=settings.top_k_default, ge=1, le=25)
    min_score: Optional[float] = Field(default=None, ge=-1.0, le=1.0)


class AskRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000, description="Question to answer")
    top_k: int = Field(default=settings.top_k_default, ge=1, le=15)
    min_score: float = Field(default=settings.min_score_threshold, ge=-1.0, le=1.0)
    include_prompt: bool = Field(default=False)


class TextIngestRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=200)
    content: str = Field(..., min_length=10)
    chunk_size: int = Field(default=settings.chunk_size, ge=30, le=1000)
    chunk_overlap: int = Field(default=settings.chunk_overlap, ge=0, le=300)
    replace_existing: bool = Field(default=True)


class SearchResult(BaseModel):
    id: int
    source: str
    content: str
    relevance_score: float
    filename: Optional[str] = None
    page: Optional[int] = None
    chunk_index: Optional[int] = None


class QueryResponse(BaseModel):
    query: str
    total_results: int
    latency_ms: float
    embed_ms: float
    faiss_ms: float
    results: List[SearchResult]


class AskResponse(BaseModel):
    query: str
    answer: str
    mode: str
    model_used: str
    confidence: float
    citations: List[str]
    latency_ms: float
    embed_ms: float
    faiss_ms: float
    sources: List[SearchResult]
    prompt: Optional[str] = None


@app.get("/")
def root():
    stats = get_engine().get_stats()
    return {
        "service": "Intelligent Document Retrieval & Semantic Q&A Engine",
        "version": app.version,
        "status": "online",
        "index_type": stats["index_type"],
        "indexed_documents": stats["indexed_chunks"],
        "unique_documents": stats["unique_documents"],
        "embedding_model": stats["embedding_model"],
        "docs_url": "/docs",
    }


@app.get("/health")
def health_check():
    stats = get_engine().get_stats()
    return {
        "status": "healthy",
        "indexed_vectors": stats["indexed_vectors"],
        "unique_documents": stats["unique_documents"],
        "embedding_model": stats["embedding_model"],
    }


@app.get("/stats")
def index_stats():
    return get_engine().get_stats()


@app.get("/documents")
def list_documents():
    docs = get_engine().list_documents()
    return {"total_documents": len(docs), "documents": docs}


async def _ingest_upload(
    file: UploadFile,
    chunk_size: int,
    chunk_overlap: int,
    replace_existing: bool,
):
    filename = os.path.basename(file.filename or "")
    if not filename:
        raise HTTPException(status_code=400, detail="Uploaded file must have a valid filename.")

    if not filename.lower().endswith(SUPPORTED_EXTENSIONS):
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type. Allowed: {', '.join(SUPPORTED_EXTENSIONS)}",
        )

    if chunk_overlap >= chunk_size:
        raise HTTPException(
            status_code=400,
            detail="chunk_overlap must be strictly less than chunk_size.",
        )

    contents = await file.read()
    max_bytes = settings.max_upload_mb * 1024 * 1024
    if len(contents) == 0:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(contents) > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds maximum allowed size of {settings.max_upload_mb} MB.",
        )

    engine = get_engine()
    content_hash = compute_content_hash(contents)
    if engine.has_content_hash(content_hash):
        return {
            "filename": filename,
            "content_hash": content_hash,
            "status": "duplicate_skipped",
            "extracted_chunks": 0,
            "replaced_chunks": 0,
            "total_index_size": len(engine.documents),
        }

    try:
        chunks = build_document_chunks(
            filename=filename,
            content=contents,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=422, detail=f"Failed to parse document '{filename}': {exc}"
        ) from exc

    if not chunks:
        raise HTTPException(
            status_code=422, detail=f"No readable text could be extracted from '{filename}'."
        )

    replaced_chunks = 0
    if replace_existing and engine.has_filename(filename):
        replaced_chunks = engine.delete_document(filename=filename, persist=False)

    added_count = engine.add_documents(chunks, persist=True)
    return {
        "filename": filename,
        "content_hash": content_hash,
        "status": "replaced" if replaced_chunks > 0 else "indexed",
        "extracted_chunks": added_count,
        "replaced_chunks": replaced_chunks,
        "total_index_size": len(engine.documents),
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
    }


@app.post("/upload", status_code=201)
async def upload_document(
    file: UploadFile = File(...),
    chunk_size: int = Query(default=settings.chunk_size, ge=30, le=1000),
    chunk_overlap: int = Query(default=settings.chunk_overlap, ge=0, le=300),
    replace_existing: bool = Query(default=True),
):
    return await _ingest_upload(
        file=file,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        replace_existing=replace_existing,
    )


@app.post("/upload-pdf", status_code=201)
async def upload_pdf(
    file: UploadFile = File(...),
    chunk_size: int = Query(default=settings.chunk_size, ge=30, le=1000),
    chunk_overlap: int = Query(default=settings.chunk_overlap, ge=0, le=300),
    replace_existing: bool = Query(default=True),
):
    filename = file.filename or ""
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported on /upload-pdf.")
    return await _ingest_upload(
        file=file,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        replace_existing=replace_existing,
    )


@app.post("/ingest-text", status_code=201)
def ingest_raw_text(req: TextIngestRequest):
    if req.chunk_overlap >= req.chunk_size:
        raise HTTPException(
            status_code=400,
            detail="chunk_overlap must be strictly less than chunk_size.",
        )

    title = os.path.basename(req.title.strip()) or req.title.strip()
    content_hash = compute_content_hash(req.content.encode("utf-8"))
    engine = get_engine()

    if engine.has_content_hash(content_hash):
        return {
            "title": title,
            "content_hash": content_hash,
            "status": "duplicate_skipped",
            "extracted_chunks": 0,
            "replaced_chunks": 0,
            "total_index_size": len(engine.documents),
        }

    chunks_text = chunk_text(
        req.content,
        chunk_size=req.chunk_size,
        chunk_overlap=req.chunk_overlap,
    )
    if not chunks_text:
        raise HTTPException(status_code=400, detail="No usable text found in content.")

    replaced_chunks = 0
    if req.replace_existing and engine.has_filename(title):
        replaced_chunks = engine.delete_document(filename=title, persist=False)

    records = [
        {
            "filename": title,
            "content_hash": content_hash,
            "page": 1,
            "chunk_index": idx,
            "source": f"{title} (Chunk {idx + 1})",
            "content": chunk,
            "word_count": len(chunk.split()),
        }
        for idx, chunk in enumerate(chunks_text)
    ]
    added = engine.add_documents(records, persist=True)
    return {
        "title": title,
        "content_hash": content_hash,
        "status": "replaced" if replaced_chunks > 0 else "indexed",
        "extracted_chunks": added,
        "replaced_chunks": replaced_chunks,
        "total_index_size": len(engine.documents),
    }


@app.delete("/documents/{filename}")
def delete_document(filename: str):
    safe_name = os.path.basename(filename)
    removed = get_engine().delete_document(filename=safe_name, persist=True)
    if removed == 0:
        raise HTTPException(status_code=404, detail=f"Document '{safe_name}' not found in index.")
    return {
        "deleted_filename": safe_name,
        "removed_chunks": removed,
        "remaining_chunks": len(get_engine().documents),
    }


@app.delete("/documents")
def reset_index():
    removed = get_engine().reset(persist=True)
    return {"removed_chunks": removed, "total_index_size": 0}


@app.post("/search", response_model=QueryResponse)
def search_documents(req: QueryRequest):
    cleaned_query = req.query.strip()
    if not cleaned_query:
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    hits, timing = get_engine().search_with_timing(
        query=cleaned_query,
        top_k=req.top_k,
        min_score=req.min_score,
    )
    return QueryResponse(
        query=cleaned_query,
        total_results=len(hits),
        latency_ms=timing["total_ms"],
        embed_ms=timing["embed_ms"],
        faiss_ms=timing["faiss_ms"],
        results=[SearchResult(**hit) for hit in hits],
    )


@app.post("/ask", response_model=AskResponse)
def ask_question(req: AskRequest):
    cleaned_query = req.query.strip()
    if not cleaned_query:
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    hits, timing = get_engine().search_with_timing(
        query=cleaned_query,
        top_k=req.top_k,
    )
    qa_result = generate_answer(
        query=cleaned_query,
        contexts=hits,
        min_score=req.min_score,
    )
    return AskResponse(
        query=cleaned_query,
        answer=qa_result["answer"],
        mode=qa_result["mode"],
        model_used=qa_result["model_used"],
        confidence=qa_result["confidence"],
        citations=qa_result["citations"],
        latency_ms=timing["total_ms"],
        embed_ms=timing["embed_ms"],
        faiss_ms=timing["faiss_ms"],
        sources=[SearchResult(**hit) for hit in hits],
        prompt=qa_result["prompt"] if req.include_prompt else None,
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=int(os.getenv("PORT", "8000")), reload=True)
