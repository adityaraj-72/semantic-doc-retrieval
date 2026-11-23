from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
from typing import List, Optional
import pypdf
import io
from retriever import VectorSearchEngine

app = FastAPI(
    title="Intelligent Document Retrieval & Semantic Q&A API",
    description="Vector search & RAG pipeline built with FAISS and Sentence-Transformers",
    version="1.0.0"
)

# Initialize vector engine
engine = VectorSearchEngine()

class QueryRequest(BaseModel):
    query: str
    top_k: Optional[int] = 3

class SearchResult(BaseModel):
    id: int
    source: str
    content: str
    relevance_score: float

class QueryResponse(BaseModel):
    query: str
    total_results: int
    results: List[SearchResult]

@app.get("/")
def health_check():
    return {
        "status": "online",
        "indexed_documents": len(engine.documents),
        "embedding_model": engine.model_name
    }

@app.post("/upload-pdf")
async def upload_pdf(file: UploadFile = File(...)):
    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")
    
    contents = await file.read()
    reader = pypdf.PdfReader(io.BytesIO(contents))
    
    chunks = []
    chunk_id = len(engine.documents)
    
    for page_idx, page in enumerate(reader.pages):
        text = page.extract_text()
        if not text:
            continue
            
        paragraphs = [p.strip() for p in text.split("\n\n") if len(p.strip()) > 40]
        for p in paragraphs:
            chunks.append({
                "id": chunk_id,
                "source": f"{file.filename} (Page {page_idx + 1})",
                "content": p
            })
            chunk_id += 1

    added_count = engine.add_documents(chunks)
    return {
        "filename": file.filename,
        "extracted_chunks": added_count,
        "total_index_size": len(engine.documents)
    }

@app.post("/search", response_model=QueryResponse)
def search_documents(req: QueryRequest):
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty.")
        
    hits = engine.search(query=req.query, top_k=req.top_k)
    return QueryResponse(
        query=req.query,
        total_results=len(hits),
        results=hits
    )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
