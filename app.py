import os
import streamlit as st

from chunker import build_document_chunks, compute_content_hash
from config import settings
from qa import generate_answer
from retriever import VectorSearchEngine

st.set_page_config(
    page_title="Semantic Document Retrieval & Q&A",
    page_icon="🔎",
    layout="wide",
)


@st.cache_resource
def load_engine() -> VectorSearchEngine:
    return VectorSearchEngine(
        model_name=settings.model_name,
        index_dir=settings.index_dir,
    )


engine = load_engine()

st.title("Intelligent Document Retrieval & Semantic Q&A Engine")
st.caption(
    "Upload PDFs, TXT, or Markdown files and ask natural-language questions powered by "
    "Sentence-Transformers (`all-MiniLM-L6-v2`) and FAISS cosine similarity search."
)

with st.sidebar:
    st.header("Document Ingestion")
    chunk_size = st.slider(
        "Chunk Size (words)", min_value=60, max_value=400, value=settings.chunk_size, step=20
    )
    chunk_overlap = st.slider(
        "Chunk Overlap (words)", min_value=0, max_value=120, value=settings.chunk_overlap, step=10
    )
    uploaded_files = st.file_uploader(
        "Upload documents",
        type=["pdf", "txt", "md"],
        accept_multiple_files=True,
    )

    if st.button("Index Uploaded Files", type="primary", use_container_width=True):
        if not uploaded_files:
            st.warning("Select at least one PDF, TXT, or Markdown file first.")
        else:
            total_added = 0
            skipped = 0
            replaced = 0
            for f in uploaded_files:
                try:
                    raw_bytes = f.getvalue()
                    content_hash = compute_content_hash(raw_bytes)
                    if engine.has_content_hash(content_hash):
                        skipped += 1
                        continue
                    if engine.has_filename(f.name):
                        replaced += engine.delete_document(f.name, persist=False)
                    chunks = build_document_chunks(
                        filename=f.name,
                        content=raw_bytes,
                        chunk_size=chunk_size,
                        chunk_overlap=chunk_overlap,
                    )
                    total_added += engine.add_documents(chunks, persist=True)
                except Exception as exc:
                    st.error(f"Failed to index {f.name}: {exc}")
            summary = f"Indexed {total_added} chunk(s)"
            if replaced:
                summary += f" (replaced {replaced})"
            if skipped:
                summary += f", skipped {skipped} duplicate file(s)"
            st.success(summary + ".")

    st.divider()
    stats = engine.get_stats()
    st.metric("Indexed Chunks", stats["indexed_chunks"])
    st.metric("Unique Documents", stats["unique_documents"])

    indexed_docs = engine.list_documents()
    if indexed_docs:
        st.subheader("Indexed Files")
        for doc in indexed_docs:
            col_a, col_b = st.columns([4, 1])
            col_a.write(f"**{doc['filename']}** ({doc['chunks']} chunks)")
            if col_b.button("✕", key=f"del_{doc['filename']}", help=f"Remove {doc['filename']}"):
                engine.delete_document(doc["filename"], persist=True)
                st.rerun()

    if st.button("Clear Entire Index", use_container_width=True):
        engine.reset(persist=True)
        st.rerun()

query = st.text_input(
    "Ask a question or enter a semantic search query:",
    placeholder="e.g., How does FAISS compute cosine similarity for normalized embeddings?",
)

col1, col2, col3 = st.columns([2, 2, 1])
top_k = col1.slider("Top-K Passages", min_value=1, max_value=10, value=3)
min_score = col2.slider(
    "Confidence Threshold",
    min_value=0.0,
    max_value=0.8,
    value=settings.min_score_threshold,
    step=0.05,
)
show_prompt = col3.checkbox("Show RAG prompt", value=False)

if st.button("Search & Answer", type="primary") and query.strip():
    with st.spinner("Searching FAISS index..."):
        hits, timing = engine.search_with_timing(query=query.strip(), top_k=top_k)
        result = generate_answer(query=query.strip(), contexts=hits, min_score=min_score)

    st.subheader("Synthesized Answer")
    st.info(result["answer"])

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Embed Latency", f"{timing['embed_ms']:.2f} ms")
    m2.metric("FAISS Search", f"{timing['faiss_ms']:.2f} ms")
    m3.metric("Top Confidence", f"{result['confidence']:.3f}")
    m4.metric("Synthesis Mode", result["mode"].upper())
    m5.metric("Citations", ", ".join(result["citations"]) if result["citations"] else "None")

    st.subheader("Retrieved Source Passages")
    if not hits:
        st.warning("No documents are indexed yet. Upload a document in the sidebar.")
    for idx, hit in enumerate(hits, start=1):
        label = f"[S{idx}] {hit['source']} — Similarity: {hit['relevance_score']:.4f}"
        with st.expander(label, expanded=(idx == 1)):
            st.write(hit["content"])

    if show_prompt and result["prompt"]:
        st.subheader("Generated RAG Prompt")
        st.code(result["prompt"], language="text")

st.divider()
st.caption(
    f"Embedding Model: `{os.getenv('EMBEDDING_MODEL', settings.model_name)}` | "
    f"Index Directory: `{settings.index_dir}`"
)
