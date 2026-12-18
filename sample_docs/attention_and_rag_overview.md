# Retrieval-Augmented Generation (RAG) & Dense Vector Search

## Overview
Retrieval-Augmented Generation combines a dense semantic retriever with a response synthesizer so answers remain grounded in verifiable source documents rather than relying strictly on memorized model weights.

## Dense Embeddings
Sentence-Transformers such as `all-MiniLM-L6-v2` map variable-length passages and natural-language queries into 384-dimensional dense vectors. Unlike keyword search (TF-IDF or regex), dense embeddings capture synonyms, paraphrasing, and conceptual similarity.

## Cosine Similarity via FAISS
When both document vectors and query vectors are L2-normalized to unit length, their inner product equals their cosine similarity. FAISS `IndexFlatIP` executes exact inner-product search efficiently over tens of thousands of chunks with millisecond-level latency.

## Overlapping Text Chunking
Splitting documents into fixed word windows with overlap (for example, 180 words per chunk with 40 words of overlap) preserves semantic continuity across chunk boundaries. Too-small chunks lose context, while overly large chunks dilute embedding precision.

## Grounding and Hallucination Mitigation
Applying a minimum cosine-similarity confidence threshold prevents the pipeline from answering out-of-domain questions with unrelated context. Inline source citations (`[S1]`, `[S2]`) let users trace every claim back to the original document page and chunk.
