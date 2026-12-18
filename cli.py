import argparse
import os
import sys

from chunker import build_document_chunks
from config import settings
from qa import generate_answer
from retriever import VectorSearchEngine


def cmd_ingest(args: argparse.Namespace, engine: VectorSearchEngine) -> None:
    if not os.path.exists(args.path):
        print(f"Error: file not found: {args.path}", file=sys.stderr)
        sys.exit(1)

    with open(args.path, "rb") as fh:
        data = fh.read()

    filename = os.path.basename(args.path)
    chunks = build_document_chunks(
        filename=filename,
        content=data,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
    )
    added = engine.add_documents(chunks, persist=True)
    print(f"Ingested '{filename}': {added} chunks (total indexed: {len(engine.documents)})")


def cmd_search(args: argparse.Namespace, engine: VectorSearchEngine) -> None:
    hits, latency_ms = engine.search_with_latency(args.query, top_k=args.top_k)
    print(f"Query: {args.query}")
    print(f"Retrieved {len(hits)} passage(s) in {latency_ms:.2f} ms\n")
    for idx, hit in enumerate(hits, start=1):
        print(f"[S{idx}] {hit['source']} (score={hit['relevance_score']:.4f})")
        print(f"     {hit['content'][:280]}{'...' if len(hit['content']) > 280 else ''}\n")


def cmd_ask(args: argparse.Namespace, engine: VectorSearchEngine) -> None:
    hits, latency_ms = engine.search_with_latency(args.query, top_k=args.top_k)
    result = generate_answer(query=args.query, contexts=hits, min_score=args.min_score)
    print(f"Question: {args.query}")
    print(f"Mode: {result['mode']} | Confidence: {result['confidence']:.3f} | Latency: {latency_ms:.2f} ms")
    print(f"\nAnswer:\n{result['answer']}\n")
    if hits:
        print("Sources:")
        for idx, hit in enumerate(hits, start=1):
            print(f"  [S{idx}] {hit['source']} (score={hit['relevance_score']:.4f})")


def cmd_stats(_args: argparse.Namespace, engine: VectorSearchEngine) -> None:
    stats = engine.get_stats()
    for key, value in stats.items():
        print(f"{key}: {value}")
    docs = engine.list_documents()
    if docs:
        print("\nDocuments:")
        for doc in docs:
            print(f"  - {doc['filename']}: {doc['chunks']} chunks, {doc['words']} words")


def main() -> None:
    parser = argparse.ArgumentParser(description="Semantic Document Retrieval CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser("ingest", help="Index a PDF, TXT, or Markdown file")
    p_ingest.add_argument("path", help="Path to document file")
    p_ingest.add_argument("--chunk-size", type=int, default=settings.chunk_size)
    p_ingest.add_argument("--chunk-overlap", type=int, default=settings.chunk_overlap)

    p_search = sub.add_parser("search", help="Run semantic similarity search")
    p_search.add_argument("query", help="Search query text")
    p_search.add_argument("--top-k", type=int, default=settings.top_k_default)

    p_ask = sub.add_parser("ask", help="Run retrieval + grounded Q&A synthesis")
    p_ask.add_argument("query", help="Question to answer")
    p_ask.add_argument("--top-k", type=int, default=settings.top_k_default)
    p_ask.add_argument("--min-score", type=float, default=settings.min_score_threshold)

    sub.add_parser("stats", help="Show index statistics and indexed documents")

    args = parser.parse_args()
    engine = VectorSearchEngine(model_name=settings.model_name, index_dir=settings.index_dir)

    dispatch = {
        "ingest": cmd_ingest,
        "search": cmd_search,
        "ask": cmd_ask,
        "stats": cmd_stats,
    }
    dispatch[args.command](args, engine)


if __name__ == "__main__":
    main()
