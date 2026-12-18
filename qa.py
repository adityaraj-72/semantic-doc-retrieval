import json
import re
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

from config import settings

STOP_WORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "in", "on", "at", "to", "for", "of", "with", "by", "from", "as", "into",
    "about", "that", "this", "these", "those", "it", "its", "and", "or", "but",
    "if", "then", "than", "so", "do", "does", "did", "can", "could", "should",
    "would", "will", "what", "which", "who", "whom", "where", "when", "why",
    "how", "have", "has", "had", "not", "no", "we", "you", "they", "i",
}


def tokenize_keywords(text: str) -> set:
    tokens = re.findall(r"[a-zA-Z0-9]+", text.lower())
    return {t for t in tokens if len(t) > 1 and t not in STOP_WORDS}


def split_sentences(text: str) -> List[str]:
    raw = re.split(r"(?<=[.!?])\s+|\n+", text.strip())
    return [s.strip() for s in raw if len(s.strip()) >= 18]


def build_rag_prompt(query: str, contexts: List[Dict[str, Any]]) -> str:
    """Construct a grounded prompt instructing an LLM to cite sources only."""
    formatted_sources = []
    for idx, doc in enumerate(contexts, start=1):
        source_label = doc.get("source", f"Source {idx}")
        score = doc.get("relevance_score", 0.0)
        content = doc.get("content", "")
        formatted_sources.append(f"[S{idx}] ({source_label}, score={score:.2f})\n{content}")

    context_block = "\n\n".join(formatted_sources)
    return (
        "You are a precise technical assistant. Answer the question using ONLY the "
        "provided context blocks. Cite supporting statements inline using [S1], [S2], etc. "
        "If the context does not contain enough information, state clearly that the answer "
        "is not present in the indexed documents.\n\n"
        f"CONTEXT:\n{context_block}\n\n"
        f"QUESTION: {query}\n\n"
        "ANSWER:"
    )


def extractive_synthesize(
    query: str,
    contexts: List[Dict[str, Any]],
    max_sentences: int = 3,
    min_score: float = settings.min_score_threshold,
) -> Tuple[str, List[str]]:
    """
    Produce a grounded extractive answer with source citations without an external LLM.

    Ranks candidate sentences using a blend of query-keyword overlap and chunk
    cosine similarity, abstaining when top retrieval confidence is below min_score.
    """
    if not contexts:
        return (
            "No indexed documents matched your query. Upload relevant PDF, TXT, or Markdown files first.",
            [],
        )

    best_score = max(float(c.get("relevance_score", 0.0)) for c in contexts)
    if best_score < min_score:
        return (
            f"I could not find sufficiently relevant context in the indexed documents "
            f"(top similarity {best_score:.2f} < threshold {min_score:.2f}).",
            [],
        )

    query_keywords = tokenize_keywords(query)
    candidates: List[Tuple[float, str, str]] = []

    for idx, doc in enumerate(contexts, start=1):
        tag = f"S{idx}"
        doc_score = float(doc.get("relevance_score", 0.0))
        for sentence in split_sentences(doc.get("content", "")):
            sent_keywords = tokenize_keywords(sentence)
            if query_keywords and sent_keywords:
                overlap = len(query_keywords & sent_keywords) / len(query_keywords)
            else:
                overlap = 0.0
            combined = 0.55 * doc_score + 0.45 * overlap
            candidates.append((combined, sentence, tag))

    if not candidates:
        top = contexts[0]
        return f"{top.get('content', '').strip()} [S1]", ["S1"]

    candidates.sort(key=lambda item: item[0], reverse=True)
    selected: List[Tuple[str, str]] = []
    seen = set()
    for _, sentence, tag in candidates:
        normalized = sentence.lower()
        if normalized in seen:
            continue
        seen.add(normalized)
        selected.append((sentence, tag))
        if len(selected) >= max_sentences:
            break

    answer_parts = [f"{sentence} [{tag}]" for sentence, tag in selected]
    citations = sorted({tag for _, tag in selected})
    return " ".join(answer_parts), citations


def call_openai_compatible_llm(
    prompt: str,
    api_key: str,
    base_url: str,
    model: str,
    timeout: int = 30,
) -> str:
    """Call any OpenAI-compatible chat completions endpoint using Python stdlib."""
    url = base_url.rstrip("/") + "/chat/completions"
    body = json.dumps(
        {
            "model": model,
            "temperature": 0.1,
            "messages": [
                {
                    "role": "system",
                    "content": "Answer strictly using the provided context with [S#] citations.",
                },
                {"role": "user", "content": prompt},
            ],
        }
    ).encode("utf-8")

    request = urllib.request.Request(
        url=url,
        data=body,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )

    with urllib.request.urlopen(request, timeout=timeout) as response:
        payload = json.loads(response.read().decode("utf-8"))
        return payload["choices"][0]["message"]["content"].strip()


def generate_answer(
    query: str,
    contexts: List[Dict[str, Any]],
    min_score: float = settings.min_score_threshold,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    model: Optional[str] = None,
) -> Dict[str, Any]:
    """Generate a grounded Q&A response using LLM synthesis or extractive fallback."""
    prompt = build_rag_prompt(query=query, contexts=contexts) if contexts else ""
    key = settings.llm_api_key if api_key is None else api_key
    url = settings.llm_base_url if base_url is None else base_url
    mdl = settings.llm_model if model is None else model

    if contexts and key:
        best_score = max(float(c.get("relevance_score", 0.0)) for c in contexts)
        if best_score >= min_score:
            try:
                answer = call_openai_compatible_llm(
                    prompt=prompt,
                    api_key=key,
                    base_url=url,
                    model=mdl,
                )
                citations = sorted(set(re.findall(r"S\d+", answer)))
                return {
                    "answer": answer,
                    "mode": "llm",
                    "model_used": mdl,
                    "citations": citations,
                    "confidence": round(best_score, 4),
                    "prompt": prompt,
                }
            except (urllib.error.URLError, KeyError, IndexError, TimeoutError, ValueError):
                # Gracefully fall back to extractive grounding when LLM call fails
                pass

    answer, citations = extractive_synthesize(
        query=query,
        contexts=contexts,
        min_score=min_score,
    )
    confidence = max((float(c.get("relevance_score", 0.0)) for c in contexts), default=0.0)
    return {
        "answer": answer,
        "mode": "extractive",
        "model_used": "local-extractive-v1",
        "citations": citations,
        "confidence": round(confidence, 4),
        "prompt": prompt,
    }
