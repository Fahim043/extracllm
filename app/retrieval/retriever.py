import re
from typing import List, Dict, Any, Optional

from .schemas import RetrievedEvidence, RetrievalResponse
from .vector_store import search_chunks


STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "to", "in", "for", "with", "on",
    "what", "who", "when", "where", "why", "how", "is", "are", "was", "were",
    "কি", "কে", "কখন", "কোথায়", "কেন", "কিভাবে", "এবং", "বা", "এর", "তে"
}


def tokenize(text: str) -> List[str]:
    text = text.lower()
    tokens = re.findall(r"[\w\u0980-\u09FF]+", text)
    return [t for t in tokens if t not in STOPWORDS and len(t) > 1]


def keyword_overlap_score(query: str, text: str) -> float:
    q_tokens = set(tokenize(query))
    t_tokens = set(tokenize(text))

    if not q_tokens:
        return 0.0

    overlap = q_tokens.intersection(t_tokens)
    return len(overlap) / len(q_tokens)


def rerank_hybrid(query: str, results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    reranked = []

    for item in results:
        vector_score = float(item.get("score", 0.0))
        keyword_score = keyword_overlap_score(query, item.get("text", ""))
        confidence = float(item.get("page_confidence", 0.0))

        final_score = (
            0.70 * vector_score
            + 0.20 * keyword_score
            + 0.10 * confidence
        )

        item["vector_score"] = round(vector_score, 4)
        item["keyword_score"] = round(keyword_score, 4)
        item["final_score"] = round(final_score, 4)

        reranked.append(item)

    reranked.sort(key=lambda x: x["final_score"], reverse=True)
    return reranked


def retrieve_evidence(
    query: str,
    document_id: Optional[str] = None,
    top_k: int = 5,
) -> RetrievalResponse:
    
    raw_results = search_chunks(
        query=query,
        document_id=document_id,
        top_k=max(top_k * 3, 10),
    )

    reranked = rerank_hybrid(query, raw_results)[:top_k]

    evidence = []

    for idx, item in enumerate(reranked, start=1):
        evidence.append(
            RetrievedEvidence(
                evidence_id=f"E{idx}",
                chunk_id=item["chunk_id"],
                document_id=item["document_id"],
                filename=item["filename"],
                page_number=int(item["page_number"]),
                text=item["text"],
                score=float(item["final_score"]),
                extraction_method=item.get("extraction_method", "unknown"),
                page_confidence=float(item.get("page_confidence", 0.0)),
                quality_flags=item.get("quality_flags", []) or [],
            )
        )

    return RetrievalResponse(
        query=query,
        document_id=document_id,
        evidence=evidence,
    )