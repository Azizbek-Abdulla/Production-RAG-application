from langfuse import observe
from qdrant_client import QdrantClient

from app.config import settings
from database.vector_store import get_qdrant_client, search
from rag.reranker import get_reranker, rerank


@observe(name="qdrant-multi-query-search")
def retrieve_candidates(
    queries: list[str],
    client: QdrantClient | None = None,
    per_query_k: int = 12,
    max_candidates: int = 25,
) -> list[dict]:
    """
    Fetches hybrid candidates across multiple queries and deduplicates
    by (source, page, text).
    """
    client = client or get_qdrant_client()
    pool: dict[tuple, dict] = {}

    for q in queries:
        matches = search(client=client, user_query_raw=q, top_k=per_query_k)
        for m in matches:
            key = (m.get("source"), m.get("page"), m.get("text"))
            if key not in pool or (m.get("score") or 0) > (pool[key].get("score") or 0):
                pool[key] = m

    sorted_pool = sorted(pool.values(), key=lambda x: x.get("score") or 0, reverse=True)
    return sorted_pool[:max_candidates]


@observe(name="single-pass-rerank")
def rerank_candidates(
    rerank_query: str,
    candidates: list[dict],
    top_k: int | None = None,
) -> tuple[list[dict], list[dict]]:
    """Reranks the merged candidate pool ONCE and returns (ranked_winners, annotated_candidates)."""
    if not candidates:
        return [], []

    top_k = top_k or settings.reranker_top_k
    reranker = get_reranker()
    ranked = rerank(model=reranker, query=rerank_query, chunks=candidates, top_k=top_k)

    ranked_lookup = {
        (c.get("source"), c.get("page"), c.get("text")): c.get("rerank_score") for c in ranked
    }

    annotated_candidates = []
    for c in candidates:
        key = (c.get("source"), c.get("page"), c.get("text"))
        annotated_candidates.append(
            {
                **c,
                "rrf_score": c.get("score"),
                "rerank_score": ranked_lookup.get(key),
                "passed_rerank": key in ranked_lookup,
            }
        )

    dropped = [c for c in annotated_candidates if not c["passed_rerank"]]
    ordered_candidates = [
        {**r, "rrf_score": r.get("score"), "passed_rerank": True} for r in ranked
    ] + dropped

    return ranked, ordered_candidates


def format_context(chunks: list[dict]) -> str:
    if not chunks:
        return ""
    headers = [
        f"[C{idx}], Page: {chunk['page']}]\nText: {chunk['text']}"
        for idx, chunk in enumerate(chunks, start=1)
    ]
    return "\n\n---\n\n".join(headers)
