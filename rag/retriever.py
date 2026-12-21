import re

from langfuse import observe
from qdrant_client import QdrantClient
from qdrant_client.http import models as qm

from app.config import settings
from database.vector_store import get_qdrant_client, search
from rag.reranker import get_reranker, rerank

_NOISE_PREFIXES = (
    "contents\n",
    "table of contents",
    "further readings",
    "bibliography",
    "references\n",
    "index\n",
)


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"\w+", text.lower()))


def _is_noise_chunk(text: str) -> bool:
    lower = text.strip().lower()
    if not lower:
        return True
    if any(lower.startswith(prefix) for prefix in _NOISE_PREFIXES):
        return True
    if text.count(". . .") >= 3:
        return True
    # Catch standalone bibliography blurbs like "Author's Book Title (1975), is reliable..."
    if re.search(r"\(\d{4}\),?\s+(?:is reliable|can be supplemented|by\s+[A-Z])", text):
        return True
    return False


def _deduplicate_chunks(chunks: list[dict], containment: float = 0.85) -> list[dict]:
    ordered = sorted(chunks, key=lambda c: c.get("score") or 0, reverse=True)
    kept: list[dict] = []
    kept_tok: list[set[str]] = []
    for c in ordered:
        text = str(c.get("text", "")).strip()
        if _is_noise_chunk(text):
            continue
        tok = _tokens(text)
        if not tok:
            continue
        for i, (k, kt) in enumerate(zip(kept, kept_tok)):
            if k.get("source") != c.get("source"):
                continue
            if len(tok & kt) / min(len(tok), len(kt)) >= containment:
                if len(text) > len(str(k["text"])):  # prefer the longer (parent) chunk
                    c["score"] = max(c.get("score") or 0, k.get("score") or 0)
                    kept[i], kept_tok[i] = c, tok
                break
        else:
            kept.append(c)
            kept_tok.append(tok)
    return kept


def expand_neighbors(
    client: QdrantClient,
    chunks: list[dict],
    top_n: int = 3,
    max_extra: int = 3,
) -> list[dict]:
    if not chunks:
        return []
    seen = {(c.get("source"), c.get("chunk_id")) for c in chunks}
    extra: list[dict] = []
    for c in chunks[:top_n]:
        cid = c.get("chunk_id")
        if not isinstance(cid, int):
            continue
        wanted = [cid - 1, cid + 1]
        pts, _ = client.scroll(
            collection_name=settings.qdrant_collection,
            scroll_filter=qm.Filter(
                must=[
                    qm.FieldCondition(
                        key="source", match=qm.MatchValue(value=c["source"])
                    ),
                    qm.FieldCondition(
                        key="chunk_id", match=qm.MatchAny(any=wanted)
                    ),
                ]
            ),
            limit=6,
            with_payload=True,
        )
        for p in pts:
            key = (p.payload["source"], p.payload["chunk_id"])
            if key not in seen:
                seen.add(key)
                extra.append(
                    {
                        "text": p.payload["text"],
                        "source": p.payload["source"],
                        "page": p.payload.get("page"),
                        "chunk_id": p.payload["chunk_id"],
                        "score": 0,
                    }
                )
    return chunks + _deduplicate_chunks(extra)[:max_extra]


@observe(name="qdrant-multi-query-search")
def retrieve_candidates(
    queries: list[str],
    client: QdrantClient | None = None,
    per_query_k: int = 12,
    max_candidates: int = 25,
) -> list[dict]:
    """
    Fetches hybrid candidates across multiple queries, deduplicates exact
    and substring parent/child overlaps, and returns top candidates.
    """
    client = client or get_qdrant_client()
    pool: dict[tuple, dict] = {}

    for q in queries:
        matches = search(client=client, user_query_raw=q, top_k=per_query_k)
        for m in matches:
            key = (m.get("source"), m.get("page"), m.get("text"))
            if key not in pool or (m.get("score") or 0) > (pool[key].get("score") or 0):
                pool[key] = m

    deduped_pool = _deduplicate_chunks(list(pool.values()))
    sorted_pool = sorted(deduped_pool, key=lambda x: x.get("score") or 0, reverse=True)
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
    ranked = expand_neighbors(get_qdrant_client(), ranked, top_n=3, max_extra=3)

    ranked_lookup = {
        (c.get("source"), c.get("page"), c.get("text")): c.get("rerank_score")
        for c in ranked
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
        f"[C{idx} | Page: {chunk['page']}]\nText: {chunk['text']}"
        for idx, chunk in enumerate(chunks, start=1)
    ]
    return "\n\n---\n\n".join(headers)