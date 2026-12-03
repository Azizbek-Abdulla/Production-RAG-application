from qdrant_client import QdrantClient

from app.config import settings
from database.vector_store import get_qdrant_client, search
from rag.reranker import get_reranker, rerank


def retrieve(query: str, client: QdrantClient | None = None) -> list[dict]:
    client = client or get_qdrant_client()
    candidates = search(client=client, user_query_raw=query, top_k=20)
    if not candidates:
        return []
    reranker = get_reranker()
    ranked = rerank(model=reranker, query=query, chunks=candidates,
                    top_k=settings.reranker_top_k)
    return ranked

def format_context(chunks: list[dict]) -> str:
    if not chunks:
        return ""
    headers = [(f"[Source: {chunk["source"]}, Page: {chunk["page"]}]\n"
               f"Text: {chunk["text"]}") for chunk in chunks]
    context = "\n\n---\n\n".join(headers)
    return context