"""
Qdrant vector store: collection setup, upserting embedded chunks, and search.

Usage:
    from database.vector_store import get_qdrant_client, ensure_collection, upsert_chunks
    client = get_qdrant_client()
    ensure_collection(client)
    upsert_chunks(client, chunks, embeddings)
"""

import uuid
from functools import lru_cache
from pathlib import Path

from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels

from app.config import settings
from rag.embeddings import embed_query, get_embedder
from utils.log import get_logger

logger = get_logger(__name__)


@lru_cache(maxsize=1)
def get_qdrant_client() -> QdrantClient:
    """
    Creates a Qdrant client from settings (works for both local and Qdrant Cloud).
    """
    logger.info("connecting to Qdrant", url=settings.qdrant_url)

    client = QdrantClient(
        url=settings.qdrant_url,
        api_key=settings.qdrant_api_key,
        timeout=30.0,
        prefer_grpc=False,
        check_compatibility=False,
    )

    return client


def ensure_collection(client: QdrantClient) -> None:
    """
    Creates a collection if it doesn't already exist. Safe to call on every app
    startup -- it is a no-op if the collection is already there.
    """
    collection_name = settings.qdrant_collection
    existing = [c.name for c in client.get_collections().collections]

    if collection_name in existing:
        logger.info("collection already exists", collection=collection_name)
        return

    logger.info("Creating collection", collection=collection_name, dim=settings.embedding_dim)

    client.create_collection(
        collection_name=collection_name,
        vectors_config={
            "dense": qmodels.VectorParams(
                size=settings.embedding_dim, distance=qmodels.Distance.COSINE
            )
        },
        sparse_vectors_config={
            "sparse": qmodels.SparseVectorParams(modifier=qmodels.Modifier.IDF)
        },
    )


def upsert_chunks(
    client: QdrantClient,
    chunks: list[dict],
    embeddings: tuple[list[list[float]], list[qmodels.SparseVector]],
) -> None:
    dense_vecs, sparse_vecs = embeddings
    if len(chunks) != len(dense_vecs) or len(chunks) != len(sparse_vecs):
        logger.error(
            "Chunks/embedding size mismatch occurred",
            num_chunks=len(chunks),
            num_dense=len(dense_vecs),
            num_sparse=len(sparse_vecs),
        )
        raise ValueError("chunks and embeddings must have the same length")

    if not chunks:
        return

    payloads = [
        {
            "text": c["text"] if isinstance(c, dict) else c.text,
            "source": Path(c["source"] if isinstance(c, dict) else c.source).name,
            "page": c["page"] if isinstance(c, dict) else c.page,
            "chunk_id": (
                c.get("chunk_id") if isinstance(c, dict) else getattr(c, "chunk_id", None)
            ),
        }
        for c in chunks
    ]

    ids = [
        str(
            uuid.uuid5(
                uuid.NAMESPACE_DNS,
                f"{p['source']}:{p['page']}:{idx}:{p['text']}",
            )
        )
        for idx, p in enumerate(payloads)
    ]

    points = qmodels.Batch(
        ids=ids,
        vectors={"dense": dense_vecs, "sparse": sparse_vecs},
        payloads=payloads,
    )

    client.upsert(collection_name=settings.qdrant_collection, points=points)
    logger.info(
        "Upserted chunks into Qdrant", collection=settings.qdrant_collection, num_points=len(chunks)
    )


def _format_matches(points):
    return [
        {
            "text": r.payload.get("text", ""),
            "source": r.payload.get("source", "unknown"),
            "page": r.payload.get("page"),
            "chunk_id": r.payload.get("chunk_id"),
            "score": r.score,
        }
        for r in points
        if r.payload
    ]

def search(
    client: QdrantClient,
    user_query_raw: str,
    top_k: int = 20,
    hybrid_enabled: bool | None = None,
) -> list[dict]:
    """
    Runs retrieval in one of two modes:
    - hybrid_enabled=True: dense + sparse prefetch fused via RRF
      (falls back to dense-only if sparse vectors are empty).
    - hybrid_enabled=False: dense-only vector search.
    """
    use_hybrid = settings.hybrid_enabled if hybrid_enabled is None else hybrid_enabled
    logger.info("Running vector search", top_k=top_k, hybrid_enabled=use_hybrid)

    query_dense, query_sparse = embed_query(embedder=get_embedder(), query=user_query_raw)
    has_sparse = bool(query_sparse and query_sparse.indices)
    prefetch_limit = max(top_k, 20)

    # Scenario 1: hybrid_enabled=True (and sparse vectors exist)
    if use_hybrid and has_sparse:
        results = client.query_points(
            collection_name=settings.qdrant_collection,
            prefetch=[
                qmodels.Prefetch(query=query_dense, using="dense", limit=prefetch_limit),
                qmodels.Prefetch(query=query_sparse, using="sparse", limit=prefetch_limit),
            ],
            query=qmodels.FusionQuery(fusion=qmodels.Fusion.RRF),
            limit=top_k,
            with_payload=True,
        )
        mode_used = "hybrid_rrf"
    else:
        # Scenario 2: hybrid_enabled=False (or API backend with empty sparse vectors)
        if use_hybrid and not has_sparse:
            logger.warning(
                "hybrid_enabled=True requested, but sparse vectors are empty; "
                "falling back to dense-only search"
            )
        results = client.query_points(
            collection_name=settings.qdrant_collection,
            query=query_dense,
            using="dense",
            limit=top_k,
            with_payload=True,
        )
        mode_used = "dense_only"

    matches = _format_matches(results.points)
    logger.info("Search complete", mode=mode_used, num_matches=len(matches))
    return matches
