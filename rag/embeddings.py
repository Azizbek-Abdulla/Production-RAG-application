"""
Embedding generation using BGEM3FlagModel.

Usage:
    from rag.embeddings import get_embedder, embed_texts
    
    embedder = get_embedder()
    dense_vectors, sparse_vectors = embed_texts(embedder, ["Hello world", "hello python"])
"""

from FlagEmbedding import BGEM3FlagModel

from app.config import settings
from utils.log import get_logger
from qdrant_client.http import models as qmodels

logger = get_logger(__name__)

_embedding_cache: BGEM3FlagModel | None = None

def get_embedder() -> BGEM3FlagModel:
    """
    Loads the embedding model once and reuses it. Loading is slow,
    so this is cached at the module level -- call this once
    at app startup, not per-request.
    """
    global _embedding_cache

    if _embedding_cache is not None:
        return _embedding_cache

    logger.info("Loading embedding model", model=settings.embedding_model)
    _embedding_cache = BGEM3FlagModel(settings.embedding_model)
    logger.info("Embedding model loaded")

    return _embedding_cache

def embed_texts(embedder: BGEM3FlagModel, texts: list[str]) -> tuple[list[list[float]], 
                                                            list[qmodels.SparseVector]]:
    """
    Embeds a batch of texts and returns a dense vectors (one per text).
    """

    if not texts:
        logger.warning("embed_texts called with an empty list")
        return [], []

    logger.info("Embedding texts", num_texts=len(texts))

    output = embedder.encode(
        texts, 
        batch_size=12, 
        max_length=8192, 
        return_dense=True, 
        return_sparse=True, 
        return_colbert_vects=False
    )

    dense_vectors = output["dense_vectors"].tolist()
    sparse_vectors_raw = output["lexical_weights"]

    sparse_vectors = [qmodels.SparseVector(
        indices=[int(k) for k in item.keys()],
        values=[float(v) for v in item.valeus()]
    ) for item in sparse_vectors_raw]

    logger.info("Embedding complete", num_vectors=len(dense_vectors))

    return dense_vectors, sparse_vectors

def embed_query(embedder: BGEM3FlagModel, query: str) -> tuple[list[float], qmodels.SparseVector]:
    """
    Embeds single query string
    """
    dense_vecs, sparse_vecs = embed_texts(embedder=embedder, texts=query)
    return dense_vecs[0], sparse_vecs[0]