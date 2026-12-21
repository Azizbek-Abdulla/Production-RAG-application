"""
Embedding generation using OpenAIEmbeddings (OpenAI or SiliconFlow + Qdrant/bm25)
or BGEM3FlagModel.

Usage:
    from rag.embeddings import get_embedder, embed_texts

    embedder = get_embedder()
    dense_vectors, sparse_vectors = embed_texts(embedder, ["Hello world", "hello python"])
"""

from fastembed import SparseTextEmbedding
from FlagEmbedding import BGEM3FlagModel
from langchain_openai import OpenAIEmbeddings
from qdrant_client.http import models as qmodels

from app.config import settings
from utils.log import get_logger

logger = get_logger(__name__)

_embedding_cache = None
_bm25_cache = None


def _get_bm25_embedder() -> SparseTextEmbedding:
    """Lazily loads Qdrant's lightweight BM25 sparse encoder once per process."""
    global _bm25_cache
    if _bm25_cache is None:
        logger.info("Loading Qdrant/bm25 sparse model")
        _bm25_cache = SparseTextEmbedding(model_name="Qdrant/bm25")
        logger.info("Qdrant/bm25 sparse model loaded")
    return _bm25_cache


def get_embedder():
    """
    Loads the embedding model once and reuses it. Loading is slow,
    so this is cached at the module level -- call this once
    at app startup, not per-request.
    """
    global _embedding_cache

    if _embedding_cache is not None:
        return _embedding_cache

    backend = str(getattr(settings, "embedding_backend", "oss")).lower()

    if backend == "oss":
        model_name = settings.oss_embedding_model
        logger.info("Loading embedding model", backend=backend, model=model_name)
        _embedding_cache = BGEM3FlagModel(model_name)
    elif backend == "siliconflow":
        model_name = getattr(
            settings, "siliconflow_embedding_model", "Qwen/Qwen3-Embedding-8B"
        )
        base_url = getattr(
            settings, "siliconflow_base_url", "https://api.siliconflow.com/v1"
        )
        api_key = settings.siliconflow_api_key
        dimensions = getattr(settings, "siliconflow_embedding_dimensions", 1024)

        logger.info(
            "Loading embedding model",
            backend=backend,
            model=model_name,
            dimensions=dimensions,
        )
        _embedding_cache = OpenAIEmbeddings(
            model=model_name,
            api_key=api_key,
            base_url=base_url,
            dimensions=dimensions,
            check_embedding_ctx_length=False,
        )
        _get_bm25_embedder()
    else:
        model_name = settings.api_embedding_model
        logger.info("Loading embedding model", backend=backend, model=model_name)
        _embedding_cache = OpenAIEmbeddings(model=model_name)
        _get_bm25_embedder()

    logger.info("Embedding model loaded")
    return _embedding_cache


def embed_texts(
    embedder, texts: list[str]
) -> tuple[list[list[float]], list[qmodels.SparseVector]]:
    """
    Embeds a batch of texts and returns dense vectors and sparse vectors.
    """
    if not texts:
        logger.warning("embed_texts called with an empty list")
        return [], []

    logger.info("Embedding texts", num_texts=len(texts))

    if isinstance(embedder, OpenAIEmbeddings):
        dense_vectors = embedder.embed_documents(texts)
        bm25 = _get_bm25_embedder()
        sparse_vectors = [
            qmodels.SparseVector(
                indices=vec.indices.tolist(),
                values=vec.values.tolist(),
            )
            for vec in bm25.embed(texts)
        ]
        logger.info(
            "Embedding complete",
            num_vectors=len(dense_vectors),
            sparse_backend="Qdrant/bm25",
        )
        return dense_vectors, sparse_vectors

    output = embedder.encode(
        texts,
        batch_size=12,
        max_length=8192,
        return_dense=True,
        return_sparse=True,
        return_colbert_vecs=False,
    )

    dense_vectors = output["dense_vecs"].tolist()
    sparse_vectors_raw = output["lexical_weights"]

    sparse_vectors = [
        qmodels.SparseVector(
            indices=[int(k) for k in item.keys()],
            values=[float(v) for v in item.values()],
        )
        for item in sparse_vectors_raw
    ]

    logger.info("Embedding complete", num_vectors=len(dense_vectors))
    return dense_vectors, sparse_vectors


def embed_query(embedder, query: str) -> tuple[list[float], qmodels.SparseVector]:
    """
    Embeds a single query string.
    """
    dense_vecs, sparse_vecs = embed_texts(embedder=embedder, texts=[query])
    return dense_vecs[0], sparse_vecs[0]