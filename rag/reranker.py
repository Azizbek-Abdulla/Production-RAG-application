"""
This module is used to rerank retrieved chunks (dictionaries with text, source,
and page metadata) using an open-source cross-encoder model.

Usage:
    from rag.reranker import get_reranker, rerank

    reranker_model = get_reranker()
    chunks_for_context = rerank(reranker_model, "Kitob qachon yozilgan?", chunks, top_k=7)
"""

from functools import lru_cache

from FlagEmbedding import FlagReranker

from app.config import settings
from utils.log import get_logger

logger = get_logger(__name__)

@lru_cache(maxsize=1)
def get_reranker() -> FlagReranker:
    logger.info("Reranker model is set")
    return FlagReranker(model_name_or_path=settings.reranker_model)

def rerank(model: FlagReranker, 
           query: str, 
           chunks: list[dict], 
           top_k: int = 7) -> list[dict]:
    if not chunks:
        logger.warning("rerank function is called with empty list of chunks")
        return []
    pairs = [[query, chunk["text"]] for chunk in chunks]
    scores = model.compute_score(sentence_pairs=pairs, normalize=True)

    if isinstance(scores, float):
        scores = [scores]

    scored = sorted(zip(scores, chunks, strict=True),
                    key=lambda x: x[0], 
                    reverse=True)[:top_k]

    logger.info("reranking is complete")
    return [{**chunk, "rerank_score": round(float(score), 4)} for score, chunk in 
            scored]