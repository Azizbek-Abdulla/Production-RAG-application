import re
from pathlib import Path

from agent.graph import run_agent
from app.schemas import (
    CandidateItem,
    CitationItem,
    DocumentResponse,
    HistoryResponse,
    MessageResponse,
    SourceItem,
)
from database.memory import clear_history, get_history, list_sessions
from database.vector_store import ensure_collection, get_qdrant_client, upsert_chunks
from rag.chunker import chunk_document
from rag.embeddings import embed_texts, get_embedder


def _extract_cited_indices(answer: str) -> list[int]:
    """Extracts unique 1-based [C1], [C2] citation indices in order of appearance."""
    seen: set[int] = set()
    ordered: list[int] = []
    for match in re.findall(r"\[C([\d,\sC]+)\]", answer):
        for num in re.findall(r"\d+", match):
            idx = int(num)
            if idx not in seen:
                seen.add(idx)
                ordered.append(idx)
    return ordered


_CITATION_TAG_RE = re.compile(r"\s*\[C\d+(?:\s*,\s*C?\d+)*\]")


def create_session_message(query: str, session_id: str) -> MessageResponse:
    """Runs the LangGraph agent for a session and returns separated answer + citation metadata."""
    result = run_agent(query=query, session_id=session_id)
    raw_answer = result["answer"]

    raw_sources = result.get("sources", [])
    cited_indices = _extract_cited_indices(raw_answer)
    cited_set = set(cited_indices)

    clean_answer = _CITATION_TAG_RE.sub("", raw_answer)
    clean_answer = re.sub(r"\s+([.,;:!?])", r"\1", clean_answer).strip()

    citations: list[CitationItem] = []
    for idx in cited_indices:
        if 1 <= idx <= len(raw_sources):
            src = raw_sources[idx - 1]
            citations.append(
                CitationItem(
                    marker=f"C{idx}",
                    chunk_id=src.get("chunk_id"),
                    source=Path(src.get("source", "unknown")).name,
                    page=src.get("page"),
                    score=src.get("rerank_score") or src.get("score"),
                    snippet=str(src.get("text", "")),
                )
            )

    sources = [
        SourceItem(
            source=Path(src.get("source", "unknown")).name,
            page=src.get("page"),
            score=src.get("rerank_score") or src.get("score"),
            text=src.get("text", ""),
        )
        for src in raw_sources
    ]

    candidates = [
        CandidateItem(
            source=Path(cand.get("source", "unknown")).name,
            page=cand.get("page"),
            rrf_score=cand.get("rrf_score"),
            rerank_score=cand.get("rerank_score"),
            passed_rerank=bool(cand.get("passed_rerank", False)),
            used_in_answer=(idx in cited_set),
            text=cand.get("text", ""),
        )
        for idx, cand in enumerate(result.get("candidates", []), start=1)
    ]

    return MessageResponse(
        session_id=session_id,
        answer=clean_answer,
        citations=citations,
        sources=sources,
        candidates=candidates,
        intent=result.get("intent", "direct"),
    )


def ingest_document(file_path: Path, filename: str) -> DocumentResponse:
    """Parses, chunks, embeds, and indexes a PDF document into Qdrant."""
    chunks = chunk_document(file_path=str(file_path))
    if not chunks:
        return DocumentResponse(
            filename=filename,
            chunks_indexed=0,
            message="Hujjatdan matn ajratib olinmadi (bo'sh PDF)",
        )

    for chunk in chunks:
        chunk.source = filename

    embedder = get_embedder()
    texts = [chunk.text for chunk in chunks]
    embeddings = embed_texts(embedder=embedder, texts=texts)

    client = get_qdrant_client()
    ensure_collection(client=client)
    upsert_chunks(client=client, chunks=chunks, embeddings=embeddings)

    return DocumentResponse(
        filename=filename,
        chunks_indexed=len(chunks),
        message=f"'{filename}' fayli muvaffaqqiyatli tekshirildi, ({len(chunks)} ta bo'lak)",
    )


def history_messages(session_id: str, limit: int = 20) -> HistoryResponse:
    """Fetches paginated conversation history for a session."""
    messages = get_history(session_id=session_id, limit=limit)
    return HistoryResponse(session_id=session_id, limit=limit, messages=messages)


def clear_session_messages(session_id: str) -> dict[str, str]:
    """Idempotently clears conversation history for a session."""
    clear_history(session_id=session_id)
    return {"session_id": session_id, "status": "cleared"}


def get_all_sessions() -> list[dict[str, str]]:
    return list_sessions()
