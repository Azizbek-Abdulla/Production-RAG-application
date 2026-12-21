from dataclasses import dataclass, field

import fitz  # PyMuPDF

from utils.log import get_logger

logger = get_logger(__name__)


@dataclass
class Chunk:
    """One unit of text that will become one vector in Qdrant."""

    text: str
    source: str
    page: int
    chunk_id: int
    metadata: dict = field(default_factory=dict)


def _split_text_with_overlap(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Split text cleanly along paragraph/sentence boundaries with overlap."""
    cleaned = " ".join(text.split())
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    step = max(1, chunk_size - chunk_overlap)
    while start < len(cleaned):
        end = min(len(cleaned), start + chunk_size)
        if end < len(cleaned):
            # Prefer breaking on a sentence or word boundary
            split_at = max(cleaned.rfind(". ", start, end), cleaned.rfind(" ", start, end))
            if split_at > start + chunk_size // 2:
                end = split_at + 1
        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(cleaned):
            break
        start += step
    return chunks


def chunk_document(
    file_path: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
) -> list[Chunk]:
    """Parse a PDF with PyMuPDF and chunk page-by-page while preserving exact page numbers."""
    logger.info("Parsing document with PyMuPDF", file_path=file_path)
    doc = fitz.open(file_path)
    num_pages = len(doc)
    logger.info("Document parsed", file_path=file_path, num_pages=num_pages)

    all_chunks: list[Chunk] = []
    chunk_idx = 0

    for page_index in range(num_pages):
        page_no = page_index + 1
        page_text = doc[page_index].get_text("text")
        pieces = _split_text_with_overlap(
            page_text, chunk_size=chunk_size, chunk_overlap=chunk_overlap
        )
        for piece in pieces:
            all_chunks.append(
                Chunk(
                    text=piece,
                    source=file_path,
                    page=page_no,
                    chunk_id=chunk_idx,
                    metadata={"pages": [page_no], "page_end": page_no},
                )
            )
            chunk_idx += 1

    doc.close()
    logger.info("Chunking complete", file_path=file_path, total_chunks=len(all_chunks))
    return all_chunks
