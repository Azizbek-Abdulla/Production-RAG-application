from dataclasses import dataclass, field
from functools import lru_cache

from docling.chunking import HybridChunker
from docling.document_converter import DocumentConverter
from transformers import AutoTokenizer

from app.config import settings
from utils.log import get_logger

logger = get_logger(__name__)


@dataclass
class Chunk:
    """One unit of text that will become one vector in Qdrant"""

    text: str
    source: str
    page: int
    chunk_id: int
    metadata: dict = field(default_factory=dict)


@lru_cache(maxsize=1)
def get_hybrid_chunker(max_tokens: int = 512) -> HybridChunker:
    tokenizer = AutoTokenizer.from_pretrained(settings.embedding_model)
    return HybridChunker(tokenizer=tokenizer, max_tokens=max_tokens, merge_peers=True)


def parse_document(file_path: str):
    logger.info("Parsing document", file_path=file_path)
    converter = DocumentConverter()
    result = converter.convert(file_path)
    logger.info("Document parsed", file_path=file_path, num_pages=len(result.document.pages))
    return result.document


def chunk_document(
    file_path: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
) -> list[Chunk]:
    """Parse a file with Docling and chunk document-wide while preserving exact page numbers."""
    document = parse_document(file_path)
    chunker = get_hybrid_chunker(max_tokens=512)

    all_chunks: list[Chunk] = []
    for idx, doc_chunk in enumerate(chunker.chunk(dl_doc=document)):
        pages = sorted(
            {
                prov.page_no
                for item in doc_chunk.meta.doc_items
                for prov in getattr(item, "prov", [])
                if getattr(prov, "page_no", None) is not None
            }
        )
        primary_page = pages[0] if pages else 1
        enriched_text = chunker.contextualize(chunk=doc_chunk).strip()
        if not enriched_text:
            continue

        all_chunks.append(
            Chunk(
                text=enriched_text,
                source=file_path,
                page=primary_page,
                chunk_id=idx,
                metadata={"pages": pages, "page_end": pages[-1] if pages else primary_page},
            )
        )

    logger.info("Chunking complete", file_path=file_path, total_chunks=len(all_chunks))
    return all_chunks
