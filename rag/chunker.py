from collections import defaultdict
from dataclasses import dataclass, field

from docling.document_converter import DocumentConverter
from langchain_text_splitters import RecursiveCharacterTextSplitter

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

def parse_document(file_path: str):
    """
    Uses docling to convert a raw file into a structured document object
    with page-level text already extracted.
    """
    logger.info("Parsing document", file_path = file_path)

    converter = DocumentConverter()
    result = converter.convert(file_path)

    num_pages = len(result.document.pages)
    logger.info("Document parsed", file_path = file_path, num_pages = num_pages)

    return result.document

def get_text_splitter(
        chunk_size: int = 1000,
        chunk_overlap: int = 150
    ) -> RecursiveCharacterTextSplitter:
    """
    Builds a splitter that splits the text by paragraph first, 
    then sentence, words and then raw characters -- falling back only as far as
    it needs to in order to hit chunk_size.
    """

    return RecursiveCharacterTextSplitter(
        separators=["\n\n", "\n", ". ", ", ", " ", ""],
        chunk_size = chunk_size, 
        chunk_overlap = chunk_overlap
    )

def split_into_chunks(text: str, 
                      chunk_size: int = 1000, 
                      chunk_overlap: int = 150) -> list[str]:
    """Splits the text into overlapping, boundary-aware chunks"""
    splitter = get_text_splitter(chunk_size, chunk_overlap)
    return splitter.split_text(text)

def chunk_document(
    file_path: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
) -> list[Chunk]:
    """Parse a file with docling and split each page's text into chunks with exact page numbers."""
    document = parse_document(file_path)

    pages_text: dict[int, list[str]] = defaultdict(list)
    for item, _level in document.iterate_items():
        text = getattr(item, "text", None)
        if not text or not text.strip():
            continue
        page_num = item.prov[0].page_no if getattr(item, "prov", None) else 1
        pages_text[page_num].append(text.strip())

    all_chunks: list[Chunk] = []
    chunk_counter = 0

    for page_num in sorted(pages_text.keys()):
        full_page_text = "\n\n".join(pages_text[page_num])
        page_chunks = split_into_chunks(full_page_text, chunk_size, chunk_overlap)

        for chunk_text in page_chunks:
            all_chunks.append(
                Chunk(
                    text=chunk_text,
                    source=file_path,
                    page=page_num,
                    chunk_id=chunk_counter,
                )
            )
            chunk_counter += 1

    logger.info("Chunking complete", file_path=file_path, total_chunks=len(all_chunks))
    return all_chunks