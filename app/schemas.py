from pydantic import BaseModel, Field


class MessageCreateRequest(BaseModel):
    query: str = Field(default=..., min_length=1, max_length=4000)


class SourceItem(BaseModel):
    source: str
    page: int | None = None
    score: float | None = None
    text: str


class CitationItem(BaseModel):
    marker: str
    chunk_id: int | str | None = None
    source: str
    page: int | None = None
    score: float | None = None
    snippet: str


class CandidateItem(BaseModel):
    source: str
    page: int | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None
    passed_rerank: bool = False
    used_in_answer: bool = False
    text: str


class MessageResponse(BaseModel):
    session_id: str
    answer: str
    citations: list[CitationItem] = []
    sources: list[SourceItem] = []
    candidates: list[CandidateItem] = []
    intent: str


class DocumentResponse(BaseModel):
    filename: str
    chunks_indexed: int
    message: str


class HistoryResponse(BaseModel):
    session_id: str
    limit: int
    messages: list[dict[str, str]]
