from pydantic import BaseModel, Field


class MessageCreateRequest(BaseModel):
    query: str = Field(default=..., min_length=1, max_length=4000)


class SourceItem(BaseModel):
    source: str
    page: int | None = None
    score: float | None = None
    text: str


class MessageResponse(BaseModel):
    session_id: str
    answer: str
    sources: list[SourceItem] = []
    intent: str


class DocumentResponse(BaseModel):
    filename: str
    chunks_indexed: int
    message: str


class HistoryResponse(BaseModel):
    session_id: str
    limit: int
    messages: list[dict[str, str]]
