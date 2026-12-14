import os
import shutil
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import APIRouter, Depends, FastAPI, File, HTTPException, Query, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from langfuse import get_client

from app.config import settings
from app.schemas import DocumentResponse, HistoryResponse, MessageCreateRequest, MessageResponse
from app.security import verify_api_key
from app.services import (
    clear_session_messages,
    create_session_message,
    get_all_sessions,
    history_messages,
    ingest_document,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    yield
    if settings.LANGFUSE_SECRET_KEY and settings.LANGFUSE_PUBLIC_KEY:
        get_client().flush()


from database.vector_store import get_qdrant_client

app = FastAPI(title="Production RAG agent API", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
router = APIRouter(
    prefix="/api/v1",
    dependencies=[Depends(verify_api_key)],
)


@app.get("/health", status_code=status.HTTP_200_OK)
def return_health():
    try:
        get_qdrant_client().get_collections()
        qdrant_status = "connected"
    except Exception:
        qdrant_status = "disconnected"
    return {"status": "healthy", "qdrant": qdrant_status}


@router.post("/documents", response_model=DocumentResponse, status_code=status.HTTP_201_CREATED)
def documents(file: UploadFile = File(...)):
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="Only PDF files are supported.",
        )

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            shutil.copyfileobj(file.file, tmp)
            tmp_path = tmp.name
        return ingest_document(file_path=Path(tmp_path), filename=file.filename)
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)


@router.post(
    "/sessions/{session_id}/messages",
    response_model=MessageResponse,
    status_code=status.HTTP_201_CREATED,
)
def create_message(session_id: str, body: MessageCreateRequest):
    return create_session_message(query=body.query, session_id=session_id)


@router.get(
    "/sessions/{session_id}/messages",
    response_model=HistoryResponse,
    status_code=status.HTTP_200_OK,
)
def read_session_history(session_id: str, limit: int = Query(default=20, ge=1, le=100)):
    return history_messages(session_id=session_id, limit=limit)


@router.delete("/sessions/{session_id}/messages", status_code=status.HTTP_200_OK)
def remove_session_history(session_id: str):
    return clear_session_messages(session_id=session_id)


@router.get("/sessions", status_code=status.HTTP_200_OK)
def list_all_sessions():
    return {"sessions": get_all_sessions()}


app.include_router(router=router)
app.mount("/ui", StaticFiles(directory="ui", html=True), name="ui")
