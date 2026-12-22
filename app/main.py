import os
import shutil
import tempfile
import threading
from collections import defaultdict
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import (
    APIRouter,
    Depends,
    FastAPI,
    File,
    HTTPException,
    Query,
    Request,
    UploadFile,
    status,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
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
from database.vector_store import get_qdrant_client

DEMO_PDF_PATH = Path("data/demo_sample.pdf")
MAX_GUEST_QUERIES = 5
guest_query_counts: dict[str, int] = defaultdict(int)
upload_semaphore = threading.Semaphore(2)
demo_uploaded_docs: list[str] = []


def check_guest_quota(request: Request) -> None:
    client_ip = request.client.host if request.client else "unknown"
    guest_id = request.headers.get("X-Guest-Id", client_ip)
    key = f"{client_ip}:{guest_id}"
    if guest_query_counts[key] >= MAX_GUEST_QUERIES:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=(
                "Guest demo limit (5 queries) reached. "
                "Please contact Azizbek Abdulla for full API access."
                ))
    guest_query_counts[key] += 1


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        if DEMO_PDF_PATH.exists():
            collections = get_qdrant_client().get_collections().collections
            if not collections:
                ingest_document(file_path=DEMO_PDF_PATH, filename=DEMO_PDF_PATH.name)
    except Exception:
        pass
    yield
    if settings.LANGFUSE_SECRET_KEY and settings.LANGFUSE_PUBLIC_KEY:
        get_client().flush()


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

demo_router = APIRouter(prefix="/api/demo", tags=["Public Demo"])

@app.get("/", include_in_schema=False)
def serve_home():
    return FileResponse("ui/index.html")


@app.get("/health", status_code=status.HTTP_200_OK)
def return_health():
    try:
        get_qdrant_client().get_collections()
        qdrant_status = "connected"
    except Exception:
        qdrant_status = "disconnected"
    return {"status": "healthy", "qdrant": qdrant_status}


def _handle_pdf_upload(file: UploadFile) -> DocumentResponse:
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="Only PDF files are supported.",
        )
    if not upload_semaphore.acquire(blocking=False):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Server busy indexing another PDF. Please try again in a few seconds.",
        )
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            shutil.copyfileobj(file.file, tmp)
            tmp_path = tmp.name
        result = ingest_document(file_path=Path(tmp_path), filename=file.filename)
        if file.filename not in demo_uploaded_docs:
            demo_uploaded_docs.append(file.filename)
        return result
    finally:
        upload_semaphore.release()
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)

@router.get("/documents", status_code=status.HTTP_200_OK)
@demo_router.get("/documents", status_code=status.HTTP_200_OK)
def demo_list_documents():
    """Return the pre-indexed demo document and any guest-uploaded PDFs."""
    names: list[str] = []
    if DEMO_PDF_PATH.exists():
        names.append(DEMO_PDF_PATH.name)
    for name in demo_uploaded_docs:
        if name not in names:
            names.append(name)
    return {"documents": [{"filename": name} for name in names]}

@router.post("/documents", response_model=DocumentResponse, status_code=status.HTTP_201_CREATED)
def documents(file: UploadFile = File(...)):
    return _handle_pdf_upload(file)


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


demo_router = APIRouter(prefix="/api/demo", tags=["Public Demo"])


@demo_router.post(
    "/documents", response_model=DocumentResponse, status_code=status.HTTP_201_CREATED
)
def demo_upload_document(request: Request, file: UploadFile = File(...)):
    check_guest_quota(request)
    return _handle_pdf_upload(file)

@demo_router.post(
    "/sessions/{session_id}/messages",
    response_model=MessageResponse,
    status_code=status.HTTP_201_CREATED,
)
def demo_create_message(session_id: str, body: MessageCreateRequest, request: Request):
    check_guest_quota(request)
    return create_session_message(query=body.query, session_id=session_id)

@demo_router.get("/documents/{filename}", include_in_schema=False)
def demo_view_document(filename: str):
    if filename == DEMO_PDF_PATH.name and DEMO_PDF_PATH.exists():
        return FileResponse(
            DEMO_PDF_PATH,
            media_type="application/pdf",
            headers={"Content-Disposition": f'inline; filename="{DEMO_PDF_PATH.name}"'},
        )
    raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="PDF preview not available.")

app.include_router(router=router)
app.include_router(router=demo_router)
app.mount("/ui", StaticFiles(directory="ui", html=True), name="ui")
