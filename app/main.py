# --- Imports ---
import os
from pathlib import Path
import tempfile
from typing import Any

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile, status
from fastapi.security import OAuth2PasswordRequestForm
from pydantic import BaseModel, Field

from app.auth import (
    authenticate_user,
    create_access_token,
    verify_access_token,
    verify_webhook_secret,
)
from app.ingest import (
    SUPPORTED_EXTENSIONS,
    delete_document,
    ingest_file,
    list_documents,
)
from app.rag_graph import run_rag_pipeline


# --- App Initialization ---
load_dotenv()
app = FastAPI(title="MigraGuard API", version="1.0.0")


# --- Request & Response Schemas ---
class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"


class QueryRequest(BaseModel):
    question: str = Field(min_length=2)
    top_k: int = Field(default=3, ge=1, le=10)
    doc_type: str | None = None


class Citation(BaseModel):
    id: str
    source: str
    section: str
    doc_type: str
    snippet: str


class TestCase(BaseModel):
    test_id: str
    scenario: str
    expected_result: str
    risk_level: str


class QueryResponse(BaseModel):
    answer: str
    citations: list[Citation]
    test_cases: list[TestCase]
    query_redactions: int = 0
    verified_citations: list[str] = Field(default_factory=list)
    unverified_citations: list[str] = Field(default_factory=list)
    citation_guardrail_passed: bool = False


class WebhookPayload(BaseModel):
    filename: str = Field(min_length=1)
    doc_type: str = "sop"
    version: str = "1.0"


# --- Routes ---
@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/token", response_model=TokenResponse)
def issue_token(form_data: OAuth2PasswordRequestForm = Depends()) -> TokenResponse:
    if not authenticate_user(form_data.username, form_data.password):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid username or password",
            headers={"WWW-Authenticate": "Bearer"},
        )
    token = create_access_token(subject=form_data.username)
    return TokenResponse(access_token=token)


@app.get("/documents")
def get_indexed_documents(
    _user: str = Depends(verify_access_token),
) -> dict[str, Any]:
    docs = list_documents()
    return {"count": len(docs), "documents": docs}


@app.delete("/documents/{source}")
def remove_document(
    source: str,
    _user: str = Depends(verify_access_token),
) -> dict[str, Any]:
    try:
        removed = delete_document(source)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Vector store unavailable: {exc}",
        ) from exc
    if not removed:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document not found: {source}",
        )
    return {"status": "deleted", "source": source, "chunks_removed": removed}


@app.post("/ingest")
async def ingest_document(
    file: UploadFile = File(...),
    doc_type: str = Form("sop"),
    version: str = Form("1.0"),
    _user: str = Depends(verify_access_token),
) -> dict[str, Any]:
    safe_name = Path(file.filename or "upload.txt").name
    suffix = Path(safe_name).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file type: {suffix}",
        )

    payload = await file.read()
    if not payload:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty",
        )

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_file:
            tmp_file.write(payload)
            tmp_path = Path(tmp_file.name)
        return ingest_file(
            file_path=tmp_path,
            doc_type=doc_type,
            version=version,
            source_name=safe_name,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"LLM or vector store unavailable: {exc}",
        ) from exc
    finally:
        if tmp_path and tmp_path.exists():
            tmp_path.unlink()


@app.post("/query", response_model=QueryResponse)
def query_docs(
    body: QueryRequest,
    _user: str = Depends(verify_access_token),
) -> dict[str, Any]:
    try:
        return run_rag_pipeline(
            question=body.question,
            top_k=body.top_k,
            doc_type=body.doc_type,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"LLM or vector store unavailable: {exc}",
        ) from exc


@app.post("/webhooks/doc-updated")
def webhook_doc_updated(
    payload: WebhookPayload,
    _verified: None = Depends(verify_webhook_secret),
) -> dict[str, Any]:
    docs_dir = Path(os.getenv("SAMPLE_DOCS_DIR", "./sample_docs")).resolve()
    safe_name = Path(payload.filename).name
    target = (docs_dir / safe_name).resolve()

    if target.parent != docs_dir or not target.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document not found: {safe_name}",
        )

    if target.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file type: {target.suffix.lower()}",
        )

    result = ingest_file(
        file_path=target,
        doc_type=payload.doc_type,
        version=payload.version,
        source_name=safe_name,
    )
    return {"status": "reindexed", **result}
