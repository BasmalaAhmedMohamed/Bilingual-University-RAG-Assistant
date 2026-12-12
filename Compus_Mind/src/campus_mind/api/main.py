"""FastAPI application exposing chat, STT, PDF ingestion, page citation images, and session memory."""

import shutil
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from campus_mind.container import AppContainer, build_container
from campus_mind.schemas import (
    ChatMessageRecord,
    ChatRequest,
    ChatResponse,
    DocumentCategory,
    DocumentRecord,
    IngestResponse,
    LanguageCode,
    SessionSummary,
    TranscriptResponse,
)


def _get_container(request: Request) -> AppContainer:
    return request.app.state.container


def create_app(container: AppContainer | None = None) -> FastAPI:
    """Create FastAPI app; accepts an injected AppContainer for testing."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        active_container = container or build_container()
        await active_container.startup()
        app.state.container = active_container
        try:
            yield
        finally:
            if container is None:
                await active_container.shutdown()

    app = FastAPI(
        title="Campus Mind API",
        version="0.1.0",
        description="Bilingual (Arabic/English) text and voice university RAG backend.",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    # ------------------------------------------------------------------
    # Chat & Voice
    # ------------------------------------------------------------------

    @app.post("/api/v1/chat", response_model=ChatResponse)
    async def chat(request: Request, body: ChatRequest) -> ChatResponse:
        c = _get_container(request)
        return await c.rag_pipeline.answer_question(body)

    @app.post("/api/v1/audio/transcribe", response_model=TranscriptResponse)
    async def transcribe_audio(
        request: Request,
        file: Annotated[UploadFile, File(...)],
        language_hint: Annotated[Literal["ar", "en"] | None, Form()] = None,
    ) -> TranscriptResponse:
        c = _get_container(request)
        audio_bytes = await file.read()
        if not audio_bytes:
            raise HTTPException(status_code=400, detail="Uploaded audio file is empty.")
        return await c.stt_service.transcribe(
            audio_bytes=audio_bytes,
            filename=file.filename or "question.wav",
            language_hint=language_hint,
        )

    # ------------------------------------------------------------------
    # Documents & Page Citations
    # ------------------------------------------------------------------

    @app.post("/api/v1/documents/ingest", response_model=IngestResponse)
    async def ingest_document(
        request: Request,
        file: Annotated[UploadFile, File(...)],
        doc_category: Annotated[DocumentCategory, Form(...)],
        subject_name: Annotated[str, Form(...)],
        language: Annotated[LanguageCode, Form(...)],
        force_reingest: Annotated[bool, Form()] = False,
    ) -> IngestResponse:
        c = _get_container(request)
        filename = file.filename or "document.pdf"
        if not filename.lower().endswith(".pdf"):
            raise HTTPException(status_code=400, detail="Only PDF files are supported.")

        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
            tmp_path = Path(tmp.name)
            shutil.copyfileobj(file.file, tmp)

        try:
            return await c.ingestion_pipeline.ingest_pdf(
                pdf_path=tmp_path,
                doc_category=doc_category,
                subject_name=subject_name.strip(),
                language=language,
                doc_name=filename,
                force_reingest=force_reingest,
            )
        finally:
            tmp_path.unlink(missing_ok=True)

    @app.get("/api/v1/documents", response_model=list[DocumentRecord])
    async def list_documents(request: Request) -> list[DocumentRecord]:
        c = _get_container(request)
        return await c.sqlite_store.list_documents()

    @app.delete("/api/v1/documents/{doc_id}")
    async def delete_document(request: Request, doc_id: str) -> dict[str, str]:
        c = _get_container(request)
        doc = await c.sqlite_store.get_document(doc_id)
        if doc is None:
            raise HTTPException(status_code=404, detail="Document not found.")
        await c.qdrant_store.delete_document(doc_id)
        await c.sqlite_store.delete_document(doc_id)

        page_dir = c.settings.page_images_dir / doc_id
        if page_dir.exists():
            shutil.rmtree(page_dir, ignore_errors=True)
        for stored_pdf in c.settings.uploads_dir.glob(f"{doc_id}_*"):
            stored_pdf.unlink(missing_ok=True)

        return {"status": "deleted", "doc_id": doc_id}

    @app.get("/api/v1/documents/{doc_id}/pages/{page_number}")
    async def get_page_image(request: Request, doc_id: str, page_number: int) -> FileResponse:
        c = _get_container(request)
        img_path = c.settings.page_images_dir / doc_id / f"page_{page_number}.png"
        if not img_path.exists():
            raise HTTPException(status_code=404, detail="Cited page image not found.")
        return FileResponse(path=img_path, media_type="image/png")

    # ------------------------------------------------------------------
    # Persistent Sessions
    # ------------------------------------------------------------------

    @app.get("/api/v1/sessions", response_model=list[SessionSummary])
    async def list_sessions(request: Request) -> list[SessionSummary]:
        c = _get_container(request)
        return await c.sqlite_store.list_sessions()

    @app.post("/api/v1/sessions", response_model=SessionSummary)
    async def create_session(request: Request, title: str = "New Chat") -> SessionSummary:
        c = _get_container(request)
        return await c.sqlite_store.create_session(title=title)

    @app.get("/api/v1/sessions/{session_id}/messages", response_model=list[ChatMessageRecord])
    async def get_session_messages(
        request: Request, session_id: str
    ) -> list[ChatMessageRecord]:
        c = _get_container(request)
        session = await c.sqlite_store.get_session(session_id)
        if session is None:
            raise HTTPException(status_code=404, detail="Session not found.")
        return await c.sqlite_store.get_messages(session_id)

    @app.delete("/api/v1/sessions/{session_id}")
    async def delete_session(request: Request, session_id: str) -> dict[str, str]:
        c = _get_container(request)
        await c.sqlite_store.delete_session(session_id)
        return {"status": "deleted", "session_id": session_id}

    return app


app = create_app()
