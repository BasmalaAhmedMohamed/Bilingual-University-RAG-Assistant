"""FastAPI endpoint tests covering health, ingestion, page image serving, STT, chat, and sessions."""

from pathlib import Path

from fastapi.testclient import TestClient
from qdrant_client import AsyncQdrantClient

from campus_mind.api.main import create_app
from campus_mind.config import Settings
from campus_mind.container import AppContainer
from campus_mind.ingestion.pdf_renderer import RenderedPage
from campus_mind.ingestion.pipeline import IngestionPipeline
from campus_mind.memory.sqlite_store import SQLiteStore
from campus_mind.rag.pipeline import CampusMindPipeline
from campus_mind.retrieval.qdrant_store import QdrantHybridStore
from campus_mind.schemas import (
    BlockType,
    ExtractedBlock,
    LanguageCode,
    PageExtraction,
    TranscriptResponse,
)
from tests.test_qdrant_store import DeterministicTestEmbedder
from tests.test_rag_pipeline import FakeGenerator, FakeRewriter, FakeRouter


class FakeVLMExtractor:
    async def extract_document_pages(
        self,
        rendered_pages: list[RenderedPage],
        doc_name: str,
        subject_name: str,
        on_page_done: object | None = None,
    ) -> list[PageExtraction]:
        return [
            PageExtraction(
                page_number=p.page_number,
                detected_language=LanguageCode.EN,
                section_headings=[f"Page {p.page_number}"],
                blocks=[
                    ExtractedBlock(
                        block_type=BlockType.PROSE,
                        heading="Machine Learning",
                        content=f"Extracted page {p.page_number} content for {subject_name}.",
                        bilingual_keywords=["machine learning", "التعلم الآلي"],
                    )
                ],
            )
            for p in rendered_pages
        ]


class FakeSTTService:
    async def transcribe(
        self, audio_bytes: bytes, filename: str = "question.wav", language_hint: str | None = None
    ) -> TranscriptResponse:
        return TranscriptResponse(
            text="ما هي أنواع التعلم الآلي؟",
            detected_language="ar",
            model_used="gpt-4o-transcribe",
        )


def _build_test_container(tmp_path: Path) -> AppContainer:
    settings = Settings(
        data_dir=tmp_path,
        sqlite_db_path=tmp_path / "api_test.db",
        qdrant_mode="memory",
        pdf_render_dpi=72,
    )
    settings.ensure_directories()
    sqlite_store = SQLiteStore(settings.sqlite_db_path)
    qdrant_client = AsyncQdrantClient(location=":memory:")
    qdrant_store = QdrantHybridStore(
        client=qdrant_client,
        collection_name="api_test",
        dense_embedder=DeterministicTestEmbedder(dims=32),
        dense_dims=32,
    )
    ingestion_pipeline = IngestionPipeline(
        settings=settings,
        extractor=FakeVLMExtractor(),  # type: ignore[arg-type]
        qdrant_store=qdrant_store,
        sqlite_store=sqlite_store,
    )
    rag_pipeline = CampusMindPipeline(
        settings=settings,
        sqlite_store=sqlite_store,
        qdrant_store=qdrant_store,
        router=FakeRouter(),  # type: ignore[arg-type]
        rewriter=FakeRewriter(),  # type: ignore[arg-type]
        generator=FakeGenerator(),  # type: ignore[arg-type]
    )
    return AppContainer(
        settings=settings,
        sqlite_store=sqlite_store,
        qdrant_client=qdrant_client,
        qdrant_store=qdrant_store,
        ingestion_pipeline=ingestion_pipeline,
        rag_pipeline=rag_pipeline,
        stt_service=FakeSTTService(),  # type: ignore[arg-type]
    )


def test_api_end_to_end_with_sample_pdf(tmp_path: Path) -> None:
    sample_pdf = Path("ML_English.pdf")
    assert sample_pdf.exists()

    container = _build_test_container(tmp_path)
    app = create_app(container=container)

    with TestClient(app) as client:
        assert client.get("/health").json() == {"status": "ok"}

        # 1. Ingest real ML_English.pdf (rendered to PNGs via PyMuPDF, mocked VLM)
        with sample_pdf.open("rb") as f:
            ingest_resp = client.post(
                "/api/v1/documents/ingest",
                files={"file": ("ML_English.pdf", f, "application/pdf")},
                data={
                    "doc_category": "subject_material",
                    "subject_name": "Machine Learning",
                    "language": "en",
                },
            )
        assert ingest_resp.status_code == 200
        ingest_data = ingest_resp.json()
        assert ingest_data["status"] == "ingested"
        doc_id = ingest_data["document"]["doc_id"]
        assert ingest_data["document"]["page_count"] == 4

        # 2. Fetch rendered PNG citation page image
        page_resp = client.get(f"/api/v1/documents/{doc_id}/pages/1")
        assert page_resp.status_code == 200
        assert page_resp.headers["content-type"] == "image/png"

        # 3. Transcribe voice audio
        stt_resp = client.post(
            "/api/v1/audio/transcribe",
            files={"file": ("voice.wav", b"RIFFfakewavbytes", "audio/wav")},
        )
        assert stt_resp.status_code == 200
        assert stt_resp.json()["detected_language"] == "ar"

        # 4. Ask bilingual chat question & verify persisted session
        chat_resp = client.post(
            "/api/v1/chat",
            json={"question": stt_resp.json()["text"], "input_mode": "voice"},
        )
        assert chat_resp.status_code == 200
        chat_data = chat_resp.json()
        assert chat_data["grounded"] is True
        assert chat_data["citations"][0]["page_image_url"].startswith(f"/api/v1/documents/{doc_id}/pages/")

        sessions_resp = client.get("/api/v1/sessions")
        assert len(sessions_resp.json()) == 1
        sid = chat_data["session_id"]

        msgs_resp = client.get(f"/api/v1/sessions/{sid}/messages")
        assert len(msgs_resp.json()) == 2

        # 5. Delete document
        del_resp = client.delete(f"/api/v1/documents/{doc_id}")
        assert del_resp.status_code == 200
        assert client.get("/api/v1/documents").json() == []
