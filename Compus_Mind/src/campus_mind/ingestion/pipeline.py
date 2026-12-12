"""End-to-end PDF ingestion pipeline: render -> VLM extract -> chunk -> Qdrant + SQLite."""

import shutil
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from campus_mind.config import Settings
from campus_mind.ingestion.chunker import chunk_page_extractions
from campus_mind.ingestion.pdf_renderer import compute_file_sha256, render_pdf_pages
from campus_mind.ingestion.vlm_extractor import VLMPageExtractor
from campus_mind.memory.sqlite_store import SQLiteStore
from campus_mind.retrieval.qdrant_store import QdrantHybridStore
from campus_mind.schemas import DocumentCategory, DocumentRecord, IngestResponse, LanguageCode


class IngestionPipeline:
    """Coordinates PDF rendering, VLM layout extraction, chunking, and vector/metadata indexing."""

    def __init__(
        self,
        settings: Settings,
        extractor: VLMPageExtractor,
        qdrant_store: QdrantHybridStore,
        sqlite_store: SQLiteStore,
    ) -> None:
        self._settings = settings
        self._extractor = extractor
        self._qdrant = qdrant_store
        self._sqlite = sqlite_store

    async def ingest_pdf(
        self,
        pdf_path: Path,
        doc_category: DocumentCategory,
        subject_name: str,
        language: LanguageCode,
        doc_name: str | None = None,
        force_reingest: bool = False,
        on_progress: Callable[[str], None] | None = None,
    ) -> IngestResponse:
        """Ingest a PDF file into Qdrant and SQLite, skipping unchanged duplicates by SHA-256."""
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF file not found: {pdf_path}")

        resolved_name = doc_name or pdf_path.name
        file_hash = compute_file_sha256(pdf_path)

        existing = await self._sqlite.get_document_by_hash(file_hash)
        if existing is not None:
            if not force_reingest:
                return IngestResponse(status="already_exists", document=existing)
            await self._qdrant.delete_document(existing.doc_id)
            await self._sqlite.delete_document(existing.doc_id)

        doc_id = str(uuid.uuid4())
        stored_pdf_path = self._settings.uploads_dir / f"{doc_id}_{resolved_name}"
        page_dir = self._settings.page_images_dir / doc_id

        try:
            shutil.copy2(pdf_path, stored_pdf_path)

            rendered_pages = render_pdf_pages(
                pdf_path=stored_pdf_path,
                output_dir=page_dir,
                dpi=self._settings.pdf_render_dpi,
            )
            if on_progress is not None:
                on_progress(f"Rendered {len(rendered_pages)} pages to PNG.")
            page_image_paths = {p.page_number: str(p.image_path) for p in rendered_pages}

            def _page_cb(page_num: int, total: int, elapsed: float) -> None:
                if on_progress is not None:
                    on_progress(f"Extracted page {page_num}/{total} via VLM ({elapsed:.1f}s)")

            extractions = await self._extractor.extract_document_pages(
                rendered_pages=rendered_pages,
                doc_name=resolved_name,
                subject_name=subject_name,
                on_page_done=_page_cb,
            )

            chunks = chunk_page_extractions(
                extractions=extractions,
                doc_id=doc_id,
                doc_name=resolved_name,
                doc_category=doc_category,
                subject_name=subject_name,
                doc_language=language,
                page_image_paths=page_image_paths,
                max_prose_chars=self._settings.max_prose_chunk_chars,
                prose_overlap=self._settings.prose_chunk_overlap,
            )
            if on_progress is not None:
                on_progress(f"Indexing {len(chunks)} chunks into Qdrant (dense + BM25)...")

            await self._qdrant.upsert_chunks(chunks)

            record = DocumentRecord(
                doc_id=doc_id,
                doc_name=resolved_name,
                file_hash=file_hash,
                doc_category=doc_category,
                subject_name=subject_name,
                language=language,
                page_count=len(rendered_pages),
                chunk_count=len(chunks),
                created_at=datetime.now(UTC),
            )
            await self._sqlite.save_document(record)
            return IngestResponse(status="ingested", document=record)
        except BaseException:
            # Clean up orphaned artifacts if ingestion fails or is cancelled mid-way.
            stored_pdf_path.unlink(missing_ok=True)
            shutil.rmtree(page_dir, ignore_errors=True)
            raise
