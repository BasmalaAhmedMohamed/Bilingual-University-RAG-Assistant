"""Dependency wiring container shared by FastAPI, CLI scripts, and evaluation."""

from dataclasses import dataclass

from openai import AsyncOpenAI
from qdrant_client import AsyncQdrantClient

from campus_mind.audio.stt import SpeechToTextService
from campus_mind.config import Settings, get_settings
from campus_mind.ingestion.pipeline import IngestionPipeline
from campus_mind.ingestion.vlm_extractor import VLMPageExtractor
from campus_mind.memory.sqlite_store import SQLiteStore
from campus_mind.rag.generator import RAGGenerator
from campus_mind.rag.pipeline import CampusMindPipeline
from campus_mind.rag.rewriter import BilingualQueryRewriter
from campus_mind.rag.router import QueryRouter
from campus_mind.retrieval.qdrant_store import (
    OpenAIDenseEmbedder,
    QdrantHybridStore,
    build_qdrant_client,
)


@dataclass
class AppContainer:
    """Runtime service container for Campus Mind."""

    settings: Settings
    sqlite_store: SQLiteStore
    qdrant_client: AsyncQdrantClient
    qdrant_store: QdrantHybridStore
    ingestion_pipeline: IngestionPipeline
    rag_pipeline: CampusMindPipeline
    stt_service: SpeechToTextService

    async def startup(self) -> None:
        await self.sqlite_store.init_db()
        await self.qdrant_store.ensure_collection()

    async def shutdown(self) -> None:
        await self.qdrant_client.close()


def build_container(settings: Settings | None = None) -> AppContainer:
    """Build default production/dev container from Settings."""
    cfg = settings or get_settings()
    cfg.ensure_directories()

    openai_client = AsyncOpenAI(
        api_key=cfg.openai_api_key,
        timeout=cfg.openai_timeout_seconds,
        max_retries=3,
    )
    sqlite_store = SQLiteStore(cfg.sqlite_db_path)
    qdrant_client = build_qdrant_client(cfg)
    dense_embedder = OpenAIDenseEmbedder(
        client=openai_client,
        model=cfg.openai_embedding_model,
        dimensions=cfg.openai_embedding_dims,
    )
    qdrant_store = QdrantHybridStore(
        client=qdrant_client,
        collection_name=cfg.qdrant_collection,
        dense_embedder=dense_embedder,
        dense_dims=cfg.openai_embedding_dims,
        sparse_model_name=cfg.sparse_model_name,
        create_payload_indexes=(cfg.qdrant_mode == "server"),
    )

    vlm_extractor = VLMPageExtractor(
        client=openai_client,
        model=cfg.openai_vlm_model,
        max_concurrency=cfg.vlm_max_concurrency,
    )
    ingestion_pipeline = IngestionPipeline(
        settings=cfg,
        extractor=vlm_extractor,
        qdrant_store=qdrant_store,
        sqlite_store=sqlite_store,
    )

    router = QueryRouter(client=openai_client, model=cfg.openai_fast_model)
    rewriter = BilingualQueryRewriter(client=openai_client, model=cfg.openai_fast_model)
    generator = RAGGenerator(
        client=openai_client,
        llm_model=cfg.openai_llm_model,
        fast_model=cfg.openai_fast_model,
    )
    rag_pipeline = CampusMindPipeline(
        settings=cfg,
        sqlite_store=sqlite_store,
        qdrant_store=qdrant_store,
        router=router,
        rewriter=rewriter,
        generator=generator,
    )

    stt_service = SpeechToTextService(
        client=openai_client,
        primary_model=cfg.openai_stt_model,
        fallback_model=cfg.openai_stt_fallback_model,
    )

    return AppContainer(
        settings=cfg,
        sqlite_store=sqlite_store,
        qdrant_client=qdrant_client,
        qdrant_store=qdrant_store,
        ingestion_pipeline=ingestion_pipeline,
        rag_pipeline=rag_pipeline,
        stt_service=stt_service,
    )
