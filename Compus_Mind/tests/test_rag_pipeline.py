"""Integration tests for CampusMindPipeline (routing, rewriting, grounding, and SQLite memory)."""

from pathlib import Path

import pytest
from qdrant_client import AsyncQdrantClient

from campus_mind.config import Settings
from campus_mind.memory.sqlite_store import SQLiteStore
from campus_mind.rag.pipeline import CampusMindPipeline
from campus_mind.retrieval.qdrant_store import QdrantHybridStore
from campus_mind.schemas import (
    BlockType,
    ChatMessageRecord,
    ChatRequest,
    DocumentCategory,
    DocumentChunk,
    LanguageCode,
    PageCitation,
    QueryRoute,
    RAGAnswer,
    RetrievedChunk,
    RewrittenQueries,
    RouterDecision,
)
from campus_mind.utils.arabic import normalize_for_bm25
from tests.test_qdrant_store import DeterministicTestEmbedder


class FakeRouter:
    async def route(
        self,
        question: str,
        recent_history: list[ChatMessageRecord],
        running_summary: str,
        available_subjects: list[str],
    ) -> RouterDecision:
        if "مرحبا" in question or "hello" in question.lower():
            return RouterDecision(
                route=QueryRoute.GENERAL_QUERY,
                detected_language="ar" if "مرحبا" in question else "en",
                inferred_subject=None,
                reasoning="Greeting",
            )
        if "rule" in question.lower() or "موظف" in question:
            return RouterDecision(
                route=QueryRoute.UNIVERSITY_RULES,
                detected_language="ar" if "موظف" in question else "en",
                inferred_subject=None,
                reasoning="University rules/schedule question",
            )
        return RouterDecision(
            route=QueryRoute.SUBJECT_MATERIAL,
            detected_language="ar" if "التعلم" in question or "الثاني" in question else "en",
            inferred_subject="Machine Learning" if "Machine Learning" in available_subjects else None,
            reasoning="Course material question",
        )


class FakeRewriter:
    async def rewrite(
        self,
        question: str,
        recent_history: list[ChatMessageRecord],
        running_summary: str,
    ) -> RewrittenQueries:
        standalone = question
        if "الثاني" in question and recent_history:
            standalone = "ما هو النوع الثاني من التعلم الآلي (Unsupervised learning)؟"
        return RewrittenQueries(
            standalone_query=standalone,
            arabic_query="أنواع التعلم الآلي الخاضع للإشراف وغير الخاضع للإشراف",
            english_query="Types of machine learning supervised unsupervised classification",
            lexical_keywords=["supervised", "unsupervised", "التعلم الآلي", "موظف 3"],
        )


class FakeGenerator:
    def __init__(self) -> None:
        self.summary_calls = 0

    async def generate_direct_answer(
        self,
        question: str,
        target_language: str,
        recent_history: list[ChatMessageRecord],
        running_summary: str,
    ) -> str:
        return "أهلاً بك في مساعد الجامعة!" if target_language == "ar" else "Hello from Campus Mind!"

    async def generate_grounded_answer(
        self,
        standalone_query: str,
        target_language: str,
        chunks: list[RetrievedChunk],
        recent_history: list[ChatMessageRecord],
        running_summary: str,
        min_score: float = 0.01,
    ) -> tuple[RAGAnswer, list[PageCitation]]:
        if not chunks or "tuition" in standalone_query.lower():
            msg = "Not found in indexed documents."
            return RAGAnswer(answer=msg, grounded=False, used_citation_indices=[], not_found_message=msg), []

        top = chunks[0]
        cit = PageCitation(
            doc_id=top.doc_id,
            doc_name=top.doc_name,
            doc_category=top.doc_category,
            subject_name=top.subject_name,
            page_number=top.page_number,
            block_type=top.block_type,
            section_heading=top.section_heading,
            excerpt=top.text[:100],
            score=top.score,
            page_image_url=f"/api/v1/documents/{top.doc_id}/pages/{top.page_number}",
        )
        ans = f"Grounded answer ({target_language}): {top.text[:80]} [1]"
        return RAGAnswer(answer=ans, grounded=True, used_citation_indices=[1]), [cit]

    async def summarize_history(
        self, existing_summary: str, messages: list[ChatMessageRecord]
    ) -> str:
        self.summary_calls += 1
        return f"Discussed {len(messages)} messages about Machine Learning."


@pytest.mark.asyncio
async def test_pipeline_routes_memory_and_fallback(tmp_path: Path) -> None:
    settings = Settings(
        data_dir=tmp_path,
        sqlite_db_path=tmp_path / "test.db",
        qdrant_mode="memory",
        memory_summary_interval=2,  # Trigger summary after 4 messages (2 turns)
    )
    sqlite_store = SQLiteStore(settings.sqlite_db_path)
    await sqlite_store.init_db()

    qdrant_client = AsyncQdrantClient(location=":memory:")
    qdrant_store = QdrantHybridStore(
        client=qdrant_client,
        collection_name="test_rag",
        dense_embedder=DeterministicTestEmbedder(dims=32),
        dense_dims=32,
    )
    await qdrant_store.upsert_chunks(
        [
            DocumentChunk(
                chunk_id="aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa",
                doc_id="doc-ml",
                doc_name="ML_English.pdf",
                doc_category=DocumentCategory.SUBJECT_MATERIAL,
                subject_name="Machine Learning",
                language=LanguageCode.EN,
                page_number=1,
                chunk_index=0,
                block_type=BlockType.DIAGRAM_FLOW,
                section_heading="Types of Machine Learning",
                text="Supervised learning and Unsupervised learning are the two main branches.",
                sparse_text=normalize_for_bm25("Supervised learning Unsupervised التعلم الآلي"),
                bilingual_keywords=["supervised", "unsupervised"],
                page_image_path="page_1.png",
            )
        ]
    )

    fake_gen = FakeGenerator()
    pipeline = CampusMindPipeline(
        settings=settings,
        sqlite_store=sqlite_store,
        qdrant_store=qdrant_store,
        router=FakeRouter(),  # type: ignore[arg-type]
        rewriter=FakeRewriter(),  # type: ignore[arg-type]
        generator=fake_gen,  # type: ignore[arg-type]
    )

    # 1. General query -> no retrieval, no citations
    res1 = await pipeline.answer_question(ChatRequest(question="مرحبا"))
    assert res1.route == QueryRoute.GENERAL_QUERY
    assert res1.answer_language == "ar"
    assert res1.citations == []

    # 2. Subject material bilingual follow-up in same session -> triggers summary at 4th message
    res2 = await pipeline.answer_question(
        ChatRequest(session_id=res1.session_id, question="ما هو النوع الثاني في التعلم الآلي؟")
    )
    assert res2.route == QueryRoute.SUBJECT_MATERIAL
    assert res2.grounded is True
    assert len(res2.citations) == 1
    assert res2.citations[0].doc_name == "ML_English.pdf"
    assert res2.citations[0].page_number == 1
    assert "Unsupervised" in (res2.standalone_query or "")
    assert fake_gen.summary_calls == 1

    # 3. Unanswerable question -> grounded=False fallback
    res3 = await pipeline.answer_question(
        ChatRequest(session_id=res1.session_id, question="What are the university rules for tuition?")
    )
    assert res3.route == QueryRoute.UNIVERSITY_RULES
    assert res3.grounded is False
    assert res3.citations == []

    session = await sqlite_store.get_session(res1.session_id)
    assert session is not None
    assert "Machine Learning" in session.running_summary
    await qdrant_client.close()
