"""End-to-end RAG query orchestration combining memory, routing, rewriting, Qdrant, and citations."""

from typing import Literal

from campus_mind.config import Settings
from campus_mind.memory.sqlite_store import SQLiteStore
from campus_mind.rag.generator import RAGGenerator
from campus_mind.rag.rewriter import BilingualQueryRewriter
from campus_mind.rag.router import QueryRouter
from campus_mind.retrieval.qdrant_store import QdrantHybridStore
from campus_mind.schemas import (
    ChatRequest,
    ChatResponse,
    DocumentCategory,
    MetadataFilterRequest,
    QueryRoute,
)


class CampusMindPipeline:
    """Orchestrates conversational memory, query routing, bilingual retrieval, and grounded answers."""

    def __init__(
        self,
        settings: Settings,
        sqlite_store: SQLiteStore,
        qdrant_store: QdrantHybridStore,
        router: QueryRouter,
        rewriter: BilingualQueryRewriter,
        generator: RAGGenerator,
    ) -> None:
        self._settings = settings
        self._sqlite = sqlite_store
        self._qdrant = qdrant_store
        self._router = router
        self._rewriter = rewriter
        self._generator = generator

    @staticmethod
    def _merge_filters(
        explicit: MetadataFilterRequest,
        route: QueryRoute,
        inferred_subject: str | None,
    ) -> MetadataFilterRequest:
        doc_category = explicit.doc_category
        if doc_category is None:
            if route == QueryRoute.SUBJECT_MATERIAL:
                doc_category = DocumentCategory.SUBJECT_MATERIAL
            elif route == QueryRoute.UNIVERSITY_RULES:
                doc_category = DocumentCategory.UNIVERSITY_RULES

        subject_name = explicit.subject_name
        if not subject_name and route == QueryRoute.SUBJECT_MATERIAL and inferred_subject:
            subject_name = inferred_subject

        return MetadataFilterRequest(
            doc_category=doc_category,
            subject_name=subject_name,
            language=explicit.language,
            doc_id=explicit.doc_id,
        )

    async def answer_question(self, request: ChatRequest) -> ChatResponse:
        """Process a student's question end-to-end and persist the conversation turn."""
        session = await self._sqlite.ensure_session(
            session_id=request.session_id,
            first_question=request.question,
        )
        recent_messages = await self._sqlite.get_messages(
            session_id=session.session_id,
            limit=self._settings.memory_window_turns * 2,
        )
        available_subjects = await self._sqlite.list_subjects()

        decision = await self._router.route(
            question=request.question,
            recent_history=recent_messages,
            running_summary=session.running_summary,
            available_subjects=available_subjects,
        )

        # Honor explicit user category filter if provided in the UI/API.
        effective_route = decision.route
        if request.filters.doc_category == DocumentCategory.SUBJECT_MATERIAL:
            effective_route = QueryRoute.SUBJECT_MATERIAL
        elif request.filters.doc_category == DocumentCategory.UNIVERSITY_RULES:
            effective_route = QueryRoute.UNIVERSITY_RULES

        target_language: Literal["ar", "en"] = (
            decision.detected_language
            if request.answer_language_override == "auto"
            else request.answer_language_override
        )

        rewritten = None
        standalone_query: str | None = None

        if effective_route == QueryRoute.GENERAL_QUERY:
            answer_text = await self._generator.generate_direct_answer(
                question=request.question,
                target_language=target_language,
                recent_history=recent_messages,
                running_summary=session.running_summary,
            )
            grounded = True
            citations = []
        else:
            rewritten = await self._rewriter.rewrite(
                question=request.question,
                recent_history=recent_messages,
                running_summary=session.running_summary,
            )
            standalone_query = rewritten.standalone_query

            merged_filters = self._merge_filters(
                explicit=request.filters,
                route=effective_route,
                inferred_subject=decision.inferred_subject,
            )

            dense_queries = [
                rewritten.standalone_query,
                rewritten.arabic_query,
                rewritten.english_query,
            ]
            sparse_query = " ".join(
                [
                    rewritten.arabic_query,
                    rewritten.english_query,
                    *rewritten.lexical_keywords,
                ]
            ).strip()

            chunks = await self._qdrant.hybrid_search(
                dense_queries=dense_queries,
                sparse_query=sparse_query,
                filters=merged_filters,
                top_k=self._settings.retrieval_top_k,
            )

            # Broaden once without inferred subject filter if strict subject filter returned nothing.
            if not chunks and merged_filters.subject_name and not request.filters.subject_name:
                broadened = MetadataFilterRequest(
                    doc_category=merged_filters.doc_category,
                    subject_name=None,
                    language=merged_filters.language,
                    doc_id=merged_filters.doc_id,
                )
                chunks = await self._qdrant.hybrid_search(
                    dense_queries=dense_queries,
                    sparse_query=sparse_query,
                    filters=broadened,
                    top_k=self._settings.retrieval_top_k,
                )

            rag_answer, citations = await self._generator.generate_grounded_answer(
                standalone_query=rewritten.standalone_query,
                target_language=target_language,
                chunks=chunks,
                recent_history=recent_messages,
                running_summary=session.running_summary,
                min_score=self._settings.retrieval_min_score,
            )

            # If the router inferred a category (not user-locked) and found no grounded
            # evidence there, broaden once across all document categories before giving up.
            if not rag_answer.grounded and request.filters.doc_category is None:
                unfiltered_category = MetadataFilterRequest(
                    doc_category=None,
                    subject_name=request.filters.subject_name,
                    language=request.filters.language,
                    doc_id=request.filters.doc_id,
                )
                broad_chunks = await self._qdrant.hybrid_search(
                    dense_queries=dense_queries,
                    sparse_query=sparse_query,
                    filters=unfiltered_category,
                    top_k=self._settings.retrieval_top_k,
                )
                if broad_chunks:
                    broad_answer, broad_citations = await self._generator.generate_grounded_answer(
                        standalone_query=rewritten.standalone_query,
                        target_language=target_language,
                        chunks=broad_chunks,
                        recent_history=recent_messages,
                        running_summary=session.running_summary,
                        min_score=self._settings.retrieval_min_score,
                    )
                    if broad_answer.grounded and broad_citations:
                        rag_answer = broad_answer
                        citations = broad_citations
                        top_cat = broad_citations[0].doc_category
                        effective_route = (
                            QueryRoute.UNIVERSITY_RULES
                            if top_cat == DocumentCategory.UNIVERSITY_RULES
                            else QueryRoute.SUBJECT_MATERIAL
                        )

            answer_text = rag_answer.answer
            grounded = rag_answer.grounded

        # Persist user & assistant messages.
        await self._sqlite.append_message(
            session_id=session.session_id,
            role="user",
            content=request.question,
            route=effective_route,
            input_mode=request.input_mode,
        )
        await self._sqlite.append_message(
            session_id=session.session_id,
            role="assistant",
            content=answer_text,
            route=effective_route,
            citations=citations,
            input_mode="text",
        )

        # Periodically update rolling summary in SQLite for long conversations.
        total_msgs = await self._sqlite.count_messages(session.session_id)
        if total_msgs >= self._settings.memory_summary_interval * 2 and (
            total_msgs % (self._settings.memory_summary_interval * 2) == 0
        ):
            latest_msgs = await self._sqlite.get_messages(
                session_id=session.session_id,
                limit=self._settings.memory_summary_interval * 2,
            )
            new_summary = await self._generator.summarize_history(
                existing_summary=session.running_summary,
                messages=latest_msgs,
            )
            await self._sqlite.update_session_summary(session.session_id, new_summary)

        return ChatResponse(
            session_id=session.session_id,
            route=effective_route,
            detected_language=decision.detected_language,
            answer_language=target_language,
            standalone_query=standalone_query,
            answer=answer_text,
            grounded=grounded,
            citations=citations,
            rewritten_queries=rewritten,
        )
