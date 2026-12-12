"""Grounded bilingual RAG answer generation, direct chat, and memory summarization."""

from typing import Literal

from openai import AsyncOpenAI

from campus_mind.rag.router import format_recent_history
from campus_mind.schemas import (
    ChatMessageRecord,
    DirectAnswer,
    PageCitation,
    RAGAnswer,
    RetrievedChunk,
)

NOT_FOUND_MESSAGES = {
    "ar": "لم أجد معلومات كافية في المستندات الجامعية المفهرسة للإجابة عن هذا السؤال بدقة.",
    "en": "I could not find sufficient evidence in the indexed university documents to answer this question accurately.",
}

RAG_SYSTEM_PROMPT = """You are Campus Mind, a precise, helpful bilingual university assistant.
Answer the student's question STRICTLY using the numbered context chunks provided below.

Rules:
1. Grounding:
   - Only state facts, numbers, rules, table rows, chart values, and diagram steps directly supported by the provided context chunks.
   - If the chunks do not contain enough evidence to answer the question, set `grounded=false`, `used_citation_indices=[]`, and provide a polite `not_found_message` in the target language.
2. Target Answer Language:
   - Write the entire `answer` in the requested `target_language` (`ar` for Arabic, `en` for English).
   - If translating from a source document in the other language, keep exact technical terms, diagram labels, formulas, times, or identifiers accurate by including key original terms in parentheses (e.g., `مقبول (Accepted)`).
3. Citations:
   - Cite supporting chunks inline as `[1]`, `[2]`, etc., and list every 1-based chunk index you relied on in `used_citation_indices`.
   - Do not fabricate citation numbers outside the provided list.
"""

DIRECT_SYSTEM_PROMPT = """You are Campus Mind, a friendly bilingual (Arabic & English) university assistant.
Respond concisely in the requested `target_language` (`ar` for Arabic, `en` for English).
Briefly explain that you can answer questions about course materials and university rules via text or voice using the indexed PDFs.
"""

SUMMARY_SYSTEM_PROMPT = """Summarize the conversation between a university student and Campus Mind into a concise factual memory note (under 150 words) capturing topics, courses, rules discussed, and key answers so future follow-up questions can be resolved accurately. Preserve key Arabic and English terms."""


def _make_excerpt(text: str, max_len: int = 240) -> str:
    clean = " ".join(text.split())
    return clean if len(clean) <= max_len else clean[: max_len - 3].rstrip() + "..."


class RAGGenerator:
    """Generates strictly grounded bilingual answers, direct replies, and memory summaries."""

    def __init__(self, client: AsyncOpenAI, llm_model: str, fast_model: str) -> None:
        self._client = client
        self._llm_model = llm_model
        self._fast_model = fast_model

    async def generate_direct_answer(
        self,
        question: str,
        target_language: Literal["ar", "en"],
        recent_history: list[ChatMessageRecord],
        running_summary: str,
    ) -> str:
        history_block = format_recent_history(recent_history, running_summary)
        user_prompt = (
            f"target_language: {target_language}\n\n"
            f"{history_block}\n\n"
            f"Student message: {question}"
        )
        completion = await self._client.beta.chat.completions.parse(
            model=self._fast_model,
            temperature=0.3,
            messages=[
                {"role": "system", "content": DIRECT_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            response_format=DirectAnswer,
        )
        parsed = completion.choices[0].message.parsed
        if parsed is None:
            return (
                "أهلاً بك! يمكنني مساعدتك في أسئلة المواد الدراسية وقواعد الجامعة."
                if target_language == "ar"
                else "Hello! I can help answer questions about your course materials and university rules."
            )
        return parsed.answer

    async def generate_grounded_answer(
        self,
        standalone_query: str,
        target_language: Literal["ar", "en"],
        chunks: list[RetrievedChunk],
        recent_history: list[ChatMessageRecord],
        running_summary: str,
        min_score: float = 0.01,
    ) -> tuple[RAGAnswer, list[PageCitation]]:
        usable_chunks = [c for c in chunks if c.score >= min_score]
        if not usable_chunks:
            fallback = NOT_FOUND_MESSAGES[target_language]
            return (
                RAGAnswer(
                    answer=fallback,
                    grounded=False,
                    used_citation_indices=[],
                    not_found_message=fallback,
                ),
                [],
            )

        context_lines: list[str] = []
        for idx, chunk in enumerate(usable_chunks, start=1):
            context_lines.append(
                f"[{idx}] Document: {chunk.doc_name} | Category: {chunk.doc_category.value} | "
                f"Subject: {chunk.subject_name} | Page: {chunk.page_number} | "
                f"Block: {chunk.block_type.value}\n{chunk.text}"
            )
        context_block = "\n\n---\n\n".join(context_lines)
        history_block = format_recent_history(recent_history, running_summary)

        user_prompt = (
            f"target_language: {target_language}\n\n"
            f"{history_block}\n\n"
            f"Standalone question: {standalone_query}\n\n"
            f"Retrieved Context Chunks:\n{context_block}"
        )

        completion = await self._client.beta.chat.completions.parse(
            model=self._llm_model,
            temperature=0.1,
            messages=[
                {"role": "system", "content": RAG_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            response_format=RAGAnswer,
        )
        parsed = completion.choices[0].message.parsed
        if parsed is None:
            fallback = NOT_FOUND_MESSAGES[target_language]
            return (
                RAGAnswer(
                    answer=fallback,
                    grounded=False,
                    used_citation_indices=[],
                    not_found_message=fallback,
                ),
                [],
            )

        if not parsed.grounded:
            msg = parsed.not_found_message or NOT_FOUND_MESSAGES[target_language]
            return (
                RAGAnswer(
                    answer=msg,
                    grounded=False,
                    used_citation_indices=[],
                    not_found_message=msg,
                ),
                [],
            )

        citations: list[PageCitation] = []
        seen_pages: set[tuple[str, int]] = set()
        for idx in parsed.used_citation_indices:
            if 1 <= idx <= len(usable_chunks):
                chunk = usable_chunks[idx - 1]
                key = (chunk.doc_id, chunk.page_number)
                if key in seen_pages:
                    continue
                seen_pages.add(key)
                citations.append(
                    PageCitation(
                        doc_id=chunk.doc_id,
                        doc_name=chunk.doc_name,
                        doc_category=chunk.doc_category,
                        subject_name=chunk.subject_name,
                        page_number=chunk.page_number,
                        block_type=chunk.block_type,
                        section_heading=chunk.section_heading,
                        excerpt=_make_excerpt(chunk.text),
                        score=round(chunk.score, 4),
                        page_image_url=f"/api/v1/documents/{chunk.doc_id}/pages/{chunk.page_number}",
                    )
                )

        # Fallback: if model marked grounded=True but omitted indices, attach top chunk's page citation.
        if not citations and usable_chunks:
            top = usable_chunks[0]
            citations.append(
                PageCitation(
                    doc_id=top.doc_id,
                    doc_name=top.doc_name,
                    doc_category=top.doc_category,
                    subject_name=top.subject_name,
                    page_number=top.page_number,
                    block_type=top.block_type,
                    section_heading=top.section_heading,
                    excerpt=_make_excerpt(top.text),
                    score=round(top.score, 4),
                    page_image_url=f"/api/v1/documents/{top.doc_id}/pages/{top.page_number}",
                )
            )

        return parsed, citations

    async def summarize_history(
        self,
        existing_summary: str,
        messages: list[ChatMessageRecord],
    ) -> str:
        """Update rolling conversation memory summary."""
        if not messages:
            return existing_summary
        history_block = format_recent_history(messages, existing_summary)
        completion = await self._client.chat.completions.create(
            model=self._fast_model,
            temperature=0.0,
            messages=[
                {"role": "system", "content": SUMMARY_SYSTEM_PROMPT},
                {"role": "user", "content": history_block},
            ],
        )
        return (completion.choices[0].message.content or existing_summary).strip()
