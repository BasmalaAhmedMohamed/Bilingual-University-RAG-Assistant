"""Central Pydantic schemas for Campus Mind structured outputs, ingestion, retrieval, and API."""

from datetime import datetime
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field


class DocumentCategory(StrEnum):
    SUBJECT_MATERIAL = "subject_material"
    UNIVERSITY_RULES = "university_rules"


class LanguageCode(StrEnum):
    AR = "ar"
    EN = "en"
    BILINGUAL = "bilingual"


class BlockType(StrEnum):
    PROSE = "prose"
    NUMBERED_RULES = "numbered_rules"
    TABLE_MARKDOWN = "table_markdown"
    CHART_SUMMARY = "chart_summary"
    DIAGRAM_FLOW = "diagram_flow"


# ---------------------------------------------------------------------------
# VLM Page Extraction Schemas (OpenAI Structured Outputs)
# ---------------------------------------------------------------------------


class ExtractedBlock(BaseModel):
    """A single semantic layout block extracted from a PDF page image."""

    block_type: BlockType = Field(description="Semantic layout category of this block.")
    heading: str | None = Field(
        default=None,
        description="Nearest section or figure/table heading, if present.",
    )
    content: str = Field(
        description=(
            "Faithful extracted content in clean canonical UTF-8 Arabic/English. "
            "Use Markdown tables for tabular data, numbered lists for rules, and "
            "explicit structured descriptions for charts and diagrams."
        )
    )
    bilingual_keywords: list[str] = Field(
        default_factory=list,
        description="5 to 10 concise Arabic and English search keywords describing this block.",
    )


class PageExtraction(BaseModel):
    """Complete layout-aware extraction for a single rendered PDF page."""

    page_number: int = Field(description="1-based page number.")
    detected_language: LanguageCode = Field(
        description="Primary language of the page content: ar, en, or bilingual."
    )
    section_headings: list[str] = Field(
        default_factory=list,
        description="All section or document titles visible on this page.",
    )
    blocks: list[ExtractedBlock] = Field(
        default_factory=list,
        description="Ordered semantic layout blocks from top to bottom.",
    )


# ---------------------------------------------------------------------------
# Ingestion & Chunk Schemas
# ---------------------------------------------------------------------------


class DocumentChunk(BaseModel):
    """Atomic or split chunk ready for Qdrant dense+sparse indexing."""

    chunk_id: str
    doc_id: str
    doc_name: str
    doc_category: DocumentCategory
    subject_name: str
    language: LanguageCode
    page_number: int
    chunk_index: int
    block_type: BlockType
    section_heading: str | None = None
    text: str
    sparse_text: str
    bilingual_keywords: list[str] = Field(default_factory=list)
    page_image_path: str


class DocumentRecord(BaseModel):
    """Metadata record stored in SQLite for each ingested PDF."""

    doc_id: str
    doc_name: str
    file_hash: str
    doc_category: DocumentCategory
    subject_name: str
    language: LanguageCode
    page_count: int
    chunk_count: int
    created_at: datetime


# ---------------------------------------------------------------------------
# Query Router, Rewriter & Grounded RAG Schemas (OpenAI Structured Outputs)
# ---------------------------------------------------------------------------


class QueryRoute(StrEnum):
    GENERAL_QUERY = "general_query"
    SUBJECT_MATERIAL = "subject_material"
    UNIVERSITY_RULES = "university_rules"


class RouterDecision(BaseModel):
    """Routing decision for an incoming student query."""

    route: QueryRoute = Field(
        description=(
            "general_query for greetings/off-topic/assistant meta questions; "
            "subject_material for academic course content; "
            "university_rules for policies, rules, schedules, or administrative procedures."
        )
    )
    detected_language: Literal["ar", "en"] = Field(
        description="Language of the user's question ('ar' or 'en')."
    )
    inferred_subject: str | None = Field(
        default=None,
        description="Exact matching subject name from available subjects if clearly referenced, else null.",
    )
    reasoning: str = Field(description="Brief one-sentence justification for the routing decision.")


class RewrittenQueries(BaseModel):
    """Standalone and bilingual search query variants for hybrid retrieval."""

    standalone_query: str = Field(
        description="Self-contained version of the student's question resolving pronouns from history."
    )
    arabic_query: str = Field(
        description="Natural Arabic search query capturing the core question and technical terms."
    )
    english_query: str = Field(
        description="Natural English search query capturing the core question and technical terms."
    )
    lexical_keywords: list[str] = Field(
        default_factory=list,
        description="Important Arabic and English exact terms, acronyms, numbers, or rule names for BM25.",
    )


class RAGAnswer(BaseModel):
    """Strictly grounded answer with index references to retrieved context chunks."""

    answer: str = Field(
        description="Clear, well-structured answer strictly grounded in the provided context chunks."
    )
    grounded: bool = Field(
        description="True if the provided chunks contain sufficient evidence to answer; False otherwise."
    )
    used_citation_indices: list[int] = Field(
        default_factory=list,
        description="1-based indices of the context chunks actually used to support the answer.",
    )
    not_found_message: str | None = Field(
        default=None,
        description="If grounded is False, concise explanation in the target answer language.",
    )


class DirectAnswer(BaseModel):
    """Direct response for general_query route without RAG retrieval."""

    answer: str


# ---------------------------------------------------------------------------
# Retrieval & API Contract Schemas
# ---------------------------------------------------------------------------


class RetrievedChunk(BaseModel):
    """Chunk returned from Qdrant hybrid search."""

    chunk_id: str
    doc_id: str
    doc_name: str
    doc_category: DocumentCategory
    subject_name: str
    language: LanguageCode
    page_number: int
    block_type: BlockType
    section_heading: str | None = None
    text: str
    page_image_path: str
    score: float


class PageCitation(BaseModel):
    """Page-level citation returned to the client and persisted with chat history."""

    doc_id: str
    doc_name: str
    doc_category: DocumentCategory
    subject_name: str
    page_number: int
    block_type: BlockType
    section_heading: str | None = None
    excerpt: str
    score: float
    page_image_url: str


class MetadataFilterRequest(BaseModel):
    """Optional explicit metadata filters set by the user in the UI or API."""

    doc_category: DocumentCategory | None = None
    subject_name: str | None = None
    language: LanguageCode | None = None
    doc_id: str | None = None


class ChatRequest(BaseModel):
    session_id: str | None = None
    question: str = Field(..., min_length=1, max_length=4000)
    input_mode: Literal["text", "voice"] = "text"
    filters: MetadataFilterRequest = Field(default_factory=MetadataFilterRequest)
    answer_language_override: Literal["auto", "ar", "en"] = "auto"


class ChatResponse(BaseModel):
    session_id: str
    route: QueryRoute
    detected_language: Literal["ar", "en"]
    answer_language: Literal["ar", "en"]
    standalone_query: str | None = None
    answer: str
    grounded: bool
    citations: list[PageCitation] = Field(default_factory=list)
    rewritten_queries: RewrittenQueries | None = None


class TranscriptResponse(BaseModel):
    text: str
    detected_language: Literal["ar", "en"]
    model_used: str


class SessionSummary(BaseModel):
    session_id: str
    title: str
    running_summary: str
    created_at: datetime
    updated_at: datetime


class ChatMessageRecord(BaseModel):
    id: int
    session_id: str
    role: Literal["user", "assistant"]
    content: str
    route: QueryRoute | None = None
    citations: list[PageCitation] = Field(default_factory=list)
    input_mode: Literal["text", "voice"] = "text"
    created_at: datetime


class IngestResponse(BaseModel):
    status: Literal["ingested", "already_exists"]
    document: DocumentRecord
