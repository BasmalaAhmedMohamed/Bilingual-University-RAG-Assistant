"""Layout-aware semantic chunker preserving tables, charts, diagrams, and rules."""

import uuid

from campus_mind.schemas import (
    BlockType,
    DocumentCategory,
    DocumentChunk,
    LanguageCode,
    PageExtraction,
)
from campus_mind.utils.arabic import normalize_for_bm25

# Non-prose visual/structured blocks remain atomic so tables/diagrams never split mid-row.
_ATOMIC_BLOCK_TYPES = {
    BlockType.TABLE_MARKDOWN,
    BlockType.CHART_SUMMARY,
    BlockType.DIAGRAM_FLOW,
    BlockType.NUMBERED_RULES,
}


def _split_text_with_overlap(text: str, max_chars: int, overlap: int) -> list[str]:
    """Split long prose cleanly along paragraph or sentence boundaries."""
    if len(text) <= max_chars:
        return [text]

    chunks: list[str] = []
    start = 0
    text_len = len(text)

    while start < text_len:
        end = min(start + max_chars, text_len)
        if end < text_len:
            # Prefer breaking on newline, then period/Arabic question mark/space.
            window = text[start:end]
            for sep in ("\n\n", "\n", ". ", "؟ ", "، ", " "):
                pos = window.rfind(sep)
                if pos > max_chars // 3:
                    end = start + pos + len(sep)
                    break

        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= text_len:
            break
        start = max(end - overlap, start + 1)

    return chunks


def _deterministic_chunk_uuid(doc_id: str, page_number: int, chunk_index: int) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{doc_id}:p{page_number}:c{chunk_index}"))


def chunk_page_extractions(
    extractions: list[PageExtraction],
    doc_id: str,
    doc_name: str,
    doc_category: DocumentCategory,
    subject_name: str,
    doc_language: LanguageCode,
    page_image_paths: dict[int, str],
    max_prose_chars: int = 1200,
    prose_overlap: int = 180,
) -> list[DocumentChunk]:
    """Convert VLM PageExtraction objects into Qdrant-ready DocumentChunk items."""
    chunks: list[DocumentChunk] = []

    for page in extractions:
        page_img = page_image_paths.get(page.page_number, "")
        chunk_index = 0
        fallback_heading = page.section_headings[0] if page.section_headings else None

        for block in page.blocks:
            heading = block.heading or fallback_heading
            header_prefix = f"[{heading}]\n" if heading else ""

            if block.block_type in _ATOMIC_BLOCK_TYPES:
                text_pieces = [f"{header_prefix}{block.content}".strip()]
            else:
                raw_pieces = _split_text_with_overlap(
                    block.content, max_chars=max_prose_chars, overlap=prose_overlap
                )
                text_pieces = [f"{header_prefix}{piece}".strip() for piece in raw_pieces]

            kw_str = " ".join(block.bilingual_keywords)
            for piece in text_pieces:
                sparse_source = f"{piece}\n{subject_name}\n{kw_str}".strip()
                chunks.append(
                    DocumentChunk(
                        chunk_id=_deterministic_chunk_uuid(doc_id, page.page_number, chunk_index),
                        doc_id=doc_id,
                        doc_name=doc_name,
                        doc_category=doc_category,
                        subject_name=subject_name,
                        language=page.detected_language or doc_language,
                        page_number=page.page_number,
                        chunk_index=chunk_index,
                        block_type=block.block_type,
                        section_heading=heading,
                        text=piece,
                        sparse_text=normalize_for_bm25(sparse_source),
                        bilingual_keywords=block.bilingual_keywords,
                        page_image_path=page_img,
                    )
                )
                chunk_index += 1

    return chunks
