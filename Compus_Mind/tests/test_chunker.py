"""Tests for layout-aware semantic chunking."""

from campus_mind.ingestion.chunker import chunk_page_extractions
from campus_mind.schemas import (
    BlockType,
    DocumentCategory,
    ExtractedBlock,
    LanguageCode,
    PageExtraction,
)


def test_atomic_blocks_never_split_and_long_prose_splits() -> None:
    large_table = "| Emp | In | Out |\n|---|---|---|\n" + "\n".join(
        f"| موظف {i} | 9:00 AM | 4:00 PM |" for i in range(1, 60)
    )
    long_prose = ("Machine learning enables computers to learn from data. " * 35).strip()

    extraction = PageExtraction(
        page_number=4,
        detected_language=LanguageCode.BILINGUAL,
        section_headings=["جدول حساب ساعات العمل"],
        blocks=[
            ExtractedBlock(
                block_type=BlockType.TABLE_MARKDOWN,
                heading="Attendance Table",
                content=large_table,
                bilingual_keywords=["attendance", "الحضور", "ساعات العمل"],
            ),
            ExtractedBlock(
                block_type=BlockType.PROSE,
                heading="Overview",
                content=long_prose,
                bilingual_keywords=["machine learning", "التعلم الآلي"],
            ),
        ],
    )

    chunks = chunk_page_extractions(
        extractions=[extraction],
        doc_id="doc-123",
        doc_name="Rules.pdf",
        doc_category=DocumentCategory.UNIVERSITY_RULES,
        subject_name="University Rules",
        doc_language=LanguageCode.BILINGUAL,
        page_image_paths={4: "data/page_images/doc-123/page_4.png"},
        max_prose_chars=400,
        prose_overlap=60,
    )

    table_chunks = [c for c in chunks if c.block_type == BlockType.TABLE_MARKDOWN]
    prose_chunks = [c for c in chunks if c.block_type == BlockType.PROSE]

    assert len(table_chunks) == 1
    assert "موظف 59" in table_chunks[0].text
    assert table_chunks[0].page_number == 4
    assert "attendance" in table_chunks[0].sparse_text

    assert len(prose_chunks) > 1
    assert all(c.doc_category == DocumentCategory.UNIVERSITY_RULES for c in prose_chunks)
