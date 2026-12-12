"""Tests for Qdrant hybrid search (dense + real BM25 RRF) and metadata filtering."""

import hashlib

import pytest
from qdrant_client import AsyncQdrantClient

from campus_mind.retrieval.qdrant_store import QdrantHybridStore
from campus_mind.schemas import (
    BlockType,
    DocumentCategory,
    DocumentChunk,
    LanguageCode,
    MetadataFilterRequest,
)
from campus_mind.utils.arabic import normalize_for_bm25


class DeterministicTestEmbedder:
    """Simple bag-of-trigrams deterministic dense embedder for offline Qdrant tests."""

    def __init__(self, dims: int = 32) -> None:
        self._dims = dims

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            vec = [0.0] * self._dims
            clean = text.lower()
            for idx in range(max(len(clean) - 2, 1)):
                gram = clean[idx : idx + 3].encode("utf-8")
                bucket = int(hashlib.md5(gram).hexdigest(), 16) % self._dims
                vec[bucket] += 1.0
            norm = sum(v * v for v in vec) ** 0.5 or 1.0
            vectors.append([v / norm for v in vec])
        return vectors


@pytest.mark.asyncio
async def test_qdrant_hybrid_search_and_metadata_filters() -> None:
    client = AsyncQdrantClient(location=":memory:")
    store = QdrantHybridStore(
        client=client,
        collection_name="test_campus_mind",
        dense_embedder=DeterministicTestEmbedder(dims=32),
        dense_dims=32,
    )

    chunks = [
        DocumentChunk(
            chunk_id="11111111-1111-1111-1111-111111111111",
            doc_id="doc-ml",
            doc_name="ML_English.pdf",
            doc_category=DocumentCategory.SUBJECT_MATERIAL,
            subject_name="Machine Learning",
            language=LanguageCode.EN,
            page_number=1,
            chunk_index=0,
            block_type=BlockType.DIAGRAM_FLOW,
            section_heading="Types of Machine Learning",
            text="Supervised learning divides into Classification and Regression. Unsupervised divides into Clustering.",
            sparse_text=normalize_for_bm25(
                "Supervised learning Classification Regression Unsupervised Clustering التعلم الآلي التصنيف"
            ),
            bilingual_keywords=["supervised learning", "التعلم الآلي"],
            page_image_path="data/page_images/doc-ml/page_1.png",
        ),
        DocumentChunk(
            chunk_id="22222222-2222-2222-2222-222222222222",
            doc_id="doc-rules",
            doc_name="Rules.pdf",
            doc_category=DocumentCategory.UNIVERSITY_RULES,
            subject_name="University Rules",
            language=LanguageCode.BILINGUAL,
            page_number=4,
            chunk_index=0,
            block_type=BlockType.TABLE_MARKDOWN,
            section_heading="جدول حساب ساعات العمل",
            text="| الموظف | الحضور | الانصراف | ساعات العمل |\n| موظف 3 | 9:00 AM | 4:20 PM | 7:20 |",
            sparse_text=normalize_for_bm25(
                "موظف 3 الحضور 9:00 AM الانصراف 4:20 PM ساعات العمل 7:20 employee 3 attendance"
            ),
            bilingual_keywords=["attendance", "ساعات العمل", "موظف 3"],
            page_image_path="data/page_images/doc-rules/page_4.png",
        ),
    ]

    await store.upsert_chunks(chunks)

    # Filter by university_rules + Arabic language should still include bilingual Rules.pdf.
    results = await store.hybrid_search(
        dense_queries=["employee 3 attendance hours", "ساعات العمل موظف 3"],
        sparse_query="موظف 3 ساعات العمل employee 3",
        filters=MetadataFilterRequest(
            doc_category=DocumentCategory.UNIVERSITY_RULES,
            language=LanguageCode.AR,
        ),
        top_k=5,
    )
    assert len(results) == 1
    assert results[0].doc_name == "Rules.pdf"
    assert results[0].page_number == 4

    # Filter by subject_material should only return ML_English.pdf.
    ml_results = await store.hybrid_search(
        dense_queries=["Classification and Regression"],
        sparse_query="Classification Regression",
        filters=MetadataFilterRequest(doc_category=DocumentCategory.SUBJECT_MATERIAL),
        top_k=5,
    )
    assert len(ml_results) == 1
    assert ml_results[0].doc_name == "ML_English.pdf"

    await store.delete_document("doc-ml")
    after_delete = await store.hybrid_search(
        dense_queries=["Classification"],
        sparse_query="Classification",
        filters=MetadataFilterRequest(doc_category=DocumentCategory.SUBJECT_MATERIAL),
        top_k=5,
    )
    assert after_delete == []
    await client.close()
