"""Qdrant hybrid search store combining OpenAI dense embeddings and BM25 sparse vectors with RRF."""

from typing import Protocol

from fastembed import SparseTextEmbedding
from openai import AsyncOpenAI
from qdrant_client import AsyncQdrantClient, models

from campus_mind.config import Settings
from campus_mind.schemas import (
    BlockType,
    DocumentCategory,
    DocumentChunk,
    LanguageCode,
    MetadataFilterRequest,
    RetrievedChunk,
)
from campus_mind.utils.arabic import normalize_for_bm25


class DenseEmbedder(Protocol):
    """Protocol for dense embedding providers (enables clean testing without live API calls)."""

    async def embed_texts(self, texts: list[str]) -> list[list[float]]: ...


class OpenAIDenseEmbedder:
    """OpenAI dense embeddings wrapper."""

    def __init__(self, client: AsyncOpenAI, model: str, dimensions: int) -> None:
        self._client = client
        self._model = model
        self._dimensions = dimensions

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        response = await self._client.embeddings.create(
            model=self._model,
            input=texts,
            dimensions=self._dimensions,
        )
        return [item.embedding for item in response.data]


def build_qdrant_client(settings: Settings) -> AsyncQdrantClient:
    """Create AsyncQdrantClient for server, local disk, or in-memory mode."""
    if settings.qdrant_mode == "server":
        return AsyncQdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key or None)
    if settings.qdrant_mode == "memory":
        return AsyncQdrantClient(location=":memory:")
    settings.qdrant_path.mkdir(parents=True, exist_ok=True)
    return AsyncQdrantClient(path=str(settings.qdrant_path))


class QdrantHybridStore:
    """Hybrid dense + BM25 sparse vector store backed by Qdrant."""

    def __init__(
        self,
        client: AsyncQdrantClient,
        collection_name: str,
        dense_embedder: DenseEmbedder,
        dense_dims: int = 3072,
        sparse_model_name: str = "Qdrant/bm25",
        create_payload_indexes: bool = False,
    ) -> None:
        self._client = client
        self._collection = collection_name
        self._dense_embedder = dense_embedder
        self._dense_dims = dense_dims
        self._sparse_model_name = sparse_model_name
        self._create_payload_indexes = create_payload_indexes
        self._sparse_embedder: SparseTextEmbedding | None = None

    def _get_sparse_embedder(self) -> SparseTextEmbedding:
        if self._sparse_embedder is None:
            self._sparse_embedder = SparseTextEmbedding(model_name=self._sparse_model_name)
        return self._sparse_embedder

    async def ensure_collection(self) -> None:
        """Create the Qdrant hybrid collection and payload indexes if missing."""
        exists = await self._client.collection_exists(self._collection)
        if not exists:
            await self._client.create_collection(
                collection_name=self._collection,
                vectors_config={
                    "dense": models.VectorParams(
                        size=self._dense_dims,
                        distance=models.Distance.COSINE,
                    )
                },
                sparse_vectors_config={
                    "bm25": models.SparseVectorParams(modifier=models.Modifier.IDF)
                },
            )
            if self._create_payload_indexes:
                for field_name, schema in (
                    ("doc_category", models.PayloadSchemaType.KEYWORD),
                    ("subject_name", models.PayloadSchemaType.KEYWORD),
                    ("language", models.PayloadSchemaType.KEYWORD),
                    ("doc_id", models.PayloadSchemaType.KEYWORD),
                    ("page_number", models.PayloadSchemaType.INTEGER),
                ):
                    await self._client.create_payload_index(
                        collection_name=self._collection,
                        field_name=field_name,
                        field_schema=schema,
                    )

    async def upsert_chunks(self, chunks: list[DocumentChunk]) -> None:
        """Embed chunks (dense + BM25 sparse) and upsert them into Qdrant."""
        if not chunks:
            return
        await self.ensure_collection()

        dense_vectors = await self._dense_embedder.embed_texts([c.text for c in chunks])
        sparse_embedder = self._get_sparse_embedder()
        sparse_vectors = list(sparse_embedder.embed([c.sparse_text for c in chunks]))

        points: list[models.PointStruct] = []
        for chunk, dense_vec, sparse_vec in zip(chunks, dense_vectors, sparse_vectors, strict=True):
            points.append(
                models.PointStruct(
                    id=chunk.chunk_id,
                    vector={
                        "dense": dense_vec,
                        "bm25": models.SparseVector(
                            indices=sparse_vec.indices.tolist(),
                            values=sparse_vec.values.tolist(),
                        ),
                    },
                    payload={
                        "doc_id": chunk.doc_id,
                        "doc_name": chunk.doc_name,
                        "doc_category": chunk.doc_category.value,
                        "subject_name": chunk.subject_name,
                        "language": chunk.language.value,
                        "page_number": chunk.page_number,
                        "chunk_index": chunk.chunk_index,
                        "block_type": chunk.block_type.value,
                        "section_heading": chunk.section_heading,
                        "text": chunk.text,
                        "bilingual_keywords": chunk.bilingual_keywords,
                        "page_image_path": chunk.page_image_path,
                    },
                )
            )

        await self._client.upsert(collection_name=self._collection, points=points, wait=True)

    @staticmethod
    def build_filter(filters: MetadataFilterRequest | None) -> models.Filter | None:
        """Convert MetadataFilterRequest into a Qdrant Filter."""
        if filters is None:
            return None
        conditions: list[models.Condition] = []
        if filters.doc_category is not None:
            conditions.append(
                models.FieldCondition(
                    key="doc_category",
                    match=models.MatchValue(value=filters.doc_category.value),
                )
            )
        if filters.subject_name:
            conditions.append(
                models.FieldCondition(
                    key="subject_name",
                    match=models.MatchValue(value=filters.subject_name),
                )
            )
        if filters.language is not None:
            if filters.language == LanguageCode.BILINGUAL:
                conditions.append(
                    models.FieldCondition(
                        key="language",
                        match=models.MatchValue(value=LanguageCode.BILINGUAL.value),
                    )
                )
            else:
                conditions.append(
                    models.FieldCondition(
                        key="language",
                        match=models.MatchAny(
                            any=[filters.language.value, LanguageCode.BILINGUAL.value]
                        ),
                    )
                )
        if filters.doc_id:
            conditions.append(
                models.FieldCondition(
                    key="doc_id",
                    match=models.MatchValue(value=filters.doc_id),
                )
            )
        return models.Filter(must=conditions) if conditions else None

    async def hybrid_search(
        self,
        dense_queries: list[str],
        sparse_query: str,
        filters: MetadataFilterRequest | None = None,
        top_k: int = 8,
    ) -> list[RetrievedChunk]:
        """Run multi-query dense + BM25 sparse search fused via RRF."""
        if not await self._client.collection_exists(self._collection):
            return []

        clean_dense_queries = [q.strip() for q in dense_queries if q.strip()]
        if not clean_dense_queries:
            clean_dense_queries = [sparse_query]

        dense_embeddings = await self._dense_embedder.embed_texts(clean_dense_queries)
        sparse_embedder = self._get_sparse_embedder()
        normalized_sparse = normalize_for_bm25(sparse_query)
        sparse_vec = next(iter(sparse_embedder.query_embed(normalized_sparse)))

        qdrant_filter = self.build_filter(filters)
        prefetch_limit = max(top_k * 3, 20)

        prefetches = [
            models.Prefetch(
                query=dense_emb,
                using="dense",
                filter=qdrant_filter,
                limit=prefetch_limit,
            )
            for dense_emb in dense_embeddings
        ]
        prefetches.append(
            models.Prefetch(
                query=models.SparseVector(
                    indices=sparse_vec.indices.tolist(),
                    values=sparse_vec.values.tolist(),
                ),
                using="bm25",
                filter=qdrant_filter,
                limit=prefetch_limit,
            )
        )

        response = await self._client.query_points(
            collection_name=self._collection,
            prefetch=prefetches,
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=top_k,
            with_payload=True,
        )

        results: list[RetrievedChunk] = []
        for point in response.points:
            payload = point.payload or {}
            results.append(
                RetrievedChunk(
                    chunk_id=str(point.id),
                    doc_id=str(payload.get("doc_id", "")),
                    doc_name=str(payload.get("doc_name", "")),
                    doc_category=DocumentCategory(payload["doc_category"]),
                    subject_name=str(payload.get("subject_name", "")),
                    language=LanguageCode(payload.get("language", "en")),
                    page_number=int(payload.get("page_number", 1)),
                    block_type=BlockType(payload.get("block_type", "prose")),
                    section_heading=payload.get("section_heading"),
                    text=str(payload.get("text", "")),
                    page_image_path=str(payload.get("page_image_path", "")),
                    score=float(point.score or 0.0),
                )
            )
        return results

    async def delete_document(self, doc_id: str) -> None:
        """Delete all vector chunks belonging to doc_id."""
        if not await self._client.collection_exists(self._collection):
            return
        await self._client.delete(
            collection_name=self._collection,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="doc_id",
                            match=models.MatchValue(value=doc_id),
                        )
                    ]
                )
            ),
            wait=True,
        )
