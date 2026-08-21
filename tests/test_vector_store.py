"""Tests for Qdrant Vector Store."""

import pytest
from app.core.schemas import DocumentChunk, DocumentMetadata
from app.indexing.embeddings import MockEmbedder
from app.indexing.vector_store import QdrantVectorStore


@pytest.mark.asyncio
async def test_qdrant_vector_store_in_memory():
    """Verify in-memory Qdrant vector store insert, search, count, and clear."""
    embedder = MockEmbedder(dimension=384)
    store = QdrantVectorStore(
        collection_name="test_qdrant_mem",
        dimension=384,
        in_memory=True,
    )

    # 1. Prepare sample chunks with embeddings
    chunks = [
        DocumentChunk(
            id="vec_1",
            text="नई दिल्ली भारत की आधिकारिक राजधानी है।",
            metadata=DocumentMetadata(doc_id="doc_1", chunk_index=0, language="hi"),
            vector=await embedder.embed_query("नई दिल्ली भारत की आधिकारिक राजधानी है।"),
        ),
        DocumentChunk(
            id="vec_2",
            text="ताजमहल मुगल स्थापत्य कला का एक अद्भुत नमूना है।",
            metadata=DocumentMetadata(doc_id="doc_2", chunk_index=0, language="hi"),
            vector=await embedder.embed_query("ताजमहल मुगल स्थापत्य कला का एक अद्भुत नमूना है।"),
        ),
    ]

    # 2. Insert chunks
    inserted = await store.insert(chunks)
    assert inserted == 2
    assert await store.count() == 2

    # 3. Search with query vector of the exact text (score = 1.0)
    q_vec = await embedder.embed_query("नई दिल्ली भारत की आधिकारिक राजधानी है।")
    results = await store.search(q_vec, top_k=2)

    assert len(results) == 2
    assert results[0].source == "dense"
    assert results[0].id == "vec_1"
    assert results[0].score >= 0.99

    # 4. Clear collection
    await store.clear()
    assert await store.count() == 0
