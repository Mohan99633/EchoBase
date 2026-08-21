"""Tests for HybridRetrievalService End-to-End Execution and Latency Tracking."""

import pytest
from app.core.schemas import DocumentChunk, DocumentMetadata
from app.indexing.bm25_index import BM25Index
from app.indexing.embeddings import MockEmbedder
from app.indexing.vector_store import QdrantVectorStore
from app.retrieval.reranker import MockReranker
from app.retrieval.service import HybridRetrievalService


@pytest.mark.asyncio
async def test_retrieval_service_end_to_end():
    """Verify end-to-end retrieval, ranking, and latency metrics."""
    embedder = MockEmbedder(dimension=384)
    vector_store = QdrantVectorStore(collection_name="test_svc_mem", in_memory=True)
    bm25 = BM25Index()
    reranker = MockReranker()

    # Index test corpus
    chunks = [
        DocumentChunk(
            id="c_hi_1",
            text="नई दिल्ली भारत की आधिकारिक राजधानी है।",
            metadata=DocumentMetadata(doc_id="d_1", language="hi", title="राजधानी"),
            vector=await embedder.embed_query("नई दिल्ली भारत की आधिकारिक राजधानी है।"),
        ),
        DocumentChunk(
            id="c_hi_2",
            text="ताजमहल आगरा में यमुना नदी के तट पर स्थित है।",
            metadata=DocumentMetadata(doc_id="d_2", language="hi", title="ताजमहल"),
            vector=await embedder.embed_query("ताजमहल आगरा में यमुना नदी के तट पर स्थित है।"),
        ),
        DocumentChunk(
            id="c_hi_3",
            text="सूर्य हमारे सौर मंडल के केंद्र में स्थित है।",
            metadata=DocumentMetadata(doc_id="d_3", language="hi", title="सूर्य"),
            vector=await embedder.embed_query("सूर्य हमारे सौर मंडल के केंद्र में स्थित है।"),
        ),
    ]

    await vector_store.insert(chunks)
    await bm25.index(chunks)

    service = HybridRetrievalService(
        embedder=embedder,
        vector_store=vector_store,
        lexical_index=bm25,
        reranker=reranker,
    )

    results, latency, decision = await service.retrieve(
        query="भारत की राजधानी",
        top_k=2,
    )

    assert len(results) >= 1
    assert decision.status == "grounded_local"
    assert results[0].id == "c_hi_1"
    assert results[0].source == "reranked"
    assert results[0].metadata.title == "राजधानी"

    # Latency verification
    assert latency.total_pipeline_ms > 0.0
    assert latency.preprocess_ms >= 0.0
    assert latency.dense_retrieval_ms >= 0.0
    assert latency.bm25_retrieval_ms >= 0.0
    assert latency.rerank_ms >= 0.0
    # In-memory retrieval should complete well under the 25ms retrieval budget
    assert latency.total_pipeline_ms < 50.0
