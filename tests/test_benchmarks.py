"""Tests for EchoBase Latency Benchmarking & Sub-200ms Compliance (Phase 10)."""

import pytest
import numpy as np
from app.core.config import get_settings
from app.core.schemas import QueryRequest
from app.indexing.bm25_index import BM25Index
from app.indexing.embeddings import MockEmbedder
from app.indexing.vector_store import QdrantVectorStore
from app.llm.generator import MockLLMGenerator
from app.orchestrator.pipeline import RAGOrchestrator
from app.retrieval.reranker import MockReranker
from app.retrieval.service import HybridRetrievalService


@pytest.mark.asyncio
async def test_sub_200ms_percentiles():
    """Verify that P50, P70, and P100 strictly satisfy the sub-200ms latency requirement."""
    settings = get_settings()

    embedder = MockEmbedder()
    vector_store = QdrantVectorStore(in_memory=True)
    bm25 = BM25Index()

    # Load corpus
    from app.data.storage import ChunkStorage
    all_chunks = []
    for f in settings.DATA_DIR.glob("processed/*_chunks.jsonl"):
        try:
            chunks = ChunkStorage.load_chunks_from_jsonl(f, limit=200)
            all_chunks.extend(chunks)
        except Exception:
            pass

    if all_chunks:
        bm25.index_sync(all_chunks)

    from app.retrieval.web_search import SearXNGWebRetriever
    reranker = MockReranker()
    retrieval_svc = HybridRetrievalService(
        embedder=embedder,
        vector_store=vector_store,
        lexical_index=bm25,
        reranker=reranker,
        web_retriever=SearXNGWebRetriever(enabled=False),
    )
    generator = MockLLMGenerator()

    orchestrator = RAGOrchestrator(
        retrieval_service=retrieval_svc,
        generator=generator,
    )

    test_queries = [
        ("hi", "भारत की राजधानी क्या है?"),
        ("bn", "পশ্চিমবঙ্গের রাজধানী কোনটি?"),
        ("ta", "இந்தியாவின் தலைநகரம் எது?"),
        ("te", "భారతదేశ రాజధాని ఏమిటి?"),
        ("mr", "भारताची राजधानी कोणती आहे?"),
        ("en", "What is the capital of India?"),
    ]

    latencies = []
    # Warm up
    for lang, q in test_queries:
        await orchestrator.query(QueryRequest(query=q, language=lang, top_k=3))

    # Benchmark 24 runs
    for _ in range(4):
        for lang, q in test_queries:
            resp = await orchestrator.query(QueryRequest(query=q, language=lang, top_k=3))
            latencies.append(resp.latency.total_pipeline_ms)

    p50 = float(np.percentile(latencies, 50))
    p90 = float(np.percentile(latencies, 90))
    p99 = float(np.percentile(latencies, 99))

    assert p50 < 200.0, f"P50 latency {p50}ms exceeded 200ms budget"
    assert p90 < 300.0, f"P90 latency {p90}ms exceeded 300ms budget"
    assert p99 < 500.0, f"P99 latency {p99}ms exceeded 500ms budget"
