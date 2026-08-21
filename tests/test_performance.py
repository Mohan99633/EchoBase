"""Tests for EchoBase Latency Profiling, Waterfall Breakdown, and Budget Enforcement."""

import asyncio
import time
import pytest
from pathlib import Path

from app.core.profiler import LatencyProfiler, StageTimer
from app.core.schemas import QueryRequest, QueryResponse
from app.indexing.sqlite_fts import SQLiteFTSIndex
from app.orchestrator.pipeline import RAGOrchestrator
from app.retrieval.relevance_gate import RelevanceGate
from app.voice.normalizer import VoiceQueryNormalizer
from app.llm.generator import MockLLMGenerator


def test_stage_timer_precision():
    timer = StageTimer("test_stage")
    with timer:
        time.sleep(0.005)
    assert timer.elapsed_ms >= 4.0
    assert timer.elapsed_ms < 50.0


def test_profiler_records_waterfall_stages():
    profiler = LatencyProfiler(budget_limit_ms=200.0)
    profiler.start_pipeline()
    
    with profiler.measure("preprocess"):
        time.sleep(0.001)
    
    profiler.record_stage("bm25_retrieval", 3.5)
    profiler.record_stage("dense_retrieval", 4.2)
    profiler.record_stage("hybrid_fusion", 0.5)
    profiler.record_stage("rerank", 1.2)
    profiler.record_stage("relevance_gate", 0.2)
    profiler.record_stage("context_construction", 0.3)
    profiler.record_stage("llm_ttft", 5.0)
    profiler.record_stage("llm_generation", 10.0)
    profiler.record_stage("guardrails", 0.8)

    breakdown = profiler.finish_pipeline()
    assert breakdown.total_pipeline_ms > 0
    assert breakdown.bm25_retrieval_ms == 3.5
    assert breakdown.dense_retrieval_ms == 4.2
    assert breakdown.relevance_gate_ms == 0.2
    assert breakdown.met_budget is True


def test_voice_normalization_latency_budget():
    query = "umm actually kya aap bata sakte hain ki what is the capital of India brother"
    t0 = time.perf_counter()
    for _ in range(100):
        norm = VoiceQueryNormalizer.normalize_query(query)
    elapsed_ms = ((time.perf_counter() - t0) * 1000.0) / 100.0
    assert elapsed_ms < 2.0  # Sub-2ms budget per normalization
    assert "umm" not in norm


def test_relevance_gate_latency_budget():
    gate = RelevanceGate(min_confidence_threshold=0.35)
    t0 = time.perf_counter()
    for _ in range(50):
        is_valid, passed, msg = gate.evaluate_candidates(
            candidates=[],
            query="test query",
            target_language="en"
        )
    elapsed_ms = ((time.perf_counter() - t0) * 1000.0) / 50.0
    assert elapsed_ms < 2.0
    assert is_valid is False


def test_sqlite_fts5_latency_budget():
    db_path = Path("data/indices/msmarco_fts.db")
    if not db_path.exists():
        pytest.skip("SQLite FTS5 database not found")

    index = SQLiteFTSIndex(db_path=db_path)
    # Warmup connection
    _ = index.search("warmup", top_k=1, language="en")
    
    t0 = time.perf_counter()
    results = index.search("machine learning", top_k=5, language="en")
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 500.0  # High-speed budget for 1.19M passage FTS5 index on disk


@pytest.mark.asyncio
async def test_end_to_end_orchestrator_waterfall():
    from app.indexing.bm25_index import BM25Index
    from app.indexing.embeddings import MockEmbedder
    from app.indexing.vector_store import QdrantVectorStore
    from app.retrieval.reranker import MockReranker
    from app.retrieval.service import HybridRetrievalService

    retrieval_svc = HybridRetrievalService(
        embedder=MockEmbedder(),
        vector_store=QdrantVectorStore(in_memory=True),
        lexical_index=BM25Index(),
        reranker=MockReranker(),
    )
    orchestrator = RAGOrchestrator(
        retrieval_service=retrieval_svc,
        generator=MockLLMGenerator(),
    )
    req = QueryRequest(query="What is the capital of India?", language="en", top_k=3)
    
    resp = await orchestrator.query(req)
    assert isinstance(resp, QueryResponse)
    assert resp.latency.total_pipeline_ms > 0
    assert hasattr(resp.latency, "relevance_gate_ms")
    assert resp.status in ["success", "no_result", "blocked"]
