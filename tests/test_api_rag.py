"""Tests for FastAPI RAG endpoints (/api/v1/rag/query and /api/v1/rag/query/stream)."""

import json
import pytest
from httpx import AsyncClient, ASGITransport
from app.api.main import app
from app.api.routers.rag import get_orchestrator, get_streaming_orchestrator
from app.indexing.bm25_index import BM25Index
from app.indexing.embeddings import MockEmbedder
from app.indexing.vector_store import QdrantVectorStore
from app.llm.generator import MockLLMGenerator
from app.orchestrator.pipeline import RAGOrchestrator
from app.orchestrator.streaming import StreamingOrchestrator
from app.retrieval.reranker import MockReranker
from app.retrieval.service import HybridRetrievalService


@pytest.fixture
def override_test_orchestrator():
    """Dependency override providing fast in-memory mock orchestrator."""
    embedder = MockEmbedder()
    store = QdrantVectorStore(collection_name="test_api_mem", in_memory=True)
    bm25 = BM25Index()
    reranker = MockReranker()
    generator = MockLLMGenerator()

    retrieval_svc = HybridRetrievalService(
        embedder=embedder,
        vector_store=store,
        lexical_index=bm25,
        reranker=reranker,
    )
    orch = RAGOrchestrator(
        retrieval_service=retrieval_svc,
        generator=generator,
    )
    streamer = StreamingOrchestrator(
        retrieval_service=retrieval_svc,
        generator=generator,
    )

    app.dependency_overrides[get_orchestrator] = lambda: orch
    app.dependency_overrides[get_streaming_orchestrator] = lambda: streamer
    yield orch
    app.dependency_overrides.clear()


@pytest.mark.asyncio
async def test_api_rag_query_endpoint(override_test_orchestrator):
    """Verify POST /api/v1/rag/query executes and returns 200 with QueryResponse."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        payload = {
            "query": "भारत की राजधानी क्या है?",
            "language": "hi",
            "top_k": 2,
        }
        response = await client.post("/api/v1/rag/query", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "success"
        assert "answer" in data
        assert "latency" in data
        assert data["latency"]["total_pipeline_ms"] > 0.0


@pytest.mark.asyncio
async def test_api_rag_query_stream_endpoint(override_test_orchestrator):
    """Verify POST /api/v1/rag/query/stream returns text/event-stream."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        payload = {
            "query": "ताजमहल किसने बनवाया?",
            "language": "hi",
            "top_k": 1,
        }
        response = await client.post("/api/v1/rag/query/stream", json=payload)
        assert response.status_code == 200
        assert "text/event-stream" in response.headers["content-type"]
        assert "data:" in response.text
