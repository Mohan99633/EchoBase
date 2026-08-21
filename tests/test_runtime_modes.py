"""Tests for EchoBase Dual Runtime Modes (LOCAL_FULL and CLOUD)."""

import pytest
from httpx import ASGITransport, AsyncClient
from app.api.main import app
from app.core.config import Settings, get_settings
from app.core.schemas import QueryRequest
from app.orchestrator.pipeline import RAGOrchestrator
from app.retrieval.service import HybridRetrievalService


@pytest.mark.asyncio
async def test_health_endpoints_in_local_full_mode(monkeypatch):
    """Verify health endpoints when MODE=LOCAL_FULL."""
    monkeypatch.setenv("MODE", "LOCAL_FULL")
    get_settings.cache_clear()
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        # Top-level health check
        resp_root = await client.get("/health")
        assert resp_root.status_code == 200
        data_root = resp_root.json()
        assert data_root["status"] in ["healthy", "ok"]
        assert data_root["mode"] == "LOCAL_FULL"

        # API v1 health check
        resp_v1 = await client.get("/api/v1/health")
        assert resp_v1.status_code == 200
        data_v1 = resp_v1.json()
        assert data_v1["status"] in ["healthy", "ok"]
        assert data_v1["runtime_mode"] == "LOCAL_FULL"


@pytest.mark.asyncio
async def test_health_endpoints_in_cloud_mode(monkeypatch):
    """Verify health endpoints when MODE=CLOUD."""
    monkeypatch.setenv("MODE", "CLOUD")
    get_settings.cache_clear()
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        # Top-level health check
        resp_root = await client.get("/health")
        assert resp_root.status_code == 200
        data_root = resp_root.json()
        assert data_root["status"] in ["healthy", "ok"]
        assert data_root["mode"] == "CLOUD"

        # API v1 health check
        resp_v1 = await client.get("/api/v1/health")
        assert resp_v1.status_code == 200
        data_v1 = resp_v1.json()
        assert data_v1["status"] in ["healthy", "ok"]
        assert data_v1["runtime_mode"] == "CLOUD"


@pytest.mark.asyncio
async def test_cloud_mode_retrieval_and_query_flow(monkeypatch):
    """Verify RAG query pipeline operates smoothly in CLOUD mode."""
    monkeypatch.setenv("MODE", "CLOUD")
    monkeypatch.setenv("LLM_PROVIDER", "mock")

    orchestrator = RAGOrchestrator()
    request = QueryRequest(
        query="What is the capital of India?",
        language="en",
        top_k=2,
    )
    response = await orchestrator.query(request)
    assert response.status in ["success", "no_result", "blocked"]
    assert response.query == "What is the capital of India?"
    assert response.answer is not None
    assert len(response.answer) > 0
    assert response.latency.total_pipeline_ms >= 0.0


@pytest.mark.asyncio
async def test_multilingual_query_in_cloud_mode(monkeypatch):
    """Verify multilingual Indic queries in CLOUD mode."""
    monkeypatch.setenv("MODE", "CLOUD")
    monkeypatch.setenv("LLM_PROVIDER", "mock")

    orchestrator = RAGOrchestrator()
    # Hindi query
    res_hi = await orchestrator.query(QueryRequest(query="भारत की राजधानी क्या है?", language="hi", top_k=2))
    assert res_hi.language == "hi"
    assert res_hi.answer is not None

    # Telugu query
    res_te = await orchestrator.query(QueryRequest(query="భారతదేశ రాజధాని ఏమిటి?", language="te", top_k=2))
    assert res_te.language == "te"
    assert res_te.answer is not None
