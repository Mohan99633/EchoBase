"""Tests for FastAPI system endpoints, health, readiness, and metrics."""

import pytest
from httpx import AsyncClient, ASGITransport
from app.api.main import app


@pytest.mark.asyncio
async def test_root_endpoint():
    """Verify GET / directly serves EchoBase HTML UI and GET /api returns metadata."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/")
        assert response.status_code == 200
        assert "text/html" in response.headers["content-type"]
        assert "EchoBase" in response.text

        api_resp = await client.get("/api")
        assert api_resp.status_code == 200
        data = api_resp.json()
        assert data["status"] == "online"
        assert data["name"] == "EchoBase"


@pytest.mark.asyncio
async def test_health_endpoint():
    """Verify GET /api/v1/health returns healthy status."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/api/v1/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert "timestamp" in data


@pytest.mark.asyncio
async def test_readiness_endpoint():
    """Verify GET /api/v1/system/readiness returns directory and hardware status."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/api/v1/system/readiness")
        assert response.status_code == 200
        data = response.json()
        assert "ready" in data
        assert "components" in data
        assert "hardware" in data
        assert data["components"]["data_directory"] is True


@pytest.mark.asyncio
async def test_system_config_endpoint():
    """Verify GET /api/v1/system/config returns safe config without leaking secrets."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/api/v1/system/config")
        assert response.status_code == 200
        data = response.json()
        assert data["app_name"] == "EchoBase"
        assert "sarvam_api_configured" in data
        assert "SARVAM_API_KEY" not in data  # Ensure secret is not leaked


@pytest.mark.asyncio
async def test_rag_query_without_evidence():
    """An unsupported query should return a controlled no-result response."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/api/v1/rag/query", json={"query": "परीक्षण", "language": "hi"}
        )
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "no_result"
        assert data["grounding"]["is_grounded"] is False
