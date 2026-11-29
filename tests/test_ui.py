"""Tests for EchoBase Web UI and Static Asset Serving (Phase 9)."""

import pytest
from httpx import ASGITransport, AsyncClient
from app.api.main import app


@pytest.mark.asyncio
async def test_ui_index_html_serving():
    """Verify GET / returns the HTML user interface for browser clients."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/", headers={"accept": "text/html,application/xhtml+xml"})
        assert response.status_code == 200
        assert "text/html" in response.headers["content-type"]
        assert "EchoBase" in response.text
        assert "waveformCanvas" in response.text


@pytest.mark.asyncio
async def test_ui_static_css_serving():
    """Verify GET /static/style.css serves the design stylesheet."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/static/style.css")
        assert response.status_code == 200
        assert "text/css" in response.headers["content-type"]
        assert "--accent-peach" in response.text


@pytest.mark.asyncio
async def test_ui_static_js_serving():
    """Verify GET /static/app.js serves the frontend application script."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/static/app.js")
        assert response.status_code == 200
        assert "javascript" in response.headers["content-type"]
        assert "EchoBaseApp" in response.text
