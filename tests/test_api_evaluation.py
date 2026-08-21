"""API Endpoint Tests for EchoBase Evaluation and Benchmarking Router."""

import pytest
from fastapi.testclient import TestClient
from app.api.main import create_app


@pytest.fixture
def client():
    """Create test client for EchoBase API."""
    app = create_app()
    return TestClient(app)


def test_get_benchmark_status_endpoint(client):
    """Test GET /api/v1/eval/status returns valid state structure."""
    response = client.get("/api/v1/eval/status")
    assert response.status_code == 200
    data = response.json()
    assert "is_running" in data
    assert "progress_pct" in data
    assert "has_results" in data


def test_get_benchmark_results_endpoint(client):
    """Test GET /api/v1/eval/results returns pipeline summary and metrics."""
    response = client.get("/api/v1/eval/results")
    assert response.status_code == 200
    data = response.json()
    assert "pipeline_summary" in data
    assert "bm25_only" in data["pipeline_summary"] or "hybrid_reranked" in data["pipeline_summary"]


def test_trigger_benchmark_run_endpoint(client):
    """Test POST /api/v1/eval/run triggers background evaluation."""
    payload = {
        "languages": ["hi", "en"],
        "samples_per_lang": 5,
        "cutoff_k": 5,
    }
    response = client.post("/api/v1/eval/run", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "started"
