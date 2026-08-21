"""Tests for EchoBase Dataset Ingestion API Endpoints."""

import pytest
from fastapi.testclient import TestClient
from app.api.main import create_app


@pytest.fixture
def client():
    app = create_app()
    return TestClient(app)


def test_get_dataset_stats_endpoint(client):
    """Verify /api/v1/ingest/stats returns proper schema with 15 languages."""
    response = client.get("/api/v1/ingest/stats")
    assert response.status_code == 200
    data = response.json()

    assert "total_chunks" in data
    assert "fts_total_passages" in data
    assert "fts_db_size_mb" in data
    assert "languages" in data

    # Verify all 15 languages are represented
    expected_langs = ["as", "bn", "en", "gu", "hi", "kn", "ml", "mr", "ne", "or", "pa", "sa", "ta", "te", "ur"]
    for lang in expected_langs:
        assert lang in data["languages"]
        assert "chunks" in data["languages"][lang]


def test_get_ingestion_status_endpoint(client):
    """Verify /api/v1/ingest/status returns current task execution status."""
    response = client.get("/api/v1/ingest/status")
    assert response.status_code == 200
    data = response.json()

    assert "is_running" in data
    assert "progress_pct" in data
    assert "chunks_ingested" in data


def test_trigger_sample_ingestion_endpoint(client):
    """Verify triggering an offline sample ingestion succeeds."""
    payload = {
        "languages": ["hi", "en"],
        "limit_per_lang": 10,
        "index_fts": True,
        "selected_only": False,
        "use_sample": True,
    }
    response = client.post("/api/v1/ingest/trigger", json=payload)
    # Status can be 200 (started) or 409 (if background task is already running)
    assert response.status_code in [200, 409]
