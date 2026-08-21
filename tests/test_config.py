"""Tests for Settings, Environment, and Configuration Loading."""

from pathlib import Path
import os
import pytest
from app.core.config import Settings, get_settings


def test_settings_defaults():
    """Verify default configuration attributes."""
    settings = Settings()
    assert settings.APP_NAME == "EchoBase"
    assert settings.APP_VERSION == "1.0.0"
    assert settings.RUNTIME_MODE in ["LOCAL_FULL", "CLOUD_FREE"]
    assert settings.LATENCY_BUDGET_TOTAL_MS == 200.0
    assert "hi" in settings.SUPPORTED_LANGUAGES
    assert settings.EMBEDDING_DIMENSION == 384
    assert settings.RRF_K == 60
    assert settings.DENSE_TOP_K == 20
    assert settings.BM25_TOP_K == 20
    assert "Qwen3-4B" in settings.LLM_REPO_ID or "Qwen" in settings.LLM_REPO_ID
    assert "qwen" in settings.LLM_FILENAME.lower()


def test_settings_directory_creation(tmp_path: Path):
    """Verify ensure_directories creates data, index, models, and cache dirs."""
    settings = Settings(
        DATA_DIR=tmp_path / "data",
        INDEX_DIR=tmp_path / "data" / "indices",
        MODELS_DIR=tmp_path / "models",
        CACHE_DIR=tmp_path / ".cache",
    )
    settings.ensure_directories()
    assert (tmp_path / "data").exists()
    assert (tmp_path / "data" / "indices").exists()
    assert (tmp_path / "models").exists()
    assert (tmp_path / ".cache").exists()


def test_settings_env_override(monkeypatch):
    """Verify environment variables override defaults."""
    monkeypatch.setenv("APP_NAME", "EchoBaseCustom")
    monkeypatch.setenv("LATENCY_BUDGET_TOTAL_MS", "150.0")
    monkeypatch.setenv("SARVAM_API_KEY", "test_key_12345")
    
    settings = Settings()
    assert settings.APP_NAME == "EchoBaseCustom"
    assert settings.LATENCY_BUDGET_TOTAL_MS == 150.0
    assert settings.SARVAM_API_KEY == "test_key_12345"


def test_get_settings_singleton():
    """Verify get_settings returns a cached instance."""
    s1 = get_settings()
    s2 = get_settings()
    assert s1 is s2


def test_settings_cloud_free_mode(monkeypatch):
    """Verify CLOUD / CLOUD_FREE runtime mode configuration."""
    monkeypatch.setenv("MODE", "CLOUD")
    monkeypatch.setenv("ENABLE_DEV_ENDPOINTS", "true")
    
    settings = Settings()
    assert settings.effective_mode == "CLOUD"
    assert settings.is_cloud_mode is True
    assert settings.ENABLE_DEV_ENDPOINTS is True


def test_settings_local_full_mode(monkeypatch):
    """Verify LOCAL_FULL runtime mode configuration."""
    monkeypatch.setenv("MODE", "LOCAL_FULL")
    
    settings = Settings()
    assert settings.effective_mode == "LOCAL_FULL"
    assert settings.is_cloud_mode is False


