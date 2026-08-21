"""EchoBase System, Health, Readiness, and Profiling Router."""

import time
import os
import platform
from typing import Any, Dict
from fastapi import APIRouter, Depends
from app.core.config import Settings, get_settings
from app.core.schemas import HealthResponse, ReadinessResponse, PipelineMetrics
from app.core.profiler import LatencyStats, global_metrics_tracker

router = APIRouter(prefix="/api/v1", tags=["System"])


@router.get("/health", response_model=HealthResponse)
async def health_check(settings: Settings = Depends(get_settings)) -> HealthResponse:
    """Minimal ultra-fast health check endpoint (< 2ms response time)."""
    return HealthResponse(
        status="healthy",
        service=settings.APP_NAME,
        version=settings.APP_VERSION,
        timestamp=time.time(),
        runtime_mode=settings.effective_mode,
        llm_model="Qwen3-4B-Q4_K_M" if settings.LLM_PROVIDER == "local_llama_cpp" else settings.LLM_PROVIDER,
        llm_provider=settings.LLM_PROVIDER,
        llm_ready=settings.LLM_MODEL_PATH.exists() or settings.LLM_PROVIDER in ["mock", "gemini"],
    )


@router.get("/system/readiness", response_model=ReadinessResponse)
async def readiness_check(settings: Settings = Depends(get_settings)) -> ReadinessResponse:
    """Comprehensive readiness probe checking storage, hardware, and indices."""
    components = {
        "data_directory": settings.DATA_DIR.exists(),
        "index_directory": settings.INDEX_DIR.exists(),
        "models_directory": settings.MODELS_DIR.exists(),
        "cache_directory": settings.CACHE_DIR.exists(),
    }

    hardware_info: Dict[str, Any] = {
        "os": platform.system(),
        "os_release": platform.release(),
        "architecture": platform.machine(),
        "python_version": platform.python_version(),
        "vram_budget_gb": settings.VRAM_BUDGET_GB,
        "device_configured": settings.DEVICE,
    }

    # Check CUDA availability if torch / drivers are installed
    try:
        import torch
        hardware_info["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            hardware_info["gpu_name"] = torch.cuda.get_device_name(0)
            hardware_info["gpu_count"] = torch.cuda.device_count()
    except ImportError:
        hardware_info["cuda_available"] = "unknown (torch not loaded in base layer)"

    all_ready = all(components.values())

    return ReadinessResponse(
        ready=all_ready,
        components=components,
        hardware=hardware_info,
        details="EchoBase Core system ready" if all_ready else "Some directories missing",
    )


@router.get("/system/config")
async def get_system_config(settings: Settings = Depends(get_settings)) -> Dict[str, Any]:
    """Safe view of system configuration without exposing secrets."""
    return {
        "app_name": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "environment": settings.ENVIRONMENT,
        "mode": settings.effective_mode,
        "runtime_mode": settings.effective_mode,
        "enable_dev_endpoints": settings.ENABLE_DEV_ENDPOINTS,
        "supported_languages": settings.SUPPORTED_LANGUAGES,
        "default_language": settings.DEFAULT_LANGUAGE,
        "embedding_model": settings.EMBEDDING_MODEL_NAME,
        "reranker_model": settings.RERANKER_MODEL_NAME,
        "llm_provider": settings.LLM_PROVIDER,
        "llm_repo_id": settings.LLM_REPO_ID,
        "llm_filename": settings.LLM_FILENAME,
        "latency_budget_total_ms": settings.LATENCY_BUDGET_TOTAL_MS,
        "dense_top_k": settings.DENSE_TOP_K,
        "bm25_top_k": settings.BM25_TOP_K,
        "rerank_top_k": settings.RERANK_TOP_K,
        "sarvam_api_configured": bool(settings.SARVAM_API_KEY and settings.SARVAM_API_KEY != "your_sarvam_api_key_here"),
        "search_web_enabled": settings.SEARCH_WEB_ENABLED,
    }


@router.get("/system/metrics", response_model=PipelineMetrics)
async def get_metrics() -> PipelineMetrics:
    """Return aggregated latency percentiles (P50, P70, P90, P99, P100) and violation statistics."""
    return global_metrics_tracker.compute()
