"""EchoBase Main FastAPI Application Entrypoint."""

import os

# Configure low-memory single-thread environments for cloud containers (Render Free 512MB)
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("TORCH_NUM_THREADS", "1")

from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from app.core.config import get_settings
from app.api.routers import system_router, rag_router, voice_router, ingestion_router, evaluation_router, sessions_router


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan context manager for ultra-fast startup and low memory footprint on cloud containers."""
    settings = get_settings()
    settings.ensure_directories()
    # Configure PyTorch single-thread mode to minimize memory allocator buffers
    try:
        import torch
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
    except Exception:
        pass

    # Pre-warm lightweight embedding model from local disk cache (< 1s, ~120 MB RAM)
    try:
        from app.indexing.embeddings import LocalSentenceEmbedder
        embedder = LocalSentenceEmbedder()
        embedder._sync_encode(["warmup"])
    except Exception as e:
        logger.warning(f"Embedder warmup note: {e}")

    yield


def create_app() -> FastAPI:
    """Application factory for EchoBase API."""
    settings = get_settings()

    app = FastAPI(
        title=f"{settings.APP_NAME} API",
        version=settings.APP_VERSION,
        description="Ultra-low latency, local-first Voice RAG system powered by AI4Bharat & Sarvam STT.",
        lifespan=lifespan,
    )

    # CORS Middleware with configurable allowed origins (Vercel, Render, local dev)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.get_allowed_origins(),
        allow_origin_regex=r"https://.*\.vercel\.app",
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Mount API routers
    app.include_router(system_router)
    app.include_router(rag_router)
    app.include_router(voice_router)
    app.include_router(ingestion_router)
    app.include_router(evaluation_router)
    app.include_router(sessions_router)

    # Mount Static Web Assets
    static_dir = settings.BASE_DIR / "static"
    if static_dir.exists():
        app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

    @app.get("/")
    async def root():
        """Serve the main EchoBase Voice RAG user interface directly at http://localhost:8000/."""
        index_file = settings.BASE_DIR / "static" / "index.html"
        if index_file.exists():
            return FileResponse(str(index_file), media_type="text/html")
        return {
            "name": settings.APP_NAME,
            "version": settings.APP_VERSION,
            "status": "online",
            "docs_url": "/docs",
            "health_check": "/api/v1/health",
        }

    @app.get("/health")
    async def health_check_root():
        """Ultra-fast top-level health check endpoint for cloud load balancers and orchestrators."""
        current_settings = get_settings()
        return {
            "status": "ok",
            "service": current_settings.APP_NAME,
            "version": current_settings.APP_VERSION,
            "mode": current_settings.effective_mode,
        }

    @app.get("/health/ready")
    async def readiness_check():
        """Readiness probe verifying component configuration without expensive queries."""
        current_settings = get_settings()
        return {
            "status": "ready",
            "mode": current_settings.effective_mode,
            "qdrant": "cloud" if current_settings.QDRANT_URL else "local_or_memory",
            "llm": current_settings.LLM_PROVIDER,
            "search_enabled": current_settings.SEARCH_WEB_ENABLED,
        }

    @app.get("/api")
    async def api_info():
        """Return basic API metadata and status."""
        current_settings = get_settings()
        return {
            "name": current_settings.APP_NAME,
            "version": current_settings.APP_VERSION,
            "mode": current_settings.effective_mode,
            "status": "online",
            "docs_url": "/docs",
            "health_check": "/api/v1/health",
        }

    @app.exception_handler(Exception)
    async def global_exception_handler(request: Request, exc: Exception):
        import logging
        logging.getLogger("echobase.error").error(f"Unhandled exception on {request.url.path}: {exc}", exc_info=True)
        return JSONResponse(
            status_code=500,
            content={
                "error": "service_unavailable",
                "message": str(exc) if settings.DEBUG else "EchoBase is temporarily unable to complete the request.",
            },
        )

    return app


app = create_app()
