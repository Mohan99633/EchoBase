"""EchoBase API Routers."""

from app.api.routers.system import router as system_router
from app.api.routers.rag import router as rag_router
from app.api.routers.voice import router as voice_router
from app.api.routers.ingestion import router as ingestion_router
from app.api.routers.evaluation import router as evaluation_router
from app.api.routers.sessions import router as sessions_router

__all__ = ["system_router", "rag_router", "voice_router", "ingestion_router", "evaluation_router", "sessions_router"]
