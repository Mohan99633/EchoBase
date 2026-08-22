"""EchoBase RAG Router (FastAPI Endpoints for Text Query & Streaming)."""

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from app.core.config import Settings, get_settings
from app.core.schemas import QueryRequest, QueryResponse
from app.orchestrator.pipeline import RAGOrchestrator
from app.orchestrator.streaming import StreamingOrchestrator
from app.retrieval.service import HybridRetrievalService
from app.indexing.vector_store import QdrantVectorStore
from app.indexing.bm25_index import BM25Index
from app.indexing.embeddings import LocalSentenceEmbedder, MockEmbedder
from app.retrieval.reranker import LocalCrossEncoderReranker, MockReranker
from app.llm.generator import LocalLLMGenerator, MockLLMGenerator

router = APIRouter(prefix="/api/v1/rag", tags=["RAG"])

# Global singletons for FastAPI dependency injection
_global_orchestrator: RAGOrchestrator = None
_global_streaming_orchestrator: StreamingOrchestrator = None


def get_orchestrator(settings: Settings = Depends(get_settings)) -> RAGOrchestrator:
    """Retrieve or lazily initialize the shared RAGOrchestrator instance with full corpus."""
    global _global_orchestrator
    if _global_orchestrator is None:
        embedder = MockEmbedder() if settings.ENVIRONMENT == "test" else LocalSentenceEmbedder()
        vector_store = QdrantVectorStore()
        bm25 = BM25Index()

        # In CLOUD mode on 512MB instances, use high-speed diversity & heuristic reranker; in LOCAL_FULL use CrossEncoder
        if settings.ENVIRONMENT == "test" or (settings.is_cloud_mode and settings.RERANKER_MODEL_NAME == "mock"):
            reranker = MockReranker()
        elif settings.is_cloud_mode:
            reranker = MockReranker()
        else:
            reranker = LocalCrossEncoderReranker()

        retrieval_svc = HybridRetrievalService(
            embedder=embedder,
            vector_store=vector_store,
            lexical_index=bm25,
            reranker=reranker,
        )
        
        if settings.LLM_PROVIDER == "gemini":
            from app.llm.gemini_generator import GeminiLLMGenerator
            generator = GeminiLLMGenerator()
        elif settings.LLM_PROVIDER == "mock":
            generator = MockLLMGenerator()
        elif settings.is_cloud_mode:
            if settings.GEMINI_API_KEY or settings.LLM_API_KEY:
                from app.llm.gemini_generator import GeminiLLMGenerator
                generator = GeminiLLMGenerator()
            else:
                generator = MockLLMGenerator()
        else:
            generator = LocalLLMGenerator()

        _global_orchestrator = RAGOrchestrator(
            retrieval_service=retrieval_svc,
            generator=generator,
        )
    return _global_orchestrator


def get_streaming_orchestrator(
    orchestrator: RAGOrchestrator = Depends(get_orchestrator),
) -> StreamingOrchestrator:
    """Retrieve or instantiate the StreamingOrchestrator."""
    global _global_streaming_orchestrator
    if _global_streaming_orchestrator is None:
        _global_streaming_orchestrator = StreamingOrchestrator(
            retrieval_service=orchestrator.retrieval_service,
            generator=orchestrator.generator,
        )
    return _global_streaming_orchestrator


@router.post("/query", response_model=QueryResponse)
async def query_rag(
    request: QueryRequest,
    orchestrator: RAGOrchestrator = Depends(get_orchestrator),
) -> QueryResponse:
    """Execute end-to-end RAG query (Retrieve -> Rerank -> Prompt -> Generate)."""
    return await orchestrator.query(request)


@router.post("/query/stream")
async def query_rag_stream(
    request: QueryRequest,
    streaming_orchestrator: StreamingOrchestrator = Depends(get_streaming_orchestrator),
):
    """Stream RAG response tokens and context events in real-time via Server-Sent Events (SSE)."""
    return StreamingResponse(
        streaming_orchestrator.stream_query(request),
        media_type="text/event-stream",
    )


@router.get("/diagnostics")
async def get_retrieval_diagnostics(
    settings: Settings = Depends(get_settings),
    orchestrator: RAGOrchestrator = Depends(get_orchestrator),
):
    """Return live retrieval engine diagnostics, SearXNG status, and confidence thresholds."""
    retrieval_svc = orchestrator.retrieval_service
    web_enabled = retrieval_svc.web_retriever.enabled
    searxng_url = retrieval_svc.web_retriever.searxng_url

    return {
        "status": "active",
        "confidence_thresholds": {
            "high": retrieval_svc.confidence_gate.high_threshold,
            "medium": retrieval_svc.confidence_gate.medium_threshold,
            "expanded_top_k": getattr(settings, "CONFIDENCE_EXPANDED_TOP_K", 40),
        },
        "web_search": {
            "enabled": web_enabled,
            "searxng_url": searxng_url,
            "timeout_seconds": retrieval_svc.web_retriever.timeout,
        },
        "supported_languages": settings.SUPPORTED_LANGUAGES,
        "reranker_model": settings.RERANKER_MODEL_NAME,
        "embedding_model": settings.EMBEDDING_MODEL_NAME,
    }


@router.post("/calibrate")
async def calibrate_thresholds(
    high_threshold: float,
    medium_threshold: float,
    orchestrator: RAGOrchestrator = Depends(get_orchestrator),
):
    """Dynamically adjust confidence thresholds for production calibration without restarting."""
    if not (0.0 <= medium_threshold <= high_threshold <= 1.0):
        raise HTTPException(
            status_code=400,
            detail="Thresholds must satisfy: 0.0 <= medium_threshold <= high_threshold <= 1.0",
        )
    orchestrator.retrieval_service.confidence_gate.high_threshold = high_threshold
    orchestrator.retrieval_service.confidence_gate.medium_threshold = medium_threshold
    return {
        "status": "calibrated",
        "high_threshold": high_threshold,
        "medium_threshold": medium_threshold,
    }
