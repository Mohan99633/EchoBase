"""EchoBase Core Module: Configuration, Interfaces, Schemas, and Profiling."""

from app.core.config import Settings, get_settings
from app.core.schemas import (
    DocumentChunk,
    SearchResult,
    QueryRequest,
    QueryResponse,
    GenerationResult,
    ValidationResult,
    TranscriptionResult,
    PipelineMetrics,
    LatencyBreakdown,
)
from app.core.interfaces import (
    BaseEmbedder,
    BaseVectorStore,
    BaseLexicalIndex,
    BaseReranker,
    BaseLLMGenerator,
    BaseSTTEngine,
    BaseGuardrailsEngine,
    BaseOrchestrator,
)
from app.core.profiler import StageTimer, LatencyProfiler, LatencyStats

__all__ = [
    "Settings",
    "get_settings",
    "DocumentChunk",
    "SearchResult",
    "QueryRequest",
    "QueryResponse",
    "GenerationResult",
    "ValidationResult",
    "TranscriptionResult",
    "PipelineMetrics",
    "LatencyBreakdown",
    "BaseEmbedder",
    "BaseVectorStore",
    "BaseLexicalIndex",
    "BaseReranker",
    "BaseLLMGenerator",
    "BaseSTTEngine",
    "BaseGuardrailsEngine",
    "BaseOrchestrator",
    "StageTimer",
    "LatencyProfiler",
    "LatencyStats",
]
