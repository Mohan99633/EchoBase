"""EchoBase Unified Data Schemas and DTO Models."""

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


class DocumentMetadata(BaseModel):
    """Metadata attributes for an indexed chunk."""

    doc_id: str
    chunk_index: int = 0
    language: str = "en"
    source: str = "ai4bharat/msmarco-xi"
    title: Optional[str] = None
    section: Optional[str] = None
    query_id: Optional[str] = None
    passage_id: Optional[str] = None
    query: Optional[str] = None
    is_selected: bool = False
    quality_score: float = 1.0
    hash: Optional[str] = None
    extra: Dict[str, Any] = Field(default_factory=dict)


class DocumentChunk(BaseModel):
    """Representation of an ingested and indexed text chunk."""

    id: str
    text: str
    original_text: Optional[str] = None
    clean_text: Optional[str] = None
    retrieval_text: Optional[str] = None
    metadata: DocumentMetadata
    vector: Optional[List[float]] = None
    token_count: Optional[int] = None
    quality_score: float = 1.0


class SearchResult(BaseModel):
    """Result returned by dense, lexical, hybrid, or reranking engines."""

    id: str
    text: str
    score: float
    rank: int = 0
    source: Literal["dense", "bm25", "hybrid", "reranked", "web"] = "hybrid"
    metadata: Optional[DocumentMetadata] = None


class WebSearchResult(BaseModel):
    """Result retrieved from SearXNG web search engine with page extraction and reranking."""

    title: str
    url: str
    domain: str
    snippet: str
    text: str = ""
    retrieved_at: float = Field(default_factory=lambda: 0.0)
    query: str = ""
    language: str = "en"
    relevance_score: float = 0.0
    reranker_score: float = 0.0


class RetrievalConfidence(BaseModel):
    """Composite multi-signal confidence metrics for grounding and fallback gating."""

    confidence_score: float = 1.0
    confidence_level: Literal["HIGH", "MEDIUM", "LOW"] = "HIGH"
    reranker_score: float = 0.0
    dense_score: float = 0.0
    bm25_score: float = 0.0
    rrf_score: float = 0.0
    language_match: bool = True
    language_confidence: float = 1.0
    supporting_chunks_count: int = 0
    evidence_agreement_score: float = 1.0
    query_coverage_score: float = 1.0
    rationale: str = "Evaluation completed"


class RetrievalDecision(BaseModel):
    """Comprehensive decision object capturing the full retrieval and gating lifecycle."""

    status: Literal["grounded_local", "grounded_web", "grounded_hybrid", "general_knowledge", "insufficient_evidence"] = "grounded_local"
    confidence: RetrievalConfidence = Field(default_factory=RetrievalConfidence)
    query_language: str = "en"
    language_match: bool = True
    local_results: List[SearchResult] = Field(default_factory=list)
    web_results: List[WebSearchResult] = Field(default_factory=list)
    selected_context: List[SearchResult] = Field(default_factory=list)
    fallback_triggered: bool = False
    fallback_type: Optional[str] = None
    fallback_reason: Optional[str] = None
    grounding_verified: bool = True


class LatencyBreakdown(BaseModel):
    """Per-stage latency breakdown in milliseconds."""

    stt_ms: float = 0.0
    preprocess_ms: float = 0.0
    dense_retrieval_ms: float = 0.0
    bm25_retrieval_ms: float = 0.0
    hybrid_fusion_ms: float = 0.0
    rerank_ms: float = 0.0
    web_search_ms: float = 0.0
    relevance_gate_ms: float = 0.0
    context_construction_ms: float = 0.0
    llm_ttft_ms: float = 0.0
    llm_generation_ms: float = 0.0
    guardrails_ms: float = 0.0
    total_pipeline_ms: float = 0.0
    met_budget: bool = True
    budget_limit_ms: float = 200.0


class GenerationResult(BaseModel):
    """LLM text generation output and performance metrics."""

    text: str
    token_count: int = 0
    ttft_ms: float = 0.0
    generation_ms: float = 0.0
    finish_reason: str = "stop"


class Citation(BaseModel):
    """Citation linking a generated sentence to a source chunk."""

    sentence: str
    chunk_id: str
    source_url: Optional[str] = None
    score: float = 1.0


class ValidationResult(BaseModel):
    """Guardrails and grounding validation evaluation."""

    is_grounded: bool = True
    grounding_score: float = 1.0
    confidence: float = 1.0
    rationale: Optional[str] = None
    rejected: bool = False
    clean_answer: Optional[str] = None
    citations: List[Citation] = Field(default_factory=list)


class TranscriptionResult(BaseModel):
    """Sarvam STT speech transcription output."""

    transcript: str
    language_code: str = "en-IN"
    duration_ms: float = 0.0
    confidence: float = 1.0


class QueryRequest(BaseModel):
    """Standard user text query request."""

    query: str = Field(..., min_length=1, description="Input query in English or Indic language")
    language: str = Field(default="en", description="ISO 639-1 language code")
    top_k: int = Field(default=3, ge=1, le=20, description="Number of context chunks to use")
    include_grounding: bool = Field(default=True, description="Whether to execute grounding guardrails")
    stream: bool = Field(default=False, description="Stream response tokens")
    session_id: Optional[str] = Field(default=None, description="Multi-turn conversational session identifier")
    debug: bool = Field(default=False, description="Include detailed retrieval diagnostics")


class QueryResponse(BaseModel):
    """Standard end-to-end RAG query response."""

    query: str
    answer: str
    language: str
    retrieved_chunks: List[SearchResult] = Field(default_factory=list)
    grounding: ValidationResult
    latency: LatencyBreakdown
    status: Literal["success", "grounding_failed", "blocked", "no_result", "error"] = "success"
    retrieval_decision: Optional[RetrievalDecision] = None
    web_sources: List[WebSearchResult] = Field(default_factory=list)
    diagnostics: Optional[Dict[str, Any]] = None
    session_id: Optional[str] = None
    rewritten_query: Optional[str] = None


class VoiceQueryResponse(BaseModel):
    """Voice-to-Voice / Voice-to-Text RAG response."""

    transcript: str
    detected_language: str
    rag_response: QueryResponse
    audio_base64: Optional[str] = None


class PipelineMetrics(BaseModel):
    """Aggregated latency statistics across multiple requests."""

    total_requests: int = 0
    p50_ms: float = 0.0
    p70_ms: float = 0.0
    p90_ms: float = 0.0
    p99_ms: float = 0.0
    p100_ms: float = 0.0
    mean_ms: float = 0.0
    budget_violations: int = 0
    violation_rate_pct: float = 0.0


class HealthResponse(BaseModel):
    """System health status."""

    status: str = "healthy"
    service: str = "EchoBase Voice RAG"
    version: str = "1.0.0"
    timestamp: float
    runtime_mode: Optional[str] = "LOCAL_FULL"
    llm_model: Optional[str] = "Qwen3-4B-Q4_K_M"
    llm_provider: Optional[str] = "local_llama_cpp"
    llm_ready: Optional[bool] = True


class ReadinessResponse(BaseModel):
    """System readiness check response."""

    ready: bool
    components: Dict[str, bool]
    hardware: Dict[str, Any]
    details: Optional[str] = None
