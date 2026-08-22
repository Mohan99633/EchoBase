"""EchoBase Configuration and Environment Management."""

from functools import lru_cache
from pathlib import Path
from typing import Literal, Optional
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings and configuration parameters."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Application & Runtime Mode
    APP_NAME: str = "EchoBase"
    APP_VERSION: str = "1.0.6"
    ENVIRONMENT: Literal["development", "staging", "production", "test"] = "production"
    MODE: Optional[str] = None  # Accepts "LOCAL_FULL" or "CLOUD" via MODE env var
    RUNTIME_MODE: Literal["LOCAL_FULL", "CLOUD", "CLOUD_FREE"] = "LOCAL_FULL"
    ENABLE_DEV_ENDPOINTS: bool = False
    DEBUG: bool = False
    LOG_LEVEL: str = "INFO"
    HOST: str = "0.0.0.0"
    PORT: int = 8000

    @property
    def effective_mode(self) -> str:
        """Returns normalized active mode: 'LOCAL_FULL' or 'CLOUD'."""
        mode_val = (self.MODE or self.RUNTIME_MODE).upper().strip()
        if mode_val in ["CLOUD", "CLOUD_FREE", "LIGHTWEIGHT"]:
            return "CLOUD"
        return "LOCAL_FULL"

    @property
    def is_cloud_mode(self) -> bool:
        """True if running in lightweight CLOUD mode without requiring multi-GB local datasets/models."""
        return self.effective_mode == "CLOUD"

    # Paths
    BASE_DIR: Path = Field(default_factory=lambda: Path(__file__).resolve().parent.parent.parent)
    DATA_DIR: Path = Field(default_factory=lambda: Path(__file__).resolve().parent.parent.parent / "data")
    INDEX_DIR: Path = Field(default_factory=lambda: Path(__file__).resolve().parent.parent.parent / "data" / "indices")
    MODELS_DIR: Path = Field(default_factory=lambda: Path(__file__).resolve().parent.parent.parent / "models")
    CACHE_DIR: Path = Field(default_factory=lambda: Path(__file__).resolve().parent.parent.parent / ".cache")

    # Hardware & Compute
    DEVICE: Literal["auto", "cuda", "cpu"] = "auto"
    CUDA_VISIBLE_DEVICES: Optional[str] = None
    NUM_THREADS: int = 4
    VRAM_BUDGET_GB: float = 4.0

    # Dataset (AI4Bharat / MSMARCO-XI Indic)
    DATASET_NAME: str = "ai4bharat/msmarco-xi"
    DEFAULT_LANGUAGE: str = "en"
    SUPPORTED_LANGUAGES: list[str] = [
        "en",  # English (Default)
        "hi",  # Hindi
        "te",  # Telugu
        "ta",  # Tamil
        "bn",  # Bengali
        "mr",  # Marathi
        "gu",  # Gujarati
        "kn",  # Kannada
        "ml",  # Malayalam
        "pa",  # Punjabi
        "or",  # Odia
        "as",  # Assamese
        "ne",  # Nepali
        "ur",  # Urdu
        "sa",  # Sanskrit
    ]

    # Retrieval & Search Parameters
    EMBEDDING_MODEL_NAME: str = "sentence-transformers/all-MiniLM-L6-v2"
    EMBEDDING_DIMENSION: int = 384
    DENSE_TOP_K: int = 20
    BM25_TOP_K: int = 20
    RERANKER_MODEL_NAME: str = "cross-encoder/ms-marco-TinyBERT-L-2-v2"
    RERANK_TOP_K: int = 5
    RRF_K: int = 60  # Constant for Reciprocal Rank Fusion
    HYBRID_ALPHA: float = 0.5  # Dense weight in hybrid score
    HYBRID_BETA: float = 0.5   # Lexical BM25 weight in hybrid score
    RELEVANCE_THRESHOLD: float = 0.25  # Minimum relevance score threshold to avoid hallucinating on low-confidence retrieval
    DIVERSITY_MAX_PER_DOC: int = 2     # Max chunks to return from the same document
    LANGUAGE_BOOST_FACTOR: float = 1.35 # Score multiplier for chunks matching the detected query language

    # Vector Database & Qdrant Cloud Configuration
    VECTOR_DB_URL: Optional[str] = "http://localhost:6333"
    VECTOR_DB_COLLECTION: str = "echobase_indic_chunks"
    USE_IN_MEMORY_VECTOR_STORE: bool = False
    QDRANT_URL: Optional[str] = None
    QDRANT_API_KEY: Optional[str] = None
    QDRANT_COLLECTION: str = "echobase_cloud"
    QDRANT_TIMEOUT: float = 5.0

    # CORS Configuration for Production (e.g. Vercel frontend calling Render backend)
    ALLOWED_ORIGINS: str = "http://localhost:3000,http://localhost:5173,http://localhost:8000,https://echobase.vercel.app,https://echobase-jade.vercel.app"

    def get_allowed_origins(self) -> list[str]:
        """Parse comma-separated allowed origins for CORS middleware."""
        if not self.ALLOWED_ORIGINS:
            return ["*"]
        origins = [o.strip() for o in self.ALLOWED_ORIGINS.split(",") if o.strip()]
        return origins if origins else ["*"]

    # LLM Parameters (Official Qwen3-4B GGUF / Gemini / Mock)
    LLM_PROVIDER: Literal["local_llama_cpp", "mock", "gemini"] = "mock"
    LLM_REPO_ID: str = "Qwen/Qwen3-4B-GGUF"
    LLM_FILENAME: str = "Qwen3-4B-Q4_K_M.gguf"
    LLM_CONTEXT_WINDOW: int = 2048
    LLM_MAX_OUTPUT_TOKENS: int = 256
    LLM_GPU_LAYERS: int = -1  # -1 = offload all layers to GPU
    LLM_TEMPERATURE: float = 0.0
    LLM_TIMEOUT: float = 8.0
    
    # Gemini / Cloud LLM Configuration
    GEMINI_API_KEY: Optional[str] = None
    LLM_API_KEY: Optional[str] = None  # Unified cloud LLM key alias
    GEMINI_MODEL: str = "gemini-1.5-flash"
    LLM_MODEL: str = "gemini-1.5-flash"

    @property
    def effective_llm_key(self) -> Optional[str]:
        return self.LLM_API_KEY or self.GEMINI_API_KEY

    @property
    def LLM_MODEL_PATH(self) -> Path:
        return self.MODELS_DIR / self.LLM_FILENAME

    # Sarvam STT & Voice API
    SARVAM_API_KEY: Optional[str] = None
    SARVAM_STT_ENDPOINT: str = "https://api.sarvam.ai/speech-to-text"
    SARVAM_STT_MODEL: str = "saarika:v2.5"
    SARVAM_TTS_ENDPOINT: str = "https://api.sarvam.ai/text-to-speech"
    SARVAM_TRANSLATE_ENDPOINT: str = "https://api.sarvam.ai/translate"
    SARVAM_TIMEOUT: float = 5.0
    VOICE_SAMPLE_RATE: int = 16000

    # Latency Budget & Targets (milliseconds)
    LATENCY_BUDGET_TOTAL_MS: float = 200.0
    LATENCY_BUDGET_STT_MS: float = 40.0
    LATENCY_BUDGET_RETRIEVAL_MS: float = 25.0
    LATENCY_BUDGET_RERANK_MS: float = 20.0
    LATENCY_BUDGET_LLM_TTFT_MS: float = 60.0
    LATENCY_BUDGET_LLM_GEN_MS: float = 40.0
    LATENCY_BUDGET_GUARDRAILS_MS: float = 15.0

    # Retrieval Confidence Gating & Dynamic Fallback
    CONFIDENCE_HIGH_THRESHOLD: float = 0.85
    CONFIDENCE_MEDIUM_THRESHOLD: float = 0.60
    CONFIDENCE_EXPANDED_TOP_K: int = 40

    # Free / Open-Source Web Search Fallback
    SEARCH_WEB_ENABLED: bool = True
    SEARCH_MODE: str = "auto"
    SEARXNG_URL: Optional[str] = "http://localhost:8080"
    SEARXNG_TIMEOUT_SECONDS: float = 0.5
    SEARXNG_MAX_RESULTS: int = 10
    SEARXNG_MAX_PAGES: int = 3
    SEARXNG_USER_AGENT: str = "EchoBase-VoiceRAG/1.0 (Indic-Multilingual-Search)"
    SEARXNG_MAX_RESULTS: int = 10
    SEARXNG_MAX_PAGES: int = 3
    SEARXNG_USER_AGENT: str = "EchoBase-VoiceRAG/1.0 (Indic-Multilingual-Search)"

    # Guardrails & Grounding
    GROUNDING_THRESHOLD: float = 0.60

    def ensure_directories(self) -> None:
        """Create necessary project storage directories if they do not exist."""
        for path in [self.DATA_DIR, self.INDEX_DIR, self.MODELS_DIR, self.CACHE_DIR]:
            path.mkdir(parents=True, exist_ok=True)


@lru_cache()
def get_settings() -> Settings:
    """Return a cached singleton instance of application settings."""
    settings = Settings()
    settings.ensure_directories()
    return settings
