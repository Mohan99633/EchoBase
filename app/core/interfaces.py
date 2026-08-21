"""EchoBase Standard Abstract Interfaces and Pipeline Component Contracts."""

from abc import ABC, abstractmethod
from typing import AsyncGenerator, List, Optional
from app.core.schemas import (
    DocumentChunk,
    GenerationResult,
    QueryRequest,
    QueryResponse,
    SearchResult,
    TranscriptionResult,
    ValidationResult,
)


class BaseEmbedder(ABC):
    """Abstract contract for text embedding models."""

    @abstractmethod
    async def embed_query(self, text: str) -> List[float]:
        """Generate a dense vector embedding for a query string."""
        pass

    @abstractmethod
    async def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Generate dense vector embeddings for a batch of documents."""
        pass

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Vector dimension produced by the model."""
        pass


class BaseVectorStore(ABC):
    """Abstract contract for dense vector database storage and retrieval."""

    @abstractmethod
    async def insert(self, chunks: List[DocumentChunk]) -> int:
        """Insert or upsert document chunks with vector embeddings."""
        pass

    @abstractmethod
    async def search(
        self, query_vector: List[float], top_k: int = 20, language: Optional[str] = None
    ) -> List[SearchResult]:
        """Perform cosine/dot-product approximate nearest neighbors search."""
        pass

    @abstractmethod
    async def count(self) -> int:
        """Return total number of indexed vectors."""
        pass

    @abstractmethod
    async def clear(self) -> None:
        """Delete all vectors in the collection."""
        pass


class BaseLexicalIndex(ABC):
    """Abstract contract for lexical / sparse retrieval (BM25)."""

    @abstractmethod
    async def index(self, chunks: List[DocumentChunk]) -> int:
        """Index a batch of document chunks into the BM25 index."""
        pass

    @abstractmethod
    async def search(
        self, query: str, top_k: int = 20, language: Optional[str] = None
    ) -> List[SearchResult]:
        """Perform lexical BM25 keyword matching."""
        pass

    @abstractmethod
    async def save(self, filepath: str) -> None:
        """Persist index to disk."""
        pass

    @abstractmethod
    async def load(self, filepath: str) -> None:
        """Load index from disk."""
        pass


class BaseReranker(ABC):
    """Abstract contract for cross-encoder or lightweight rerankers."""

    @abstractmethod
    async def rerank(
        self, query: str, candidates: List[SearchResult], top_k: int = 5
    ) -> List[SearchResult]:
        """Score and re-order candidate search results against the query."""
        pass


class BaseLLMGenerator(ABC):
    """Abstract contract for local LLM inference engines (e.g. llama.cpp / GGUF)."""

    @abstractmethod
    async def generate(
        self, prompt: str, max_tokens: int = 64, stop: Optional[List[str]] = None
    ) -> GenerationResult:
        """Generate completion for the given prompt synchronously or wrapped asynchronously."""
        pass

    @abstractmethod
    async def generate_stream(
        self, prompt: str, max_tokens: int = 64, stop: Optional[List[str]] = None
    ) -> AsyncGenerator[str, None]:
        """Stream generated text tokens as they become available."""
        pass


class BaseSTTEngine(ABC):
    """Abstract contract for Speech-To-Text engines (e.g. Sarvam STT)."""

    @abstractmethod
    async def transcribe(
        self, audio_bytes: bytes, language_code: str = "hi-IN"
    ) -> TranscriptionResult:
        """Convert speech audio into text transcript."""
        pass


class BaseGuardrailsEngine(ABC):
    """Abstract contract for hallucination detection and grounding verification."""

    @abstractmethod
    async def validate_grounding(
        self, query: str, context: str, answer: str
    ) -> ValidationResult:
        """Validate whether the generated answer is strictly grounded in the retrieved context."""
        pass


class BaseOrchestrator(ABC):
    """Abstract contract for the end-to-end RAG query orchestrator."""

    @abstractmethod
    async def query(self, request: QueryRequest) -> QueryResponse:
        """Execute complete end-to-end RAG retrieval, generation, and validation."""
        pass
