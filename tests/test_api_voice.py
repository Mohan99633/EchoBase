"""Tests for FastAPI Voice Endpoints (/api/v1/voice/transcribe and /api/v1/voice/query)."""

import pytest
from httpx import ASGITransport, AsyncClient
from app.api.main import app
from app.api.routers.rag import get_orchestrator
from app.api.routers.voice import get_voice_service
from app.indexing.bm25_index import BM25Index
from app.indexing.embeddings import MockEmbedder
from app.indexing.vector_store import QdrantVectorStore
from app.llm.generator import MockLLMGenerator
from app.orchestrator.pipeline import RAGOrchestrator
from app.retrieval.reranker import MockReranker
from app.retrieval.service import HybridRetrievalService
from app.voice.audio import AudioProcessor
from app.voice.service import VoiceRAGService
from app.voice.stt import MockSTTEngine


@pytest.fixture
def override_test_voice_service():
    """Dependency override providing fast in-memory VoiceRAGService."""
    embedder = MockEmbedder()
    store = QdrantVectorStore(collection_name="test_voice_api_mem", in_memory=True)
    bm25 = BM25Index()
    retrieval_svc = HybridRetrievalService(
        embedder=embedder,
        vector_store=store,
        lexical_index=bm25,
        reranker=MockReranker(),
    )
    orch = RAGOrchestrator(
        retrieval_service=retrieval_svc,
        generator=MockLLMGenerator(),
    )
    voice_svc = VoiceRAGService(
        stt_engine=MockSTTEngine(default_transcript="भारत की राजधानी क्या है?"),
        orchestrator=orch,
    )

    app.dependency_overrides[get_orchestrator] = lambda: orch
    app.dependency_overrides[get_voice_service] = lambda: voice_svc
    yield voice_svc
    app.dependency_overrides.clear()


@pytest.mark.asyncio
async def test_api_voice_transcribe_endpoint(override_test_voice_service):
    """Verify POST /api/v1/voice/transcribe transcribes audio and returns 200."""
    wav_bytes = AudioProcessor.create_dummy_wav(duration_s=0.5)
    transport = ASGITransport(app=app)

    async with AsyncClient(transport=transport, base_url="http://test") as client:
        files = {"audio": ("test.wav", wav_bytes, "audio/wav")}
        data = {"language_code": "hi-IN"}
        response = await client.post("/api/v1/voice/transcribe", files=files, data=data)

        assert response.status_code == 200
        result = response.json()
        assert "transcript" in result
        assert result["transcript"] == "भारत की राजधानी क्या है?"
        assert result["language_code"] == "hi-IN"


@pytest.mark.asyncio
async def test_api_voice_query_endpoint(override_test_voice_service):
    """Verify POST /api/v1/voice/query executes STT + RAG and returns 200 VoiceQueryResponse."""
    wav_bytes = AudioProcessor.create_dummy_wav(duration_s=1.0)
    transport = ASGITransport(app=app)

    async with AsyncClient(transport=transport, base_url="http://test") as client:
        files = {"audio": ("query.wav", wav_bytes, "audio/wav")}
        data = {"language_code": "hi-IN", "top_k": 2}
        response = await client.post("/api/v1/voice/query", files=files, data=data)

        assert response.status_code == 200
        result = response.json()
        assert "transcript" in result
        assert "rag_response" in result
        assert "latency" in result["rag_response"]
        assert result["rag_response"]["latency"]["stt_ms"] > 0.0


@pytest.mark.asyncio
async def test_api_voice_query_with_session_id(override_test_voice_service):
    """Verify POST /api/v1/voice/query correctly receives and associates session_id."""
    wav_bytes = AudioProcessor.create_dummy_wav(duration_s=0.5)
    transport = ASGITransport(app=app)
    sid = "api_voice_sess_123"

    async with AsyncClient(transport=transport, base_url="http://test") as client:
        files = {"audio": ("query.wav", wav_bytes, "audio/wav")}
        data = {"language_code": "hi-IN", "top_k": 2, "session_id": sid}
        response = await client.post("/api/v1/voice/query", files=files, data=data)

        assert response.status_code == 200
        result = response.json()
        assert result["rag_response"]["session_id"] == sid

