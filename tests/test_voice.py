"""Tests for EchoBase Audio Processing, STT Engine, and Voice RAG Service (Phase 8)."""

import pytest
from app.core.schemas import VoiceQueryResponse
from app.indexing.bm25_index import BM25Index
from app.indexing.embeddings import MockEmbedder
from app.indexing.vector_store import QdrantVectorStore
from app.llm.generator import MockLLMGenerator
from app.orchestrator.pipeline import RAGOrchestrator
from app.retrieval.reranker import MockReranker
from app.retrieval.service import HybridRetrievalService
from app.voice.audio import AudioProcessor
from app.voice.service import VoiceRAGService
from app.voice.stt import MockSTTEngine, SarvamSTTEngine


def test_audio_processor_wav_synthesis_and_validation():
    """Verify AudioProcessor creates valid 16kHz mono WAV audio."""
    wav_bytes = AudioProcessor.create_dummy_wav(duration_s=0.5, sample_rate=16000)
    assert len(wav_bytes) > 44
    assert AudioProcessor.validate_wav(wav_bytes) is True

    duration = AudioProcessor.calculate_duration_ms(wav_bytes)
    assert 480.0 <= duration <= 520.0


def test_audio_processor_rms_and_silence_trimming():
    """Verify RMS energy calculation and silence trimming."""
    wav_bytes = AudioProcessor.create_dummy_wav(duration_s=1.0)
    rms = AudioProcessor.calculate_rms(wav_bytes)
    assert rms > 0.0

    trimmed = AudioProcessor.trim_silence(wav_bytes)
    assert len(trimmed) > 0
    assert AudioProcessor.validate_wav(trimmed) is True


def test_audio_processor_base64_conversion():
    """Verify Base64 encoding and lossless decoding."""
    original_bytes = AudioProcessor.create_dummy_wav(duration_s=0.2)
    b64_str = AudioProcessor.encode_base64(original_bytes)
    assert isinstance(b64_str, str)
    decoded_bytes = AudioProcessor.decode_base64(b64_str)
    assert decoded_bytes == original_bytes


@pytest.mark.asyncio
async def test_mock_stt_transcription():
    """Verify MockSTTEngine generates transcription result with latency."""
    engine = MockSTTEngine(default_transcript="भारत की राजधानी क्या है?")
    wav_bytes = AudioProcessor.create_dummy_wav(duration_s=1.0)

    result = await engine.transcribe(wav_bytes, language_code="hi-IN")
    assert result.transcript == "भारत की राजधानी क्या है?"
    assert result.language_code == "hi-IN"
    assert result.duration_ms > 0.0
    assert result.confidence > 0.90


@pytest.mark.asyncio
async def test_sarvam_stt_fallback_when_no_api_key():
    """Verify SarvamSTTEngine falls back gracefully to mock transcription when no API key."""
    engine = SarvamSTTEngine(api_key=None)
    wav_bytes = AudioProcessor.create_dummy_wav(duration_s=0.5)

    result = await engine.transcribe(wav_bytes, language_code="hi-IN")
    assert len(result.transcript) > 0
    assert result.duration_ms > 0.0


@pytest.mark.asyncio
async def test_voice_rag_service_end_to_end():
    """Verify VoiceRAGService orchestrates Audio -> STT -> RAG Pipeline -> VoiceQueryResponse."""
    embedder = MockEmbedder()
    store = QdrantVectorStore(collection_name="test_voice_mem", in_memory=True)
    bm25 = BM25Index()

    retrieval_svc = HybridRetrievalService(
        embedder=embedder,
        vector_store=store,
        lexical_index=bm25,
        reranker=MockReranker(),
    )
    generator = MockLLMGenerator()
    orchestrator = RAGOrchestrator(
        retrieval_service=retrieval_svc,
        generator=generator,
    )
    stt_engine = MockSTTEngine(default_transcript="भारत की राजधानी क्या है?")

    voice_svc = VoiceRAGService(
        stt_engine=stt_engine,
        orchestrator=orchestrator,
    )

    wav_bytes = AudioProcessor.create_dummy_wav(duration_s=1.0)
    response = await voice_svc.process_voice_query(
        audio_bytes=wav_bytes,
        language_code="hi-IN",
    )

    assert isinstance(response, VoiceQueryResponse)
    assert response.transcript == "भारत की राजधानी क्या है?"
    assert "नई दिल्ली" in response.rag_response.answer
    assert response.rag_response.latency.stt_ms > 0.0
    assert response.rag_response.latency.total_pipeline_ms >= response.rag_response.latency.stt_ms


@pytest.mark.asyncio
async def test_voice_rag_service_silence_handling():
    """Verify VoiceRAGService gracefully handles empty speech / silence."""
    embedder = MockEmbedder()
    store = QdrantVectorStore(collection_name="test_voice_silence_mem", in_memory=True)
    bm25 = BM25Index()
    retrieval_svc = HybridRetrievalService(
        embedder=embedder,
        vector_store=store,
        lexical_index=bm25,
        reranker=MockReranker(),
    )
    generator = MockLLMGenerator()
    orchestrator = RAGOrchestrator(
        retrieval_service=retrieval_svc,
        generator=generator,
    )
    stt_engine = MockSTTEngine(default_transcript="")
    voice_svc = VoiceRAGService(stt_engine=stt_engine, orchestrator=orchestrator)

    wav_bytes = AudioProcessor.create_dummy_wav(duration_s=1.0)
    response = await voice_svc.process_voice_query(
        audio_bytes=wav_bytes,
        language_code="en-IN",
    )

    assert response.rag_response.status == "no_result"
    assert "No speech detected" in response.rag_response.answer


def test_voice_query_normalizer():
    """Verify VoiceQueryNormalizer removes speech fillers and normalizes whitespace."""
    from app.voice.normalizer import VoiceQueryNormalizer

    raw = "umm please tell me what is the capital of India??"
    normalized = VoiceQueryNormalizer.normalize_query(raw)
    assert "umm" not in normalized.lower()
    assert "please tell me" not in normalized.lower()
    assert "what is the capital of india" in normalized.lower()
