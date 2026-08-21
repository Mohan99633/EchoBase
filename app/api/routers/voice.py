"""EchoBase Voice Router (FastAPI Endpoints for Voice RAG & Sarvam STT Transcription)."""

from typing import Optional
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from app.core.config import Settings, get_settings
from app.core.schemas import TranscriptionResult, VoiceQueryResponse
from app.voice.audio import AudioProcessor
from app.voice.service import VoiceRAGService
from app.voice.stt import MockSTTEngine, SarvamSTTEngine
from app.api.routers.rag import get_orchestrator
from app.orchestrator.pipeline import RAGOrchestrator

router = APIRouter(prefix="/api/v1/voice", tags=["Voice"])

_global_voice_service: Optional[VoiceRAGService] = None


def get_voice_service(
    settings: Settings = Depends(get_settings),
    orchestrator: RAGOrchestrator = Depends(get_orchestrator),
) -> VoiceRAGService:
    """Retrieve or lazily instantiate VoiceRAGService singleton."""
    global _global_voice_service
    if _global_voice_service is None:
        stt_engine = (
            SarvamSTTEngine(api_key=settings.SARVAM_API_KEY)
            if settings.SARVAM_API_KEY
            else MockSTTEngine()
        )
        _global_voice_service = VoiceRAGService(
            stt_engine=stt_engine,
            orchestrator=orchestrator,
        )
    return _global_voice_service


@router.post("/transcribe", response_model=TranscriptionResult)
async def transcribe_audio(
    audio: UploadFile = File(..., description="WAV / MP3 audio recording"),
    language_code: str = Form(default="hi-IN", description="Sarvam Indic language code"),
    voice_service: VoiceRAGService = Depends(get_voice_service),
) -> TranscriptionResult:
    """Transcribe speech audio using Sarvam Indic STT."""
    audio_bytes = await audio.read()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Empty audio file provided.")
    return await voice_service.stt_engine.transcribe(audio_bytes, language_code=language_code)


@router.post("/query", response_model=VoiceQueryResponse)
async def query_voice(
    audio: UploadFile = File(..., description="WAV / MP3 audio recording"),
    language_code: str = Form(default="hi-IN", description="Sarvam Indic language code"),
    top_k: int = Form(default=3, description="Number of context chunks to retrieve"),
    session_id: Optional[str] = Form(default=None, description="Multi-turn session identifier"),
    voice_service: VoiceRAGService = Depends(get_voice_service),
) -> VoiceQueryResponse:
    """Process voice audio, transcribe via Sarvam STT, and return end-to-end RAG response with session continuity."""
    audio_bytes = await audio.read()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Empty audio file provided.")
    return await voice_service.process_voice_query(
        audio_bytes=audio_bytes,
        language_code=language_code,
        top_k=top_k,
        session_id=session_id,
    )

