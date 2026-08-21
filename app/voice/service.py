"""EchoBase Voice RAG Pipeline Service (Audio -> STT -> RAG)."""

import logging
from typing import Any, Optional
from app.core.config import get_settings
from app.core.interfaces import BaseSTTEngine
from app.core.schemas import QueryRequest, VoiceQueryResponse
from app.voice.audio import AudioProcessor
from app.voice.stt import MockSTTEngine, SarvamSTTEngine

logger = logging.getLogger(__name__)


class VoiceRAGService:
    """Orchestrates end-to-end Voice RAG: Audio In -> Sarvam STT -> RAG Pipeline -> Response."""

    def __init__(
        self,
        stt_engine: Optional[BaseSTTEngine] = None,
        orchestrator: Optional[Any] = None,
    ):
        self.settings = get_settings()
        self.stt_engine = stt_engine or (
            SarvamSTTEngine() if self.settings.SARVAM_API_KEY else MockSTTEngine()
        )
        if orchestrator is not None:
            self.orchestrator = orchestrator
        else:
            from app.orchestrator.pipeline import RAGOrchestrator
            self.orchestrator = RAGOrchestrator()

    async def process_voice_query(
        self,
        audio_bytes: bytes,
        language_code: str = "hi-IN",
        top_k: int = 3,
        session_id: Optional[str] = None,
    ) -> VoiceQueryResponse:
        """Transcribe speech audio and execute RAG pipeline with full latency accounting and session continuity."""
        # 1. Normalize and trim silence
        cleaned_audio = AudioProcessor.trim_silence(audio_bytes)

        # 2. STT Transcription
        transcription = await self.stt_engine.transcribe(
            cleaned_audio, language_code=language_code
        )

        # 3. Extract 2-letter language code for Indic RAG
        lang_short = language_code.split("-")[0] if "-" in language_code else language_code

        # 4. Handle No-Speech / Silence Detected
        if not transcription.transcript or not transcription.transcript.strip():
            from app.core.schemas import QueryResponse, ValidationResult, LatencyBreakdown
            no_speech_messages = {
                "te": "ఎటువంటి మాటలు గుర్తించబడలేదు. దయచేసి మైక్రోఫోన్‌లో స్పష్టంగా మాట్లాడండి.",
                "hi": "कोई आवाज़ पहचानी नहीं गई। कृपया माइक्रोफ़ोन में स्पष्ट रूप से बोलें।",
                "ta": "பேச்சு எதுவும் கண்டறியப்படவில்லை. தயவுசெய்து மைக்ரோஃபோனில் தெளிவாகப் பேசுங்கள்.",
                "bn": "কোনো কথা সনাক্ত করা যায়নি। অনুগ্রহ করে মাইক্রোফোনে স্পষ্টভাবে কথা বলুন।",
                "mr": "कोणताही आवाज ओळखला गेला नाही. कृपया मायक्रोफोनमध्ये स्पष्टपणे बोला.",
                "kn": "ಯಾವುದೇ ಧ್ವನಿ ಪತ್ತೆಯಾಗಿಲ್ಲ. ದಯವಿಟ್ಟು ಮೈಕ್ರೊಫೋನ್‌ನಲ್ಲಿ ಸ್ಪಷ್ಟವಾಗಿ ಮಾತನಾಡಿ.",
                "ml": "ശബ്ദമൊന്നും തിരിച്ചറിഞ്ഞില്ല. ദയവായി മൈക്രോഫോണിൽ വ്യക്തമായി സംസാരിക്കുക.",
                "gu": "કોઈ અવાજ ઓળખાયો નથી. કૃપા કરીને માઇક્રોફોનમાં સ્પષ્ટપણે બોલો.",
                "pa": "ਕੋਈ ਆਵਾਜ਼ ਨਹੀਂ ਪਛਾਣੀ ਗਈ। ਕਿਰਪਾ ਕਰਕੇ ਮਾਈਕ੍ਰੋਫੋਨ ਵਿੱਚ ਸਾਫ਼ ਬੋਲੋ।",
                "or": "କୌଣସି କଥା ଚିହ୍ନଟ ହୋଇପାରିଲା ନାହିଁ। ଦୟାକରି ମାଇକ୍ରୋଫୋନରେ ସ୍ପଷ୍ଟ ଭାବରେ କୁହନ୍ତୁ।",
                "en": "No speech detected. Please speak clearly into your microphone.",
            }
            empty_msg = no_speech_messages.get(lang_short, no_speech_messages["en"])

            rag_response = QueryResponse(
                query="[No speech detected]",
                answer=empty_msg,
                language=lang_short,
                retrieved_chunks=[],
                grounding=ValidationResult(
                    is_grounded=True,
                    grounding_score=1.0,
                    confidence=1.0,
                    rationale="Empty audio input notification.",
                ),
                latency=LatencyBreakdown(
                    stt_ms=transcription.duration_ms,
                    total_pipeline_ms=transcription.duration_ms,
                    met_budget=True,
                ),
                status="no_result",
                session_id=session_id,
            )
            return VoiceQueryResponse(
                transcript="[ధ్వని గుర్తించబడలేదు / No speech detected]",
                detected_language=language_code,
                rag_response=rag_response,
            )

        # 5. Execute RAG Query with session ID
        request = QueryRequest(
            query=transcription.transcript,
            language=lang_short,
            top_k=top_k,
            session_id=session_id,
        )
        rag_response = await self.orchestrator.query(request)

        # 6. Account for STT duration in total pipeline latency breakdown
        rag_response.latency.stt_ms = transcription.duration_ms
        rag_response.latency.total_pipeline_ms += transcription.duration_ms
        rag_response.latency.met_budget = (
            rag_response.latency.total_pipeline_ms <= self.settings.LATENCY_BUDGET_TOTAL_MS
        )

        return VoiceQueryResponse(
            transcript=transcription.transcript,
            detected_language=transcription.language_code,
            rag_response=rag_response,
        )
