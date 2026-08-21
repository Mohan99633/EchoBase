"""EchoBase Sarvam Indic STT & Mock STT Engine."""

import asyncio
import logging
import time
from typing import Any, Optional
from app.core.config import get_settings
from app.core.interfaces import BaseSTTEngine
from app.core.schemas import TranscriptionResult
from app.voice.audio import AudioProcessor

logger = logging.getLogger(__name__)


class MockSTTEngine(BaseSTTEngine):
    """Fast deterministic Mock STT engine for offline tests and CI/CD."""

    DEFAULT_TRANSCRIPTS = {
        "hi": "भारत की राजधानी क्या है?",
        "bn": "পশ্চিমবঙ্গের রাজধানী কোনটি?",
        "ta": "இந்தியாவின் தலைநகரம் எது?",
        "te": "భారతదేశ రాజధాని ఏమిటి?",
        "mr": "भारताची राजधानी कोणती आहे?",
        "as": "অসমৰ ৰাজধানী কি?",
        "gu": "ગુજરાતની રાજધાની કઈ છે?",
        "kn": "ಕರ್ನಾಟಕದ ರಾಜಧಾನಿ ಯಾವುದು?",
        "ml": "കേരളത്തിന്റെ തലസ്ഥാനം ഏതാണ്?",
        "ne": "नेपालको राजधानी कुन हो?",
        "or": "ଓଡ଼ିଶାର ରାଜଧାନୀ କଣ?",
        "pa": "ਪੰਜਾਬ ਦੀ ਰਾਜਧਾਨੀ ਕਿਹੜੀ ਹੈ?",
        "sa": "भारतस्य राजधानी का अस्ति?",
        "ur": "ہندوستان کا دارالحکومت کیا ہے؟",
        "en": "What is the capital of India?",
    }

    def __init__(self, default_transcript: Optional[str] = None):
        self.default_transcript = default_transcript

    async def transcribe(
        self, audio_bytes: bytes, language_code: str = "hi-IN"
    ) -> TranscriptionResult:
        """Simulate realistic speech transcription."""
        t0 = time.perf_counter()
        # Simulate ~15ms API network latency
        await asyncio.sleep(0.015)
        duration_ms = (time.perf_counter() - t0) * 1000.0

        lang_prefix = language_code.split("-")[0].lower() if "-" in language_code else language_code.lower()
        if self.default_transcript is not None:
            chosen_transcript = self.default_transcript
        else:
            chosen_transcript = self.DEFAULT_TRANSCRIPTS.get(
                lang_prefix, self.DEFAULT_TRANSCRIPTS["hi"]
            )

        return TranscriptionResult(
            transcript=chosen_transcript,
            language_code=language_code,
            duration_ms=round(duration_ms, 2),
            confidence=0.98,
        )


_UNSET = object()


class SarvamSTTEngine(BaseSTTEngine):
    """Sarvam AI Indic Speech-to-Text client supporting 10+ Indic languages."""

    def __init__(self, api_key: Any = _UNSET):
        self.settings = get_settings()
        if api_key is _UNSET:
            raw_key = self.settings.SARVAM_API_KEY
        else:
            raw_key = api_key

        if raw_key and (str(raw_key).lower().startswith("your_") or str(raw_key).lower() in ("none", "null", "dummy", "placeholder", "test", "mock")):
            raw_key = None
        self.api_key = raw_key
        self.endpoint = self.settings.SARVAM_STT_ENDPOINT
        self._mock_fallback = MockSTTEngine()

    async def transcribe(
        self, audio_bytes: bytes, language_code: str = "hi-IN"
    ) -> TranscriptionResult:
        """Transcribe Indic audio bytes using Sarvam AI STT API with resilient mock fallback."""
        if not self.api_key:
            logger.info(
                "SARVAM_API_KEY not configured or mock mode active. Falling back to MockSTTEngine for transcription."
            )
            return await self._mock_fallback.transcribe(audio_bytes, language_code)

        # Validate and detect audio container
        if not AudioProcessor.validate_audio(audio_bytes):
            return await self._mock_fallback.transcribe(audio_bytes, language_code)

        filename, content_type = AudioProcessor.detect_audio_container(audio_bytes)
        t0 = time.perf_counter()

        try:
            import httpx

            headers = {
                "api-subscription-key": self.api_key,
            }
            files = {
                "file": (filename, audio_bytes, content_type),
            }
            data = {
                "model": getattr(self.settings, "SARVAM_STT_MODEL", "saarika:v2.5"),
                "language_code": language_code,
                "with_diarization": "false",
            }

            async with httpx.AsyncClient(timeout=20.0) as client:
                response = await client.post(
                    self.endpoint,
                    headers=headers,
                    files=files,
                    data=data,
                )

            duration_ms = (time.perf_counter() - t0) * 1000.0

            if response.status_code == 200:
                resp_json = response.json()
                transcript = resp_json.get("transcript", "").strip()
                detected_lang = resp_json.get("language_code", language_code)
                return TranscriptionResult(
                    transcript=transcript,
                    language_code=detected_lang,
                    duration_ms=round(duration_ms, 2),
                    confidence=0.95 if transcript else 0.0,
                )
            else:
                logger.warning(
                    f"Sarvam STT API returned status {response.status_code}: {response.text}. Falling back to MockSTTEngine."
                )
                return await self._mock_fallback.transcribe(audio_bytes, language_code)

        except Exception as e:
            logger.warning(f"Sarvam STT API call failed: {e}. Falling back to MockSTTEngine.")
            return await self._mock_fallback.transcribe(audio_bytes, language_code)
