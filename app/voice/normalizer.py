"""EchoBase Voice Query Normalizer & Multilingual Language Detection Engine.

Implements:
- Speech filler stripping ("umm", "uhh", "bhai", "ante", "lo")
- Informal speech normalization preserving named entities, numbers, and technical terms
- Query Language & Code-Switching Detection
"""

import re
import unicodedata
from typing import Dict, Optional, Tuple


class VoiceQueryNormalizer:
    """Sanitizes voice transcriptions and detects language & code-switching."""

    # Common spoken fillers across English and Indic voice queries
    SPEECH_FILLERS = [
        r"\b(umm+|uhh+|err+|ahh+)\b",
        r"\b(please\s+tell\s+me|can\s+you\s+tell\s+me|i\s+want\s+to\s+know)\b",
        r"\b(kripya\s+bataye|mujhe\s+batao|bhai\s+ye\s+batao)\b",  # Hindi fillers
        r"\b(dayachesi\s+cheppandi|cheppandi)\b",  # Telugu fillers
        r"\b(dhayavuseidhu\s+sollunga|sollunga)\b",  # Tamil fillers
        r"\b(doya\s+kore\s+bolun)\b",  # Bengali fillers
    ]

    COMPILED_FILLERS = [re.compile(p, re.IGNORECASE) for p in SPEECH_FILLERS]

    @classmethod
    def normalize_query(cls, raw_transcript: str) -> str:
        """Normalize spoken transcript into a concise search query while preserving intent and entities."""
        if not raw_transcript:
            return ""

        text = unicodedata.normalize("NFC", raw_transcript).strip()

        # Remove repetitive filler phrases
        for pat in cls.COMPILED_FILLERS:
            text = pat.sub(" ", text)

        # Remove trailing question marks or punctuation clusters
        text = re.sub(r"[\s\?\.!।]+$", "", text)
        # Collapse multiple spaces
        text = re.sub(r"\s+", " ", text).strip()

        return text or raw_transcript.strip()

    @classmethod
    def detect_language_and_codeswitch(cls, text: str) -> Tuple[str, bool]:
        """Detect dominant language script and check for code-switching.

        Returns:
            (detected_language_code, is_code_switched)
        """
        if not text:
            return "en", False

        scripts_count: Dict[str, int] = {}
        for char in text:
            cp = ord(char)
            if 0x0900 <= cp <= 0x097F:
                scripts_count["hi"] = scripts_count.get("hi", 0) + 1
            elif 0x0980 <= cp <= 0x09FF:
                scripts_count["bn"] = scripts_count.get("bn", 0) + 1
            elif 0x0C00 <= cp <= 0x0C7F:
                scripts_count["te"] = scripts_count.get("te", 0) + 1
            elif 0x0B80 <= cp <= 0x0BFF:
                scripts_count["ta"] = scripts_count.get("ta", 0) + 1
            elif 0x0C80 <= cp <= 0x0CFF:
                scripts_count["kn"] = scripts_count.get("kn", 0) + 1
            elif 0x0D00 <= cp <= 0x0D7F:
                scripts_count["ml"] = scripts_count.get("ml", 0) + 1
            elif 0x0A80 <= cp <= 0x0AFF:
                scripts_count["gu"] = scripts_count.get("gu", 0) + 1
            elif 0x0B00 <= cp <= 0x0B7F:
                scripts_count["or"] = scripts_count.get("or", 0) + 1
            elif 0x0A00 <= cp <= 0x0A7F:
                scripts_count["pa"] = scripts_count.get("pa", 0) + 1
            elif 0x0600 <= cp <= 0x06FF:
                scripts_count["ur"] = scripts_count.get("ur", 0) + 1
            elif 0x0041 <= cp <= 0x007A or 0x0061 <= cp <= 0x007A:
                scripts_count["en"] = scripts_count.get("en", 0) + 1

        if not scripts_count:
            return "en", False

        # Sort by frequency
        sorted_scripts = sorted(scripts_count.items(), key=lambda item: item[1], reverse=True)
        dominant_lang = sorted_scripts[0][0]

        # Check code-switching (e.g. Indic script + English words)
        is_code_switched = len(sorted_scripts) > 1 and sorted_scripts[1][1] >= 3

        return dominant_lang, is_code_switched
