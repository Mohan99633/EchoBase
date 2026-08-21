"""EchoBase Voice Query Normalization and Multilingual Code-Switching Detection Engine."""

import logging
import re
import unicodedata
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# Common Speech Disfluencies and Fillers across English and Indic Languages
VOICE_FILLERS = [
    # English fillers
    r"\b(uh+|um+|ah+|er+|like|you know|basically|actually|literally|i mean|sort of|kind of)\b",
    r"\b(please tell me|can you tell me|tell me about|what is meant by|give me info on)\b",
    # Hindi / Urdu fillers
    r"\b(मतलब|यानी|अरे|सुनो|बताओ|बताइए|मुझे जानना है|क्या आप बता सकते हैं)\b",
    r"\b(مطلب|یعنی|ارے|سنو|بتائیے|مجھے جاننا ہے)\b",
    # Telugu fillers
    r"\b(అంటే|చెప్పండి|నాకు చెప్పండి|గురించి చెప్పండి)\b",
    # Tamil fillers
    r"\b(அதாவது|சொல்லுங்க|பற்றி சொல்லுங்க)\b",
    # Bengali fillers
    r"\b(মানে|বলুন|আমাকে বলুন|সম্পর্কে বলুন)\b",
    # Marathi fillers
    r"\b(म्हणजे|सांगा|मला सांगा|बद्दल सांगा)\b",
]

COMPILED_FILLERS = [re.compile(p, re.IGNORECASE) for p in VOICE_FILLERS]

# Code-switching keywords indicating source intent
CODE_SWITCH_MARKERS = {
    "te": [r"\bante\s+enti\b", r"\blo\b", r"\bgurinchi\b", r"\bcheppandi\b", r"\benti\b", r"\bevaru\b", r"\beppudu\b"],
    "ta": [r"\bendraal\s+enna\b", r"\benna\b", r"\byaar\b", r"\beppadi\b", r"\bsollunga\b"],
    "hi": [r"\bkya\s+hai\b", r"\bkaun\s+hai\b", r"\bkahan\s+hai\b", r"\bkaise\b", r"\bbatao\b", r"\bbataiye\b"],
    "bn": [r"\bki\b", r"\bke\b", r"\bkothay\b", r"\bkibhabe\b", r"\bbolun\b"],
    "mr": [r"\bkay\s+aahe\b", r"\bkon\s+aahe\b", r"\bkasa\b", r"\bsanga\b"],
    "kn": [r"\bandre\s+enu\b", r"\byaru\b", r"\bhege\b", r"\bheli\b"],
    "ml": [r"\bennaal\s+enthaanu\b", r"\baaranu\b", r"\benganeya\b", r"\bparayoo\b"],
}


class VoiceQueryNormalizer:
    """Normalizes voice transcriptions and detects language & code-switching."""

    @staticmethod
    def normalize_voice_query(transcript: str) -> str:
        """Strip speech disfluencies, stuttering, and filler phrases without altering core entities."""
        if not transcript or not transcript.strip():
            return ""

        text = transcript.strip()

        # 1. Unicode normalization
        text = unicodedata.normalize("NFC", text)

        # 2. Remove repeated consecutive stuttering words (e.g. "what what is" -> "what is")
        text = re.sub(r"\b(\w+)(?:\s+\1\b)+", r"\1", text, flags=re.IGNORECASE)

        # 3. Clean common conversational filler prefixes
        cleaned = text
        for pat in COMPILED_FILLERS:
            cleaned = pat.sub(" ", cleaned)

        # 4. Clean extra spaces
        cleaned = re.sub(r"\s+", " ", cleaned).strip()

        # If normalization stripped everything, preserve original trimmed query
        if not cleaned or len(cleaned) < 2:
            return text.strip()

        return cleaned

    @staticmethod
    def detect_language(query: str, default_lang: str = "en") -> str:
        """Detect query language with Indic script ranges and Latin code-switching heuristics."""
        if not query:
            return default_lang

        # 1. Check Unicode script character distributions
        script_counts = {
            "hi": 0,  # Devanagari (Hindi/Marathi/Nepali/Sanskrit)
            "bn": 0,  # Bengali / Assamese
            "te": 0,  # Telugu
            "ta": 0,  # Tamil
            "kn": 0,  # Kannada
            "ml": 0,  # Malayalam
            "gu": 0,  # Gujarati
            "pa": 0,  # Gurmukhi
            "or": 0,  # Odia
            "ur": 0,  # Perso-Arabic / Urdu
            "en": 0,  # Latin
        }

        for ch in query:
            cp = ord(ch)
            if 0x0900 <= cp <= 0x097F:
                script_counts["hi"] += 1
            elif 0x0980 <= cp <= 0x09FF:
                script_counts["bn"] += 1
            elif 0x0C00 <= cp <= 0x0C7F:
                script_counts["te"] += 1
            elif 0x0B80 <= cp <= 0x0BFF:
                script_counts["ta"] += 1
            elif 0x0C80 <= cp <= 0x0CFF:
                script_counts["kn"] += 1
            elif 0x0D00 <= cp <= 0x0D7F:
                script_counts["ml"] += 1
            elif 0x0A80 <= cp <= 0x0AFF:
                script_counts["gu"] += 1
            elif 0x0A00 <= cp <= 0x0A7F:
                script_counts["pa"] += 1
            elif 0x0B00 <= cp <= 0x0B7F:
                script_counts["or"] += 1
            elif 0x0600 <= cp <= 0x06FF:
                script_counts["ur"] += 1
            elif (0x0041 <= cp <= 0x005A) or (0x0061 <= cp <= 0x007A):
                script_counts["en"] += 1

        # Non-Latin script dominance
        non_latin = {k: v for k, v in script_counts.items() if k != "en" and v > 0}
        if non_latin:
            top_script = max(non_latin.items(), key=lambda item: item[1])
            if top_script[1] >= 2:
                return top_script[0]

        # 2. Code-Switching Heuristics for Latin Script (e.g. "machine learning ante enti?")
        query_lower = query.lower()
        for lang_code, patterns in CODE_SWITCH_MARKERS.items():
            for pat in patterns:
                if re.search(pat, query_lower):
                    return lang_code

        # 3. Default to English if Latin characters dominant
        if script_counts["en"] > 0:
            return "en"

        return default_lang
