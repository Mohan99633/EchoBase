"""EchoBase Query Intent, Freshness, and Time-Sensitivity Classifier."""

import re
from typing import Literal, Tuple


class QueryClassifier:
    """Classifies user queries into Greeting, Time-Sensitive (Fresh Web), or General Knowledge domains."""

    TIME_SENSITIVE_KEYWORDS = {
        "en": [
            "today",
            "latest",
            "recent",
            "current",
            "news",
            "weather",
            "live",
            "price",
            "stock",
            "updates",
            "this week",
            "this month",
            "2026",
            "who won",
            "match score",
            "now",
            "breaking",
        ],
        "hi": [
            "आज",
            "ताज़ा",
            "ताजा",
            "हाल ही में",
            "समाचार",
            "खबर",
            "मौसम",
            "लाइव",
            "कीमत",
            "भाव",
            "वर्तमान",
            "अपडेट",
        ],
        "te": [
            "ఈరోజు",
            "తాజా",
            "వార్తలు",
            "వాతావరణం",
            "లైవ్",
            "ధర",
            "ప్రస్తుత",
            "ఈ వారం",
        ],
        "ta": [
            "இன்று",
            "சமீபத்திய",
            "செய்திகள்",
            "வானிலை",
            "நேரலை",
            "விலை",
            "தற்போதைய",
        ],
        "bn": [
            "আজ",
            "সাম্প্রতিক",
            "খবর",
            "সংবাদ",
            "আবহাওয়া",
            "বর্তমান",
            "তাজা",
        ],
        "mr": [
            "आज",
            "ताज्या",
            "बातम्या",
            "हवामान",
            "सध्याचे",
            "चालू",
            "भाव",
        ],
        "kn": [
            "ಇಂದು",
            "ಇತ್ತೀಚಿನ",
            "ಸುದ್ದಿ",
            "ಹವಾಮಾನ",
            "ಪ್ರಸ್ತುತ",
            "ಬೆಲೆ",
        ],
        "ml": [
            "ഇന്ന്",
            "ഏറ്റവും പുതിയ",
            "വാർത്തകൾ",
            "കാലാവസ്ഥ",
            "നിലവിലെ",
        ],
        "gu": [
            "આજે",
            "તાજા",
            "સમાચાર",
            "હવામાન",
            "વર્તમાન",
            "ભાવ",
        ],
        "pa": [
            "ਅੱਜ",
            "ਤਾਜ਼ਾ",
            "ਖ਼ਬਰਾਂ",
            "ਮੌਸਮ",
            "ਮੌਜੂਦਾ",
        ],
        "ur": [
            "آج",
            "تازہ ترین",
            "خبریں",
            "موسم",
            "موجودہ",
            "قیمت",
        ],
    }

    GREETING_PATTERNS = [
        r"^(hi|hello|hey|namaste|vanakkam|namaskaram|namaskara|kem cho|keman acho|nomoshkar|sasriakal|salam|aadab)(?:\b|\s|[,.!?]|$)",
        r"^(how are you|who are you|what can you do|good morning|good evening|good afternoon)(?:\b|\s|[,.!?]|$)",
        r"^(నమస్కారం|నమస్తే|ఎలా ఉన్నారు|మీరు ఎవరు|హలో|హాయ్)(?:\s|[,.!?।]|$)",
        r"^(नमस्ते|नमस्कार|कैसे हो|आप कौन हैं|सुप्रभात|प्रणाम)(?:\s|[,.!?।]|$)",
        r"^(வணக்கம்|எப்படி இருக்கிறீர்கள்|நீங்கள் யார்)(?:\s|[,.!?।]|$)",
        r"^(নমস্কার|কেমন আছেন|আপনি কে|হ্যালো)(?:\s|[,.!?।]|$)",
    ]

    @classmethod
    def classify(
        cls, query: str, language: str = "en"
    ) -> Tuple[Literal["GREETING", "TIME_SENSITIVE", "KNOWLEDGE", "PROJECT_DOCS"], str]:
        """Determine routing strategy for query.

        Returns:
            (classification, rationale)
        """
        q_clean = query.strip()
        q_lower = q_clean.lower()

        # 1. Greeting Check
        for pattern in cls.GREETING_PATTERNS:
            if re.search(pattern, q_lower, re.IGNORECASE) or re.search(pattern, q_clean):
                return "GREETING", "Conversational greeting detected"

        # 2. Time-Sensitive / Fresh Web Check
        # Check universal keywords
        if any(kw in q_lower for kw in cls.TIME_SENSITIVE_KEYWORDS.get("en", [])):
            return "TIME_SENSITIVE", "Query contains time-sensitive or real-time indicators"

        # Check language-specific keywords
        lang_kws = cls.TIME_SENSITIVE_KEYWORDS.get(language, [])
        if any(kw in q_clean for kw in lang_kws):
            return "TIME_SENSITIVE", f"Query contains {language}-specific real-time indicators"

        # Check year 2025/2026+ queries
        if re.search(r"\b(2025|2026|2027)\b", q_clean):
            return "TIME_SENSITIVE", "Query references current or future year"

        # 3. Default to Standard Factual Knowledge Retrieval
        return "KNOWLEDGE", "Standard knowledge query suited for local hybrid retrieval"
