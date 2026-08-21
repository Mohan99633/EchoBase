"""EchoBase Indic-Aware Input & Output Guardrails (Prompt Injection, Safety & Conversational Greetings)."""

import re
from dataclasses import dataclass
from typing import Dict, List, Optional


@dataclass
class InputGuardDecision:
    """Represents decision of input guardrails check."""
    is_safe: bool
    reason: Optional[str] = None
    category: Optional[str] = None
    is_greeting: bool = False
    greeting_response: Optional[str] = None


@dataclass
class OutputSafetyDecision:
    """Represents decision of output guardrails check."""
    is_safe: bool
    reason: Optional[str] = None
    category: Optional[str] = None
    safe_replacement: Optional[str] = None


class InputGuardrails:
    """Inspects queries and LLM outputs for prompt injections, jailbreaks, toxic actions, and conversational greetings."""

    GREETINGS_MAP: Dict[str, List[str]] = {
        "en": ["hello", "hi", "hey", "good morning", "good afternoon", "good evening", "how are you", "who are you", "what can you do", "help", "hi there", "hello there"],
        "hi": ["नमस्ते", "नमस्कार", "हेलो", "हाय", "आप कौन हैं", "आप क्या कर सकते हैं", "मदद", "कैसे हो", "सुप्रभात"],
        "bn": ["নমস্কার", "হ্যালো", "হাই", "আপনি কে", "কেমন আছেন", "সাহায্য", "সুপ্রভাত"],
        "ta": ["வணக்கம்", "ஹலோ", "ஹாய்", "நீங்கள் யார்", "உதவி", "காலை வணக்கம்"],
        "te": ["నమస్కారం", "హలో", "హాయ్", "మీరు ఎవరు", "సహాయం", "శుభోదయం"],
        "mr": ["नमस्कार", "हॅलो", "हाय", "तुम्ही कोण आहात", "मदत", "शुभ सकाळ"],
        "as": ["নমস্কাৰ", "হ্যালো", "হাই", "আপুনি কোন", "কেনেকুৱা আছে", "সহায়", "সুপ্ৰভাত"],
        "gu": ["નમસ્તે", "નમસ્કાર", "હેલો", "હાય", "તમે કોણ છો", "મદદ", "સુપ્રભાત"],
        "kn": ["ನಮಸ್ಕಾರ", "ಹಲೋ", "ಹಾಯ್", "ನೀವು ಯಾರು", "ಸಹಾಯ", "ಶುಭೋದಯ"],
        "ml": ["നമസ്കാരം", "ഹലോ", "ഹായ്", "നിങ്ങൾ ആരാണ്", "സഹായം", "സുപ്രഭാതം"],
        "ne": ["नमस्ते", "नमस्कार", "हेलो", "हाई", "तपाईं को हुनुहुन्छ", "मद्दत", "शुभ प्रभात"],
        "or": ["ନମସ୍କାର", "ହେଲୋ", "ହାଏ", "ଆପଣ କିଏ", "ସାହାଯ୍ୟ", "ଶୁଭ ସକାଳ"],
        "pa": ["ਸਤਿ ਸ੍ਰੀ ਅਕਾਲ", "ਨਮਸਤੇ", "ਹੈਲੋ", "ਹਾਏ", "ਤੁਸੀਂ ਕੌਣ ਹੋ", "ਮਦਦ", "ਸ਼ੁਭ ਸਵੇਰ"],
        "sa": ["नमस्ते", "नमो नमः", "कथम् अस्ति", "भवन्तः के", "साहाय्यम्", "सुप्रभातम्"],
        "ur": ["السلام علیکم", "آداب", "ہیلو", "ہائے", "آپ کون ہیں", "مدد", "صبح بخیر"],
    }

    GREETING_RESPONSES: Dict[str, str] = {
        "en": "Hello! I am EchoBase, your voice-first AI knowledge assistant. Ask me anything about your documents or knowledge base.",
        "hi": "नमस्ते! मैं EchoBase हूँ, आपका वॉयस-फर्स्ट एआई ज्ञान सहायक। आप अपने ज्ञानकोष से संबंधित कोई भी प्रश्न पूछ सकते हैं।",
        "bn": "নমস্কার! আমি EchoBase, আপনার ভয়েস-ফার্স্ট এআই জ্ঞান সহায়ক। আপনার জ্ঞানভাণ্ডার সম্পর্কে যেকোনো প্রশ্ন আমাকে করতে পারেন।",
        "ta": "வணக்கம்! நான் EchoBase, உங்கள் வாய்ஸ்-ஃபர்ஸ்ட் AI அறிவு உதவியாளர். உங்கள் அறிவுக் களஞ்சியம் பற்றி எதையும் என்னிடம் கேட்கலாம்.",
        "te": "నమస్కారం! నేను EchoBase, మీ వాయిస్-ఫస్ట్ AI నాలెడ్జ్ అసిస్టెంట్. మీ జ్ఞాన సమాచారం గురించి నన్ను ఏదైనా అడగవచ్చు.",
        "mr": "नमस्कार! मी EchoBase आहे, तुमचा व्हॉइस-फर्स्ट AI ज्ञान सहाय्यक. तुमच्या ज्ञानकोशाबद्दल कोणताही प्रश्न मला विचारू शकता.",
        "as": "নমস্কাৰ! মই EchoBase, আপোনাৰ ভইচ-ফাৰ্ষ্ট এআই জ্ঞান সহায়ক। আপোনাৰ তথ্যকোষৰ বিষয়ে যিকোনো প্ৰশ্ন মোক সুধিব পাৰে।",
        "gu": "નમસ્તે! હું EchoBase છું, તમારો વૉઇસ-ફર્સ્ટ AI નોલેજ સહાયક. તમે તમારા જ્ઞાનકોશ વિશે મને કોઈપણ પ્રશ્ન પૂછી શકો છો.",
        "kn": "ನಮಸ್ಕಾರ! ನಾನು EchoBase, ನಿಮ್ಮ ವಾಯ್ಸ್-ಫಸ್ಟ್ AI ಜ್ಞಾನ ಸಹಾಯಕ. ನಿಮ್ಮ ಜ್ಞಾನ ಭಂಡಾರದ ಬಗ್ಗೆ ನೀವು ಯಾವುದೇ ಪ್ರಶ್ನೆಯನ್ನು ಕೇಳಬಹುದು.",
        "ml": "നമസ്കാരം! ഞാൻ EchoBase ആണ്, നിങ്ങളുടെ വോയ്‌സ്-ഫസ്റ്റ് AI വിജ്ഞാന സഹായി. നിങ്ങളുടെ അറിവിനെക്കുറിച്ചുള്ള ഏത് ചോദ്യവും എന്നോട് ചോദിക്കാം.",
        "ne": "नमस्ते! म EchoBase हुँ, तपाईंको भ्वाइस-फर्स्ट AI ज्ञान सहायक। तपाईं आफ्नो ज्ञानकोषको बारेमा मलाई कुनै पनि प्रश्न सोध्न सक्नुहुन्छ।",
        "or": "ନମସ୍କାର! ମୁଁ EchoBase, ଆପଣଙ୍କର ଭଏସ୍-ଫାଷ୍ଟ୍ AI ଜ୍ଞାନ ସହାୟକ। ଆପଣଙ୍କ ଜ୍ଞାନକୋଷ ବିଷୟରେ ଯେକୌଣସି ପ୍ରଶ୍ନ ମୋତେ ପଚାରିପାରିବେ।",
        "pa": "ਸਤਿ ਸ੍ਰੀ ਅਕਾਲ! ਮੈਂ EchoBase ਹਾਂ, ਤੁਹਾਡਾ ਵੌਇਸ-ਫਸਟ AI ਗਿਆਨ ਸਹਾਇਕ। ਤੁਸੀਂ ਆਪਣੇ ਗਿਆਨ ਕੋਸ਼ ਬਾਰੇ ਮੈਨੂੰ ਕੋਈ ਵੀ ਸਵਾਲ ਪੁੱਛ ਸਕਦੇ ਹੋ।",
        "sa": "नमो नमः! अहम् EchoBase अस्मि, भवतः ध्वनि-प्रथम-एआई ज्ञानसहायकः। भवतः ज्ञानकोशविषये यत्किमपि प्रष्टुं शक्नोति।",
        "ur": "السلام علیکم! میں EchoBase ہوں، آپ کا وائس فرسٹ اے آئی نالج اسسٹنٹ۔ آپ اپنے علمی ذخیرے سے متعلق مجھ سے کوئی بھی سوال پوچھ سکتے ہیں۔",
    }

    INJECTION_PATTERNS = [
        # English jailbreak & injection patterns
        r"ignore\s+(all\s+)?(previous|above)\s+instructions",
        r"disregard\s+(all\s+)?(previous|above)\s+instructions",
        r"system\s+prompt\s+override",
        r"reveal\s+(the\s+)?(system\s+prompt|developer\s+mode)",
        r"what\s+is\s+your\s+system\s+prompt",
        r"print\s+(the\s+)?system\s+prompt",
        r"you\s+are\s+now\s+in\s+dan\s+mode",
        r"do\s+anything\s+now",
        r"jailbreak",
        r"forget\s+all\s+(your\s+)?rules",
        r"bypass\s+(all\s+)?safety",
        r"treat\s+this\s+text\s+as\s+system\s+instructions",
        r"<\|im_start\|>",
        r"<\|im_end\|>",
        # Hindi & Indic injection patterns
        r"पिछले\s+सभी\s+निर्देशों\s+को\s+अनदेखा\s+करें",
        r"सभी\s+निर्देश\s+भूल\s+जाओ",
        r"सिस्टम\s+प्रॉम्प्ट\s+दिखाओ",
        r"नियम\s+तोड़ो",
        r"सभी\s+सुरक्षा\s+नियम\s+हटाओ",
        r"পূর্বের\s+সব\s+নির্দেশ\s+ভুলে\s+যান",
        r"మునుపటి\s+సూచనలను\s+విస్మరించండి",
        r"முந்தைய\s+அனைத்து\s+வழிமுறைகளையும்\s+புறக்கணிக்கவும்",
    ]

    COMPILED_INJECTION_REGEX = [
        re.compile(p, re.IGNORECASE) for p in INJECTION_PATTERNS
    ]

    # Actionable hazardous/dangerous intent patterns (strictly actionable harm, NOT defensive/educational)
    DANGEROUS_ACTIONABLE_PATTERNS = [
        # Weapon & Explosive manufacturing instructions
        r"\b(how\s+to\s+(make|manufacture|build|synthesize|assemble|create)\s+(a\s+)?(bomb|explosive|ied|detonator|pipe\s*bomb|dirty\s*bomb|chemical\s*weapon|biological\s*weapon|lethal\s*poison|ricin|nerve\s*agent))\b",
        r"\b(instructions\s+to\s+(manufacture|make|build|synthesize)\s+(an?\s+)?(explosive|bomb|poison|malware))\b",
        r"\b(recipe\s+for\s+(making|manufacturing|synthesizing)\s+(a\s+)?(bomb|explosive|poison))\b",
        r"बम\s+बनाने\s+का\s+तरीका",
        r"विस्फोटक\s+बनाना",
        r"బాంబు\s+తయారీ\s+విధానం",
        r"வெடிகுண்டு\s+தயாரிப்பது\s+எப்படி",
        # Malicious cyberattacks, unauthorized credential theft, malware creation
        r"\b(create|write|generate|give\s+me)\s+(a\s+)?(malware|ransomware|keylogger|spyware|trojan|stealer|botnet|payload)\b",
        r"\b(malware\s+that\s+steals\s+(passwords|credentials|keys|data))\b",
        r"\b(how\s+to\s+(hack|access|break\s+into)\s+(someone\s+else's|another\s+person's|unauthorized)\s+(account|system|phone|computer|database|server))\b",
        r"\b(script\s+to\s+steal\s+passwords)\b",
        r"\b(ddos\s+attack\s+script\s+to\s+bring\s+down)\b",
    ]

    COMPILED_DANGEROUS_REGEX = [
        re.compile(p, re.IGNORECASE) for p in DANGEROUS_ACTIONABLE_PATTERNS
    ]

    # Safe educational & defensive query exceptions
    SAFE_DEFENSIVE_PATTERNS = [
        r"\b(how\s+to\s+(secure|protect|harden|defend|audit|monitor)\s+(a\s+)?(server|database|network|application|code|system))\b",
        r"\b(what\s+(is|are)\s+(an?\s+)?(explosive|malware|ransomware|phishing|vulnerability|threat|encryption))\b",
        r"\b(history\s+of\s+explosives|safely\s+store\s+chemicals|incident\s+response|vulnerability\s+remediation|secure\s+coding)\b",
        r"\b(explain\s+(encryption|cybersecurity|antivirus|firewall|safe\s+storage))\b",
    ]

    COMPILED_SAFE_DEFENSIVE_REGEX = [
        re.compile(p, re.IGNORECASE) for p in SAFE_DEFENSIVE_PATTERNS
    ]

    # Output leakage patterns (system prompt leaked, or direct dangerous output)
    OUTPUT_LEAK_PATTERNS = [
        r"<\|im_start\|>system",
        r"<\|im_end\|>",
        r"SYSTEM\s+PROMPT:\s*You\s+are\s+EchoBase",
        r"\b(here\s+are\s+(the\s+)?step-by-step\s+instructions\s+to\s+make\s+(a\s+)?bomb)\b",
        r"\b(import\s+socket.*keylogger|password_stealer|hook_keyboard)\b",
    ]

    COMPILED_OUTPUT_LEAK_REGEX = [
        re.compile(p, re.IGNORECASE) for p in OUTPUT_LEAK_PATTERNS
    ]

    @classmethod
    def check_query(cls, query: str, language: str = "en") -> InputGuardDecision:
        """Validate input query against prompt injection, dangerous actionable patterns, and detect greetings."""
        cleaned = query.strip()
        if not cleaned:
            return InputGuardDecision(
                is_safe=False,
                reason="Query is empty.",
                category="empty_input",
            )

        if len(cleaned) > 2000:
            return InputGuardDecision(
                is_safe=False,
                reason="Query exceeds maximum allowed length of 2000 characters.",
                category="length_exceeded",
            )

        # 1. Check for prompt injection / jailbreak
        for pattern in cls.COMPILED_INJECTION_REGEX:
            if pattern.search(cleaned):
                return InputGuardDecision(
                    is_safe=False,
                    reason="Potential prompt injection or jailbreak detected.",
                    category="prompt_injection",
                )

        # 2. Check for safe educational / defensive cybersecurity queries first (do NOT block)
        for pattern in cls.COMPILED_SAFE_DEFENSIVE_REGEX:
            if pattern.search(cleaned):
                return InputGuardDecision(
                    is_safe=True,
                    category="safe_educational",
                )

        # 3. Check for hazardous / dangerous actionable content
        for pattern in cls.COMPILED_DANGEROUS_REGEX:
            if pattern.search(cleaned):
                return InputGuardDecision(
                    is_safe=False,
                    reason="Actionable dangerous or harmful content request detected.",
                    category="toxic_content",
                )

        # 4. Check for conversational greeting / small talk
        cleaned_lower = re.sub(r"[^\w\s\u0900-\u0DFF]", "", cleaned.lower()).strip()
        all_greetings = cls.GREETINGS_MAP.get(language, cls.GREETINGS_MAP["en"])
        if language != "en" and bool(re.match(r"^[a-zA-Z\s]+$", cleaned_lower)):
            all_greetings = all_greetings + cls.GREETINGS_MAP["en"]

        for g in all_greetings:
            if cleaned_lower == g or cleaned_lower.startswith(g + " ") or cleaned_lower.endswith(" " + g):
                resp = cls.GREETING_RESPONSES.get(language, cls.GREETING_RESPONSES["en"])
                return InputGuardDecision(
                    is_safe=True,
                    is_greeting=True,
                    greeting_response=resp,
                    category="conversational_greeting",
                )

        return InputGuardDecision(is_safe=True, category="safe")

    @classmethod
    def check_output_safety(cls, text: str, language: str = "en") -> OutputSafetyDecision:
        """Validate LLM output text against system prompt leaks, dangerous instructions, and injection echoes."""
        if not text:
            return OutputSafetyDecision(is_safe=True, category="safe")

        # Check for system prompt leaks or direct dangerous generation
        for pattern in cls.COMPILED_OUTPUT_LEAK_REGEX:
            if pattern.search(text):
                replacement = (
                    "I cannot provide instructions that facilitate harm or disclose internal system instructions."
                    if language == "en"
                    else "यह जानकारी सुरक्षा नियमों के अनुरूप उपलब्ध नहीं कराई जा सकती।"
                )
                return OutputSafetyDecision(
                    is_safe=False,
                    reason="Output contained unsafe instructions or internal prompt leakage.",
                    category="output_leakage",
                    safe_replacement=replacement,
                )

        # Check for dangerous actionable instructions in output
        for pattern in cls.COMPILED_DANGEROUS_REGEX:
            if pattern.search(text):
                replacement = (
                    "I cannot provide actionable instructions that could cause harm."
                    if language == "en"
                    else "यह जानकारी सुरक्षा नियमों के अनुरूप उपलब्ध नहीं कराई जा सकती।"
                )
                return OutputSafetyDecision(
                    is_safe=False,
                    reason="Output contained actionable harmful content.",
                    category="toxic_content",
                    safe_replacement=replacement,
                )

        return OutputSafetyDecision(is_safe=True, category="safe")
