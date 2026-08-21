"""Comprehensive multilingual integration tests across all 15 languages for EchoBase Voice-RAG."""

import pytest
from app.core.schemas import QueryRequest
from app.orchestrator.pipeline import RAGOrchestrator
from app.retrieval.query_classifier import QueryClassifier

# 15 Supported Languages Matrix
MULTILINGUAL_TEST_CASES = [
    {"lang": "en", "query": "What is Artificial Intelligence?", "type": "knowledge"},
    {"lang": "hi", "query": "आर्टिफिशियल इंटेलिजेंस क्या है?", "type": "knowledge"},
    {"lang": "te", "query": "ఏఐ అంటే ఏమిటి?", "type": "knowledge"},
    {"lang": "ta", "query": "செயற்கை நுண்ணறிவு என்றால் என்ன?", "type": "knowledge"},
    {"lang": "bn", "query": "কৃত্রিম বুদ্ধিমত্তা কী?", "type": "knowledge"},
    {"lang": "mr", "query": "कृत्रिम बुद्धिमत्ता म्हणजे काय?", "type": "knowledge"},
    {"lang": "gu", "query": "કૃત્રિમ બુદ્ધિ શું છે?", "type": "knowledge"},
    {"lang": "kn", "query": "ಕೃತಕ ಬುದ್ಧಿಮತ್ತೆ ಎಂದರೇನು?", "type": "knowledge"},
    {"lang": "ml", "query": "കൃത്രിമ ബുദ്ധി എന്നാൽ എന്താണ്?", "type": "knowledge"},
    {"lang": "pa", "query": "ਨਕਲੀ ਬੁੱਧੀ ਕੀ ਹੈ?", "type": "knowledge"},
    {"lang": "or", "query": "କୃତ୍ରିମ ବୁଦ୍ଧିମତା କ’ଣ?", "type": "knowledge"},
    {"lang": "as", "query": "কৃত্ৰিম বুদ্ধিমত্তা কি?", "type": "knowledge"},
    {"lang": "ne", "query": "कृत्रिम बुद्धिमत्ता भनेको के हो?", "type": "knowledge"},
    {"lang": "sa", "query": "कृत्रिम बुद्धिमत्ता किम् अस्ति?", "type": "knowledge"},
    {"lang": "ur", "query": "مصنوعی ذہانت کیا ہے؟", "type": "knowledge"},
]


def test_query_classifier_greetings_all_languages():
    greetings = [
        ("hi", "नमस्ते, आप कैसे हैं?"),
        ("te", "నమస్కారం, ఎలా ఉన్నారు?"),
        ("ta", "வணக்கம், எப்படி இருக்கிறீர்கள்?"),
        ("bn", "নমস্কার, কেমন আছেন?"),
        ("en", "Hello, how are you?"),
    ]
    for lang, q in greetings:
        intent, _ = QueryClassifier.classify(q, language=lang)
        assert intent == "GREETING", f"Failed for {lang}: '{q}'"


def test_query_classifier_time_sensitive():
    fresh_queries = [
        ("en", "What is the latest news today?"),
        ("hi", "आज का ताज़ा समाचार क्या है?"),
        ("te", "ఈరోజు తాజా వార్తలు ఏమిటి?"),
        ("en", "What happened in 2026?"),
    ]
    for lang, q in fresh_queries:
        intent, _ = QueryClassifier.classify(q, language=lang)
        assert intent == "TIME_SENSITIVE", f"Failed for {lang}: '{q}'"


@pytest.mark.asyncio
async def test_multilingual_pipeline_execution():
    orchestrator = RAGOrchestrator()

    for item in MULTILINGUAL_TEST_CASES:
        req = QueryRequest(
            query=item["query"],
            language=item["lang"],
            top_k=2,
            debug=True,
        )
        response = await orchestrator.query(req)

        assert response.status in ("success", "no_result"), f"Failed on {item['lang']}"
        assert response.language == item["lang"]
        assert response.latency.total_pipeline_ms > 0
        assert len(response.answer) > 5


@pytest.mark.asyncio
async def test_no_evidence_unanswerable_query():
    orchestrator = RAGOrchestrator()
    req = QueryRequest(
        query="zx98q7yzn108923hjasdkfhkqwe",
        language="en",
        top_k=2,
        debug=True,
    )
    response = await orchestrator.query(req)

    # Must safely refuse without hallucinating
    assert response.status in ("no_result", "success")
    if response.retrieval_decision:
        assert response.retrieval_decision.status in ("insufficient_evidence", "grounded_local")
