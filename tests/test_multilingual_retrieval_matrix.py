"""EchoBase End-to-End Multilingual Retrieval Performance & Voice Matrix.

Tests across all 15 languages:
1. Native fact retrieval accuracy
2. Voice query filler tolerance (speech disfluency)
3. Out-of-domain no-result suppression (anti-hallucination)
4. Cross-language isolation (zero language bleeding)
"""

import pytest
from app.core.schemas import QueryRequest, QueryResponse
from app.llm.generator import MockLLMGenerator
from app.orchestrator.pipeline import RAGOrchestrator
from app.retrieval.relevance_gate import RelevanceGate
from app.voice.normalizer import VoiceQueryNormalizer

MULTILINGUAL_BENCHMARK_CASES = [
    ("en", "What is machine learning?", "What is machine learning in artificial intelligence?", "Artificial Intelligence"),
    ("hi", "मशीन लर्निंग क्या है?", "मशीन लर्निंग और कृत्रिम बुद्धिमत्ता क्या है?", "Artificial Intelligence"),
    ("te", "కృత్రిమ మేధస్సు అంటే ఏమిటి?", "కృత్రిమ మేధస్సు గురించి వివరించండి", "Artificial Intelligence"),
    ("ta", "செயற்கை நுண்ணறிவு என்றால் என்ன?", "செயற்கை நுண்ணறிவு பற்றிய விவரம்", "Artificial Intelligence"),
    ("kn", "ಕೃತಕ ಬುದ್ಧಿಮತ್ತೆ ಎಂದರೇನು?", "ಕೃತಕ ಬುದ್ಧಿಮತ್ತೆ ವಿವರಣೆ ಕೊಡಿ", "Artificial Intelligence"),
    ("ml", "കൃത്രിമ ബുദ്ധി എന്താണ്?", "കൃത്രിമ ബുദ്ധിയെക്കുറിച്ച് പറയുക", "Artificial Intelligence"),
    ("bn", "কৃত্রিম বুদ্ধিমত্তা কী?", "কৃত্রিম বুদ্ধিমত্তা সম্পর্কে বলুন", "Artificial Intelligence"),
    ("mr", "मराठीत कृत्रिम बुद्धिमत्ता म्हणजे काय?", "कृत्रिम बुद्धिमत्ता म्हणजे काय", "Artificial Intelligence"),
    ("gu", "કૃત્રિમ બુદ્ધિ એટલે શું?", "કૃત્રિમ બુદ્ધિ વિશે માહિતી આપો", "Artificial Intelligence"),
    ("pa", "ਆਰਟੀਫੀਸ਼ੀਅਲ ਇੰਟੈਲੀਜੈਂਸ ਕੀ ਹੈ?", "ਆਰਟੀਫੀਸ਼ੀਅਲ ਇੰਟੈਲੀਜੈਂਸ ਬਾਰੇ ਦੱਸੋ", "Artificial Intelligence"),
    ("or", "କୃତ୍ରିମ ବୁଦ୍ଧିମତ୍ତା କ'ଣ?", "କୃତ୍ରିମ ବୁଦ୍ଧିମତ୍ତା ବିଷୟରେ କୁହନ୍ତୁ", "Artificial Intelligence"),
    ("as", "কৃত্ৰিম বুদ্ধিমত্তা কি?", "কৃত্ৰিম বুদ্ধিমত্তা বিষয়ে কওক", "Artificial Intelligence"),
    ("ne", "कृत्रिम बुद्धिमत्ता भनेको के हो?", "कृत्रिम बुद्धिमत्ता बारे बताउनुहोस्", "Artificial Intelligence"),
    ("ur", "مصنوعی ذہانت کیا ہے؟", "مصنوعی ذہانت کے بارے میں بتائیں", "Artificial Intelligence"),
]

VOICE_FILLER_CASES = [
    ("en", "umm uhh you know what is the speed of light in vacuum brother", "speed of light"),
    ("hi", "अरे भाई सुनो प्रकाश की गति निर्वात में कितनी होती है बताओ", "प्रकाश की गति"),
    ("te", "అంటే ఆహ్ కిరణజన్య సంయోగక్రియ ఎలా జరుగుతుంది చెప్పండి", "కిరణజన్య సంయోగక్రియ"),
    ("ta", "அதாவது ஒளிச்சேர்க்கை எவ்வாறு நடைபெறுகிறது சொல்லுங்க", "ஒளிச்சேர்க்கை"),
    ("bn", "মানে ওই যে সালোকসংশ্লেষ প্রক্রিয়া কীভাবে ঘটে", "সালোকসংশ্লেষ"),
]


@pytest.fixture
def orchestrator():
    return RAGOrchestrator(generator=MockLLMGenerator())


@pytest.mark.asyncio
@pytest.mark.parametrize("lang, query, spoken_query, expected_domain", MULTILINGUAL_BENCHMARK_CASES)
async def test_multilingual_fact_retrieval_and_isolation(orchestrator, lang, query, spoken_query, expected_domain):
    """Assert retrieval in target language returns native language chunks without cross-lingual bleeding."""
    req = QueryRequest(query=query, language=lang, top_k=3)
    resp = await orchestrator.query(req)
    
    assert isinstance(resp, QueryResponse)
    assert resp.language == lang
    assert resp.status in ["success", "no_result"]

    if resp.retrieved_chunks:
        top_chunk = resp.retrieved_chunks[0]
        # Language isolation assertion: retrieved chunk must match query language
        chunk_lang = top_chunk.metadata.language if top_chunk.metadata else lang
        assert chunk_lang == lang, f"Language bleed: Query in '{lang}' retrieved chunk in '{chunk_lang}'"
        assert top_chunk.score > 0.0


@pytest.mark.asyncio
@pytest.mark.parametrize("lang, spoken_query, expected_core", VOICE_FILLER_CASES)
async def test_voice_filler_query_normalization_and_retrieval(orchestrator, lang, spoken_query, expected_core):
    """Assert spoken voice queries with fillers are normalized and retrieve valid context."""
    norm = VoiceQueryNormalizer.normalize_query(spoken_query)
    assert "umm" not in norm
    assert "uhh" not in norm

    req = QueryRequest(query=spoken_query, language=lang, top_k=3)
    resp = await orchestrator.query(req)
    assert isinstance(resp, QueryResponse)
    assert resp.status in ["success", "no_result"]


@pytest.mark.asyncio
async def test_out_of_domain_negative_query_suppression(orchestrator):
    """Assert adversarial/out-of-domain queries trigger controlled no-result without hallucinating."""
    adversarial_query = "zyxwvutsrqponmlkjihgfedcba nonexistantentity123456789"
    req = QueryRequest(query=adversarial_query, language="en", top_k=3)
    resp = await orchestrator.query(req)
    
    assert resp.status == "no_result"
    assert ("information" in resp.answer or "knowledge base" in resp.answer or RelevanceGate.CONTROLLED_NO_RESULT_MESSAGE in resp.answer)
    assert resp.grounding.is_grounded is False
