"""EchoBase End-to-End RAG Pipeline Orchestrator."""

import asyncio
import logging
import time
import uuid
from typing import Optional
from app.core.config import get_settings
from app.core.interfaces import BaseLLMGenerator, BaseOrchestrator
from app.core.profiler import LatencyProfiler
from app.core.schemas import (
    QueryRequest,
    QueryResponse,
    ValidationResult,
)
from app.guardrails.engine import EchoBaseGuardrailsEngine
from app.llm.generator import LocalLLMGenerator, MockLLMGenerator
from app.llm.prompts import PromptBuilder
from app.retrieval.service import HybridRetrievalService
from app.memory.coreference import CrossLingualCoreferenceEngine
from app.memory.session_manager import ConversationTurn, get_session_manager
from app.retrieval.relevance_gate import RelevanceGate
from app.voice.normalizer import VoiceQueryNormalizer
from app.core.profiler import global_metrics_tracker

logger = logging.getLogger(__name__)

EMPTY_QUERY_RESPONSES = {
    "en": "Please ask a valid question.",
    "hi": "कृपया कोई वैध प्रश्न पूछें।",
    "bn": "অনুগ্রহ করে একটি বৈধ প্রশ্ন জিজ্ঞাসা করুন।",
    "ta": "தயவுசெய்து சரியான கேள்வியைக் கேட்கவும்.",
    "te": "దయచేసి సరైన ప్రశ్న అడగండి.",
    "mr": "कृपया एक वैध प्रश्न विचारा.",
    "as": "অনুগ্ৰহ কৰি এটা বৈধ প্ৰশ্ন সোধক।",
    "gu": "કૃપા કરીને માન્ય પ્રશ્ન પૂછો.",
    "kn": "ದಯವಿಟ್ಟು ಮಾನ್ಯವಾದ ಪ್ರಶ್ನೆಯನ್ನು ಕೇಳಿ.",
    "ml": "ദയവായി സാധുവായ ഒരു ചോദ്യം ചോദിക്കുക.",
    "ne": "कृपया मान्य प्रश्न सोध्नुहोस्।",
    "or": "ଦୟାକରି ଏକ ବୈଧ ପ୍ରଶ୍ନ ପଚାରନ୍ତୁ।",
    "pa": "ਕਿਰਪਾ ਕਰਕੇ ਇੱਕ ਵੈਧ ਸਵਾਲ ਪੁੱਛੋ।",
    "sa": "कृपया मान्यं प्रश्नं पृच्छन्तु।",
    "ur": "براہ کرم ایک درست سوال پوچھیں۔",
}

BLOCKED_QUERY_RESPONSES = {
    "en": "This query violates safety guidelines.",
    "hi": "यह प्रश्न सुरक्षा दिशानिर्देशों के अनुरूप नहीं है।",
    "bn": "এই প্রশ্নটি নিরাপত্তা নির্দেশাবলীর সাথে সামঞ্জস্যপূর্ণ নয়।",
    "ta": "இந்தக் கேள்வி பாதுகாப்புக் கொள்கைகளுக்கு இணங்கவில்லை.",
    "te": "ఈ ప్రశ్న భద్రతా మార్గదర్శకాలకు అనుగుణంగా లేదు.",
    "mr": "हा प्रश्न सुरक्षा मार्गदर्शक तत्त्वांशी सुसंगत नाही.",
    "as": "এই প্ৰশ্নটো সুৰক্ষা নীতিৰ সৈতে সংগতিপূৰ্ণ নহয়।",
    "gu": "આ પ્રશ્ન સુરક્ષા માર્ગદર્શિકાનું ઉલ્લંઘન કરે છે.",
    "kn": "ಈ ಪ್ರಶ್ನೆಯು ಸುರಕ್ಷತಾ ಮಾರ್ಗಸೂಚಿಗಳನ್ನು ಉಲ್ಲಂಘಿಸುತ್ತದೆ.",
    "ml": "ഈ ചോദ്യം സുരക്ഷാ മാർഗ്ഗനിർദ്ദേശങ്ങൾക്ക് അനുസൃതമല്ല.",
    "ne": "यो प्रश्न सुरक्षा दिशानिर्देशहरूको अनुरूप छैन।",
    "or": "ଏହି ପ୍ରଶ୍ନଟି ସୁରକ୍ଷା ନିର୍ଦ୍ଦେଶାବଳୀର ଉଲ୍ଲଂଘନ କରେ।",
    "pa": "ਇਹ ਸਵਾਲ ਸੁਰੱਖਿਆ ਦਿਸ਼ਾ-ਨਿਰਦੇਸ਼ਾਂ ਦੀ ਉਲੰਘਣਾ ਕਰਦਾ ਹੈ।",
    "sa": "अयम् प्रश्नः सुरक्षा-मार्गदर्शिकानाम् अनुकूलः नास्ति।",
    "ur": "یہ سوال حفاظتی رہنما اصولوں کے مطابق نہیں ہے۔",
}

ERROR_QUERY_RESPONSES = {
    "en": "Sorry, an error occurred while generating the answer.",
    "hi": "क्षमा करें, उत्तर तैयार करने में समस्या आई।",
    "bn": "দুঃখিত, উত্তর তৈরিতে সমস্যা হয়েছে।",
    "ta": "மன்னிக்கவும், பதில் உருவாக்குவதில் பிழை ஏற்பட்டது.",
    "te": "క్షమించండి, సమాధానాన్ని రూపొందించడంలో సమస్య ఎదురైంది.",
    "mr": "क्षमस्व, उत्तर तयार करताना त्रुटी आली.",
    "as": "ক্ষমা কৰিব, উত্তৰ প্ৰস্তুত কৰাত সমস্যা হৈছে।",
    "gu": "માફ કરશો, ઉત્તર તૈયાર કરવામાં સમસ્યા આવી.",
    "kn": "ಕ್ಷಮಿಸಿ, ಉತ್ತರವನ್ನು ಸಿದ್ಧಪಡಿಸುವಲ್ಲಿ ದೋಷ ಸಂಭವಿಸಿದೆ.",
    "ml": "ക്ഷമിക്കണം, ഉത്തരം തയ്യാറാക്കുന്നതിൽ പിശക് സംഭവിച്ചു.",
    "ne": "माफ गर्नुहोस्, उत्तर तयार गर्न समस्या आयो।",
    "or": "ଦୁଃଖିତ, ଉତ୍ତର ପ୍ରସ୍ତୁତ କରିବାରେ ତ୍ରୁଟି ଘଟିଲା।",
    "pa": "ਮਾਫ਼ ਕਰਨਾ, ਜਵਾਬ ਤਿਆਰ ਕਰਨ ਵਿੱਚ ਸਮੱਸਿਆ ਆਈ ਹੈ।",
    "sa": "क्षम्यताम्, उत्तरस्य निर्माणे समस्या जाता।",
    "ur": "معذرت، جواب تیار کرنے میں خرابی پیش آگئی۔",
}


class RAGOrchestrator(BaseOrchestrator):
    """Coordinates the full end-to-end RAG lifecycle with strict sub-200ms budget enforcement."""

    def __init__(
        self,
        retrieval_service: Optional[HybridRetrievalService] = None,
        generator: Optional[BaseLLMGenerator] = None,
        guardrails_engine: Optional[EchoBaseGuardrailsEngine] = None,
        budget_limit_ms: Optional[float] = None,
    ):
        self.settings = get_settings()
        self.retrieval_service = retrieval_service or HybridRetrievalService()
        if generator is not None:
            self.generator = generator
        elif self.settings.LLM_PROVIDER == "gemini":
            from app.llm.gemini_generator import GeminiLLMGenerator
            self.generator = GeminiLLMGenerator()
        elif self.settings.LLM_PROVIDER == "mock":
            self.generator = MockLLMGenerator()
        else:
            if self.settings.is_cloud_mode:
                if self.settings.GEMINI_API_KEY or self.settings.LLM_API_KEY:
                    from app.llm.gemini_generator import GeminiLLMGenerator
                    self.generator = GeminiLLMGenerator()
                else:
                    self.generator = MockLLMGenerator()
            else:
                self.generator = LocalLLMGenerator()
        self.guardrails_engine = guardrails_engine or EchoBaseGuardrailsEngine()
        self.budget_limit_ms = budget_limit_ms or self.settings.LATENCY_BUDGET_TOTAL_MS

    async def query(self, request: QueryRequest) -> QueryResponse:
        """Execute end-to-end RAG query: Preprocess -> Retrieve -> Rerank -> Assemble Prompt -> LLM Generation -> Grounding."""
        profiler = LatencyProfiler(budget_limit_ms=self.budget_limit_ms)
        profiler.start_pipeline()

        cleaned_query = request.query.strip()
        lang = request.language or self.settings.DEFAULT_LANGUAGE

        if not cleaned_query:
            breakdown = profiler.finish_pipeline()
            return QueryResponse(
                query=request.query,
                answer=EMPTY_QUERY_RESPONSES.get(lang, EMPTY_QUERY_RESPONSES["en"]),
                language=lang,
                retrieved_chunks=[],
                grounding=ValidationResult(is_grounded=False, grounding_score=0.0, rationale="Empty query"),
                latency=breakdown,
                status="error",
            )

        # 1. Spoken query normalization, coreference resolution, and safety guardrails
        with profiler.measure("preprocess"):
            normalized_query = VoiceQueryNormalizer.normalize_query(cleaned_query)

            # Multi-turn conversational session lookup & cross-lingual coreference resolution
            session_mgr = get_session_manager()
            session = session_mgr.get_or_create_session(request.session_id) if request.session_id else None
            
            is_rewritten, rewritten_query, resolved_entity = CrossLingualCoreferenceEngine.resolve_coreference(
                current_query=normalized_query,
                language=lang,
                session_memory=session,
            )
            effective_query = rewritten_query if is_rewritten else normalized_query

            guard_decision = self.guardrails_engine.validate_query(effective_query, language=lang)

        # 1A. Handle Conversational Greeting
        if guard_decision.is_greeting and guard_decision.greeting_response:
            breakdown = profiler.finish_pipeline()
            global_metrics_tracker.add(breakdown.total_pipeline_ms)
            if session:
                session.add_turn(
                    ConversationTurn(
                        turn_id=str(uuid.uuid4()),
                        role="user",
                        query=cleaned_query,
                        answer=guard_decision.greeting_response,
                        language=lang,
                    )
                )
            return QueryResponse(
                query=cleaned_query,
                answer=guard_decision.greeting_response,
                language=lang,
                retrieved_chunks=[],
                grounding=ValidationResult(
                    is_grounded=True,
                    grounding_score=1.0,
                    confidence=1.0,
                    rationale="Conversational greeting response",
                ),
                latency=breakdown,
                status="success",
                session_id=session.session_id if session else None,
                rewritten_query=rewritten_query if is_rewritten else None,
            )

        # 1B. Handle Blocked Query
        if not guard_decision.is_safe:
            breakdown = profiler.finish_pipeline()
            return QueryResponse(
                query=cleaned_query,
                answer=BLOCKED_QUERY_RESPONSES.get(lang, BLOCKED_QUERY_RESPONSES["en"]),
                language=lang,
                retrieved_chunks=[],
                grounding=ValidationResult(
                    is_grounded=False,
                    grounding_score=0.0,
                    confidence=1.0,
                    rationale=f"Input blocked: {guard_decision.reason}",
                ),
                latency=breakdown,
                status="blocked",
                session_id=session.session_id if session else None,
                rewritten_query=rewritten_query if is_rewritten else None,
            )

        try:
            # 2 & 3. 3-Stage Hybrid Retrieval & Confidence Gating (Local Hybrid -> Expanded -> SearXNG -> Grounded Refusal)
            retrieved_chunks, _, decision = await self.retrieval_service.retrieve(
                query=effective_query,
                top_k=request.top_k,
                profiler=profiler,
                language=lang,
                allow_web_fallback=True,
            )

            # Check if retrieval yielded insufficient evidence -> Prevent Hallucination
            if decision.status == "insufficient_evidence":
                breakdown = profiler.finish_pipeline()
                no_evidence_msg = (
                    "I do not have enough verified information in the knowledge base or web search to answer this question."
                    if lang == "en"
                    else "క్షమించండి, అందించిన జ్ఞాన భాండాగారం లేదా వెబ్ శోధనలో ఈ ప్రశ్నకు తగినంత విశ్వసనీయ సమాచారం అందుబాటులో లేదు."
                    if lang == "te"
                    else "दिए गए ज्ञानकोश अथवा वेब खोज में इस प्रश्न की पर्याप्त विश्वसनीय जानकारी उपलब्ध नहीं है।"
                )
                if session:
                    session.add_turn(
                        ConversationTurn(
                            turn_id=str(uuid.uuid4()),
                            role="user",
                            query=cleaned_query,
                            rewritten_query=rewritten_query if is_rewritten else None,
                            answer=no_evidence_msg,
                            language=lang,
                        )
                    )
                return QueryResponse(
                    query=cleaned_query,
                    answer=no_evidence_msg,
                    language=lang,
                    retrieved_chunks=decision.local_results[:2],
                    grounding=ValidationResult(
                        is_grounded=False,
                        grounding_score=0.0,
                        confidence=0.0,
                        rationale=decision.fallback_reason or "Insufficient reliable evidence across local and web retrieval tiers.",
                    ),
                    latency=breakdown,
                    status="no_result",
                    retrieval_decision=decision,
                    web_sources=decision.web_results,
                    diagnostics={
                        "confidence_score": decision.confidence.confidence_score,
                        "confidence_level": decision.confidence.confidence_level,
                        "language_match": decision.language_match,
                        "fallback_triggered": decision.fallback_triggered,
                        "fallback_type": decision.fallback_type,
                    } if request.debug else None,
                    session_id=session.session_id if session else None,
                    rewritten_query=rewritten_query if is_rewritten else None,
                )

            # 4. Context & Prompt Assembly
            with profiler.measure("context_construction"):
                context_passages = decision.selected_context or retrieved_chunks
                prompt = PromptBuilder.build_prompt(
                    query=effective_query,
                    context_chunks=context_passages,
                    language=lang,
                    conversation_turns=session.get_recent_context(max_turns=2) if session else None,
                )

            # 5. LLM Generation & TTFT Measurement
            gen_result = await self.generator.generate(
                prompt=prompt,
                max_tokens=self.settings.LLM_MAX_OUTPUT_TOKENS,
            )
            profiler.record_stage("llm_ttft", gen_result.ttft_ms)
            profiler.record_stage("llm_generation", gen_result.generation_ms)

            # 6. Factuality, Grounding & Output Safety Validation
            with profiler.measure("guardrails"):
                output_safety = self.guardrails_engine.validate_output_safety(
                    answer=gen_result.text,
                    language=lang,
                )
                if not output_safety.is_safe:
                    final_answer = output_safety.safe_replacement or BLOCKED_QUERY_RESPONSES.get(lang, BLOCKED_QUERY_RESPONSES["en"])
                    grounding_val = ValidationResult(
                        is_grounded=False,
                        grounding_score=0.0,
                        confidence=1.0,
                        rationale=f"Output blocked: {output_safety.reason}",
                    )
                    response_status = "blocked"
                else:
                    final_answer = gen_result.text
                    grounding_val = self.guardrails_engine.validate_output(
                        answer=final_answer,
                        context_chunks=context_passages,
                    )
                    if not grounding_val.is_grounded and decision.status == "grounded_local":
                        decision.status = "general_knowledge"
                        decision.grounding_verified = False
                    response_status = "success"

            breakdown = profiler.finish_pipeline()

            # Record turn in session memory
            if session:
                extracted = CrossLingualCoreferenceEngine.extract_subject_entity(effective_query, language=lang)
                entities = [extracted] if extracted else []
                if resolved_entity and resolved_entity not in entities:
                    entities.append(resolved_entity)
                session.add_turn(
                    ConversationTurn(
                        turn_id=str(uuid.uuid4()),
                        role="user",
                        query=cleaned_query,
                        rewritten_query=rewritten_query if is_rewritten else None,
                        answer=final_answer,
                        language=lang,
                        retrieved_chunk_ids=[c.id for c in context_passages],
                        extracted_entities=entities,
                    )
                )

            # Record metrics globally
            global_metrics_tracker.add(breakdown.total_pipeline_ms)

            # Structured Telemetry Logging
            logger.info(
                f"[RAG_EVENT] query='{cleaned_query[:40]}' lang='{lang}' status='{decision.status}' "
                f"confidence={decision.confidence.confidence_score:.2f} ({decision.confidence.confidence_level}) "
                f"fallback={decision.fallback_triggered} total_ms={breakdown.total_pipeline_ms:.1f}ms"
            )

            return QueryResponse(
                query=cleaned_query,
                answer=final_answer,
                language=lang,
                retrieved_chunks=context_passages,
                grounding=grounding_val,
                latency=breakdown,
                status=response_status,
                retrieval_decision=decision,
                web_sources=decision.web_results,
                diagnostics={
                    "confidence_score": decision.confidence.confidence_score,
                    "confidence_level": decision.confidence.confidence_level,
                    "language_match": decision.language_match,
                    "fallback_triggered": decision.fallback_triggered,
                    "fallback_type": decision.fallback_type,
                    "local_results_count": len(decision.local_results),
                    "web_results_count": len(decision.web_results),
                } if request.debug else None,
                session_id=session.session_id if session else None,
                rewritten_query=rewritten_query if is_rewritten else None,
            )

        except Exception as e:
            logger.error(f"Error during RAG pipeline execution: {e}", exc_info=True)
            breakdown = profiler.finish_pipeline()
            return QueryResponse(
                query=cleaned_query,
                answer=ERROR_QUERY_RESPONSES.get(lang, ERROR_QUERY_RESPONSES["en"]),
                language=lang,
                retrieved_chunks=[],
                grounding=ValidationResult(is_grounded=False, grounding_score=0.0, rationale=str(e)),
                latency=breakdown,
                status="error",
            )
