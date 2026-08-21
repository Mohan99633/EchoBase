"""EchoBase Streaming RAG Orchestrator (SSE & WebSocket Token Streaming)."""

import asyncio
import json
import time
from typing import AsyncGenerator, Optional
from app.core.config import get_settings
from app.core.interfaces import BaseLLMGenerator
from app.core.schemas import QueryRequest
from app.llm.generator import LocalLLMGenerator, MockLLMGenerator
from app.llm.prompts import PromptBuilder
from app.retrieval.service import HybridRetrievalService


class StreamingOrchestrator:
    """Streams retrieved context attribution, TTFT events, and generated tokens in real-time."""

    def __init__(
        self,
        retrieval_service: Optional[HybridRetrievalService] = None,
        generator: Optional[BaseLLMGenerator] = None,
    ):
        self.settings = get_settings()
        self.retrieval_service = retrieval_service or HybridRetrievalService()
        self.generator = generator or (
            MockLLMGenerator() if self.settings.LLM_PROVIDER == "mock" else LocalLLMGenerator()
        )

    async def stream_query(
        self, request: QueryRequest
    ) -> AsyncGenerator[str, None]:
        """Stream events formatted as Server-Sent Events (SSE) with session continuity."""
        import uuid
        from app.memory.coreference import CrossLingualCoreferenceEngine
        from app.memory.session_manager import ConversationTurn, get_session_manager
        from app.voice.normalizer import VoiceQueryNormalizer

        t0 = time.perf_counter()
        cleaned_query = request.query.strip()
        lang = request.language or self.settings.DEFAULT_LANGUAGE

        # 1. Spoken Query Normalization & Multi-turn Session Lookup
        normalized_query = VoiceQueryNormalizer.normalize_query(cleaned_query)
        session_mgr = get_session_manager()
        session = session_mgr.get_or_create_session(request.session_id) if request.session_id else None

        is_rewritten, rewritten_query, resolved_entity = CrossLingualCoreferenceEngine.resolve_coreference(
            current_query=normalized_query,
            language=lang,
            session_memory=session,
        )
        effective_query = rewritten_query if is_rewritten else normalized_query

        # 2. Retrieve context with 3-stage decision engine
        chunks, ret_latency, decision = await self.retrieval_service.retrieve(
            query=effective_query,
            top_k=request.top_k,
            language=lang,
            allow_web_fallback=True,
        )

        # Emit context attribution event
        context_event = {
            "type": "context",
            "session_id": session.session_id if session else None,
            "rewritten_query": rewritten_query if is_rewritten else None,
            "retrieval_ms": round(ret_latency.total_pipeline_ms, 2),
            "status": decision.status,
            "confidence": decision.confidence.model_dump(),
            "web_sources": [w.model_dump() for w in decision.web_results],
            "chunks": [c.model_dump() for c in (decision.selected_context or chunks)],
        }
        yield f"data: {json.dumps(context_event, ensure_ascii=False)}\n\n"

        # 3. Build prompt with conversational context
        prompt = PromptBuilder.build_prompt(
            query=effective_query,
            context_chunks=chunks,
            language=lang,
            conversation_turns=session.get_recent_context(max_turns=2) if session else None,
        )

        # 4. Stream generation tokens and capture TTFT
        first_token = True
        first_token_time = None
        collected_tokens = []

        async for token in self.generator.generate_stream(
            prompt=prompt,
            max_tokens=self.settings.LLM_MAX_OUTPUT_TOKENS,
        ):
            if first_token:
                first_token_time = time.perf_counter()
                ttft_ms = (first_token_time - t0) * 1000.0
                ttft_event = {
                    "type": "ttft",
                    "ttft_ms": round(ttft_ms, 2),
                }
                yield f"data: {json.dumps(ttft_event)}\n\n"
                first_token = False

            collected_tokens.append(token)
            token_event = {
                "type": "token",
                "content": token,
            }
            yield f"data: {json.dumps(token_event, ensure_ascii=False)}\n\n"

        # 5. Record completed turn to session
        full_answer = "".join(collected_tokens).strip()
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
                    answer=full_answer,
                    language=lang,
                    retrieved_chunk_ids=[c.id for c in chunks],
                    extracted_entities=entities,
                )
            )

        # 6. Final completion event
        t_end = time.perf_counter()
        total_ms = (t_end - t0) * 1000.0
        done_event = {
            "type": "done",
            "session_id": session.session_id if session else None,
            "rewritten_query": rewritten_query if is_rewritten else None,
            "total_ms": round(total_ms, 2),
            "status": "success",
        }
        yield f"data: {json.dumps(done_event)}\n\n"

