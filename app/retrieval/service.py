"""EchoBase Unified Voice-Aware Hybrid Retrieval, Confidence Gating, and Web Fallback Service."""

import logging
import time
from typing import List, Optional, Tuple
from app.core.config import get_settings
from app.core.interfaces import BaseEmbedder, BaseLexicalIndex, BaseReranker, BaseVectorStore
from app.core.profiler import LatencyProfiler
from app.core.schemas import LatencyBreakdown, RetrievalConfidence, RetrievalDecision, SearchResult, WebSearchResult
from app.indexing.bm25_index import BM25Index
from app.indexing.embeddings import LocalSentenceEmbedder
from app.indexing.vector_store import QdrantVectorStore
from app.retrieval.confidence_gate import RetrievalConfidenceGate
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.query_classifier import QueryClassifier
from app.retrieval.reranker import LocalCrossEncoderReranker, MockReranker
from app.retrieval.voice_normalizer import VoiceQueryNormalizer
from app.retrieval.web_search import SearXNGWebRetriever

logger = logging.getLogger(__name__)


class HybridRetrievalService:
    """Production-grade retrieval service with 3-stage fallback: Local Hybrid -> Expanded Retrieval -> SearXNG Web Search -> Grounded Refusal."""

    def __init__(
        self,
        retriever: Optional[HybridRetriever] = None,
        reranker: Optional[BaseReranker] = None,
        embedder: Optional[BaseEmbedder] = None,
        vector_store: Optional[BaseVectorStore] = None,
        lexical_index: Optional[BaseLexicalIndex] = None,
        confidence_gate: Optional[RetrievalConfidenceGate] = None,
        web_retriever: Optional[SearXNGWebRetriever] = None,
    ):
        self.settings = get_settings()

        if retriever is not None:
            self.retriever = retriever
        else:
            emb = embedder or LocalSentenceEmbedder()
            vec_store = vector_store or QdrantVectorStore()
            bm25 = lexical_index or BM25Index()
            self.retriever = HybridRetriever(
                vector_store=vec_store,
                lexical_index=bm25,
                embedder=emb,
                rrf_k=self.settings.RRF_K,
                dense_weight=self.settings.HYBRID_ALPHA,
                bm25_weight=self.settings.HYBRID_BETA,
                language_boost_factor=self.settings.LANGUAGE_BOOST_FACTOR,
            )

        if reranker is not None:
            self.reranker = reranker
        elif self.settings.is_cloud_mode or self.settings.ENVIRONMENT == "test":
            self.reranker = MockReranker()
        else:
            self.reranker = LocalCrossEncoderReranker()
        self.confidence_gate = confidence_gate or RetrievalConfidenceGate()
        self.web_retriever = web_retriever or SearXNGWebRetriever()

    async def retrieve(
        self,
        query: str,
        top_k: int = 3,
        dense_top_k: Optional[int] = None,
        bm25_top_k: Optional[int] = None,
        hybrid_top_k: Optional[int] = None,
        profiler: Optional[LatencyProfiler] = None,
        language: Optional[str] = None,
        allow_web_fallback: bool = True,
    ) -> Tuple[List[SearchResult], LatencyBreakdown, RetrievalDecision]:
        """Execute full 3-stage retrieval pipeline with multi-signal confidence gating and verified web fallback."""
        local_profiler = profiler or LatencyProfiler(
            budget_limit_ms=self.settings.LATENCY_BUDGET_TOTAL_MS
        )
        if profiler is None:
            local_profiler.start_pipeline()

        # 1. Voice Normalization, Language Detection, and Query Classification
        with local_profiler.measure("preprocess"):
            cleaned_query = VoiceQueryNormalizer.normalize_voice_query(query)
            detected_lang = language or VoiceQueryNormalizer.detect_language(cleaned_query, default_lang="en")
            intent, intent_rationale = QueryClassifier.classify(cleaned_query, language=detected_lang)

        d_top_k = dense_top_k or self.settings.DENSE_TOP_K
        b_top_k = bm25_top_k or self.settings.BM25_TOP_K
        h_top_k = hybrid_top_k or max(top_k * 4, 15)

        # -------------------------------------------------------------
        # BRANCH A: Time-Sensitive / Fresh Query -> Direct Web Search
        # -------------------------------------------------------------
        if intent == "TIME_SENSITIVE" and allow_web_fallback and self.web_retriever.enabled:
            logger.info(f"Query classified as TIME_SENSITIVE ('{intent_rationale}'). Prioritizing SearXNG web retrieval.")
            t_web_start = time.perf_counter()
            web_candidates = await self.web_retriever.search_and_extract(
                query=cleaned_query, language=detected_lang, top_k=top_k
            )
            local_profiler.record_stage("web_search", (time.perf_counter() - t_web_start) * 1000.0)

            if web_candidates:
                web_results = [
                    WebSearchResult(
                        title=c.metadata.title or "Web Source",
                        url=c.metadata.extra.get("url", ""),
                        domain=c.metadata.extra.get("domain", ""),
                        snippet=c.metadata.extra.get("snippet", c.text[:200]),
                        text=c.text,
                        query=cleaned_query,
                        language=detected_lang,
                        relevance_score=c.score,
                        reranker_score=c.score,
                    )
                    for c in web_candidates
                ]
                decision = RetrievalDecision(
                    status="grounded_web",
                    confidence=RetrievalConfidence(
                        confidence_score=0.90,
                        confidence_level="HIGH",
                        reranker_score=web_candidates[0].score,
                        language_match=True,
                        rationale="Time-sensitive query grounded via web search.",
                    ),
                    query_language=detected_lang,
                    language_match=True,
                    web_results=web_results,
                    selected_context=web_candidates,
                    fallback_triggered=True,
                    fallback_type="searxng_web_direct",
                    fallback_reason="Time-sensitive / fresh query intent",
                    grounding_verified=True,
                )
                return web_candidates, local_profiler.finish_pipeline(), decision
            else:
                # Time-sensitive queries cannot be answered by static 2016 MSMARCO documents
                logger.warning(f"Time-sensitive query '{cleaned_query}' had no web search results. Refusing local static search.")
                decision = RetrievalDecision(
                    status="insufficient_evidence",
                    confidence=RetrievalConfidence(
                        confidence_score=0.0,
                        confidence_level="LOW",
                        language_match=True,
                        rationale="Time-sensitive / real-time information could not be retrieved from live web sources.",
                    ),
                    query_language=detected_lang,
                    language_match=True,
                    selected_context=[],
                    fallback_triggered=True,
                    fallback_type="insufficient_evidence",
                    fallback_reason="Real-time web search returned no live results",
                    grounding_verified=False,
                )
                return [], local_profiler.finish_pipeline(), decision

        # -------------------------------------------------------------
        # BRANCH B: Standard Knowledge Query -> Level 1 Local Hybrid Search
        # -------------------------------------------------------------
        hybrid_candidates = await self.retriever.search(
            query=cleaned_query,
            dense_top_k=d_top_k,
            bm25_top_k=b_top_k,
            hybrid_top_k=h_top_k,
            profiler=local_profiler,
            language=detected_lang,
        )

        with local_profiler.measure("rerank"):
            reranked_chunks = await self.reranker.rerank(
                query=cleaned_query,
                candidates=hybrid_candidates,
                top_k=top_k,
            )

        # -------------------------------------------------------------
        # Level 1 Confidence Gate Evaluation
        # -------------------------------------------------------------
        confidence = self.confidence_gate.evaluate(
            candidates=reranked_chunks,
            query=cleaned_query,
            target_language=detected_lang,
        )

        # CASE 1: HIGH CONFIDENCE (>= 0.88) -> Accept Local Hybrid Evidence
        if confidence.confidence_level == "HIGH":
            decision = RetrievalDecision(
                status="grounded_local",
                confidence=confidence,
                query_language=detected_lang,
                language_match=confidence.language_match,
                local_results=reranked_chunks,
                selected_context=reranked_chunks,
                fallback_triggered=False,
                grounding_verified=True,
            )
            return reranked_chunks, local_profiler.finish_pipeline(), decision

        # CASE 2: MEDIUM CONFIDENCE (0.65 - 0.87) -> Level 2 Expanded Local Retrieval
        if confidence.confidence_level == "MEDIUM":
            logger.info(
                f"Confidence MEDIUM ({confidence.confidence_score:.2f}). Triggering Level 2 Expanded Local Search..."
            )
            expanded_top_k = getattr(self.settings, "CONFIDENCE_EXPANDED_TOP_K", 40)
            expanded_candidates = await self.retriever.search(
                query=cleaned_query,
                dense_top_k=expanded_top_k,
                bm25_top_k=expanded_top_k,
                hybrid_top_k=expanded_top_k,
                profiler=local_profiler,
                language=detected_lang,
            )
            with local_profiler.measure("rerank"):
                reranked_expanded = await self.reranker.rerank(
                    query=cleaned_query,
                    candidates=expanded_candidates,
                    top_k=top_k,
                )
            expanded_confidence = self.confidence_gate.evaluate(
                candidates=reranked_expanded,
                query=cleaned_query,
                target_language=detected_lang,
            )

            # If expansion succeeded to reach High Confidence
            if expanded_confidence.confidence_level == "HIGH":
                decision = RetrievalDecision(
                    status="grounded_local",
                    confidence=expanded_confidence,
                    query_language=detected_lang,
                    language_match=expanded_confidence.language_match,
                    local_results=reranked_expanded,
                    selected_context=reranked_expanded,
                    fallback_triggered=True,
                    fallback_type="expanded_local",
                    fallback_reason="Upgraded after expanded local search",
                    grounding_verified=True,
                )
                return reranked_expanded, local_profiler.finish_pipeline(), decision

        # -------------------------------------------------------------
        # CASE 3: LOW CONFIDENCE or MEDIUM that remains uncertain -> Level 4 SearXNG Web Fallback
        # -------------------------------------------------------------
        if allow_web_fallback and self.web_retriever.enabled:
            logger.info(
                f"Local retrieval insufficient (confidence: {confidence.confidence_score:.2f}). Triggering Level 4 SearXNG Web Fallback..."
            )
            t_web_start = time.perf_counter()
            web_candidates = await self.web_retriever.search_and_extract(
                query=cleaned_query, language=detected_lang, top_k=top_k
            )
            local_profiler.record_stage("web_search", (time.perf_counter() - t_web_start) * 1000.0)

            if web_candidates:
                web_confidence = self.confidence_gate.evaluate(
                    candidates=web_candidates,
                    query=cleaned_query,
                    target_language=detected_lang,
                )
                trust_level = (
                    web_candidates[0].metadata.extra.get("trust_level", "LEVEL_D_GENERAL_WEB")
                    if web_candidates[0].metadata and web_candidates[0].metadata.extra
                    else "LEVEL_D_GENERAL_WEB"
                )
                min_coverage = 0.50 if trust_level in ["LEVEL_A_AUTHORITATIVE", "LEVEL_B_TRUSTED_REFERENCE"] else 0.60
                if (
                    web_candidates[0].score >= 0.40
                    and web_confidence.query_coverage_score >= min_coverage
                    and web_confidence.confidence_score >= 0.50
                ):
                    web_results = [
                        WebSearchResult(
                            title=c.metadata.title or "Web Source",
                            url=c.metadata.extra.get("url", ""),
                            domain=c.metadata.extra.get("domain", ""),
                            snippet=c.metadata.extra.get("snippet", c.text[:200]),
                            text=c.text,
                            query=cleaned_query,
                            language=detected_lang,
                            relevance_score=c.score,
                            reranker_score=c.score,
                        )
                        for c in web_candidates
                    ]
                    decision = RetrievalDecision(
                        status="grounded_web",
                        confidence=web_confidence,
                        query_language=detected_lang,
                        language_match=True,
                        local_results=reranked_chunks,
                        web_results=web_results,
                        selected_context=web_candidates,
                        fallback_triggered=True,
                        fallback_type="searxng_web_fallback",
                        fallback_reason=f"Local evidence confidence too low ({confidence.confidence_score:.2f})",
                        grounding_verified=True,
                    )
                    return web_candidates, local_profiler.finish_pipeline(), decision

        # -------------------------------------------------------------
        # CASE 4: Level 5 Controlled No-Evidence / Insufficient Evidence Refusal
        # -------------------------------------------------------------
        # If local candidates exist with moderate score and actual query overlap, allow safe response
        if (
            reranked_chunks
            and confidence.confidence_score >= self.settings.RELEVANCE_THRESHOLD
            and confidence.query_coverage_score > 0.0
        ):
            decision = RetrievalDecision(
                status="grounded_local",
                confidence=confidence,
                query_language=detected_lang,
                language_match=confidence.language_match,
                local_results=reranked_chunks,
                selected_context=reranked_chunks,
                fallback_triggered=False,
                grounding_verified=False,
            )
            return reranked_chunks, local_profiler.finish_pipeline(), decision

        # Strict Insufficient Evidence refusal to prevent hallucinations
        logger.warning(
            f"Zero reliable local or web evidence found for query '{cleaned_query}'. Yielding INSUFFICIENT_EVIDENCE decision."
        )
        decision = RetrievalDecision(
            status="insufficient_evidence",
            confidence=confidence,
            query_language=detected_lang,
            language_match=confidence.language_match,
            local_results=reranked_chunks[:2] if reranked_chunks else [],
            selected_context=[],
            fallback_triggered=True,
            fallback_type="insufficient_evidence",
            fallback_reason="No trustworthy local or web evidence met the grounding threshold",
            grounding_verified=False,
        )
        return [], local_profiler.finish_pipeline(), decision
