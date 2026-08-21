"""EchoBase Production-Grade Retrieval Confidence Gate & Multi-Signal Calibrator."""

import logging
import math
import re
from typing import Dict, List, Optional, Tuple
from app.core.config import get_settings
from app.core.schemas import RetrievalConfidence, SearchResult

logger = logging.getLogger(__name__)


class RetrievalConfidenceGate:
    """Evaluates composite multi-signal confidence to prevent hallucination and govern retrieval fallback tiers."""

    def __init__(
        self,
        high_threshold: Optional[float] = None,
        medium_threshold: Optional[float] = None,
    ):
        self.settings = get_settings()
        self.high_threshold = (
            high_threshold
            if high_threshold is not None
            else getattr(self.settings, "CONFIDENCE_HIGH_THRESHOLD", 0.88)
        )
        self.medium_threshold = (
            medium_threshold
            if medium_threshold is not None
            else getattr(self.settings, "CONFIDENCE_MEDIUM_THRESHOLD", 0.65)
        )

        # Signal Weights (sum to 1.0)
        self.w_rerank = 0.40
        self.w_dense = 0.20
        self.w_bm25 = 0.15
        self.w_lang = 0.15
        self.w_coverage = 0.10

    def compute_query_coverage(self, query: str, candidate_text: str) -> float:
        """Compute token/sub-word overlap ratio between query and candidate passage."""
        q_tokens = set(
            tok.lower()
            for tok in re.findall(r"[\w\u0900-\u0D7F\u0600-\u06FF]+", query)
            if len(tok) > 1
        )
        if not q_tokens:
            return 0.5

        c_tokens = set(
            tok.lower()
            for tok in re.findall(r"[\w\u0900-\u0D7F\u0600-\u06FF]+", candidate_text)
        )
        overlap = len(q_tokens & c_tokens)
        return min(1.0, overlap / len(q_tokens))

    def compute_evidence_agreement(self, candidates: List[SearchResult]) -> float:
        """Compute semantic or lexical agreement across top retrieved candidate chunks."""
        if len(candidates) <= 1:
            return 1.0

        top_texts = [c.text.lower() for c in candidates[:3]]
        token_sets = [
            set(re.findall(r"[\w\u0900-\u0D7F\u0600-\u06FF]+", t)) for t in top_texts
        ]
        
        # Jaccard overlap between top candidates
        intersection = set.intersection(*token_sets) if token_sets else set()
        union = set.union(*token_sets) if token_sets else set()
        if not union:
            return 0.5
        return min(1.0, len(intersection) / max(1, len(union)) * 2.5)

    def evaluate(
        self,
        candidates: List[SearchResult],
        query: str,
        target_language: str = "en",
        language_confidence: float = 1.0,
    ) -> RetrievalConfidence:
        """Calculate composite confidence across reranker, dense, BM25, language alignment, and evidence signals."""
        if not candidates:
            return RetrievalConfidence(
                confidence_score=0.0,
                confidence_level="LOW",
                reranker_score=0.0,
                dense_score=0.0,
                bm25_score=0.0,
                rrf_score=0.0,
                language_match=False,
                language_confidence=language_confidence,
                supporting_chunks_count=0,
                evidence_agreement_score=0.0,
                query_coverage_score=0.0,
                rationale="No candidate passages retrieved from index",
            )

        top_candidate = candidates[0]
        
        # 1. Reranker Signal
        # Raw cross-encoder score or normalized score
        raw_rerank = top_candidate.score
        norm_rerank = 1.0 / (1.0 + math.exp(-raw_rerank)) if abs(raw_rerank) > 1.5 else max(0.0, min(1.0, raw_rerank))

        # 2. Dense & BM25 Signals
        dense_scores = [c.score for c in candidates if c.source == "dense"]
        bm25_scores = [c.score for c in candidates if c.source == "bm25"]
        norm_dense = max(dense_scores) if dense_scores else norm_rerank
        norm_bm25 = min(1.0, max(bm25_scores)) if bm25_scores else norm_rerank

        # 3. Language Match Signal
        cand_lang = (
            top_candidate.metadata.language
            if top_candidate.metadata and top_candidate.metadata.language
            else "en"
        )
        is_lang_match = (cand_lang == target_language) or (target_language == "all")
        lang_score = 1.0 if is_lang_match else 0.2

        # 4. Query Coverage & Evidence Agreement Signals
        coverage_score = self.compute_query_coverage(query, top_candidate.text)
        agreement_score = self.compute_evidence_agreement(candidates)

        # Supporting chunk count boost
        supporting_count = sum(1 for c in candidates if c.score >= (top_candidate.score * 0.7))
        support_multiplier = min(1.15, 0.90 + (supporting_count * 0.05))

        # Composite Multi-Signal Formula
        raw_composite = (
            (self.w_rerank * norm_rerank)
            + (self.w_dense * norm_dense)
            + (self.w_bm25 * norm_bm25)
            + (self.w_lang * lang_score)
            + (self.w_coverage * coverage_score)
        ) * support_multiplier

        # If language mismatch occurs, cap maximum confidence
        if not is_lang_match and target_language != "all":
            raw_composite = min(raw_composite, 0.60)

        # If zero query keyword overlap and moderate score, penalize
        if coverage_score == 0.0 and norm_rerank < 0.85:
            raw_composite *= 0.50

        confidence_score = round(max(0.0, min(1.0, raw_composite)), 4)

        # Tier Classification
        if confidence_score >= self.high_threshold:
            level = "HIGH"
            rationale = f"High confidence ({confidence_score:.2f} >= {self.high_threshold:.2f}): Strong local multi-evidence ground."
        elif confidence_score >= self.medium_threshold:
            level = "MEDIUM"
            rationale = f"Medium confidence ({confidence_score:.2f} in [{self.medium_threshold:.2f}, {self.high_threshold:.2f}]): Retrieval uncertain, expansion required."
        else:
            level = "LOW"
            rationale = f"Low confidence ({confidence_score:.2f} < {self.medium_threshold:.2f}): Local evidence insufficient, web fallback triggered."

        logger.info(
            f"RetrievalConfidenceGate: query='{query[:40]}' -> Score={confidence_score:.4f} Level={level} "
            f"[Rerank={norm_rerank:.2f}, Dense={norm_dense:.2f}, BM25={norm_bm25:.2f}, LangMatch={is_lang_match}, Coverage={coverage_score:.2f}]"
        )

        return RetrievalConfidence(
            confidence_score=confidence_score,
            confidence_level=level,
            reranker_score=round(norm_rerank, 4),
            dense_score=round(norm_dense, 4),
            bm25_score=round(norm_bm25, 4),
            rrf_score=round(top_candidate.score, 4),
            language_match=is_lang_match,
            language_confidence=language_confidence,
            supporting_chunks_count=supporting_count,
            evidence_agreement_score=round(agreement_score, 4),
            query_coverage_score=round(coverage_score, 4),
            rationale=rationale,
        )
