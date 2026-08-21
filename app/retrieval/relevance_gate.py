"""EchoBase Relevance Threshold Gate & Anti-Hallucination Filter.

Enforces minimum semantic relevance thresholds, preventing low-confidence or
irrelevant context from reaching the LLM and causing hallucinations.
"""

import logging
from typing import List, Optional, Tuple
from app.core.config import get_settings
from app.core.schemas import SearchResult

logger = logging.getLogger(__name__)


class RelevanceGate:
    """Filters retrieved candidates against relevance thresholds and enforces no-result safety."""

    CONTROLLED_NO_RESULT_MESSAGE = "I couldn't find reliable information in the knowledge base for your query."

    def __init__(self, min_confidence_threshold: Optional[float] = None):
        self.settings = get_settings()
        self.min_confidence_threshold = (
            min_confidence_threshold
            if min_confidence_threshold is not None
            else getattr(self.settings, "RELEVANCE_THRESHOLD", 0.35)
        )

    def evaluate_candidates(
        self,
        candidates: List[SearchResult],
        query: str,
        target_language: Optional[str] = None,
    ) -> Tuple[bool, List[SearchResult], str]:
        """Evaluate if retrieved candidates pass relevance threshold.

        Returns:
            (is_valid, filtered_candidates, status_message)
        """
        if not candidates:
            return False, [], self.CONTROLLED_NO_RESULT_MESSAGE

        # Filter out candidates below the minimum confidence threshold
        passed_candidates = [
            c for c in candidates if c.score >= self.min_confidence_threshold
        ]

        if not passed_candidates:
            logger.info(
                f"All {len(candidates)} retrieved candidates fell below the relevance threshold "
                f"({self.min_confidence_threshold:.2f}). Top candidate score: {candidates[0].score:.4f}"
            )
            return False, [], self.CONTROLLED_NO_RESULT_MESSAGE

        # Check for query keyword/semantic relevance
        top_cand = passed_candidates[0]
        query_terms = set(query.lower().split())
        text_lower = top_cand.text.lower()
        has_overlap = any(term in text_lower for term in query_terms if len(term) > 2)

        if not has_overlap and top_cand.score < 0.85:
            logger.warning(
                f"Top candidate lacks keyword overlap with query '{query}'. Suppressing low-confidence context."
            )
            return False, [], self.CONTROLLED_NO_RESULT_MESSAGE

        return True, passed_candidates, "Relevance threshold passed."
