"""EchoBase Cross-Encoder Reranking Engine with Diversity Filtering & Sigmoid Scoring."""

import asyncio
import logging
import math
from typing import Any, Dict, List, Optional
import numpy as np

from app.core.config import get_settings
from app.core.interfaces import BaseReranker
from app.core.schemas import SearchResult

logger = logging.getLogger(__name__)


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, x))))


class MockReranker(BaseReranker):
    """Deterministic, fast heuristic reranker scoring based on token overlap & exact matches."""

    def __init__(self, max_per_doc: int = 2):
        self.max_per_doc = max_per_doc

    async def rerank(
        self, query: str, candidates: List[SearchResult], top_k: int = 5
    ) -> List[SearchResult]:
        if not candidates:
            return []

        query_words = set(query.lower().split())
        scored: List[tuple[float, SearchResult]] = []

        for c in candidates:
            text_lower = c.text.lower()
            doc_words = set(text_lower.split())
            overlap = len(query_words.intersection(doc_words))
            exact_bonus = 3.0 if any(qw in text_lower for qw in query_words if len(qw) > 2) else 0.0
            heuristic_score = float((overlap * 1.5) + exact_bonus + (c.score * 0.2))
            # Normalize heuristic to 0.0 - 1.0 with high confidence for exact keyword matches
            norm_score = min(0.95, max(0.10, heuristic_score / (len(query_words) + 1.0))) if query_words else 0.5
            scored.append((norm_score, c))

        scored.sort(key=lambda item: item[0], reverse=True)

        # Apply diversity filter
        reranked: List[SearchResult] = []
        doc_counts: Dict[str, int] = {}

        for score, orig in scored:
            raw_doc_id = (orig.metadata and orig.metadata.doc_id) or orig.id
            parent_id = raw_doc_id.split("_p")[0] if "_p" in raw_doc_id else raw_doc_id
            
            count = doc_counts.get(parent_id, 0)
            if count >= self.max_per_doc:
                continue
            doc_counts[parent_id] = count + 1

            reranked.append(
                SearchResult(
                    id=orig.id,
                    text=orig.text,
                    score=round(float(score), 4),
                    rank=len(reranked) + 1,
                    source="reranked",
                    metadata=orig.metadata,
                )
            )
            if len(reranked) >= top_k:
                break

        return reranked


class LocalCrossEncoderReranker(BaseReranker):
    """Local Cross-Encoder reranker using SentenceTransformers with Diversity Control."""

    _model_cache: Dict[str, Any] = {}

    def __init__(
        self,
        model_name: Optional[str] = None,
        device: Optional[str] = None,
        max_length: int = 128,
        max_per_doc: Optional[int] = None,
    ):
        self.settings = get_settings()
        self.model_name = model_name or self.settings.RERANKER_MODEL_NAME
        self.device = device or ("cuda" if self.settings.DEVICE == "cuda" else "cpu")
        self.max_length = max_length
        self.max_per_doc = max_per_doc or self.settings.DIVERSITY_MAX_PER_DOC
        self._model = None

    def _load_model(self):
        """Lazy load CrossEncoder model with class-level caching."""
        if self._model is not None:
            return

        cache_key = f"{self.model_name}_{self.device}_{self.max_length}"
        if cache_key in LocalCrossEncoderReranker._model_cache:
            self._model = LocalCrossEncoderReranker._model_cache[cache_key]
            return

        if self.model_name.startswith("mock") or self.settings.is_cloud_mode or self.settings.ENVIRONMENT == "test":
            fallback = MockReranker(max_per_doc=self.max_per_doc)
            LocalCrossEncoderReranker._model_cache[cache_key] = fallback
            self._model = fallback
            return

        try:
            import importlib
            st_module = importlib.import_module("sentence_transformers")
            CrossEncoder = getattr(st_module, "CrossEncoder")

            logger.info(f"Loading CrossEncoder reranker '{self.model_name}' on device '{self.device}'...")
            model = CrossEncoder(
                self.model_name,
                device=self.device,
                max_length=self.max_length,
            )
            logger.info(f"Loaded CrossEncoder '{self.model_name}'")
            LocalCrossEncoderReranker._model_cache[cache_key] = model
            self._model = model
        except Exception as e:
            logger.warning(
                f"Could not load CrossEncoder '{self.model_name}': {e}. "
                f"Falling back to MockReranker."
            )
            fallback = MockReranker(max_per_doc=self.max_per_doc)
            LocalCrossEncoderReranker._model_cache[cache_key] = fallback
            self._model = fallback

    def _sync_predict(self, pairs: List[List[str]]) -> List[float]:
        self._load_model()
        if isinstance(self._model, MockReranker):
            return [1.0] * len(pairs)
        try:
            import torch
            with torch.inference_mode():
                raw_scores = self._model.predict(pairs, show_progress_bar=False)
        except Exception:
            raw_scores = self._model.predict(pairs, show_progress_bar=False)
        scores_arr = raw_scores if isinstance(raw_scores, np.ndarray) else np.array(raw_scores)
        # Apply sigmoid normalization to raw cross-encoder logits
        norm_scores = [_sigmoid(float(s)) for s in scores_arr]
        return norm_scores

    async def rerank(
        self, query: str, candidates: List[SearchResult], top_k: int = 5
    ) -> List[SearchResult]:
        """Score candidate pairs (query, candidate.text) and reorder with diversity."""
        if not candidates:
            return []

        self._load_model()
        if isinstance(self._model, MockReranker):
            return await self._model.rerank(query, candidates, top_k=top_k)

        # Rerank top 8 candidates for sub-15ms rerank latency
        eval_candidates = candidates[:max(top_k * 2, 8)]
        pairs = [[query, c.text[:250]] for c in eval_candidates]
        loop = asyncio.get_running_loop()
        scores = await loop.run_in_executor(None, self._sync_predict, pairs)

        scored_candidates = list(zip(scores, eval_candidates))
        scored_candidates.sort(key=lambda item: item[0], reverse=True)

        # Apply diversity filter
        reranked: List[SearchResult] = []
        doc_counts: Dict[str, int] = {}

        for score, orig in scored_candidates:
            raw_doc_id = (orig.metadata and orig.metadata.doc_id) or orig.id
            parent_id = raw_doc_id.split("_p")[0] if "_p" in raw_doc_id else raw_doc_id

            count = doc_counts.get(parent_id, 0)
            if count >= self.max_per_doc:
                continue
            doc_counts[parent_id] = count + 1

            reranked.append(
                SearchResult(
                    id=orig.id,
                    text=orig.text,
                    score=round(float(score), 4),
                    rank=len(reranked) + 1,
                    source="reranked",
                    metadata=orig.metadata,
                )
            )
            if len(reranked) >= top_k:
                break

        return reranked
