"""EchoBase Parallel Hybrid Retrieval, Linear / RRF Fusion, and Language-Aware Scoring Engine."""

import asyncio
import logging
import time
from typing import Dict, List, Optional
from app.core.config import get_settings
from app.core.interfaces import BaseEmbedder, BaseLexicalIndex, BaseVectorStore
from app.core.profiler import LatencyProfiler
from app.core.schemas import DocumentMetadata, SearchResult

logger = logging.getLogger(__name__)


class HybridRetriever:
    """Combines Dense Vector Search and Lexical BM25 Search with Language-Aware Hybrid Fusion."""

    def __init__(
        self,
        vector_store: BaseVectorStore,
        lexical_index: BaseLexicalIndex,
        embedder: BaseEmbedder,
        rrf_k: int = 60,
        dense_weight: float = 0.5,
        bm25_weight: float = 0.5,
        language_boost_factor: float = 1.35,
    ):
        self.settings = get_settings()
        self.vector_store = vector_store
        self.lexical_index = lexical_index
        self.embedder = embedder
        self.rrf_k = rrf_k or self.settings.RRF_K
        self.dense_weight = dense_weight if dense_weight is not None else self.settings.HYBRID_ALPHA
        self.bm25_weight = bm25_weight if bm25_weight is not None else self.settings.HYBRID_BETA
        self.language_boost_factor = language_boost_factor or self.settings.LANGUAGE_BOOST_FACTOR

    def fuse_candidates(
        self,
        dense_results: List[SearchResult],
        bm25_results: List[SearchResult],
        target_language: Optional[str] = None,
        top_k: int = 10,
        mode: str = "rrf",
    ) -> List[SearchResult]:
        """Merge ranked results from dense and BM25 search using RRF or linear combination with language boosting."""
        scores: Dict[str, float] = {}
        chunk_map: Dict[str, SearchResult] = {}

        if mode == "linear":
            # Linear score combination
            for res in dense_results:
                chunk_map[res.id] = res
                scores[res.id] = scores.get(res.id, 0.0) + (res.score * self.dense_weight)

            for res in bm25_results:
                if res.id not in chunk_map:
                    chunk_map[res.id] = res
                scores[res.id] = scores.get(res.id, 0.0) + (res.score * self.bm25_weight)
        else:
            # Reciprocal Rank Fusion (RRF)
            for rank, res in enumerate(dense_results, start=1):
                chunk_map[res.id] = res
                dense_score = self.dense_weight / (self.rrf_k + rank)
                scores[res.id] = scores.get(res.id, 0.0) + dense_score

            for rank, res in enumerate(bm25_results, start=1):
                if res.id not in chunk_map:
                    chunk_map[res.id] = res
                bm25_score = self.bm25_weight / (self.rrf_k + rank)
                scores[res.id] = scores.get(res.id, 0.0) + bm25_score

        # Apply language-aware multiplier
        if target_language:
            for chunk_id, res in chunk_map.items():
                chunk_lang = (res.metadata and res.metadata.language) or "en"
                if chunk_lang == target_language:
                    scores[chunk_id] = scores[chunk_id] * self.language_boost_factor
                elif chunk_lang == "en":
                    pass  # Retain neutral score for English
                else:
                    # Deprioritize mismatched language
                    scores[chunk_id] = scores[chunk_id] * 0.70

        # Sort by final combined score descending
        sorted_candidates = sorted(
            scores.items(), key=lambda item: item[1], reverse=True
        )[:top_k]

        fused_results: List[SearchResult] = []
        for rank, (chunk_id, score_val) in enumerate(sorted_candidates, start=1):
            orig = chunk_map[chunk_id]
            fused_results.append(
                SearchResult(
                    id=orig.id,
                    text=orig.text,
                    score=round(float(score_val), 6),
                    rank=rank,
                    source="hybrid",
                    metadata=orig.metadata,
                )
            )

        return fused_results

    def reciprocal_rank_fusion(
        self,
        dense_results: List[SearchResult],
        bm25_results: List[SearchResult],
        top_k: int = 10,
    ) -> List[SearchResult]:
        """Alias for backward compatibility."""
        return self.fuse_candidates(
            dense_results=dense_results,
            bm25_results=bm25_results,
            top_k=top_k,
            mode="rrf",
        )

    async def _search_dense(self, query: str, top_k: int, language: Optional[str] = None) -> List[SearchResult]:
        """Generate query embedding and perform vector search with optional language filter."""
        query_vector = await self.embedder.embed_query(query)
        return await self.vector_store.search(query_vector=query_vector, top_k=top_k, language=language)

    async def _search_bm25(self, query: str, top_k: int, language: Optional[str] = None) -> List[SearchResult]:
        """Perform BM25 search with optional language filter."""
        res = self.lexical_index.search(query=query, top_k=top_k, language=language)
        if asyncio.iscoroutine(res):
            return await res
        return res

    async def search(
        self,
        query: str,
        dense_top_k: int = 20,
        bm25_top_k: int = 20,
        hybrid_top_k: int = 10,
        profiler: Optional[LatencyProfiler] = None,
        language: Optional[str] = None,
    ) -> List[SearchResult]:
        """Execute parallel Dense + BM25 search and apply Language-Aware Hybrid Fusion."""
        t_dense_ms = 0.0
        t_bm25_ms = 0.0

        async def timed_dense():
            nonlocal t_dense_ms
            t0 = time.perf_counter()
            res = await self._search_dense(query, dense_top_k, language=language)
            t_dense_ms = (time.perf_counter() - t0) * 1000.0
            return res

        async def timed_bm25():
            nonlocal t_bm25_ms
            t0 = time.perf_counter()
            res = await self._search_bm25(query, bm25_top_k, language=language)
            t_bm25_ms = (time.perf_counter() - t0) * 1000.0
            return res

        dense_task = asyncio.create_task(timed_dense())
        bm25_task = asyncio.create_task(timed_bm25())

        dense_results, bm25_results = await asyncio.gather(dense_task, bm25_task)

        if profiler:
            profiler.record_stage("dense_retrieval", t_dense_ms)
            profiler.record_stage("bm25_retrieval", t_bm25_ms)

        # Fuse candidate sets with language awareness
        t_fuse_start = time.perf_counter()
        fused = self.fuse_candidates(
            dense_results=dense_results,
            bm25_results=bm25_results,
            target_language=language,
            top_k=hybrid_top_k,
        )
        if profiler:
            profiler.record_stage("hybrid_fusion", (time.perf_counter() - t_fuse_start) * 1000.0)

        return fused
