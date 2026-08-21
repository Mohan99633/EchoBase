"""EchoBase Benchmark Engine for MS MARCO-xI Retrieval Quality and Latency Evaluation."""

import asyncio
import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set
from pydantic import BaseModel, Field

from app.core.config import get_settings
from app.evaluation.metrics import (
    EvaluationMetrics,
    calculate_hit_rate,
    calculate_latency_percentiles,
    calculate_mrr,
    calculate_ndcg_at_k,
    calculate_recall_at_k,
)
from app.indexing.sqlite_fts import SQLiteFTSIndex
from app.retrieval.service import HybridRetrievalService

logger = logging.getLogger(__name__)


class GroundTruthQuery(BaseModel):
    """Ground truth query with associated relevant document IDs."""

    query_id: str
    query_text: str
    language: str
    relevant_doc_ids: Set[str] = Field(default_factory=set)


class BenchmarkPipelineResult(BaseModel):
    """Evaluation result for a single retrieval pipeline configuration."""

    pipeline_name: str
    language: str
    metrics: EvaluationMetrics
    latency_percentiles: Dict[str, float]


class BenchmarkReport(BaseModel):
    """Comprehensive multi-language, multi-pipeline benchmark report."""

    timestamp: float
    total_queries: int
    languages_evaluated: List[str]
    cutoff_k: int
    pipeline_summary: Dict[str, EvaluationMetrics]
    language_breakdown: Dict[str, Dict[str, EvaluationMetrics]]
    latency_summary: Dict[str, Dict[str, float]]


class MSMARCOBenchmarkRunner:
    """Automated benchmark runner for MS MARCO-xI evaluation."""

    def __init__(self, retrieval_service: Optional[HybridRetrievalService] = None):
        self.settings = get_settings()
        self.retrieval_service = retrieval_service or HybridRetrievalService()
        self.fts_index = SQLiteFTSIndex()

    def load_ground_truth_queries(
        self, language: str, limit: int = 50
    ) -> List[GroundTruthQuery]:
        """Extract ground truth queries where is_selected=1 from processed chunks or fallback corpus."""
        processed_dir = Path(self.settings.DATA_DIR) / "processed"
        jsonl_path = processed_dir / f"{language}_chunks.jsonl"

        queries_map: Dict[str, Set[str]] = {}
        query_texts: Dict[str, str] = {}

        if jsonl_path.exists():
            try:
                with open(jsonl_path, "r", encoding="utf-8") as f:
                    for line in f:
                        if not line.strip():
                            continue
                        chunk_dict = json.loads(line)
                        meta = chunk_dict.get("metadata", {}) or {}
                        extra = meta.get("extra", {}) or {}
                        is_sel = extra.get("is_selected", False)
                        q_text = extra.get("query") or meta.get("title") or ""
                        doc_id = chunk_dict.get("id") or meta.get("doc_id")

                        if q_text and is_sel:
                            chunk_id = chunk_dict.get("id")
                            raw_doc_id = meta.get("doc_id")
                            if q_text not in queries_map:
                                queries_map[q_text] = set()
                                query_texts[q_text] = q_text
                            if chunk_id:
                                queries_map[q_text].add(str(chunk_id))
                            if raw_doc_id:
                                queries_map[q_text].add(str(raw_doc_id))
                                queries_map[q_text].add(f"msmarco_{language}_{raw_doc_id}_chunk_0")
                                queries_map[q_text].add(f"msmarco_{language}_{raw_doc_id}")
            except Exception as e:
                logger.warning(f"Error reading {jsonl_path}: {e}")

        # Fallback to bundled corpus if not enough selected passages found
        if len(queries_map) < 3:
            from app.data.ingestion import MSMARCOIngestionManager
            mgr = MSMARCOIngestionManager()
            samples = mgr.get_bundled_sample_corpus(language)
            for s in samples:
                q = s.get("query")
                doc_id = s.get("doc_id")
                if q and doc_id:
                    if q not in queries_map:
                        queries_map[q] = set()
                        query_texts[q] = q
                    queries_map[q].add(f"msmarco_{language}_{doc_id}_chunk_0")
                    queries_map[q].add(doc_id)

        result_queries: List[GroundTruthQuery] = []
        for idx, (q_key, rel_docs) in enumerate(queries_map.items()):
            if idx >= limit:
                break
            result_queries.append(
                GroundTruthQuery(
                    query_id=f"q_{language}_{idx}",
                    query_text=query_texts[q_key],
                    language=language,
                    relevant_doc_ids=rel_docs,
                )
            )

        return result_queries

    async def evaluate_query(
        self,
        query: GroundTruthQuery,
        pipeline_name: str,
        k: int = 10,
    ) -> tuple[float, float, float, float, float]:
        """Execute a single query through the selected pipeline and compute metrics + latency."""
        t0 = time.perf_counter()
        ranked_doc_ids: List[str] = []

        if pipeline_name == "bm25_only":
            hits = self.fts_index.search(
                query_text=query.query_text,
                language=query.language,
                top_k=k,
            )
            ranked_doc_ids = [h.id for h in hits]

        elif pipeline_name == "dense_only":
            dense_hits = await self.retrieval_service.retriever._search_dense(
                query=query.query_text,
                top_k=k,
                language=query.language,
            )
            ranked_doc_ids = [h.id for h in dense_hits]

        elif pipeline_name == "hybrid_rrf":
            hybrid_hits = await self.retrieval_service.retriever.search(
                query=query.query_text,
                dense_top_k=k * 2,
                bm25_top_k=k * 2,
                hybrid_top_k=k,
                language=query.language,
            )
            ranked_doc_ids = [h.id for h in hybrid_hits]

        elif pipeline_name == "hybrid_reranked":
            results, _ = await self.retrieval_service.retrieve(
                query=query.query_text,
                top_k=k,
                language=query.language,
            )
            ranked_doc_ids = [h.id for h in results]

        latency_ms = (time.perf_counter() - t0) * 1000.0

        mrr = calculate_mrr(ranked_doc_ids, query.relevant_doc_ids, k=k)
        recall = calculate_recall_at_k(ranked_doc_ids, query.relevant_doc_ids, k=k)
        ndcg = calculate_ndcg_at_k(ranked_doc_ids, query.relevant_doc_ids, k=k)
        hit_rate = calculate_hit_rate(ranked_doc_ids, query.relevant_doc_ids, k=k)

        return mrr, recall, ndcg, hit_rate, latency_ms

    async def run_benchmark(
        self,
        languages: Optional[List[str]] = None,
        pipelines: Optional[List[str]] = None,
        samples_per_lang: int = 30,
        k: int = 10,
    ) -> BenchmarkReport:
        """Run full evaluation suite across specified languages and retrieval pipelines."""
        target_languages = languages or ["hi", "en", "ta", "te", "mr", "bn"]
        target_pipelines = pipelines or ["bm25_only", "dense_only", "hybrid_rrf", "hybrid_reranked"]

        pipeline_metrics: Dict[str, List[tuple]] = {p: [] for p in target_pipelines}
        lang_breakdown: Dict[str, Dict[str, EvaluationMetrics]] = {l: {} for l in target_languages}
        latency_summary: Dict[str, Dict[str, float]] = {}

        total_eval_queries = 0

        for lang in target_languages:
            gt_queries = self.load_ground_truth_queries(language=lang, limit=samples_per_lang)
            if not gt_queries:
                continue

            total_eval_queries += len(gt_queries)

            for pipe in target_pipelines:
                pipe_scores = []
                for q in gt_queries:
                    mrr, rec, ndcg, hr, lat = await self.evaluate_query(q, pipe, k=k)
                    pipe_scores.append((mrr, rec, ndcg, hr, lat))
                    pipeline_metrics[pipe].append((mrr, rec, ndcg, hr, lat))

                if pipe_scores:
                    mrrs = [s[0] for s in pipe_scores]
                    recalls = [s[1] for s in pipe_scores]
                    ndcgs = [s[2] for s in pipe_scores]
                    hrs = [s[3] for s in pipe_scores]
                    lats = [s[4] for s in pipe_scores]
                    lat_p = calculate_latency_percentiles(lats)

                    lang_breakdown[lang][pipe] = EvaluationMetrics(
                        mrr_at_k=round(sum(mrrs) / len(mrrs), 4),
                        recall_at_k=round(sum(recalls) / len(recalls), 4),
                        ndcg_at_k=round(sum(ndcgs) / len(ndcgs), 4),
                        hit_rate_at_k=round(sum(hrs) / len(hrs), 4),
                        queries_evaluated=len(pipe_scores),
                        k=k,
                        avg_latency_ms=lat_p["mean"],
                        p95_latency_ms=lat_p["p95"],
                    )

        pipeline_summary: Dict[str, EvaluationMetrics] = {}
        for pipe, scores in pipeline_metrics.items():
            if scores:
                mrrs = [s[0] for s in scores]
                recalls = [s[1] for s in scores]
                ndcgs = [s[2] for s in scores]
                hrs = [s[3] for s in scores]
                lats = [s[4] for s in scores]
                lat_p = calculate_latency_percentiles(lats)
                latency_summary[pipe] = lat_p

                pipeline_summary[pipe] = EvaluationMetrics(
                    mrr_at_k=round(sum(mrrs) / len(mrrs), 4),
                    recall_at_k=round(sum(recalls) / len(recalls), 4),
                    ndcg_at_k=round(sum(ndcgs) / len(ndcgs), 4),
                    hit_rate_at_k=round(sum(hrs) / len(hrs), 4),
                    queries_evaluated=len(scores),
                    k=k,
                    avg_latency_ms=lat_p["mean"],
                    p95_latency_ms=lat_p["p95"],
                )

        return BenchmarkReport(
            timestamp=time.time(),
            total_queries=total_eval_queries,
            languages_evaluated=target_languages,
            cutoff_k=k,
            pipeline_summary=pipeline_summary,
            language_breakdown=lang_breakdown,
            latency_summary=latency_summary,
        )
