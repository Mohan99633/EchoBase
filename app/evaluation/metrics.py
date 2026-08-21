"""EchoBase Evaluation Metrics Engine for Information Retrieval (IR) and RAG Benchmarking."""

import math
from typing import Any, Dict, List, Sequence, Set
from pydantic import BaseModel, Field


class EvaluationMetrics(BaseModel):
    """Container for standard IR evaluation metrics."""

    mrr_at_k: float = Field(default=0.0, description="Mean Reciprocal Rank @ K (0.0 - 1.0)")
    recall_at_k: float = Field(default=0.0, description="Recall @ K / Proportion of relevant retrieved (0.0 - 1.0)")
    ndcg_at_k: float = Field(default=0.0, description="Normalized Discounted Cumulative Gain @ K (0.0 - 1.0)")
    hit_rate_at_k: float = Field(default=0.0, description="Hit Rate / Success Rate @ K (0.0 - 1.0)")
    queries_evaluated: int = Field(default=0, description="Number of test queries evaluated")
    k: int = Field(default=10, description="Evaluation cutoff depth K")
    avg_latency_ms: float = Field(default=0.0, description="Mean retrieval latency in milliseconds")
    p95_latency_ms: float = Field(default=0.0, description="95th percentile latency in milliseconds")


def _is_doc_match(candidate_id: str, relevant_doc_ids: Set[str]) -> bool:
    """Robust document identifier match check across raw and prefixed chunk IDs."""
    if candidate_id in relevant_doc_ids:
        return True
    
    # Check substring or base query ID matching
    for rel_id in relevant_doc_ids:
        if not rel_id:
            continue
        if rel_id == candidate_id:
            return True
        if rel_id in candidate_id or candidate_id in rel_id:
            return True
    return False


def calculate_mrr(ranked_doc_ids: Sequence[str], relevant_doc_ids: Set[str], k: int = 10) -> float:
    """Calculate Mean Reciprocal Rank (MRR@K) for a single query."""
    for rank, doc_id in enumerate(ranked_doc_ids[:k], start=1):
        if _is_doc_match(doc_id, relevant_doc_ids):
            return 1.0 / rank
    return 0.0


def calculate_recall_at_k(ranked_doc_ids: Sequence[str], relevant_doc_ids: Set[str], k: int = 10) -> float:
    """Calculate Recall@K (proportion of relevant documents found in top-k)."""
    if not relevant_doc_ids:
        return 0.0
    
    hits = 0
    for rel_id in relevant_doc_ids:
        for retrieved in ranked_doc_ids[:k]:
            if _is_doc_match(retrieved, {rel_id}):
                hits += 1
                break
    return hits / len(relevant_doc_ids)


def calculate_hit_rate(ranked_doc_ids: Sequence[str], relevant_doc_ids: Set[str], k: int = 10) -> float:
    """Calculate HitRate@K (1.0 if at least one relevant document is in top-k, else 0.0)."""
    for doc_id in ranked_doc_ids[:k]:
        if _is_doc_match(doc_id, relevant_doc_ids):
            return 1.0
    return 0.0


def calculate_ndcg_at_k(ranked_doc_ids: Sequence[str], relevant_doc_ids: Set[str], k: int = 10) -> float:
    """Calculate Normalized Discounted Cumulative Gain (NDCG@K) with binary relevance."""
    if not relevant_doc_ids:
        return 0.0

    dcg = 0.0
    for rank, doc_id in enumerate(ranked_doc_ids[:k], start=1):
        if _is_doc_match(doc_id, relevant_doc_ids):
            dcg += 1.0 / math.log2(rank + 1)

    num_ideal = min(len(relevant_doc_ids), k)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, num_ideal + 1))

    if idcg == 0.0:
        return 0.0

    return min(1.0, dcg / idcg)


def calculate_latency_percentiles(latencies_ms: Sequence[float]) -> Dict[str, float]:
    """Compute statistical percentiles for latency distribution."""
    if not latencies_ms:
        return {"min": 0.0, "mean": 0.0, "p50": 0.0, "p90": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0}

    sorted_lats = sorted(latencies_ms)
    n = len(sorted_lats)

    def percentile(p: float) -> float:
        idx = int(math.ceil(p * n)) - 1
        return sorted_lats[max(0, min(idx, n - 1))]

    return {
        "min": round(sorted_lats[0], 2),
        "mean": round(sum(sorted_lats) / n, 2),
        "p50": round(percentile(0.50), 2),
        "p90": round(percentile(0.90), 2),
        "p95": round(percentile(0.95), 2),
        "p99": round(percentile(0.99), 2),
        "max": round(sorted_lats[-1], 2),
    }
