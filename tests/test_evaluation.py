"""Unit and Integration Tests for EchoBase Evaluation & Benchmarks Engine."""

import pytest
from app.evaluation.metrics import (
    calculate_hit_rate,
    calculate_latency_percentiles,
    calculate_mrr,
    calculate_ndcg_at_k,
    calculate_recall_at_k,
)
from app.evaluation.benchmark import GroundTruthQuery, MSMARCOBenchmarkRunner


def test_mrr_calculation():
    """Test Mean Reciprocal Rank (MRR@K) computation."""
    relevant = {"doc_1", "doc_2"}

    # Relevant item at rank 1 -> MRR = 1.0
    assert calculate_mrr(["doc_1", "doc_3", "doc_4"], relevant, k=10) == 1.0

    # Relevant item at rank 2 -> MRR = 0.5
    assert calculate_mrr(["doc_3", "doc_1", "doc_4"], relevant, k=10) == 0.5

    # Relevant item at rank 4 -> MRR = 0.25
    assert calculate_mrr(["doc_3", "doc_4", "doc_5", "doc_2"], relevant, k=10) == 0.25

    # Relevant item beyond cutoff k=3 -> MRR = 0.0
    assert calculate_mrr(["doc_3", "doc_4", "doc_5", "doc_1"], relevant, k=3) == 0.0


def test_recall_at_k_calculation():
    """Test Recall@K calculation with multiple relevant documents."""
    relevant = {"doc_1", "doc_2", "doc_3", "doc_4"}

    # Found 2 out of 4 relevant in top 3 -> Recall = 0.5
    assert calculate_recall_at_k(["doc_1", "doc_2", "doc_9"], relevant, k=3) == 0.5

    # Found all 4 relevant in top 5 -> Recall = 1.0
    assert calculate_recall_at_k(["doc_1", "doc_2", "doc_3", "doc_4", "doc_9"], relevant, k=5) == 1.0

    # Found 0 -> Recall = 0.0
    assert calculate_recall_at_k(["doc_9", "doc_8"], relevant, k=10) == 0.0


def test_ndcg_at_k_calculation():
    """Test NDCG@K calculation with logarithmic ranking penalty."""
    relevant = {"doc_1"}

    # Perfect ranking at rank 1 -> NDCG = 1.0
    ndcg_top1 = calculate_ndcg_at_k(["doc_1", "doc_2", "doc_3"], relevant, k=5)
    assert pytest.approx(ndcg_top1, 0.001) == 1.0

    # Rank 2 -> NDCG = (1/log2(3)) / (1/log2(2)) = 0.6309
    ndcg_top2 = calculate_ndcg_at_k(["doc_2", "doc_1", "doc_3"], relevant, k=5)
    assert pytest.approx(ndcg_top2, 0.01) == 0.6309

    # Rank 10 -> NDCG should be significantly lower
    ndcg_top10 = calculate_ndcg_at_k(["d0", "d1", "d2", "d3", "d4", "d5", "d6", "d7", "d8", "doc_1"], relevant, k=10)
    assert 0.0 < ndcg_top10 < ndcg_top2


def test_hit_rate_calculation():
    """Test HitRate@K binary indicator."""
    relevant = {"doc_x"}
    assert calculate_hit_rate(["doc_a", "doc_x", "doc_b"], relevant, k=3) == 1.0
    assert calculate_hit_rate(["doc_a", "doc_b"], relevant, k=2) == 0.0


def test_latency_percentiles():
    """Test min, mean, median, p95, p99 latency summary."""
    latencies = [10.0, 12.0, 15.0, 20.0, 25.0, 30.0, 50.0, 100.0]
    p = calculate_latency_percentiles(latencies)
    assert p["min"] == 10.0
    assert p["max"] == 100.0
    assert p["p50"] > 0
    assert p["p95"] >= p["p50"]


@pytest.mark.asyncio
async def test_benchmark_runner_sample_evaluation():
    """Test MSMARCOBenchmarkRunner against ground-truth queries."""
    runner = MSMARCOBenchmarkRunner()
    queries = runner.load_ground_truth_queries(language="hi", limit=3)
    assert len(queries) > 0

    mrr, rec, ndcg, hr, lat = await runner.evaluate_query(queries[0], "bm25_only", k=5)
    assert 0.0 <= mrr <= 1.0
    assert 0.0 <= rec <= 1.0
    assert lat > 0.0
