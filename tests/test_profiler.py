"""Tests for Sub-Millisecond Profiling and Latency Statistics Aggregator."""

import time
import pytest
from app.core.profiler import StageTimer, LatencyProfiler, LatencyStats


def test_stage_timer_measurement():
    """Verify StageTimer captures realistic elapsed milliseconds."""
    timer = StageTimer("test_stage")
    with timer:
        time.sleep(0.01)  # 10ms
    assert timer.elapsed_ms >= 8.0
    assert timer.elapsed_ms < 50.0


def test_latency_profiler_breakdown():
    """Verify LatencyProfiler aggregates per-stage timings and flags budget status."""
    profiler = LatencyProfiler(budget_limit_ms=200.0)
    profiler.start_pipeline()

    with profiler.measure("dense_retrieval"):
        time.sleep(0.005)

    with profiler.measure("bm25_retrieval"):
        time.sleep(0.003)

    profiler.record_stage("llm_ttft", 45.2)
    profiler.record_stage("llm_generation", 35.8)
    profiler.record_stage("guardrails", 8.1)

    breakdown = profiler.finish_pipeline()
    assert breakdown.dense_retrieval_ms >= 4.0
    assert breakdown.bm25_retrieval_ms >= 2.0
    assert breakdown.llm_ttft_ms == 45.2
    assert breakdown.llm_generation_ms == 35.8
    assert breakdown.guardrails_ms == 8.1
    assert breakdown.total_pipeline_ms > 0.0
    assert breakdown.met_budget is True


def test_latency_stats_percentiles():
    """Verify LatencyStats accurately calculates P50, P70, P90, P100."""
    stats = LatencyStats(budget_limit_ms=100.0)
    # Feed values 10, 20, 30, ..., 100
    values = [float(i * 10) for i in range(1, 11)]
    stats.add_many(values)

    metrics = stats.compute()
    assert metrics.total_requests == 10
    assert metrics.p50_ms == 55.0  # Median between 50 and 60
    assert metrics.p70_ms == 73.0  # 70th percentile
    assert metrics.p100_ms == 100.0  # Max value
    assert metrics.mean_ms == 55.0
    assert metrics.budget_violations == 0

    # Add a budget violation
    stats.add(250.0)
    metrics_updated = stats.compute()
    assert metrics_updated.total_requests == 11
    assert metrics_updated.budget_violations == 1
    assert metrics_updated.p100_ms == 250.0
    assert metrics_updated.violation_rate_pct > 0.0
