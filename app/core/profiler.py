"""EchoBase High-Precision Latency Profiling and Metrics Harness."""

import math
import time
from contextlib import contextmanager
from typing import Dict, Generator, List, Optional
from app.core.schemas import LatencyBreakdown, PipelineMetrics


class StageTimer:
    """High-precision stage timer using performance counters."""

    def __init__(self, name: str):
        self.name = name
        self.start_time: Optional[float] = None
        self.end_time: Optional[float] = None
        self.elapsed_ms: float = 0.0

    def start(self) -> "StageTimer":
        self.start_time = time.perf_counter()
        return self

    def stop(self) -> float:
        if self.start_time is None:
            raise RuntimeError(f"Timer '{self.name}' was not started.")
        self.end_time = time.perf_counter()
        self.elapsed_ms = (self.end_time - self.start_time) * 1000.0
        return self.elapsed_ms

    def __enter__(self) -> "StageTimer":
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.stop()


class LatencyProfiler:
    """Tracks latency across all execution stages of a single RAG request."""

    def __init__(self, budget_limit_ms: float = 200.0):
        self.budget_limit_ms = budget_limit_ms
        self.timings: Dict[str, float] = {}
        self.overall_start: Optional[float] = None
        self.overall_end: Optional[float] = None

    def start_pipeline(self) -> None:
        self.overall_start = time.perf_counter()

    def record_stage(self, stage_name: str, duration_ms: float) -> None:
        self.timings[stage_name] = max(0.0, duration_ms)

    @contextmanager
    def measure(self, stage_name: str) -> Generator[StageTimer, None, None]:
        """Context manager to measure and automatically record a stage's latency."""
        timer = StageTimer(stage_name)
        timer.start()
        try:
            yield timer
        finally:
            timer.stop()
            self.timings[stage_name] = timer.elapsed_ms

    def finish_pipeline(self) -> LatencyBreakdown:
        if self.overall_start is not None:
            self.overall_end = time.perf_counter()
            total_measured = (self.overall_end - self.overall_start) * 1000.0
        else:
            total_measured = sum(self.timings.values())

        breakdown = LatencyBreakdown(
            stt_ms=self.timings.get("stt", 0.0),
            preprocess_ms=self.timings.get("preprocess", 0.0),
            dense_retrieval_ms=self.timings.get("dense_retrieval", 0.0),
            bm25_retrieval_ms=self.timings.get("bm25_retrieval", 0.0),
            hybrid_fusion_ms=self.timings.get("hybrid_fusion", 0.0),
            rerank_ms=self.timings.get("rerank", 0.0),
            relevance_gate_ms=self.timings.get("relevance_gate", 0.0),
            context_construction_ms=self.timings.get("context_construction", 0.0),
            llm_ttft_ms=self.timings.get("llm_ttft", 0.0),
            llm_generation_ms=self.timings.get("llm_generation", 0.0),
            guardrails_ms=self.timings.get("guardrails", 0.0),
            total_pipeline_ms=total_measured,
            met_budget=(total_measured <= self.budget_limit_ms),
            budget_limit_ms=self.budget_limit_ms,
        )
        return breakdown


class LatencyStats:
    """Aggregates and calculates percentiles (P50, P70, P90, P99, P100) for benchmark sets."""

    def __init__(self, budget_limit_ms: float = 200.0):
        self.budget_limit_ms = budget_limit_ms
        self.latencies: List[float] = []

    def add(self, latency_ms: float) -> None:
        self.latencies.append(float(latency_ms))

    def add_many(self, latencies_ms: List[float]) -> None:
        for l in latencies_ms:
            self.add(l)

    def percentile(self, p: float) -> float:
        """Calculate p-th percentile (0.0 <= p <= 1.0) using nearest-rank / interpolation."""
        if not self.latencies:
            return 0.0
        sorted_vals = sorted(self.latencies)
        k = (len(sorted_vals) - 1) * p
        f = math.floor(k)
        c = math.ceil(k)
        if f == c:
            return sorted_vals[int(k)]
        d0 = sorted_vals[int(f)] * (c - k)
        d1 = sorted_vals[int(c)] * (k - f)
        return d0 + d1

    def compute(self) -> PipelineMetrics:
        """Compute full statistical summary."""
        if not self.latencies:
            return PipelineMetrics(budget_limit_ms=self.budget_limit_ms)

        total = len(self.latencies)
        violations = sum(1 for l in self.latencies if l > self.budget_limit_ms)
        mean_val = sum(self.latencies) / total

        return PipelineMetrics(
            total_requests=total,
            p50_ms=round(self.percentile(0.50), 3),
            p70_ms=round(self.percentile(0.70), 3),
            p90_ms=round(self.percentile(0.90), 3),
            p99_ms=round(self.percentile(0.99), 3),
            p100_ms=round(max(self.latencies), 3),
            mean_ms=round(mean_val, 3),
            budget_violations=violations,
            violation_rate_pct=round((violations / total) * 100.0, 2),
        )

    def reset(self) -> None:
        self.latencies.clear()


# Global metrics tracker singleton
global_metrics_tracker = LatencyStats(budget_limit_ms=200.0)
