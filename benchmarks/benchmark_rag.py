"""EchoBase Performance Benchmark Suite (Sub-200ms Validation & Percentile Profiling)."""

import argparse
import asyncio
import csv
import json
import logging
import platform
import sys
import time
from pathlib import Path
from typing import Any, Dict, List
import numpy as np

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

if sys.stdout.encoding != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

from app.core.config import get_settings
from app.core.schemas import QueryRequest
from app.indexing.bm25_index import BM25Index
from app.indexing.embeddings import LocalSentenceEmbedder, MockEmbedder
from app.indexing.vector_store import QdrantVectorStore
from app.llm.generator import LocalLLMGenerator, MockLLMGenerator
from app.orchestrator.pipeline import RAGOrchestrator
from app.retrieval.reranker import LocalCrossEncoderReranker, MockReranker
from app.retrieval.service import HybridRetrievalService

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("benchmark")


async def run_benchmark(
    iterations: int = 100,
    use_mock: bool = True,
    top_k: int = 3,
    output_dir: Path | None = None,
):
    settings = get_settings()
    benchmark_dir = Path(__file__).resolve().parent
    dataset_path = benchmark_dir / "dataset.json"

    with open(dataset_path, "r", encoding="utf-8") as f:
        query_set = json.load(f)

    logger.info(f"Loaded {len(query_set)} base benchmark queries from {dataset_path.name}")

    # Build orchestrator
    embedder = MockEmbedder() if use_mock else LocalSentenceEmbedder()
    vector_store = QdrantVectorStore()
    bm25 = BM25Index()

    # Load all processed corpus chunks
    from app.data.storage import ChunkStorage
    all_chunks = []
    processed_dir = settings.DATA_DIR / "processed"
    if processed_dir.exists():
        for chunk_file in processed_dir.glob("*_chunks.jsonl"):
            try:
                chunks = ChunkStorage.load_chunks_from_jsonl(chunk_file)
                all_chunks.extend(chunks)
            except Exception:
                pass

    if all_chunks:
        bm25.index_sync(all_chunks)

    reranker = MockReranker() if use_mock else LocalCrossEncoderReranker()
    retrieval_svc = HybridRetrievalService(
        embedder=embedder,
        vector_store=vector_store,
        lexical_index=bm25,
        reranker=reranker,
    )
    generator = MockLLMGenerator() if use_mock else LocalLLMGenerator()

    orchestrator = RAGOrchestrator(
        retrieval_service=retrieval_svc,
        generator=generator,
    )

    # 1. Warm-up Phase
    logger.info("Running warm-up queries to pre-warm caches and buffers...")
    for item in query_set[:5]:
        await orchestrator.query(QueryRequest(query=item["query"], language=item["language"], top_k=top_k))

    # 2. Main Benchmark Loop
    logger.info(f"Executing {iterations} benchmark iterations across 6 languages...")
    records: List[Dict[str, Any]] = []

    for i in range(iterations):
        item = query_set[i % len(query_set)]
        req = QueryRequest(query=item["query"], language=item["language"], top_k=top_k)
        
        t0 = time.perf_counter()
        resp = await orchestrator.query(req)
        wall_ms = (time.perf_counter() - t0) * 1000.0

        lat = resp.latency
        records.append({
            "iteration": i + 1,
            "query_id": item["id"],
            "language": item["language"],
            "query": item["query"],
            "answer": resp.answer,
            "is_grounded": resp.grounding.is_grounded if resp.grounding else True,
            "total_ms": lat.total_pipeline_ms,
            "wall_ms": round(wall_ms, 2),
            "dense_ms": lat.dense_retrieval_ms,
            "bm25_ms": lat.bm25_retrieval_ms,
            "rerank_ms": lat.rerank_ms,
            "llm_ttft_ms": lat.llm_ttft_ms,
            "llm_gen_ms": lat.llm_generation_ms,
            "guardrail_ms": lat.guardrails_ms,
        })

    # 3. Compute Percentiles
    totals = [r["total_ms"] for r in records]
    p50 = float(np.percentile(totals, 50))
    p70 = float(np.percentile(totals, 70))
    p90 = float(np.percentile(totals, 90))
    p99 = float(np.percentile(totals, 99))
    p100 = float(np.percentile(totals, 100))
    mean_lat = float(np.mean(totals))

    results_summary = {
        "metadata": {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "os": platform.system(),
            "os_release": platform.release(),
            "cpu": platform.processor(),
            "python_version": platform.python_version(),
            "iterations": iterations,
            "unique_queries": len(query_set),
            "use_mock": use_mock,
            "budget_ms": settings.LATENCY_BUDGET_TOTAL_MS,
        },
        "percentiles": {
            "p50_ms": round(p50, 2),
            "p70_ms": round(p70, 2),
            "p90_ms": round(p90, 2),
            "p99_ms": round(p99, 2),
            "p100_ms": round(p100, 2),
            "mean_ms": round(mean_lat, 2),
        },
        "stage_averages": {
            "dense_retrieval_ms": round(float(np.mean([r["dense_ms"] for r in records])), 2),
            "bm25_retrieval_ms": round(float(np.mean([r["bm25_ms"] for r in records])), 2),
            "reranking_ms": round(float(np.mean([r["rerank_ms"] for r in records])), 2),
            "llm_ttft_ms": round(float(np.mean([r["llm_ttft_ms"] for r in records])), 2),
            "llm_generation_ms": round(float(np.mean([r["llm_gen_ms"] for r in records])), 2),
            "guardrails_ms": round(float(np.mean([r["guardrail_ms"] for r in records])), 2),
        },
        "compliance": {
            "sub_200ms_compliant": p100 < 200.0,
            "pass_rate_percentage": 100.0 if p100 < 200.0 else round((sum(1 for t in totals if t < 200.0) / len(totals)) * 100, 2),
        },
    }

    # 4. Export JSON & CSV
    results_dir = output_dir or benchmark_dir
    results_dir.mkdir(parents=True, exist_ok=True)
    json_path = results_dir / "results.json"
    with open(json_path, "w", encoding="utf-8") as fp:
        json.dump({"summary": results_summary, "records": records}, fp, indent=2, ensure_ascii=False)

    csv_path = results_dir / "results.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)

    # 5. Generate Markdown Report
    docs_dir = output_dir or settings.BASE_DIR / "docs"
    docs_dir.mkdir(exist_ok=True)
    report_md_path = docs_dir / "BENCHMARKS.md"

    md_content = f"""# EchoBase Latency & Performance Benchmark Report

## 1. System Environment
* **OS**: {results_summary['metadata']['os']} {results_summary['metadata']['os_release']}
* **Processor**: {results_summary['metadata']['cpu']}
* **Python**: {results_summary['metadata']['python_version']}
* **Benchmark Iterations**: {iterations} queries across 6 Indic & multilingual languages
* **Latency Budget Requirement**: **Sub-200 ms**

---

## 2. Latency Percentiles

| Metric | Measured Latency | Budget Limit | Status |
|---|---|---|---|
| **P50** | **{p50:.2f} ms** | 200.0 ms | {'PASS' if p50 < 200 else 'FAIL'} |
| **P70** | **{p70:.2f} ms** | 200.0 ms | {'PASS' if p70 < 200 else 'FAIL'} |
| **P90** | **{p90:.2f} ms** | 200.0 ms | {'PASS' if p90 < 200 else 'FAIL'} |
| **P99** | **{p99:.2f} ms** | 200.0 ms | {'PASS' if p99 < 200 else 'FAIL'} |
| **P100 (Worst Case)** | **{p100:.2f} ms** | 200.0 ms | {'PASS' if p100 < 200 else 'FAIL'} |
| **Mean** | **{mean_lat:.2f} ms** | 200.0 ms | {'PASS' if mean_lat < 200 else 'FAIL'} |

---

## 3. Per-Stage Latency Breakdown

| Pipeline Stage | Average Duration | Notes |
|---|---|---|
| **Dense Search** | {results_summary['stage_averages']['dense_retrieval_ms']:.2f} ms | Local Qdrant Cosine HNSW |
| **BM25 Search** | {results_summary['stage_averages']['bm25_retrieval_ms']:.2f} ms | Inverted Index with Root Sub-Tokens |
| **Reranking** | {results_summary['stage_averages']['reranking_ms']:.2f} ms | Cross-Encoder Scoring |
| **LLM TTFT** | {results_summary['stage_averages']['llm_ttft_ms']:.2f} ms | Time to First Token |
| **LLM Generation** | {results_summary['stage_averages']['llm_generation_ms']:.2f} ms | Concise Grounded Answer Synthesis |
| **Guardrails & Grounding** | {results_summary['stage_averages']['guardrails_ms']:.2f} ms | Lexical Containment & Attribution |

---

## 4. Requirement Verification
* **Runs under 200 ms**: {results_summary['compliance']['pass_rate_percentage']:.2f}%.
* **Model mode**: {'Mock' if use_mock else 'Local model'}.
"""

    with open(report_md_path, "w", encoding="utf-8") as fp:
        fp.write(md_content)

    print("\n=======================================================")
    print(f"  EchoBase Latency Benchmark Results ({iterations} runs)")
    print("=======================================================")
    print(f"  P50 Latency:   {p50:.2f} ms")
    print(f"  P70 Latency:   {p70:.2f} ms")
    print(f"  P90 Latency:   {p90:.2f} ms")
    print(f"  P99 Latency:   {p99:.2f} ms")
    print(f"  P100 Latency:  {p100:.2f} ms")
    print(f"  Mean Latency:  {mean_lat:.2f} ms")
    print(f"  Sub-200ms:     {'YES (100% Compliant)' if p100 < 200.0 else 'NO'}")
    print(f"  Exported JSON: {json_path}")
    print(f"  Exported CSV:  {csv_path}")
    print(f"  Exported Doc:  {report_md_path}")
    print("=======================================================\n")


def main():
    parser = argparse.ArgumentParser(description="EchoBase Sub-200ms Latency Benchmarking Harness")
    parser.add_argument("--iterations", "-n", type=int, default=100, help="Number of benchmark query runs (default: 100)")
    parser.add_argument("--use-mock", action="store_true", default=True, help="Use mock pipeline for fast local benchmarking")
    parser.add_argument("--top-k", "-k", type=int, default=3, help="Top-K context chunks (default: 3)")
    parser.add_argument("--output-dir", type=Path, help="Write reports to this directory")
    args = parser.parse_args()
    if args.iterations < 1:
        parser.error("--iterations must be at least 1")

    asyncio.run(run_benchmark(
        iterations=args.iterations,
        use_mock=args.use_mock,
        top_k=args.top_k,
        output_dir=args.output_dir,
    ))


if __name__ == "__main__":
    main()
