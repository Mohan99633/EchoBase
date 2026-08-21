"""EchoBase Concurrent Load Testing & Latency Waterfall Profiling Suite.

Executes asynchronous high-concurrency benchmarks across 14 languages:
- 10, 25, and 50 concurrent worker pools
- Measures Requests Per Second (RPS), error rate (0% target), p50/p90/p95/p99 latency
- Extracts exact stage-by-stage latency waterfall breakdown:
  * T_norm (Voice Normalization & Filler Removal)
  * T_fts (SQLite FTS5 Memory-Mapped Lexical Search)
  * T_dense (Dense Embedding & Vector Search)
  * T_fusion (Hybrid Score Fusion)
  * T_rerank (CrossEncoder Semantic Reranking)
  * T_gate (Relevance & Anti-Hallucination Gate)
  * T_context (Prompt & Context Construction)
  * T_llm (Generation & Guardrails)
- Saves data/reports/stress_benchmark_report.json
"""

import asyncio
import json
import logging
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

# Ensure project root is in PYTHONPATH
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.core.schemas import QueryRequest
from app.orchestrator.pipeline import RAGOrchestrator

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("StressBenchmark")

TEST_QUERIES = [
    # English
    ("What is machine learning?", "en"),
    ("Explain the process of photosynthesis in plants.", "en"),
    ("What is the speed of light in vacuum?", "en"),
    ("How do CPU caches reduce memory latency?", "en"),
    ("What is quantum entanglement?", "en"),
    # Hindi
    ("मशीन लर्निंग क्या है और यह कैसे काम करती है?", "hi"),
    ("प्रकाश संश्लेषण की प्रक्रिया क्या है?", "hi"),
    ("प्रकाश की गति निर्वात में कितनी होती है?", "hi"),
    ("डीएनए की संरचना क्या है?", "hi"),
    # Telugu
    ("కృత్రిమ మేధస్సు అంటే ఏమిటి?", "te"),
    ("కిరణజన్య సంయోగక్రియ ఎలా జరుగుతుంది?", "te"),
    ("భారత రాజధాని ఏది?", "te"),
    # Tamil
    ("செயற்கை நுண்ணறிவு என்றால் என்ன?", "ta"),
    ("ஒளிச்சேர்க்கை எவ்வாறு நடைபெறுகிறது?", "ta"),
    # Kannada
    ("ಕೃತಕ ಬುದ್ಧಿಮತ್ತೆ ಎಂದರೇನು?", "kn"),
    ("ದ್ಯುತಿಸಂಶ್ಲೇಷಣೆ ಎಂದರೇನು?", "kn"),
    # Malayalam
    ("കൃത്രിമ ബുദ്ധി എന്താണ്?", "ml"),
    ("പ്രകാശസംശ്ലേഷണം എങ്ങനെ നടക്കുന്നു?", "ml"),
    # Bengali
    ("কৃত্রিম বুদ্ধিমত্তা কী?", "bn"),
    ("সালোকসংশ্লেষ প্রক্রিয়া কী?", "bn"),
    # Marathi
    ("मराठीत कृत्रिम बुद्धिमत्ता म्हणजे काय?", "mr"),
    ("प्रकाशसंश्लेषण प्रक्रिया कशी कार्य करते?", "mr"),
    # Gujarati
    ("કૃત્રિમ બુદ્ધિ એટલે શું?", "gu"),
    # Punjabi
    ("ਆਰਟੀਫੀਸ਼ੀਅਲ ਇੰਟੈਲੀਜੈਂਸ ਕੀ ਹੈ?", "pa"),
    # Odia
    ("କୃତ୍ରିମ ବୁଦ୍ଧିମତ୍ତା କ'ଣ?", "or"),
    # Assamese
    ("কৃত্ৰিম বুদ্ধিমত্তা কি?", "as"),
    # Nepali
    ("कृत्रिम बुद्धिमत्ता भनेको के हो?", "ne"),
    # Urdu
    ("مصنوعی ذہانت کیا ہے؟", "ur"),
]


def percentile(data: List[float], p: float) -> float:
    """Calculate the p-th percentile of a list of floats."""
    if not data:
        return 0.0
    sorted_data = sorted(data)
    k = (len(sorted_data) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return sorted_data[int(k)]
    d0 = sorted_data[int(f)] * (c - k)
    d1 = sorted_data[int(c)] * (k - f)
    return round(d0 + d1, 2)


async def run_single_query(orchestrator: RAGOrchestrator, query: str, lang: str) -> Dict[str, Any]:
    """Execute a single query through orchestrator and extract latency breakdown."""
    start_t = time.perf_counter()
    req = QueryRequest(query=query, language=lang, top_k=3)
    try:
        resp = await orchestrator.query(req)
        elapsed_ms = (time.perf_counter() - start_t) * 1000.0
        lat = resp.latency
        return {
            "success": True,
            "status": resp.status,
            "language": lang,
            "total_ms": elapsed_ms,
            "preprocess_ms": lat.preprocess_ms,
            "dense_ms": lat.dense_retrieval_ms,
            "bm25_ms": lat.bm25_retrieval_ms,
            "fusion_ms": lat.hybrid_fusion_ms,
            "rerank_ms": lat.rerank_ms,
            "gate_ms": lat.relevance_gate_ms,
            "context_ms": lat.context_construction_ms,
            "llm_ms": lat.llm_ttft_ms + lat.llm_generation_ms,
            "guardrails_ms": lat.guardrails_ms,
        }
    except Exception as e:
        elapsed_ms = (time.perf_counter() - start_t) * 1000.0
        return {
            "success": False,
            "status": "error",
            "language": lang,
            "total_ms": elapsed_ms,
            "error": str(e),
            "preprocess_ms": 0.0,
            "dense_ms": 0.0,
            "bm25_ms": 0.0,
            "fusion_ms": 0.0,
            "rerank_ms": 0.0,
            "gate_ms": 0.0,
            "context_ms": 0.0,
            "llm_ms": 0.0,
            "guardrails_ms": 0.0,
        }


async def run_concurrent_tier(
    orchestrator: RAGOrchestrator,
    concurrency: int,
    total_requests: int
) -> Dict[str, Any]:
    """Run a batch of requests with a controlled semaphore concurrency limit."""
    logger.info(f"--- Starting Concurrency Tier: {concurrency} Workers ({total_requests} Requests) ---")
    sem = asyncio.Semaphore(concurrency)

    async def worker(q: str, l: str):
        async with sem:
            return await run_single_query(orchestrator, q, l)

    tasks = []
    for i in range(total_requests):
        q, l = TEST_QUERIES[i % len(TEST_QUERIES)]
        tasks.append(worker(q, l))

    t0 = time.perf_counter()
    results = await asyncio.gather(*tasks)
    wall_clock_sec = time.perf_counter() - t0

    successful = [r for r in results if r["success"]]
    failed = [r for r in results if not r["success"]]
    latencies = [r["total_ms"] for r in successful]

    rps = round(len(results) / max(wall_clock_sec, 0.001), 2)
    p50 = percentile(latencies, 50)
    p90 = percentile(latencies, 90)
    p95 = percentile(latencies, 95)
    p99 = percentile(latencies, 99)
    avg_lat = round(statistics.mean(latencies), 2) if latencies else 0.0
    min_lat = round(min(latencies), 2) if latencies else 0.0
    max_lat = round(max(latencies), 2) if latencies else 0.0

    # Stage waterfall averages
    waterfall_avg = {
        "preprocess_norm_ms": round(statistics.mean([r["preprocess_ms"] for r in successful]), 3) if successful else 0.0,
        "bm25_fts5_ms": round(statistics.mean([r["bm25_ms"] for r in successful]), 3) if successful else 0.0,
        "dense_vector_ms": round(statistics.mean([r["dense_ms"] for r in successful]), 3) if successful else 0.0,
        "hybrid_fusion_ms": round(statistics.mean([r["fusion_ms"] for r in successful]), 3) if successful else 0.0,
        "cross_rerank_ms": round(statistics.mean([r["rerank_ms"] for r in successful]), 3) if successful else 0.0,
        "relevance_gate_ms": round(statistics.mean([r["gate_ms"] for r in successful]), 3) if successful else 0.0,
        "context_prompt_ms": round(statistics.mean([r["context_ms"] for r in successful]), 3) if successful else 0.0,
        "llm_generation_ms": round(statistics.mean([r["llm_ms"] for r in successful]), 3) if successful else 0.0,
        "guardrails_ms": round(statistics.mean([r["guardrails_ms"] for r in successful]), 3) if successful else 0.0,
    }

    logger.info(
        f"Tier {concurrency} Done: RPS={rps}, p50={p50}ms, p90={p90}ms, p99={p99}ms, "
        f"Failures={len(failed)}/{len(results)}"
    )

    return {
        "concurrency": concurrency,
        "total_requests": total_requests,
        "successful_requests": len(successful),
        "failed_requests": len(failed),
        "error_rate_pct": round((len(failed) / max(len(results), 1)) * 100, 2),
        "wall_clock_seconds": round(wall_clock_sec, 3),
        "throughput_rps": rps,
        "latency_stats_ms": {
            "min": min_lat,
            "mean": avg_lat,
            "p50": p50,
            "p90": p90,
            "p95": p95,
            "p99": p99,
            "max": max_lat,
        },
        "latency_waterfall_breakdown_ms": waterfall_avg,
    }


async def main():
    logger.info("Initializing EchoBase RAG Orchestrator for Concurrent Benchmark...")
    from app.llm.generator import MockLLMGenerator
    orchestrator = RAGOrchestrator(generator=MockLLMGenerator())

    tiers = [
        {"concurrency": 10, "requests": 50},
        {"concurrency": 25, "requests": 100},
        {"concurrency": 50, "requests": 150},
    ]

    tier_results = []
    for t in tiers:
        res = await run_concurrent_tier(orchestrator, t["concurrency"], t["requests"])
        tier_results.append(res)

    # Save to data/reports/stress_benchmark_report.json
    reports_dir = Path("data/reports")
    reports_dir.mkdir(parents=True, exist_ok=True)
    report_file = reports_dir / "stress_benchmark_report.json"

    final_report = {
        "timestamp": time.time(),
        "hardware_info": {
            "platform": sys.platform,
            "fts5_mmap_bytes": 268435456,
            "total_languages_tested": 14,
        },
        "tiers": tier_results,
    }

    with open(report_file, "w", encoding="utf-8") as fh:
        json.dump(final_report, fh, indent=2, ensure_ascii=False)

    logger.info(f"Saved complete Stress Benchmark report to {report_file}")

    # Print Summary Tables
    print("\n" + "=" * 95)
    print("=== ECHOBASE CONCURRENT STRESS TEST & THROUGHPUT SUMMARY ===")
    print("=" * 95)
    print(f"{'Concurrency':<14} | {'Requests':<10} | {'Throughput (RPS)':<18} | {'p50 (ms)':<10} | {'p90 (ms)':<10} | {'p99 (ms)':<10} | {'Errors':<8}")
    print("-" * 95)
    for tr in tier_results:
        c = tr["concurrency"]
        reqs = tr["total_requests"]
        rps = tr["throughput_rps"]
        lat = tr["latency_stats_ms"]
        err = tr["failed_requests"]
        print(f"{c:<14} | {reqs:<10} | {rps:<18.2f} | {lat['p50']:<10.2f} | {lat['p90']:<10.2f} | {lat['p99']:<10.2f} | {err:<8}")
    print("=" * 95)

    print("\n" + "=" * 95)
    print("=== ECHOBASE LATENCY WATERFALL BREAKDOWN (AVERAGE ACROSS STAGES) ===")
    print("=" * 95)
    w = tier_results[0]["latency_waterfall_breakdown_ms"]
    for stage, ms in w.items():
        bar = "█" * max(1, int(ms * 5))
        print(f"  • {stage:<26} : {ms:>6.3f} ms  {bar}")
    print("=" * 95)


if __name__ == "__main__":
    asyncio.run(main())
