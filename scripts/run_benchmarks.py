"""EchoBase MS MARCO-xI Benchmark CLI Runner."""

import argparse
import asyncio
import json
import logging
import sys
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

if sys.stdout.encoding != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

from app.core.config import get_settings
from app.evaluation.benchmark import MSMARCOBenchmarkRunner

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("benchmark_runner")


async def main():
    parser = argparse.ArgumentParser(description="EchoBase MS MARCO-xI Retrieval Benchmark Runner")
    parser.add_argument(
        "--languages",
        "-l",
        nargs="+",
        default=["hi", "en", "ta", "te", "mr", "bn"],
        help="List of language codes to benchmark",
    )
    parser.add_argument(
        "--samples-per-lang",
        "-n",
        type=int,
        default=25,
        help="Number of ground-truth test queries per language",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=10,
        help="Evaluation cutoff depth K (default: 10)",
    )
    parser.add_argument(
        "--export",
        action="store_true",
        default=True,
        help="Export results to data/benchmarks/benchmark_results.json",
    )
    args = parser.parse_args()

    settings = get_settings()
    settings.ensure_directories()
    benchmarks_dir = settings.DATA_DIR / "benchmarks"
    benchmarks_dir.mkdir(parents=True, exist_ok=True)

    print("\n=======================================================")
    print("  EchoBase MS MARCO-xI Retrieval Benchmark Suite")
    print(f"  Languages: {', '.join(args.languages)}")
    print(f"  Samples per Language: {args.samples_per_lang}")
    print(f"  Cutoff Depth: K={args.k}")
    print("=======================================================\n")

    runner = MSMARCOBenchmarkRunner()
    report = await runner.run_benchmark(
        languages=args.languages,
        samples_per_lang=args.samples_per_lang,
        k=args.k,
    )

    print("\n-----------------------------------------------------------------------------------------")
    print(f" {'PIPELINE':<20} | {'MRR@10':<8} | {'RECALL@10':<10} | {'NDCG@10':<8} | {'HIT@10':<8} | {'LATENCY (p95)':<14}")
    print("-----------------------------------------------------------------------------------------")
    for pipe_name, metrics in report.pipeline_summary.items():
        print(
            f" {pipe_name:<20} | {metrics.mrr_at_k:<8.4f} | {metrics.recall_at_k:<10.4f} | "
            f"{metrics.ndcg_at_k:<8.4f} | {metrics.hit_rate_at_k:<8.4f} | {metrics.p95_latency_ms:<8.2f} ms"
        )
    print("-----------------------------------------------------------------------------------------\n")

    print("=== Per-Language Performance Breakdown (Hybrid + Reranker) ===")
    print("-----------------------------------------------------------------------")
    print(f" {'LANG':<6} | {'MRR@10':<8} | {'RECALL@10':<10} | {'NDCG@10':<8} | {'LATENCY':<10}")
    print("-----------------------------------------------------------------------")
    for lang, pipe_dict in report.language_breakdown.items():
        best_metrics = pipe_dict.get("hybrid_reranked") or pipe_dict.get("hybrid_rrf")
        if best_metrics:
            print(
                f" {lang:<6} | {best_metrics.mrr_at_k:<8.4f} | {best_metrics.recall_at_k:<10.4f} | "
                f"{best_metrics.ndcg_at_k:<8.4f} | {best_metrics.avg_latency_ms:<6.2f} ms"
            )
    print("-----------------------------------------------------------------------\n")

    if args.export:
        out_json = benchmarks_dir / "benchmark_results.json"
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(report.model_dump(), f, indent=2)
        print(f"✓ Exported benchmark report to: {out_json}\n")


if __name__ == "__main__":
    asyncio.run(main())
