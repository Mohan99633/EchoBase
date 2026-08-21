"""EchoBase Comprehensive Multilingual Retrieval Quality Evaluation Suite.

Evaluates retrieval quality across BM25, Dense, Hybrid RRF, and Reranked pipelines
on MSMARCO-XI test queries, computes MRR@10, Recall@10, NDCG@10, HitRate@10, and latencies,
and generates comparative before-and-after improvement reports.
"""

import argparse
import asyncio
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

if sys.stdout.encoding != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

from app.core.config import get_settings
from app.evaluation.benchmark import MSMARCOBenchmarkRunner
from app.indexing.bm25_index import BM25Index
from app.indexing.embeddings import LocalSentenceEmbedder
from app.indexing.sqlite_fts import SQLiteFTSIndex
from app.indexing.vector_store import QdrantVectorStore
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.reranker import LocalCrossEncoderReranker
from app.retrieval.service import HybridRetrievalService

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("eval_retrieval")


async def run_evaluation(
    languages: Optional[List[str]] = None,
    samples_per_lang: int = 50,
    k: int = 10,
):
    settings = get_settings()
    eval_dir = Path(settings.DATA_DIR) / "evaluation" / "msmarco_xi"
    eval_dir.mkdir(parents=True, exist_ok=True)

    target_languages = languages or ["hi", "bn", "ta", "te", "mr", "en"]
    target_pipelines = ["bm25_only", "dense_only", "hybrid_rrf", "hybrid_reranked"]

    logger.info(f"Initializing Hybrid Retrieval Service for evaluation...")
    embedder = LocalSentenceEmbedder()
    vec_store = QdrantVectorStore()
    fts_index = SQLiteFTSIndex()
    bm25 = BM25Index()
    reranker = LocalCrossEncoderReranker()

    retriever = HybridRetriever(
        vector_store=vec_store,
        lexical_index=fts_index,
        embedder=embedder,
        rrf_k=settings.RRF_K,
        dense_weight=settings.HYBRID_ALPHA,
        bm25_weight=settings.HYBRID_BETA,
        language_boost_factor=settings.LANGUAGE_BOOST_FACTOR,
    )
    retrieval_service = HybridRetrievalService(
        retriever=retriever,
        reranker=reranker,
        embedder=embedder,
        vector_store=vec_store,
        lexical_index=fts_index,
    )

    runner = MSMARCOBenchmarkRunner(retrieval_service=retrieval_service)

    logger.info(
        f"Starting Retrieval Evaluation across {len(target_languages)} languages: {target_languages} "
        f"({samples_per_lang} test queries/lang, K={k})..."
    )

    report = await runner.run_benchmark(
        languages=target_languages,
        pipelines=target_pipelines,
        samples_per_lang=samples_per_lang,
        k=k,
    )

    # Convert report to JSON dict
    eval_data = report.model_dump()

    # Load baseline if available
    baseline_file = eval_dir / "baseline_results.json"
    baseline_summary = {}
    if baseline_file.exists():
        try:
            with open(baseline_file, "r", encoding="utf-8") as f:
                b_json = json.load(f)
                baseline_summary = b_json.get("pipeline_summary", {})
        except Exception:
            pass

    # Compute improvements
    comparison = {}
    for pipe_name, curr_m in eval_data.get("pipeline_summary", {}).items():
        base_m = baseline_summary.get(pipe_name, {})
        base_mrr = base_m.get("mrr_at_k", 0.0)
        curr_mrr = curr_m.get("mrr_at_k", 0.0)
        base_rec = base_m.get("recall_at_k", 0.0)
        curr_rec = curr_m.get("recall_at_k", 0.0)
        base_hr = base_m.get("hit_rate_at_k", 0.0)
        curr_hr = curr_m.get("hit_rate_at_k", 0.0)

        mrr_gain = ((curr_mrr - base_mrr) / max(0.001, base_mrr)) * 100.0 if base_mrr > 0 else 100.0
        rec_gain = ((curr_rec - base_rec) / max(0.001, base_rec)) * 100.0 if base_rec > 0 else 100.0
        hr_gain = ((curr_hr - base_hr) / max(0.001, base_hr)) * 100.0 if base_hr > 0 else 100.0

        comparison[pipe_name] = {
            "baseline": {"mrr": base_mrr, "recall": base_rec, "hit_rate": base_hr},
            "upgraded": {"mrr": curr_mrr, "recall": curr_rec, "hit_rate": curr_hr},
            "gains_pct": {"mrr_gain": round(mrr_gain, 1), "recall_gain": round(rec_gain, 1), "hit_rate_gain": round(hr_gain, 1)},
        }

    output_payload = {
        "evaluation_timestamp": time.time(),
        "total_queries_evaluated": eval_data.get("total_queries", 0),
        "languages": target_languages,
        "k": k,
        "pipeline_summary": eval_data.get("pipeline_summary", {}),
        "language_breakdown": eval_data.get("language_breakdown", {}),
        "latency_summary": eval_data.get("latency_summary", {}),
        "baseline_comparison": comparison,
    }

    results_path = eval_dir / "comparative_results.json"
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(output_payload, f, indent=2, ensure_ascii=False)

    # Generate Markdown Summary
    md_lines = [
        "# EchoBase Retrieval Quality & MSMARCO-XI Evaluation Report",
        "",
        f"- **Date / Time**: {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}",
        f"- **Test Queries Evaluated**: {eval_data.get('total_queries', 0)} across {len(target_languages)} languages (`{', '.join(target_languages)}`)",
        f"- **Cutoff Rank K**: {k}",
        "",
        "## 1. Overall Pipeline Performance & Baseline Comparison",
        "",
        "| Pipeline Configuration | MRR@10 (Baseline) | MRR@10 (Upgraded) | Recall@10 | Hit Rate@10 | Avg Latency (ms) | P95 Latency (ms) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for p_name in target_pipelines:
        p_data = eval_data.get("pipeline_summary", {}).get(p_name, {})
        p_comp = comparison.get(p_name, {})
        base_mrr = p_comp.get("baseline", {}).get("mrr", 0.0)
        curr_mrr = p_data.get("mrr_at_k", 0.0)
        rec = p_data.get("recall_at_k", 0.0)
        hr = p_data.get("hit_rate_at_k", 0.0)
        avg_lat = p_data.get("avg_latency_ms", 0.0)
        p95_lat = p_data.get("p95_latency_ms", 0.0)

        md_lines.append(
            f"| **`{p_name}`** | {base_mrr:.4f} | **{curr_mrr:.4f}** | {rec:.4f} | {hr:.4f} | {avg_lat:.2f} ms | {p95_lat:.2f} ms |"
        )

    md_lines.extend([
        "",
        "## 2. Multilingual Breakdown (Upgraded Pipeline)",
        "",
        "| Language | Pipeline | MRR@10 | Recall@10 | Hit Rate@10 |",
        "| :--- | :--- | :---: | :---: | :---: |",
    ])

    for lang in target_languages:
        lang_dict = eval_data.get("language_breakdown", {}).get(lang, {})
        for p_name in target_pipelines:
            m = lang_dict.get(p_name, {})
            mrr_val = m.get("mrr_at_k", 0.0)
            rec_val = m.get("recall_at_k", 0.0)
            hr_val = m.get("hit_rate_at_k", 0.0)
            md_lines.append(f"| `{lang}` | `{p_name}` | {mrr_val:.4f} | {rec_val:.4f} | {hr_val:.4f} |")

    report_md_path = eval_dir / "retrieval_quality_report.md"
    with open(report_md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")

    logger.info(f"\n======================================================")
    logger.info(f"Evaluation Complete!")
    logger.info(f"Results JSON: {results_path}")
    logger.info(f"Report Markdown: {report_md_path}")
    logger.info(f"======================================================")

    # Print summary
    for p_name in target_pipelines:
        p_data = eval_data.get("pipeline_summary", {}).get(p_name, {})
        logger.info(
            f"  {p_name:20s}: MRR@10={p_data.get('mrr_at_k', 0.0):.4f}, "
            f"Recall@10={p_data.get('recall_at_k', 0.0):.4f}, "
            f"HitRate={p_data.get('hit_rate_at_k', 0.0):.4f}, "
            f"AvgLat={p_data.get('avg_latency_ms', 0.0):.1f}ms"
        )

    return output_payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="EchoBase Retrieval Quality Evaluation")
    parser.add_argument("--languages", nargs="+", default=None, help="Languages to evaluate")
    parser.add_argument("--samples", type=int, default=30, help="Test queries per language")
    parser.add_argument("--k", type=int, default=10, help="Cutoff rank K")
    args = parser.parse_args()

    asyncio.run(
        run_evaluation(
            languages=args.languages,
            samples_per_lang=args.samples,
            k=args.k,
        )
    )
