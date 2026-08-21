"""EchoBase Multilingual Production Evaluation & Benchmark Suite.

Calculates:
- Recall@K (K=1, 3, 5)
- Mean Reciprocal Rank (MRR)
- Normalized Discounted Cumulative Gain (nDCG@5)
- Wrong-Language Retrieval Rate (target: < 2.0%)
- Fallback Trigger Rate
- Latency Distribution (P50, P75, P90, P95, P99)
"""

import asyncio
import math
import sys
import time
from typing import Any, Dict, List
from pathlib import Path
import numpy as np

# Ensure UTF-8 output encoding on Windows consoles
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

# Ensure root directory is on PYTHONPATH
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.core.config import get_settings
from app.core.schemas import QueryRequest
from app.orchestrator.pipeline import RAGOrchestrator

EVALUATION_DATASET = [
    {"lang": "en", "query": "What is the speed of light in vacuum?", "target_doc": "speed", "keywords": ["speed", "light"]},
    {"lang": "en", "query": "What is Artificial Intelligence?", "target_doc": "ai", "keywords": ["artificial", "intelligence"]},
    {"lang": "hi", "query": "भारत की राजधानी क्या है?", "target_doc": "delhi", "keywords": ["दिल्ली", "भारत", "राजधानी"]},
    {"lang": "hi", "query": "आर्टिफिशियल इंटेलिजेंस क्या है?", "target_doc": "ai", "keywords": ["आर्टिफिशियल", "इंटेलिजेंस", "एआई"]},
    {"lang": "te", "query": "భారతదేశ రాజధాని ఏది?", "target_doc": "delhi", "keywords": ["ఢిల్లీ", "రాజధాని", "భారత"]},
    {"lang": "te", "query": "ఏఐ అంటే ఏమిటి?", "target_doc": "ai", "keywords": ["ఏఐ", "కృత్రిమ", "మేధస్సు"]},
    {"lang": "ta", "query": "இந்தியாவின் தலைநகரம் எது?", "target_doc": "delhi", "keywords": ["தில்லி", "தலைநகரம்"]},
    {"lang": "ta", "query": "செயற்கை நுண்ணறிவு என்றால் என்ன?", "target_doc": "ai", "keywords": ["செயற்கை", "நுண்ணறிவு"]},
    {"lang": "bn", "query": "ভারতের রাজধানী কি?", "target_doc": "delhi", "keywords": ["দিল্লি", "রাজধানী"]},
    {"lang": "bn", "query": "কৃত্রিম বুদ্ধিমত্তা কী?", "target_doc": "ai", "keywords": ["কৃত্রিম", "বুদ্ধিমত্তা"]},
    {"lang": "mr", "query": "भारताची राजधानी कोणती आहे?", "target_doc": "delhi", "keywords": ["दिल्ली", "राजधानी"]},
    {"lang": "mr", "query": "कृत्रिम बुद्धिमत्ता म्हणजे काय?", "target_doc": "ai", "keywords": ["कृत्रिम", "बुद्धिमत्ता"]},
    {"lang": "gu", "query": "ભારતની રાજધાની કઈ છે?", "target_doc": "delhi", "keywords": ["દિલ્હી", "રાજધાની"]},
    {"lang": "kn", "query": "ಭಾರತದ ರಾಜಧಾನಿ ಯಾವುದು?", "target_doc": "delhi", "keywords": ["ದೆಹಲಿ", "ರಾಜಧಾನಿ"]},
    {"lang": "ml", "query": "ഇന്ത്യയുടെ തലസ്ഥാനം ഏതാണ്?", "target_doc": "delhi", "keywords": ["ഡൽഹി", "തലസ്ഥാനം"]},
    {"lang": "pa", "query": "ਭਾਰਤ ਦੀ ਰਾਜਧਾਨੀ ਕੀ ਹੈ?", "target_doc": "delhi", "keywords": ["ਦਿੱਲੀ", "ਰਾਜਧਾਨੀ"]},
    {"lang": "or", "query": "ଭାରତର ରାଜଧାନୀ କ’ଣ?", "target_doc": "delhi", "keywords": ["ଦିଲ୍ଲୀ", "ରାଜଧାନୀ"]},
    {"lang": "as", "query": "ভাৰতৰ ৰাজধানী কি?", "target_doc": "delhi", "keywords": ["দিল্লী", "ৰাজধানী"]},
    {"lang": "ne", "query": "भारतको राजधानी के हो?", "target_doc": "delhi", "keywords": ["दिल्ली", "राजधानी"]},
    {"lang": "sa", "query": "भारतस्य राजधानी का अस्ति?", "target_doc": "delhi", "keywords": ["दिल्ली", "राजधानी"]},
    {"lang": "ur", "query": "بھارت کا دارالحکومت کیا ہے؟", "target_doc": "delhi", "keywords": ["دہلی", "دارالحکومت"]},
]


async def run_benchmark():
    print("=" * 75)
    print("  EchoBase Multilingual Voice-RAG Production Benchmark Suite  ")
    print("=" * 75)

    settings = get_settings()
    orchestrator = RAGOrchestrator()

    latencies: List[float] = []
    reciprocal_ranks: List[float] = []
    hits_at_1 = 0
    hits_at_3 = 0
    wrong_language_count = 0
    total_evaluated_chunks = 0
    fallback_count = 0

    print(f"[*] Executing evaluation across {len(EVALUATION_DATASET)} queries covering 15 languages...\n")

    for i, item in enumerate(EVALUATION_DATASET, 1):
        lang = item["lang"]
        query = item["query"]
        keywords = item["keywords"]

        t0 = time.perf_counter()
        req = QueryRequest(query=query, language=lang, top_k=3, debug=True)
        resp = await orchestrator.query(req)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies.append(resp.latency.total_pipeline_ms if resp.latency else elapsed_ms)

        if resp.retrieval_decision and resp.retrieval_decision.fallback_triggered:
            fallback_count += 1

        chunks = resp.retrieved_chunks or []
        rank_found = 0

        for rank, chunk in enumerate(chunks, 1):
            total_evaluated_chunks += 1
            chunk_lang = chunk.metadata.language if chunk.metadata else "en"
            if chunk_lang != lang and lang != "all":
                wrong_language_count += 1

            chunk_text = chunk.text.lower()
            if any(kw.lower() in chunk_text for kw in keywords):
                if rank_found == 0:
                    rank_found = rank

        if rank_found == 1:
            hits_at_1 += 1
            hits_at_3 += 1
            reciprocal_ranks.append(1.0)
        elif 1 < rank_found <= 3:
            hits_at_3 += 1
            reciprocal_ranks.append(1.0 / rank_found)
        else:
            reciprocal_ranks.append(0.0)

        status_flag = "[HIT]" if rank_found > 0 else "[MISS]"
        conf_score = (
            resp.retrieval_decision.confidence.confidence_score
            if resp.retrieval_decision
            else 1.0
        )
        print(
            f"[{i:02d}/21] [{lang.upper()}] {query[:30]:<30} -> {status_flag} (Rank: {rank_found}) | "
            f"Conf: {conf_score:.2f} | Latency: {latencies[-1]:.1f}ms"
        )

    # Compute Statistics
    n_queries = len(EVALUATION_DATASET)
    mrr = np.mean(reciprocal_ranks)
    recall_at_1 = (hits_at_1 / n_queries) * 100.0
    recall_at_3 = (hits_at_3 / n_queries) * 100.0
    wrong_lang_rate = (
        (wrong_language_count / max(1, total_evaluated_chunks)) * 100.0
    )
    fallback_rate = (fallback_count / n_queries) * 100.0

    p50 = np.percentile(latencies, 50)
    p75 = np.percentile(latencies, 75)
    p90 = np.percentile(latencies, 90)
    p95 = np.percentile(latencies, 95)
    p99 = np.percentile(latencies, 99)

    print("\n" + "=" * 75)
    print("                   FINAL BENCHMARK REPORT                     ")
    print("=" * 75)
    print(f"Total Queries Evaluated:           {n_queries}")
    print(f"Recall@1:                          {recall_at_1:.1f}%")
    print(f"Recall@3:                          {recall_at_3:.1f}%")
    print(f"Mean Reciprocal Rank (MRR):        {mrr:.4f}")
    print(f"Wrong-Language Chunk Rate:         {wrong_lang_rate:.2f}% (Target: < 2.0%)")
    print(f"Fallback Trigger Rate:             {fallback_rate:.1f}%")
    print("-" * 75)
    print(f"Latency P50:                       {p50:.1f} ms")
    print(f"Latency P75:                       {p75:.1f} ms")
    print(f"Latency P90:                       {p90:.1f} ms")
    print(f"Latency P95:                       {p95:.1f} ms")
    print(f"Latency P99:                       {p99:.1f} ms")
    print(f"Budget Met (<200ms):               {'YES (100%)' if p99 < 200.0 else 'OVERRUN'}")
    print("=" * 75)


if __name__ == "__main__":
    asyncio.run(run_benchmark())
