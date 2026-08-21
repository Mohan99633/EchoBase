"""EchoBase Qwen3-4B Inference & TTFT Latency Benchmarking Harness."""

import argparse
import asyncio
import json
import logging
import platform
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

if sys.stdout.encoding != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

from app.core.config import get_settings
from app.core.schemas import SearchResult
from app.llm.generator import LocalLLMGenerator, MockLLMGenerator
from app.llm.manager import ModelManager
from app.llm.prompts import PromptBuilder

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("benchmark_llm")


async def run_llm_benchmark(iterations: int = 20, use_mock: bool = False):
    settings = get_settings()
    manager = ModelManager()
    hardware = manager.detect_hardware()

    print("\n=======================================================")
    print("  EchoBase Qwen3-4B Inference & TTFT Latency Benchmark")
    print("=======================================================")
    print(f"  Model Name       : {settings.LLM_FILENAME}")
    print(f"  HuggingFace Repo : {settings.LLM_REPO_ID}")
    print(f"  Operating System : {hardware['os']} {hardware['os_release']}")
    print(f"  CPU Threads      : {hardware['cpu_threads']}")
    print(f"  GPU Available    : {hardware['cuda_available']} ({hardware.get('gpu_name') or 'N/A'})")
    print(f"  VRAM Available   : {hardware['vram_gb']} GB")
    print(f"  Context Window   : {settings.LLM_CONTEXT_WINDOW}")
    print(f"  Max Output Tokens: {settings.LLM_MAX_OUTPUT_TOKENS}")
    print("=======================================================\n")

    # Standard Controlled RAG Test Context
    controlled_chunks = [
        SearchResult(
            id="doc_hi_001",
            text="नई दिल्ली भारत की आधिकारिक राजधानी और केंद्र शासित प्रदेश है। यहाँ राष्ट्रपति भवन, संसद और उच्चतम न्यायालय स्थित हैं।",
            score=0.98,
            rank=1,
        ),
        SearchResult(
            id="doc_hi_002",
            text="दिल्ली भारत का एक प्रमुख ऐतिहासिक और राजनीतिक केंद्र है। इसकी स्थापना तोमर राजपूतों द्वारा की गई थी।",
            score=0.85,
            rank=2,
        ),
    ]

    prompt = PromptBuilder.build_prompt(
        query="भारत की राजधानी क्या है?",
        context_chunks=controlled_chunks,
        language="hi",
    )

    generator = MockLLMGenerator() if use_mock else LocalLLMGenerator(model_manager=manager)

    # 1. Warm-up
    logger.info("Executing model warmup...")
    await generator.generate(prompt, max_tokens=settings.LLM_MAX_OUTPUT_TOKENS)

    # 2. Benchmark Loop
    logger.info(f"Running {iterations} inference iterations...")
    ttft_list: List[float] = []
    total_gen_list: List[float] = []
    tokens_list: List[int] = []

    for i in range(iterations):
        t0 = time.perf_counter()
        res = await generator.generate(prompt, max_tokens=settings.LLM_MAX_OUTPUT_TOKENS)
        wall_ms = (time.perf_counter() - t0) * 1000.0

        ttft_list.append(res.ttft_ms)
        total_gen_list.append(res.generation_ms)
        tokens_list.append(res.token_count)

    import numpy as np

    p50_ttft = float(np.percentile(ttft_list, 50))
    p100_ttft = float(np.percentile(ttft_list, 100))
    p50_gen = float(np.percentile(total_gen_list, 50))
    p70_gen = float(np.percentile(total_gen_list, 70))
    p100_gen = float(np.percentile(total_gen_list, 100))
    avg_tokens = float(np.mean(tokens_list))
    tok_per_sec = (avg_tokens / (np.mean(total_gen_list) / 1000.0)) if np.mean(total_gen_list) > 0 else 0.0

    print("\n=======================================================")
    print("  Qwen3-4B Benchmark Results")
    print("=======================================================")
    print(f"  Time-To-First-Token (TTFT P50) : {p50_ttft:.2f} ms")
    print(f"  Time-To-First-Token (TTFT P100): {p100_ttft:.2f} ms")
    print(f"  Total Generation (P50)        : {p50_gen:.2f} ms")
    print(f"  Total Generation (P70)        : {p70_gen:.2f} ms")
    print(f"  Total Generation (P100)       : {p100_gen:.2f} ms")
    print(f"  Average Output Tokens         : {avg_tokens:.1f} tokens")
    print(f"  Generation Throughput         : {tok_per_sec:.1f} tokens/sec")
    print("=======================================================\n")

    return {
        "ttft_p50_ms": p50_ttft,
        "ttft_p100_ms": p100_ttft,
        "gen_p50_ms": p50_gen,
        "gen_p70_ms": p70_gen,
        "gen_p100_ms": p100_gen,
        "tokens_per_sec": tok_per_sec,
    }


def main():
    parser = argparse.ArgumentParser(description="Benchmark Qwen3-4B inference in EchoBase")
    parser.add_argument("--iterations", "-n", type=int, default=20, help="Number of benchmark runs")
    parser.add_argument("--use-mock", action="store_true", help="Run benchmark with MockLLMGenerator")
    args = parser.parse_args()

    asyncio.run(run_llm_benchmark(iterations=args.iterations, use_mock=args.use_mock))


if __name__ == "__main__":
    main()
