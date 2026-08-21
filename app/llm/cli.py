"""EchoBase Local LLM Generation CLI & TTFT Benchmark Tool."""

import argparse
import asyncio
import sys
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

# Ensure UTF-8 stdout encoding for Indic characters on Windows
if sys.stdout.encoding != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

from app.core.schemas import SearchResult
from app.llm.generator import LocalLLMGenerator, MockLLMGenerator
from app.llm.prompts import PromptBuilder


async def run_generation(args):
    print(f"\n=======================================================")
    print(f"  EchoBase Local LLM Generation & TTFT Benchmark")
    print(f"  Query: '{args.query}'")
    print(f"  Language: {args.language}")
    print(f"  Mode: {'Mock' if args.use_mock else 'Local GGUF (llama.cpp)'}")
    print(f"  Max Output Tokens: {args.max_tokens}")
    print(f"=======================================================\n")

    chunks = []
    if args.context:
        chunks.append(
            SearchResult(
                id="manual_context",
                text=args.context,
                score=1.0,
                rank=1,
                source="hybrid",
            )
        )

    prompt = PromptBuilder.build_prompt(
        query=args.query,
        context_chunks=chunks,
        language=args.language,
    )

    generator = MockLLMGenerator() if args.use_mock else LocalLLMGenerator()

    if args.stream:
        print("Generated Output (Streaming): ", end="", flush=True)
        async for token in generator.generate_stream(prompt, max_tokens=args.max_tokens):
            print(token, end="", flush=True)
        print("\n")
    else:
        result = await generator.generate(prompt, max_tokens=args.max_tokens)
        print(f"Answer: {result.text}")
        print(f"\n--- Generation Performance ---")
        print(f"  TTFT (Time-To-First-Token): {result.ttft_ms:.2f} ms (Budget: <60ms -> {result.ttft_ms <= 60.0})")
        print(f"  Total Generation Time:      {result.generation_ms:.2f} ms")
        print(f"  Tokens Emitted:             {result.token_count}")
        speed = (result.token_count / (result.generation_ms / 1000.0)) if result.generation_ms > 0 else 0
        print(f"  Speed:                      {speed:.1f} tokens/sec")


def main():
    parser = argparse.ArgumentParser(
        description="EchoBase Local LLM Prompt Generation & TTFT Benchmark"
    )
    parser.add_argument(
        "--query",
        "-q",
        type=str,
        required=True,
        help="Input query question",
    )
    parser.add_argument(
        "--context",
        "-c",
        type=str,
        default="नई दिल्ली भारत की आधिकारिक राजधानी है।",
        help="Context text string to inject",
    )
    parser.add_argument(
        "--language",
        "-l",
        type=str,
        default="hi",
        help="Language code (e.g. 'hi', 'bn', 'en')",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=50,
        help="Maximum generation tokens",
    )
    parser.add_argument(
        "--stream",
        action="store_true",
        help="Stream tokens to console",
    )
    parser.add_argument(
        "--use-mock",
        action="store_true",
        help="Use fast MockLLMGenerator",
    )

    args = parser.parse_args()
    asyncio.run(run_generation(args))


if __name__ == "__main__":
    main()
