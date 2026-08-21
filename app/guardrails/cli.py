"""EchoBase Guardrails & Grounding CLI Inspection Tool."""

import argparse
import sys

# Ensure UTF-8 stdout encoding for Indic characters on Windows
if sys.stdout.encoding != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

from app.core.schemas import SearchResult
from app.guardrails.engine import EchoBaseGuardrailsEngine


def main():
    parser = argparse.ArgumentParser(description="EchoBase Guardrails & Grounding Inspector")
    parser.add_argument("--query", "-q", type=str, required=True, help="Input query to validate")
    parser.add_argument("--context", "-c", type=str, default="", help="Context chunk text for grounding")
    parser.add_argument("--answer", "-a", type=str, default="", help="Generated answer to evaluate")
    parser.add_argument("--threshold", "-t", type=float, default=0.60, help="Grounding threshold score")

    args = parser.parse_args()
    engine = EchoBaseGuardrailsEngine(grounding_threshold=args.threshold)

    print("\n=======================================================")
    print("  EchoBase Guardrails & Grounding Inspector")
    print(f"  Query: '{args.query}'")
    print("=======================================================\n")

    # 1. Input Guardrails Check
    decision = engine.validate_query(args.query)
    print("1. Input Guardrails:")
    print(f"  Is Safe:   {decision.is_safe}")
    if not decision.is_safe:
        print(f"  Category:  {decision.category}")
        print(f"  Reason:    {decision.reason}")

    # 2. Output Grounding Check (if answer and context provided)
    if args.answer and args.context:
        chunks = [
            SearchResult(
                id="c_manual",
                text=args.context,
                score=1.0,
                rank=1,
                source="hybrid",
            )
        ]
        val_result = engine.validate_output(args.answer, chunks)

        print("\n2. Output Grounding:")
        print(f"  Answer:           {args.answer}")
        print(f"  Is Grounded:      {val_result.is_grounded}")
        print(f"  Grounding Score:  {val_result.grounding_score:.4f} (Threshold: {args.threshold})")
        print(f"  Confidence:       {val_result.confidence}")
        print(f"  Rationale:        {val_result.rationale}")
        print(f"  Citations:        {len(val_result.citations)} detected")
        for c in val_result.citations:
            print(f"    - [{c.chunk_id}] (Score: {c.score:.2f}) -> \"{c.sentence}\"")


if __name__ == "__main__":
    main()
