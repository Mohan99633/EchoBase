"""EchoBase Data Ingestion CLI Runner."""

import argparse
import sys
from pathlib import Path

# Ensure UTF-8 stdout encoding for Indic characters on Windows
if sys.stdout.encoding != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
from app.core.config import get_settings
from app.data.chunker import IndicChunker
from app.data.ingestion import MSMARCOIngestionManager
from app.data.storage import ChunkStorage


def main():
    parser = argparse.ArgumentParser(
        description="EchoBase Indic Dataset Ingestion & Chunking Tool (AI4Bharat/MSMARCO-XI)"
    )
    parser.add_argument(
        "--language",
        "-l",
        type=str,
        default="hi",
        help="Language code to ingest (e.g. 'hi', 'bn', 'ta', 'en')",
    )
    parser.add_argument(
        "--limit",
        "-n",
        type=int,
        default=100,
        help="Maximum number of documents to ingest",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=150,
        help="Target chunk size in tokens/words",
    )
    parser.add_argument(
        "--overlap",
        type=int,
        default=30,
        help="Chunk overlap in tokens/words",
    )
    parser.add_argument(
        "--use-sample",
        action="store_true",
        help="Use bundled offline sample corpus instead of streaming from Hugging Face",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=str,
        default=None,
        help="Output JSONL file path (defaults to data/processed/{lang}_chunks.jsonl)",
    )
    parser.add_argument(
        "--stats",
        action="store_true",
        help="Display statistics of existing processed chunk file",
    )

    args = parser.parse_args()
    settings = get_settings()

    out_path = (
        Path(args.output)
        if args.output
        else settings.DATA_DIR / "processed" / f"{args.language}_chunks.jsonl"
    )

    if args.stats:
        if not out_path.exists():
            print(f"Error: Target file does not exist: {out_path}")
            sys.exit(1)
        stats = ChunkStorage.get_dataset_stats(out_path)
        print("\n--- Dataset Chunk Statistics ---")
        for k, v in stats.items():
            print(f"  {k}: {v}")
        return

    print(f"\n=======================================================")
    print(f"  EchoBase Dataset Ingestion: {settings.DATASET_NAME}")
    print(f"  Language: {args.language} | Limit: {args.limit}")
    print(f"  Chunk Size: {args.chunk_size} tokens | Overlap: {args.overlap} tokens")
    print(f"  Output: {out_path}")
    print(f"=======================================================\n")

    chunker = IndicChunker(
        chunk_size_tokens=args.chunk_size,
        chunk_overlap_tokens=args.overlap,
        language=args.language,
    )
    manager = MSMARCOIngestionManager(chunker=chunker)

    chunks = manager.ingest_and_chunk(
        language=args.language,
        limit=args.limit,
        use_sample=args.use_sample,
        output_filepath=out_path,
    )

    print(f"\nSuccessfully ingested and created {len(chunks)} chunks!")
    stats = ChunkStorage.get_dataset_stats(out_path)
    print("\n--- Summary Statistics ---")
    for k, v in stats.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
