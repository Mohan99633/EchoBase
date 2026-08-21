"""EchoBase Full-Scale Dataset Downloader & Preprocessor for AI4Bharat/MSMARCO-XI."""

import argparse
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
from app.data.chunker import ChunkerFactory, ChunkingStrategy
from app.data.ingestion import MSMARCOIngestionManager
from app.indexing.sqlite_fts import SQLiteFTSIndex

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("download_dataset")


def main():
    parser = argparse.ArgumentParser(description="Download and preprocess AI4Bharat/MSMARCO-XI dataset")
    parser.add_argument(
        "--languages",
        "-l",
        nargs="+",
        default=["as", "bn", "gu", "hi", "kn", "ml", "mr", "ne", "or", "pa", "sa", "ta", "te", "ur", "en"],
        help="List of language codes to download and ingest",
    )
    parser.add_argument(
        "--tier",
        type=int,
        choices=[1, 2, 3],
        default=1,
        help="Dataset tier: 1=Selected Ground-Truth Passages (Fastest, High Precision), 2=Full Validation Split (~101k queries/lang), 3=Full Training Set (~808k queries/lang)",
    )
    parser.add_argument(
        "--selected-only",
        action="store_true",
        help="Ingest only human-verified ground truth answer passages (is_selected=1)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=500,
        help="Maximum queries/documents per language (default: 500)",
    )
    parser.add_argument(
        "--strategy",
        type=str,
        default="sentence_boundary",
        choices=["sentence_boundary", "retrieval_optimized", "adaptive_semantic"],
        help="Chunking strategy to apply",
    )
    parser.add_argument(
        "--use-sample",
        action="store_true",
        help="Use high-quality bundled multi-domain sample corpus for offline execution",
    )
    parser.add_argument(
        "--index-fts",
        action="store_true",
        default=True,
        help="Automatically index into disk-backed SQLite FTS5 (default: True)",
    )
    args = parser.parse_args()

    settings = get_settings()
    settings.ensure_directories()
    processed_dir = settings.DATA_DIR / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)

    strategy_enum = ChunkingStrategy(args.strategy)
    logger.info(
        f"Starting dataset ingestion (Tier {args.tier}, Strategy '{strategy_enum.value}', "
        f"Limit: {args.limit} docs/lang, Selected Only: {args.selected_only})..."
    )

    fts_engine = SQLiteFTSIndex() if args.index_fts else None

    total_chunks = 0
    for lang in args.languages:
        chunker = ChunkerFactory.create(strategy=strategy_enum, language=lang)
        manager = MSMARCOIngestionManager(chunker=chunker)
        output_file = processed_dir / f"{lang}_chunks.jsonl"

        logger.info(f"Processing language: '{lang}' -> {output_file.name}")
        chunks = manager.ingest_and_chunk(
            language=lang,
            limit=args.limit,
            use_sample=args.use_sample,
            output_filepath=output_file,
        )

        if fts_engine and chunks:
            raw_dicts = [
                {
                    "doc_id": c.id,
                    "title": c.metadata.title or "",
                    "text": c.text,
                    "language": c.metadata.language,
                    "query": c.metadata.extra.get("query", ""),
                    "is_selected": c.metadata.extra.get("is_selected", False),
                }
                for c in chunks
            ]
            fts_engine.insert_chunks_batch(raw_dicts, language=lang)

        logger.info(f"  Processed & Indexed {len(chunks)} chunks for '{lang}'.")
        total_chunks += len(chunks)

    stats = fts_engine.get_partition_stats() if fts_engine else {}

    print("\n=======================================================")
    print("  Dataset Ingestion & Indexing Complete!")
    print(f"  Dataset Tier: Tier {args.tier}")
    print(f"  Languages Ingested: {', '.join(args.languages)}")
    print(f"  Total Chunks Generated: {total_chunks}")
    print(f"  FTS5 Partitions Active: {len(stats)} languages")
    print(f"  Output Directory: {processed_dir}")
    print("=======================================================\n")


if __name__ == "__main__":
    main()
