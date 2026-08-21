"""EchoBase Indexing CLI Runner."""

import argparse
import asyncio
import sys
from pathlib import Path

# Ensure UTF-8 stdout encoding for Indic characters on Windows
if sys.stdout.encoding != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
from app.core.config import get_settings
from app.indexing.bm25_index import BM25Index
from app.indexing.embeddings import LocalSentenceEmbedder, MockEmbedder
from app.indexing.pipeline import IndexingPipeline
from app.indexing.vector_store import QdrantVectorStore


async def run_indexing(args):
    settings = get_settings()
    input_file = Path(args.input)
    if not input_file.exists():
        print(f"Error: Input chunks file not found: {input_file}")
        sys.exit(1)

    print(f"\n=======================================================")
    print(f"  EchoBase Dual Indexing Engine")
    print(f"  Input Chunks: {input_file}")
    print(f"  Collection: {args.collection or settings.VECTOR_DB_COLLECTION}")
    print(f"  Embedding Mode: {'Mock' if args.use_mock else 'SentenceTransformer'}")
    print(f"  Batch Size: {args.batch_size}")
    print(f"=======================================================\n")

    embedder = MockEmbedder() if args.use_mock else LocalSentenceEmbedder()
    vector_store = QdrantVectorStore(
        collection_name=args.collection or settings.VECTOR_DB_COLLECTION,
        in_memory=args.in_memory,
    )
    bm25 = BM25Index(language=args.language)

    pipeline = IndexingPipeline(
        embedder=embedder,
        vector_store=vector_store,
        bm25_index=bm25,
    )

    bm25_output = (
        Path(args.bm25_output)
        if args.bm25_output
        else settings.INDEX_DIR / f"bm25_{args.language}.json"
    )

    result = await pipeline.index_file(
        jsonl_path=input_file,
        batch_size=args.batch_size,
        persist_bm25_path=bm25_output,
    )

    print("\n--- Indexing Completed Successfully ---")
    for k, v in result.items():
        print(f"  {k}: {v}")
    print(f"  BM25 Index File: {bm25_output}")


def main():
    parser = argparse.ArgumentParser(
        description="EchoBase Indexing Tool for Qdrant Vector Store & BM25"
    )
    parser.add_argument(
        "--input",
        "-i",
        type=str,
        required=True,
        help="Path to JSONL chunks file",
    )
    parser.add_argument(
        "--language",
        "-l",
        type=str,
        default="hi",
        help="Language code (e.g. 'hi', 'bn', 'en')",
    )
    parser.add_argument(
        "--collection",
        "-c",
        type=str,
        default=None,
        help="Qdrant collection name",
    )
    parser.add_argument(
        "--batch-size",
        "-b",
        type=int,
        default=32,
        help="Batch size for embedding generation",
    )
    parser.add_argument(
        "--use-mock",
        action="store_true",
        help="Use fast MockEmbedder instead of downloading SentenceTransformer weights",
    )
    parser.add_argument(
        "--in-memory",
        action="store_true",
        help="Use in-memory Qdrant instead of disk/server",
    )
    parser.add_argument(
        "--bm25-output",
        type=str,
        default=None,
        help="Destination path for BM25 JSON index file",
    )

    args = parser.parse_args()
    asyncio.run(run_indexing(args))


if __name__ == "__main__":
    main()
