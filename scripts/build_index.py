"""EchoBase Production Dual Index Builder (Dense Vector Store + Lexical BM25)."""

import argparse
import asyncio
import logging
import sys
import time
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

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

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("build_index")


async def build_indexes(args):
    settings = get_settings()
    settings.ensure_directories()

    processed_dir = settings.DATA_DIR / "processed"
    if not processed_dir.exists():
        logger.error(f"Processed chunks directory not found: {processed_dir}. Run scripts/download_dataset.py first.")
        sys.exit(1)

    chunk_files = list(processed_dir.glob("*_chunks.jsonl"))
    if not chunk_files:
        logger.error(f"No chunk files found in {processed_dir}. Please run download_dataset.py first.")
        sys.exit(1)

    print("\n=======================================================")
    print("  EchoBase Production Dual Index Builder")
    print(f"  Processed Directory: {processed_dir}")
    print(f"  Embedding Mode: {'Mock' if args.use_mock else 'SentenceTransformer'}")
    print(f"  Batch Size: {args.batch_size}")
    print(f"  Vector Collection: {args.collection or settings.VECTOR_DB_COLLECTION}")
    print("=======================================================\n")

    embedder = MockEmbedder() if args.use_mock else LocalSentenceEmbedder()
    vector_store = QdrantVectorStore(
        collection_name=args.collection or settings.VECTOR_DB_COLLECTION,
        in_memory=args.in_memory,
    )

    pipeline = IndexingPipeline(
        embedder=embedder,
        vector_store=vector_store,
    )

    t_start = time.perf_counter()
    total_docs = 0
    total_chunks = 0

    for chunk_file in chunk_files:
        lang = chunk_file.stem.split("_")[0]
        bm25_output = settings.INDEX_DIR / f"bm25_{lang}.json"

        logger.info(f"Indexing language '{lang}' from {chunk_file.name}...")
        res = await pipeline.index_file(
            jsonl_path=chunk_file,
            batch_size=args.batch_size,
            persist_bm25_path=bm25_output,
        )
        total_docs += res.get("unique_documents", 0)
        total_chunks += res.get("total_chunks", 0)
        logger.info(f"  Completed '{lang}': {res.get('total_chunks')} chunks indexed in {res.get('elapsed_seconds')}s.")

    total_time = time.perf_counter() - t_start

    print("\n=======================================================")
    print("  Dual Index Construction Finished!")
    print(f"  Total Languages Indexed: {len(chunk_files)}")
    print(f"  Total Unique Documents: {total_docs}")
    print(f"  Total Chunks Upserted: {total_chunks}")
    print(f"  Total Duration: {total_time:.2f}s")
    print(f"  Qdrant Storage Path: {settings.INDEX_DIR / 'qdrant'}")
    print(f"  BM25 Indexes: {settings.INDEX_DIR}")
    print("=======================================================\n")


def main():
    parser = argparse.ArgumentParser(description="Build production Qdrant & BM25 indexes for EchoBase")
    parser.add_argument("--batch-size", "-b", type=int, default=32, help="Embedding batch size (default: 32)")
    parser.add_argument("--collection", "-c", type=str, default=None, help="Qdrant collection name")
    parser.add_argument("--use-mock", action="store_true", help="Use fast zero-weight MockEmbedder")
    parser.add_argument("--in-memory", action="store_true", help="Use in-memory Qdrant instance")
    args = parser.parse_args()

    asyncio.run(build_indexes(args))


if __name__ == "__main__":
    main()
