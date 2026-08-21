"""EchoBase Retrieval CLI and Benchmark Tool."""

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
from app.indexing.vector_store import QdrantVectorStore
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.reranker import LocalCrossEncoderReranker, MockReranker
from app.retrieval.service import HybridRetrievalService


async def run_query(args):
    settings = get_settings()
    bm25_path = (
        Path(args.bm25_index)
        if args.bm25_index
        else settings.INDEX_DIR / f"bm25_{args.language}.json"
    )

    if not bm25_path.exists():
        print(f"Error: BM25 index not found at: {bm25_path}")
        print("Please run Phase 3 indexing first: python -m app.indexing.cli ...")
        sys.exit(1)

    print(f"\n=======================================================")
    print(f"  EchoBase Hybrid Retrieval & Reranking")
    print(f"  Query: '{args.query}'")
    print(f"  Language: {args.language}")
    print(f"  Collection: {args.collection or settings.VECTOR_DB_COLLECTION}")
    print(f"  Top K: {args.top_k}")
    print(f"=======================================================\n")

    # Load BM25
    bm25 = BM25Index(language=args.language)
    await bm25.load(bm25_path)

    # Initialize components
    embedder = MockEmbedder() if args.use_mock else LocalSentenceEmbedder()
    vector_store = QdrantVectorStore(
        collection_name=args.collection or settings.VECTOR_DB_COLLECTION,
    )
    # Pre-warm vector store connection
    vector_store._get_client()
    reranker = MockReranker() if args.use_mock else LocalCrossEncoderReranker()

    service = HybridRetrievalService(
        embedder=embedder,
        vector_store=vector_store,
        lexical_index=bm25,
        reranker=reranker,
    )

    chunks, latency = await service.retrieve(
        query=args.query,
        top_k=args.top_k,
    )

    print("\n--- Retrieved & Reranked Context Chunks ---")
    for i, c in enumerate(chunks, start=1):
        print(f"\n[{i}] Score: {c.score} | ID: {c.id} | Source: {c.source}")
        print(f"    Text: {c.text}")
        if c.metadata and c.metadata.title:
            print(f"    Title: {c.metadata.title}")

    print("\n--- Retrieval Latency Breakdown ---")
    print(f"  Preprocess:        {latency.preprocess_ms:.3f} ms")
    print(f"  Dense Retrieval:   {latency.dense_retrieval_ms:.3f} ms")
    print(f"  BM25 Retrieval:    {latency.bm25_retrieval_ms:.3f} ms")
    print(f"  Hybrid Fusion:     {latency.hybrid_fusion_ms:.3f} ms")
    print(f"  Reranking:         {latency.rerank_ms:.3f} ms")
    print(f"  Total Retrieval:   {latency.total_pipeline_ms:.3f} ms")
    print(f"  Met Budget (<25ms):{latency.total_pipeline_ms <= 25.0}")


def main():
    parser = argparse.ArgumentParser(
        description="EchoBase Hybrid Retrieval & Reranking Query Tool"
    )
    parser.add_argument(
        "--query",
        "-q",
        type=str,
        required=True,
        help="Input search query in Indic language or English",
    )
    parser.add_argument(
        "--language",
        "-l",
        type=str,
        default="hi",
        help="Language code (e.g. 'hi', 'bn', 'en')",
    )
    parser.add_argument(
        "--top-k",
        "-k",
        type=int,
        default=3,
        help="Number of final reranked chunks to retrieve",
    )
    parser.add_argument(
        "--collection",
        "-c",
        type=str,
        default=None,
        help="Qdrant collection name",
    )
    parser.add_argument(
        "--bm25-index",
        type=str,
        default=None,
        help="Path to persisted BM25 JSON index file",
    )
    parser.add_argument(
        "--use-mock",
        action="store_true",
        help="Use fast MockEmbedder and MockReranker",
    )

    args = parser.parse_args()
    asyncio.run(run_query(args))


if __name__ == "__main__":
    main()
