"""EchoBase End-to-End RAG Query CLI & Latency Benchmark Tool."""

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
from app.core.schemas import QueryRequest
from app.indexing.bm25_index import BM25Index
from app.indexing.embeddings import LocalSentenceEmbedder, MockEmbedder
from app.indexing.vector_store import QdrantVectorStore
from app.llm.generator import LocalLLMGenerator, MockLLMGenerator
from app.orchestrator.pipeline import RAGOrchestrator
from app.orchestrator.streaming import StreamingOrchestrator
from app.retrieval.reranker import LocalCrossEncoderReranker, MockReranker
from app.retrieval.service import HybridRetrievalService


async def run_orchestrator_cli(args):
    settings = get_settings()
    bm25_path = (
        Path(args.bm25_index)
        if args.bm25_index
        else settings.INDEX_DIR / f"bm25_{args.language}.json"
    )

    bm25 = BM25Index(language=args.language)
    if bm25_path.exists():
        await bm25.load(bm25_path)

    embedder = MockEmbedder() if args.use_mock else LocalSentenceEmbedder()
    vector_store = QdrantVectorStore(
        collection_name=args.collection or settings.VECTOR_DB_COLLECTION,
    )
    vector_store._get_client()  # Warmup
    reranker = MockReranker() if args.use_mock else LocalCrossEncoderReranker()

    retrieval_svc = HybridRetrievalService(
        embedder=embedder,
        vector_store=vector_store,
        lexical_index=bm25,
        reranker=reranker,
    )
    generator = MockLLMGenerator() if args.use_mock else LocalLLMGenerator()

    print(f"\n=======================================================")
    print(f"  EchoBase End-to-End RAG Pipeline")
    print(f"  Query: '{args.query}'")
    print(f"  Language: {args.language}")
    print(f"  Mode: {'Mock' if args.use_mock else 'Local GGUF + Real Models'}")
    print(f"=======================================================\n")

    request = QueryRequest(
        query=args.query,
        language=args.language,
        top_k=args.top_k,
    )

    if args.stream:
        streamer = StreamingOrchestrator(
            retrieval_service=retrieval_svc,
            generator=generator,
        )
        print("Streaming Events:")
        async for chunk in streamer.stream_query(request):
            print(chunk, end="")
    else:
        orchestrator = RAGOrchestrator(
            retrieval_service=retrieval_svc,
            generator=generator,
        )
        response = await orchestrator.query(request)

        print(f"Answer: {response.answer}\n")
        print(f"Retrieved Chunks ({len(response.retrieved_chunks)}):")
        for idx, c in enumerate(response.retrieved_chunks, start=1):
            title = f" [{c.metadata.title}]" if c.metadata and c.metadata.title else ""
            print(f"  [{idx}]{title} {c.text}")

        lat = response.latency
        print(f"\n--- Sub-200ms Latency Budget Breakdown ---")
        print(f"  Preprocess:             {lat.preprocess_ms:.3f} ms")
        print(f"  Dense Retrieval:        {lat.dense_retrieval_ms:.3f} ms")
        print(f"  BM25 Retrieval:         {lat.bm25_retrieval_ms:.3f} ms")
        print(f"  Hybrid Fusion:          {lat.hybrid_fusion_ms:.3f} ms")
        print(f"  Cross-Encoder Rerank:   {lat.rerank_ms:.3f} ms")
        print(f"  Context Construction:   {lat.context_construction_ms:.3f} ms")
        print(f"  LLM TTFT:               {lat.llm_ttft_ms:.3f} ms")
        print(f"  LLM Total Generation:   {lat.llm_generation_ms:.3f} ms")
        print(f"  Guardrails / Grounding: {lat.guardrails_ms:.3f} ms")
        print(f"  -------------------------------------------")
        print(f"  Total Pipeline Latency: {lat.total_pipeline_ms:.3f} ms")
        print(f"  Met Sub-200ms Budget:   {lat.met_budget}")


def main():
    parser = argparse.ArgumentParser(description="EchoBase RAG Orchestrator CLI")
    parser.add_argument(
        "--query",
        "-q",
        type=str,
        required=True,
        help="Search question / query string",
    )
    parser.add_argument(
        "--language",
        "-l",
        type=str,
        default="hi",
        help="Language code",
    )
    parser.add_argument(
        "--top-k",
        "-k",
        type=int,
        default=3,
        help="Top-k context chunks",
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
        help="Path to BM25 JSON index file",
    )
    parser.add_argument(
        "--stream",
        action="store_true",
        help="Stream tokens via SSE format",
    )
    parser.add_argument(
        "--use-mock",
        action="store_true",
        help="Use fast Mock models",
    )

    args = parser.parse_args()
    asyncio.run(run_orchestrator_cli(args))


if __name__ == "__main__":
    main()
