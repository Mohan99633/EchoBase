"""Tests for RAG Orchestrator and Streaming Pipeline."""

import json
import pytest
from app.core.schemas import DocumentChunk, DocumentMetadata, QueryRequest, QueryResponse
from app.indexing.bm25_index import BM25Index
from app.indexing.embeddings import MockEmbedder
from app.indexing.vector_store import QdrantVectorStore
from app.llm.generator import MockLLMGenerator
from app.orchestrator.pipeline import RAGOrchestrator
from app.orchestrator.streaming import StreamingOrchestrator
from app.retrieval.reranker import MockReranker
from app.retrieval.service import HybridRetrievalService


async def create_test_pipeline():
    embedder = MockEmbedder()
    store = QdrantVectorStore(collection_name="test_orch_mem", in_memory=True)
    bm25 = BM25Index()

    chunks = [
        DocumentChunk(
            id="c_1",
            text="नई दिल्ली भारत की आधिकारिक राजधानी और केंद्र शासित प्रदेश है।",
            metadata=DocumentMetadata(doc_id="d_1", language="hi", title="भारत की राजधानी"),
            vector=await embedder.embed_query("नई दिल्ली भारत की आधिकारिक राजधानी और केंद्र शासित प्रदेश है।"),
        ),
        DocumentChunk(
            id="c_2",
            text="ताजमहल मुगल सम्राट शाहजहाँ ने मुमताज़ महल की याद में बनवाया था।",
            metadata=DocumentMetadata(doc_id="d_2", language="hi", title="ताजमहल"),
            vector=await embedder.embed_query("ताजमहल मुगल सम्राट शाहजहाँ ने मुमताज़ महल की याद में बनवाया था।"),
        ),
    ]

    await store.insert(chunks)
    await bm25.index(chunks)

    retrieval_svc = HybridRetrievalService(
        embedder=embedder,
        vector_store=store,
        lexical_index=bm25,
        reranker=MockReranker(),
    )
    generator = MockLLMGenerator()

    orchestrator = RAGOrchestrator(
        retrieval_service=retrieval_svc,
        generator=generator,
    )
    streamer = StreamingOrchestrator(
        retrieval_service=retrieval_svc,
        generator=generator,
    )

    return orchestrator, streamer


@pytest.mark.asyncio
async def test_orchestrator_query_success():
    """Verify end-to-end RAG query execution and latency breakdown."""
    orchestrator, _ = await create_test_pipeline()

    request = QueryRequest(
        query="भारत की राजधानी क्या है?",
        language="hi",
        top_k=2,
    )

    response = await orchestrator.query(request)
    assert isinstance(response, QueryResponse)
    assert response.status == "success"
    assert "नई दिल्ली" in response.answer
    assert len(response.retrieved_chunks) >= 1
    assert response.grounding.is_grounded is True

    # Validate latency breakdown
    lat = response.latency
    assert lat.total_pipeline_ms > 0.0
    assert lat.dense_retrieval_ms >= 0.0
    assert lat.bm25_retrieval_ms >= 0.0
    assert lat.rerank_ms >= 0.0
    assert lat.llm_ttft_ms >= 0.0
    assert lat.met_budget is True


@pytest.mark.asyncio
async def test_orchestrator_empty_query():
    """Verify graceful handling of empty query string."""
    orchestrator, _ = await create_test_pipeline()

    request = QueryRequest(query="   ", language="hi")
    response = await orchestrator.query(request)
    assert response.status == "error"
    assert len(response.retrieved_chunks) == 0


@pytest.mark.asyncio
async def test_streaming_orchestrator():
    """Verify SSE streaming events (context, ttft, token, done)."""
    _, streamer = await create_test_pipeline()

    request = QueryRequest(
        query="ताजमहल किसने बनवाया?",
        language="hi",
        top_k=1,
    )

    events = []
    async for event_line in streamer.stream_query(request):
        if event_line.startswith("data: "):
            payload = json.loads(event_line[6:].strip())
            events.append(payload)

    event_types = [e["type"] for e in events]
    assert "context" in event_types
    assert "ttft" in event_types
    assert "token" in event_types
    assert "done" in event_types
