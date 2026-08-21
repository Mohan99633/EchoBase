"""Tests verifying abstract interface contracts and type enforcement."""

import pytest
from typing import AsyncGenerator, List, Optional
from app.core.interfaces import (
    BaseEmbedder,
    BaseVectorStore,
    BaseLexicalIndex,
    BaseReranker,
    BaseLLMGenerator,
    BaseSTTEngine,
    BaseGuardrailsEngine,
    BaseOrchestrator,
)
from app.core.schemas import (
    DocumentChunk,
    DocumentMetadata,
    GenerationResult,
    QueryRequest,
    QueryResponse,
    SearchResult,
    TranscriptionResult,
    ValidationResult,
    LatencyBreakdown,
)


@pytest.mark.asyncio
async def test_mock_embedder_interface():
    """Verify BaseEmbedder concrete implementation."""
    class MockEmbedder(BaseEmbedder):
        async def embed_query(self, text: str) -> List[float]:
            return [0.1] * 384

        async def embed_documents(self, texts: List[str]) -> List[List[float]]:
            return [[0.1] * 384 for _ in texts]

        @property
        def dimension(self) -> int:
            return 384

    embedder = MockEmbedder()
    vec = await embedder.embed_query("परीक्षण")
    assert len(vec) == 384
    assert embedder.dimension == 384


@pytest.mark.asyncio
async def test_mock_vector_store_interface():
    """Verify BaseVectorStore concrete implementation."""
    class MockVectorStore(BaseVectorStore):
        def __init__(self):
            self.items: List[DocumentChunk] = []

        async def insert(self, chunks: List[DocumentChunk]) -> int:
            self.items.extend(chunks)
            return len(chunks)

        async def search(
            self, query_vector: List[float], top_k: int = 20, language: Optional[str] = None
        ) -> List[SearchResult]:
            return [
                SearchResult(
                    id=c.id,
                    text=c.text,
                    score=0.95,
                    rank=idx + 1,
                    source="dense",
                    metadata=c.metadata,
                )
                for idx, c in enumerate(self.items[:top_k])
            ]

        async def count(self) -> int:
            return len(self.items)

        async def clear(self) -> None:
            self.items.clear()

    store = MockVectorStore()
    chunk = DocumentChunk(
        id="chunk_1",
        text="नमस्ते दुनिया",
        metadata=DocumentMetadata(doc_id="doc_1", language="hi"),
        vector=[0.1] * 384,
    )
    inserted = await store.insert([chunk])
    assert inserted == 1
    assert await store.count() == 1

    results = await store.search([0.1] * 384, top_k=5)
    assert len(results) == 1
    assert results[0].id == "chunk_1"
    assert results[0].source == "dense"


@pytest.mark.asyncio
async def test_mock_guardrails_interface():
    """Verify BaseGuardrailsEngine concrete implementation."""
    class MockGuardrails(BaseGuardrailsEngine):
        async def validate_grounding(
            self, query: str, context: str, answer: str
        ) -> ValidationResult:
            return ValidationResult(
                is_grounded=True,
                grounding_score=0.98,
                confidence=1.0,
                rationale="Fully supported by retrieved chunk context.",
            )

    guardrails = MockGuardrails()
    res = await guardrails.validate_grounding(
        query="भारत की राजधानी क्या है?",
        context="नई दिल्ली भारत की राजधानी है।",
        answer="नई दिल्ली भारत की राजधानी है।",
    )
    assert res.is_grounded is True
    assert res.grounding_score >= 0.9
