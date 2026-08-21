"""Tests for Embeddings Providers (MockEmbedder & LocalSentenceEmbedder)."""

import math
import numpy as np
import pytest
from app.indexing.embeddings import MockEmbedder, LocalSentenceEmbedder


@pytest.mark.asyncio
async def test_mock_embedder_dimension_and_norm():
    """Verify MockEmbedder outputs correct dimension and normalized unit vectors."""
    embedder = MockEmbedder(dimension=384)
    assert embedder.dimension == 384

    vec = await embedder.embed_query("भारत की राजधानी")
    assert len(vec) == 384
    norm = math.isclose(np.linalg.norm(vec), 1.0, rel_tol=1e-4)
    assert norm is True


@pytest.mark.asyncio
async def test_mock_embedder_determinism():
    """Verify identical text produces identical embedding vector."""
    embedder = MockEmbedder(dimension=384)
    v1 = await embedder.embed_query("ताजमहल")
    v2 = await embedder.embed_query("ताजमहल")
    assert v1 == v2

    v3 = await embedder.embed_query("सूर्य")
    assert v1 != v3


@pytest.mark.asyncio
async def test_mock_embedder_batch_embedding():
    """Verify embedding a batch of documents."""
    embedder = MockEmbedder(dimension=384)
    texts = ["वाक्य एक", "वाक्य दो", "वाक्य तीन"]
    vectors = await embedder.embed_documents(texts)
    assert len(vectors) == 3
    for v in vectors:
        assert len(v) == 384
        assert math.isclose(np.linalg.norm(v), 1.0, rel_tol=1e-4)


@pytest.mark.asyncio
async def test_local_sentence_embedder_mock_fallback():
    """Verify LocalSentenceEmbedder functions cleanly."""
    embedder = LocalSentenceEmbedder(model_name="mock-model")
    vec = await embedder.embed_query("परीक्षण प्रश्न")
    assert len(vec) == 384
