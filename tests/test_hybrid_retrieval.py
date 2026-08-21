"""Tests for Hybrid Retrieval and Reciprocal Rank Fusion (RRF)."""

import math
import pytest
from app.core.schemas import DocumentChunk, DocumentMetadata, SearchResult
from app.indexing.bm25_index import BM25Index
from app.indexing.embeddings import MockEmbedder
from app.indexing.vector_store import QdrantVectorStore
from app.retrieval.hybrid import HybridRetriever


@pytest.fixture
def mock_search_results():
    dense_res = [
        SearchResult(id="doc_1", text="नई दिल्ली भारत की राजधानी है।", score=0.92, rank=1, source="dense"),
        SearchResult(id="doc_2", text="ताजमहल आगरा में स्थित है।", score=0.85, rank=2, source="dense"),
        SearchResult(id="doc_3", text="सूर्य सौर मंडल का केंद्र है।", score=0.78, rank=3, source="dense"),
    ]
    bm25_res = [
        SearchResult(id="doc_2", text="ताजमहल आगरा में स्थित है।", score=12.5, rank=1, source="bm25"),
        SearchResult(id="doc_1", text="नई दिल्ली भारत की राजधानी है।", score=10.2, rank=2, source="bm25"),
        SearchResult(id="doc_4", text="कोलकाता पश्चिम बंगाल की राजधानी है।", score=8.1, rank=3, source="bm25"),
    ]
    return dense_res, bm25_res


def test_rrf_scoring_and_ranking(mock_search_results):
    """Verify Reciprocal Rank Fusion mathematical calculation."""
    dense_res, bm25_res = mock_search_results
    embedder = MockEmbedder()
    store = QdrantVectorStore(in_memory=True)
    bm25 = BM25Index()

    retriever = HybridRetriever(
        vector_store=store,
        lexical_index=bm25,
        embedder=embedder,
        rrf_k=60,
        dense_weight=1.0,
        bm25_weight=1.0,
    )

    fused = retriever.reciprocal_rank_fusion(dense_res, bm25_res, top_k=4)

    assert len(fused) == 4
    # doc_1 rank dense=1, bm25=2 -> 1/61 + 1/62 = 0.0163934 + 0.016129 = 0.032522
    # doc_2 rank dense=2, bm25=1 -> 1/62 + 1/61 = 0.032522
    # Both doc_1 and doc_2 should be the top two items
    top_ids = {fused[0].id, fused[1].id}
    assert top_ids == {"doc_1", "doc_2"}
    assert math.isclose(fused[0].score, 0.032522, rel_tol=1e-3)
    assert fused[0].source == "hybrid"
    assert fused[0].rank == 1
    assert fused[1].rank == 2


@pytest.mark.asyncio
async def test_hybrid_retriever_parallel_search():
    """Verify parallel dispatch of dense and BM25 search."""
    embedder = MockEmbedder()
    store = QdrantVectorStore(collection_name="test_hybrid_mem", in_memory=True)
    bm25 = BM25Index()

    chunks = [
        DocumentChunk(
            id="c_1",
            text="भारत की आधिकारिक राजधानी नई दिल्ली है।",
            metadata=DocumentMetadata(doc_id="d_1", language="hi"),
            vector=await embedder.embed_query("भारत की आधिकारिक राजधानी नई दिल्ली है।"),
        ),
        DocumentChunk(
            id="c_2",
            text="शाहजहाँ ने मुमताज़ महल की याद में ताजमहल बनवाया।",
            metadata=DocumentMetadata(doc_id="d_2", language="hi"),
            vector=await embedder.embed_query("शाहजहाँ ने मुमताज़ महल की याद में ताजमहल बनवाया।"),
        ),
    ]

    await store.insert(chunks)
    await bm25.index(chunks)

    retriever = HybridRetriever(
        vector_store=store,
        lexical_index=bm25,
        embedder=embedder,
    )

    results = await retriever.search(query="ताजमहल शाहजहाँ", hybrid_top_k=2)
    assert len(results) == 2
    assert results[0].id == "c_2"
    assert results[0].source == "hybrid"
