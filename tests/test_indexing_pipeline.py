"""Tests for Dual Indexing Pipeline."""

from pathlib import Path
import pytest
from app.core.schemas import DocumentChunk, DocumentMetadata
from app.indexing.bm25_index import BM25Index
from app.indexing.embeddings import MockEmbedder
from app.indexing.pipeline import IndexingPipeline
from app.indexing.vector_store import QdrantVectorStore
from app.data.storage import ChunkStorage


@pytest.fixture
def sample_test_chunks():
    return [
        DocumentChunk(
            id="pipe_1",
            text="कोलकाता भारत के पश्चिम बंगाल की राजधानी है।",
            metadata=DocumentMetadata(doc_id="doc_bn_1", chunk_index=0, language="bn"),
        ),
        DocumentChunk(
            id="pipe_2",
            text="चेन्नई तमिलनाडु की राजधानी है और यह दक्षिण भारत का प्रमुख सांस्कृतिक केंद्र है।",
            metadata=DocumentMetadata(doc_id="doc_ta_1", chunk_index=0, language="ta"),
        ),
    ]


@pytest.mark.asyncio
async def test_indexing_pipeline_chunks(sample_test_chunks, tmp_path: Path):
    """Verify dual indexing pipeline indexes into both Qdrant and BM25 simultaneously."""
    embedder = MockEmbedder(dimension=384)
    vector_store = QdrantVectorStore(
        collection_name="test_pipe_mem",
        dimension=384,
        in_memory=True,
    )
    bm25 = BM25Index()

    pipeline = IndexingPipeline(
        embedder=embedder,
        vector_store=vector_store,
        bm25_index=bm25,
    )

    bm25_out = tmp_path / "bm25_pipe.json"
    result = await pipeline.index_chunks(
        sample_test_chunks,
        batch_size=2,
        persist_bm25_path=bm25_out,
    )

    assert result["status"] == "success"
    assert result["total_chunks"] == 2
    assert result["dense_inserted"] == 2
    assert result["bm25_inserted"] == 2
    assert bm25_out.exists()

    # Search in dense store with exact chunk text (guarantees top match with MockEmbedder)
    q_vec = await embedder.embed_query("कोलकाता भारत के पश्चिम बंगाल की राजधानी है।")
    dense_res = await vector_store.search(q_vec, top_k=1)
    assert len(dense_res) == 1
    assert dense_res[0].id == "pipe_1"
    assert dense_res[0].score >= 0.99

    # Search in BM25
    bm25_res = await bm25.search("चेन्नई तमिलनाडु", top_k=1)
    assert len(bm25_res) == 1
    assert bm25_res[0].id == "pipe_2"


@pytest.mark.asyncio
async def test_indexing_pipeline_file(sample_test_chunks, tmp_path: Path):
    """Verify indexing pipeline directly from a JSONL file."""
    jsonl_file = tmp_path / "input_chunks.jsonl"
    ChunkStorage.save_chunks_jsonl(sample_test_chunks, jsonl_file)

    embedder = MockEmbedder(dimension=384)
    vector_store = QdrantVectorStore(
        collection_name="test_pipe_file",
        dimension=384,
        in_memory=True,
    )
    bm25 = BM25Index()

    pipeline = IndexingPipeline(
        embedder=embedder,
        vector_store=vector_store,
        bm25_index=bm25,
    )

    bm25_out = tmp_path / "bm25_from_file.json"
    result = await pipeline.index_file(
        jsonl_path=jsonl_file,
        persist_bm25_path=bm25_out,
    )

    assert result["status"] == "success"
    assert result["total_chunks"] == 2
    assert await vector_store.count() == 2
