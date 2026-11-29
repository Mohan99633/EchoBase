"""Tests for In-Memory Indic BM25 Lexical Index."""

from pathlib import Path
import pytest
from app.core.schemas import DocumentChunk, DocumentMetadata
from app.indexing.bm25_index import BM25Index
from app.indexing.sqlite_fts import SQLiteFTSIndex


@pytest.mark.asyncio
async def test_bm25_disk_miss_preserves_explicit_language(tmp_path):
    bm25 = BM25Index()
    db_path = tmp_path / "fts.db"
    bm25._fts_index = SQLiteFTSIndex(db_path)
    assert await bm25.search("बुद्धिमत्ता", language="hi") == []

    writer = SQLiteFTSIndex(db_path)
    writer.insert_chunks_batch(
        [{"doc_id": "hi-1", "text": "कृत्रिम बुद्धिमत्ता", "language": "hi"}]
    )

    hits = await bm25.search("बुद्धिमत्ता", language="hi")
    assert [hit.id for hit in hits] == ["hi-1"]
    assert await bm25.search("बुद्धिमत्ता", language="mr") == []
    hits = await bm25.search("बुद्धिमत्ता", language="all")
    assert [hit.id for hit in hits] == ["hi-1"]


@pytest.fixture
def sample_chunks():
    return [
        DocumentChunk(
            id="chunk_1",
            text="नई दिल्ली भारत की आधिकारिक राजधानी है। यहाँ संसद और राष्ट्रपति भवन स्थित हैं।",
            metadata=DocumentMetadata(doc_id="doc_1", chunk_index=0, language="hi"),
        ),
        DocumentChunk(
            id="chunk_2",
            text="ताजमहल भारत के आगरा शहर में स्थित है जिसे शाहजहाँ ने बनवाया था।",
            metadata=DocumentMetadata(doc_id="doc_2", chunk_index=0, language="hi"),
        ),
        DocumentChunk(
            id="chunk_3",
            text="सूर्य हमारे सौर मंडल के केंद्र में स्थित एक अत्यंत गर्म प्लाज्मा का तारा है।",
            metadata=DocumentMetadata(doc_id="doc_3", chunk_index=0, language="hi"),
        ),
    ]


@pytest.mark.asyncio
async def test_bm25_tokenization():
    """Verify BM25 tokenizer extracts Indic and Latin words."""
    bm25 = BM25Index()
    tokens = bm25.tokenize("नई दिल्ली भारत की राजधानी 123!")
    assert "नई" in tokens
    assert "दिल्ली" in tokens
    assert "राजधानी" in tokens
    assert "123" in tokens


@pytest.mark.asyncio
async def test_bm25_indexing_and_search(sample_chunks):
    """Verify indexing chunks and retrieving by relevant keyword."""
    bm25 = BM25Index()
    indexed_count = await bm25.index(sample_chunks)
    assert indexed_count == 3
    assert bm25.corpus_size == 3

    # Query 1: Search for capital
    results = await bm25.search("भारत की राजधानी", top_k=2)
    assert len(results) > 0
    assert results[0].id == "chunk_1"
    assert results[0].source == "bm25"
    assert results[0].rank == 1

    # Query 2: Search for sun / solar system
    sun_results = await bm25.search("सौर मंडल सूर्य", top_k=1)
    assert len(sun_results) == 1
    assert sun_results[0].id == "chunk_3"


@pytest.mark.asyncio
async def test_bm25_save_and_load(sample_chunks, tmp_path: Path):
    """Verify persisting and reloading BM25 index."""
    bm25 = BM25Index()
    await bm25.index(sample_chunks)

    save_path = tmp_path / "bm25_test_index.json"
    await bm25.save(save_path)
    assert save_path.exists()

    reloaded_bm25 = BM25Index()
    await reloaded_bm25.load(save_path)
    assert reloaded_bm25.corpus_size == 3

    results = await reloaded_bm25.search("ताजमहल शाहजहाँ", top_k=1)
    assert len(results) == 1
    assert results[0].id == "chunk_2"
