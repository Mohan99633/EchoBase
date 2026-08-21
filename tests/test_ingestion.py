"""Tests for Dataset Ingestion, Bundled Corpus, and Chunk Storage."""

from pathlib import Path
import pytest
from app.data.chunker import IndicChunker
from app.data.ingestion import MSMARCOIngestionManager
from app.data.storage import ChunkStorage


def test_bundled_sample_corpus():
    """Verify bundled sample dataset returns valid multilingual entries."""
    manager = MSMARCOIngestionManager()
    hi_samples = manager.get_bundled_sample_corpus("hi")
    assert len(hi_samples) >= 5
    assert all("text" in doc and "doc_id" in doc for doc in hi_samples)
    assert hi_samples[0]["language"] == "hi"

    bn_samples = manager.get_bundled_sample_corpus("bn")
    assert len(bn_samples) >= 2
    assert bn_samples[0]["language"] == "bn"

    en_samples = manager.get_bundled_sample_corpus("en")
    assert len(en_samples) >= 2
    assert en_samples[0]["language"] == "en"


def test_ingest_and_chunk_sample(tmp_path: Path):
    """Verify full ingestion and chunking workflow on sample dataset with JSONL export."""
    manager = MSMARCOIngestionManager()
    out_file = tmp_path / "test_hi_chunks.jsonl"

    chunks = manager.ingest_and_chunk(
        language="hi",
        limit=5,
        use_sample=True,
        output_filepath=out_file,
    )

    assert len(chunks) >= 5
    assert out_file.exists()

    # Verify loaded chunks match serialized data
    loaded_chunks = ChunkStorage.load_all_chunks(out_file)
    assert len(loaded_chunks) == len(chunks)
    assert loaded_chunks[0].id == chunks[0].id
    assert loaded_chunks[0].metadata.doc_id == chunks[0].metadata.doc_id
    assert loaded_chunks[0].metadata.language == "hi"


def test_chunk_storage_statistics(tmp_path: Path):
    """Verify ChunkStorage.get_dataset_stats computes accurate metrics."""
    manager = MSMARCOIngestionManager()
    out_file = tmp_path / "stats_test_chunks.jsonl"

    manager.ingest_and_chunk(
        language="hi",
        limit=5,
        use_sample=True,
        output_filepath=out_file,
    )

    stats = ChunkStorage.get_dataset_stats(out_file)
    assert stats["total_chunks"] >= 5
    assert stats["unique_documents"] >= 5
    assert "hi" in stats["languages"]
    assert stats["avg_tokens_per_chunk"] > 0
    assert stats["min_tokens"] > 0
    assert stats["max_tokens"] >= stats["min_tokens"]
