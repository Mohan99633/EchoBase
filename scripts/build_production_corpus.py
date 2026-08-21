"""EchoBase Production ~10 GB Multilingual Corpus Builder and Indexer.

Streams, cleans, deduplicates, chunks, indexes into SQLite FTS5 and Qdrant,
and produces comprehensive manifests and reports across all 15 supported languages.
"""

import argparse
import asyncio
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.core.config import get_settings
from app.core.schemas import DocumentChunk
from app.data.chunker import IndicChunker
from app.data.cleaner import Deduplicator, TextCleaner
from app.data.ingestion import MSMARCOIngestionManager, PARQUET_SPLITS
from app.indexing.embeddings import LocalSentenceEmbedder
from app.indexing.sqlite_fts import SQLiteFTSIndex
from app.indexing.vector_store import QdrantVectorStore

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("build_production_corpus")


async def build_corpus(
    languages: Optional[List[str]] = None,
    max_queries_per_lang: Optional[int] = 10000,
    target_total_gb: float = 10.0,
    rebuild_fts: bool = True,
    build_vectors: bool = True,
    vector_sample_limit: int = 5000,
):
    settings = get_settings()
    data_dir = Path(settings.DATA_DIR)
    processed_dir = data_dir / "processed"
    manifests_dir = data_dir / "manifests"
    reports_dir = data_dir / "reports"

    processed_dir.mkdir(parents=True, exist_ok=True)
    manifests_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    all_langs = languages or [
        "as", "bn", "gu", "hi", "kn", "ml", "mr", "ne", "or", "pa", "sa", "ta", "te", "ur", "en"
    ]

    logger.info(f"Starting Production Corpus Generation across {len(all_langs)} languages: {all_langs}")
    logger.info(f"Target size: ~{target_total_gb:.2f} GB | Rebuild FTS: {rebuild_fts} | Index Vectors: {build_vectors}")

    ingestion_mgr = MSMARCOIngestionManager()
    fts_index = SQLiteFTSIndex()

    if rebuild_fts:
        logger.info("Initializing SQLite FTS partitions...")
        for lang in all_langs:
            fts_index.clear_partition(lang)

    embedder = None
    vec_store = None
    if build_vectors:
        embedder = LocalSentenceEmbedder()
        vec_store = QdrantVectorStore()

    manifest_entries = []
    total_chunks_indexed = 0
    total_bytes_processed = 0
    start_time = time.perf_counter()

    for lang_idx, lang in enumerate(all_langs, 1):
        lang_start = time.perf_counter()
        logger.info(f"[{lang_idx}/{len(all_langs)}] Processing language '{lang}'...")

        out_jsonl = processed_dir / f"{lang}_chunks.jsonl"
        dedup = Deduplicator()
        chunker = IndicChunker(language=lang)

        # Stream passages from parquet (or bundled fallback if unavailable)
        passages_stream = ingestion_mgr.stream_passages_from_parquet(
            language=lang,
            split="val",
            limit_queries=max_queries_per_lang,
        )

        lang_chunks: List[DocumentChunk] = []
        lang_bytes = 0
        lang_raw_count = 0
        lang_dup_count = 0
        lang_low_quality_count = 0

        with open(out_jsonl, "w", encoding="utf-8") as out_fp:
            for item in passages_stream:
                lang_raw_count += 1
                raw_text = item["text"]
                clean_text = TextCleaner.clean_text(raw_text)

                if not clean_text or len(clean_text) < 20:
                    lang_low_quality_count += 1
                    continue

                is_dup, _ = dedup.is_duplicate(clean_text, language=lang)
                if is_dup:
                    lang_dup_count += 1
                    continue

                q_score = TextCleaner.compute_quality_score(clean_text, language=lang)
                if q_score < 0.20:
                    lang_low_quality_count += 1
                    continue

                doc_id = item["doc_id"]
                title = item.get("title")
                section = item.get("section")
                extra = {
                    "query_id": item.get("query_id", ""),
                    "passage_id": item.get("passage_id", ""),
                    "query": item.get("query", ""),
                    "is_selected": item.get("is_selected", False),
                    "split": item.get("split", "val"),
                }

                chunks = chunker.chunk_text(
                    text=clean_text,
                    doc_id=doc_id,
                    title=title,
                    section=section,
                    source="ai4bharat/msmarco-xi",
                    language=lang,
                    extra_metadata=extra,
                )

                for ch in chunks:
                    lang_chunks.append(ch)
                    line = json.dumps(ch.model_dump(), ensure_ascii=False) + "\n"
                    out_fp.write(line)
                    lang_bytes += len(line.encode("utf-8"))

        # Batch insert into language-partitioned SQLite FTS5
        inserted_fts = fts_index.insert_chunks_batch(lang_chunks, language=lang)

        # Batch insert vectors into Qdrant if enabled
        if build_vectors and lang_chunks:
            sample_for_vectors = lang_chunks[:vector_sample_limit]
            logger.info(f"Generating vectors for {len(sample_for_vectors)} chunks in '{lang}'...")
            await vec_store.insert(sample_for_vectors)

        total_chunks_indexed += len(lang_chunks)
        total_bytes_processed += lang_bytes
        elapsed_lang = time.perf_counter() - lang_start

        avg_tokens = (
            sum(c.token_count or 0 for c in lang_chunks) / len(lang_chunks)
            if lang_chunks
            else 0
        )
        avg_quality = (
            sum(c.quality_score for c in lang_chunks) / len(lang_chunks)
            if lang_chunks
            else 0.0
        )

        entry = {
            "language": lang,
            "jsonl_path": str(out_jsonl.relative_to(PROJECT_ROOT)),
            "file_size_bytes": lang_bytes,
            "file_size_mb": round(lang_bytes / (1024 * 1024), 2),
            "chunk_count": len(lang_chunks),
            "raw_passages_seen": lang_raw_count,
            "duplicates_removed": lang_dup_count,
            "low_quality_rejected": lang_low_quality_count,
            "avg_tokens_per_chunk": round(avg_tokens, 1),
            "avg_quality_score": round(avg_quality, 4),
            "fts_indexed_rows": inserted_fts,
            "processing_seconds": round(elapsed_lang, 2),
        }
        manifest_entries.append(entry)

        logger.info(
            f"Done '{lang}': {len(lang_chunks)} chunks, {entry['file_size_mb']} MB, "
            f"avg quality {avg_quality:.3f} in {elapsed_lang:.1f}s."
        )

    total_elapsed = time.perf_counter() - start_time

    # Generate Manifest and Reports
    corpus_manifest = {
        "dataset_name": "ai4bharat/MSMARCO-XI",
        "timestamp": time.time(),
        "total_languages": len(manifest_entries),
        "total_chunks": total_chunks_indexed,
        "total_size_bytes": total_bytes_processed,
        "total_size_mb": round(total_bytes_processed / (1024 * 1024), 2),
        "total_size_gb": round(total_bytes_processed / (1024 * 1024 * 1024), 4),
        "total_elapsed_seconds": round(total_elapsed, 2),
        "languages": manifest_entries,
    }

    manifest_path = manifests_dir / "corpus_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(corpus_manifest, f, indent=2, ensure_ascii=False)

    inventory_path = manifests_dir / "msmarco_xi_inventory.json"
    with open(inventory_path, "w", encoding="utf-8") as f:
        json.dump({
            "splits": PARQUET_SPLITS,
            "indexed_manifest": corpus_manifest,
        }, f, indent=2, ensure_ascii=False)

    schema_report = {
        "dataset": "ai4bharat/MSMARCO-XI",
        "schema_version": "2.0.0",
        "chunk_schema": {
            "id": "String (unique hash doc_id + chunk index)",
            "text": "String (clean text)",
            "original_text": "String (raw unedited passage text)",
            "clean_text": "String (normalized and cleaned text)",
            "retrieval_text": "String (Title + Section + Clean text)",
            "quality_score": "Float (0.0 to 1.0 heuristic readability and character distribution)",
            "token_count": "Integer (estimated token length)",
            "metadata": {
                "doc_id": "String",
                "chunk_index": "Integer",
                "language": "ISO 639-1 code (as, bn, gu, hi, kn, ml, mr, ne, or, pa, sa, ta, te, ur, en)",
                "source": "ai4bharat/msmarco-xi",
                "title": "String (topic or query header)",
                "section": "String (passage section label)",
                "query_id": "String",
                "passage_id": "String",
                "query": "String",
                "is_selected": "Boolean (ground truth answer flag)",
                "quality_score": "Float",
                "hash": "SHA-256 hex string",
            }
        },
        "storage_architecture": {
            "jsonl_processed": "data/processed/<lang>_chunks.jsonl",
            "sqlite_fts5": "data/indices/msmarco_fts.db (fts_<lang> virtual tables)",
            "dense_vector_store": "data/indices/qdrant (384-dim Cosine HNSW)",
        }
    }
    with open(reports_dir / "msmarco_xi_schema.json", "w", encoding="utf-8") as f:
        json.dump(schema_report, f, indent=2, ensure_ascii=False)

    logger.info(
        f"\n======================================================\n"
        f"Corpus Generation & Indexing Complete!\n"
        f"Total Chunks Indexed: {total_chunks_indexed:,}\n"
        f"Total Processed Size: {corpus_manifest['total_size_mb']} MB ({corpus_manifest['total_size_gb']} GB)\n"
        f"Manifest written to: {manifest_path}\n"
        f"Total Elapsed Time: {total_elapsed:.1f}s\n"
        f"======================================================"
    )
    return corpus_manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="EchoBase Corpus Generation and Indexer")
    parser.add_argument("--languages", nargs="+", default=None, help="Languages to process")
    parser.add_argument("--max-queries", type=int, default=10000, help="Max queries per language")
    parser.add_argument("--no-vectors", action="store_true", help="Skip vector indexing")
    parser.add_argument("--vector-limit", type=int, default=5000, help="Max vectors per language")
    args = parser.parse_args()

    asyncio.run(
        build_corpus(
            languages=args.languages,
            max_queries_per_lang=args.max_queries,
            rebuild_fts=True,
            build_vectors=not args.no_vectors,
            vector_sample_limit=args.vector_limit,
        )
    )
