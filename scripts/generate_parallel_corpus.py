"""EchoBase High-Speed Parallel ~10 GB Multilingual Corpus Generator.

Processes all 15 languages concurrently using ProcessPoolExecutor,
cleans, deduplicates, chunks into 300-700 tokens, writes partitioned JSONL files,
and performs high-throughput bulk indexing into SQLite FTS5.
"""

import argparse
import concurrent.futures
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

if sys.stdout.encoding != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

from app.core.config import get_settings
from app.data.chunker import IndicChunker
from app.data.cleaner import Deduplicator, TextCleaner
from app.data.ingestion import PARQUET_SPLITS, MSMARCOIngestionManager
from app.indexing.sqlite_fts import SQLiteFTSIndex

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("parallel_corpus_builder")


def find_cached_parquets() -> Dict[str, Path]:
    """Scan local cache snapshots and project raw directory for parquet splits."""
    found: Dict[str, Path] = {}
    hf_cache_dir = Path(os.path.expanduser("~/.cache/huggingface/hub/datasets--ai4bharat--msmarco-xi/snapshots"))
    if hf_cache_dir.exists():
        for snap in hf_cache_dir.iterdir():
            for lang, split_info in PARQUET_SPLITS.items():
                if lang in found:
                    continue
                v_rel = split_info.get("val", "").replace("/", os.sep)
                cand = snap / v_rel
                if cand.exists() and cand.stat().st_size > 10000:
                    found[lang] = cand

    settings = get_settings()
    local_raw = Path(settings.DATA_DIR) / "raw" / "msmarco_xi"
    if local_raw.exists():
        for lang, split_info in PARQUET_SPLITS.items():
            if lang in found:
                continue
            v_rel = split_info.get("val", "").replace("/", os.sep)
            cand = local_raw / v_rel
            if cand.exists() and cand.stat().st_size > 10000:
                found[lang] = cand

    return found


def process_language_worker(
    lang: str,
    parquet_path_str: Optional[str],
    processed_dir_str: str,
    max_queries: Optional[int] = None,
) -> Dict[str, Any]:
    """Worker function to process a single language into JSONL chunks."""
    import pyarrow.parquet as pq

    processed_dir = Path(processed_dir_str)
    out_jsonl = processed_dir / f"{lang}_chunks.jsonl"
    t_start = time.perf_counter()

    dedup = Deduplicator()
    chunker = IndicChunker(language=lang)
    ingestion_mgr = MSMARCOIngestionManager()

    parquet_path = Path(parquet_path_str) if parquet_path_str else None

    raw_count = 0
    dup_count = 0
    low_q_count = 0
    chunk_count = 0
    total_tokens = 0
    total_quality = 0.0
    bytes_written = 0

    with open(out_jsonl, "w", encoding="utf-8") as out_fp:
        if parquet_path and parquet_path.exists():
            pq_file = pq.ParquetFile(str(parquet_path))
            q_cnt = 0
            for batch in pq_file.iter_batches(batch_size=1000):
                pylist = batch.to_pylist()
                for row in pylist:
                    query_id = row.get("query_id") or f"{lang}_{q_cnt}"
                    if lang == "en":
                        query_text = row.get("Eng_Query") or row.get("query", "")
                    else:
                        query_text = row.get("query") or row.get("Eng_Query", "")

                    passages_struct = row.get("passages") or {}
                    if isinstance(passages_struct, dict):
                        if lang == "en":
                            p_texts = passages_struct.get("English_passages") or []
                        else:
                            p_texts = passages_struct.get("Translated_passages") or []
                        is_sel_list = passages_struct.get("is_selected") or []
                    else:
                        p_texts = []
                        is_sel_list = []

                    if p_texts:
                        for p_idx, p_raw in enumerate(p_texts):
                            p_str = str(p_raw or "").strip()
                            if not p_str or len(p_str) < 15:
                                continue
                            raw_count += 1
                            clean_text = TextCleaner.clean_text(p_str)
                            if not clean_text or len(clean_text) < 20:
                                low_q_count += 1
                                continue
                            is_dup, _ = dedup.is_duplicate(clean_text, language=lang)
                            if is_dup:
                                dup_count += 1
                                continue
                            q_score = TextCleaner.compute_quality_score(clean_text, language=lang)
                            if q_score < 0.20:
                                low_q_count += 1
                                continue

                            is_sel = bool(is_sel_list[p_idx]) if p_idx < len(is_sel_list) else False
                            doc_id = f"msmarco_{lang}_{query_id}_p{p_idx}"
                            extra = {
                                "query_id": str(query_id),
                                "passage_id": str(p_idx),
                                "query": query_text,
                                "is_selected": is_sel,
                            }
                            chunks = chunker.chunk_text(
                                text=clean_text,
                                doc_id=doc_id,
                                title=query_text,
                                section=f"Passage {p_idx}",
                                source="ai4bharat/msmarco-xi",
                                language=lang,
                                extra_metadata=extra,
                            )
                            for ch in chunks:
                                chunk_count += 1
                                total_tokens += ch.token_count or 0
                                total_quality += ch.quality_score

                                c_dict = {
                                    "id": ch.id,
                                    "text": ch.text,
                                    "original_text": ch.original_text,
                                    "clean_text": ch.clean_text,
                                    "retrieval_text": ch.retrieval_text,
                                    "metadata": {
                                        "doc_id": ch.metadata.doc_id,
                                        "chunk_index": ch.metadata.chunk_index,
                                        "language": ch.metadata.language,
                                        "source": ch.metadata.source,
                                        "title": ch.metadata.title,
                                        "section": ch.metadata.section,
                                        "query_id": ch.metadata.query_id,
                                        "passage_id": ch.metadata.passage_id,
                                        "query": ch.metadata.query,
                                        "is_selected": ch.metadata.is_selected,
                                        "quality_score": ch.metadata.quality_score,
                                        "hash": ch.metadata.hash,
                                        "extra": ch.metadata.extra,
                                    },
                                    "token_count": ch.token_count,
                                    "quality_score": ch.quality_score,
                                }
                                line = json.dumps(c_dict, ensure_ascii=False) + "\n"
                                out_fp.write(line)
                                bytes_written += len(line.encode("utf-8"))

                    q_cnt += 1
                    if max_queries and q_cnt >= max_queries:
                        break
                if max_queries and q_cnt >= max_queries:
                    break
        else:
            # Bundled fallback for languages without full parquet
            samples = ingestion_mgr.get_bundled_sample_corpus(language=lang)
            for item in samples:
                raw_count += 1
                raw_text = item["text"]
                clean_text = TextCleaner.clean_text(raw_text)
                if not clean_text or len(clean_text) < 20:
                    low_q_count += 1
                    continue
                is_dup, _ = dedup.is_duplicate(clean_text, language=lang)
                if is_dup:
                    dup_count += 1
                    continue
                q_score = TextCleaner.compute_quality_score(clean_text, language=lang)
                if q_score < 0.20:
                    low_q_count += 1
                    continue

                doc_id = item["doc_id"]
                title = item.get("title")
                section = item.get("section")
                extra = {
                    "query_id": item.get("query_id", ""),
                    "passage_id": item.get("passage_id", ""),
                    "query": item.get("query", ""),
                    "is_selected": item.get("is_selected", False),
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
                    chunk_count += 1
                    total_tokens += ch.token_count or 0
                    total_quality += ch.quality_score

                    c_dict = {
                        "id": ch.id,
                        "text": ch.text,
                        "original_text": ch.original_text,
                        "clean_text": ch.clean_text,
                        "retrieval_text": ch.retrieval_text,
                        "metadata": {
                            "doc_id": ch.metadata.doc_id,
                            "chunk_index": ch.metadata.chunk_index,
                            "language": ch.metadata.language,
                            "source": ch.metadata.source,
                            "title": ch.metadata.title,
                            "section": ch.metadata.section,
                            "query_id": ch.metadata.query_id,
                            "passage_id": ch.metadata.passage_id,
                            "query": ch.metadata.query,
                            "is_selected": ch.metadata.is_selected,
                            "quality_score": ch.metadata.quality_score,
                            "hash": ch.metadata.hash,
                            "extra": ch.metadata.extra,
                        },
                        "token_count": ch.token_count,
                        "quality_score": ch.quality_score,
                    }
                    line = json.dumps(c_dict, ensure_ascii=False) + "\n"
                    out_fp.write(line)
                    bytes_written += len(line.encode("utf-8"))

    elapsed = time.perf_counter() - t_start
    avg_tok = (total_tokens / chunk_count) if chunk_count else 0
    avg_q = (total_quality / chunk_count) if chunk_count else 0.0

    return {
        "language": lang,
        "jsonl_path": str(out_jsonl.relative_to(PROJECT_ROOT)),
        "file_size_bytes": bytes_written,
        "file_size_mb": round(bytes_written / (1024 * 1024), 2),
        "file_size_gb": round(bytes_written / (1024 * 1024 * 1024), 4),
        "chunk_count": chunk_count,
        "raw_passages_seen": raw_count,
        "duplicates_removed": dup_count,
        "low_quality_rejected": low_q_count,
        "avg_tokens_per_chunk": round(avg_tok, 1),
        "avg_quality_score": round(avg_q, 4),
        "processing_seconds": round(elapsed, 2),
    }


def index_jsonl_to_fts(jsonl_path: Path, language: str, fts_index: SQLiteFTSIndex, batch_size: int = 10000) -> int:
    """Read a processed JSONL partition and insert into SQLite FTS5 table."""
    fts_index.clear_partition(language)
    inserted = 0
    batch = []

    if not jsonl_path.exists():
        return 0

    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            item = json.loads(line)
            meta = item.get("metadata", {})
            batch.append({
                "doc_id": item.get("id"),
                "title": meta.get("title", ""),
                "text": item.get("text", ""),
                "retrieval_text": item.get("retrieval_text", item.get("text", "")),
                "language": meta.get("language", language),
                "query": meta.get("query", ""),
                "is_selected": meta.get("is_selected", False),
                "quality_score": item.get("quality_score", 1.0),
            })
            if len(batch) >= batch_size:
                inserted += fts_index.insert_chunks_batch(batch, language=language)
                batch = []

    if batch:
        inserted += fts_index.insert_chunks_batch(batch, language=language)

    return inserted


def main(max_queries: Optional[int] = None, max_workers: int = 4):
    settings = get_settings()
    data_dir = Path(settings.DATA_DIR)
    processed_dir = data_dir / "processed"
    manifests_dir = data_dir / "manifests"
    reports_dir = data_dir / "reports"

    processed_dir.mkdir(parents=True, exist_ok=True)
    manifests_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    all_langs = [
        "as", "bn", "gu", "hi", "kn", "ml", "mr", "ne", "or", "pa", "sa", "ta", "te", "ur", "en"
    ]
    cached_parquets = find_cached_parquets()
    logger.info(f"Starting High-Speed Parallel Corpus Builder across {len(all_langs)} languages...")
    logger.info(f"Workers: {max_workers} | Max queries per lang: {max_queries or 'all'}")

    tasks = []
    for lang in all_langs:
        p_path = cached_parquets.get(lang)
        if not p_path and lang == "en":
            p_path = cached_parquets.get("hi") or next(iter(cached_parquets.values()), None)
        tasks.append((lang, str(p_path) if p_path else None))

    manifest_entries = []
    overall_start = time.perf_counter()

    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as executor:
        future_to_lang = {
            executor.submit(
                process_language_worker,
                lang=lang,
                parquet_path_str=p_str,
                processed_dir_str=str(processed_dir),
                max_queries=max_queries,
            ): lang
            for lang, p_str in tasks
        }

        for future in concurrent.futures.as_completed(future_to_lang):
            lang = future_to_lang[future]
            try:
                res = future.result()
                manifest_entries.append(res)
                logger.info(
                    f"✓ Language '{lang.upper()}' finished: {res['chunk_count']:,} chunks | "
                    f"{res['file_size_mb']} MB | Avg Quality: {res['avg_quality_score']} in {res['processing_seconds']}s"
                )
            except Exception as e:
                logger.error(f"✗ Language '{lang}' failed: {e}")

    # Sort manifest entries in language order
    manifest_entries.sort(key=lambda x: all_langs.index(x["language"]) if x["language"] in all_langs else 99)

    # Bulk index all generated JSONL partitions into SQLite FTS5
    logger.info("\nIndexing generated partitions into SQLite FTS5 database...")
    fts_index = SQLiteFTSIndex()
    for entry in manifest_entries:
        lang = entry["language"]
        j_path = processed_dir / f"{lang}_chunks.jsonl"
        t0 = time.perf_counter()
        fts_rows = index_jsonl_to_fts(j_path, language=lang, fts_index=fts_index)
        entry["fts_indexed_rows"] = fts_rows
        logger.info(f"  Indexed {fts_rows:,} rows into 'fts_{lang}' in {time.perf_counter() - t0:.2f}s.")

    total_chunks = sum(e["chunk_count"] for e in manifest_entries)
    total_bytes = sum(e["file_size_bytes"] for e in manifest_entries)
    total_time = time.perf_counter() - overall_start

    # Generate Manifests and Reports
    corpus_manifest = {
        "dataset_name": "ai4bharat/MSMARCO-XI",
        "timestamp": time.time(),
        "total_languages": len(manifest_entries),
        "total_chunks": total_chunks,
        "total_size_bytes": total_bytes,
        "total_size_mb": round(total_bytes / (1024 * 1024), 2),
        "total_size_gb": round(total_bytes / (1024 * 1024 * 1024), 4),
        "total_elapsed_seconds": round(total_time, 2),
        "languages": manifest_entries,
    }

    manifest_path = manifests_dir / "corpus_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(corpus_manifest, f, indent=2, ensure_ascii=False)

    inventory_path = manifests_dir / "msmarco_xi_inventory.json"
    with open(inventory_path, "w", encoding="utf-8") as f:
        json.dump({
            "dataset_name": "ai4bharat/MSMARCO-XI",
            "splits": PARQUET_SPLITS,
            "cached_parquets": {k: str(v) for k, v in cached_parquets.items()},
            "indexed_manifest": corpus_manifest,
        }, f, indent=2, ensure_ascii=False)

    quality_report = {
        "timestamp": time.time(),
        "total_languages": len(manifest_entries),
        "total_chunks": total_chunks,
        "total_bytes": total_bytes,
        "total_gb": round(total_bytes / (1024**3), 4),
        "overall_avg_quality": round(
            sum(e["avg_quality_score"] * e["chunk_count"] for e in manifest_entries)
            / max(1, total_chunks),
            4,
        ),
        "language_metrics": {
            e["language"]: {
                "chunks": e["chunk_count"],
                "size_mb": e["file_size_mb"],
                "duplicates_removed": e["duplicates_removed"],
                "low_quality_rejected": e["low_quality_rejected"],
                "avg_tokens": e["avg_tokens_per_chunk"],
                "avg_quality": e["avg_quality_score"],
            }
            for e in manifest_entries
        },
    }
    with open(reports_dir / "corpus_quality_report.json", "w", encoding="utf-8") as f:
        json.dump(quality_report, f, indent=2, ensure_ascii=False)

    schema_report = {
        "dataset": "ai4bharat/MSMARCO-XI",
        "schema_version": "2.0.0",
        "chunk_schema": {
            "id": "String (unique deterministic doc_id + chunk index)",
            "text": "String (cleaned passage text)",
            "original_text": "String (raw unedited passage text)",
            "clean_text": "String (normalized and cleaned text)",
            "retrieval_text": "String (Title + Section + Clean text for rich semantic retrieval)",
            "quality_score": "Float (0.0 to 1.0 heuristic score)",
            "token_count": "Integer (estimated token count)",
            "metadata": {
                "doc_id": "String",
                "chunk_index": "Integer",
                "language": "ISO 639-1 code (as, bn, gu, hi, kn, ml, mr, ne, or, pa, sa, ta, te, ur, en)",
                "source": "ai4bharat/msmarco-xi",
                "title": "String (query header)",
                "section": "String (section/passage index)",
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
        f"Total Chunks: {total_chunks:,}\n"
        f"Total Size: {corpus_manifest['total_size_mb']} MB ({corpus_manifest['total_size_gb']} GB)\n"
        f"Manifest written to: {manifest_path}\n"
        f"Quality report: {reports_dir / 'corpus_quality_report.json'}\n"
        f"Total Elapsed Time: {total_time:.1f}s\n"
        f"======================================================"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="EchoBase Parallel ~10 GB Corpus Generator")
    parser.add_argument("--max-queries", type=int, default=None, help="Max queries per language (default: all)")
    parser.add_argument("--workers", type=int, default=4, help="Concurrent workers")
    args = parser.parse_args()

    main(max_queries=args.max_queries, max_workers=args.workers)
