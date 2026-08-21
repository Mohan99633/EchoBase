"""EchoBase CLOUD Corpus Optimization & Quality Engineering Pipeline.

Analyzes the full 15-language LOCAL_FULL corpus (~1.41M chunks) in data/processed/,
applies multi-stage deduplication, noise filtering, script validation, and language balancing,
and produces a compact, high-signal, retrieval-optimized CLOUD corpus in data/cloud/.
"""

import json
import hashlib
import os
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

# Script unicode ranges per language
UNICODE_SCRIPT_RANGES = {
    "hi": (0x0900, 0x097F),  # Devanagari
    "mr": (0x0900, 0x097F),  # Devanagari
    "ne": (0x0900, 0x097F),  # Devanagari
    "sa": (0x0900, 0x097F),  # Devanagari
    "bn": (0x0980, 0x09FF),  # Bengali
    "as": (0x0980, 0x09FF),  # Assamese (Bengali script)
    "pa": (0x0A00, 0x0A7F),  # Gurmukhi
    "gu": (0x0A80, 0x0AFF),  # Gujarati
    "or": (0x0B00, 0x0B7F),  # Odia
    "ta": (0x0B80, 0x0BFF),  # Tamil
    "te": (0x0C00, 0x0C7F),  # Telugu
    "kn": (0x0C80, 0x0CFF),  # Kannada
    "ml": (0x0D00, 0x0D7F),  # Malayalam
    "ur": (0x0600, 0x06FF),  # Arabic / Perso-Arabic
    "en": (0x0020, 0x007F),  # Latin
}


def normalize_text_for_dedup(text: str) -> str:
    """Normalize whitespace and punctuation for exact and near duplicate detection."""
    text = re.sub(r"\s+", " ", text).strip().lower()
    # Normalize repetitive punctuations
    text = re.sub(r"[\.!\?,;:\-_+=~`\"'(){}\[\]]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def compute_char_shingles(text: str, k: int = 4) -> Set[str]:
    """Compute character k-shingles for near-duplicate Jaccard estimation."""
    norm = normalize_text_for_dedup(text)
    if len(norm) < k:
        return {norm}
    return {norm[i : i + k] for i in range(len(norm) - k + 1)}


def jaccard_similarity(set_a: Set[str], set_b: Set[str]) -> float:
    """Compute Jaccard similarity between two shingle sets."""
    if not set_a or not set_b:
        return 0.0
    intersection = len(set_a & set_b)
    union = len(set_a | set_b)
    return intersection / union if union > 0 else 0.0


def validate_chunk_quality(
    chunk: Dict[str, Any], lang: str
) -> Tuple[bool, str, float]:
    """Evaluate chunk text quality. Returns (is_valid, rejection_reason, quality_score)."""
    text = chunk.get("text", "") or chunk.get("clean_text", "")
    if not text or not isinstance(text, str):
        return False, "empty_text", 0.0

    text_stripped = text.strip()
    if len(text_stripped) < 15:
        # Check if it's a valid short factual statement with entity
        words = text_stripped.split()
        if len(words) < 3:
            return False, "too_short_fragment", 0.1

    # Check symbol / punctuation noise ratio
    symbols = len(re.findall(r"[^\w\s\u0900-\u0D7F\u0600-\u06FF]", text_stripped))
    if len(text_stripped) > 0 and (symbols / len(text_stripped)) > 0.45:
        return False, "excessive_symbol_noise", 0.2

    # Check repetitive character spam (e.g. 'aaaaa', '------', '......')
    if re.search(r"(.)\1{7,}", text_stripped):
        return False, "repetitive_character_spam", 0.2

    # Validate language script presence
    if lang in UNICODE_SCRIPT_RANGES and lang != "en":
        start_u, end_u = UNICODE_SCRIPT_RANGES[lang]
        script_chars = sum(1 for c in text_stripped if start_u <= ord(c) <= end_u)
        latin_chars = sum(1 for c in text_stripped if 0x0041 <= ord(c) <= 0x007A)
        
        # If the non-English chunk has practically no native script characters and is mostly garbled
        if len(text_stripped) > 30 and script_chars == 0 and latin_chars < 10:
            return False, "script_mismatch_corrupted", 0.2

    # Calculate quality score (0.5 to 1.0)
    score = 0.70
    if len(text_stripped) >= 50:
        score += 0.15
    if chunk.get("is_selected") or (chunk.get("metadata") and chunk.get("metadata").get("is_selected")):
        score += 0.15
    if chunk.get("title") or (chunk.get("metadata") and chunk.get("metadata").get("title")):
        score += 0.05

    return True, "valid", min(1.0, score)


def process_language_corpus(
    file_path: Path,
    lang: str,
    target_max_chunks: int = 25000,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Process a single language JSONL file, apply multi-tier filtering and return optimized chunks + statistics."""
    stats = {
        "language": lang,
        "raw_file": file_path.name,
        "raw_bytes": file_path.stat().st_size,
        "raw_chunks": 0,
        "char_lengths": [],
        "invalid_removed": 0,
        "invalid_reasons": defaultdict(int),
        "exact_duplicates_removed": 0,
        "near_duplicates_removed": 0,
        "final_chunks": 0,
        "final_bytes": 0,
    }

    seen_exact_hashes: Set[str] = set()
    recent_shingle_window: List[Tuple[Set[str], str]] = []  # (shingles, doc_id) window
    valid_candidates: List[Dict[str, Any]] = []

    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            line_str = line.strip()
            if not line_str:
                continue

            stats["raw_chunks"] += 1
            try:
                chunk = json.loads(line_str)
            except Exception:
                stats["invalid_removed"] += 1
                stats["invalid_reasons"]["json_decode_error"] += 1
                continue

            text = chunk.get("text") or chunk.get("clean_text") or ""
            stats["char_lengths"].append(len(text))

            # Quality validation
            is_valid, reason, q_score = validate_chunk_quality(chunk, lang)
            if not is_valid:
                stats["invalid_removed"] += 1
                stats["invalid_reasons"][reason] += 1
                continue

            # Exact deduplication
            norm_text = normalize_text_for_dedup(text)
            text_hash = hashlib.sha256(norm_text.encode("utf-8")).hexdigest()
            if text_hash in seen_exact_hashes:
                stats["exact_duplicates_removed"] += 1
                continue
            seen_exact_hashes.add(text_hash)

            # Near duplicate detection using sliding shingle window
            shingles = compute_char_shingles(text)
            is_near_dup = False
            for prev_shingles, prev_id in recent_shingle_window[-150:]:
                if jaccard_similarity(shingles, prev_shingles) >= 0.88:
                    is_near_dup = True
                    break

            if is_near_dup:
                stats["near_duplicates_removed"] += 1
                continue

            # Add to shingle window
            doc_id = chunk.get("id") or str(len(valid_candidates))
            recent_shingle_window.append((shingles, doc_id))
            if len(recent_shingle_window) > 500:
                recent_shingle_window.pop(0)

            # Set quality score & metadata
            chunk["quality_score"] = q_score
            chunk["language"] = lang
            valid_candidates.append(chunk)

    # Sort candidates by quality score and relevance, keeping top curated set
    valid_candidates.sort(
        key=lambda c: (
            c.get("quality_score", 0.5),
            1 if (c.get("is_selected") or (c.get("metadata") and c.get("metadata", {}).get("is_selected"))) else 0,
            len(c.get("text", "")),
        ),
        reverse=True,
    )

    # Sample top balanced high-quality chunks up to target
    final_selected = valid_candidates[:target_max_chunks]
    stats["final_chunks"] = len(final_selected)

    # Compute length stats
    lengths = stats["char_lengths"]
    stats["length_stats"] = {
        "mean_chars": float(np.mean(lengths)) if lengths else 0.0,
        "median_chars": float(np.median(lengths)) if lengths else 0.0,
        "min_chars": int(np.min(lengths)) if lengths else 0,
        "max_chars": int(np.max(lengths)) if lengths else 0,
    }
    del stats["char_lengths"]  # Free memory

    return final_selected, stats


def run_cloud_corpus_optimization():
    """Main optimization runner producing data/cloud/ corpus and audit reports."""
    base_dir = Path(__file__).resolve().parent.parent
    raw_dir = base_dir / "data" / "processed"
    cloud_dir = base_dir / "data" / "cloud"
    chunks_out_dir = cloud_dir / "chunks"
    manifests_out_dir = cloud_dir / "manifests"
    reports_out_dir = cloud_dir / "reports"

    for d in [chunks_out_dir, manifests_out_dir, reports_out_dir]:
        d.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("EchoBase CLOUD Corpus Optimization & Quality Engineering")
    print("=" * 70)

    all_languages = [
        "as", "bn", "en", "gu", "hi", "kn", "ml", "mr", "ne", "or", "pa", "sa", "ta", "te", "ur"
    ]

    total_raw_chunks = 0
    total_raw_bytes = 0
    total_final_chunks = 0
    total_final_bytes = 0
    total_exact_dups = 0
    total_near_dups = 0
    total_invalid = 0

    language_reports = {}
    before_after_table = []

    t0 = time.time()

    for lang in all_languages:
        file_path = raw_dir / f"{lang}_chunks.jsonl"
        if not file_path.exists():
            print(f"[-] Warning: {file_path.name} not found in data/processed/. Skipping.")
            continue

        print(f"[*] Processing {lang.upper()} ({file_path.name})...")
        # For English/Hindi we allow up to 25k top chunks, other languages keep all verified valid chunks up to 20k
        target_cap = 25000 if lang in ["en", "hi", "te", "ta", "bn"] else 18000
        optimized_chunks, stats = process_language_corpus(file_path, lang, target_max_chunks=target_cap)

        # Write optimized chunks to data/cloud/chunks/
        out_file = chunks_out_dir / f"{lang}_chunks.jsonl"
        written_bytes = 0
        with open(out_file, "w", encoding="utf-8") as out_f:
            for c in optimized_chunks:
                line_str = json.dumps(c, ensure_ascii=False) + "\n"
                out_f.write(line_str)
                written_bytes += len(line_str.encode("utf-8"))

        stats["final_bytes"] = written_bytes
        language_reports[lang] = stats

        total_raw_chunks += stats["raw_chunks"]
        total_raw_bytes += stats["raw_bytes"]
        total_final_chunks += stats["final_chunks"]
        total_final_bytes += written_bytes
        total_exact_dups += stats["exact_duplicates_removed"]
        total_near_dups += stats["near_duplicates_removed"]
        total_invalid += stats["invalid_removed"]

        reduction_pct = (
            ((stats["raw_chunks"] - stats["final_chunks"]) / stats["raw_chunks"]) * 100.0
            if stats["raw_chunks"] > 0
            else 0.0
        )

        before_after_table.append({
            "language": lang,
            "raw_chunks": stats["raw_chunks"],
            "removed_total": stats["raw_chunks"] - stats["final_chunks"],
            "exact_dups": stats["exact_duplicates_removed"],
            "near_dups": stats["near_duplicates_removed"],
            "invalid": stats["invalid_removed"],
            "final_chunks": stats["final_chunks"],
            "reduction_pct": round(reduction_pct, 2),
            "raw_mb": round(stats["raw_bytes"] / (1024 * 1024), 2),
            "final_mb": round(written_bytes / (1024 * 1024), 2),
        })

        print(
            f"    -> Raw: {stats['raw_chunks']:,} ({stats['raw_bytes'] / 1e6:.1f} MB) | "
            f"Final: {stats['final_chunks']:,} ({written_bytes / 1e6:.1f} MB) | "
            f"Reduction: {reduction_pct:.1f}%"
        )

    duration = time.time() - t0

    # -------------------------------------------------------------
    # Qdrant Free Tier Sizing Calculations
    # -------------------------------------------------------------
    # 384 floats = 1,536 bytes per dense vector
    # HNSW Index graph overhead = ~1.2 KB per vector (M=16, efConstruct=100)
    # Payload storage (average 200 bytes text snippet + metadata) = ~350 bytes per record
    # Total RAM footprint per 100k vectors ~= 150 MB - 190 MB
    dim = 384
    raw_vector_bytes = total_final_chunks * dim * 4
    hnsw_index_bytes = total_final_chunks * 1200
    payload_bytes = total_final_bytes
    total_qdrant_disk_bytes = raw_vector_bytes + hnsw_index_bytes + payload_bytes
    estimated_ram_mb = (raw_vector_bytes + hnsw_index_bytes) / (1024 * 1024)

    qdrant_estimate = {
        "total_vectors": total_final_chunks,
        "vector_dimension": dim,
        "raw_vectors_mb": round(raw_vector_bytes / (1024 * 1024), 2),
        "hnsw_index_mb": round(hnsw_index_bytes / (1024 * 1024), 2),
        "payload_mb": round(payload_bytes / (1024 * 1024), 2),
        "total_qdrant_storage_mb": round(total_qdrant_disk_bytes / (1024 * 1024), 2),
        "estimated_qdrant_ram_mb": round(estimated_ram_mb, 2),
        "qdrant_cloud_free_tier_limit_mb": 1000.0,
        "fits_in_free_tier": total_qdrant_disk_bytes / (1024 * 1024) <= 1000.0,
    }

    # -------------------------------------------------------------
    # Generate Manifests & Audit Reports
    # -------------------------------------------------------------
    manifest = {
        "name": "EchoBase CLOUD Multilingual Curated Corpus",
        "version": "1.0.0",
        "created_at": time.time(),
        "languages": all_languages,
        "total_languages": len(all_languages),
        "total_chunks": total_final_chunks,
        "total_bytes": total_final_bytes,
        "total_mb": round(total_final_bytes / (1024 * 1024), 2),
        "embedding_dimension": 384,
        "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
        "qdrant_estimation": qdrant_estimate,
    }

    before_after_report = {
        "summary": {
            "total_raw_chunks": total_raw_chunks,
            "total_raw_mb": round(total_raw_bytes / (1024 * 1024), 2),
            "total_final_chunks": total_final_chunks,
            "total_final_mb": round(total_final_bytes / (1024 * 1024), 2),
            "total_exact_duplicates_removed": total_exact_dups,
            "total_near_duplicates_removed": total_near_dups,
            "total_invalid_removed": total_invalid,
            "overall_reduction_pct": round(((total_raw_chunks - total_final_chunks) / total_raw_chunks) * 100.0, 2),
            "processing_time_seconds": round(duration, 2),
        },
        "per_language_breakdown": before_after_table,
    }

    with open(manifests_out_dir / "corpus_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    with open(manifests_out_dir / "language_stats.json", "w", encoding="utf-8") as f:
        json.dump(language_reports, f, indent=2, ensure_ascii=False)

    with open(reports_out_dir / "before_after.json", "w", encoding="utf-8") as f:
        json.dump(before_after_report, f, indent=2, ensure_ascii=False)

    with open(reports_out_dir / "quality_report.json", "w", encoding="utf-8") as f:
        json.dump({
            "qdrant_estimate": qdrant_estimate,
            "languages_covered": len(all_languages),
            "noise_filter_criteria": [
                "Empty text & whitespace removal",
                "Excessive symbol / punctuation noise (> 45%)",
                "Repetitive character spam (8+ repetitions)",
                "Unicode script boundary validation per Indic script",
                "Exact normalized SHA-256 deduplication",
                "Near-duplicate 4-gram character shingle Jaccard overlap (>= 0.88)",
                "Quality scoring and relevance preservation",
            ]
        }, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 70)
    print(f"[+] Optimization Complete in {duration:.2f}s!")
    print(f"    Raw Corpus:   {total_raw_chunks:,} chunks ({total_raw_bytes / 1e6:.2f} MB)")
    print(f"    CLOUD Corpus: {total_final_chunks:,} chunks ({total_final_bytes / 1e6:.2f} MB)")
    print(f"    Exact Duplicates Removed: {total_exact_dups:,}")
    print(f"    Near Duplicates Removed:  {total_near_dups:,}")
    print(f"    Invalid / Noisy Removed:  {total_invalid:,}")
    print(f"    Overall Reduction:        {before_after_report['summary']['overall_reduction_pct']}%")
    print(f"    Qdrant Est. Storage:      {qdrant_estimate['total_qdrant_storage_mb']} MB (Fits Free Tier: {qdrant_estimate['fits_in_free_tier']})")
    print("=" * 70)


if __name__ == "__main__":
    run_cloud_corpus_optimization()
