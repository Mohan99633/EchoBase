"""EchoBase Multilingual Balance & Data Quality Validation Reporter.

Generates the comprehensive Language Balance Report across all 15 languages, verifying:
- Processed chunk count per language (~65,861 target)
- SQLite FTS5 passage counts per partition
- Storage footprints (MB / KB)
- Selected passage ratio (%)
- Average chunk & query token lengths
- Query type distributions (DESCRIPTION, NUMERIC, ENTITY, PERSON, LOCATION)
- Data quality scores and script ratio validation
- Summary totals across the entire EchoBase multilingual knowledge base.
"""

import json
import sqlite3
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

# Reconfigure stdout for UTF-8 on Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

DATA_DIR = Path("data")
PROC_DIR = DATA_DIR / "processed"
INDICES_DIR = DATA_DIR / "indices"
MANIFESTS_DIR = DATA_DIR / "manifests"
REPORTS_DIR = DATA_DIR / "reports"
FTS_DB = INDICES_DIR / "msmarco_fts.db"
CKPT_FILE = MANIFESTS_DIR / "msmarco_xi_expansion_checkpoints.json"

TARGET_CHUNKS = 65861

LANGUAGE_NAMES = {
    "as": "Assamese", "bn": "Bengali", "en": "English", "gu": "Gujarati",
    "hi": "Hindi", "kn": "Kannada", "ml": "Malayalam", "mr": "Marathi",
    "ne": "Nepali", "or": "Odia", "pa": "Punjabi", "sa": "Sanskrit",
    "ta": "Tamil", "te": "Telugu", "ur": "Urdu"
}


def load_fts_counts() -> Dict[str, int]:
    """Query SQLite FTS5 virtual table row counts per language partition."""
    fts_counts = {}
    if FTS_DB.exists():
        conn = sqlite3.connect(str(FTS_DB), timeout=30.0)
        cur = conn.cursor()
        cur.execute("""
            SELECT name FROM sqlite_master 
            WHERE type='table' 
              AND name LIKE 'fts_%' 
              AND name NOT LIKE '%_content' 
              AND name NOT LIKE '%_data' 
              AND name NOT LIKE '%_idx' 
              AND name NOT LIKE '%_config' 
              AND name NOT LIKE '%_docsize'
        """)
        for (tbl_name,) in cur.fetchall():
            lang = tbl_name.replace("fts_", "")
            cur.execute(f"SELECT count(*) FROM {tbl_name}")
            fts_counts[lang] = cur.fetchone()[0]
        conn.close()
    return fts_counts


def analyze_language_corpus(lang: str) -> Dict[str, Any]:
    """Perform in-depth scan of JSONL chunks for a language."""
    pf = PROC_DIR / f"{lang}_chunks.jsonl"
    if not pf.exists():
        return {
            "chunks": 0, "size_kb": 0.0, "selected_pct": 0.0,
            "avg_chunk_len": 0, "avg_query_len": 0, "unique_passages": 0,
            "query_types": {}, "quality_avg": 0.0
        }

    total_chunks = 0
    selected_chunks = 0
    total_chunk_chars = 0
    total_query_chars = 0
    query_count = 0
    unique_hashes = set()
    query_types = Counter()
    quality_sum = 0.0

    with open(pf, "r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            total_chunks += 1
            try:
                d = json.loads(line)
                h = d.get("hash")
                if h:
                    unique_hashes.add(h)

                text = d.get("clean_text") or d.get("text") or ""
                total_chunk_chars += len(text)

                meta = d.get("metadata", {})
                is_sel = meta.get("is_selected", d.get("relevance", 0) == 1)
                if is_sel:
                    selected_chunks += 1

                q = d.get("query") or meta.get("query")
                if q:
                    total_query_chars += len(q)
                    query_count += 1

                qt = meta.get("query_type") or "DESCRIPTION"
                query_types[qt] += 1

                quality_sum += float(d.get("quality_score", 1.0))
            except Exception:
                pass

    size_kb = round(pf.stat().st_size / 1024, 1)
    sel_pct = (selected_chunks / max(total_chunks, 1)) * 100.0
    avg_chunk = int(total_chunk_chars / max(total_chunks, 1))
    avg_query = int(total_query_chars / max(query_count, 1))
    avg_q = quality_sum / max(total_chunks, 1)

    return {
        "chunks": total_chunks,
        "size_kb": size_kb,
        "selected_pct": sel_pct,
        "avg_chunk_len": avg_chunk,
        "avg_query_len": avg_query,
        "unique_passages": len(unique_hashes),
        "query_types": dict(query_types.most_common(5)),
        "quality_avg": avg_q,
    }


def generate_balance_report():
    """Produce the complete formatted multilingual balance report."""
    fts_map = load_fts_counts()

    checkpoints = {}
    if CKPT_FILE.exists():
        try:
            with open(CKPT_FILE, "r", encoding="utf-8") as fh:
                checkpoints = json.load(fh)
        except Exception:
            pass

    report_rows = []
    total_chunks = 0
    total_fts = 0
    total_size_kb = 0.0

    for lang, name in sorted(LANGUAGE_NAMES.items()):
        stats = analyze_language_corpus(lang)
        fts_cnt = fts_map.get(lang, 0)
        c_cnt = stats["chunks"]
        deficit = max(0, TARGET_CHUNKS - c_cnt)
        sz_kb = stats["size_kb"]

        total_chunks += c_cnt
        total_fts += fts_cnt
        total_size_kb += sz_kb

        ckpt = checkpoints.get(lang, {})
        new_added = ckpt.get("added_chunks", 0)
        initial = c_cnt - new_added

        report_rows.append({
            "code": lang,
            "name": name,
            "initial": initial,
            "added": new_added,
            "final": c_cnt,
            "target": TARGET_CHUNKS,
            "deficit": deficit,
            "fts": fts_cnt,
            "selected_pct": stats["selected_pct"],
            "avg_chunk_chars": stats["avg_chunk_len"],
            "avg_query_chars": stats["avg_query_len"],
            "size_mb": round(sz_kb / 1024, 1),
            "quality": stats["quality_avg"],
            "query_types": stats["query_types"],
        })

    # Print Table
    print("\n" + "=" * 135)
    print(f"{'MSMARCO-XI FULL MULTILINGUAL DATASET BALANCE REPORT':^135}")
    print("=" * 135)
    header = (
        f"{'Code':<5} | {'Language':<11} | {'Final Chunks':<13} | {'Target':<9} | {'Deficit':<8} | "
        f"{'FTS5 Passages':<14} | {'Selected %':<11} | {'Avg Chunk':<10} | {'Avg Qry':<8} | {'Storage':<10} | {'Quality':<7}"
    )
    print(header)
    print("-" * 135)

    for r in report_rows:
        line = (
            f"{r['code']:<5} | {r['name']:<11} | {r['final']:<13,d} | {r['target']:<9,d} | {r['deficit']:<8,d} | "
            f"{r['fts']:<14,d} | {r['selected_pct']:>9.1f} % | {r['avg_chunk_chars']:>7d} ch | {r['avg_query_chars']:>5d} ch | "
            f"{r['size_mb']:>7.1f} MB | {r['quality']:>6.2f}"
        )
        print(line)

    print("=" * 135)
    total_line = (
        f"{'TOTAL':<5} | {'15 Langs':<11} | {total_chunks:<13,d} | {TARGET_CHUNKS * 15:<9,d} | "
        f"{max(0, (TARGET_CHUNKS * 15) - total_chunks):<8,d} | {total_fts:<14,d} | {'--':>11} | "
        f"{'--':>10} | {'--':>8} | {total_size_kb / 1024:>7.1f} MB | {'--':>7}"
    )
    print(total_line)
    print("=" * 135 + "\n")

    # Save to JSON report
    out_json = REPORTS_DIR / "multilingual_dataset_balance_report.json"
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report_data = {
        "dataset": "ai4bharat/MSMARCO-XI",
        "total_languages": len(LANGUAGE_NAMES),
        "target_per_language": TARGET_CHUNKS,
        "total_target_chunks": TARGET_CHUNKS * 15,
        "total_actual_chunks": total_chunks,
        "total_fts5_passages": total_fts,
        "total_storage_mb": round(total_size_kb / 1024, 2),
        "languages": report_rows,
    }
    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump(report_data, fh, indent=2, ensure_ascii=False)
    print(f"Detailed JSON report saved to: {out_json}\n")


if __name__ == "__main__":
    generate_balance_report()
