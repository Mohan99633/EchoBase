"""EchoBase Current Data Pipeline Audit Script."""

import json
import os
import sqlite3
from pathlib import Path
from typing import Any, Dict

def run_audit() -> Dict[str, Any]:
    base_dir = Path("d:/EchoBase")
    data_dir = base_dir / "data"
    raw_dir = data_dir / "raw"
    proc_dir = data_dir / "processed"
    indices_dir = data_dir / "indices"
    reports_dir = data_dir / "reports"
    manifests_dir = data_dir / "manifests"
    eval_dir = data_dir / "evaluation"

    for d in [reports_dir, manifests_dir, eval_dir]:
        d.mkdir(parents=True, exist_ok=True)

    # 1. Raw files audit
    raw_files = list(raw_dir.glob("**/*")) if raw_dir.exists() else []
    raw_files_only = [f for f in raw_files if f.is_file()]
    raw_size_bytes = sum(f.stat().st_size for f in raw_files_only)

    # 2. Processed chunks audit
    proc_files = list(proc_dir.glob("*_chunks.jsonl")) if proc_dir.exists() else []
    proc_stats = {}
    total_proc_chunks = 0
    total_proc_bytes = 0
    duplicate_chunks = 0
    invalid_records = 0
    seen_ids = set()

    for pf in proc_files:
        lang = pf.name.replace("_chunks.jsonl", "")
        count = 0
        sz = pf.stat().st_size
        total_proc_bytes += sz
        with open(pf, "r", encoding="utf-8") as fh:
            for line_num, line in enumerate(fh, 1):
                if not line.strip():
                    continue
                count += 1
                total_proc_chunks += 1
                try:
                    data = json.loads(line)
                    cid = data.get("id")
                    if not cid or not data.get("text"):
                        invalid_records += 1
                    if cid in seen_ids:
                        duplicate_chunks += 1
                    else:
                        seen_ids.add(cid)
                except Exception:
                    invalid_records += 1
        proc_stats[lang] = {
            "chunks": count,
            "size_kb": round(sz / 1024, 2),
            "file": pf.name
        }

    # 3. SQLite FTS5 audit
    fts_db_path = indices_dir / "msmarco_fts.db"
    fts_stats = {}
    fts_total_records = 0
    fts_size_bytes = fts_db_path.stat().st_size if fts_db_path.exists() else 0

    if fts_db_path.exists():
        conn = sqlite3.connect(fts_db_path)
        cur = conn.cursor()
        
        # Check language_partitions table
        try:
            cur.execute("SELECT language, chunk_count, last_updated FROM language_partitions")
            for lang, cnt, updated in cur.fetchall():
                fts_stats[lang] = {
                    "partition_table": f"fts_{lang}",
                    "registered_count": cnt,
                    "last_updated": updated
                }
        except Exception as e:
            print(f"Error querying language_partitions: {e}")

        # Check actual row counts in virtual tables
        cur.execute("SELECT name FROM sqlite_master WHERE type='table' AND name LIKE 'fts_%' AND name NOT LIKE '%_content' AND name NOT LIKE '%_data' AND name NOT LIKE '%_idx' AND name NOT LIKE '%_config' AND name NOT LIKE '%_docsize'")
        for (tbl_name,) in cur.fetchall():
            lang_code = tbl_name.replace("fts_", "")
            cur.execute(f"SELECT count(*) FROM {tbl_name}")
            actual_count = cur.fetchone()[0]
            fts_total_records += actual_count
            if lang_code not in fts_stats:
                fts_stats[lang_code] = {}
            fts_stats[lang_code]["actual_count"] = actual_count

        conn.close()

    audit_result = {
        "raw_file_count": len(raw_files_only),
        "raw_size_mb": round(raw_size_bytes / (1024 * 1024), 2),
        "processed_file_count": len(proc_files),
        "processed_chunks": total_proc_chunks,
        "processed_size_mb": round(total_proc_bytes / (1024 * 1024), 2),
        "fts_total_records": fts_total_records,
        "fts_db_size_mb": round(fts_size_bytes / (1024 * 1024), 2),
        "duplicate_chunks": duplicate_chunks,
        "invalid_records": invalid_records,
        "processed_per_language": proc_stats,
        "fts_per_language": fts_stats,
        "current_retrieval_configuration": {
            "embedding_model": "BAAI/bge-micro-v2 (or Indic-compatible)",
            "reranker_model": "cross-encoder/ms-marco-TinyBERT-L-2-v2",
            "fts_engine": "SQLite FTS5 (unicode61)",
            "vector_store": "QdrantVectorStore (echobase_indic_chunks)",
            "hybrid_fusion": "Reciprocal Rank Fusion (RRF k=60)"
        }
    }

    # Save to data/reports/dataset_audit.json
    audit_file = reports_dir / "dataset_audit.json"
    with open(audit_file, "w", encoding="utf-8") as fh:
        json.dump(audit_result, fh, indent=2, ensure_ascii=False)

    print(f"Audit completed. Written to {audit_file}")
    return audit_result

if __name__ == "__main__":
    res = run_audit()
    print(json.dumps(res, indent=2))
