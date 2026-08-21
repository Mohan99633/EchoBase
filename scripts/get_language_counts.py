"""Print exact counts of chunks and FTS passages for every language in EchoBase."""

import json
import sqlite3
from pathlib import Path

proc_dir = Path("data/processed")
fts_db = Path("data/indices/msmarco_fts.db")

jsonl_counts = {}
jsonl_sizes = {}
for pf in sorted(proc_dir.glob("*_chunks.jsonl")):
    lang = pf.name.replace("_chunks.jsonl", "")
    count = sum(1 for line in open(pf, "r", encoding="utf-8") if line.strip())
    jsonl_counts[lang] = count
    jsonl_sizes[lang] = round(pf.stat().st_size / 1024, 1)

fts_counts = {}
if fts_db.exists():
    conn = sqlite3.connect(fts_db)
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
    tables = cur.fetchall()
    for (t,) in sorted(tables):
        lang = t.replace("fts_", "")
        cur.execute(f"SELECT count(*) FROM {t}")
        fts_counts[lang] = cur.fetchone()[0]
    conn.close()

all_langs = sorted(set(list(jsonl_counts.keys()) + list(fts_counts.keys())))

total_jsonl = sum(jsonl_counts.values())
total_fts = sum(fts_counts.values())
total_size_mb = sum(jsonl_sizes.values()) / 1024.0

lang_names = {
    "as": "Assamese", "bn": "Bengali", "en": "English", "gu": "Gujarati",
    "hi": "Hindi", "kn": "Kannada", "ml": "Malayalam", "mr": "Marathi",
    "ne": "Nepali", "or": "Odia", "pa": "Punjabi", "sa": "Sanskrit",
    "ta": "Tamil", "te": "Telugu", "ur": "Urdu"
}

print(f"{'Code':<6} | {'Language':<12} | {'Processed Chunks (.jsonl)':<26} | {'SQLite FTS5 Passages':<22} | {'Storage (KB)':<14} | {'% of Total':<10}")
print("-" * 105)

for l in all_langs:
    name = lang_names.get(l, l.upper())
    jc = jsonl_counts.get(l, 0)
    fc = fts_counts.get(l, 0)
    sz = jsonl_sizes.get(l, 0.0)
    pct = (jc / max(total_jsonl, 1)) * 100.0
    print(f"{l:<6} | {name:<12} | {jc:<26,d} | {fc:<22,d} | {sz:<14,.1f} | {pct:>8.2f} %")

print("=" * 105)
print(f"{'TOTAL':<6} | {'15 Languages':<12} | {total_jsonl:<26,d} | {total_fts:<22,d} | {total_size_mb * 1024:<14,.1f} | {'100.00 %':>10}")
