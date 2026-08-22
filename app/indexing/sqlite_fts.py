"""EchoBase High-Performance Disk-Backed SQLite FTS5 Index Engine with Strict Language Isolation."""

import logging
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, List, Optional
from app.core.config import get_settings
from app.core.schemas import DocumentChunk, DocumentMetadata, SearchResult

logger = logging.getLogger(__name__)


class SQLiteFTSIndex:
    """Disk-backed SQLite FTS5 index with strict language partition isolation and BM25 ranking."""

    def __init__(self, db_path: Optional[Path] = None):
        settings = get_settings()
        self.db_path = db_path or (settings.INDEX_DIR / "msmarco_fts.db")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._cached_conn: Optional[sqlite3.Connection] = None
        self._init_database()

    def _get_connection(self) -> sqlite3.Connection:
        """Create or return optimized SQLite connection with WAL mode and memory-mapping."""
        if self._cached_conn is None:
            settings = get_settings()
            conn = sqlite3.connect(str(self.db_path), check_same_thread=False, timeout=5.0)
            conn.execute("PRAGMA busy_timeout = 5000;")
            conn.execute("PRAGMA journal_mode = WAL;")
            conn.execute("PRAGMA synchronous = NORMAL;")
            if not settings.is_cloud_mode:
                conn.execute("PRAGMA mmap_size = 268435456;")  # 256MB memory-mapped I/O in LOCAL_FULL
                conn.execute("PRAGMA cache_size = -64000;")     # 64MB page cache
            else:
                conn.execute("PRAGMA cache_size = -2000;")      # 2MB minimal cache in CLOUD mode
            conn.execute("PRAGMA temp_store = MEMORY;")
            conn.row_factory = sqlite3.Row
            self._cached_conn = conn
        return self._cached_conn

    def _init_database(self) -> None:
        """Initialize global metadata catalog."""
        with self._get_connection() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS language_partitions (
                    language TEXT PRIMARY KEY,
                    chunk_count INTEGER DEFAULT 0,
                    last_updated REAL
                );
            """)
            conn.commit()

    def _get_table_name(self, language: str) -> str:
        """Sanitize language code into partition table name."""
        clean_lang = "".join(c for c in language.lower() if c.isalnum() or c == "_")
        return f"fts_{clean_lang}"

    def ensure_partition(self, language: str) -> None:
        """Ensure FTS5 virtual table exists for the given language partition."""
        table_name = self._get_table_name(language)
        with self._get_connection() as conn:
            conn.execute(f"""
                CREATE VIRTUAL TABLE IF NOT EXISTS {table_name} USING fts5(
                    doc_id UNINDEXED,
                    title,
                    text,
                    retrieval_text,
                    language UNINDEXED,
                    query,
                    is_selected UNINDEXED,
                    quality_score UNINDEXED,
                    tokenize = 'unicode61 remove_diacritics 0'
                );
            """)
            conn.commit()

    def clear_partition(self, language: str) -> None:
        """Drop and recreate virtual table for a clean, deterministic rebuild."""
        table_name = self._get_table_name(language)
        with self._get_connection() as conn:
            conn.execute(f"DROP TABLE IF EXISTS {table_name};")
            conn.execute("DELETE FROM language_partitions WHERE language = ?;", (language,))
            conn.commit()
        self.ensure_partition(language)

    def insert_chunks_batch(
        self,
        chunks: List[Any],
        language: Optional[str] = None,
        commit_interval: int = 5000,
    ) -> int:
        """Batch insert chunks strictly into their respective language partition tables."""
        if not chunks:
            return 0

        # Group rows by target language to enforce absolute partition isolation
        lang_buckets: Dict[str, List[tuple]] = {}

        for c in chunks:
            if hasattr(c, "id") and hasattr(c, "text"):
                # DocumentChunk object
                doc_id = str(c.id)
                meta = c.metadata
                lang = str((meta and meta.language) or language or "hi")
                title = str((meta and meta.title) or "")
                text = str(c.text or "")
                retrieval_text = str(getattr(c, "retrieval_text", "") or text)
                query = str((meta and getattr(meta, "query", "")) or (meta and meta.extra and meta.extra.get("query", "")) or "")
                is_sel = 1 if (meta and getattr(meta, "is_selected", False)) else 0
                q_score = float(getattr(c, "quality_score", 1.0) or (meta and getattr(meta, "quality_score", 1.0)) or 1.0)
            else:
                # Dict object
                doc_id = str(c.get("doc_id", "") or c.get("id", ""))
                lang = str(c.get("language") or language or "hi")
                title = str(c.get("title", "") or "")
                text = str(c.get("text", "") or "")
                retrieval_text = str(c.get("retrieval_text", "") or text)
                query = str(c.get("query", "") or "")
                is_sel = 1 if c.get("is_selected", False) else 0
                q_score = float(c.get("quality_score", 1.0))

            if doc_id and text:
                if lang not in lang_buckets:
                    lang_buckets[lang] = []
                lang_buckets[lang].append((doc_id, title, text, retrieval_text, lang, query, is_sel, q_score))

        total_inserted = 0
        t0 = time.perf_counter()

        with self._get_connection() as conn:
            cursor = conn.cursor()
            for row_lang, rows in lang_buckets.items():
                self.ensure_partition(row_lang)
                table_name = self._get_table_name(row_lang)

                cursor.executemany(
                    f"""
                    INSERT INTO {table_name} (doc_id, title, text, retrieval_text, language, query, is_selected, quality_score)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    rows,
                )

                cursor.execute(
                    """
                    INSERT INTO language_partitions (language, chunk_count, last_updated)
                    VALUES (?, ?, ?)
                    ON CONFLICT(language) DO UPDATE SET
                    chunk_count = chunk_count + ?,
                    last_updated = ?;
                    """,
                    (row_lang, len(rows), time.time(), len(rows), time.time()),
                )
                total_inserted += len(rows)

            conn.commit()

        elapsed = (time.perf_counter() - t0) * 1000.0
        logger.info(
            f"Inserted {total_inserted} chunks across {len(lang_buckets)} partitions in {elapsed:.1f}ms."
        )
        return total_inserted

    def batch_insert_chunks(self, chunks: Any, language: Optional[str] = None) -> int:
        """Alias for insert_chunks_batch."""
        return self.insert_chunks_batch(chunks, language=language)

    def close(self):
        """Clean close hook."""
        pass

    def search(
        self,
        query: Optional[str] = None,
        query_text: Optional[str] = None,
        language: Optional[str] = None,
        top_k: int = 20,
        selected_only: bool = False,
        fallback_global: bool = False,
    ) -> List[SearchResult]:
        """Execute BM25 query over specific language partition or across all chunks."""
        effective_query = query if query is not None else (query_text or "")
        if not language or language == "all":
            return self.search_all_partitions(query_text=effective_query, top_k=top_k, selected_only=selected_only)

        table_name = self._get_table_name(language)
        if not self.has_partition(language):
            return self.search_all_partitions(query_text=effective_query, top_k=top_k, selected_only=selected_only) if fallback_global else []

        sanitized_query = self._sanitize_fts5_query(effective_query)
        if not sanitized_query:
            return []

        where_clause = f"{table_name} MATCH ?"
        params: List[Any] = [sanitized_query]

        if selected_only:
            where_clause += " AND is_selected = 1"

        sql = f"""
            SELECT 
                doc_id,
                title,
                text,
                retrieval_text,
                language,
                query,
                is_selected,
                quality_score,
                bm25({table_name}) as rank_score
            FROM {table_name}
            WHERE {where_clause}
            ORDER BY rank_score ASC
            LIMIT ?;
        """
        params.append(top_k)

        results: List[SearchResult] = []
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute(sql, params)
                rows = cursor.fetchall()

                for rank, row in enumerate(rows, 1):
                    raw_score = float(row["rank_score"])
                    norm_score = max(0.0, 1.0 / (1.0 + abs(raw_score)))

                    results.append(
                        SearchResult(
                            id=row["doc_id"],
                            text=row["text"],
                            score=round(norm_score, 4),
                            rank=rank,
                            source="bm25",
                            metadata=DocumentMetadata(
                                doc_id=row["doc_id"],
                                chunk_index=0,
                                language=row["language"],
                                source="ai4bharat/msmarco-xi",
                                title=row["title"],
                                is_selected=bool(row["is_selected"]),
                                quality_score=float(row["quality_score"] or 1.0),
                                extra={"is_selected": bool(row["is_selected"]), "query": row["query"]},
                            ),
                        )
                    )
        except Exception as e:
            logger.warning(f"SQLite FTS search failed for '{language}' query '{query_text}': {e}")
            return []

        if not results and fallback_global:
            return self.search_all_partitions(query_text=query_text, top_k=top_k, selected_only=selected_only)

        return results

    def search_all_partitions(
        self,
        query_text: str,
        top_k: int = 20,
        selected_only: bool = False,
    ) -> List[SearchResult]:
        """Search across all active language partitions in the project and return top-k matches."""
        sanitized_query = self._sanitize_fts5_query(query_text)
        if not sanitized_query:
            return []

        ALL_LANGUAGES = [
            "as", "bn", "en", "gu", "hi", "kn", "ml", "mr", "ne", "or", "pa", "sa", "ta", "te", "ur"
        ]

        active_tables = []
        for lang in ALL_LANGUAGES:
            if self.has_partition(lang):
                active_tables.append((self._get_table_name(lang), lang))

        if not active_tables:
            return []

        all_candidates: List[SearchResult] = []
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                for table_name, lang in active_tables:
                    where_clause = f"{table_name} MATCH ?"
                    params: List[Any] = [sanitized_query]
                    if selected_only:
                        where_clause += " AND is_selected = 1"

                    sql = f"""
                        SELECT doc_id, title, text, retrieval_text, language, query, is_selected, quality_score, bm25({table_name}) as rank_score
                        FROM {table_name}
                        WHERE {where_clause}
                        ORDER BY rank_score ASC
                        LIMIT ?;
                    """
                    params.append(top_k)
                    cursor.execute(sql, params)
                    rows = cursor.fetchall()
                    for row in rows:
                        raw_score = float(row["rank_score"])
                        norm_score = max(0.0, 1.0 / (1.0 + abs(raw_score)))
                        all_candidates.append(
                            SearchResult(
                                id=row["doc_id"],
                                text=row["text"],
                                score=round(norm_score, 4),
                                rank=0,
                                source="bm25",
                                metadata=DocumentMetadata(
                                    doc_id=row["doc_id"],
                                    chunk_index=0,
                                    language=row["language"],
                                    source="ai4bharat/msmarco-xi",
                                    title=row["title"],
                                    is_selected=bool(row["is_selected"]),
                                    quality_score=float(row["quality_score"] or 1.0),
                                    extra={"is_selected": bool(row["is_selected"]), "query": row["query"]},
                                ),
                            )
                        )
        except Exception as e:
            logger.warning(f"Global partition search failed for query '{query_text}': {e}")
            return []

        all_candidates.sort(key=lambda x: x.score, reverse=True)
        top_results = all_candidates[:top_k]
        for rank, res in enumerate(top_results, start=1):
            res.rank = rank
        return top_results

    def has_partition(self, language: str) -> bool:
        """Check if partition exists in language metadata cache."""
        if not hasattr(self, "_known_partitions"):
            self._known_partitions = set()
            try:
                with self._get_connection() as conn:
                    cursor = conn.cursor()
                    cursor.execute("SELECT language FROM language_partitions WHERE chunk_count > 0;")
                    self._known_partitions = {row["language"] for row in cursor.fetchall()}
            except Exception:
                pass
        return language in self._known_partitions

    def get_partition_stats(self) -> Dict[str, int]:
        """Return accurate chunk counts across all indexed language partitions."""
        stats = {}
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("SELECT language, chunk_count FROM language_partitions;")
                for row in cursor.fetchall():
                    stats[row["language"]] = row["chunk_count"]
        except Exception as e:
            logger.warning(f"Could not retrieve SQLite FTS partition stats: {e}")
        return stats

    def count_total_passages(self) -> int:
        """Return total chunk count across all language partitions."""
        stats = self.get_partition_stats()
        return sum(stats.values())

    @staticmethod
    def _sanitize_fts5_query(query: str) -> str:
        """Clean query string and prepare tokenized OR query for FTS5."""
        import re
        tokens = re.findall(r"[\w\u0900-\u0D7F\u0600-\u06FF]+", query)
        if not tokens:
            return ""
        quoted_tokens = [f'"{tok}"' for tok in tokens if len(tok.strip()) > 0]
        return " OR ".join(quoted_tokens)
