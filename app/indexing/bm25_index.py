"""EchoBase In-Memory Indic BM25 Lexical Inverted Index."""

import json
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Union

from app.core.config import get_settings
from app.core.interfaces import BaseLexicalIndex
from app.core.schemas import DocumentChunk, DocumentMetadata, SearchResult


class BM25Index(BaseLexicalIndex):
    """Fast in-memory Okapi BM25 search index with Indic and multilingual tokenization."""

    def __init__(
        self,
        k1: float = 1.5,
        b: float = 0.75,
        language: str = "hi",
    ):
        self.k1 = k1
        self.b = b
        self.language = language

        # Inverted index data structures
        self.corpus_size: int = 0
        self.avgdl: float = 0.0
        self.doc_lengths: List[int] = []
        self.doc_chunks: List[DocumentChunk] = []
        self.doc_freqs: Dict[str, int] = {}  # term -> count of docs containing term
        self.inverted_index: Dict[str, Dict[int, int]] = {}  # term -> {doc_idx: term_freq}

        # Tokenization regex for Indic, Devanagari, Bengali, Tamil, Telugu, and Latin scripts
        self._tokenizer_regex = re.compile(r"[\w\u0900-\u0DFF]+", re.UNICODE)
        
        # Lazy disk-backed SQLite FTS5 engine for multi-million scale
        self._fts_index: Optional[Any] = None

    @property
    def fts_index(self):
        if self._fts_index is None:
            from app.indexing.sqlite_fts import SQLiteFTSIndex
            self._fts_index = SQLiteFTSIndex()
        return self._fts_index

    def tokenize(self, text: str) -> List[str]:
        """Tokenize Indic or English text into normalized lowercased tokens and inflection roots."""
        if not text:
            return []
        raw_tokens = self._tokenizer_regex.findall(text.lower())
        all_tokens = []
        for t in raw_tokens:
            all_tokens.append(t)
            if len(t) >= 5:
                all_tokens.append(t[:4])
                all_tokens.append(t[:5])
            elif len(t) == 4:
                all_tokens.append(t[:3])
        return all_tokens

    def index_sync(self, chunks: List[DocumentChunk]) -> int:
        """Synchronously index a batch of DocumentChunks into BM25 and SQLite FTS5."""
        if not chunks:
            return 0

        # Also populate disk-backed SQLite FTS5
        try:
            raw_dicts = [
                {
                    "doc_id": c.id,
                    "title": c.metadata.title or "",
                    "text": c.text,
                    "language": c.metadata.language,
                    "query": c.metadata.extra.get("query", ""),
                    "is_selected": c.metadata.extra.get("is_selected", False),
                }
                for c in chunks
            ]
            lang = chunks[0].metadata.language if chunks else self.language
            self.fts_index.insert_chunks_batch(raw_dicts, language=lang)
        except Exception as e:
            pass

        start_idx = self.corpus_size
        for idx, chunk in enumerate(chunks):
            doc_idx = start_idx + idx
            tokens = self.tokenize(chunk.text)
            self.doc_lengths.append(len(tokens))
            self.doc_chunks.append(chunk)

            seen_terms: Set[str] = set()
            for t in tokens:
                if t not in self.inverted_index:
                    self.inverted_index[t] = {}
                self.inverted_index[t][doc_idx] = self.inverted_index[t].get(doc_idx, 0) + 1

                if t not in seen_terms:
                    self.doc_freqs[t] = self.doc_freqs.get(t, 0) + 1
                    seen_terms.add(t)

        self.corpus_size += len(chunks)
        total_tokens = sum(self.doc_lengths)
        self.avgdl = total_tokens / self.corpus_size if self.corpus_size > 0 else 0.0

        return len(chunks)

    async def index(self, chunks: List[DocumentChunk]) -> int:
        """Asynchronously index chunks."""
        return self.index_sync(chunks)

    def _compute_idf(self, term: str) -> float:
        """Compute standard Lucene / Okapi BM25 inverse document frequency."""
        df = self.doc_freqs.get(term, 0)
        if df == 0:
            return 0.0
        return math.log(1.0 + (self.corpus_size - df + 0.5) / (df + 0.5))

    async def search(
        self,
        query: str,
        top_k: int = 20,
        language: Optional[str] = None,
    ) -> List[SearchResult]:
        """Perform BM25 scoring across in-memory index, or fallback to disk-backed SQLite FTS5."""
        target_lang = language or self.language

        # If in-memory index has chunks, prioritize in-memory search
        if self.corpus_size > 0:
            query_tokens = self.tokenize(query)
            if not query_tokens:
                return []

            scores: Dict[int, float] = {}

            for t in query_tokens:
                if t not in self.inverted_index:
                    continue

                idf = self._compute_idf(t)
                postings = self.inverted_index[t]

                for doc_idx, tf in postings.items():
                    # Filter by language if specified
                    if language and self.doc_chunks[doc_idx].metadata.language != language:
                        continue

                    doc_len = self.doc_lengths[doc_idx]
                    denom = tf + self.k1 * (1.0 - self.b + self.b * (doc_len / self.avgdl))
                    term_score = idf * (tf * (self.k1 + 1.0)) / denom
                    scores[doc_idx] = scores.get(doc_idx, 0.0) + term_score

            if scores:
                sorted_docs = sorted(scores.items(), key=lambda item: item[1], reverse=True)[:top_k]
                results: List[SearchResult] = []
                for rank, (doc_idx, score) in enumerate(sorted_docs, start=1):
                    chunk = self.doc_chunks[doc_idx]
                    results.append(
                        SearchResult(
                            id=chunk.id,
                            text=chunk.text,
                            score=round(float(score), 4),
                            rank=rank,
                            source="bm25",
                            metadata=chunk.metadata,
                        )
                    )
                return results

        settings = get_settings()
        if settings.is_cloud_mode and not self.fts_index.db_path.exists():
            return []

        # Fallback to high-performance disk-backed SQLite FTS5 partition or global search
        fts_hits = self.fts_index.search(query_text=query, language=target_lang, top_k=top_k)
        if fts_hits:
            return fts_hits

        # Final global search across all SQLite FTS partitions
        return self.fts_index.search_all_partitions(query_text=query, top_k=top_k)

    async def save(self, filepath: Union[str, Path]) -> None:
        """Persist BM25 index to a JSON file."""
        target_path = Path(filepath)
        target_path.parent.mkdir(parents=True, exist_ok=True)

        data = {
            "k1": self.k1,
            "b": self.b,
            "language": self.language,
            "corpus_size": self.corpus_size,
            "avgdl": self.avgdl,
            "doc_lengths": self.doc_lengths,
            "doc_freqs": self.doc_freqs,
            "inverted_index": self.inverted_index,
            "doc_chunks": [c.model_dump() for c in self.doc_chunks],
        }

        with open(target_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)

    async def load(self, filepath: Union[str, Path]) -> None:
        """Load BM25 index from a JSON file."""
        target_path = Path(filepath)
        if not target_path.exists():
            raise FileNotFoundError(f"BM25 index not found at {target_path}")

        with open(target_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        self.k1 = data.get("k1", 1.5)
        self.b = data.get("b", 0.75)
        self.language = data.get("language", "hi")
        self.corpus_size = data.get("corpus_size", 0)
        self.avgdl = data.get("avgdl", 0.0)
        self.doc_lengths = data.get("doc_lengths", [])
        self.doc_freqs = data.get("doc_freqs", {})
        # Convert JSON string keys to ints for inverted_index
        raw_inv = data.get("inverted_index", {})
        self.inverted_index = {
            term: {int(doc_idx): count for doc_idx, count in postings.items()}
            for term, postings in raw_inv.items()
        }
        self.doc_chunks = [DocumentChunk(**c) for c in data.get("doc_chunks", [])]
