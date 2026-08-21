"""Indic-Aware Advanced Text Chunking Framework with Structure & Context Preservation."""

import enum
import hashlib
import re
import unicodedata
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional
from app.core.schemas import DocumentChunk, DocumentMetadata
from app.data.cleaner import TextCleaner


class ChunkingStrategy(str, enum.Enum):
    """Supported Chunking Strategies in EchoBase."""
    SENTENCE_BOUNDARY = "sentence_boundary"
    ADAPTIVE_SEMANTIC = "adaptive_semantic"
    RETRIEVAL_OPTIMIZED = "retrieval_optimized"
    FIXED_OVERLAP = "fixed_overlap"


class BaseTextChunker(ABC):
    """Abstract Base Class for all EchoBase chunking strategies."""

    @abstractmethod
    def chunk_text(
        self,
        text: str,
        doc_id: str,
        title: Optional[str] = None,
        section: Optional[str] = None,
        source: str = "ai4bharat/msmarco-xi",
        language: Optional[str] = None,
        extra_metadata: Optional[Dict[str, Any]] = None,
    ) -> List[DocumentChunk]:
        """Split document text into DocumentChunk instances."""
        pass


class IndicChunker(BaseTextChunker):
    """Structure-aware sentence-boundary chunker supporting Indic scripts (Hindi, Bengali, Tamil, Telugu, etc.)
    and English, preserving punctuation boundaries, conjuncts, metadata, and quality scores.
    """

    def __init__(
        self,
        chunk_size_tokens: int = 400,
        chunk_overlap_tokens: int = 75,
        min_chunk_tokens: int = 15,
        language: str = "hi",
    ):
        self.chunk_size_tokens = chunk_size_tokens
        self.chunk_overlap_tokens = min(chunk_overlap_tokens, chunk_size_tokens // 2)
        self.min_chunk_tokens = min_chunk_tokens
        self.language = language

        # Regex for Indic and Latin sentence boundaries
        self._sentence_regex = re.compile(
            r"(?<=[।॥؟۔!?\n])\s+|"
            r"(?<!\b[A-Za-z\u0900-\u097F]\.)(?<!\d\.)(?<=[.!?])\s+(?=[A-Z\u0900-\u0DFF0-9])|"
            r"\n\n+"
        )

    def normalize_text(self, text: str) -> str:
        """Apply Unicode NFC normalization and thorough text cleaning."""
        return TextCleaner.clean_text(text)

    def estimate_tokens(self, text: str) -> int:
        """Fast token estimation for Indic and Latin scripts."""
        if not text:
            return 0
        words = text.strip().split()
        return max(1, int(len(words) * 1.25))

    def split_sentences(self, text: str) -> List[str]:
        """Split text into sentences while respecting Indic punctuation and abbreviations."""
        normalized = self.normalize_text(text)
        if not normalized:
            return []

        raw_splits = self._sentence_regex.split(normalized)
        sentences: List[str] = []

        for s in raw_splits:
            cleaned = s.strip()
            if cleaned:
                sentences.append(cleaned)

        return sentences if sentences else [normalized]

    def _split_long_sentence(self, sentence: str, max_tokens: int) -> List[str]:
        """Split an unusually long sentence on word boundaries."""
        words = sentence.split()
        sub_sentences: List[str] = []
        current_words: List[str] = []
        current_count = 0

        for w in words:
            current_words.append(w)
            current_count += 1
            if current_count >= max_tokens:
                sub_sentences.append(" ".join(current_words))
                current_words = []
                current_count = 0

        if current_words:
            sub_sentences.append(" ".join(current_words))

        return sub_sentences

    def _build_chunk(
        self,
        chunk_text_str: str,
        original_raw: str,
        doc_id: str,
        chunk_idx: int,
        lang: str,
        source: str,
        title: Optional[str],
        section: Optional[str],
        extra_metadata: Optional[Dict[str, Any]],
        strategy_name: str,
    ) -> DocumentChunk:
        """Construct fully validated DocumentChunk with retrieval context and quality score."""
        clean_chunk = TextCleaner.clean_text(chunk_text_str)
        q_score = TextCleaner.compute_quality_score(clean_chunk, language=lang)
        text_hash = hashlib.sha256(clean_chunk.encode("utf-8")).hexdigest()

        # Build structured retrieval representation
        retrieval_parts = []
        if title:
            retrieval_parts.append(f"Title: {title}")
        if section:
            retrieval_parts.append(f"Section: {section}")
        retrieval_parts.append(clean_chunk)
        retrieval_text = "\n".join(retrieval_parts)

        extra = extra_metadata or {}
        meta = DocumentMetadata(
            doc_id=doc_id,
            chunk_index=chunk_idx,
            language=lang,
            source=source,
            title=title,
            section=section,
            query_id=str(extra.get("query_id", "")),
            passage_id=str(extra.get("passage_id", "")),
            query=extra.get("query"),
            is_selected=bool(extra.get("is_selected", False)),
            quality_score=q_score,
            hash=text_hash,
            extra={**extra, "strategy": strategy_name},
        )

        return DocumentChunk(
            id=f"{doc_id}_chunk_{chunk_idx}",
            text=clean_chunk,
            original_text=original_raw,
            clean_text=clean_chunk,
            retrieval_text=retrieval_text,
            metadata=meta,
            token_count=self.estimate_tokens(clean_chunk),
            quality_score=q_score,
        )

    def chunk_text(
        self,
        text: str,
        doc_id: str,
        title: Optional[str] = None,
        section: Optional[str] = None,
        source: str = "ai4bharat/msmarco-xi",
        language: Optional[str] = None,
        extra_metadata: Optional[Dict[str, Any]] = None,
    ) -> List[DocumentChunk]:
        """Split document text into overlapping, sentence-aligned DocumentChunk instances."""
        lang = language or self.language
        sentences = self.split_sentences(text)
        if not sentences:
            return []

        chunks: List[DocumentChunk] = []
        current_sentences: List[str] = []
        current_token_count = 0
        chunk_idx = 0

        i = 0
        while i < len(sentences):
            sent = sentences[i]
            sent_tokens = self.estimate_tokens(sent)

            if sent_tokens > self.chunk_size_tokens:
                word_splits = self._split_long_sentence(sent, self.chunk_size_tokens)
                for part in word_splits:
                    chunk_obj = self._build_chunk(
                        chunk_text_str=part,
                        original_raw=text,
                        doc_id=doc_id,
                        chunk_idx=chunk_idx,
                        lang=lang,
                        source=source,
                        title=title,
                        section=section,
                        extra_metadata=extra_metadata,
                        strategy_name=ChunkingStrategy.SENTENCE_BOUNDARY.value,
                    )
                    chunks.append(chunk_obj)
                    chunk_idx += 1
                i += 1
                continue

            if current_token_count + sent_tokens <= self.chunk_size_tokens:
                current_sentences.append(sent)
                current_token_count += sent_tokens
                i += 1
            else:
                if current_sentences:
                    chunk_str = " ".join(current_sentences)
                    chunk_obj = self._build_chunk(
                        chunk_text_str=chunk_str,
                        original_raw=text,
                        doc_id=doc_id,
                        chunk_idx=chunk_idx,
                        lang=lang,
                        source=source,
                        title=title,
                        section=section,
                        extra_metadata=extra_metadata,
                        strategy_name=ChunkingStrategy.SENTENCE_BOUNDARY.value,
                    )
                    chunks.append(chunk_obj)
                    chunk_idx += 1

                overlap_accum = 0
                overlap_sents: List[str] = []
                for s in reversed(current_sentences):
                    t = self.estimate_tokens(s)
                    if overlap_accum + t <= self.chunk_overlap_tokens:
                        overlap_sents.insert(0, s)
                        overlap_accum += t
                    else:
                        break

                current_sentences = overlap_sents
                current_token_count = overlap_accum

        if current_sentences:
            chunk_str = " ".join(current_sentences)
            if self.estimate_tokens(chunk_str) >= self.min_chunk_tokens or not chunks:
                chunk_obj = self._build_chunk(
                    chunk_text_str=chunk_str,
                    original_raw=text,
                    doc_id=doc_id,
                    chunk_idx=chunk_idx,
                    lang=lang,
                    source=source,
                    title=title,
                    section=section,
                    extra_metadata=extra_metadata,
                    strategy_name=ChunkingStrategy.SENTENCE_BOUNDARY.value,
                )
                chunks.append(chunk_obj)

        return chunks


class RetrievalOptimizedChunker(IndicChunker):
    """Compact, retrieval-oriented chunker tuned for low-latency search (~350 tokens)."""

    def __init__(self, language: str = "hi"):
        super().__init__(
            chunk_size_tokens=350,
            chunk_overlap_tokens=60,
            min_chunk_tokens=15,
            language=language,
        )


class AdaptiveSemanticChunker(BaseTextChunker):
    """Structure-aware chunker splitting on paragraph and heading semantic boundaries."""

    def __init__(self, max_tokens: int = 500, overlap_tokens: int = 80, language: str = "hi"):
        self.max_tokens = max_tokens
        self.overlap_tokens = overlap_tokens
        self.language = language
        self.fallback_chunker = IndicChunker(
            chunk_size_tokens=max_tokens,
            chunk_overlap_tokens=overlap_tokens,
            language=language
        )

    def chunk_text(
        self,
        text: str,
        doc_id: str,
        title: Optional[str] = None,
        section: Optional[str] = None,
        source: str = "ai4bharat/msmarco-xi",
        language: Optional[str] = None,
        extra_metadata: Optional[Dict[str, Any]] = None,
    ) -> List[DocumentChunk]:
        paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
        if not paragraphs:
            return self.fallback_chunker.chunk_text(
                text=text,
                doc_id=doc_id,
                title=title,
                section=section,
                source=source,
                language=language,
                extra_metadata=extra_metadata
            )

        chunks: List[DocumentChunk] = []
        for idx, para in enumerate(paragraphs):
            para_chunks = self.fallback_chunker.chunk_text(
                text=para,
                doc_id=f"{doc_id}_p{idx}",
                title=title,
                section=section,
                source=source,
                language=language,
                extra_metadata={**(extra_metadata or {}), "strategy": ChunkingStrategy.ADAPTIVE_SEMANTIC.value},
            )
            chunks.extend(para_chunks)
        return chunks


class ChunkerFactory:
    """Factory to instantiate chunking strategy by name."""

    @staticmethod
    def create(strategy: ChunkingStrategy = ChunkingStrategy.SENTENCE_BOUNDARY, language: str = "hi") -> BaseTextChunker:
        if strategy == ChunkingStrategy.RETRIEVAL_OPTIMIZED:
            return RetrievalOptimizedChunker(language=language)
        elif strategy == ChunkingStrategy.ADAPTIVE_SEMANTIC:
            return AdaptiveSemanticChunker(language=language)
        else:
            return IndicChunker(language=language)
