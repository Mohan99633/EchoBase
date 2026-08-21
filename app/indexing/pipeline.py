"""EchoBase Unified Indexing Pipeline (Dense Embeddings + Lexical BM25)."""

import asyncio
import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Union
from app.core.config import get_settings
from app.core.interfaces import BaseEmbedder, BaseLexicalIndex, BaseVectorStore
from app.core.schemas import DocumentChunk
from app.data.storage import ChunkStorage
from app.indexing.bm25_index import BM25Index
from app.indexing.embeddings import LocalSentenceEmbedder, MockEmbedder
from app.indexing.vector_store import QdrantVectorStore

logger = logging.getLogger(__name__)


class IndexingPipeline:
    """Coordinates batch embedding, vector database insertion, and BM25 index creation."""

    def __init__(
        self,
        embedder: Optional[BaseEmbedder] = None,
        vector_store: Optional[BaseVectorStore] = None,
        bm25_index: Optional[BaseLexicalIndex] = None,
    ):
        self.settings = get_settings()
        self.embedder = embedder or LocalSentenceEmbedder()
        self.vector_store = vector_store or QdrantVectorStore()
        self.bm25_index = bm25_index or BM25Index()

    async def index_chunks(
        self,
        chunks: List[DocumentChunk],
        batch_size: int = 64,
        persist_bm25_path: Optional[Union[str, Path]] = None,
    ) -> Dict[str, Any]:
        """Index a list of DocumentChunks into both Dense Vector Store and BM25 Lexical Index."""
        if not chunks:
            return {"status": "empty", "total_indexed": 0}

        start_time = time.perf_counter()
        total_chunks = len(chunks)
        logger.info(f"Starting dual indexing of {total_chunks} chunks (batch size: {batch_size})...")

        # 1. Dense Embedding Generation & Vector Store Upsert
        embedded_chunks: List[DocumentChunk] = []
        for i in range(0, total_chunks, batch_size):
            batch = chunks[i : i + batch_size]
            texts = [c.text for c in batch]
            vectors = await self.embedder.embed_documents(texts)
            for chunk, vec in zip(batch, vectors):
                chunk.vector = vec
                embedded_chunks.append(chunk)

        # Upsert into Vector Store
        inserted_dense = await self.vector_store.insert(embedded_chunks)

        # 2. Index into BM25 Lexical Store
        inserted_bm25 = await self.bm25_index.index(chunks)

        # 3. Optional persistence of BM25
        if persist_bm25_path:
            await self.bm25_index.save(persist_bm25_path)
            logger.info(f"Persisted BM25 index to {persist_bm25_path}")

        elapsed_ms = (time.perf_counter() - start_time) * 1000.0

        return {
            "status": "success",
            "total_chunks": total_chunks,
            "dense_inserted": inserted_dense,
            "bm25_inserted": inserted_bm25,
            "indexing_duration_ms": round(elapsed_ms, 2),
            "chunks_per_second": round(total_chunks / (elapsed_ms / 1000.0), 2) if elapsed_ms > 0 else 0.0,
        }

    async def index_file(
        self,
        jsonl_path: Union[str, Path],
        batch_size: int = 64,
        persist_bm25_path: Optional[Union[str, Path]] = None,
    ) -> Dict[str, Any]:
        """Load chunks from a JSONL file and index them."""
        chunks = ChunkStorage.load_all_chunks(jsonl_path)
        bm25_out = persist_bm25_path or (self.settings.INDEX_DIR / "bm25_index.json")
        return await self.index_chunks(
            chunks, batch_size=batch_size, persist_bm25_path=bm25_out
        )
