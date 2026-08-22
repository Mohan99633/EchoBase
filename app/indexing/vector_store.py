"""EchoBase Qdrant Vector Store Implementation."""

import asyncio
import logging
import uuid
from typing import Any, Dict, List, Optional, Set
from app.core.config import get_settings
from app.core.interfaces import BaseVectorStore
from app.core.schemas import DocumentChunk, DocumentMetadata, SearchResult

logger = logging.getLogger(__name__)


class QdrantVectorStore(BaseVectorStore):
    """Local Qdrant Vector Store supporting in-memory, embedded disk, and server modes."""

    def __init__(
        self,
        collection_name: Optional[str] = None,
        dimension: int = 384,
        url: Optional[str] = None,
        path: Optional[str] = None,
        in_memory: bool = False,
    ):
        self.settings = get_settings()
        self.collection_name = collection_name or self.settings.VECTOR_DB_COLLECTION
        self.dimension = dimension
        self.url = url
        self.path = path
        self.in_memory = in_memory or self.settings.USE_IN_MEMORY_VECTOR_STORE
        self._client = None

    _client_cache: Dict[str, Any] = {}
    _verified_collections: Set[str] = set()

    def _get_client(self):
        """Initialize Qdrant client based on configuration with singleton caching per path."""
        if self._client is not None:
            return self._client

        from qdrant_client import QdrantClient
        from qdrant_client.http import models

        cache_key = (
            "memory"
            if self.in_memory
            else (self.settings.QDRANT_URL or self.url or self.path or str(self.settings.INDEX_DIR / "qdrant"))
        )
        if cache_key in QdrantVectorStore._client_cache:
            self._client = QdrantVectorStore._client_cache[cache_key]
            self._ensure_collection()
            return self._client

        if self.in_memory:
            logger.info("Initializing in-memory Qdrant instance...")
            client = QdrantClient(":memory:")
        elif self.path:
            logger.info(f"Initializing local embedded Qdrant at path: {self.path}...")
            client = QdrantClient(path=self.path)
        elif self.settings.QDRANT_URL or (self.url and not self.url.startswith("http://localhost")):
            target_url = self.settings.QDRANT_URL or self.url
            api_key = self.settings.QDRANT_API_KEY
            timeout = self.settings.QDRANT_TIMEOUT
            logger.info(f"Connecting to Qdrant Cloud at {target_url}...")
            try:
                client = QdrantClient(url=target_url, api_key=api_key, timeout=timeout)
                # Quick validation probe
                client.get_collections()
            except Exception as e:
                logger.warning(f"Could not connect to Qdrant Cloud at {target_url} ({e}). Falling back to in-memory store.")
                client = QdrantClient(":memory:")
        else:
            # Default to persistent local embedded index directory for LOCAL_FULL
            local_path = str(self.settings.INDEX_DIR / "qdrant")
            if self.url and self.url.startswith("http://localhost") and not self.settings.DEBUG:
                client = QdrantClient(path=local_path)
            elif self.url:
                try:
                    c = QdrantClient(url=self.url, timeout=0.2)
                    c.get_collections()
                    client = c
                except Exception:
                    client = QdrantClient(path=local_path)
            else:
                try:
                    client = QdrantClient(path=local_path)
                except Exception as e:
                    logger.warning(f"Could not open local Qdrant disk ({e}). Falling back to in-memory instance.")
                    client = QdrantClient(":memory:")

        QdrantVectorStore._client_cache[cache_key] = client
        self._client = client
        self._ensure_collection()
        return self._client

    def _ensure_collection(self) -> None:
        """Create collection with Cosine similarity if it does not already exist."""
        if self.collection_name in QdrantVectorStore._verified_collections:
            return
        from qdrant_client.http import models

        try:
            collections = [c.name for c in self._client.get_collections().collections]
            if self.collection_name not in collections:
                logger.info(f"Creating Qdrant collection '{self.collection_name}' (dim: {self.dimension}, distance: Cosine)...")
                self._client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=models.VectorParams(
                        size=self.dimension,
                        distance=models.Distance.COSINE,
                    ),
                    hnsw_config=models.HnswConfigDiff(
                        m=16,
                        ef_construct=100,
                    ),
                )
            QdrantVectorStore._verified_collections.add(self.collection_name)
            # Ensure keyword payload index exists for language filtering
            try:
                self._client.create_payload_index(
                    collection_name=self.collection_name,
                    field_name="language",
                    field_schema=models.PayloadSchemaType.KEYWORD,
                )
            except Exception:
                pass
        except Exception as e:
            logger.warning(f"Collection check note: {e}")

    async def insert(self, chunks: List[DocumentChunk]) -> int:
        """Insert or upsert document chunks with vector embeddings."""
        if not chunks:
            return 0

        client = self._get_client()
        from qdrant_client.http import models

        # Check if vectors need computation
        missing_vecs = [c for c in chunks if c.vector is None or len(c.vector) == 0]
        if missing_vecs:
            from app.indexing.embeddings import LocalSentenceEmbedder
            embedder = LocalSentenceEmbedder()
            texts = [c.retrieval_text or c.text for c in chunks]
            vectors = await embedder.embed_documents(texts)
            for chunk, vec in zip(chunks, vectors):
                chunk.vector = vec

        points: List[models.PointStruct] = []

        for chunk in chunks:
            point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, chunk.id))
            payload = {
                "id": chunk.id,
                "text": chunk.text,
                "retrieval_text": chunk.retrieval_text or chunk.text,
                "doc_id": chunk.metadata.doc_id,
                "chunk_index": chunk.metadata.chunk_index,
                "language": chunk.metadata.language,
                "source": chunk.metadata.source,
                "title": chunk.metadata.title,
                "quality_score": getattr(chunk, "quality_score", 1.0),
                "token_count": chunk.token_count,
                "extra": chunk.metadata.extra,
            }
            points.append(
                models.PointStruct(
                    id=point_id,
                    vector=chunk.vector,
                    payload=payload,
                )
            )

        # Batch upsert in chunks of 250
        for i in range(0, len(points), 250):
            batch_points = points[i : i + 250]
            client.upsert(
                collection_name=self.collection_name,
                points=batch_points,
                wait=True,
            )
        return len(points)

    def _sync_search(
        self,
        query_vector: List[float],
        top_k: int = 20,
        language: Optional[str] = None,
    ) -> List[SearchResult]:
        """Execute approximate nearest neighbors search against Qdrant index synchronously."""
        client = self._get_client()

        # Build language filter if specified
        query_filter = None
        if language:
            try:
                from qdrant_client.http import models
                query_filter = models.Filter(
                    must=[
                        models.FieldCondition(
                            key="language",
                            match=models.MatchValue(value=language),
                        )
                    ]
                )
            except Exception:
                query_filter = None

        # Handle different qdrant_client versions (search vs query_points) with filter fallback
        hits = []
        try:
            if hasattr(client, "query_points"):
                try:
                    response = client.query_points(
                        collection_name=self.collection_name,
                        query=query_vector,
                        limit=top_k,
                        query_filter=query_filter,
                    )
                    hits = response.points
                except Exception:
                    # Fallback to query without filter if payload index is pending
                    response = client.query_points(
                        collection_name=self.collection_name,
                        query=query_vector,
                        limit=top_k,
                    )
                    hits = response.points
            elif hasattr(client, "search"):
                try:
                    hits = client.search(
                        collection_name=self.collection_name,
                        query_vector=query_vector,
                        limit=top_k,
                        query_filter=query_filter,
                    )
                except Exception:
                    hits = client.search(
                        collection_name=self.collection_name,
                        query_vector=query_vector,
                        limit=top_k,
                    )
        except Exception as e:
            logger.warning(f"Qdrant query execution note: {e}")
            hits = []

        results: List[SearchResult] = []
        for rank, hit in enumerate(hits, start=1):
            payload = hit.payload or {}
            chunk_lang = payload.get("language", "hi")
            if language and chunk_lang != language:
                continue

            meta = DocumentMetadata(
                doc_id=payload.get("doc_id", ""),
                chunk_index=payload.get("chunk_index", 0),
                language=chunk_lang,
                source=payload.get("source", "ai4bharat/msmarco-xi"),
                title=payload.get("title"),
                extra=payload.get("extra", {}),
            )
            results.append(
                SearchResult(
                    id=payload.get("id", str(hit.id)),
                    text=payload.get("text", ""),
                    score=round(float(hit.score), 4),
                    rank=rank,
                    source="dense",
                    metadata=meta,
                )
            )
        return results

    async def search(
        self,
        query_vector: List[float],
        top_k: int = 20,
        language: Optional[str] = None,
    ) -> List[SearchResult]:
        """Execute approximate nearest neighbors search against Qdrant index asynchronously in thread executor."""
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, self._sync_search, query_vector, top_k, language)

        # Fallback to global vector search across all chunks if filtered returned empty
        if not results and language:
            try:
                hits = client.search(
                    collection_name=self.collection_name,
                    query_vector=query_vector,
                    limit=top_k,
                    query_filter=None,
                )
            except AttributeError:
                response = client.query_points(
                    collection_name=self.collection_name,
                    query=query_vector,
                    limit=top_k,
                    query_filter=None,
                )
                hits = response.points

            for rank, hit in enumerate(hits, start=1):
                payload = hit.payload or {}
                meta = DocumentMetadata(
                    doc_id=payload.get("doc_id", ""),
                    chunk_index=payload.get("chunk_index", 0),
                    language=payload.get("language", "hi"),
                    source=payload.get("source", "ai4bharat/msmarco-xi"),
                    title=payload.get("title"),
                    extra=payload.get("extra", {}),
                )
                results.append(
                    SearchResult(
                        id=payload.get("id", str(hit.id)),
                        text=payload.get("text", ""),
                        score=round(float(hit.score), 4),
                        rank=rank,
                        source="dense",
                        metadata=meta,
                    )
                )

        return results

    async def count(self) -> int:
        """Count total vectors in collection."""
        client = self._get_client()
        info = client.get_collection(collection_name=self.collection_name)
        return info.points_count or 0

    async def clear(self) -> None:
        """Delete and recreate collection."""
        client = self._get_client()
        client.delete_collection(collection_name=self.collection_name)
        self._ensure_collection()
