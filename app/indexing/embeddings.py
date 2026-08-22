"""EchoBase Local Embeddings Provider (BGE-Micro-v2 / MiniLM / Mock)."""

import asyncio
import hashlib
import logging
from typing import Any, Dict, List, Optional
import numpy as np

from app.core.config import get_settings
from app.core.interfaces import BaseEmbedder

logger = logging.getLogger(__name__)


class MockEmbedder(BaseEmbedder):
    """Deterministic, fast mock embedder generating normalized 384-d unit vectors.

    Ideal for fast offline unit tests, CI/CD, and environments without large model weights.
    """

    def __init__(self, dimension: int = 384):
        self._dimension = dimension

    @property
    def dimension(self) -> int:
        return self._dimension

    def _hash_to_vector(self, text: str) -> List[float]:
        """Produce a deterministic normalized semantic vector from text tokens."""
        import re
        tokens = re.findall(r"[\w\u0900-\u0DFF]+", text.lower())
        if not tokens:
            tokens = [text.strip().lower() or "empty"]

        vec = np.zeros(self._dimension, dtype=np.float32)
        for token in tokens:
            sub_tokens = [token]
            if len(token) >= 5:
                sub_tokens.append(token[:4])
            for st in sub_tokens:
                h = int.from_bytes(hashlib.md5(st.encode("utf-8")).digest()[:4], "big")
                rng = np.random.RandomState(h)
                token_vec = rng.randn(self._dimension).astype(np.float32)
                vec += token_vec

        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        return vec.tolist()

    async def embed_query(self, text: str) -> List[float]:
        return self._hash_to_vector(text)

    async def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self._hash_to_vector(t) for t in texts]


class LocalSentenceEmbedder(BaseEmbedder):
    """Local embedding generator using SentenceTransformer (e.g. BGE-Micro-v2, MiniLM)."""

    def __init__(
        self,
        model_name: Optional[str] = None,
        device: Optional[str] = None,
        dimension: int = 384,
    ):
        self.settings = get_settings()
        self.model_name = model_name or self.settings.EMBEDDING_MODEL_NAME
        self.device = device or ("cuda" if self.settings.DEVICE == "cuda" else "cpu")
        self._dimension = dimension
        self._model = None
        self._lock = asyncio.Lock()

    _model_cache: Dict[str, Any] = {}

    @property
    def dimension(self) -> int:
        return self._dimension

    def _load_model(self):
        """Lazy load SentenceTransformer model with class-level caching."""
        if self._model is not None:
            return

        cache_key = f"{self.model_name}_{self.device}"
        if cache_key in LocalSentenceEmbedder._model_cache:
            self._model = LocalSentenceEmbedder._model_cache[cache_key]
            dim_func = getattr(self._model, "get_embedding_dimension", None) or getattr(self._model, "get_sentence_embedding_dimension", None)
            if callable(dim_func):
                d = dim_func()
                if d:
                    self._dimension = d
            return

        if self.model_name.startswith("mock"):
            fallback = MockEmbedder(self._dimension)
            LocalSentenceEmbedder._model_cache[cache_key] = fallback
            self._model = fallback
            return

        try:
            import importlib
            import torch
            try:
                torch.set_num_threads(1)
                torch.set_num_interop_threads(1)
            except Exception:
                pass

            st_module = importlib.import_module("sentence_transformers")
            SentenceTransformer = getattr(st_module, "SentenceTransformer")

            logger.info(f"Loading embedding model '{self.model_name}' on device '{self.device}'...")
            try:
                model = SentenceTransformer(self.model_name, device=self.device, local_files_only=True)
            except Exception:
                model = SentenceTransformer(self.model_name, device=self.device)
            dim_func = getattr(model, "get_embedding_dimension", None) or getattr(model, "get_sentence_embedding_dimension", None)
            if callable(dim_func):
                d = dim_func()
                if d:
                    self._dimension = d
            logger.info(f"Loaded embedding model '{self.model_name}' (dimension: {self._dimension})")
            LocalSentenceEmbedder._model_cache[cache_key] = model
            self._model = model
        except Exception as e:
            logger.warning(
                f"Could not load SentenceTransformer '{self.model_name}': {e}. "
                f"Falling back to MockEmbedder."
            )
            fallback = MockEmbedder(self._dimension)
            LocalSentenceEmbedder._model_cache[cache_key] = fallback
            self._model = fallback

    _query_cache: Dict[str, List[float]] = {}

    def _sync_encode(self, texts: List[str]) -> List[List[float]]:
        self._load_model()
        if isinstance(self._model, MockEmbedder):
            return [self._model._hash_to_vector(t) for t in texts]

        import gc
        try:
            import torch
            try:
                torch.set_num_threads(1)
            except Exception:
                pass
            with torch.inference_mode():
                embeddings = self._model.encode(
                    texts,
                    show_progress_bar=False,
                    normalize_embeddings=True,
                    convert_to_numpy=True,
                )
        except Exception:
            embeddings = self._model.encode(
                texts,
                show_progress_bar=False,
                normalize_embeddings=True,
                convert_to_numpy=True,
            )
        result = embeddings.tolist()
        gc.collect()
        return result

    async def embed_query(self, text: str) -> List[float]:
        """Embed a single query string in a non-blocking thread with LRU caching."""
        cache_key = f"{self.model_name}:{text.strip().lower()}"
        if cache_key in LocalSentenceEmbedder._query_cache:
            return LocalSentenceEmbedder._query_cache[cache_key]

        loop = asyncio.get_running_loop()
        results = await loop.run_in_executor(None, self._sync_encode, [text])
        vec = results[0]
        if len(LocalSentenceEmbedder._query_cache) > 2000:
            LocalSentenceEmbedder._query_cache.clear()
        LocalSentenceEmbedder._query_cache[cache_key] = vec
        return vec

    async def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Embed a batch of document texts in a non-blocking thread."""
        if not texts:
            return []
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, self._sync_encode, texts)
