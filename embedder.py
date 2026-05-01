"""
embedder.py - SentenceTransformer wrapper with disk-based embedding cache.

Design decisions:
  - Single global model instance (loaded once, reused everywhere)
  - SHA-256 keyed cache: identical text → cached vector, no re-computation
  - Batch encoding for throughput; single encode for query latency
  - L2-normalisation built-in so cosine similarity == dot product in FAISS
"""

import hashlib
import pickle
from pathlib import Path
from typing import List

import numpy as np
from sentence_transformers import SentenceTransformer

from backend.config import EMBEDDING_MODEL, EMBEDDING_DIM, CACHE_PATH
from utils.logger import get_logger

logger = get_logger(__name__)


class Embedder:
    """
    Wraps SentenceTransformer with a transparent disk cache.

    Usage
    -----
    embedder = Embedder()
    vec  = embedder.embed_query("What is RAG?")          # shape (384,)
    vecs = embedder.embed_documents(["doc1", "doc2"])    # shape (N, 384)
    """

    def __init__(
        self,
        model_name: str = EMBEDDING_MODEL,
        cache_path: Path = CACHE_PATH,
        use_cache: bool = True,
    ) -> None:
        logger.info("Loading embedding model: %s", model_name)
        self.model = SentenceTransformer(model_name)
        self.dim = EMBEDDING_DIM
        self.use_cache = use_cache
        self.cache_path = cache_path
        self._cache: dict[str, np.ndarray] = {}

        if use_cache:
            self._load_cache()

    # ── cache helpers ──────────────────────────────────────────────────────────

    def _load_cache(self) -> None:
        if self.cache_path.exists():
            with open(self.cache_path, "rb") as f:
                self._cache = pickle.load(f)
            logger.info("Loaded %d cached embeddings", len(self._cache))

    def _save_cache(self) -> None:
        with open(self.cache_path, "wb") as f:
            pickle.dump(self._cache, f)
        logger.debug("Cache saved (%d entries)", len(self._cache))

    @staticmethod
    def _key(text: str) -> str:
        return hashlib.sha256(text.encode()).hexdigest()

    # ── public API ─────────────────────────────────────────────────────────────

    def embed_query(self, text: str) -> np.ndarray:
        """
        Encode a single query string.
        Returns L2-normalised vector of shape (dim,).
        """
        k = self._key(text)
        if self.use_cache and k in self._cache:
            return self._cache[k]

        vec = self.model.encode(
            [text],
            normalize_embeddings=True,   # cosine sim via dot product
            show_progress_bar=False,
        )[0].astype(np.float32)

        if self.use_cache:
            self._cache[k] = vec
        return vec

    def embed_documents(self, texts: List[str], batch_size: int = 64) -> np.ndarray:
        """
        Encode a list of documents in batches.
        Returns array of shape (N, dim), L2-normalised.
        Texts already in cache are skipped.
        """
        keys = [self._key(t) for t in texts]
        miss_idx = [i for i, k in enumerate(keys) if k not in self._cache]

        if miss_idx:
            miss_texts = [texts[i] for i in miss_idx]
            logger.info("Encoding %d new documents (batch_size=%d)…", len(miss_texts), batch_size)
            vecs = self.model.encode(
                miss_texts,
                batch_size=batch_size,
                normalize_embeddings=True,
                show_progress_bar=True,
            ).astype(np.float32)

            for i, vec in zip(miss_idx, vecs):
                self._cache[keys[i]] = vec

            if self.use_cache:
                self._save_cache()

        return np.vstack([self._cache[k] for k in keys])


# ── Module-level singleton ─────────────────────────────────────────────────────
# Import this anywhere: `from utils.embedder import embedder`
embedder = Embedder()
