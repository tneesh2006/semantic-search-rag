"""
faiss_index.py - FAISS index lifecycle management.

Two index strategies (switchable via config.FAISS_INDEX_TYPE):

  IndexFlatL2  (flat)
    • Exact nearest-neighbour search
    • O(n·d) per query — fine for up to ~100 K docs on a modern CPU
    • No training required; add vectors straight away
    • Trade-off: scales poorly beyond 1 M docs

  IndexIVFFlat  (ivf)
    • Approximate nearest-neighbour via inverted file structure
    • O(nprobe · n/nlist · d) per query — huge speedup at scale
    • Requires a training pass before adding vectors
    • Trade-off: slight recall drop (controlled via nprobe)
    • nlist=100, nprobe=10 → ~10% of data scanned → ~10× faster than flat

Both indices use inner product (IP) distance because our embeddings are
L2-normalised, making IP == cosine similarity.
"""

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import faiss
import numpy as np

from backend.config import (
    EMBEDDING_DIM, FAISS_INDEX_TYPE,
    INDEX_PATH, IVF_NLIST, IVF_NPROBE, METADATA_PATH,
)
from utils.logger import get_logger

logger = get_logger(__name__)


class FAISSIndex:
    """
    Wraps a FAISS index together with a parallel metadata store.

    Each document vector has a corresponding metadata dict (title, text, source, …)
    keyed by its FAISS integer ID.
    """

    def __init__(
        self,
        index_type: str = FAISS_INDEX_TYPE,
        dim: int = EMBEDDING_DIM,
        index_path: Path = INDEX_PATH,
        metadata_path: Path = METADATA_PATH,
    ) -> None:
        self.dim = dim
        self.index_type = index_type
        self.index_path = index_path
        self.metadata_path = metadata_path
        self.metadata: Dict[int, dict] = {}
        self.index: Optional[faiss.Index] = None

        if index_path.exists() and metadata_path.exists():
            self.load()
        else:
            self._build_empty_index()

    # ── index construction ─────────────────────────────────────────────────────

    def _build_empty_index(self) -> None:
        """Create an untrained (or trained-ready) empty index."""
        if self.index_type == "flat":
            # Inner product on normalised vectors == cosine similarity
            self.index = faiss.IndexFlatIP(self.dim)
            logger.info("Built IndexFlatIP (exact search, dim=%d)", self.dim)

        elif self.index_type == "ivf":
            # IVF needs a quantiser first
            quantiser = faiss.IndexFlatIP(self.dim)
            self.index = faiss.IndexIVFFlat(
                quantiser, self.dim, IVF_NLIST, faiss.METRIC_INNER_PRODUCT
            )
            self.index.nprobe = IVF_NPROBE
            logger.info(
                "Built IndexIVFFlat (approx, nlist=%d, nprobe=%d)",
                IVF_NLIST, IVF_NPROBE,
            )
        else:
            raise ValueError(f"Unknown index_type: {self.index_type!r}")

    # ── add / search ──────────────────────────────────────────────────────────

    def add(self, vectors: np.ndarray, meta_list: List[dict]) -> None:
        """
        Add vectors and their metadata to the index.

        Parameters
        ----------
        vectors   : float32 array of shape (N, dim)
        meta_list : list of N metadata dicts
        """
        assert vectors.shape[0] == len(meta_list), "vectors/metadata length mismatch"
        vectors = vectors.astype(np.float32)

        # IVF must be trained before the first add
        if self.index_type == "ivf" and not self.index.is_trained:
            logger.info("Training IVF index on %d vectors…", len(vectors))
            self.index.train(vectors)

        start_id = self.index.ntotal
        self.index.add(vectors)

        for offset, meta in enumerate(meta_list):
            self.metadata[start_id + offset] = meta

        logger.info("Added %d vectors; index total = %d", len(vectors), self.index.ntotal)

    def search(
        self, query_vec: np.ndarray, top_k: int = 5
    ) -> List[Tuple[int, float, dict]]:
        """
        Search for the top-k nearest neighbours.

        Returns list of (faiss_id, score, metadata) tuples, sorted by score desc.
        Score is cosine similarity (0–1 range for normalised vectors).
        """
        if self.index.ntotal == 0:
            return []

        query = query_vec.astype(np.float32).reshape(1, -1)
        scores, ids = self.index.search(query, min(top_k, self.index.ntotal))

        results = []
        for score, idx in zip(scores[0], ids[0]):
            if idx == -1:           # FAISS padding for unfilled cells
                continue
            results.append((int(idx), float(score), self.metadata.get(int(idx), {})))
        return results

    # ── filtering helper ──────────────────────────────────────────────────────

    def search_with_filter(
        self,
        query_vec: np.ndarray,
        top_k: int = 5,
        filters: Optional[Dict] = None,
    ) -> List[Tuple[int, float, dict]]:
        """
        Post-search metadata filtering (simple equality match).

        Strategy: over-fetch (top_k * 10) then filter down.
        For large corpora a pre-filter via FAISS IDSelector is more efficient,
        but this approach keeps the code simple and readable.
        """
        candidates = self.search(query_vec, top_k=top_k * 10)
        if not filters:
            return candidates[:top_k]

        filtered = [
            (idx, score, meta)
            for idx, score, meta in candidates
            if all(meta.get(k) == v for k, v in filters.items())
        ]
        return filtered[:top_k]

    # ── persistence ───────────────────────────────────────────────────────────

    def save(self) -> None:
        faiss.write_index(self.index, str(self.index_path))
        with open(self.metadata_path, "w") as f:
            json.dump({str(k): v for k, v in self.metadata.items()}, f)
        logger.info("Index saved → %s", self.index_path)

    def load(self) -> None:
        self.index = faiss.read_index(str(self.index_path))
        with open(self.metadata_path) as f:
            raw = json.load(f)
        self.metadata = {int(k): v for k, v in raw.items()}
        if self.index_type == "ivf":
            self.index.nprobe = IVF_NPROBE
        logger.info("Index loaded (%d vectors)", self.index.ntotal)

    def reset(self) -> None:
        """Wipe the index and metadata (useful in tests)."""
        self._build_empty_index()
        self.metadata = {}
        if self.index_path.exists():
            self.index_path.unlink()
        if self.metadata_path.exists():
            self.metadata_path.unlink()
        logger.warning("Index reset — all data cleared")

    @property
    def size(self) -> int:
        return self.index.ntotal if self.index else 0


# ── module-level singleton ─────────────────────────────────────────────────────
faiss_index = FAISSIndex()
