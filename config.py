"""
config.py - Centralized configuration for the Semantic Search RAG system.
All tunable parameters live here — change once, applies everywhere.
"""

from pathlib import Path
import os
from dotenv import load_dotenv

load_dotenv()

# ─── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR   = Path(__file__).resolve().parent.parent
DATA_DIR   = BASE_DIR / "data"
INDEX_DIR  = BASE_DIR / "data" / "indices"
CACHE_DIR  = BASE_DIR / "data" / "cache"

for d in [DATA_DIR, INDEX_DIR, CACHE_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ─── Embedding model ──────────────────────────────────────────────────────────
EMBEDDING_MODEL   = "all-MiniLM-L6-v2"   # 384-dim, fast, high quality
EMBEDDING_DIM     = 384

# ─── FAISS settings ───────────────────────────────────────────────────────────
# IndexFlatL2  → exact search, O(n) per query — fine up to ~100 K docs
# IndexIVFFlat → approximate search, O(sqrt(n)) — use for 100 K+ docs
FAISS_INDEX_TYPE  = "flat"   # "flat" | "ivf"
IVF_NLIST        = 100       # number of Voronoi cells (IVF only)
IVF_NPROBE       = 10        # cells to visit at query time (IVF only)
#   Trade-off: higher nprobe → higher recall, higher latency

INDEX_PATH        = INDEX_DIR / "faiss.index"
METADATA_PATH     = INDEX_DIR / "metadata.json"
CACHE_PATH        = CACHE_DIR / "embeddings_cache.pkl"

# ─── Search defaults ──────────────────────────────────────────────────────────
DEFAULT_TOP_K     = 5
MAX_TOP_K         = 50

# ─── RAG settings ─────────────────────────────────────────────────────────────
RAG_CONTEXT_DOCS  = 3          # how many docs to send to the LLM
RAG_MAX_TOKENS    = 512
OPENAI_API_KEY    = os.getenv("OPENAI_API_KEY", "")   # optional; mock used when absent
LLM_MODEL         = "gpt-3.5-turbo"

# ─── Logging ──────────────────────────────────────────────────────────────────
LOG_LEVEL         = "INFO"
