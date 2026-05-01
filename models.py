"""
models.py - Pydantic v2 schemas for all API request and response bodies.
These are the single source of truth for the API contract.
"""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


# ── /index ─────────────────────────────────────────────────────────────────────

class Document(BaseModel):
    """A single document to be indexed."""
    id:     Optional[str] = None
    title:  str
    text:   str
    source: Optional[str] = "user"
    topic:  Optional[str] = None
    metadata: Optional[Dict[str, Any]] = Field(default_factory=dict)


class IndexRequest(BaseModel):
    documents: List[Document]
    reset: bool = Field(
        default=False,
        description="Wipe existing index before indexing new documents.",
    )


class IndexResponse(BaseModel):
    indexed: int
    total:   int
    message: str


# ── /search ────────────────────────────────────────────────────────────────────

class SearchRequest(BaseModel):
    query:   str   = Field(..., min_length=1, max_length=1000)
    top_k:   int   = Field(default=5, ge=1, le=50)
    filters: Optional[Dict[str, Any]] = None


class SearchResult(BaseModel):
    id:     str
    title:  str
    text:   str
    score:  float = Field(description="Cosine similarity score (0–1)")
    source: Optional[str] = None
    topic:  Optional[str] = None


class SearchResponse(BaseModel):
    query:   str
    results: List[SearchResult]
    total:   int


# ── /rag ───────────────────────────────────────────────────────────────────────

class RAGRequest(BaseModel):
    query:       str   = Field(..., min_length=1, max_length=1000)
    top_k:       int   = Field(default=3, ge=1, le=10)
    use_openai:  bool  = False   # set True to call GPT-3.5


class RAGResponse(BaseModel):
    query:       str
    answer:      str
    sources:     List[SearchResult]
    llm_used:    str


# ── /health ────────────────────────────────────────────────────────────────────

class HealthResponse(BaseModel):
    status:      str
    index_size:  int
    model:       str
    version:     str = "1.0.0"
