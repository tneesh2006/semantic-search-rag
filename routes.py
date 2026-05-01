"""
routes.py - FastAPI router containing all endpoint handlers.

Endpoints
---------
  GET  /health          → system status
  POST /index           → ingest and index documents
  POST /search          → semantic search
  POST /rag             → retrieval-augmented generation
  POST /index/sample    → load and index the built-in sample corpus (dev helper)
"""

import uuid
from typing import Optional

from fastapi import APIRouter, HTTPException, Query

from backend.config import DEFAULT_TOP_K, EMBEDDING_MODEL
from backend.models import (
    Document, HealthResponse, IndexRequest, IndexResponse,
    RAGRequest, RAGResponse, SearchRequest, SearchResponse, SearchResult,
)
from utils.embedder import embedder
from utils.faiss_index import faiss_index
from utils.logger import get_logger
from utils.rag import RetrievedDoc, generate_rag_answer

logger = get_logger(__name__)
router = APIRouter()


# ── helpers ───────────────────────────────────────────────────────────────────

def _build_search_result(idx: int, score: float, meta: dict) -> SearchResult:
    return SearchResult(
        id=meta.get("id", str(idx)),
        title=meta.get("title", "Untitled"),
        text=meta.get("text", ""),
        score=round(score, 4),
        source=meta.get("source"),
        topic=meta.get("topic"),
    )


# ── GET /health ────────────────────────────────────────────────────────────────

@router.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check():
    """Returns system status and index statistics."""
    return HealthResponse(
        status="ok",
        index_size=faiss_index.size,
        model=EMBEDDING_MODEL,
    )


# ── POST /index ────────────────────────────────────────────────────────────────

@router.post("/index", response_model=IndexResponse, tags=["Indexing"])
async def index_documents(request: IndexRequest):
    """
    Index a list of documents.

    - Generates embeddings in batches (64 docs/batch by default)
    - Stores vectors in FAISS and metadata in a parallel dict
    - Persists the index to disk after every call
    - Set `reset=true` to wipe the existing index first
    """
    if not request.documents:
        raise HTTPException(status_code=400, detail="Document list is empty.")

    if request.reset:
        logger.info("Reset requested — clearing existing index")
        faiss_index.reset()

    texts = [doc.text for doc in request.documents]
    vectors = embedder.embed_documents(texts)

    meta_list = [
        {
            "id":     doc.id or str(uuid.uuid4()),
            "title":  doc.title,
            "text":   doc.text,
            "source": doc.source,
            "topic":  doc.topic,
            **(doc.metadata or {}),
        }
        for doc in request.documents
    ]

    faiss_index.add(vectors, meta_list)
    faiss_index.save()

    return IndexResponse(
        indexed=len(request.documents),
        total=faiss_index.size,
        message=f"Successfully indexed {len(request.documents)} documents.",
    )


# ── POST /index/sample ─────────────────────────────────────────────────────────

@router.post("/index/sample", response_model=IndexResponse, tags=["Indexing"])
async def index_sample_corpus(
    n: int = Query(default=500, ge=10, le=10_000,
                   description="Number of sample documents to index"),
    reset: bool = Query(default=True),
):
    """
    Load and index a built-in sample corpus (ag_news or synthetic fallback).
    Useful for a quick demo without preparing your own dataset.
    """
    from data.sample_loader import load_sample_corpus

    if reset:
        faiss_index.reset()

    docs = load_sample_corpus(n)
    texts = [d["text"] for d in docs]
    vectors = embedder.embed_documents(texts)
    faiss_index.add(vectors, docs)
    faiss_index.save()

    return IndexResponse(
        indexed=len(docs),
        total=faiss_index.size,
        message=f"Sample corpus indexed ({len(docs)} docs).",
    )


# ── POST /search ───────────────────────────────────────────────────────────────

@router.post("/search", response_model=SearchResponse, tags=["Search"])
async def semantic_search(request: SearchRequest):
    """
    Perform semantic search using FAISS.

    Returns the top-K most similar documents with cosine similarity scores.
    Optionally filter results by metadata fields (e.g. `{"topic": "machine_learning"}`).
    """
    if faiss_index.size == 0:
        raise HTTPException(
            status_code=400,
            detail="Index is empty. POST to /index or /index/sample first.",
        )

    query_vec = embedder.embed_query(request.query)
    hits = faiss_index.search_with_filter(
        query_vec, top_k=request.top_k, filters=request.filters
    )

    results = [_build_search_result(idx, score, meta) for idx, score, meta in hits]
    return SearchResponse(query=request.query, results=results, total=len(results))


# ── POST /rag ──────────────────────────────────────────────────────────────────

@router.post("/rag", response_model=RAGResponse, tags=["RAG"])
async def rag_query(request: RAGRequest):
    """
    Retrieval-Augmented Generation pipeline.

    1. Embed the query
    2. Retrieve top-K documents from FAISS
    3. Pass them as context to an LLM (mock or OpenAI)
    4. Return the generated answer along with source documents
    """
    if faiss_index.size == 0:
        raise HTTPException(
            status_code=400,
            detail="Index is empty. POST to /index or /index/sample first.",
        )

    query_vec = embedder.embed_query(request.query)
    hits = faiss_index.search(query_vec, top_k=request.top_k)

    context_docs = [
        RetrievedDoc(text=meta.get("text", ""), score=score, metadata=meta)
        for _, score, meta in hits
    ]

    answer = generate_rag_answer(
        query=request.query,
        context_docs=context_docs,
        use_openai=request.use_openai,
    )

    sources = [_build_search_result(idx, score, meta) for idx, score, meta in hits]
    llm_label = "openai/gpt-3.5-turbo" if request.use_openai else "mock (extractive)"

    return RAGResponse(
        query=request.query,
        answer=answer,
        sources=sources,
        llm_used=llm_label,
    )
