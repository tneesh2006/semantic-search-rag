"""
main.py - FastAPI application factory.

Run with:
    uvicorn backend.main:app --reload --port 8000
"""
from dotenv import load_dotenv
import os

load_dotenv()
import os
print("API KEY:", os.getenv("OPENAI_API_KEY"))
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pathlib import Path

from backend.routes import router
from utils.logger import get_logger

logger = get_logger(__name__)

# ── App ────────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Semantic Search & RAG API",
    description=(
        "Embedding-based semantic search powered by SentenceTransformers + FAISS, "
        "with a Retrieval-Augmented Generation pipeline."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

# ── CORS (allow the bundled frontend + local dev) ──────────────────────────────

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],          # tighten in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── API routes ─────────────────────────────────────────────────────────────────

app.include_router(router, prefix="")

# ── Serve static frontend ──────────────────────────────────────────────────────

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"

if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    async def serve_frontend():
        return FileResponse(str(FRONTEND_DIR / "index.html"))

# ── Startup / shutdown ─────────────────────────────────────────────────────────

@app.on_event("startup")
async def startup_event():
    logger.info("🚀  Semantic Search RAG API is up!")
    logger.info("📖  Swagger docs: http://localhost:8000/docs")
    logger.info("🔍  Frontend:     http://localhost:8000/")
