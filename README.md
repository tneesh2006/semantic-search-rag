# VectorMind — Embedding-Based Semantic Search with RAG

> A production-ready semantic search and Retrieval-Augmented Generation (RAG) system built with SentenceTransformers, FAISS, and FastAPI. 
## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                         CLIENT (Browser)                        │
│              HTML/CSS/JS frontend with live search UI           │
└───────────────────────────┬─────────────────────────────────────┘
                            │  HTTP (REST JSON)
                            ▼
┌─────────────────────────────────────────────────────────────────┐
│                    FastAPI Backend (Python)                      │
│                                                                 │
│  POST /index        POST /search        POST /rag               │
│       │                  │                   │                  │
│       ▼                  ▼                   ▼                  │
│  ┌─────────┐       ┌──────────┐       ┌────────────┐            │
│  │ Embedder│       │  Embedder│       │  Embedder  │            │
│  │(encode) │       │ (encode) │       │  (encode)  │            │
│  └────┬────┘       └────┬─────┘       └─────┬──────┘            │
│       │                 │                   │                   │
│       ▼                 ▼                   ▼                   │
│  ┌──────────┐      ┌──────────┐      ┌──────────┐               │
│  │  FAISS   │      │  FAISS   │      │  FAISS   │               │
│  │  Index   │      │ Search   │      │ Search   │               │
│  │  (add)   │      │ top-K    │      │ top-K    │               │
│  └──────────┘      └──────────┘      └────┬─────┘               │
│                                           │                     │
│                                           ▼                     │
│                                    ┌────────────┐               │
│                                    │ LLM (mock  │               │
│                                    │ or OpenAI) │               │
│                                    └────────────┘               │
│                                                                 │
│  Disk: data/indices/faiss.index + metadata.json                 │
│  Cache: data/cache/embeddings_cache.pkl                         │
└─────────────────────────────────────────────────────────────────┘

Embedding Model : all-MiniLM-L6-v2  (384-dim, SentenceTransformers)
Vector Index    : FAISS IndexFlatIP  (exact, cosine) /
                  FAISS IndexIVFFlat (approx, for 100K+ docs)
```

---

## Features

| Feature | Detail |
|---|---|
| Semantic search | Cosine similarity via FAISS + L2-normalised embeddings |
| RAG pipeline | Retrieve → context-stuff → generate answer |
| LLM backend | Mock extractive LLM (zero dependencies) or OpenAI GPT-3.5 |
| Embedding cache | SHA-256 keyed disk cache — never re-encode the same text |
| Scalable index | Switch `FAISS_INDEX_TYPE = "ivf"` in config for 100K+ docs |
| Metadata filtering | Filter results by `topic`, `source`, or any custom field |
| Evaluation | Precision@K, Recall@K, MAP, MRR — run in one command |
| Logging | Colour-coded structured logs across all modules |

---

## Project Structure

```
semantic-search-rag/
│
├── backend/
│   ├── __init__.py
│   ├── config.py        # All tuneable parameters
│   ├── main.py          # FastAPI app factory + static file serving
│   ├── models.py        # Pydantic v2 request/response schemas
│   └── routes.py        # API endpoint handlers
│
├── frontend/
│   └── index.html       # Single-file SPA (no build step)
│
├── data/
│   ├── __init__.py
│   ├── sample_loader.py # ag_news dataset loader + synthetic fallback
│   ├── indices/         # FAISS index files (auto-created)
│   └── cache/           # Embedding cache (auto-created)
│
├── utils/
│   ├── __init__.py
│   ├── embedder.py      # SentenceTransformer wrapper + cache
│   ├── faiss_index.py   # FAISS index lifecycle (Flat & IVF)
│   ├── rag.py           # RAG pipeline (mock + OpenAI)
│   ├── evaluation.py    # Precision@K, Recall@K, MAP, MRR
│   └── logger.py        # Coloured structured logger
│
├── setup.py             # One-command corpus setup script
├── requirements.txt
├── .env.example
└── README.md
```

---

## Setup Instructions

### 1. Clone / download the project

```bash
git clone <your-repo>
cd semantic-search-rag
```

### 2. Create a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment (optional)

```bash
cp .env.example .env
# Edit .env to add OPENAI_API_KEY if you want GPT-3.5 answers
```

### 5. Build the initial index

```bash
# Fast demo — 500 documents
python setup.py

# Full dataset — 10 000 documents
python setup.py --n 10000

# Reset and rebuild
python setup.py --n 1000 --reset
```

### 6. Start the API server

```bash
uvicorn backend.main:app --reload --port 8000
```

Open **http://localhost:8000** in your browser.

Swagger docs: **http://localhost:8000/docs**

---

## API Reference

### `GET /health`
```json
{"status":"ok","index_size":500,"model":"all-MiniLM-L6-v2","version":"1.0.0"}
```

### `POST /index`
```json
{
  "documents": [
    {"title": "Gradient Descent", "text": "...", "topic": "ml"},
    {"title": "Docker Basics",    "text": "...", "topic": "devops"}
  ],
  "reset": false
}
```

### `POST /index/sample?n=500&reset=true`
Seeds the index with built-in sample data. Great for quick demos.

### `POST /search`
```json
{
  "query": "how does attention mechanism work in transformers",
  "top_k": 5,
  "filters": {"topic": "machine_learning"}
}
```

### `POST /rag`
```json
{
  "query": "explain FAISS indexing strategies",
  "top_k": 3,
  "use_openai": false
}
```

---

## Example Queries

```
"how does gradient descent minimise the loss function"
"difference between SQL and NoSQL databases"
"what is kubernetes and how does it schedule pods"
"explain OAuth2 flow with JWT tokens"
"how to measure retrieval quality in search systems"
"what is product market fit and how do you measure it"
```

---

## Scalability Notes

| Scenario | Config | Performance |
|---|---|---|
| < 100K docs | `FAISS_INDEX_TYPE = "flat"` | Exact, ~1–10ms query |
| 100K–10M docs | `FAISS_INDEX_TYPE = "ivf"` | Approx, ~1–5ms query |
| 10M+ docs | FAISS + GPU or Weaviate/Pinecone | Production systems |

To switch to IVF: edit `backend/config.py`:
```python
FAISS_INDEX_TYPE = "ivf"
IVF_NLIST = 256    # more cells = faster search, lower recall
IVF_NPROBE = 20    # more probes = higher recall, slower search
```
Then rebuild: `python setup.py --reset --n 100000`

---

## Evaluation

```bash
# Run after setup.py
python -m utils.evaluation
```

Sample output:
```
==================================================
  EVALUATION RESULTS
==================================================
  Precision@5              0.7200
  Recall@5                 0.5890
  MAP                      0.6341
  MRR                      0.8200
  latency_ms_mean          8.4300
  latency_ms_p95           14.2100
==================================================
```

---



## Tech Stack

| Layer | Technology |
|---|---|
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` |
| Vector DB | FAISS (IndexFlatIP / IndexIVFFlat) |
| Backend | FastAPI + Uvicorn |
| LLM | OpenAI GPT-3.5-turbo / mock extractive |
| Data | HuggingFace ag_news / synthetic generator |
| Validation | Pydantic v2 |
| Frontend | Vanilla HTML/CSS/JS (zero dependencies) |
| Evaluation | NumPy + custom Precision@K, MAP, MRR |
