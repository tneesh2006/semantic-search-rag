"""
setup.py - One-command setup: download data, generate embeddings, build FAISS index.

Usage:
    python setup.py              # index 500 documents (fast demo)
    python setup.py --n 10000   # index 10 K documents
    python setup.py --reset     # wipe existing index first
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data.sample_loader import load_sample_corpus
from utils.embedder import embedder
from utils.faiss_index import faiss_index
from utils.logger import get_logger

logger = get_logger("setup")


def main():
    parser = argparse.ArgumentParser(description="Build FAISS index from sample corpus")
    parser.add_argument("--n",     type=int, default=500, help="Number of documents")
    parser.add_argument("--reset", action="store_true",   help="Wipe existing index")
    args = parser.parse_args()

    if args.reset:
        logger.info("Resetting index…")
        faiss_index.reset()

    logger.info("Loading corpus (%d docs)…", args.n)
    docs = load_sample_corpus(args.n)

    logger.info("Generating embeddings…")
    texts = [d["text"] for d in docs]
    vectors = embedder.embed_documents(texts)

    logger.info("Adding to FAISS index…")
    faiss_index.add(vectors, docs)
    faiss_index.save()

    logger.info("✅  Done! Index size: %d", faiss_index.size)
    logger.info("Now run: uvicorn backend.main:app --reload --port 8000")


if __name__ == "__main__":
    main()
