"""
evaluation.py - Evaluation metrics for semantic search systems.

Metrics implemented:
  - Precision@K  : fraction of top-K results that are relevant
  - Recall@K     : fraction of all relevant docs captured in top-K
  - Average Precision (AP) and Mean Average Precision (MAP)
  - Mean Reciprocal Rank (MRR)

Usage
-----
Run as a script for a built-in smoke test:
    python -m utils.evaluation

Or import and use programmatically:
    from utils.evaluation import evaluate_retrieval
    metrics = evaluate_retrieval(queries, relevant_ids_per_query, search_fn, k=5)
"""

import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Set, Tuple

import numpy as np

# Make top-level package importable when run as a script
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from utils.logger import get_logger

logger = get_logger(__name__)


# ── Core metric functions ──────────────────────────────────────────────────────

def precision_at_k(retrieved: List[str], relevant: Set[str], k: int) -> float:
    """
    Precision@K = |retrieved[:K] ∩ relevant| / K

    Answers: "Of the K results I returned, what fraction were correct?"
    """
    retrieved_k = retrieved[:k]
    if not retrieved_k:
        return 0.0
    hits = sum(1 for doc_id in retrieved_k if doc_id in relevant)
    return hits / k


def recall_at_k(retrieved: List[str], relevant: Set[str], k: int) -> float:
    """
    Recall@K = |retrieved[:K] ∩ relevant| / |relevant|

    Answers: "Of all the correct answers, what fraction did I find in top-K?"
    """
    if not relevant:
        return 0.0
    retrieved_k = retrieved[:k]
    hits = sum(1 for doc_id in retrieved_k if doc_id in relevant)
    return hits / len(relevant)


def average_precision(retrieved: List[str], relevant: Set[str]) -> float:
    """
    Average Precision = mean of Precision@k for each position k where
    the retrieved doc is relevant.

    Rewards systems that place relevant docs at higher ranks.
    """
    if not relevant:
        return 0.0
    score = 0.0
    num_hits = 0
    for i, doc_id in enumerate(retrieved):
        if doc_id in relevant:
            num_hits += 1
            score += num_hits / (i + 1)
    return score / len(relevant)


def reciprocal_rank(retrieved: List[str], relevant: Set[str]) -> float:
    """
    Reciprocal Rank = 1 / rank of first relevant result.
    Returns 0 if no relevant doc found.
    """
    for i, doc_id in enumerate(retrieved):
        if doc_id in relevant:
            return 1.0 / (i + 1)
    return 0.0


# ── Batch evaluation ───────────────────────────────────────────────────────────

def evaluate_retrieval(
    queries: List[str],
    relevant_ids: List[Set[str]],
    search_fn: Callable[[str, int], List[str]],
    k: int = 5,
) -> Dict[str, float]:
    """
    Evaluate a retrieval system over a set of queries.

    Parameters
    ----------
    queries      : list of query strings
    relevant_ids : list of sets of relevant document IDs per query
    search_fn    : function(query, k) → list of retrieved doc IDs (ranked)
    k            : cutoff for Precision@K and Recall@K

    Returns
    -------
    dict with mean Precision@K, Recall@K, MAP, MRR, and latency_ms
    """
    assert len(queries) == len(relevant_ids)

    precisions, recalls, aps, rrs, latencies = [], [], [], [], []

    for query, relevant in zip(queries, relevant_ids):
        t0 = time.perf_counter()
        retrieved = search_fn(query, k * 2)         # fetch extra for AP
        latency = (time.perf_counter() - t0) * 1000  # ms

        precisions.append(precision_at_k(retrieved, relevant, k))
        recalls.append(recall_at_k(retrieved, relevant, k))
        aps.append(average_precision(retrieved, relevant))
        rrs.append(reciprocal_rank(retrieved, relevant))
        latencies.append(latency)

    metrics = {
        f"Precision@{k}": float(np.mean(precisions)),
        f"Recall@{k}":    float(np.mean(recalls)),
        "MAP":            float(np.mean(aps)),
        "MRR":            float(np.mean(rrs)),
        "latency_ms_mean": float(np.mean(latencies)),
        "latency_ms_p95":  float(np.percentile(latencies, 95)),
    }
    return metrics


# ── Smoke test (run as script) ─────────────────────────────────────────────────

def _run_smoke_test() -> None:
    """
    Quick end-to-end evaluation using the indexed corpus.
    Requires the index to be populated first (POST /index/sample or run setup.py).
    """
    from utils.embedder import embedder
    from utils.faiss_index import faiss_index

    if faiss_index.size == 0:
        logger.error("Index is empty. Run setup.py first.")
        sys.exit(1)

    # Build a small eval set from the indexed metadata
    # Ground truth: docs whose topic matches a keyword in the query
    sample_meta = list(faiss_index.metadata.values())[:500]

    topic_to_ids: Dict[str, Set[str]] = {}
    for m in sample_meta:
        t = m.get("topic", "unknown")
        topic_to_ids.setdefault(t, set()).add(m["id"])

    queries = []
    relevant_ids = []
    topic_query_map = {
        "machine_learning": "how does gradient descent work in neural networks",
        "databases":        "what is the difference between SQL and NoSQL databases",
        "cloud_computing":  "how does kubernetes orchestrate containers",
        "security":         "explain oauth2 and jwt token authentication",
        "data_science":     "how do you evaluate machine learning model performance",
    }

    for topic, query in topic_query_map.items():
        if topic in topic_to_ids:
            queries.append(query)
            relevant_ids.append(topic_to_ids[topic])

    if not queries:
        logger.error("No matching topics found in index.")
        sys.exit(1)

    def search_fn(query: str, k: int) -> List[str]:
        vec = embedder.embed_query(query)
        hits = faiss_index.search(vec, top_k=k)
        return [meta.get("id", str(idx)) for idx, _, meta in hits]

    logger.info("Evaluating on %d queries, K=5…", len(queries))
    metrics = evaluate_retrieval(queries, relevant_ids, search_fn, k=5)

    print("\n" + "=" * 50)
    print("  EVALUATION RESULTS")
    print("=" * 50)
    for name, value in metrics.items():
        print(f"  {name:<25} {value:.4f}")
    print("=" * 50)
    print(
        "\nInterpretation:"
        "\n  Precision@5  — of the top-5 results, what fraction are truly relevant"
        "\n  Recall@5     — what fraction of all relevant docs are in top-5"
        "\n  MAP          — mean average precision (ranking quality)"
        "\n  MRR          — how highly the first correct result is ranked"
    )


if __name__ == "__main__":
    _run_smoke_test()
