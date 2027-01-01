"""Ranking metrics, computed against human relevance judgments.

Unjudged documents count as non-relevant, which is BEIR's convention. It
understates absolute scores for every system equally, so comparisons between
retrievers stay sound.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from hybench.retrieval import Hit


def dcg(gains: list[int]) -> float:
    """Discounted cumulative gain of a ranked gain list."""
    return sum(g / math.log2(i + 2) for i, g in enumerate(gains))


def ndcg_at_k(hits: list[Hit], relevant: set[str], k: int) -> float:
    """Normalised DCG at ``k`` under binary relevance.

    Returns 0.0 when nothing is relevant: a query with no judgments cannot
    distinguish a good ranking from a bad one.
    """
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")
    if not relevant:
        return 0.0
    gains = [1 if h.doc_id in relevant else 0 for h in hits[:k]]
    ideal = [1] * min(len(relevant), k)
    denominator = dcg(ideal)
    return dcg(gains) / denominator if denominator else 0.0


def recall_at_k(hits: list[Hit], relevant: set[str], k: int) -> float:
    """Share of relevant documents appearing in the top ``k``."""
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")
    if not relevant:
        return 0.0
    found = sum(1 for h in hits[:k] if h.doc_id in relevant)
    return found / len(relevant)


def mrr_at_k(hits: list[Hit], relevant: set[str], k: int) -> float:
    """Reciprocal rank of the first relevant document in the top ``k``."""
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")
    for rank, hit in enumerate(hits[:k], start=1):
        if hit.doc_id in relevant:
            return 1.0 / rank
    return 0.0


@dataclass(frozen=True, slots=True)
class Scores:
    """Mean metrics over a set of queries."""

    n_queries: int
    ndcg_at_10: float
    recall_at_100: float
    mrr_at_10: float


def evaluate(
    results: dict[str, list[Hit]],
    qrels: dict[str, set[str]],
) -> Scores:
    """Average the metrics over every query with judgments."""
    judged = [q for q in results if qrels.get(q)]
    if not judged:
        raise ValueError("no judged queries to evaluate")
    return Scores(
        n_queries=len(judged),
        ndcg_at_10=sum(ndcg_at_k(results[q], qrels[q], 10) for q in judged) / len(judged),
        recall_at_100=sum(recall_at_k(results[q], qrels[q], 100) for q in judged) / len(judged),
        mrr_at_10=sum(mrr_at_k(results[q], qrels[q], 10) for q in judged) / len(judged),
    )
