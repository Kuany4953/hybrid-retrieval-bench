"""Tests for the ranking metrics."""

from __future__ import annotations

import math

import pytest

from hybench.metrics import dcg, evaluate, mrr_at_k, ndcg_at_k, recall_at_k
from hybench.retrieval import Hit


def hits(*doc_ids: str) -> list[Hit]:
    """Build a ranking, highest score first."""
    return [Hit(doc_id=d, score=1.0 / (i + 1)) for i, d in enumerate(doc_ids)]


class TestDcg:
    def test_first_position_is_undiscounted(self) -> None:
        assert dcg([1]) == 1.0

    def test_second_position_is_discounted(self) -> None:
        assert dcg([0, 1]) == pytest.approx(1 / math.log2(3))

    def test_empty(self) -> None:
        assert dcg([]) == 0.0


class TestNdcg:
    def test_perfect_ranking_scores_one(self) -> None:
        assert ndcg_at_k(hits("a", "b", "c"), {"a", "b"}, 10) == pytest.approx(1.0)

    def test_relevant_last_scores_less(self) -> None:
        assert ndcg_at_k(hits("x", "y", "a"), {"a"}, 10) < 1.0

    def test_nothing_relevant_scores_zero(self) -> None:
        assert ndcg_at_k(hits("x", "y"), {"a"}, 10) == 0.0

    def test_no_judgments_scores_zero(self) -> None:
        assert ndcg_at_k(hits("a"), set(), 10) == 0.0

    def test_respects_cutoff(self) -> None:
        # The relevant document sits at rank 3, outside k=2.
        assert ndcg_at_k(hits("x", "y", "a"), {"a"}, 2) == 0.0

    def test_rejects_bad_k(self) -> None:
        with pytest.raises(ValueError, match="k must be positive"):
            ndcg_at_k(hits("a"), {"a"}, 0)


class TestRecall:
    def test_finds_all(self) -> None:
        assert recall_at_k(hits("a", "b"), {"a", "b"}, 10) == 1.0

    def test_finds_half(self) -> None:
        assert recall_at_k(hits("a", "x"), {"a", "b"}, 10) == 0.5

    def test_respects_cutoff(self) -> None:
        assert recall_at_k(hits("x", "a"), {"a"}, 1) == 0.0

    def test_no_judgments(self) -> None:
        assert recall_at_k(hits("a"), set(), 10) == 0.0

    def test_rejects_bad_k(self) -> None:
        with pytest.raises(ValueError, match="k must be positive"):
            recall_at_k(hits("a"), {"a"}, -1)


class TestMrr:
    def test_rank_one(self) -> None:
        assert mrr_at_k(hits("a", "b"), {"a"}, 10) == 1.0

    def test_rank_three(self) -> None:
        assert mrr_at_k(hits("x", "y", "a"), {"a"}, 10) == pytest.approx(1 / 3)

    def test_absent(self) -> None:
        assert mrr_at_k(hits("x"), {"a"}, 10) == 0.0

    def test_respects_cutoff(self) -> None:
        assert mrr_at_k(hits("x", "a"), {"a"}, 1) == 0.0

    def test_rejects_bad_k(self) -> None:
        with pytest.raises(ValueError, match="k must be positive"):
            mrr_at_k(hits("a"), {"a"}, 0)


class TestEvaluate:
    def test_averages_across_queries(self) -> None:
        results = {"q1": hits("a"), "q2": hits("x", "b")}
        scores = evaluate(results, {"q1": {"a"}, "q2": {"b"}})
        assert scores.n_queries == 2
        assert 0.0 < scores.ndcg_at_10 < 1.0
        assert scores.recall_at_100 == 1.0

    def test_skips_unjudged_queries(self) -> None:
        results = {"q1": hits("a"), "q2": hits("x")}
        assert evaluate(results, {"q1": {"a"}, "q2": set()}).n_queries == 1

    def test_rejects_nothing_judged(self) -> None:
        with pytest.raises(ValueError, match="no judged queries"):
            evaluate({"q1": hits("a")}, {"q1": set()})
