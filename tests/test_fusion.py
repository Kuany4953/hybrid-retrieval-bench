"""Tests for reciprocal rank fusion."""

from __future__ import annotations

import pytest

from hybench.fusion import HybridRetriever, reciprocal_rank_fusion
from hybench.retrieval import Hit


def ranking(*doc_ids: str) -> list[Hit]:
    """A ranked list with arbitrary descending scores."""
    return [Hit(doc_id=d, score=100.0 - i) for i, d in enumerate(doc_ids)]


class _FakeRetriever:
    def __init__(self, name: str, order: list[str]) -> None:
        self._name = name
        self._order = order

    @property
    def name(self) -> str:
        return self._name

    def search(self, query: str, k: int) -> list[Hit]:
        return ranking(*self._order)[:k]


class TestRrf:
    def test_single_ranking_preserves_order(self) -> None:
        fused = reciprocal_rank_fusion([ranking("a", "b", "c")], k=3)
        assert [h.doc_id for h in fused] == ["a", "b", "c"]

    def test_agreement_promotes_a_document(self) -> None:
        fused = reciprocal_rank_fusion(
            [ranking("a", "b", "c"), ranking("a", "c", "b")], k=3
        )
        assert fused[0].doc_id == "a"

    def test_consistent_runner_up_beats_a_one_list_winner(self) -> None:
        # "b" is second everywhere; "a" and "x" each win one list only.
        fused = reciprocal_rank_fusion(
            [ranking("a", "b", "z"), ranking("x", "b", "y"), ranking("w", "b", "v")], k=3
        )
        assert fused[0].doc_id == "b"

    def test_ignores_score_scale(self) -> None:
        # Fusion reads ranks, so inflating one retriever's scores changes
        # nothing. Summing raw scores would let it dominate.
        wild = [Hit("a", 1e9), Hit("b", 5e8)]
        tame = [Hit("b", 0.02), Hit("a", 0.01)]
        assert reciprocal_rank_fusion([wild, tame], k=2)[0].doc_id == "a"

    def test_larger_rrf_k_flattens_rank_influence(self) -> None:
        lists = [ranking("a", "b"), ranking("b", "a")]
        tight = reciprocal_rank_fusion(lists, k=2, rrf_k=1)
        loose = reciprocal_rank_fusion(lists, k=2, rrf_k=1000)
        assert abs(tight[0].score - tight[1].score) >= abs(loose[0].score - loose[1].score)

    def test_deduplicates_across_rankings(self) -> None:
        fused = reciprocal_rank_fusion([ranking("a", "b"), ranking("a", "b")], k=10)
        assert len(fused) == 2

    @pytest.mark.parametrize(("k", "rrf_k"), [(0, 60), (-1, 60), (3, 0), (3, -5)])
    def test_rejects_bad_parameters(self, k: int, rrf_k: int) -> None:
        with pytest.raises(ValueError, match="must be positive"):
            reciprocal_rank_fusion([ranking("a")], k=k, rrf_k=rrf_k)

    def test_rejects_no_rankings(self) -> None:
        with pytest.raises(ValueError, match="at least one ranking"):
            reciprocal_rank_fusion([], k=3)


class TestWeighting:
    def test_zero_weight_silences_a_retriever(self) -> None:
        strong = ranking("a", "b")
        ignored = ranking("z", "y")
        fused = reciprocal_rank_fusion([ignored, strong], k=2, weights=[0.0, 1.0])
        assert [h.doc_id for h in fused] == ["a", "b"]

    def test_down_weighting_favours_the_stronger_component(self) -> None:
        # Equal weight lets the weaker list pull its winner to the top;
        # down-weighting it restores the stronger list's ordering.
        weak = ranking("w", "a")
        strong = ranking("a", "w")
        equal = reciprocal_rank_fusion([weak, strong], k=2)
        tilted = reciprocal_rank_fusion([weak, strong], k=2, weights=[0.2, 1.0])
        assert tilted[0].doc_id == "a"
        assert equal[0].score != tilted[0].score

    def test_default_is_equal_weight(self) -> None:
        lists = [ranking("a", "b"), ranking("b", "a")]
        assert reciprocal_rank_fusion(lists, k=2) == reciprocal_rank_fusion(
            lists, k=2, weights=[1.0, 1.0]
        )

    def test_rejects_wrong_number_of_weights(self) -> None:
        with pytest.raises(ValueError, match="weights for"):
            reciprocal_rank_fusion([ranking("a"), ranking("b")], k=2, weights=[1.0])

    def test_rejects_negative_weights(self) -> None:
        with pytest.raises(ValueError, match="non-negative"):
            reciprocal_rank_fusion([ranking("a")], k=1, weights=[-1.0])


class TestHybridRetriever:
    def test_fuses_its_components(self) -> None:
        hybrid = HybridRetriever(
            [_FakeRetriever("x", ["a", "b", "c"]), _FakeRetriever("y", ["a", "c", "b"])]
        )
        assert hybrid.search("anything", 3)[0].doc_id == "a"

    def test_has_a_name(self) -> None:
        assert HybridRetriever([_FakeRetriever("x", ["a"])]).name == "hybrid-rrf"

    def test_rejects_no_components(self) -> None:
        with pytest.raises(ValueError, match="at least one component"):
            HybridRetriever([])

    def test_rejects_bad_depth(self) -> None:
        with pytest.raises(ValueError, match="depth must be positive"):
            HybridRetriever([_FakeRetriever("x", ["a"])], depth=0)

    def test_accepts_weights(self) -> None:
        hybrid = HybridRetriever(
            [_FakeRetriever("w", ["w", "a"]), _FakeRetriever("s", ["a", "w"])],
            weights=[0.2, 1.0],
        )
        assert hybrid.search("q", 2)[0].doc_id == "a"

    def test_rejects_mismatched_weights(self) -> None:
        with pytest.raises(ValueError, match="weights for"):
            HybridRetriever([_FakeRetriever("x", ["a"])], weights=[1.0, 1.0])

    def test_label_overrides_name(self) -> None:
        hybrid = HybridRetriever([_FakeRetriever("x", ["a"])], label="hybrid-w0.2")
        assert hybrid.name == "hybrid-w0.2"

    def test_reads_deeper_than_it_returns(self) -> None:
        # Fusing only the top k would discard documents that rank modestly
        # in every list, which fusion exists to promote.
        deep = _FakeRetriever("x", [f"d{i}" for i in range(100)])
        assert len(HybridRetriever([deep], depth=50).search("q", 5)) == 5
