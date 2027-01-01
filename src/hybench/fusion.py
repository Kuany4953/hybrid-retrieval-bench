"""Reciprocal Rank Fusion.

    RRF(d) = sum over retrievers of  1 / (k + rank(d))

Fusion happens over *ranks*, never scores, and that is the point. BM25 scores
are unbounded sums of IDF weights; cosine similarities sit in [-1, 1]. Adding
them directly would let whichever scale happens to be larger dominate, and
normalising them introduces a tuning knob per corpus. Ranks are comparable by
construction, so the fusion needs no calibration between retrievers.

``k`` damps the influence of top ranks. At the conventional 60, the gap
between rank 1 and rank 2 is small, so a document must place well across
several retrievers rather than winning one of them outright.
"""

from __future__ import annotations

from hybench.retrieval import Hit, Retriever

RRF_K_DEFAULT = 60


def reciprocal_rank_fusion(
    rankings: list[list[Hit]],
    k: int,
    rrf_k: int = RRF_K_DEFAULT,
    weights: list[float] | None = None,
) -> list[Hit]:
    """Fuse several ranked lists into one.

    Args:
        rankings: One ranked list per retriever, best first.
        k: How many fused results to return.
        rrf_k: Rank damping constant.
        weights: Per-retriever multipliers, defaulting to equal weight.
            Equal weighting is the textbook form and it is not always the
            right one: when one component is clearly stronger, giving the
            weaker an equal vote pulls good documents down the list.

    Returns:
        The fused top ``k``, scored by weighted summed reciprocal rank.
    """
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")
    if rrf_k <= 0:
        raise ValueError(f"rrf_k must be positive, got {rrf_k}")
    if not rankings:
        raise ValueError("fusion needs at least one ranking")

    if weights is None:
        weights = [1.0] * len(rankings)
    if len(weights) != len(rankings):
        raise ValueError(f"got {len(weights)} weights for {len(rankings)} rankings")
    if any(w < 0 for w in weights):
        raise ValueError("weights must be non-negative")

    fused: dict[str, float] = {}
    for ranking, weight in zip(rankings, weights, strict=True):
        for rank, hit in enumerate(ranking, start=1):
            fused[hit.doc_id] = fused.get(hit.doc_id, 0.0) + weight / (rrf_k + rank)

    ordered = sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))
    return [Hit(doc_id=doc_id, score=score) for doc_id, score in ordered[:k]]


class HybridRetriever:
    """Runs several retrievers and fuses their rankings."""

    def __init__(
        self,
        retrievers: list[Retriever],
        rrf_k: int = RRF_K_DEFAULT,
        depth: int = 100,
        weights: list[float] | None = None,
        label: str | None = None,
    ) -> None:
        """
        Args:
            retrievers: Components to fuse.
            rrf_k: Rank damping constant.
            depth: How deep to read each component before fusing. Fusing only
                the top 10 of each would discard documents that rank modestly
                everywhere, which are exactly the ones fusion should promote.
            weights: Per-retriever multipliers; equal weight by default.
            label: Overrides the reported name, so several weightings can
                appear side by side in one results table.
        """
        if not retrievers:
            raise ValueError("hybrid retrieval needs at least one component")
        if depth <= 0:
            raise ValueError(f"depth must be positive, got {depth}")
        if weights is not None and len(weights) != len(retrievers):
            raise ValueError(f"got {len(weights)} weights for {len(retrievers)} retrievers")
        self._retrievers = retrievers
        self._rrf_k = rrf_k
        self._depth = depth
        self._weights = weights
        self._label = label

    @property
    def name(self) -> str:
        """Short identifier used in result tables."""
        return self._label or "hybrid-rrf"

    def search(self, query: str, k: int) -> list[Hit]:
        """Fuse the component rankings for ``query``."""
        rankings = [r.search(query, max(self._depth, k)) for r in self._retrievers]
        return reciprocal_rank_fusion(
            rankings, k=k, rrf_k=self._rrf_k, weights=self._weights
        )
