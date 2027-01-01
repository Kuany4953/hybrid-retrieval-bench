"""Choose the fusion weight on the train split, then report it on test.

Equal-weight RRF loses to dense retrieval alone on this collection, which is
what happens when a clearly weaker component gets an equal vote. The fix is a
weight -- but a weight picked by looking at test scores is not a result, it is
a leak. SciFact ships a train split with its own judgments, so the sweep runs
there and the chosen weight is reported once, on test.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

from hybench.bm25 import BM25Retriever
from hybench.corpus import Collection, load_beir
from hybench.dense import DenseRetriever
from hybench.fusion import HybridRetriever
from hybench.metrics import evaluate
from hybench.retrieval import Retriever

WEIGHTS: tuple[float, ...] = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0, 1.5, 2.0)


@dataclass(frozen=True, slots=True)
class SweepPoint:
    """One BM25 weight and what it scored."""

    bm25_weight: float
    ndcg_at_10: float
    recall_at_100: float


def score(retriever: Retriever, collection: Collection, depth: int) -> tuple[float, float]:
    """Return nDCG@10 and Recall@100 over a collection."""
    results = {q.query_id: retriever.search(q.text, depth) for q in collection.queries}
    scores = evaluate(results, {q: collection.relevant(q) for q in results})
    return scores.ndcg_at_10, scores.recall_at_100


def main() -> int:
    """Sweep on train, report the winner on test."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/raw/extracted/scifact"))
    parser.add_argument("--index", type=Path, default=Path("data/qdrant"))
    parser.add_argument("--depth", type=int, default=100)
    args = parser.parse_args()

    train = load_beir(args.data, split="train")
    test = load_beir(args.data, split="test")
    print(f"train: {len(train.queries)} judged queries   test: {len(test.queries)}")

    sparse = BM25Retriever(train.documents)
    dense = DenseRetriever.open_local(args.index)

    print("\nsweeping BM25 weight on TRAIN (dense fixed at 1.0)")
    print(f"{'w_bm25':>7} {'nDCG@10':>9} {'R@100':>8}")
    print("-" * 26)
    sweep: list[SweepPoint] = []
    for weight in WEIGHTS:
        hybrid = HybridRetriever([sparse, dense], depth=args.depth, weights=[weight, 1.0])
        ndcg, recall = score(hybrid, train, args.depth)
        sweep.append(SweepPoint(weight, ndcg, recall))
        print(f"{weight:>7.1f} {ndcg:>9.4f} {recall:>8.4f}")

    best = max(sweep, key=lambda p: p.ndcg_at_10)
    print(f"\nbest on train: w_bm25={best.bm25_weight} (nDCG@10 {best.ndcg_at_10:.4f})")

    print("\nTEST, evaluated once with that weight")
    print(f"{'system':<22} {'nDCG@10':>9} {'R@100':>8}")
    print("-" * 41)
    systems: list[Retriever] = [
        sparse,
        dense,
        HybridRetriever([sparse, dense], depth=args.depth, label="hybrid-equal"),
        HybridRetriever(
            [sparse, dense],
            depth=args.depth,
            weights=[best.bm25_weight, 1.0],
            label=f"hybrid-w{best.bm25_weight:g}",
        ),
    ]
    for system in systems:
        ndcg, recall = score(system, test, args.depth)
        print(f"{system.name:<22} {ndcg:>9.4f} {recall:>8.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
