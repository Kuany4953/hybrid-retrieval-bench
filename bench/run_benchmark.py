"""Benchmark BM25, dense and hybrid RRF retrieval on a labelled collection.

Reports each retriever over the whole query set and over two slices: queries
carrying a technical identifier, and plain-language ones. The headline claim
this benchmark exists to test is that fusion helps most where embeddings
struggle -- on exact tokens like gene symbols and acronyms.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from hybench.bm25 import BM25Retriever
from hybench.corpus import Collection, load_beir
from hybench.dense import DenseRetriever
from hybench.fusion import HybridRetriever
from hybench.metrics import Scores, evaluate
from hybench.retrieval import Hit, Retriever
from hybench.slices import split_by_identifier


@dataclass(frozen=True, slots=True)
class Row:
    """One retriever measured on one slice."""

    retriever: str
    slice_name: str
    n_queries: int
    ndcg_at_10: float
    recall_at_100: float
    mrr_at_10: float


def run_all(
    retriever: Retriever, collection: Collection, depth: int
) -> dict[str, list[Hit]]:
    """Search every query once, reusing the results for all slices."""
    return {q.query_id: retriever.search(q.text, depth) for q in collection.queries}


def score_slice(
    results: dict[str, list[Hit]], collection: Collection, ids: frozenset[str] | None
) -> Scores:
    """Evaluate over a subset of queries, or all of them when ``ids`` is None."""
    selected = {q: h for q, h in results.items() if ids is None or q in ids}
    qrels = {q: collection.relevant(q) for q in selected}
    return evaluate(selected, qrels)


def render(rows: list[Row]) -> str:
    """Format results grouped by slice."""
    header = f"{'retriever':<12} {'queries':>8} {'nDCG@10':>9} {'R@100':>8} {'MRR@10':>8}"
    out: list[str] = []
    for slice_name in dict.fromkeys(r.slice_name for r in rows):
        out.append(f"\n{slice_name}")
        out.append(header)
        out.append("-" * len(header))
        for row in (r for r in rows if r.slice_name == slice_name):
            out.append(
                f"{row.retriever:<12} {row.n_queries:>8} {row.ndcg_at_10:>9.4f} "
                f"{row.recall_at_100:>8.4f} {row.mrr_at_10:>8.4f}"
            )
    return "\n".join(out)


def main() -> int:
    """Index, search, score and print."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/raw/extracted/scifact"))
    parser.add_argument("--split", default="test")
    parser.add_argument("--index", type=Path, default=Path("data/qdrant"))
    parser.add_argument("--depth", type=int, default=100)
    parser.add_argument("--json", type=Path, default=None)
    parser.add_argument("--reuse-index", action="store_true")
    args = parser.parse_args()

    collection = load_beir(args.data, split=args.split)
    print(f"{len(collection.documents)} documents, {len(collection.queries)} judged queries")

    sparse = BM25Retriever(collection.documents)
    print(f"bm25: {sparse.vocabulary_size} terms indexed")

    if not args.reuse_index and args.index.exists():
        shutil.rmtree(args.index)
    dense = DenseRetriever.open_local(args.index)
    if not args.reuse_index:
        start = time.time()
        n = dense.index(collection.documents)
        print(f"dense: embedded and indexed {n} documents in {time.time() - start:.1f}s")

    hybrid = HybridRetriever([sparse, dense], depth=args.depth)

    with_id, without_id = split_by_identifier(collection.queries)
    slices: list[tuple[str, frozenset[str] | None]] = [
        ("all queries", None),
        (f"{with_id.name} ({len(with_id)} queries)", with_id.query_ids),
        (f"{without_id.name} ({len(without_id)} queries)", without_id.query_ids),
    ]

    rows: list[Row] = []
    for retriever in (sparse, dense, hybrid):
        start = time.time()
        results = run_all(retriever, collection, args.depth)
        elapsed = time.time() - start
        print(f"{retriever.name}: searched {len(results)} queries in {elapsed:.1f}s")
        for slice_name, ids in slices:
            scores = score_slice(results, collection, ids)
            rows.append(
                Row(
                    retriever=retriever.name,
                    slice_name=slice_name,
                    n_queries=scores.n_queries,
                    ndcg_at_10=scores.ndcg_at_10,
                    recall_at_100=scores.recall_at_100,
                    mrr_at_10=scores.mrr_at_10,
                )
            )

    print(render(rows))

    by_key = {(r.retriever, r.slice_name): r for r in rows}
    print("\nhybrid vs best single retriever, nDCG@10:")
    for slice_name, _ in slices:
        best_single = max(
            (by_key[("bm25", slice_name)], by_key[("dense", slice_name)]),
            key=lambda r: r.ndcg_at_10,
        )
        fused = by_key[("hybrid-rrf", slice_name)]
        delta = fused.ndcg_at_10 - best_single.ndcg_at_10
        rel = delta / best_single.ndcg_at_10 * 100 if best_single.ndcg_at_10 else 0.0
        print(
            f"  {slice_name:<40} {delta:+.4f} ({rel:+.1f}% vs {best_single.retriever})"
        )

    if args.json:
        args.json.write_text(json.dumps([asdict(r) for r in rows], indent=2))
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
