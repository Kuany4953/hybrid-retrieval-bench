# Hybrid Retrieval Benchmark

BM25, dense embeddings, and Reciprocal Rank Fusion measured against human
relevance judgments on BEIR SciFact — 5,183 documents, 300 judged test
queries, 809 judged train queries.

**The headline result is negative.** Hybrid fusion did not beat dense
retrieval alone on ranking quality. It is written up here because that is
what the measurement said.

## Results

Evaluated on the 300-query test split. Published BEIR BM25 for SciFact is
nDCG@10 ≈ 0.665; this implementation reaches 0.642, the gap attributable to
analyzer differences against the Elasticsearch baseline.

| Retriever | nDCG@10 | Recall@100 | MRR@10 |
|---|---|---|---|
| BM25 (own implementation) | 0.6418 | 0.8626 | 0.6065 |
| Dense (`bge-small-en-v1.5`) | **0.7203** | 0.9533 | **0.6847** |
| Hybrid, equal-weight RRF | 0.6897 | **0.9683** | 0.6562 |
| Hybrid, RRF weighted 0.2 / 1.0 | 0.7155 | 0.9533 | — |

### Three things this shows

**1. Equal-weight fusion degrades a strong retriever.** Hybrid RRF scores
4.2% below dense alone at nDCG@10. RRF gives every component an equal vote,
so when one is clearly better — dense leads BM25 by 0.078 nDCG here — the
weaker component's opinions pull good documents down the list. Fusion is not
free.

**2. Fusion buys recall, not precision.** Hybrid has the best Recall@100 of
any system (0.9683 against dense's 0.9533) while having worse top-10
ordering. That is a real, useful property: if a reranker sits downstream,
hybrid hands it a better candidate pool. If the top 10 goes straight to a
user, it does not.

**3. The acronym hypothesis did not hold.** The premise was that lexical
matching should win on queries carrying gene symbols, acronyms and
identifiers, where embeddings blur `BRCA1` into its neighbours. Queries were
split automatically into 147 identifier-bearing and 153 plain-language:

| Slice | BM25 | Dense | Hybrid |
|---|---|---|---|
| Identifier-bearing (147) | 0.6399 | **0.7057** | 0.6795 |
| Plain-language (153) | 0.6436 | **0.7343** | 0.6995 |

Dense wins both, and BM25 is no more competitive on identifiers (−0.066) than
on plain language (−0.091). If anything the gap narrows, but not nearly
enough to support the claim. A modern embedding model handles SciFact's
identifiers better than the hypothesis assumed.

### Weight tuning, done honestly

A weight that fixes the fusion loss is easy to find by looking at test
scores, and worthless. SciFact ships a train split with its own judgments, so
the sweep ran there and the winner was applied once to test.

```
sweeping BM25 weight on TRAIN (809 queries, dense fixed at 1.0)
 w_bm25   nDCG@10    R@100
    0.0    0.7522   0.9639     <- pure dense
    0.2    0.7550   0.9639     <- best
    0.5    0.7418   0.9751
    1.0    0.7210   0.9720     <- equal weight
    2.0    0.7037   0.9460
```

Train preferred `w_bm25 = 0.2`, worth +0.0028 nDCG over pure dense. On test
that weighting scored 0.7155 — still below dense's 0.7203. **The train gain
did not transfer.** A +0.003 improvement selected over ten candidates on 809
queries is inside the noise, and saying so is more useful than shipping it as
a win.

## Running it

```bash
make install   # uv venv + deps (no PyTorch: embeddings run on ONNX)
make data      # fetch BEIR SciFact
make check     # ruff + flake8-bandit, pip-audit, mypy --strict, 100% coverage
make bench     # full benchmark, ~15 min (indexing dominates)
make bench-fast  # reuse an existing index
make serve     # http://localhost:8080
```

```bash
curl -s localhost:8080/v1/search -H 'content-type: application/json' \
  -d '{"query": "BRCA1 mutations and breast cancer", "mode": "hybrid", "k": 5}'
```

`/v1/compare` returns all three rankings side by side, which is the fastest
way to see where they disagree.

## Design notes

**Tokenisation is deliberately conservative.** A standard pipeline lowercases
and splits on non-alphanumerics, which turns `BRCA1` into `brca` + `1` —
matching every other BRCA gene — and shatters `10.1038/nature12373`. The
tokenizer keeps alphanumeric runs intact, because destroying the tokens under
study would have quietly answered the research question in advance.

**BM25 is written out, not imported.** Parameters default to BEIR's
`k1=0.9, b=0.4` rather than the textbook `1.2 / 0.75`, so the numbers line up
with published baselines. The `+1` inside the IDF logarithm is load-bearing:
without it a term appearing in more than half the collection earns negative
weight and a document is punished for containing it. There is a test.

**Fusion reads ranks, never scores.** BM25 scores are unbounded sums of IDF
weights; cosine similarities live in [−1, 1]. Summing them directly would let
whichever scale is larger dominate, and normalising introduces a per-corpus
tuning knob. Ranks are comparable by construction.

**Qdrant runs embedded.** On-disk local mode needs no server, so the
benchmark is one command. The same client talks to a Qdrant container
unchanged; the compose file brings one up under the `server` profile. One
operational catch: embedded mode takes an exclusive `flock` on
`data/qdrant/.lock`, opened `r+`, so the index directory must be writable
even for read-only querying. The compose file therefore mounts the corpus
read-only and the index read-write, and `DenseRetriever` is a context manager
so the lock is released rather than held to process exit.

## Honest limits

- **One dataset.** SciFact is small and scientific. On corpora with heavier
  exact-match demands — code search, product SKUs, legal citations — BM25 and
  fusion may well win. One collection does not generalise, and this is
  exactly the claim the benchmark declines to make.
- **One embedding model.** `bge-small-en-v1.5` is strong for its size. A
  weaker model would likely make fusion look better, which is worth knowing
  when reading anyone's hybrid-RAG numbers, including these.
- **No reranker.** Hybrid's recall advantage is most valuable feeding a
  cross-encoder, which is not measured here.
- **Unjudged documents count as non-relevant**, per BEIR convention. This
  understates every system equally, so comparisons hold even though absolute
  numbers are conservative.
- **Indexing takes ~15 minutes** on a laptop CPU: 5,183 documents averaging
  1,496 characters at roughly 6.6 docs/s. Measured across batch sizes 64–256
  and with multiprocessing disabled — throughput barely moves, so the
  bottleneck is ONNX compute, not batching. Paid once; `--reuse-index` skips it.

## Engineering gates

`make check` enforces:

- `ruff check` including the `flake8-bandit` (`S`) AST security ruleset
- `pip-audit` for dependency CVEs. One finding is suppressed with written
  justification: CVE-2026-137940 is a SIGFPE in Pillow's `ImageMath` on
  crafted mode-`I` images, reached only through an API this project never
  calls, arriving transitively via fastembed, with no fixed release. The test
  is reachability, not presence.
- `mypy --strict` across 24 source files
- `pytest` at **100% statement and branch coverage**, enforced by
  `--cov-fail-under=100`, with no model download and no network

## Layout

| Path | What |
|---|---|
| `src/hybench/bm25.py` | BM25 Okapi, implemented directly |
| `src/hybench/dense.py` | ONNX embeddings into Qdrant |
| `src/hybench/fusion.py` | Reciprocal Rank Fusion, weighted or equal |
| `src/hybench/metrics.py` | nDCG@k, Recall@k, MRR@k |
| `src/hybench/slices.py` | Identifier-bearing query split |
| `src/hybench/server.py` | FastAPI search and comparison API |
| `bench/run_benchmark.py` | Full evaluation across slices |
| `bench/tune_weights.py` | Weight sweep on train, reported on test |

## References

- Thakur et al., *BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of
  Information Retrieval Models* (2021)
- Cormack et al., *Reciprocal Rank Fusion Outperforms Condorcet and Individual
  Rank Learning Methods* (2009)
- Robertson & Zaragoza, *The Probabilistic Relevance Framework: BM25 and
  Beyond* (2009)
