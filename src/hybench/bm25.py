"""BM25 Okapi, implemented directly.

Written out rather than imported so the ranking function is inspectable and
its parameters are ours to defend:

    score(q, d) = sum_t IDF(t) * f(t,d) * (k1 + 1)
                  / (f(t,d) + k1 * (1 - b + b * |d| / avgdl))

    IDF(t) = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5))

The ``+1`` inside the IDF logarithm is the standard correction that keeps the
term non-negative for words appearing in more than half the collection.
Without it, very common terms earn negative weight and a document can be
punished for containing a query term.
"""

from __future__ import annotations

import math
from collections import Counter

from hybench.corpus import Document
from hybench.retrieval import Hit
from hybench.tokenize import tokenize

K1_DEFAULT = 0.9
B_DEFAULT = 0.4


class BM25Retriever:
    """A sparse lexical index over a document collection."""

    def __init__(
        self,
        documents: tuple[Document, ...],
        k1: float = K1_DEFAULT,
        b: float = B_DEFAULT,
    ) -> None:
        """
        Args:
            documents: The collection to index.
            k1: Term-frequency saturation. Higher means repeated terms keep
                earning score for longer.
            b: Length normalisation, in ``[0, 1]``. At 0 document length is
                ignored entirely.

        Defaults are BEIR's (k1=0.9, b=0.4) rather than the textbook
        (1.2, 0.75), so results line up with published baselines.
        """
        if k1 < 0:
            raise ValueError(f"k1 must be non-negative, got {k1}")
        if not 0.0 <= b <= 1.0:
            raise ValueError(f"b must lie in [0, 1], got {b}")
        if not documents:
            raise ValueError("cannot index an empty collection")

        self._k1 = k1
        self._b = b
        self._doc_ids = [d.doc_id for d in documents]

        tokenised = [tokenize(d.content) for d in documents]
        self._lengths = [len(t) for t in tokenised]
        self._avgdl = sum(self._lengths) / len(self._lengths) if self._lengths else 0.0

        # postings[term] -> list of (doc index, term frequency)
        self._postings: dict[str, list[tuple[int, int]]] = {}
        for index, tokens in enumerate(tokenised):
            for term, freq in Counter(tokens).items():
                self._postings.setdefault(term, []).append((index, freq))

        n_docs = len(documents)
        self._idf = {
            term: math.log(1.0 + (n_docs - len(posting) + 0.5) / (len(posting) + 0.5))
            for term, posting in self._postings.items()
        }

    @property
    def name(self) -> str:
        """Short identifier used in result tables."""
        return "bm25"

    @property
    def vocabulary_size(self) -> int:
        """Distinct indexed terms."""
        return len(self._postings)

    def search(self, query: str, k: int) -> list[Hit]:
        """Score documents containing at least one query term."""
        if k <= 0:
            raise ValueError(f"k must be positive, got {k}")

        scores: dict[int, float] = {}
        for term in tokenize(query):
            posting = self._postings.get(term)
            if posting is None:
                continue
            idf = self._idf[term]
            for index, freq in posting:
                norm = 1.0 - self._b + self._b * self._lengths[index] / self._avgdl
                scores[index] = scores.get(index, 0.0) + idf * freq * (self._k1 + 1.0) / (
                    freq + self._k1 * norm
                )

        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], self._doc_ids[kv[0]]))
        return [Hit(doc_id=self._doc_ids[i], score=s) for i, s in ranked[:k]]
