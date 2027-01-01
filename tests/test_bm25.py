"""Tests for the BM25 implementation."""

from __future__ import annotations

import pytest

from hybench.bm25 import BM25Retriever
from hybench.corpus import Collection, Document
from hybench.retrieval import Retriever


class TestConstruction:
    def test_satisfies_retriever_protocol(self, collection: Collection) -> None:
        assert isinstance(BM25Retriever(collection.documents), Retriever)

    def test_indexes_vocabulary(self, collection: Collection) -> None:
        assert BM25Retriever(collection.documents).vocabulary_size > 10

    def test_has_a_name(self, collection: Collection) -> None:
        assert BM25Retriever(collection.documents).name == "bm25"

    def test_rejects_empty_collection(self) -> None:
        with pytest.raises(ValueError, match="empty collection"):
            BM25Retriever(())

    @pytest.mark.parametrize("b", [-0.1, 1.1])
    def test_rejects_bad_b(self, collection: Collection, b: float) -> None:
        with pytest.raises(ValueError, match="b must lie"):
            BM25Retriever(collection.documents, b=b)

    def test_rejects_negative_k1(self, collection: Collection) -> None:
        with pytest.raises(ValueError, match="k1 must be non-negative"):
            BM25Retriever(collection.documents, k1=-1.0)


class TestSearch:
    def test_finds_the_obvious_match(self, collection: Collection) -> None:
        hits = BM25Retriever(collection.documents).search("BRCA1 breast cancer", 3)
        assert hits[0].doc_id == "d1"

    def test_distinguishes_near_identifiers(self, collection: Collection) -> None:
        # BRCA1 and BRCA2 are one character apart. Lexical matching must not
        # confuse them; this is the advantage the benchmark measures.
        hits = BM25Retriever(collection.documents).search("BRCA2", 5)
        assert hits[0].doc_id == "d2"

    def test_respects_k(self, collection: Collection) -> None:
        assert len(BM25Retriever(collection.documents).search("cancer", 1)) == 1

    def test_unknown_terms_return_nothing(self, collection: Collection) -> None:
        assert BM25Retriever(collection.documents).search("zzzznonexistent", 5) == []

    def test_scores_descend(self, collection: Collection) -> None:
        hits = BM25Retriever(collection.documents).search("cancer risk BRCA1", 5)
        assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)

    def test_ties_break_deterministically(self, collection: Collection) -> None:
        index = BM25Retriever(collection.documents)
        assert index.search("cancer", 5) == index.search("cancer", 5)

    def test_rejects_bad_k(self, collection: Collection) -> None:
        with pytest.raises(ValueError, match="k must be positive"):
            BM25Retriever(collection.documents).search("cancer", 0)

    def test_idf_stays_non_negative_for_ubiquitous_terms(self) -> None:
        # Without the +1 inside the log, a term in every document earns
        # negative weight and containing it would hurt a document.
        docs = tuple(Document(f"d{i}", "", "common term here") for i in range(10))
        hits = BM25Retriever(docs).search("common", 10)
        assert all(h.score >= 0 for h in hits)

    def test_length_normalisation_is_configurable(self, collection: Collection) -> None:
        unnormalised = BM25Retriever(collection.documents, b=0.0).search("cancer", 5)
        normalised = BM25Retriever(collection.documents, b=1.0).search("cancer", 5)
        assert unnormalised and normalised
