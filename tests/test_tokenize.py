"""Tests for tokenisation."""

from __future__ import annotations

from hybench.tokenize import STOPWORDS, tokenize


class TestTokenize:
    def test_lowercases(self) -> None:
        assert tokenize("Breast Cancer", drop_stopwords=False) == ["breast", "cancer"]

    def test_keeps_gene_symbols_intact(self) -> None:
        # Splitting letters from digits would turn BRCA1 into BRCA, which
        # matches every other BRCA gene. That is the failure this avoids.
        assert "brca1" in tokenize("BRCA1 mutations")

    def test_keeps_hyphenated_identifiers(self) -> None:
        assert "il-6" in tokenize("IL-6 signalling")

    def test_keeps_dotted_identifiers(self) -> None:
        assert "10.1038/nature12373" in tokenize("see doi 10.1038/nature12373")

    def test_drops_stopwords_by_default(self) -> None:
        assert tokenize("the cat and the hat") == ["cat", "hat"]

    def test_can_keep_stopwords(self) -> None:
        assert tokenize("the cat", drop_stopwords=False) == ["the", "cat"]

    def test_discards_punctuation(self) -> None:
        assert tokenize("cancer, risk!") == ["cancer", "risk"]

    def test_empty_text(self) -> None:
        assert tokenize("") == []

    def test_stopword_list_is_conservative(self) -> None:
        # An aggressive list would strip terms that carry meaning in
        # technical queries.
        for term in ("not", "no", "all", "can", "may"):
            assert term not in STOPWORDS
