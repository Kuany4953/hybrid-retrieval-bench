"""Tests for the identifier-bearing query slice."""

from __future__ import annotations

from hybench.corpus import Query
from hybench.slices import has_identifier, identifiers_in, split_by_identifier


class TestIdentifierDetection:
    def test_detects_gene_symbols(self) -> None:
        assert "BRCA1" in identifiers_in("BRCA1 mutations raise risk")

    def test_detects_acronyms(self) -> None:
        assert "HIV" in identifiers_in("HIV transmission rates")

    def test_detects_dotted_identifiers(self) -> None:
        assert "10.1038/nature12373" in identifiers_in("see 10.1038/nature12373")

    def test_detects_hyphenated_alphanumerics(self) -> None:
        assert any("COVID-19" in i for i in identifiers_in("COVID-19 vaccines work"))

    def test_plain_language_has_none(self) -> None:
        assert identifiers_in("exercise improves heart health in older adults") == []

    def test_lowercase_words_are_not_acronyms(self) -> None:
        assert identifiers_in("the cat sat on the mat") == []

    def test_results_are_deduplicated_and_sorted(self) -> None:
        found = identifiers_in("TNF and TNF again with AIRE")
        assert found == sorted(set(found))

    def test_has_identifier_agrees(self) -> None:
        assert has_identifier("ALDH1 expression")
        assert not has_identifier("better outcomes for patients")


class TestSplit:
    def test_partitions_completely(self) -> None:
        queries = (
            Query("q1", "BRCA1 mutations"),
            Query("q2", "does exercise help"),
            Query("q3", "TNF signalling"),
        )
        with_id, without = split_by_identifier(queries)
        assert with_id.query_ids == {"q1", "q3"}
        assert without.query_ids == {"q2"}
        assert len(with_id) + len(without) == len(queries)

    def test_slices_are_named(self) -> None:
        with_id, without = split_by_identifier((Query("q", "HIV"),))
        assert with_id.name == "identifier-bearing"
        assert without.name == "plain-language"
