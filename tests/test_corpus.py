"""Tests for BEIR-format loading."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hybench.corpus import Collection, Document, Query, load_beir, load_qrels


@pytest.fixture
def beir_dir(tmp_path: Path) -> Path:
    """A minimal BEIR layout on disk."""
    (tmp_path / "qrels").mkdir()
    (tmp_path / "corpus.jsonl").write_text(
        "\n".join(
            json.dumps({"_id": f"d{i}", "title": f"Title {i}", "text": f"Body {i}"})
            for i in range(3)
        )
    )
    (tmp_path / "queries.jsonl").write_text(
        "\n".join(json.dumps({"_id": f"q{i}", "text": f"Query {i}"}) for i in range(3))
    )
    (tmp_path / "qrels" / "test.tsv").write_text(
        "query-id\tcorpus-id\tscore\nq0\td0\t1\nq1\td1\t1\nq1\td2\t0\n"
    )
    return tmp_path


class TestDocument:
    def test_content_joins_title_and_body(self) -> None:
        assert Document("d", "Title", "Body").content == "Title Body"

    def test_content_handles_missing_title(self) -> None:
        assert Document("d", "", "Body").content == "Body"


class TestLoadQrels:
    def test_parses_grades(self, beir_dir: Path) -> None:
        qrels = load_qrels(beir_dir / "qrels" / "test.tsv")
        assert qrels["q1"] == {"d1": 1, "d2": 0}

    def test_rejects_empty_file(self, tmp_path: Path) -> None:
        empty = tmp_path / "empty.tsv"
        empty.write_text("")
        with pytest.raises(ValueError, match="is empty"):
            load_qrels(empty)

    def test_skips_malformed_rows(self, tmp_path: Path) -> None:
        path = tmp_path / "q.tsv"
        path.write_text("query-id\tcorpus-id\tscore\nq0\td0\t1\nbroken\n")
        assert load_qrels(path) == {"q0": {"d0": 1}}


class TestLoadBeir:
    def test_loads_documents_and_queries(self, beir_dir: Path) -> None:
        collection = load_beir(beir_dir)
        assert len(collection.documents) == 3
        assert collection.doc_ids == ("d0", "d1", "d2")

    def test_keeps_only_judged_queries(self, beir_dir: Path) -> None:
        # q2 has no judgments, so it would add noise to every metric.
        assert {q.query_id for q in load_beir(beir_dir).queries} == {"q0", "q1"}

    def test_relevant_excludes_zero_grades(self, beir_dir: Path) -> None:
        assert load_beir(beir_dir).relevant("q1") == {"d1"}

    def test_relevant_is_empty_for_unknown_query(self, beir_dir: Path) -> None:
        assert load_beir(beir_dir).relevant("nope") == set()


class TestCollectionValidation:
    def test_rejects_no_documents(self) -> None:
        with pytest.raises(ValueError, match="no documents"):
            Collection(documents=(), queries=(Query("q", "t"),), qrels={})

    def test_rejects_no_queries(self) -> None:
        with pytest.raises(ValueError, match="no queries"):
            Collection(documents=(Document("d", "", "x"),), queries=(), qrels={})
