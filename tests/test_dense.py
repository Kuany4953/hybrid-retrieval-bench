"""Tests for the dense retriever, against a fake embedder.

The real model is a few hundred megabytes of ONNX and embedding is the
slowest thing in the project, so the tests substitute a deterministic
embedder. What is being checked here is the indexing and search plumbing --
batching, idempotency, payload round-tripping -- not the quality of a
pretrained model, which is the benchmark's job.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest
from qdrant_client import QdrantClient

from hybench.corpus import Document
from hybench.dense import DenseRetriever
from hybench.retrieval import Retriever
from tests.conftest import DIM, FakeEmbedding


@pytest.fixture
def retriever(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> DenseRetriever:
    monkeypatch.setattr("hybench.dense.TextEmbedding", FakeEmbedding)
    return DenseRetriever(QdrantClient(path=str(tmp_path / "q")), dim=DIM)


DOCS: tuple[Document, ...] = tuple(
    Document(f"d{i}", f"Title {i}", f"Body text number {i}") for i in range(37)
)


class TestIndexing:
    def test_satisfies_retriever_protocol(self, retriever: DenseRetriever) -> None:
        assert isinstance(retriever, Retriever)

    def test_indexes_every_document(self, retriever: DenseRetriever) -> None:
        assert retriever.index(DOCS, batch_size=8) == len(DOCS)

    def test_handles_a_partial_final_batch(self, retriever: DenseRetriever) -> None:
        # 37 documents in batches of 8 leaves a remainder of 5.
        assert retriever.index(DOCS, batch_size=8) == 37

    def test_reindexing_does_not_duplicate(self, retriever: DenseRetriever) -> None:
        retriever.index(DOCS, batch_size=8)
        retriever.index(DOCS, batch_size=8)
        assert len(retriever.search("Body text number 3", 100)) == len(DOCS)

    def test_rejects_empty_collection(self, retriever: DenseRetriever) -> None:
        with pytest.raises(ValueError, match="empty collection"):
            retriever.index(())

    def test_has_a_name(self, retriever: DenseRetriever) -> None:
        assert retriever.name == "dense"


class TestSearch:
    def test_finds_an_exact_match_first(self, retriever: DenseRetriever) -> None:
        retriever.index(DOCS, batch_size=8)
        hits = retriever.search("Title 5 Body text number 5", 3)
        assert hits[0].doc_id == "d5"

    def test_returns_doc_ids_from_payload(self, retriever: DenseRetriever) -> None:
        retriever.index(DOCS, batch_size=8)
        assert all(h.doc_id.startswith("d") for h in retriever.search("anything", 5))

    def test_respects_k(self, retriever: DenseRetriever) -> None:
        retriever.index(DOCS, batch_size=8)
        assert len(retriever.search("anything", 4)) == 4

    def test_scores_descend(self, retriever: DenseRetriever) -> None:
        retriever.index(DOCS, batch_size=8)
        scores = [h.score for h in retriever.search("Body text number 9", 10)]
        assert scores == sorted(scores, reverse=True)

    def test_rejects_bad_k(self, retriever: DenseRetriever) -> None:
        with pytest.raises(ValueError, match="k must be positive"):
            retriever.search("x", 0)

    def test_embed_returns_unit_vectors(self, retriever: DenseRetriever) -> None:
        vector = retriever.embed(["hello"])[0]
        assert len(vector) == DIM
        assert math.isclose(sum(v * v for v in vector), 1.0, rel_tol=1e-5)


class TestLifecycle:
    def test_close_releases_the_store(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr("hybench.dense.TextEmbedding", FakeEmbedding)
        path = tmp_path / "store"
        first = DenseRetriever.open_local(path, dim=DIM)
        first.index(DOCS[:4], batch_size=4)
        first.close()
        # A second client can only open the folder once the first let go.
        second = DenseRetriever.open_local(path, dim=DIM)
        assert len(second.search("Body text number 1", 4)) == 4
        second.close()

    def test_works_as_a_context_manager(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr("hybench.dense.TextEmbedding", FakeEmbedding)
        path = tmp_path / "ctx"
        with DenseRetriever.open_local(path, dim=DIM) as store:
            store.index(DOCS[:4], batch_size=4)
        with DenseRetriever.open_local(path, dim=DIM) as reopened:
            assert reopened.search("anything", 2)


class TestOpenLocal:
    def test_opens_an_on_disk_store(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr("hybench.dense.TextEmbedding", FakeEmbedding)
        local = DenseRetriever.open_local(tmp_path / "store", dim=DIM)
        assert local.index(DOCS[:8], batch_size=4) == 8
