"""Tests for the search API, against in-memory retrievers."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from hybench.bm25 import BM25Retriever
from hybench.corpus import Collection
from hybench.fusion import HybridRetriever
from hybench.retrieval import Hit
from hybench.server import SearchEngine, build_engine, create_app
from tests.conftest import FakeEmbedding


class _StubDense:
    """Stands in for the embedding retriever, which needs a model on disk."""

    def __init__(self, order: list[str]) -> None:
        self._order = order

    @property
    def name(self) -> str:
        return "dense"

    def search(self, query: str, k: int) -> list[Hit]:
        return [Hit(doc_id=d, score=1.0 - i * 0.1) for i, d in enumerate(self._order)][:k]


@pytest.fixture
def client(collection: Collection) -> Iterator[TestClient]:
    sparse = BM25Retriever(collection.documents)
    dense = _StubDense(["d3", "d1", "d2", "d4", "d5"])
    engine = SearchEngine(
        bm25=sparse,
        dense=dense,
        hybrid=HybridRetriever([sparse, dense]),
        n_documents=len(collection.documents),
    )
    with TestClient(create_app(engine=engine)) as c:
        yield c


class TestHealth:
    def test_reports_corpus_size(self, client: TestClient) -> None:
        assert client.get("/healthz").json() == {"status": "ok", "documents": 5}


class TestSearch:
    def test_returns_ranked_hits(self, client: TestClient) -> None:
        body = client.post(
            "/v1/search", json={"query": "BRCA1 breast cancer", "mode": "bm25", "k": 3}
        ).json()
        assert body["hits"][0]["doc_id"] == "d1"
        # Only documents containing a query term are scored, so the list may
        # be shorter than k; ranks must still be dense and start at 1.
        assert [h["rank"] for h in body["hits"]] == list(range(1, len(body["hits"]) + 1))

    def test_surfaces_detected_identifiers(self, client: TestClient) -> None:
        body = client.post("/v1/search", json={"query": "BRCA1 mutations"}).json()
        assert "BRCA1" in body["identifiers"]

    def test_plain_query_has_no_identifiers(self, client: TestClient) -> None:
        body = client.post("/v1/search", json={"query": "does exercise help"}).json()
        assert body["identifiers"] == []

    def test_defaults_to_hybrid(self, client: TestClient) -> None:
        assert client.post("/v1/search", json={"query": "cancer"}).json()["mode"] == "hybrid"

    def test_respects_k(self, client: TestClient) -> None:
        body = client.post("/v1/search", json={"query": "cancer", "k": 2}).json()
        assert len(body["hits"]) <= 2

    @pytest.mark.parametrize(
        "payload",
        [
            {"query": ""},
            {"query": "x", "k": 0},
            {"query": "x", "k": 500},
            {"query": "x", "mode": "nonsense"},
            {},
        ],
    )
    def test_rejects_invalid_payloads(self, client: TestClient, payload: object) -> None:
        assert client.post("/v1/search", json=payload).status_code == 422


class TestEngineClose:
    def test_closing_is_safe_when_dense_has_no_store(self, collection: Collection) -> None:
        # The stub retriever exposes no close(); shutting down must not care.
        engine = SearchEngine(
            bm25=BM25Retriever(collection.documents),
            dense=_StubDense(["d1"]),
            hybrid=HybridRetriever([_StubDense(["d1"])]),
            n_documents=1,
        )
        engine.close()


class TestAppConstruction:
    def test_app_without_an_engine_still_builds(self) -> None:
        # The container entrypoint builds the engine after the app object.
        app = create_app()
        assert not hasattr(app.state, "engine")


class TestBuildEngine:
    def test_loads_corpus_and_indexes(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr("hybench.dense.TextEmbedding", FakeEmbedding)
        monkeypatch.setenv("HYBENCH_DIM", "8")
        data = tmp_path / "beir"
        (data / "qrels").mkdir(parents=True)
        (data / "corpus.jsonl").write_text(
            '{"_id": "d0", "title": "T", "text": "BRCA1 body"}\n'
        )
        (data / "queries.jsonl").write_text('{"_id": "q0", "text": "BRCA1"}\n')
        (data / "qrels" / "test.tsv").write_text("query-id\tcorpus-id\tscore\nq0\td0\t1\n")

        engine = build_engine(data, tmp_path / "index")
        assert engine.n_documents == 1
        assert engine.get("bm25").name == "bm25"
        assert engine.get("hybrid").name == "hybrid-rrf"


class TestCompare:
    def test_returns_all_three_rankings(self, client: TestClient) -> None:
        body = client.post("/v1/compare", json={"query": "BRCA1", "k": 3}).json()
        assert set(body) == {"bm25", "dense", "hybrid"}
        assert all(isinstance(v, list) for v in body.values())

    def test_hybrid_differs_from_components_when_they_disagree(
        self, client: TestClient
    ) -> None:
        body = client.post("/v1/compare", json={"query": "BRCA1 cancer", "k": 5}).json()
        assert body["bm25"][0] != body["dense"][0]
        assert body["hybrid"][0] in {body["bm25"][0], body["dense"][0]}
