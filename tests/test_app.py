"""Test the ASGI entrypoint, which wires settings to the engine at import."""

from __future__ import annotations

import importlib
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from tests.conftest import FakeEmbedding


def _tiny_beir(root: Path) -> Path:
    """Write the smallest valid BEIR layout."""
    (root / "qrels").mkdir(parents=True)
    (root / "corpus.jsonl").write_text(
        '{"_id": "d0", "title": "BRCA1", "text": "BRCA1 and breast cancer risk"}\n'
        '{"_id": "d1", "title": "Other", "text": "Unrelated winter weather text"}\n'
    )
    (root / "queries.jsonl").write_text('{"_id": "q0", "text": "BRCA1 cancer"}\n')
    (root / "qrels" / "test.tsv").write_text("query-id\tcorpus-id\tscore\nq0\td0\t1\n")
    return root


def test_entrypoint_builds_a_serving_app(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("hybench.dense.TextEmbedding", FakeEmbedding)
    monkeypatch.setenv("HYBENCH_DATA", str(_tiny_beir(tmp_path / "beir")))
    monkeypatch.setenv("HYBENCH_INDEX", str(tmp_path / "index"))
    monkeypatch.setenv("HYBENCH_SPLIT", "test")
    monkeypatch.setenv("HYBENCH_DIM", "8")

    import hybench.app

    # Reloading builds a second engine, and Qdrant's embedded mode locks its
    # storage folder exclusively. Release the first before rebuilding.
    hybench.app.app.state.engine.close()
    module = importlib.reload(hybench.app)

    try:
        with TestClient(module.app) as client:
            assert client.get("/healthz").json() == {"status": "ok", "documents": 2}
            body = client.post(
                "/v1/search", json={"query": "BRCA1", "mode": "bm25"}
            ).json()
            assert body["hits"][0]["doc_id"] == "d0"
    finally:
        module.app.state.engine.close()
