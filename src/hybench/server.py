"""HTTP surface: query any of the three retrievers and compare them."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from hybench.bm25 import BM25Retriever
from hybench.corpus import load_beir
from hybench.dense import DenseRetriever, _dim_from_env
from hybench.fusion import HybridRetriever
from hybench.retrieval import Retriever
from hybench.slices import identifiers_in

Mode = Literal["bm25", "dense", "hybrid"]


@dataclass(frozen=True, slots=True)
class SearchEngine:
    """The three retrievers, sharing one corpus."""

    bm25: Retriever
    dense: Retriever
    hybrid: Retriever
    n_documents: int

    def get(self, mode: Mode) -> Retriever:
        """Resolve a mode name to its retriever."""
        return {"bm25": self.bm25, "dense": self.dense, "hybrid": self.hybrid}[mode]

    def close(self) -> None:
        """Release the dense store, if it holds one."""
        closer = getattr(self.dense, "close", None)
        if callable(closer):
            closer()


class SearchRequest(BaseModel):
    """A query against one retriever."""

    query: str = Field(min_length=1, max_length=2000)
    mode: Mode = "hybrid"
    k: int = Field(default=10, gt=0, le=100)


class HitOut(BaseModel):
    """One ranked result."""

    doc_id: str
    score: float
    rank: int


class SearchResponse(BaseModel):
    """Results plus what the query was understood to contain."""

    mode: Mode
    query: str
    identifiers: list[str]
    hits: list[HitOut]


def get_engine(request: Request) -> SearchEngine:
    """Resolve the engine held on application state.

    Declared at module scope because ``from __future__ import annotations``
    makes FastAPI resolve annotations against module globals; a dependency
    alias defined inside the factory would silently become a query parameter.
    """
    engine: SearchEngine = request.app.state.engine
    return engine


Engine = Annotated[SearchEngine, Depends(get_engine)]


def build_engine(data: Path, index: Path, split: str = "test") -> SearchEngine:
    """Load the corpus and open both indexes."""
    collection = load_beir(data, split=split)
    sparse = BM25Retriever(collection.documents)
    dense = DenseRetriever.open_local(index, dim=_dim_from_env())
    return SearchEngine(
        bm25=sparse,
        dense=dense,
        hybrid=HybridRetriever([sparse, dense]),
        n_documents=len(collection.documents),
    )


def create_app(engine: SearchEngine | None = None) -> FastAPI:
    """Build the application, optionally against an injected engine."""
    app = FastAPI(
        title="Hybrid Retrieval Benchmark",
        version="0.1.0",
        summary="BM25, dense and RRF-fused search over a labelled collection.",
    )
    if engine is not None:
        app.state.engine = engine

    @app.get("/healthz")
    def healthz(eng: Engine) -> dict[str, str | int]:
        """Liveness probe, reporting corpus size."""
        return {"status": "ok", "documents": eng.n_documents}

    @app.post("/v1/search", response_model=SearchResponse)
    def search(request: SearchRequest, eng: Engine) -> SearchResponse:
        """Rank documents for a query using the requested retriever."""
        try:
            retriever = eng.get(request.mode)
        except KeyError as exc:  # pragma: no cover - Literal blocks this
            raise HTTPException(status_code=400, detail=f"unknown mode {request.mode}") from exc
        hits = retriever.search(request.query, request.k)
        return SearchResponse(
            mode=request.mode,
            query=request.query,
            identifiers=identifiers_in(request.query),
            hits=[
                HitOut(doc_id=h.doc_id, score=h.score, rank=i)
                for i, h in enumerate(hits, start=1)
            ],
        )

    @app.post("/v1/compare")
    def compare(request: SearchRequest, eng: Engine) -> dict[str, list[str]]:
        """Return each retriever's top-k side by side, for inspection."""
        return {
            mode: [h.doc_id for h in eng.get(mode).search(request.query, request.k)]
            for mode in ("bm25", "dense", "hybrid")
        }

    return app
