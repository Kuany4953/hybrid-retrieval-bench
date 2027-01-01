"""Dense retrieval: ONNX sentence embeddings stored in Qdrant.

Embeddings run through ``fastembed`` (ONNX Runtime) rather than PyTorch.
The model is a few hundred megabytes and runs on CPU, which matters on a
laptop where a torch install would contend with the vector store for memory.

Qdrant runs in local on-disk mode by default, so the benchmark needs no
server. The same client talks to a Qdrant container unchanged, and the
compose file brings one up.
"""

from __future__ import annotations

from collections.abc import Iterator
from itertools import islice
from pathlib import Path

from fastembed import TextEmbedding
from qdrant_client import QdrantClient, models

from hybench.corpus import Document
from hybench.retrieval import Hit

DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_DIM = 384


def _dim_from_env(default: int = DEFAULT_DIM) -> int:
    """Vector width, overridable so tests can use a tiny fake embedder."""
    import os

    return int(os.environ.get("HYBENCH_DIM", default))


Embedded = tuple[Document, list[float]]


def _chunks(items: Iterator[Embedded], size: int) -> Iterator[list[Embedded]]:
    """Consume an iterator in fixed-size chunks, bounding peak memory."""
    while chunk := list(islice(items, size)):
        yield chunk


class DenseRetriever:
    """Embedding search over a Qdrant collection."""

    def __init__(
        self,
        client: QdrantClient,
        collection: str = "documents",
        model_name: str = DEFAULT_MODEL,
        dim: int = DEFAULT_DIM,
    ) -> None:
        self._client = client
        self._collection = collection
        self._model_name = model_name
        self._dim = dim
        self._batch_size = 64
        self._model = TextEmbedding(model_name=model_name)

    @property
    def name(self) -> str:
        """Short identifier used in result tables."""
        return "dense"

    @classmethod
    def open_local(
        cls,
        path: Path,
        collection: str = "documents",
        model_name: str = DEFAULT_MODEL,
        dim: int = DEFAULT_DIM,
    ) -> DenseRetriever:
        """Open an on-disk Qdrant instance, no server required."""
        return cls(QdrantClient(path=str(path)), collection, model_name, dim)

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of texts."""
        return [v.tolist() for v in self._model.embed(texts, batch_size=self._batch_size)]

    def index(self, documents: tuple[Document, ...], batch_size: int = 128) -> int:
        """Embed and upsert every document. Returns the number indexed.

        Recreates the collection, so indexing is idempotent rather than
        additive -- re-running must not silently double the corpus.
        """
        if not documents:
            raise ValueError("cannot index an empty collection")

        if self._client.collection_exists(self._collection):
            self._client.delete_collection(self._collection)
        self._client.create_collection(
            collection_name=self._collection,
            vectors_config=models.VectorParams(size=self._dim, distance=models.Distance.COSINE),
        )

        # One call into the embedder for the whole corpus, so fastembed
        # stands up its worker pool once rather than per upsert batch.
        #
        # That is tidiness, not a speed-up: measured on this corpus
        # (1,496 chars per document on average) throughput sits at ~6.6
        # docs/s whether the batch size is 64 or 256, and drops when
        # multiprocessing is disabled. The bottleneck is ONNX compute on
        # long documents, so indexing 5,183 abstracts costs ~13 minutes on
        # a laptop CPU. It is paid once; --reuse-index skips it thereafter.
        stream = zip(
            documents,
            (v.tolist() for v in self._model.embed(
                [d.content for d in documents], batch_size=self._batch_size
            )),
            strict=True,
        )

        indexed = 0
        for chunk in _chunks(iter(stream), batch_size):
            self._client.upsert(
                collection_name=self._collection,
                points=[
                    models.PointStruct(
                        id=indexed + i,
                        vector=vector,
                        payload={"doc_id": doc.doc_id},
                    )
                    for i, (doc, vector) in enumerate(chunk)
                ],
            )
            indexed += len(chunk)
        return indexed

    def close(self) -> None:
        """Release the store.

        Qdrant's embedded mode takes an exclusive lock on its storage
        folder, so a client that is never closed makes the directory
        unusable by anything else in the process -- including a second
        instance of this class.
        """
        self._client.close()

    def __enter__(self) -> DenseRetriever:
        """Enter a context that closes the store on exit."""
        return self

    def __exit__(self, *exc: object) -> None:
        """Close the store."""
        self.close()

    def search(self, query: str, k: int) -> list[Hit]:
        """Return the ``k`` nearest documents by cosine similarity."""
        if k <= 0:
            raise ValueError(f"k must be positive, got {k}")
        vector = self.embed([query])[0]
        response = self._client.query_points(
            collection_name=self._collection, query=vector, limit=k, with_payload=True
        )
        return [
            Hit(doc_id=str((p.payload or {}).get("doc_id", "")), score=float(p.score))
            for p in response.points
        ]
