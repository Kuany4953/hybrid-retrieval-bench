"""Shared fixtures: a tiny hand-built collection with known right answers."""

from __future__ import annotations

import hashlib

import numpy as np
import pytest

from hybench.corpus import Collection, Document, Query

DOCS: tuple[Document, ...] = (
    Document("d1", "BRCA1 and breast cancer", "Mutations in BRCA1 raise breast cancer risk."),
    Document("d2", "BRCA2 variants", "BRCA2 differs from other genes in its repair role."),
    Document("d3", "Vitamin supplements", "Vitamin B12 deficiency raises homocysteine levels."),
    Document("d4", "Cardiac outcomes", "Exercise improves cardiovascular outcomes in adults."),
    Document("d5", "Unrelated text", "The weather in Hartford is cold during winter months."),
)

QUERIES: tuple[Query, ...] = (
    Query("q1", "BRCA1 mutations and breast cancer"),
    Query("q2", "does exercise improve heart health"),
)

QRELS: dict[str, dict[str, int]] = {"q1": {"d1": 1}, "q2": {"d4": 1}}


@pytest.fixture
def collection() -> Collection:
    """A five-document collection with two judged queries."""
    return Collection(documents=DOCS, queries=QUERIES, qrels=QRELS)


DIM = 8


class FakeEmbedding:
    """Hashes text to a deterministic unit vector.

    The real model is a few hundred megabytes of ONNX and embedding is the
    slowest thing in the project. Substituting it keeps the tests fast and
    deterministic; what they check is the indexing and search plumbing, not
    the quality of a pretrained model, which is the benchmark's job.
    """

    def __init__(self, model_name: str = "fake") -> None:
        self.model_name = model_name

    def embed(self, texts: list[str], batch_size: int = 32) -> list[np.ndarray]:
        """Return one deterministic unit vector per text."""
        vectors = []
        for text in texts:
            digest = hashlib.sha256(text.encode()).digest()
            raw = np.array([digest[i] / 255.0 for i in range(DIM)], dtype=np.float32)
            vectors.append(raw / max(float(np.linalg.norm(raw)), 1e-9))
        return vectors
