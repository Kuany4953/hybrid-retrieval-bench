"""Retriever interface and the shape of a ranked result."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable


@dataclass(frozen=True, slots=True)
class Hit:
    """One retrieved document and the score that placed it there."""

    doc_id: str
    score: float


@runtime_checkable
class Retriever(Protocol):
    """Ranks documents for a query."""

    @property
    def name(self) -> str:
        """Short identifier used in result tables."""
        ...

    def search(self, query: str, k: int) -> list[Hit]:
        """Return the top ``k`` documents, best first."""
        ...
