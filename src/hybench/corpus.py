"""Loading a BEIR-format collection: documents, queries and relevance labels.

BEIR ships human relevance judgments, which is the whole reason to use it
rather than a pile of unlabelled PDFs. Without judgments any claim that one
retriever beats another is self-graded.
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class Document:
    """One indexed document."""

    doc_id: str
    title: str
    text: str

    @property
    def content(self) -> str:
        """Title and body together, as retrievers see it."""
        return f"{self.title} {self.text}".strip()


@dataclass(frozen=True, slots=True)
class Query:
    """One search request with a stable id."""

    query_id: str
    text: str


@dataclass(frozen=True, slots=True)
class Collection:
    """Documents, queries and the judgments tying them together."""

    documents: tuple[Document, ...]
    queries: tuple[Query, ...]
    qrels: dict[str, dict[str, int]]

    def __post_init__(self) -> None:
        if not self.documents:
            raise ValueError("collection has no documents")
        if not self.queries:
            raise ValueError("collection has no queries")

    @property
    def doc_ids(self) -> tuple[str, ...]:
        """Document ids in index order."""
        return tuple(d.doc_id for d in self.documents)

    def relevant(self, query_id: str) -> set[str]:
        """Documents judged relevant for a query."""
        return {d for d, grade in self.qrels.get(query_id, {}).items() if grade > 0}


def _read_jsonl(path: Path) -> list[dict[str, str]]:
    """Read a JSON-lines file."""
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_qrels(path: Path) -> dict[str, dict[str, int]]:
    """Read a BEIR qrels TSV into ``{query_id: {doc_id: grade}}``."""
    qrels: dict[str, dict[str, int]] = defaultdict(dict)
    with path.open(encoding="utf-8") as handle:
        reader = csv.reader(handle, delimiter="\t")
        header = next(reader, None)
        if header is None:
            raise ValueError(f"{path} is empty")
        for row in reader:
            if len(row) < 3:
                continue
            qrels[row[0]][row[1]] = int(row[2])
    return dict(qrels)


def load_beir(root: Path, split: str = "test") -> Collection:
    """Load a BEIR dataset directory.

    Only queries carrying at least one judgment are kept: an unjudged query
    contributes nothing but noise to every metric.
    """
    documents = tuple(
        Document(doc_id=str(r["_id"]), title=str(r.get("title", "")), text=str(r.get("text", "")))
        for r in _read_jsonl(root / "corpus.jsonl")
    )
    qrels = load_qrels(root / "qrels" / f"{split}.tsv")
    queries = tuple(
        Query(query_id=str(r["_id"]), text=str(r["text"]))
        for r in _read_jsonl(root / "queries.jsonl")
        if str(r["_id"]) in qrels
    )
    return Collection(documents=documents, queries=queries, qrels=qrels)
