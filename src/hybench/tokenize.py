"""Tokenisation, kept deliberately conservative.

Standard IR pipelines lowercase and split on non-alphanumerics, which quietly
destroys the tokens this benchmark is about. ``BRCA1`` becomes ``brca`` and
``1``; ``CD4+`` loses its marker; ``10.1038/nature12373`` shatters. Those are
exactly the identifiers where lexical matching beats embeddings, so the
tokenizer keeps alphanumeric runs intact rather than splitting letters from
digits.
"""

from __future__ import annotations

import re

_TOKEN = re.compile(r"[A-Za-z0-9]+(?:[-_./][A-Za-z0-9]+)*")

#: Closed-class words carry no discriminative weight and inflate document
#: length, which BM25 penalises. Kept short on purpose: an aggressive list
#: removes terms that matter in technical queries.
STOPWORDS: frozenset[str] = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has",
    "have", "in", "is", "it", "its", "of", "on", "or", "that", "the", "to",
    "was", "were", "will", "with", "this", "these", "those", "which", "who",
    "whom", "what", "when", "where",
})


def tokenize(text: str, *, drop_stopwords: bool = True) -> list[str]:
    """Split ``text`` into lowercase tokens, keeping identifiers whole."""
    tokens = [m.group(0).lower() for m in _TOKEN.finditer(text)]
    if drop_stopwords:
        return [t for t in tokens if t not in STOPWORDS]
    return tokens
