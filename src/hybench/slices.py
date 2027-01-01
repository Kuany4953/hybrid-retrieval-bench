"""Splitting queries by whether they carry a technical identifier.

The aggregate nDCG of two retrievers can be near-identical while they fail on
completely different queries. This benchmark is interested in one specific
split: queries containing acronyms, gene or protein symbols, or dotted
identifiers, where lexical matching has a structural advantage.

An embedding maps ``BRCA1`` to a point near other gene names, which is
exactly wrong when the user wants that gene and no other. Exact-token
matching has no such failure mode. Reporting the slice separately shows
whether hybrid fusion actually recovers that, or only appears to on average.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from hybench.corpus import Query

#: A letter-digit mixture: BRCA1, p53, CD4, IL-6, COVID-19.
_ALNUM_MIX = re.compile(r"\b(?=[A-Za-z0-9-]*[A-Za-z])(?=[A-Za-z0-9-]*\d)[A-Za-z][A-Za-z0-9-]{1,}\b")

#: An all-caps run of 2-6 letters: HIV, TNF, PCR. Case matters, so this is
#: applied to the original text, never the lowercased tokens.
_ACRONYM = re.compile(r"\b[A-Z]{2,6}\b")

#: A dotted or slashed identifier: 10.1038/nature12373, v1.2.3.
_DOTTED = re.compile(r"\b[A-Za-z0-9]+(?:[./][A-Za-z0-9]+){1,}\b")


def identifiers_in(text: str) -> list[str]:
    """Return the identifier-like spans found in ``text``."""
    found: list[str] = []
    for pattern in (_ALNUM_MIX, _ACRONYM, _DOTTED):
        found.extend(m.group(0) for m in pattern.finditer(text))
    return sorted(set(found))


def has_identifier(text: str) -> bool:
    """Whether ``text`` carries at least one identifier-like token."""
    return bool(identifiers_in(text))


@dataclass(frozen=True, slots=True)
class QuerySlice:
    """A named subset of the query set."""

    name: str
    query_ids: frozenset[str]

    def __len__(self) -> int:
        """Number of queries in the slice."""
        return len(self.query_ids)


def split_by_identifier(queries: tuple[Query, ...]) -> tuple[QuerySlice, QuerySlice]:
    """Partition queries into those bearing identifiers and those without."""
    with_id = frozenset(q.query_id for q in queries if has_identifier(q.text))
    without = frozenset(q.query_id for q in queries) - with_id
    return (
        QuerySlice(name="identifier-bearing", query_ids=with_id),
        QuerySlice(name="plain-language", query_ids=without),
    )
