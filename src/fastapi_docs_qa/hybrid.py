"""Weighted reciprocal rank fusion, optionally with clause-based rank fusion.

`clause-fusion` fuses rankings for the full question and for each of its
clauses. It reorders the same candidate pool; it is not a learned reranker.
"""

import re

from .evaluation import require

DEPTH = 50
LEXICAL_WEIGHT = 0.5
MAX_CLAUSES = 4
CLAUSE_FUSION = "clause-fusion"
# Deprecated engine names accepted on input. Archived reports keep them.
ALIASES = {"rerank": CLAUSE_FUSION}


def canonical(engine):
    return ALIASES.get(engine, engine)


def clauses(question):
    if not re.search(r"\s+(?:and|but)\s+", question, re.IGNORECASE):
        return []
    parts = re.split(r"\s+(?:and|but)\s+|(?<=[.?])\s+", question, flags=re.IGNORECASE)
    return list(dict.fromkeys(s for s in parts if len(s.split()) >= 3))[:MAX_CLAUSES]


def fuse(rankings):
    """Add weighted reciprocal ranks, preserving first appearance on ties."""
    scores = {}
    for refs, weight in rankings:
        for rank, ref in enumerate(refs, 1):
            scores[ref] = scores.get(ref, 0) + weight / (1 + rank)
    return dict(sorted(scores.items(), key=lambda pair: -pair[1]))


class Hybrid:
    def __init__(self, lexical, dense, use_clauses=False):
        self.rows = dense.rows
        self.lexical = lexical
        self.dense = dense
        self.use_clauses = use_clauses
        # Last search, read by gates.Gated. Shared mutable state: safe with the
        # service's single worker, not with concurrent searches on one index.
        self.last_scored: tuple[str, list[str], list[float]] | None = None

    def search(self, question, k):
        return self._search(question, k)[0]

    def search_scored(self, question, k):
        """The same ranking plus the full question's dense cosine per passage."""
        return self._search(question, k)

    def _search(self, question, k):
        require(type(k) is int and k > 0, "Invalid cutoff")
        depth = max(k, DEPTH)
        queries = [question]
        if self.use_clauses:
            queries.extend(clauses(question))
        dense_hits = self.dense.search_many(queries, depth)
        scores = {}
        for i, (query, hits) in enumerate(zip(queries, dense_hits, strict=True)):
            lexical_hits = self.lexical.search(query, depth)
            for ref, score in fuse([(hits, 1), (lexical_hits, LEXICAL_WEIGHT)]).items():
                if i == 0 or ref in scores:
                    scores[ref] = scores.get(ref, 0) + score
        refs = sorted(scores, key=lambda ref: scores[ref], reverse=True)[:k]
        cosines = self.dense.cosines(self.dense.query_vector(question), refs)
        # Read by gates.Gated so the answer stage does not retrieve twice.
        self.last_scored = (question, refs, cosines)
        return refs, cosines
