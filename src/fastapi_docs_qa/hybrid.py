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

    def search(self, question, k):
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
        return sorted(scores, key=lambda ref: scores[ref], reverse=True)[:k]
