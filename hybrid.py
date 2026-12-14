"""Weighted reciprocal rank fusion and optional clause-based reranking."""

import re

from evaluation import require

DEPTH = 50
LEXICAL_WEIGHT = 0.5
MAX_CLAUSES = 4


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
    def __init__(self, lexical, dense, rerank=False):
        self.rows = dense.rows
        self.lexical = lexical
        self.dense = dense
        self.rerank = rerank

    def search(self, question, k):
        require(type(k) is int and k > 0, "Invalid cutoff")
        depth = max(k, DEPTH)
        queries = [question]
        if self.rerank:
            queries.extend(clauses(question))
        dense_hits = self.dense.search_many(queries, depth)
        scores = {}
        for i, (query, hits) in enumerate(zip(queries, dense_hits, strict=True)):
            lexical_hits = self.lexical.search(query, depth)
            for ref, score in fuse([(hits, 1), (lexical_hits, LEXICAL_WEIGHT)]).items():
                if i == 0 or ref in scores:
                    scores[ref] = scores.get(ref, 0) + score
        return sorted(scores, key=scores.get, reverse=True)[:k]
