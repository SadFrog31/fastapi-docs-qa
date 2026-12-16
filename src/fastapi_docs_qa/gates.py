"""v3 answer-stage gates: clarify (F1) and answerability (F2) candidates.

Pure functions over retrieval signals, one per candidate. Thresholds are
required keyword arguments with no defaults: their grids are pre-registered in
DECISIONS.md and tuned on development and short-dev data.
"""

import math
import re
from collections.abc import Callable, Iterable, Sequence
from typing import Any

from .answer import CLARIFY, CONTEXT_K, DECLINE, Semantic, terms
from .evaluation import require
from .retrieval import Passage
from .verify import Verified

# The guided selector's identifier pattern, plus backticked names and
# capitalized words of three or more letters that do not start a sentence.
IDENTIFIER = re.compile(r"\b(?:[A-Z][a-z]+[A-Z]\w*|[A-Z]{2,}[a-z]\w*|\w+_\w+|\d{3})\b")
NAME = re.compile(r"`([^`]+)`|(?<![.?!]\s)(?<!^)\b([A-Z][A-Za-z]{2,})\b")


def identifiers(question: str) -> set[str]:
    found = {m.casefold() for m in IDENTIFIER.findall(question)}
    for quoted, word in NAME.findall(question.strip()):
        found.add((quoted or word).casefold())
    return found


def heading_terms(rows: Iterable[Passage]) -> set[str]:
    """Content terms of every indexed heading: the corpus's feature names."""
    return set().union(*(terms(row.heading) for row in rows))


def named_feature(question: str, headings: set[str]) -> bool:
    return bool(identifiers(question) or terms(question) & headings)


def clarify_spread(question: str, refs: Sequence[str], *, pages: int) -> bool:
    """F1-A: no identifier, and the top 5 passages span at least `pages` pages."""
    spread = {ref.split(":")[0] for ref in refs[:5]}
    return not identifiers(question) and len(spread) >= pages


def clarify_margin(
    question: str, cosines: Sequence[float], headings: set[str], *, tau: float
) -> bool:
    """F1-B: no named feature, and the top hit barely stands out of the top 5."""
    top = list(cosines[:5])
    require(bool(top), "Missing retrieval scores")
    margin = top[0] - sum(top) / len(top)
    return not named_feature(question, headings) and margin < tau


def weak_evidence(
    question: str, best_cosine: float, top_text: str, *, theta: float, coverage: float
) -> bool:
    """F2-a: the best line is dissimilar, or the top passage misses query terms."""
    if best_cosine < theta:
        return True
    query = terms(question)
    if not query:
        return False
    return len(query & terms(top_text)) / len(query) < coverage


def cascade_decline(
    score: float, verifier_declines: Callable[[], bool], *, low: float, high: float
) -> bool:
    """F2-b: decide by score outside [low, high]; inside, ask the verifier.

    Only the verifier's decline decision is used. Its answer and clarification
    outputs are ignored by the caller.
    """
    require(low <= high, "Band must satisfy low <= high")
    if score < low:
        return True
    if score > high:
        return False
    return bool(verifier_declines())


NEEDS = {
    "spread": ("pages",),
    "margin": ("tau",),
    "weak": ("theta", "coverage"),
    "cascade": ("coverage", "low", "high"),
}


class Gated:
    """Opt-in semantic answering with one F1 and one F2 candidate.

    Replaces guided's length rule and word-overlap decline. Answers still come
    from Semantic.rank. Cascade uses its coverage check, then the best line's
    cosine against [low, high]; inside the band only the verifier's decline
    decision is adopted.
    """

    def __init__(
        self,
        clarify: str,
        decline: str,
        *,
        pages: int | None = None,
        tau: float | None = None,
        theta: float | None = None,
        coverage: float | None = None,
        low: float | None = None,
        high: float | None = None,
        verifier: Callable[[Callable], Callable] = Verified,
    ):
        require(clarify in ("spread", "margin"), "Unknown clarify gate")
        require(decline in ("weak", "cascade"), "Unknown decline gate")
        self.settings = {
            "pages": pages,
            "tau": tau,
            "theta": theta,
            "coverage": coverage,
            "low": low,
            "high": high,
        }
        for name in NEEDS[clarify] + NEEDS[decline]:
            require(
                self.settings[name] is not None, f"{clarify}/{decline} needs {name}"
            )
        self.clarify = clarify
        self.decline = decline
        self.verifier = verifier

    def bind(self, index) -> "BoundGated":
        require(
            hasattr(index, "dense") and hasattr(index, "search_scored"),
            "Gated selection requires --engine clause-fusion",
        )
        return BoundGated(self, index)


class BoundGated:
    def __init__(self, config: Gated, index):
        self.config = config
        self.index = index
        self.semantic = Semantic(index.dense.encode)
        self.verify = config.verifier(self.semantic.rank)
        self.passages = {p.ref: p for p in index.rows}
        self.headings = heading_terms(index.rows)

    def signals(self, question: str) -> tuple[list[str], list[float]]:
        last = self.index.last_scored
        if last is not None and last[0] == question and len(last[1]) >= CONTEXT_K:
            return last[1][:CONTEXT_K], last[2][:CONTEXT_K]
        return self.index.search_scored(question, CONTEXT_K)

    def __call__(self, question: str, lines: dict[str, str]) -> dict[str, Any]:
        c, s = self.config, self.config.settings
        refs, cosines = self.signals(question)
        if c.clarify == "spread":
            vague = clarify_spread(question, refs, pages=s["pages"])
        else:
            vague = clarify_margin(question, cosines, self.headings, tau=s["tau"])
        if vague:
            return {"action": "clarify", "text": CLARIFY}
        proposal = self.semantic.rank(question, lines)
        best = self.semantic.best
        top = self.passages[refs[0]].text
        if c.decline == "weak":
            weak = weak_evidence(
                question, best, top, theta=s["theta"], coverage=s["coverage"]
            )
        else:
            weak = weak_evidence(
                question, best, top, theta=-math.inf, coverage=s["coverage"]
            ) or cascade_decline(
                best,
                lambda: self.verify(question, lines)["action"] == "decline",
                low=s["low"],
                high=s["high"],
            )
        return {"action": "decline", "text": DECLINE} if weak else proposal
