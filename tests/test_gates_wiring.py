"""Gate wiring on a tiny fake corpus: no model weights needed."""

import math
import unittest
from unittest.mock import Mock, patch

from fastapi_docs_qa import gates
from fastapi_docs_qa.answer import CLARIFY, Semantic, bind_model, generate
from fastapi_docs_qa.hybrid import Hybrid
from fastapi_docs_qa.retrieval import BM25, Dense, Passage

VOCAB = ("file", "upload", "cookie", "cors", "origin", "title", "middleware", "body")
TEXTS = {
    "request-files:3-4": (
        "Request Files",
        ("Upload a file with File.", "Each upload file is spooled."),
    ),
    "cookie-params:3-4": (
        "Cookie Parameters",
        ("Read a cookie.", "Cookie is a Param."),
    ),
    "cors:3-4": ("CORS", ("Allow an origin with CORS.", "List each origin.")),
    "metadata:3-4": ("Metadata", ("Set the title.", "The title appears in docs.")),
    "middleware:3-4": (
        "Middleware",
        ("Add a middleware.", "A middleware wraps calls."),
    ),
    "body:3-4": ("Request Body", ("Declare a body model.", "The body is JSON.")),
}
UPLOAD = "How do I upload a file?"
VAGUE = "How do I change it?"


def encode(texts):
    return [[t.casefold().count(w) for w in VOCAB] + [0.1] for t in texts]


def rows():
    return [
        Passage(ref, heading, "\n".join(lines), ((3, lines[0]), (4, lines[1])))
        for ref, (heading, lines) in TEXTS.items()
    ]


def index():
    corpus = rows()
    return Hybrid(BM25(corpus), Dense(corpus, encode), use_clauses=True)


def ask(idx, model, question):
    passages = {p.ref: p for p in idx.rows}
    ranked = idx.search(question, 5)
    return generate(question, [passages[r] for r in ranked], bind_model(idx, model))


def config(**overrides):
    values = {
        "clarify": "spread",
        "decline": "weak",
        "pages": 99,
        "theta": -1.0,
        "coverage": 0.0,
    }
    values.update(overrides)
    return gates.Gated(**values)


class ScoredSearch(unittest.TestCase):
    def test_same_ranking_with_dense_cosines(self):
        idx = index()
        refs, cosines = idx.search_scored(UPLOAD, 5)
        self.assertEqual(refs, idx.search(UPLOAD, 5))
        vectors = dict(zip((r.ref for r in idx.rows), idx.dense.vectors, strict=True))
        (query,) = idx.dense.query_vectors([UPLOAD])
        expected = [math.sumprod(vectors[r], query) for r in refs]
        self.assertEqual(cosines, expected)
        self.assertEqual(idx.last_scored, (UPLOAD, refs, cosines))

    def test_dense_search_unchanged(self):
        idx = index()
        (query,) = idx.dense.query_vectors([UPLOAD])
        self.assertEqual(idx.dense.search(UPLOAD, 3), idx.dense._rank(query, 3))


class SemanticRank(unittest.TestCase):
    def test_call_still_applies_guided_rules(self):
        lines = {"request-files:3-3": "Upload a file with File."}
        model = Semantic(encode)
        self.assertEqual(model(UPLOAD, dict(lines, x="y"))["action"], "clarify")
        answer = model.rank(UPLOAD, {**lines, "body:3-3": "Declare a body model."})
        self.assertEqual(answer["claims"][0]["ref"], "request-files:3-3")
        self.assertGreater(model.best, 0)


class GatedModel(unittest.TestCase):
    def test_short_question_reaches_the_answer_path(self):
        idx = index()
        self.assertEqual(ask(idx, Semantic, UPLOAD)["action"], "clarify")
        out = ask(idx, config(), UPLOAD)
        self.assertEqual(out["action"], "answer")
        self.assertIn("request-files:3-3", out["citations"])

    def test_spread_gate_clarifies_with_the_generic_text(self):
        out = ask(index(), config(pages=1), VAGUE)
        self.assertEqual((out["action"], out["text"]), ("clarify", CLARIFY))

    def test_identifier_overrides_spread(self):
        out = ask(index(), config(pages=1), "What does UploadFile do?")
        self.assertNotEqual(out["action"], "clarify")

    def test_margin_gate(self):
        model = config(clarify="margin", pages=None, tau=1.0)
        self.assertEqual(ask(index(), model, VAGUE)["action"], "clarify")
        # "file" is a heading term, so the question names a feature.
        self.assertEqual(ask(index(), model, UPLOAD)["action"], "answer")

    def test_weak_evidence_declines(self):
        self.assertEqual(ask(index(), config(theta=2.0), UPLOAD)["action"], "decline")
        question = "How do I upload a file with rate limiting quotas?"
        out = ask(index(), config(coverage=0.9), question)
        self.assertEqual(out["action"], "decline")

    def test_cascade_asks_the_verifier_only_inside_the_band(self):
        verifier = Mock(return_value={"action": "decline", "text": "no"})

        def model(low, high):
            return config(
                decline="cascade",
                theta=None,
                low=low,
                high=high,
                verifier=lambda _: verifier,
            )

        self.assertEqual(ask(index(), model(-2.0, -1.0), UPLOAD)["action"], "answer")
        verifier.assert_not_called()
        self.assertEqual(ask(index(), model(-1.0, 2.0), UPLOAD)["action"], "decline")
        verifier.assert_called_once()

    def test_cascade_ignores_verifier_answers(self):
        verifier = Mock(return_value={"action": "clarify", "text": "which?"})
        model = config(
            decline="cascade",
            theta=None,
            low=-1.0,
            high=2.0,
            verifier=lambda _: verifier,
        )
        out = ask(index(), model, UPLOAD)
        self.assertEqual(out["action"], "answer")
        verifier.assert_called_once()

    def test_reuses_the_last_search(self):
        idx = index()
        with patch.object(idx, "search_scored", wraps=idx.search_scored) as scored:
            ask(idx, config(), UPLOAD)
        scored.assert_not_called()

    def test_requires_dense_retrieval(self):
        with self.assertRaises(ValueError):
            bind_model(BM25(rows()), config())

    def test_rejects_bad_configs(self):
        for bad in (
            {"clarify": "length"},
            {"decline": "overlap"},
            {"pages": None},
            {"theta": None},
            {"decline": "cascade", "low": None, "high": 1.0},
        ):
            with self.subTest(bad), self.assertRaises(ValueError):
                config(**bad)


if __name__ == "__main__":
    unittest.main()
