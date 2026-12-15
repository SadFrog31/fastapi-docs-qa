import json
import unittest
from unittest.mock import patch

from fastapi_docs_qa import ollama, verify
from fastapi_docs_qa.answer import DECLINE, generate
from fastapi_docs_qa.retrieval import chunks
from fastapi_docs_qa.verify import Verified, decide

LINES = {
    "body:3-3": "Declare the body with a Pydantic model.",
    "body:4-4": "Use Body(embed=True) to expect a key.",
    "body:5-5": "Each field becomes a JSON key.",
}


def fact(refs, need="what to use"):
    return {"need": need, "refs": refs}


def raw(verdict="answer", facts=None, clarification=""):
    return {
        "facts": facts if facts is not None else [fact(["body:3-3"])],
        "verdict": verdict,
        "clarification": clarification,
    }


class DecideTests(unittest.TestCase):
    def test_answer_quotes_the_cited_source_lines(self):
        out, trace = decide(
            raw(facts=[fact(["body:4-4", "body:3-3"]), fact(["body:5-5"], "keys")]),
            LINES,
        )
        self.assertEqual(out["action"], "answer")
        self.assertEqual(
            [c["ref"] for c in out["claims"]], ["body:4-4", "body:5-5", "body:3-3"]
        )
        self.assertEqual(out["claims"][0]["text"], LINES["body:4-4"])
        self.assertEqual(trace["verdict"], "answer")

    def test_claims_are_capped_at_four(self):
        lines = {f"body:{n}-{n}": f"line {n}" for n in range(1, 9)}
        out, _ = decide(raw(facts=[fact(list(lines))]), lines)
        self.assertEqual(len(out["claims"]), 4)

    def test_answer_with_an_unsupported_fact_becomes_a_decline(self):
        out, trace = decide(
            raw(facts=[fact(["body:3-3"]), fact([], "the byte limit")]), LINES
        )
        self.assertEqual(out["action"], "decline")
        self.assertTrue(trace["downgraded"])

    def test_unknown_keys_support_nothing(self):
        out, trace = decide(raw(facts=[fact(["body:99-99"])]), LINES)
        self.assertEqual(out["action"], "decline")
        self.assertEqual(trace["unknown_refs"], ["body:99-99"])
        out, _ = decide(raw(facts=[fact(["body:99-99", "body:4-4"])]), LINES)
        self.assertEqual([c["ref"] for c in out["claims"]], ["body:4-4"])

    def test_decline_and_clarify(self):
        out, trace = decide(raw("decline", [fact([])]), LINES)
        self.assertEqual(out["action"], "decline")
        self.assertFalse(trace["downgraded"])
        out, _ = decide(raw("clarify", clarification=" Body or query? "), LINES)
        self.assertEqual(out, {"action": "clarify", "text": "Body or query?"})

    def test_structural_problems_are_errors(self):
        bad = [
            "not an object",
            raw(verdict="maybe"),
            raw(facts=[]),
            raw(facts=[fact(["body:3-3"])] * 5),
            raw(facts=[{"need": "", "refs": []}]),
            raw(facts=[{"need": "x", "refs": "body:3-3"}]),
            {**raw(), "clarification": None},
            raw("clarify", clarification=""),
            raw("clarify", clarification="x" * 301),
        ]
        for value in bad:
            with self.subTest(value=value), self.assertRaises(ValueError):
                decide(value, LINES)


class VerifiedTests(unittest.TestCase):
    def setUp(self):
        self.rows = list(
            chunks(
                "body",
                "# Input\n{* include *}\nUse a model for the request body.\n\n## Output\nChoose a response model.",
                layout="context",
            )
        )

    def test_model_sees_evidence_and_candidates_and_errors_surface(self):
        seen = {}

        def select(question, lines):
            return {"action": "answer", "claims": [{"ref": "body:3-3", "text": "x"}]}

        def ask(question, lines, candidates):
            seen.update(question=question, lines=lines, candidates=candidates)
            return raw(facts=[fact(["body:3-3"])])

        model = Verified(select, ask)
        result = generate("What is needed?", self.rows, model)
        self.assertEqual(result["action"], "answer")
        self.assertEqual(result["citations"], ["body:3-3"])
        self.assertEqual(seen["candidates"], ["body:3-3"])
        self.assertIn("body:3-3", seen["lines"])
        assert model.last is not None
        self.assertEqual(model.last["candidates"], ["body:3-3"])

        model = Verified(select, lambda *_: raw(verdict="maybe"))
        self.assertEqual(generate("What?", self.rows, model)["action"], "error")
        assert model.last is not None
        self.assertIn("error", model.last)

    def test_decline_uses_the_standard_text(self):
        model = Verified(
            lambda *_: {"action": "clarify", "text": "x"}, lambda *_: raw("decline")
        )
        result = generate("What is needed?", self.rows, model)
        self.assertEqual((result["action"], result["text"]), ("decline", DECLINE))
        assert model.last is not None
        self.assertEqual(model.last["candidates"], [])

    def test_request_uses_the_schema_and_pinned_options(self):
        tags = {
            "models": [
                {
                    "name": ollama.MODEL,
                    "digest": ollama.DIGEST,
                    "details": {"format": "gguf"},
                }
            ]
        }
        reply = {"done": True, "message": {"content": json.dumps(raw())}}
        with patch.object(ollama, "request", side_effect=[tags, reply]) as request:
            self.assertEqual(verify.ask_model("Q?", LINES, ["body:3-3"]), raw())
        _, payload = request.call_args.args
        self.assertEqual(payload["format"], verify.SCHEMA)
        self.assertEqual(payload["options"]["temperature"], 0)
        self.assertEqual(payload["messages"][0]["content"], verify.PROMPT)
        body = json.loads(payload["messages"][1]["content"])
        self.assertEqual(
            body, {"question": "Q?", "evidence": LINES, "candidates": ["body:3-3"]}
        )
