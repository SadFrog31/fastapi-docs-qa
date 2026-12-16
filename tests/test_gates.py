import unittest
from unittest.mock import Mock

from fastapi_docs_qa import gates
from fastapi_docs_qa.retrieval import Passage

UPLOAD = "How do I upload a file?"
VAGUE = "How do I change it?"
SPREAD = [f"page-{n}:1-5" for n in range(5)]
FOCUSED = ["request-files:1-5", "request-files:6-9", "request-forms:1-3"] * 2


class Named(unittest.TestCase):
    def test_identifiers(self):
        for question in (
            "What does Depends do?",
            "How do I add CORS middleware?",
            "What does jsonable_encoder do?",
            "How do I use `Body` here?",
            "Why does UploadFile fail?",
        ):
            self.assertTrue(gates.identifiers(question), question)
        for question in (
            UPLOAD,
            "Where do I put the ID in this request?",
            "Should my function use async def?",
            "I need help.",
        ):
            self.assertFalse(gates.identifiers(question), question)

    def test_heading_terms(self):
        rows = [
            Passage("request-files:1-5", "Request Files > Define File Parameters", "")
        ]
        self.assertEqual(
            gates.heading_terms(rows), {"request", "file", "define", "parameter"}
        )

    def test_named_feature_uses_identifiers_or_headings(self):
        headings = {"file", "cors"}
        self.assertTrue(gates.named_feature(UPLOAD, headings))
        self.assertTrue(gates.named_feature("What does Depends do?", set()))
        self.assertFalse(gates.named_feature(VAGUE, headings))


class ClarifySpread(unittest.TestCase):
    def test_spread_without_identifier_clarifies(self):
        self.assertTrue(gates.clarify_spread(VAGUE, SPREAD, pages=4))

    def test_focused_retrieval_answers(self):
        self.assertFalse(gates.clarify_spread(UPLOAD, FOCUSED, pages=4))

    def test_identifier_answers_even_when_spread(self):
        self.assertFalse(gates.clarify_spread("What does Depends do?", SPREAD, pages=4))

    def test_only_top_five_count(self):
        refs = FOCUSED[:5] + SPREAD
        self.assertFalse(gates.clarify_spread(VAGUE, refs, pages=4))


class ClarifyMargin(unittest.TestCase):
    FLAT = (0.61, 0.60, 0.60, 0.59, 0.59)
    PEAKED = (0.80, 0.55, 0.54, 0.52, 0.50)

    def test_flat_scores_without_feature_clarify(self):
        self.assertTrue(gates.clarify_margin(VAGUE, self.FLAT, set(), tau=0.05))

    def test_peaked_scores_answer(self):
        self.assertFalse(gates.clarify_margin(VAGUE, self.PEAKED, set(), tau=0.05))

    def test_named_feature_answers(self):
        self.assertFalse(gates.clarify_margin(UPLOAD, self.FLAT, {"file"}, tau=0.05))

    def test_needs_scores(self):
        with self.assertRaises(ValueError):
            gates.clarify_margin(VAGUE, [], set(), tau=0.05)


class WeakEvidence(unittest.TestCase):
    TOP = "Create file parameters the same way you would for Body or Form."

    def test_low_similarity_declines(self):
        self.assertTrue(
            gates.weak_evidence(UPLOAD, 0.40, self.TOP, theta=0.5, coverage=0.0)
        )

    def test_strong_evidence_answers(self):
        self.assertFalse(
            gates.weak_evidence(UPLOAD, 0.70, self.TOP, theta=0.5, coverage=0.5)
        )

    def test_low_term_coverage_declines(self):
        question = "How do I add rate limiting to file uploads?"
        self.assertTrue(
            gates.weak_evidence(question, 0.70, self.TOP, theta=0.5, coverage=0.5)
        )

    def test_question_without_terms_skips_coverage(self):
        self.assertFalse(
            gates.weak_evidence("How do I?", 0.70, self.TOP, theta=0.5, coverage=0.9)
        )


class CascadeDecline(unittest.TestCase):
    def test_outside_band_never_calls_verifier(self):
        verifier = Mock(return_value=False)
        self.assertTrue(gates.cascade_decline(0.2, verifier, low=0.4, high=0.6))
        self.assertFalse(gates.cascade_decline(0.8, verifier, low=0.4, high=0.6))
        verifier.assert_not_called()

    def test_inside_band_uses_only_the_verifier_decline(self):
        for declines in (True, False):
            verifier = Mock(return_value=declines)
            self.assertEqual(
                gates.cascade_decline(0.5, verifier, low=0.4, high=0.6), declines
            )
            verifier.assert_called_once_with()

    def test_band_must_be_ordered(self):
        with self.assertRaises(ValueError):
            gates.cascade_decline(0.5, Mock(), low=0.6, high=0.4)


if __name__ == "__main__":
    unittest.main()
