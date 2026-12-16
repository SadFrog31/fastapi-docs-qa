"""v3 acceptance on the real dense pipeline (needs NOMIC_GGUF; CPU only).

The two short questions fail on the current default (the length rule asks for
clarification). Remove `expectedFailure` when DENSE_DEFAULT changes at freeze-v3.
"""

import os
import unittest

from fastapi_docs_qa.answer import DENSE_DEFAULT, bind_model, generate
from fastapi_docs_qa.evaluation import load_dev
from fastapi_docs_qa.retrieval import build


@unittest.skipUnless(os.getenv("NOMIC_GGUF"), "requires local Nomic weights")
class DenseDefault(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.index = build("clause-fusion", "context")
        cls.model = bind_model(cls.index, DENSE_DEFAULT)
        cls.passages = {p.ref: p for p in cls.index.rows}

    def action(self, question):
        ranked = self.index.search(question, 5)
        passages = [self.passages[r] for r in ranked]
        return generate(question, passages, self.model)["action"]

    @unittest.expectedFailure
    def test_upload_question_is_answered(self):
        self.assertEqual(self.action("How do I upload a file?"), "answer")

    @unittest.expectedFailure
    def test_required_query_question_is_answered(self):
        question = "How do I make a query parameter required?"
        self.assertEqual(self.action(question), "answer")

    def test_development_ambiguous_question_still_clarifies(self):
        (case,) = [c for c in load_dev() if c["id"] == "D043"]
        self.assertEqual(case["kind"], "ambiguous")
        self.assertEqual(self.action(case["question"]), "clarify")


if __name__ == "__main__":
    unittest.main()
