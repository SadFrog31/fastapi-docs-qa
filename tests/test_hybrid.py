import unittest

from fastapi_docs_qa.hybrid import CLAUSE_FUSION, Hybrid, canonical, clauses, fuse


class HybridTests(unittest.TestCase):
    def test_agreement_and_stable_ties(self):
        scores = fuse([(["a", "c"], 1), (["b", "c"], 1)])
        self.assertEqual(list(scores), ["c", "a", "b"])
        self.assertEqual(list(fuse([(["x"], 1), ([], 1)])), ["x"])

    def test_clause_fusion_only_promotes_existing_candidates(self):
        from unittest.mock import Mock

        dense, lexical = Mock(), Mock()
        dense.search_many.return_value = [["a", "b"], ["b", "c"], ["c", "b"]]
        lexical.search.return_value = []
        index = Hybrid(lexical, dense, use_clauses=True)
        self.assertEqual(
            index.search("Read the cookie and send a header.", 5), ["b", "a"]
        )
        dense.search_many.assert_called_once()
        with self.assertRaises(ValueError):
            index.search("test", 0)

    def test_clause_boundaries(self):
        self.assertEqual(
            clauses("Read the cookie and send a header."),
            ["Read the cookie", "send a header."],
        )
        self.assertEqual(clauses("What is Depends?"), [])
        self.assertEqual(clauses("A and B"), [])

    def test_batch_keeps_query_order_and_uses_query_prefix(self):
        from fastapi_docs_qa.retrieval import Dense, Passage

        calls = []

        def encode(texts):
            calls.append(texts)
            return [[1, 0] if "red" in t else [0, 1] for t in texts]

        index = Dense(
            [Passage("a:1-1", "", "red"), Passage("b:1-1", "", "blue")], encode
        )
        self.assertEqual(index.search_many(["blue", "red"], 1), [["b:1-1"], ["a:1-1"]])
        self.assertEqual(calls[-1], ["search_query: blue", "search_query: red"])

    def test_hybrid_skips_clauses_and_weights_lexical(self):
        from unittest.mock import Mock

        dense, lexical = Mock(), Mock()
        dense.search_many.return_value = [["a", "b", "c"]]
        lexical.search.return_value = ["b", "d"]
        question = "Read the cookie and send a header."
        self.assertEqual(
            Hybrid(lexical, dense).search(question, 4), ["b", "a", "c", "d"]
        )
        dense.search_many.assert_called_once_with([question], 50)

    def test_clause_count_is_bounded(self):
        question = " and ".join(f"read item {i}" for i in range(10))
        self.assertEqual(len(clauses(question)), 4)

    def test_rerank_is_a_deprecated_alias(self):
        self.assertEqual(canonical("rerank"), CLAUSE_FUSION)
        self.assertEqual(canonical(CLAUSE_FUSION), CLAUSE_FUSION)
        self.assertEqual(canonical("bm25"), "bm25")
