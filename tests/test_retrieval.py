import unittest
from itertools import pairwise
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from fastapi_docs_qa.retrieval import (
    BM25,
    Dense,
    Passage,
    chunks,
    corpus,
    evaluate,
    search_results,
)


class RetrievalTests(unittest.TestCase):
    def test_digest_before_indexing(self):
        with TemporaryDirectory() as work:
            folder = Path(work)
            (folder / "first-steps.md").write_text("edited")
            with self.assertRaisesRegex(ValueError, "digest"):
                corpus(folder)

    def test_markdown_boundaries_and_literal_headings(self):
        text = "# Page\n\n## One\n{* ../../demo.py *}\nalpha\n\n## Two\n```py\n# comment\n```\nbeta"
        rows = list(chunks("body", text))
        self.assertEqual([x.ref for x in rows], ["body:5-5", "body:8-11"])
        self.assertIn("Page", rows[1].heading)
        self.assertIn("Two", rows[1].heading)
        self.assertNotIn("demo.py", rows[0].text)
        self.assertIn("# comment", rows[1].text)

    def test_long_section_keeps_every_line(self):
        rows = list(chunks("body", "\n".join(["a" * 90] * 80)))
        self.assertGreater(len(rows), 1)
        self.assertEqual(rows[0].ref.split(":")[1].split("-")[0], "1")
        self.assertTrue(rows[-1].ref.endswith("-80"))
        self.assertTrue(all(len(p.text) <= 1200 for p in rows))
        self.assertTrue(
            all(
                int(a.ref.split("-")[-1]) >= int(b.ref.split(":")[1].split("-")[0])
                for a, b in pairwise(rows)
            )
        )

    def setUp(self):
        self.rows = [
            Passage("body:4-6", "Images", "upload pictures"),
            Passage("body:8-9", "Other", "flowers"),
        ]

    def test_keyword_disjunction_and_safe_input(self):
        search = BM25(self.rows)
        self.assertEqual(search.search('pictures "unknown":*', 5), ["body:4-6"])
        self.assertEqual(search.search("???", 5), [])
        with self.assertRaises(ValueError):
            search.search("example", -1)

    def test_dense_cosine_and_prefixes(self):
        def encode(values):
            return [
                {
                    "search_document: Images\nupload pictures": [1, 0],
                    "search_document: Other\nflowers": [3, 4],
                    "search_query: photography": [8, 0],
                }[v]
                for v in values
            ]

        search = Dense(self.rows, encode)
        self.assertEqual(search.search("photography", 2), ["body:4-6", "body:8-9"])

    def test_bad_vectors(self):
        for bad in (
            [],
            [[0, 0], [1, 1]],
            [[1, 2], [1]],
            [[float("nan")], [2]],
            [[True], [1]],
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                Dense(self.rows, lambda texts, bad=bad: bad)

    def test_no_draft_scoring_or_provider_call(self):
        with (
            patch(
                "fastapi_docs_qa.retrieval.load_dev", return_value=[{"status": "draft"}]
            ),
            self.assertRaisesRegex(ValueError, "draft"),
        ):
            evaluate(lambda: self.fail("loaded model for drafts"), 5)

    def test_metrics_account_for_misses_and_negatives(self):
        cases = [
            {
                "id": "D997",
                "question": "pictures",
                "kind": "single",
                "status": "verified",
                "evidence": ["body:4-6"],
            },
            {
                "id": "D998",
                "question": "pictures",
                "kind": "multi",
                "status": "verified",
                "evidence": ["body:4-6", "body:8-9"],
            },
            {
                "id": "D999",
                "question": "flowers",
                "kind": "unanswerable",
                "status": "verified",
                "evidence": [],
            },
        ]
        with patch("fastapi_docs_qa.retrieval.load_dev", return_value=cases):
            result = evaluate(lambda: BM25(self.rows), 5)
        self.assertEqual(result["mean_recall"], 0.75)
        self.assertEqual(result["multi_complete"], 0)
        self.assertEqual(result["unanswerable_with_hits"], 1)
        self.assertEqual(result["single_mrr"], 1)
        self.assertEqual(len(result["rows"]), 3)

    def test_query_only_returns_source_links(self):
        hits = search_results(BM25(self.rows), "pictures", 1)
        self.assertEqual(hits[0]["ref"], "body:4-6")
        self.assertIn("#L4-L6", hits[0]["url"])


class RepeatableBaselines(unittest.TestCase):
    def test_batching_preserves_row_order(self):
        rows = [
            Passage("body:4-6", "Images", "search with a long query"),
            Passage("body:8-9", "Other", "flowers"),
        ]

        def encode(values):
            return [[0, 1] if "flowers" in v else [1, 0] for v in values]

        self.assertEqual(Dense(rows, encode).search("flowers", 1), ["body:8-9"])

    def test_diagnostics_do_not_use_the_dev_labels(self):
        from fastapi_docs_qa.retrieval import probes

        with patch(
            "fastapi_docs_qa.retrieval.load_dev",
            side_effect=AssertionError("labels accessed"),
        ):
            report = probes(
                BM25([Passage("body:4-6", "Images", "pictures")]),
                ["pictures", "absent"],
                1,
            )
        self.assertEqual(report["rows"][0]["ranked"], ["body:4-6"])
        self.assertEqual(report["rows"][1]["ranked"], [])
        self.assertNotIn("mean_recall", report)

    def test_source_presentation_tags_excluded(self):
        text = "# Test\n```console\n$ <font color='red'>fastapi</font> dev\n```"
        self.assertNotIn("<font", next(chunks("body", text)).text)


class RecordedProbes(unittest.TestCase):
    def test_summary_does_not_consume_changed_probes(self):
        from fastapi_docs_qa.retrieval import summarize_probes

        report = {
            "mode": "ungraded",
            "build_s": 1,
            "engine": "bm25",
            "rows": [{"question": "Example?", "ms": 1, "ranked": []}],
        }
        with self.assertRaises(ValueError):
            summarize_probes(report, ["Different?"])

    def test_all_recorded_rankings_match_sources(self):
        import json

        from fastapi_docs_qa.evaluation import DATA, SOURCE, span
        from fastapi_docs_qa.retrieval import summarize_probes

        questions = (DATA / "probes.txt").read_text().splitlines()
        for engine in ("bm25", "nomic"):
            report = json.loads(
                (DATA.parent / "results" / (engine + ".json")).read_text()
            )
            self.assertEqual(report["engine"], engine)
            self.assertEqual(report["commit"], SOURCE["commit"])
            self.assertEqual(
                summarize_probes(report, questions)["queries"], len(questions)
            )
            for row in report["rows"]:
                for ref in row["ranked"]:
                    span(ref)
                self.assertEqual(len(row["ranked"]), len(set(row["ranked"])))
                self.assertLessEqual(len(row["ranked"]), report["k"])


class ContextTests(unittest.TestCase):
    def test_sibling_context_is_real_and_bounded(self):
        text = "# A\n" + "x" * 900 + "\nprior fact\n# B\nnext fact"
        first, second = chunks("body", text, layout="context")
        self.assertEqual(first.ref, "body:1-3")
        self.assertEqual(second.ref, "body:3-5")
        self.assertEqual(second.text, "prior fact\n# B\nnext fact")

    def test_heading_only_extends_first_window(self):
        text = "# A\n" + "x" * 1200 + "\nlast"
        first, second = chunks("body", text, layout="context")
        self.assertEqual(first.ref, "body:1-2")
        self.assertEqual(second.ref, "body:3-3")
        self.assertEqual(len(first.text), 1200)

    def test_context_never_borrows_parent_or_displaces_body(self):
        text = "# A\nparent\n## B\nsibling\n## C\n" + "x" * 1199
        _, child, full = chunks("body", text, layout="context")
        self.assertEqual(child.ref, "body:3-4")
        self.assertEqual(full.ref, "body:5-6")
        self.assertEqual(full.text, "x" * 1199)

    def test_layout_selects_the_same_passages_for_search_and_scoring(self):
        import json
        import sys
        from io import StringIO

        from fastapi_docs_qa.retrieval import main

        def run(*args):
            with (
                patch.object(sys, "argv", ["fastapi_docs_qa.retrieval.py", *args]),
                patch("sys.stdout", new_callable=StringIO) as out,
            ):
                main()
                return json.loads(out.getvalue())

        case = {
            "id": "D999",
            "kind": "single",
            "status": "verified",
            "question": "flowers",
            "evidence": ["body:1-2"],
        }
        for layout, score in (("original", 0), ("context", 1)):
            with (
                patch(
                    "fastapi_docs_qa.retrieval.corpus",
                    side_effect=lambda layout: list(
                        chunks("body", "# A\nflowers", layout=layout)
                    ),
                ),
                patch("fastapi_docs_qa.retrieval.load_dev", return_value=[case]),
            ):
                report = run("evaluate", "--layout", layout)
                hit = run("search", "flowers", "--layout", layout)[0]
                self.assertEqual(report["layout"], layout)
                self.assertEqual(report["mean_recall"], score)
                self.assertEqual(report["rows"][0]["ranked"], [hit["ref"]])

    def test_tail_limit_and_first_window_only(self):
        text = "# A\nold\n" + "t" * 400 + "\n# B\nnew\n" + "z" * 1200
        _, first, last = chunks("body", text, layout="context")
        self.assertEqual(first.ref, "body:3-5")
        self.assertEqual(first.text, "t" * 400 + "\n# B\nnew")
        self.assertEqual(last.ref, "body:6-6")
        self.assertEqual(last.text, "z" * 1200)
