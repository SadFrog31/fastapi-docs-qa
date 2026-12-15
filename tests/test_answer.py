import unittest
from unittest.mock import Mock, patch

from fastapi_docs_qa.answer import evidence, extract, generate, run_dev, summarize
from fastapi_docs_qa.retrieval import chunks


class GenerationTests(unittest.TestCase):
    def setUp(self):
        self.rows = list(
            chunks(
                "body",
                "# Input\n{* include *}\nUse a model for the request body.\n\n## Output\nChoose a response model.",
                layout="context",
            )
        )

    def test_only_visible_body_lines_and_no_duplicate_context(self):
        self.assertEqual(
            evidence(self.rows),
            {
                "body:3-3": "Use a model for the request body.",
                "body:6-6": "Choose a response model.",
            },
        )

    def test_exact_quote_and_link(self):
        out = generate("Which model handles the request body?", self.rows)
        self.assertEqual(out["action"], "answer")
        self.assertIn("Use a model for the request body.", out["text"])
        self.assertEqual(out["citations"][0], "body:3-3")
        self.assertIn("#L3-L3", out["links"][0])

    def test_missing_ambiguous_and_empty_context(self):
        self.assertEqual(
            generate("How do I configure a rocket engine?", self.rows)["action"],
            "decline",
        )
        self.assertEqual(
            generate("How do I change it?", self.rows)["action"], "clarify"
        )
        model = Mock()
        self.assertEqual(
            generate("Which response model?", [], model)["action"], "decline"
        )
        model.assert_not_called()

    def test_invalid_claims_fail_closed(self):
        for ref in ["body:2-2", "body:7-7", "unknown:1-1", None]:
            model = Mock(
                return_value={
                    "action": "answer",
                    "claims": [{"text": "Made up", "ref": ref}],
                }
            )
            with self.subTest(ref=ref):
                out = generate("Which response model?", self.rows, model)
                self.assertEqual(out["action"], "error")
                self.assertEqual(out["citations"], [])
        self.assertEqual(
            generate("x", self.rows, Mock(side_effect=TimeoutError))["action"], "error"
        )

    def test_clarify_and_decline_never_cite(self):
        for action in ["clarify", "decline"]:
            model = Mock(return_value={"action": action, "text": "Which source?"})
            self.assertEqual(generate("x", self.rows, model)["action"], action)
            model.return_value["claims"] = [{"text": "claim", "ref": "body:3-3"}]
            self.assertEqual(generate("x", self.rows, model)["action"], "error")

    def test_drafts_block_retrieval(self):
        with (
            patch(
                "fastapi_docs_qa.answer.load_dev", return_value=[{"status": "draft"}]
            ),
            self.assertRaisesRegex(ValueError, "verified"),
        ):
            run_dev(lambda: self.fail("index built"), extract)

    def test_errors_count_and_unreviewed_answers_are_pending(self):
        from fastapi_docs_qa.evaluation import load_dev

        cases = load_dev()
        rows = [
            {
                "id": c["id"],
                "action": "error",
                "text": "",
                "citations": [],
                "ranked": [],
            }
            for c in cases
        ]
        rows[0].update(
            action="answer", text="A claim", citations=["body:3-3"], ranked=["body:3-3"]
        )
        report = summarize(rows, cases)
        self.assertEqual(report["errors"], len(cases) - 1)
        self.assertEqual(report["pending"], 1)
        self.assertIsNone(report["success_rate"])
        rows[0].update(correct=True, supported=False)
        self.assertEqual(summarize(rows, cases)["success_rate"], 0)

    def test_citations_count_against_the_whole_answer_context(self):
        from fastapi_docs_qa.evaluation import load_dev

        cases = load_dev()
        context = [f"body:{n}-{n}" for n in range(1, 11)]  # ten passages
        rows = [
            {"id": c["id"], "action": "error", "text": "", "citations": [],
             "ranked": context}
            for c in cases
        ]  # fmt: skip
        rows[0].update(action="answer", text="A claim", citations=["body:7-7"])
        report = summarize(rows, cases)
        self.assertEqual(report["citation_valid"], 1)
        rows[0].update(correct=True, supported=True)
        report = summarize(rows, cases)
        self.assertEqual(report["citation_valid"], 1)

    def test_local_model_receives_only_question_and_visible_evidence(self):
        import json

        from fastapi_docs_qa import ollama
        from fastapi_docs_qa.answer import qwen

        tags = {
            "models": [
                {
                    "name": ollama.MODEL,
                    "digest": ollama.DIGEST,
                    "details": {"format": "gguf"},
                }
            ]
        }
        reply = {
            "done": True,
            "message": {
                "content": json.dumps(
                    {
                        "action": "answer",
                        "claims": [{"text": "Use a model", "ref": "body:3-3"}],
                    }
                )
            },
        }
        with patch(
            "fastapi_docs_qa.ollama.request", side_effect=[tags, reply]
        ) as request:
            self.assertEqual(
                generate("What is needed?", self.rows, qwen)["action"], "answer"
            )
        path, payload = request.call_args.args
        self.assertEqual(path, "/api/chat")
        self.assertEqual(payload["model"], ollama.MODEL)
        self.assertEqual(
            json.loads(payload["messages"][1]["content"]),
            {"question": "What is needed?", "evidence": evidence(self.rows)},
        )
        with patch("fastapi_docs_qa.ollama.request", side_effect=[tags, {}]):
            self.assertEqual(generate("What?", self.rows, qwen)["action"], "error")
        with patch(
            "fastapi_docs_qa.ollama.request",
            side_effect=ollama.OllamaError("transport_unavailable"),
        ):
            self.assertEqual(generate("What?", self.rows, qwen)["action"], "error")

    def test_review_checks_citations_even_before_grading(self):
        from fastapi_docs_qa.evaluation import load_dev

        case = load_dev()[0]
        row = {
            "id": case["id"],
            "action": "answer",
            "text": "A claim",
            "citations": ["body:3-3"],
            "ranked": ["body:1-5"],
        }
        summary = summarize([row], [case])
        self.assertEqual(summary["citation_valid"], 1)
        self.assertIsNone(summary["supported"])
        self.assertIsNone(summary["correct"])

    def test_review_resumes_and_preserves_partial_judgments(self):
        from fastapi_docs_qa.answer import review
        from fastapi_docs_qa.evaluation import load_dev

        case = load_dev()[0]
        row = {
            "id": case["id"],
            "action": "answer",
            "text": "A claim",
            "citations": ["body:3-3"],
            "ranked": ["body:1-5"],
        }
        save = Mock()
        with (
            patch("builtins.input", side_effect=["yes", "quit", "no"]),
            patch("builtins.print"),
        ):
            review([row], [case], {"body:3-3": "A line"}, save)
            self.assertTrue(row["correct"])
            self.assertNotIn("supported", row)
            review([row], [case], {"body:3-3": "A line"}, save)
            self.assertFalse(row["supported"])
        self.assertEqual(save.call_count, 2)

    def test_ask_accepts_options_before_question(self):
        import sys

        from fastapi_docs_qa.answer import main
        from fastapi_docs_qa.retrieval import BM25

        with (
            patch.object(
                sys,
                "argv",
                [
                    "answer.py",
                    "ask",
                    "--engine",
                    "bm25",
                    "Which model handles the request body?",
                ],
            ),
            patch("fastapi_docs_qa.answer.build", return_value=BM25(self.rows)),
            patch("builtins.print") as output,
        ):
            main()
            self.assertIn("body:3-3", output.call_args.args[0])


class GuidedTests(unittest.TestCase):
    def setUp(self):
        from fastapi_docs_qa.answer import guided

        self.model = guided
        self.lines = {
            "body:3-3": "The cache stores responses for 60 seconds.",
            "body:4-4": "The response body contains the user ID.",
        }

    def test_written_numbers_are_eligible_for_selection(self):
        lines = {"body:3-3": "The cache stores responses for sixty seconds."}
        result = self.model("How many seconds does the cache store responses?", lines)
        self.assertEqual(result["action"], "answer")
        self.assertIn("sixty seconds", result["claims"][0]["text"])

    def test_benchmark_word_does_not_veto_matching_evidence(self):
        lines = {"body:3-3": "The benchmark measures response cache latency."}
        result = self.model("What does the response cache benchmark measure?", lines)
        self.assertEqual(result["action"], "answer")
        self.assertEqual(result["claims"][0]["ref"], "body:3-3")

    def test_short_questions_share_a_generic_prompt(self):
        first = self.model("Which ID?", self.lines)
        second = self.model("Which response?", self.lines)
        self.assertEqual(first["action"], "clarify")
        self.assertEqual(first, second)

    def test_unknown_topic_and_named_api(self):
        self.assertEqual(
            self.model("How do I refuel an airplane?", self.lines)["action"], "decline"
        )
        out = self.model(
            "What is HTTPException?",
            {"body:4-4": "HTTPException is a normal Python exception."},
        )
        self.assertEqual(out["action"], "answer")

    def test_prefers_specific_identifier_over_boilerplate(self):
        lines = {
            "body:3-3": "You can send the response to the client.",
            "body:4-4": "Use `HTTPException` to stop processing immediately.",
        }
        result = self.model(
            "Will HTTPException stop the response to the client?", lines
        )
        self.assertEqual(result["claims"][0]["ref"], "body:4-4")

    def test_short_technical_questions_keep_explicit_status_codes(self):
        lines = {"body:5-5": "A 204 response has no content."}
        self.assertEqual(self.model("What does 204 mean?", lines)["action"], "answer")

    def test_action_and_citation_checks_are_separate_from_human_results(self):
        from fastapi_docs_qa.evaluation import load_dev

        case = load_dev()[0]
        ref = case["evidence"][0]
        row = {
            "id": case["id"],
            "ranked": [ref],
            "action": "answer",
            "text": "Excerpt",
            "citations": [ref],
        }
        good = summarize([row], [case])
        self.assertEqual(good["action_rate"], 1)
        self.assertEqual(good["citation_rate"], 1)
        self.assertEqual(good["evidence_spans_touched"], 1)
        self.assertIsNone(good["success_rate"])
        row["citations"] = ["body:1-1"]
        bad = summarize([row], [case])
        self.assertEqual(bad["citation_rate"], 0)
        self.assertEqual(bad["evidence_spans_touched"], 0)
        row.update(action="decline", citations=[])
        self.assertIsNone(summarize([row], [case])["citation_rate"])


class EvidenceDiagnostics(unittest.TestCase):
    def test_separates_retrieval_and_quote_misses(self):
        from fastapi_docs_qa.evaluation import load_dev

        case = next(c for c in load_dev() if c["kind"] == "multi")
        first, second = case["evidence"]
        row = {
            "id": case["id"],
            "action": "answer",
            "text": "Example",
            "ranked": [first],
            "citations": [first],
        }
        report = summarize([row], [case])
        self.assertEqual(report["spans_retrieved"], 1)
        self.assertEqual(report["questions_touching_all_spans"], 0)
        row["ranked"].append(second)
        report = summarize([row], [case])
        self.assertEqual(report["spans_retrieved"], 2)
        self.assertEqual(report["evidence_spans_touched"], 1)
        row["citations"].append(second)
        report = summarize([row], [case])
        self.assertEqual(report["questions_touching_all_spans"], 1)
        self.assertEqual(report["max_citations"], 2)
        self.assertIsNone(report["success_rate"])

    def test_no_evidence_is_not_complete(self):
        from fastapi_docs_qa.evaluation import load_dev

        case = next(c for c in load_dev() if c["kind"] == "unanswerable")
        row = {
            "id": case["id"],
            "action": "decline",
            "text": "Insufficient evidence",
            "ranked": [],
            "citations": [],
        }
        report = summarize([row], [case])
        self.assertEqual(report["questions_touching_all_spans"], 0)
        self.assertEqual(report["max_citations"], 0)


class SemanticTests(unittest.TestCase):
    def test_selects_semantic_matches_only_from_visible_lines(self):
        from fastapi_docs_qa.answer import Semantic

        def encode(texts):
            return [
                [1, 0] if t.startswith("search_query: ") or "relevant" in t else [0, 1]
                for t in texts
            ]

        model = Semantic(encode)
        lines = {
            f"body:{i}-{i}": f"An example response body field {i}." for i in range(1, 7)
        }
        lines["body:7-7"] = "The relevant rule uses a default value."
        out = model("Which response body field is required?", lines)
        self.assertEqual(out["action"], "answer")
        refs = [c["ref"] for c in out["claims"]]
        self.assertIn("body:7-7", refs)
        self.assertLessEqual(len(refs), 4)
        self.assertEqual(len(set(refs)), len(refs))
        for claim in out["claims"]:
            self.assertEqual(claim["text"], lines[claim["ref"]])
        self.assertNotIn(
            "body:7-7",
            [
                c["ref"]
                for c in model(
                    "Which response body field is required?",
                    {"body:1-1": lines["body:1-1"]},
                )["claims"]
            ],
        )

    def test_nonanswers_skip_encoding(self):
        from fastapi_docs_qa.answer import Semantic

        encode = Mock()
        model = Semantic(encode)
        lines = {"body:3-3": "The cache stores responses.", "body:4-4": "A cache."}
        self.assertEqual(model("Which response?", lines)["action"], "clarify")
        self.assertEqual(model("How do planes fly?", lines)["action"], "decline")
        encode.assert_not_called()

    def test_quantity_questions_use_semantic_ranking(self):
        from fastapi_docs_qa.answer import Semantic

        def encode(texts):
            return [[0, 1] if "60 seconds" in t else [1, 0] for t in texts]

        lines = {
            "body:3-3": "The old cache stored responses for 60 seconds.",
            "body:4-4": "The new cache stores responses for ten seconds.",
        }
        result = Semantic(encode)(
            "How many seconds does the new cache store responses?", lines
        )
        self.assertEqual([c["ref"] for c in result["claims"]], ["body:4-4"])

    def test_exact_numbers_stable_ties_and_reused_vectors(self):
        from fastapi_docs_qa.answer import Semantic

        encoder = Mock(side_effect=lambda texts: [[1, 0] for _ in texts])
        model = Semantic(encoder)
        lines = {
            "body:1-1": "Response code 1204 is an example.",
            "body:2-2": "Response code 204 is an example.",
            **{f"body:{i}-{i}": f"Example response {i}" for i in range(3, 8)},
        }
        question = "What does response code 204 mean?"
        first = model(question, lines)
        self.assertEqual(len(first["claims"]), 4)
        self.assertEqual(first["claims"][0]["ref"], "body:2-2")
        encoder.reset_mock()
        self.assertEqual(first, model(question, lines))
        encoder.assert_called_once_with(["search_query: " + question])


class ContextDepthTests(unittest.TestCase):
    def setUp(self):
        self.case = {"id": "D001", "status": "verified", "question": "Body?"}
        self.rows = list(
            chunks("body", "# Input\nUse a model for the request body.", "context")
        )
        self.index = Mock(rows=self.rows)
        self.index.search.return_value = [self.rows[0].ref]

    def run_with(self, **kw):
        with patch("fastapi_docs_qa.answer.load_dev", return_value=[self.case]):
            return run_dev(lambda: self.index, extract, **kw)

    def test_default_answer_context_stays_five_passages(self):
        self.run_with()
        self.index.search.assert_called_once_with("Body?", 5)

    def test_answer_context_depth_is_passed_to_search(self):
        rows = self.run_with(k=10)
        self.index.search.assert_called_once_with("Body?", 10)
        self.assertEqual(rows[0]["ranked"], [self.rows[0].ref])

    def test_invalid_depth_is_refused_before_building(self):
        for k in (0, 21, 2.5):
            with self.assertRaises(ValueError):
                run_dev(lambda: self.fail("index built"), extract, k=k)  # pyright: ignore[reportArgumentType]
