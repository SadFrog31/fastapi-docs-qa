import json
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

from fastapi_docs_qa import evaluation as ev


def fixture(kind="single"):
    n = ev.KINDS[kind]
    return {
        "id": "D999",
        "status": "verified",
        "kind": kind,
        "question": "Fixture?",
        "rubric": ["fixture criterion"] * max(1, n),
        "evidence": ["body:21-23", "metadata:95-99"][:n],
    }


class Development(unittest.TestCase):
    def test_inventory(self):
        cases = ev.load_dev()
        self.assertEqual(len(cases), 50)
        self.assertEqual({c["kind"] for c in cases}, set(ev.KINDS))
        self.assertIn(ev.SOURCE["commit"], ev.link("body:1-1"))

    def test_bad_labels(self):
        for update in (
            {"id": "T123"},
            {"evidence": ["body:0-2"]},
            {"evidence": ["body:2-1"]},
            {"evidence": ["../body:3-4"]},
            {"evidence": ["body:1-9000"]},
            {"question": " "},
            {"rubric": []},
            {"status": "ok"},
            {"kind": "multi"},
        ):
            with self.subTest(update=update), self.assertRaises(ValueError):
                ev.validate(fixture() | update)
        with self.assertRaises(ValueError):
            ev.validate(fixture("multi") | {"evidence": ["body:1-8", "body:6-9"]})

    def test_duplicates(self):
        with (
            tempfile.TemporaryDirectory() as work,
            patch.object(ev, "DEV", Path(work) / "dev.jsonl"),
        ):
            ev.DEV.write_text(
                json.dumps(fixture())
                + "\n"
                + json.dumps(fixture() | {"id": "D998", "question": " FIXTURE? "})
            )
            with self.assertRaises(ValueError):
                ev.load_dev()

    def test_review_only_one_at_a_time(self):
        with (
            tempfile.TemporaryDirectory() as work,
            patch.object(ev, "DEV", Path(work) / "dev.jsonl"),
            patch("builtins.input", side_effect=["verify", "quit"]),
            patch("builtins.print"),
        ):
            cases = [
                fixture() | {"id": f"D00{i}", "question": str(i), "status": "draft"}
                for i in (1, 2)
            ]
            ev.DEV.write_text("\n".join(map(json.dumps, cases)))
            ev.review(ev.load_dev())
            self.assertEqual(
                [c["status"] for c in ev.load_dev()], ["verified", "draft"]
            )

    def test_draft_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unreviewed"):
            ev.score(
                fixture() | {"status": "draft"},
                ranked=[],
                action="decline",
                text="Unknown",
                citations=[],
            )

    def test_ranked_evidence(self):
        required = fixture("multi")["evidence"]
        self.assertEqual(
            ev.recall_at_k(required, ["body:1-24", "body:1-24", "metadata:94-101"], 2),
            0.5,
        )
        self.assertEqual(ev.recall_at_k(required, ["body:22-23"], 1), 0)
        self.assertIsNone(ev.recall_at_k([], [], 5))
        with self.assertRaises(ValueError):
            ev.recall_at_k(required, [], 0)


class Grading(unittest.TestCase):
    def test_citation_and_correctness_independent(self):
        row: dict[str, Any] = {
            "ranked": ["body:20-25"],
            "action": "answer",
            "text": "Example",
            "citations": ["body:22-23"],
            "correct": True,
            "supported": True,
        }
        self.assertTrue(ev.score(fixture(), **row)["success"])
        updates: tuple[dict[str, Any], ...] = (
            {"supported": False},
            {"correct": False},
            {"citations": []},
            {"citations": ["metadata:1-2"]},
            {"citations": ["body:1-21"]},
            {"citations": ["broken"]},
        )
        for update in updates:
            with self.subTest(update=update):
                self.assertFalse(ev.score(fixture(), **(row | update))["success"])
        with self.assertRaises(ValueError):
            bad: dict[str, Any] = {"correct": 1}
            ev.score(fixture(), **(row | bad))

    def test_decline_and_error(self):
        row: dict[str, Any] = {
            "ranked": [],
            "action": "decline",
            "text": "Unknown.",
            "citations": [],
        }
        self.assertTrue(ev.score(fixture("unanswerable"), **row)["success"])
        self.assertFalse(ev.score(fixture("ambiguous"), **row)["success"])
        self.assertFalse(ev.score(fixture(), **row)["success"])
        self.assertFalse(
            ev.score(fixture("unanswerable"), **{**row, "action": "error"})["success"]
        )
        with self.assertRaises(ValueError):
            ev.score(fixture(), **{**row, "citations": ["body:1-2"]})

    def test_clarification(self):
        row: dict[str, Any] = {
            "ranked": [],
            "action": "clarify",
            "text": "Which interface?",
            "citations": [],
        }
        self.assertTrue(ev.score(fixture("ambiguous"), correct=True, **row)["success"])
        self.assertFalse(
            ev.score(fixture("ambiguous"), correct=False, **row)["success"]
        )
        with self.assertRaises(ValueError):
            ev.score(fixture("ambiguous"), **row)


class CompleteCoverageTests(unittest.TestCase):
    def test_coverage(self):
        need = ["body:21-23", "body:36-36"]
        ranked = ["body:20-25", "body:20-25", "body:36-42"]
        self.assertIs(ev.complete_at_k(need, ranked, 2), False)
        self.assertIs(ev.complete_at_k(need, ranked, 3), True)
        self.assertIs(ev.complete_at_k(need, ["body:20-40"], 1), True)
        self.assertIs(ev.complete_at_k(need, ["body:22-40"], 1), False)
        self.assertIs(ev.complete_at_k(need, ["metadata:20-40"], 1), False)
        self.assertIsNone(ev.complete_at_k([], [], 1))

    def test_invalid_cutoff(self):
        for k in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                ev.complete_at_k([], [], k)
