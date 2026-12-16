import json
import tempfile
import unittest
from pathlib import Path

from fastapi_docs_qa import heldout
from fastapi_docs_qa.answer import extract
from fastapi_docs_qa.retrieval import BM25, chunks

SECRET = "Which secret model handles the request body?"


def case(n, kind="single", status="verified", question=None):
    evidence = {"single": ["body:3-3"], "unanswerable": [], "ambiguous": []}[kind]
    return {
        "id": f"T{n:03}",
        "status": status,
        "kind": kind,
        "question": question or f"{SECRET} variant {n}",
        "rubric": ["Use a Pydantic model."] if kind == "single" else ["Not stated."],
        "evidence": evidence,
    }


def index():
    text = "# Input\nIntro.\nUse a model for the request body.\n## Output\nChoose a response model."
    return BM25(list(chunks("body", text, layout="context")))


def failing(question, lines):
    raise ValueError("ollama transport_unavailable")


class HeldoutTests(unittest.TestCase):
    def setUp(self):
        self.dir = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.test = self.dir / "test.jsonl"
        self.out = self.dir / "results"
        self.write([case(1), case(2, "unanswerable"), case(3, "ambiguous")])

    def write(self, cases):
        self.test.write_text("\n".join(json.dumps(c) for c in cases) + "\n")

    def run_arms(self, arms=None, frozen=lambda: None):
        return heldout.run(
            self.test,
            self.out,
            arms or {"default": extract, "strict": extract},
            factory=index,
            frozen=frozen,
        )

    def test_refuses_before_reading_when_the_design_changed(self):
        self.test.unlink()  # proves the file is never opened

        def changed():
            raise ValueError("Design changed since the freeze: changed: x.py")

        with self.assertRaisesRegex(ValueError, "Design changed"):
            self.run_arms(frozen=changed)

    def test_refuses_drafts_without_revealing_content(self):
        self.write([case(1), case(2, status="draft")])
        with self.assertRaises(ValueError) as caught:
            self.run_arms()
        self.assertIn("1 of 2", str(caught.exception))
        self.assertNotIn("secret", str(caught.exception).lower())

    def test_untouched_template_reports_drafts_not_field_errors(self):
        blank = {"id": "T001", "status": "draft", "kind": "", "question": "",
                 "rubric": [], "evidence": []}  # fmt: skip
        self.write([blank, {**blank, "id": "T002"}])
        with self.assertRaisesRegex(ValueError, "2 of 2 held-out labels"):
            self.run_arms()

    def test_refuses_development_ids_and_development_questions(self):
        bad = case(1)
        bad["id"] = "D001"
        self.write([bad])
        with self.assertRaises(ValueError):
            self.run_arms()
        from fastapi_docs_qa.evaluation import load_dev

        dev_question = load_dev()[0]["question"]
        self.write([case(1, question="  " + dev_question.upper() + " ")])
        with self.assertRaisesRegex(ValueError, "development question"):
            self.run_arms()

    def test_runs_each_arm_once_into_private_reports(self):
        written = self.run_arms()
        self.assertEqual(sorted(p.name for p in written),
                         ["heldout-default.json", "heldout-strict.json"])  # fmt: skip
        report = json.loads((self.out / "heldout-default.json").read_text())
        self.assertEqual(report["arm"], "default")
        self.assertEqual(len(report["rows"]), 3)
        self.assertEqual(report["k"], 5)
        self.assertIn("test_sha256", report)
        with self.assertRaisesRegex(ValueError, "already ran"):
            self.run_arms()

    def test_rerun_is_allowed_only_after_infrastructure_errors(self):
        self.run_arms({"strict": failing})
        self.run_arms({"default": extract})
        with self.assertRaisesRegex(ValueError, "no errors"):
            heldout.rerun(
                self.test, self.out, "default", extract, "why", index, lambda: None
            )
        heldout.rerun(self.test, self.out, "strict", extract, "Ollama stopped", index,
                      lambda: None)  # fmt: skip
        self.assertTrue((self.out / "heldout-strict-invalid-1.json").exists())
        log = json.loads((self.out / "deviations.json").read_text())
        self.assertEqual(log[0]["arm"], "strict")
        self.assertEqual(log[0]["reason"], "Ollama stopped")
        self.assertEqual(log[0]["errors"], 3)
        rows = json.loads((self.out / "heldout-strict.json").read_text())["rows"]
        self.assertNotIn("error", {r["action"] for r in rows})

    def test_public_summary_has_aggregates_only(self):
        self.run_arms()
        public = self.dir / "public.json"
        data = heldout.write_summary(self.test, self.out, public)
        blob = public.read_text()
        self.assertNotIn("T001", blob)
        self.assertNotIn("secret", blob.lower())
        self.assertNotIn("body:", blob)  # no citations or evidence refs
        self.assertEqual(set(data["arms"]), {"default", "strict"})
        default = data["arms"]["default"]
        self.assertEqual(default["total"], 3)
        self.assertEqual(len(default["action_ci95"]), 2)
        self.assertIn("by_kind", default)
        self.assertIn("recall_at_5", data["retrieval"])
        with self.assertRaises(FileExistsError):
            heldout.write_summary(self.test, self.out, public)

    def test_summary_scores_rule_scored_held_out_rows(self):
        # Declines skip human grading, so they reach the per-case scorer, which
        # must accept T-prefixed IDs (freeze-v1 rejected them as non-development).
        def declines(question, lines):
            return {"action": "decline", "text": "Insufficient evidence"}

        self.run_arms({"default": declines, "strict": declines})
        data = heldout.write_summary(self.test, self.out, self.dir / "public.json")
        self.assertEqual(
            data["arms"]["default"]["by_kind"]["unanswerable"]["action_ok"], 1
        )
        self.assertEqual(data["arms"]["default"]["false_declines"], 1)

    def test_public_summary_adds_human_review_aggregates(self):
        self.run_arms()
        scores = self.dir / "scores.json"
        human = {"success": 2, "n": 3, "success_ci95": [0.2, 0.9], "correct": 2,
                 "supported": 1, "answers_reviewed": 1, "rule_scored": 2,
                 "false_declines": 0}  # fmt: skip
        scores.write_text(json.dumps({
            "mode": "full",
            "arms": {"default": human, "strict": human},
            "retrieval_miss": ["T001"],
            "paired": {"only": {"default": 0, "strict": 0}, "mcnemar_p": 1.0},
        }))  # fmt: skip
        public = self.dir / "public.json"
        data = heldout.write_summary(self.test, self.out, public, scores)
        self.assertEqual(data["arms"]["default"]["human"]["success"], 2)
        self.assertEqual(data["human_paired"]["mcnemar_p"], 1.0)
        self.assertNotIn("T001", public.read_text())

    def test_partial_review_is_refused(self):
        self.run_arms()
        scores = self.dir / "scores.json"
        scores.write_text(json.dumps({"mode": "subset", "arms": {}}))
        with self.assertRaisesRegex(ValueError, "complete"):
            heldout.write_summary(self.test, self.out, self.dir / "p.json", scores)


if __name__ == "__main__":
    unittest.main()
