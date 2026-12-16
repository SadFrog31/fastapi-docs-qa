import importlib.util
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "check_v4", ROOT / "tools" / "check_v4.py"
)
assert spec is not None and spec.loader is not None
v4 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v4)

AMBIGUOUS = "How do I change {} settings?"  # 6 words
ANSWERABLE = "Where is the {} parameter declared?"  # 6 words
UNANSWERABLE = "What is our {} deployment limit?"  # 6 words


def case(case_id, kind, question, status="verified") -> dict[str, Any]:
    answerable = kind == "single"
    return {
        "id": case_id,
        "status": status,
        "kind": kind,
        "question": question,
        "rubric": [f"criterion {case_id}"],
        "evidence": ["body:3-3"] if answerable else [],
    }


def full_set(prefix="V", counts=None):
    counts = counts or v4.COUNTS
    templates = {
        "ambiguous": AMBIGUOUS,
        "single": ANSWERABLE,
        "unanswerable": UNANSWERABLE,
    }
    rows, n = [], 0
    for kind, count in counts.items():
        for i in range(count):
            n += 1
            rows.append(
                case(f"{prefix}{n:03}", kind, templates[kind].format(f"{kind}{i}"))
            )
    return rows


class Files(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.path = Path(self.folder.name) / "short-v4.jsonl"

    def tearDown(self):
        self.folder.cleanup()

    def write(self, rows):
        self.path.write_text("".join(json.dumps(r) + "\n" for r in rows))


class Template(Files):
    def test_writes_empty_slots_once(self):
        v4.template(self.path, "V", 40)
        rows = v4.load(self.path, "V")
        self.assertEqual([r["id"] for r in rows], [f"V{n:03}" for n in range(1, 41)])
        self.assertTrue(all(v4.is_empty(r) for r in rows))
        with self.assertRaises(FileExistsError):
            v4.template(self.path, "V", 40)

    def test_empty_template_has_no_problems_but_is_not_ready(self):
        v4.template(self.path, "V", 40)
        result = v4.report(v4.load(self.path, "V"), v4.COUNTS, set())
        self.assertEqual((result["empty"], result["problems"]), (40, []))
        self.assertFalse(result["ready"])


class Check(Files):
    def test_complete_verified_set_is_ready(self):
        result = v4.report(full_set(), v4.COUNTS, set())
        self.assertEqual(result["problems"], [])
        self.assertEqual(result["counts"], v4.COUNTS)
        self.assertEqual(
            result["medians"], {"ambiguous": 6, "single": 6, "unanswerable": 6}
        )
        self.assertTrue(result["ready"])

    def test_drafts_are_not_ready(self):
        rows = full_set()
        rows[0]["status"] = "draft"
        result = v4.report(rows, v4.COUNTS, set())
        self.assertEqual(result["problems"], [])
        self.assertFalse(result["ready"])

    def test_problems_name_ids_only(self):
        rows = full_set()
        rows[0]["question"] = "Docs off?"  # 2 words
        rows[1]["question"] = (
            "How do I change this one setting right now please?"  # 10 words
        )
        rows[2]["question"] = rows[3]["question"]
        rows[4]["question"] = "Where do cookies go?"
        result = v4.report(rows, v4.COUNTS, {v4.key("where do cookies go")})
        joined = " ".join(result["problems"])
        for expected in ("V001", "V002", "V003", "V004", "V005"):
            self.assertIn(expected, joined)
        for row in rows[:5]:
            self.assertNotIn(row["question"], joined)
        self.assertFalse(result["ready"])

    def test_counts_and_kinds(self):
        rows = full_set()
        rows[0] = case("V001", "unanswerable", "What is our extra deployment limit?")
        result = v4.report(rows, v4.COUNTS, set())
        self.assertTrue(any("unanswerable" in p for p in result["problems"]))
        multi = dict(
            case("V002", "single", "Where do both parameters go?"), kind="multi"
        )
        multi["rubric"], multi["evidence"] = ["a", "b"], ["body:3-3", "body:5-5"]
        result = v4.report([multi], v4.COUNTS, set())
        self.assertTrue(any("multi" in p for p in result["problems"]))

    def test_median_lengths_must_match(self):
        rows = full_set()
        for row in rows:
            if row["kind"] == "ambiguous":
                row["question"] = row["question"].replace("How do I", "How")  # 4 words
        result = v4.report(rows, v4.COUNTS, set())
        self.assertTrue(any("median" in p for p in result["problems"]))

    def test_load_rejects_bad_rows(self):
        for bad in (
            [case("T001", "single", ANSWERABLE.format("x"))],
            [dict(case("V001", "single", ""), evidence=[], rubric=[])],
            [
                case(
                    "V001", "single", ANSWERABLE.format("x"), status="verified-by-agent"
                )
            ],
        ):
            with self.subTest(bad=bad[0]["id"]):
                self.write(bad)
                with self.assertRaises(ValueError):
                    v4.load(self.path, "V")

    def test_known_questions_include_dev_and_short_dev(self):
        known = v4.known_questions()
        self.assertIn(v4.key("How do I disable the docs?"), known)
        self.assertIn(v4.key("How do I upload a file?"), known)


class Confirm(Files):
    def test_confirm_report_prints_no_question_text(self):
        rows = full_set("C", v4.CONFIRM_COUNTS)
        self.write(rows)
        out = io.StringIO()
        with patch.object(v4, "CONFIRM", self.path), redirect_stdout(out):
            v4.main(["check-confirm"])
        printed = out.getvalue()
        self.assertIn('"ready": true', printed)
        for row in rows:
            self.assertNotIn(row["question"], printed)

    def test_confirm_template_refuses_overwrite(self):
        with patch.object(v4, "CONFIRM", self.path):
            v4.main(["template-confirm"])
            self.assertEqual(len(v4.load(self.path, "C")), 20)
            with self.assertRaises(FileExistsError):
                v4.main(["template-confirm"])


if __name__ == "__main__":
    unittest.main()
