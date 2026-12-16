import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi_docs_qa import evaluation as ev
from fastapi_docs_qa import shortdev as sd


def write(rows):
    folder = tempfile.TemporaryDirectory()
    path = Path(folder.name) / "short-dev.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return folder, path


def row(n=1, **update):
    case = {
        "id": f"S{n:03}",
        "status": "draft",
        "kind": "single",
        "question": f"How do I fixture {n}?",
        "rubric": ["fixture criterion"],
        "evidence": ["body:21-23"],
    }
    case.update(update)
    return case


def control(case_id="D043"):
    return next(c for c in ev.load_dev() if c["id"] == case_id)


class ShortDev(unittest.TestCase):
    def test_inventory(self):
        cases = sd.load()
        new = [c for c in cases if c["id"].startswith("S")]
        controls = [c for c in cases if c["id"].startswith("D")]
        self.assertEqual([c["id"] for c in new], [f"S{n:03}" for n in range(1, 31)])
        self.assertEqual(
            sum(c["kind"] == "single" for c in new), 24, "24 answerable questions"
        )
        self.assertEqual(sum(c["kind"] == "unanswerable" for c in new), 6)
        dev_ambiguous = [c for c in ev.load_dev() if c["kind"] == "ambiguous"]
        self.assertEqual(controls, dev_ambiguous)

    def test_controls_must_match_development(self):
        changed = dict(control(), question="How do I disable the docs page?")
        for rows in ([row(), changed], [row(), dict(control(), id="D999")]):
            folder, path = write(rows)
            with folder, self.assertRaises(ValueError):
                sd.load(path)

    def test_bad_rows(self):
        for rows in (
            [row(id="T001")],
            [row(id="X001")],
            [row(), row(2, question="How do I fixture 1?")],
            [row(), row(1, question="Another?")],
            [row(question=ev.load_dev()[0]["question"])],
            [row(status="verified-by-agent")],
            [],
        ):
            folder, path = write(rows)
            with folder, self.assertRaises(ValueError):
                sd.load(path)

    def test_drafts_are_not_scorable(self):
        folder, path = write([row(), control()])
        with folder:
            with self.assertRaisesRegex(ValueError, "verified"):
                sd.require_verified(sd.load(path))
            verified = [dict(row(), status="verified"), control()]
            sd.require_verified(verified)

    def test_review_only_verifies_on_owner_input(self):
        folder, path = write([row(), row(2), control()])
        with folder:
            answers = iter(["skip", "verify"])
            with (
                patch.object(sd, "interactive", return_value=True),
                patch("builtins.input", lambda _: next(answers)),
                patch("builtins.print"),
            ):
                sd.review(sd.load(path), path)
            statuses = {c["id"]: c["status"] for c in sd.load(path)}
            self.assertEqual(
                statuses, {"S001": "draft", "S002": "verified", "D043": "verified"}
            )

    def test_review_refuses_a_changed_file(self):
        folder, path = write([row(), control()])
        with folder:
            cases = sd.load(path)
            path.write_text(path.read_text().replace("fixture 1", "fixture 9"))
            with (
                patch.object(sd, "interactive", return_value=True),
                patch("builtins.input", lambda _: "verify"),
                patch("builtins.print"),
                self.assertRaisesRegex(ValueError, "changed"),
            ):
                sd.review(cases, path)

    def test_review_refuses_piped_input(self):
        folder, path = write([row(), control()])
        with folder:
            before = path.read_bytes()
            with (
                patch.object(sd, "interactive", return_value=False),
                patch("builtins.input", lambda _: "verify"),
                self.assertRaisesRegex(ValueError, "interactive"),
            ):
                sd.review(sd.load(path), path)
            self.assertEqual(path.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
