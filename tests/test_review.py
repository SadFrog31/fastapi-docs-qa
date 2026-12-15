import json
import tempfile
import unittest
from pathlib import Path

from fastapi_docs_qa import review
from fastapi_docs_qa.review import build_packet, grade, mcnemar, pending, score, wilson

LINES = {f"path-params:{n}-{n}": f"line {n}" for n in range(1, 41)}
CASES = {
    "D001": {"id": "D001", "kind": "single", "question": "Q1?", "rubric": ["r1"],
             "evidence": ["path-params:1-2"]},
    "D002": {"id": "D002", "kind": "multi", "question": "Q2?", "rubric": ["a", "b"],
             "evidence": ["path-params:10-10", "path-params:30-30"]},
    "D003": {"id": "D003", "kind": "unanswerable", "question": "Q3?",
             "rubric": ["missing"], "evidence": []},
    "D004": {"id": "D004", "kind": "ambiguous", "question": "Q4?",
             "rubric": ["which one"], "evidence": []},
}  # fmt: skip
RANKED = ["path-params:1-20"]  # D002's second span (line 30) is not retrieved


def row(case, action, text="", citations=(), ms=5):
    return {
        "id": case,
        "action": action,
        "text": text,
        "citations": list(citations),
        "links": [],
        "ranked": RANKED,
        "ms": ms,
    }


def arms():
    return {
        "baseline": {
            "D001": row("D001", "answer", "line 1 [1]", ["path-params:1-1"]),
            "D002": row("D002", "answer", "line 10 [1]", ["path-params:10-10"]),
            "D003": row("D003", "answer", "line 5 [1]", ["path-params:5-5"]),
            "D004": row("D004", "clarify", "Which feature?"),
        },
        "verifier-v3": {
            "D001": row("D001", "answer", "line 1 [1]", ["path-params:1-1"], ms=900),
            "D002": row("D002", "decline", "No evidence."),
            "D003": row("D003", "decline", "No evidence."),
            "D004": row("D004", "clarify", "Header or body?"),
        },
    }


def answers(*replies):
    queue = list(replies)
    return lambda prompt: queue.pop(0)


class PacketTests(unittest.TestCase):
    def test_only_judgment_items_enter_the_packet_and_duplicates_merge(self):
        packet, key = build_packet(arms(), CASES, LINES, seed=7)
        # D001 identical in both arms -> one item; D002 baseline answer;
        # D004 two different clarifications. Declines and the answer on an
        # unanswerable question are rule-scored and never shown.
        self.assertEqual(len(packet["items"]), 4)
        merged = [v for v in key["items"].values() if v["case"] == "D001"]
        self.assertEqual(
            merged, [{"case": "D001", "arms": ["baseline", "verifier-v3"]}]
        )
        self.assertNotIn("D003", {i["case"] for i in packet["items"]})

    def test_packet_carries_no_arm_information(self):
        packet, _ = build_packet(arms(), CASES, LINES, seed=7)
        blob = json.dumps(packet)
        for leak in ("baseline", "verifier", "v3", '"ms"', "ranked", "semantic"):
            self.assertNotIn(leak, blob)
        item = next(i for i in packet["items"] if i["case"] == "D001")
        self.assertEqual(
            sorted(item), ["action", "case", "citations", "item", "kind", "question",
                           "rubric", "text"],
        )  # fmt: skip
        self.assertEqual(item["citations"][0]["line"], "line 1")
        self.assertIn("#L1-L1", item["citations"][0]["link"])

    def test_shuffle_is_deterministic_and_seeded(self):
        a, ka = build_packet(arms(), CASES, LINES, seed=7)
        b, kb = build_packet(arms(), CASES, LINES, seed=7)
        self.assertEqual((a, ka), (b, kb))
        orders = {
            tuple(i["case"] + i["text"] for i in build_packet(arms(), CASES, LINES, s)[0]["items"])
            for s in range(20)
        }  # fmt: skip
        self.assertGreater(len(orders), 1)
        self.assertEqual([i["item"] for i in a["items"]], ["R01", "R02", "R03", "R04"])

    def test_citation_missing_from_evidence_is_refused(self):
        bad = arms()
        bad["baseline"]["D001"]["citations"] = ["path-params:99-99"]
        with self.assertRaises(ValueError):
            build_packet(bad, CASES, LINES, seed=7)


class GradeTests(unittest.TestCase):
    def setUp(self):
        self.packet, self.key = build_packet(arms(), CASES, LINES, seed=7)
        self.saved = []

    def save(self):
        self.saved.append(1)

    def test_answer_asks_correct_supported_and_note_clarify_skips_support(self):
        judgments = {"items": {}}
        replies = []
        for item in self.packet["items"]:
            replies += ["yes"] + (["no"] if item["action"] == "answer" else []) + [""]
        grade(self.packet, judgments, answers(*replies), lambda *a: None, self.save)
        self.assertEqual(pending(self.packet, judgments), [])
        for item in self.packet["items"]:
            got = judgments["items"][item["item"]]
            self.assertTrue(got["correct"])
            self.assertEqual(
                got["supported"], False if item["action"] == "answer" else None
            )
        self.assertEqual(len(self.saved), 4)

    def test_quit_keeps_finished_items_and_resume_continues(self):
        judgments = {"items": {}}
        first = self.packet["items"][0]
        replies = ["no"] + (["yes"] if first["action"] == "answer" else []) + ["typo"]
        grade(
            self.packet,
            judgments,
            answers(*replies, "quit"),
            lambda *a: None,
            self.save,
        )
        self.assertEqual(list(judgments["items"]), [first["item"]])
        self.assertEqual(judgments["items"][first["item"]]["note"], "typo")
        self.assertEqual(len(pending(self.packet, judgments)), 3)

    def test_invalid_reply_is_asked_again(self):
        judgments = {"items": {}}
        first = self.packet["items"][0]
        replies = ["maybe", "yes"] + (["yes"] if first["action"] == "answer" else [])
        grade(
            self.packet,
            judgments,
            answers(*replies, "", "quit"),
            lambda *a: None,
            self.save,
        )
        self.assertTrue(judgments["items"][first["item"]]["correct"])


class ScoreTests(unittest.TestCase):
    def graded(self, correct=True, supported=True):
        packet, key = build_packet(arms(), CASES, LINES, seed=7)
        judgments = {"items": {
            i["item"]: {"correct": correct,
                        "supported": supported if i["action"] == "answer" else None,
                        "note": ""}
            for i in packet["items"]
        }}  # fmt: skip
        return packet, key, judgments

    def test_score_refuses_partial_grading(self):
        packet, key, judgments = self.graded()
        judgments["items"].popitem()
        with self.assertRaises(ValueError):
            score(packet, key, judgments, arms(), CASES)

    def test_rule_scoring_and_success(self):
        out = score(*self.graded(), arms(), CASES)
        base, v3 = out["arms"]["baseline"], out["arms"]["verifier-v3"]
        # baseline: D001 ok, D002 answer ok, D003 answer on unanswerable fails by
        # rule, D004 clarify judged correct.
        self.assertEqual((base["success"], base["n"]), (3, 4))
        self.assertEqual(base["rule_scored"], 1)
        # v3: D001 ok, D002 false decline, D003 decline ok, D004 ok.
        self.assertEqual((v3["success"], v3["rule_scored"]), (3, 2))
        self.assertEqual(v3["false_declines"], 1)
        self.assertEqual(out["retrieval_miss"], ["D002"])
        self.assertEqual(base["retrieval_miss_success"], 1)
        self.assertEqual(v3["retrieval_miss_success"], 0)
        self.assertEqual(out["paired"]["only"], {"baseline": 1, "verifier-v3": 1})

    def test_answer_to_ambiguous_question_fails_by_rule(self):
        a = arms()
        a["verifier-v3"]["D004"] = row(
            "D004", "answer", "line 2 [1]", ["path-params:2-2"]
        )
        packet, key = build_packet(a, CASES, LINES, seed=7)
        self.assertNotIn(
            ("D004", "answer"), {(i["case"], i["action"]) for i in packet["items"]}
        )
        judgments = {"items": {
            i["item"]: {"correct": True,
                        "supported": True if i["action"] == "answer" else None,
                        "note": ""}
            for i in packet["items"]
        }}  # fmt: skip
        v3 = score(packet, key, judgments, a, CASES)["arms"]["verifier-v3"]
        self.assertEqual((v3["success"], v3["rule_scored"]), (2, 3))

    def test_unsupported_answer_fails_even_when_correct(self):
        out = score(*self.graded(supported=False), arms(), CASES)
        self.assertEqual(out["arms"]["baseline"]["success"], 1)  # clarify only
        self.assertEqual(out["arms"]["baseline"]["correct"], 3)
        self.assertEqual(out["arms"]["baseline"]["supported"], 0)

    def test_citation_outside_retrieved_context_fails(self):
        a = arms()
        a["baseline"]["D002"]["citations"] = ["path-params:30-30"]
        packet, key = build_packet(a, CASES, LINES, seed=7)
        judgments = {"items": {
            i["item"]: {"correct": True,
                        "supported": True if i["action"] == "answer" else None,
                        "note": ""}
            for i in packet["items"]
        }}  # fmt: skip
        self.assertEqual(
            score(packet, key, judgments, a, CASES)["arms"]["baseline"]["success"], 2
        )


class StatsTests(unittest.TestCase):
    def test_wilson_interval(self):
        lo, hi = wilson(44, 50)
        assert lo is not None and hi is not None
        self.assertAlmostEqual(lo, 0.7617, places=3)
        self.assertAlmostEqual(hi, 0.9438, places=3)
        self.assertEqual(wilson(0, 0), (None, None))

    def test_exact_mcnemar(self):
        self.assertAlmostEqual(mcnemar(17, 6), 0.0347, places=3)
        self.assertEqual(mcnemar(0, 0), 1.0)


class FileTests(unittest.TestCase):
    def test_cli_writes_new_files_and_never_changes_reports(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            reports = {}
            for name, rows in arms().items():
                p = root / f"{name}.json"
                p.write_text(json.dumps({"rows": list(rows.values())}))
                reports[name] = p
            dev = root / "dev.jsonl"
            dev.write_text("\n".join(json.dumps(c) for c in CASES.values()))
            before = {p: p.read_bytes() for p in [*reports.values(), dev]}
            out = root / "review"
            review.write_packet(out, reports, dev, CASES, LINES)
            with self.assertRaises(ValueError):
                review.write_packet(out, reports, dev, CASES, LINES)
            packet = json.loads((out / "packet.json").read_text())
            judgments = review.load_judgments(out)
            replies = []
            for item in packet["items"]:
                replies += (
                    ["yes"] + (["yes"] if item["action"] == "answer" else []) + [""]
                )
            review.run_grade(out, answers(*replies), lambda *a: None)
            result = review.write_scores(out, CASES)
            self.assertEqual(result["arms"]["baseline"]["success"], 3)
            self.assertTrue((out / "scores.json").exists())
            with self.assertRaises(ValueError):
                review.write_scores(out, CASES)  # never overwrite
            self.assertEqual(
                judgments["packet_sha256"], review.sha256(out / "packet.json")
            )
            self.assertEqual(before, {p: p.read_bytes() for p in before})
            reports["baseline"].write_text("{}")  # a changed report blocks scoring
            (out / "scores.json").unlink()
            with self.assertRaises(ValueError):
                review.write_scores(out, CASES)


if __name__ == "__main__":
    unittest.main()
