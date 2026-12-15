import json
import tempfile
import unittest
from pathlib import Path

from fastapi_docs_qa import review
from fastapi_docs_qa.review import (
    build_packet,
    choose_subset,
    grade,
    mcnemar,
    pending,
    score,
    score_subset,
    wilson,
)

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
            review.write_packet(out, reports, dev, CASES, LINES, root=root)
            with self.assertRaises(ValueError):
                review.write_packet(out, reports, dev, CASES, LINES, root=root)
            key = json.loads((out / "key.json").read_text())
            self.assertEqual(
                sorted(key["files"]), ["baseline.json", "dev.jsonl", "verifier-v3.json"]
            )  # relative to the root, no home directory
            packet = json.loads((out / "packet.json").read_text())
            judgments = review.load_judgments(out)
            replies = []
            for item in packet["items"]:
                replies += (
                    ["yes"] + (["yes"] if item["action"] == "answer" else []) + [""]
                )
            review.run_grade(out, answers(*replies), lambda *a: None)
            result = review.write_scores(out, CASES, root=root)
            self.assertEqual(result["arms"]["baseline"]["success"], 3)
            self.assertTrue((out / "scores.json").exists())
            with self.assertRaises(ValueError):
                review.write_scores(out, CASES, root=root)  # never overwrite
            self.assertEqual(
                judgments["packet_sha256"], review.sha256(out / "packet.json")
            )
            self.assertEqual(before, {p: p.read_bytes() for p in before})
            reports["baseline"].write_text("{}")  # a changed report blocks scoring
            (out / "scores.json").unlink()
            with self.assertRaises(ValueError):
                review.write_scores(out, CASES, root=root)


def subset_fixture():
    packet, key = build_packet(arms(), CASES, LINES, seed=7)
    ids = {v["case"]: [] for v in key["items"].values()}
    for item, v in key["items"].items():
        ids[v["case"]].append(item)
    subset = {
        "forced": ["D002"],
        "sampled": ["D001"],
        "population": ["D001", "D004"],
        "items": sorted(ids["D002"] + ids["D001"]),
    }
    return packet, key, subset


class SubsetTests(unittest.TestCase):
    def test_subset_forces_misses_and_samples_whole_questions(self):
        _, key = build_packet(arms(), CASES, LINES, seed=7)
        small = choose_subset(key, ["D002"], size=1, seed=3)
        self.assertEqual((small["forced"], small["sampled"]), (["D002"], []))
        self.assertEqual(small["population"], ["D001", "D004"])
        full = choose_subset(key, ["D002"], size=10, seed=3)
        self.assertEqual(sorted(full["sampled"]), ["D001", "D004"])
        self.assertEqual(full["items"], sorted(key["items"]))
        self.assertEqual(full, choose_subset(key, ["D002"], size=10, seed=3))
        for chosen in (small, full):
            cases = set(chosen["forced"] + chosen["sampled"])
            self.assertEqual(
                chosen["items"],
                sorted(i for i, v in key["items"].items() if v["case"] in cases),
            )

    def test_grade_only_asks_subset_items(self):
        packet, _, subset = subset_fixture()
        judgments = {"items": {}}
        only = set(subset["items"])
        replies = []
        for item in packet["items"]:
            if item["item"] in only:
                replies += (
                    ["yes"] + (["yes"] if item["action"] == "answer" else []) + [""]
                )
        grade(packet, judgments, answers(*replies), lambda *a: None, lambda: None, only)
        self.assertEqual(sorted(judgments["items"]), subset["items"])
        self.assertEqual(pending(packet, judgments, only), [])
        self.assertEqual(len(pending(packet, judgments)), 2)

    def graded(self, supported=True):
        packet, key, subset = subset_fixture()
        actions = {i["item"]: i["action"] for i in packet["items"]}
        judgments = {"items": {
            i: {"correct": True,
                "supported": supported if actions[i] == "answer" else None,
                "note": ""}
            for i in subset["items"]
        }}  # fmt: skip
        return packet, key, judgments, subset

    def test_estimate_combines_rules_census_and_sample(self):
        packet, key, judgments, subset = self.graded()
        out = score_subset(packet, key, judgments, arms(), CASES, subset)
        base, v3 = out["arms"]["baseline"], out["arms"]["verifier-v3"]
        self.assertEqual(base["retrieval_miss"], {"success": 1, "n": 1})
        self.assertEqual(v3["retrieval_miss"], {"success": 0, "n": 1})
        self.assertEqual(base["sample"], {"success": 1, "n": 1, "unsampled": 1,
                                          "ci95": list(wilson(1, 1))})  # fmt: skip
        self.assertEqual(base["estimated_success"], 3.0)
        self.assertEqual(v3["estimated_success"], 3.0)
        self.assertEqual(out["paired"], {"questions": 1, "only": {"baseline": 0,
                         "verifier-v3": 0}, "mcnemar_p": 1.0})  # fmt: skip
        self.assertEqual(out["mode"], "subset")

    def test_unsupported_sample_lowers_the_estimate(self):
        packet, key, judgments, subset = self.graded(supported=False)
        out = score_subset(packet, key, judgments, arms(), CASES, subset)
        # D002 also fails now (unsupported); D001 sample 0/1 -> 2 reviewable x 0.
        self.assertEqual(out["arms"]["baseline"]["estimated_success"], 0.0)
        # v3: D003 decline by rule; D001 sample 0/1.
        self.assertEqual(out["arms"]["verifier-v3"]["estimated_success"], 1.0)

    def test_subset_scoring_refuses_pending_subset_items(self):
        packet, key, judgments, subset = self.graded()
        judgments["items"].pop(subset["items"][0])
        with self.assertRaises(ValueError):
            score_subset(packet, key, judgments, arms(), CASES, subset)

    def test_files_flow_grades_and_scores_the_subset(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            reports = {}
            for name, rows in arms().items():
                p = root / f"{name}.json"
                p.write_text(json.dumps({"rows": list(rows.values())}))
                reports[name] = p
            dev = root / "dev.jsonl"
            dev.write_text("\n".join(json.dumps(c) for c in CASES.values()))
            out = root / "review"
            packet = review.write_packet(out, reports, dev, CASES, LINES, root=root)
            subset = review.write_subset(out, CASES, size=1, root=root)
            self.assertEqual(subset["forced"], ["D002"])
            with self.assertRaises(ValueError):
                review.write_subset(out, CASES, size=1, root=root)  # frozen
            actions = {i["item"]: i["action"] for i in packet["items"]}
            replies = []
            for item in subset["items"]:
                replies += (
                    ["yes"] + (["yes"] if actions[item] == "answer" else []) + [""]
                )
            review.run_grade(out, answers(*replies, "quit"), lambda *a: None)
            result = review.write_scores(out, CASES, root=root)
            self.assertEqual(result["mode"], "subset")


if __name__ == "__main__":
    unittest.main()


class WordingTests(unittest.TestCase):
    def answer_first(self, packet):
        packet["items"].sort(key=lambda i: i["action"] != "answer")
        return packet

    def test_new_packets_ask_whether_citations_establish_the_answer(self):
        packet, _ = build_packet(arms(), CASES, LINES, seed=7)
        self.assertEqual(packet["questions"], review.QUESTIONS)
        judgments = {"items": {}}
        asked = []
        replies = iter(["yes", "no", "", "quit"])
        grade(self.answer_first(packet), judgments,
              lambda p: asked.append(p) or next(replies), lambda *a: None,
              lambda: None)  # fmt: skip
        self.assertIn("Do the cited lines establish the answer", asked[1])

    def test_m5_packets_without_wording_keep_the_original_questions(self):
        packet, _ = build_packet(arms(), CASES, LINES, seed=7)
        del packet["questions"]
        asked = []
        replies = iter(["yes", "yes", "", "quit"])
        grade(self.answer_first(packet), {"items": {}},
              lambda p: asked.append(p) or next(replies), lambda *a: None,
              lambda: None)  # fmt: skip
        self.assertIn("Every claim supported by its cited lines?", asked[1])

    def test_committed_m5_packet_has_no_wording_field(self):
        m5 = json.loads(
            (Path(__file__).parents[1] / "review/m5/packet.json").read_text()
        )
        self.assertNotIn("questions", m5)
