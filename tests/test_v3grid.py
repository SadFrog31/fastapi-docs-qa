import unittest
from unittest.mock import patch

from fastapi_docs_qa import gates
from fastapi_docs_qa import v3grid as grid
from fastapi_docs_qa.answer import Semantic
from fastapi_docs_qa.evaluation import DATA, load_dev
from fastapi_docs_qa.hybrid import Hybrid
from fastapi_docs_qa.retrieval import BM25, Dense, Passage

from .test_gates_wiring import UPLOAD, VAGUE, ask, encode, index, rows


def case(case_id, kind, question, evidence=()):
    return {
        "id": case_id,
        "status": "verified",
        "kind": kind,
        "question": question,
        "rubric": [f"criterion {case_id}"],
        "evidence": list(evidence),
    }


DEV = [
    case("D001", "single", "Where is the CORS origin list?", ["cors:3-4"]),
    case("D002", "unanswerable", "How do I add rate limiting quotas to uploads?"),
    case("D003", "ambiguous", VAGUE),
]
SHORT = [
    case("S001", "single", UPLOAD, ["request-files:3-3"]),
    case("S002", "unanswerable", "How do I use WebSockets?"),
]
CONFIGS = [
    {"clarify": "spread", "decline": "weak", "pages": 1, "theta": -1.0, "coverage": 0},
    {"clarify": "spread", "decline": "weak", "pages": 99, "theta": 0.9, "coverage": 0},
    {"clarify": "spread", "decline": "weak", "pages": 99, "theta": -1, "coverage": 0.9},
    {"clarify": "margin", "decline": "weak", "tau": 1.0, "theta": -1.0, "coverage": 0},
    {"clarify": "margin", "decline": "weak", "tau": 0.0, "theta": 0.5, "coverage": 0.5},
]


def context(idx):
    return {p.ref: p.text for p in idx.rows}, gates.heading_terms(idx.rows)


class Collect(unittest.TestCase):
    def test_records_signals_once_per_question(self):
        signals = grid.collect(index(), SHORT)
        self.assertEqual([s["id"] for s in signals], ["S001", "S002"])
        for s in signals:
            self.assertEqual(len(s["ranked"]), len(s["cosines"]))
            self.assertIsInstance(s["best"], float)
            self.assertGreaterEqual(s["ms"], 0)

    def test_offline_decisions_match_the_online_model(self):
        idx = index()
        texts, headings = context(idx)
        cases = DEV + SHORT
        signals = grid.collect(idx, cases)
        for settings in CONFIGS:
            for c, signal in zip(cases, signals, strict=True):
                with self.subTest(settings=settings, id=c["id"]):
                    online = ask(index(), gates.Gated(**settings), c["question"])
                    offline = grid.decide(signal, settings, texts, headings)
                    self.assertEqual(offline, online)

    def assert_equivalent(self, make_index, cases):
        texts, headings = context(make_index())
        signals = grid.collect(make_index(), cases)
        for settings in CONFIGS:
            for c, signal in zip(cases, signals, strict=True):
                with self.subTest(settings=settings, id=c["id"]):
                    online = ask(make_index(), gates.Gated(**settings), c["question"])
                    offline = grid.decide(signal, settings, texts, headings)
                    self.assertEqual(offline, online)

    def test_equivalent_with_fewer_than_five_passages(self):
        def small():
            corpus = rows()[:3]
            return Hybrid(BM25(corpus), Dense(corpus, encode), use_clauses=True)

        self.assertEqual(len(small().search(UPLOAD, 5)), 3)
        self.assertEqual(len(grid.collect(small(), SHORT[:1])[0]["cosines"]), 3)
        self.assertEqual(len(small().rows), 3)
        self.assert_equivalent(small, DEV + SHORT)

    def test_equivalent_without_evidence_lines(self):
        def bare():
            corpus = [Passage(p.ref, p.heading, p.text) for p in rows()]
            return Hybrid(BM25(corpus), Dense(corpus, encode), use_clauses=True)

        (signal,) = grid.collect(bare(), SHORT[:1])
        self.assertIsNone(signal["best"])
        self.assertEqual(signal["proposal"]["action"], "decline")
        self.assert_equivalent(bare, DEV + SHORT)

    def test_equivalent_when_generation_fails(self):
        with patch.object(Semantic, "rank", side_effect=ValueError("boom")):
            (signal,) = grid.collect(index(), SHORT[:1])
            self.assertEqual(signal["proposal"]["action"], "error")
            self.assert_equivalent(index, DEV + SHORT)

    def test_cascade_needs_a_live_run(self):
        idx = index()
        texts, headings = context(idx)
        (signal,) = grid.collect(idx, SHORT[:1])
        settings = {"clarify": "spread", "decline": "cascade", "pages": 9}
        with self.assertRaises(ValueError):
            grid.decide(signal, settings, texts, headings)


def perfect(cases):
    rows = []
    for c in cases:
        action = {"single": "answer", "multi": "answer"}.get(c["kind"])
        action = (
            action or {"unanswerable": "decline", "ambiguous": "clarify"}[c["kind"]]
        )
        refs = list(c["evidence"]) if action == "answer" else []
        rows.append(
            {
                "id": c["id"],
                "ranked": refs,
                "action": action,
                "text": "x",
                "citations": refs,
                "links": [],
                "ms": 100.0,
            }
        )
    return rows


class Targets(unittest.TestCase):
    def setUp(self):
        self.dev = load_dev()
        self.short = [
            case(f"S{n:03}", "single", f"Fixture {n}?", ["body:3-3"])
            for n in range(1, 25)
        ] + [case(f"S{n:03}", "unanswerable", f"Fixture {n}?") for n in range(25, 31)]

    def test_perfect_rows_meet_every_target(self):
        result = grid.targets(
            perfect(self.dev), self.dev, perfect(self.short), self.short
        )
        self.assertTrue(all(m["met"] for m in result.values()), result)
        self.assertEqual(result["short_answered"]["value"], 24)
        self.assertEqual(result["dev_spans"]["value"], 44)

    def test_each_target_can_fail(self):
        dev, short = perfect(self.dev), perfect(self.short)
        unanswerable = [
            r for r, c in zip(dev, self.dev, strict=True) if c["kind"] == "unanswerable"
        ]
        for row in unanswerable[:3]:
            row.update(action="answer", citations=[])
        ambiguous = [
            r for r, c in zip(dev, self.dev, strict=True) if c["kind"] == "ambiguous"
        ]
        for row in ambiguous[:3]:
            row.update(action="decline")
        for row in short[:5]:
            row.update(action="decline", citations=[])
        dev[0]["ms"] = dev[1]["ms"] = 2000.0
        for row in dev[2:30]:
            row["ms"] = 1600.0
        result = grid.targets(dev, self.dev, short, self.short)
        missed = {name for name, m in result.items() if not m["met"]}
        self.assertEqual(
            missed,
            {
                "short_answered",
                "unanswerable_answered",
                "ambiguous_clarified",
                "p50_ms",
            },
        )
        self.assertEqual(result["false_declines"]["value"], 5)

    def test_p50_is_nearest_rank(self):
        self.assertEqual(grid.p50([3.0, 1.0, 2.0, 4.0]), 2.0)
        self.assertEqual(grid.p50([5.0]), 5.0)


class Choose(unittest.TestCase):
    def point(self, n, met, action_ok, false_declines=0, answered=0):
        def measure(value, ok=True):
            return {"value": value, "met": ok}

        return {
            "candidate": "F1-A+F2-a",
            "settings": {"n": n},
            "met": met,
            "measures": {
                "dev_action": measure(action_ok),
                "short_action": measure(0),
                "false_declines": measure(false_declines),
                "unanswerable_answered": measure(answered),
            },
        }

    def test_best_point_meeting_all_targets(self):
        points = [
            self.point(0, False, 50),
            self.point(1, True, 44, false_declines=2),
            self.point(2, True, 44, false_declines=1),
            self.point(3, True, 43),
        ]
        chosen = grid.choose(points)
        assert chosen is not None
        self.assertEqual(chosen["settings"], {"n": 2})

    def test_none_when_nothing_meets_targets(self):
        self.assertIsNone(grid.choose([self.point(0, False, 50)]))


class Registration(unittest.TestCase):
    def test_grid_matches_the_hash_recorded_in_decisions(self):
        self.assertEqual(grid.grid_sha256(), grid.REGISTERED)
        decisions = (DATA.parent / "DECISIONS.md").read_text()
        self.assertIn(grid.REGISTERED, decisions)
        grid.check_registered()

    def test_a_changed_grid_is_refused(self):
        with patch.dict(grid.GRID, {"theta": (0.1,)}), self.assertRaises(ValueError):
            grid.check_registered()

    def test_band_is_a_single_preregistered_choice(self):
        self.assertEqual(grid.BAND, (-0.05, 0.05))


class Grid(unittest.TestCase):
    def test_latency_is_left_to_confirm(self):
        idx = index()
        texts, headings = context(idx)
        dev, short = grid.collect(idx, DEV), grid.collect(idx, SHORT)
        fast = grid.evaluate_grid(dev, DEV, short, SHORT, texts, headings)
        for s in dev:
            s["ms"] = 99999.0
        slow = grid.evaluate_grid(dev, DEV, short, SHORT, texts, headings)
        self.assertEqual([p["met"] for p in fast], [p["met"] for p in slow])
        self.assertTrue(all(p["measures"]["p50_ms"]["met"] is None for p in slow))
        result = grid.targets(
            grid.rows_for(dev, CONFIGS[0], texts, headings),
            DEV,
            grid.rows_for(short, CONFIGS[0], texts, headings),
            SHORT,
        )
        self.assertFalse(result["p50_ms"]["met"])

    def test_every_point_is_scored(self):
        idx = index()
        texts, headings = context(idx)
        dev, short = grid.collect(idx, DEV), grid.collect(idx, SHORT)
        points = grid.evaluate_grid(dev, DEV, short, SHORT, texts, headings)
        sizes = {name: len(values) for name, values in grid.GRID.items()}
        expected = (sizes["pages"] + sizes["tau"]) * sizes["theta"] * sizes["coverage"]
        self.assertEqual(len(points), expected)
        self.assertTrue(all(isinstance(p["met"], bool) for p in points))
        clarified = [p for p in points if p["settings"].get("pages") == 2]
        self.assertTrue(clarified)


if __name__ == "__main__":
    unittest.main()
