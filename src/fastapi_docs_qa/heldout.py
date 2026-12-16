"""One-time held-out evaluation (M8), frozen with the design in M7.

`run` checks the freeze manifest before it opens the private labels, then answers
every held-out question once per pre-registered arm. Reports stay in
`.private/results/`; a second run is refused. `rerun` replaces an arm only when
its report has infrastructure errors, keeps the failed report and logs the
deviation. `summary` writes aggregate metrics only: no IDs, questions, answers or
citations, so the private set stays usable.

Error messages never quote a held-out label.
"""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean

from .evaluation import ACTIONS, ROOT, load_dev, recall_at_k, require, validate

PRIVATE = ROOT / ".private"
TEST = PRIVATE / "test.jsonl"
OUT = PRIVATE / "results"
PUBLIC = ROOT / "results" / "heldout-aggregate.json"
ARMS = ("default", "strict")  # pre-registered: semantic baseline, verifier v3
K = 5


def normalized(question):
    return " ".join(question.casefold().split())


def load_test(path):
    lines = [line for line in Path(path).read_text().splitlines() if line.strip()]
    cases = [json.loads(line) for line in lines]
    require(bool(cases), "Empty held-out set")
    # Count drafts first: an unfilled template has empty fields by design.
    drafts = sum(
        not isinstance(c, dict) or c.get("status") != "verified" for c in cases
    )
    require(drafts == 0, f"{drafts} of {len(cases)} held-out labels are not verified")
    for case in cases:
        validate(case, prefix="T")
    ids = [c["id"] for c in cases]
    require(len(set(ids)) == len(ids), "Duplicate held-out ID")
    questions = [normalized(c["question"]) for c in cases]
    require(len(set(questions)) == len(questions), "Duplicate held-out question")
    dev = {normalized(c["question"]) for c in load_dev()}
    require(
        not dev & set(questions), "A held-out question repeats a development question"
    )
    return cases


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def report_path(out, arm):
    return Path(out) / f"heldout-{arm}.json"


def answer_arm(test, out, arm, model, index, cases):
    from .answer import run_dev

    rows = run_dev(lambda: index, model, K, cases)
    path = report_path(out, arm)
    Path(out).mkdir(mode=0o700, parents=True, exist_ok=True)
    with path.open("x") as f:
        json.dump(
            {"arm": arm, "k": K, "test_sha256": sha256(test), "rows": rows},
            f,
            indent=2,
            ensure_ascii=False,
        )
        f.write("\n")
    return path


def run(test, out, arms, factory, frozen):
    """Answer the held-out set once per arm. `arms` maps names to selectors."""
    frozen()  # before the private labels are read
    for arm in arms:
        require(not report_path(out, arm).exists(), f"Arm {arm} already ran")
    cases = load_test(test)
    index = factory()
    return [answer_arm(test, out, arm, m, index, cases) for arm, m in arms.items()]


def rerun(test, out, arm, model, reason, factory, frozen):
    """Replace an arm whose run failed on infrastructure, keeping the evidence."""
    frozen()
    old = report_path(out, arm)
    report = json.loads(old.read_text())
    errors = sum(r["action"] == "error" for r in report["rows"])
    require(errors > 0, f"Arm {arm} has no errors; a rerun is not allowed")
    require(bool(reason.strip()), "Give the reason for the rerun")
    n = 1
    while (kept := Path(out) / f"heldout-{arm}-invalid-{n}.json").exists():
        n += 1
    old.rename(kept)
    log_path = Path(out) / "deviations.json"
    log = json.loads(log_path.read_text()) if log_path.exists() else []
    log.append({"arm": arm, "reason": reason, "errors": errors, "kept": kept.name})
    log_path.write_text(json.dumps(log, indent=2) + "\n")
    cases = load_test(test)
    return answer_arm(test, out, arm, model, factory(), cases)


def wilson(k, n, z=1.959964):
    from .review import wilson as interval

    return list(interval(k, n, z))


def aggregate(rows, cases):
    from .answer import summarize

    counts = summarize(rows, cases, prefix="T")
    action_ok = sum(
        r["action"] == ACTIONS[c["kind"]] for r, c in zip(rows, cases, strict=True)
    )
    by_kind = {}
    for kind in ACTIONS:
        pairs = [(r, c) for r, c in zip(rows, cases, strict=True) if c["kind"] == kind]
        by_kind[kind] = {
            "n": len(pairs),
            "action_ok": sum(r["action"] == ACTIONS[c["kind"]] for r, c in pairs),
        }
    keep = ("total", "actions", "citation_rate", "evidence_spans_touched",
            "evidence_spans", "false_declines", "answers_on_unanswerable",
            "errors", "max_citations")  # fmt: skip
    return {
        **{k: counts[k] for k in keep if k in counts},
        "action_ok": action_ok,
        "action_ci95": wilson(action_ok, len(rows)),
        "by_kind": by_kind,
        "p50_ms": sorted(r["ms"] for r in rows)[len(rows) // 2],
    }


def write_summary(test, out, public, review=None):
    cases = load_test(test)
    arms = {}
    rows_by_arm = {}
    for arm in ARMS:
        path = report_path(out, arm)
        if path.exists():
            report = json.loads(path.read_text())
            require(report["test_sha256"] == sha256(test), "Labels changed after run")
            rows_by_arm[arm] = report["rows"]
            arms[arm] = aggregate(report["rows"], cases)
    require(bool(arms), "No held-out reports")
    rows = next(iter(rows_by_arm.values()))
    answerable = [(r, c) for r, c in zip(rows, cases, strict=True) if c["evidence"]]
    scores = [recall_at_k(c["evidence"], r["ranked"], K) for r, c in answerable]
    recall = [x for x in scores if x is not None]  # None only without evidence
    multi = [(r, c) for r, c in answerable if c["kind"] == "multi"]
    paired = None
    scores_path = Path(review) if review else None
    if scores_path and scores_path.exists():
        scores = json.loads(scores_path.read_text())
        require(scores.get("mode") == "full", "The held-out review must be complete")
        for arm, stats in scores["arms"].items():
            arms[arm]["human"] = {
                k: stats[k]
                for k in (
                    "success",
                    "n",
                    "success_ci95",
                    "correct",
                    "supported",
                    "answers_reviewed",
                    "rule_scored",
                )
            }
        paired = {
            "mcnemar_p": scores["paired"]["mcnemar_p"],
            "only": scores["paired"]["only"],
        }
    data = {
        "n": len(cases),
        "arms": arms,
        "human_paired": paired,
        "retrieval": {
            "recall_at_5": round(mean(recall), 4) if recall else None,
            "multi_complete_at_5": sum(
                recall_at_k(c["evidence"], r["ranked"], K) == 1 for r, c in multi
            ),
            "multi": len(multi),
        },
    }
    with Path(public).open("x") as f:
        f.write(json.dumps(data, indent=2) + "\n")
    return data


def main():
    from .answer import Semantic
    from .freeze import require_frozen
    from .hybrid import CLAUSE_FUSION
    from .retrieval import build
    from .verify import Verified

    models = {"default": Semantic, "strict": Verified}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["run", "rerun", "summary"])
    parser.add_argument("--arm", choices=ARMS, help="Run or rerun only this arm")
    parser.add_argument("--reason", default="", help="Required for rerun")
    args = parser.parse_args()

    def factory():
        return build(CLAUSE_FUSION, "context")

    try:
        if args.command == "run":
            arms = [args.arm] if args.arm else list(ARMS)
            index = factory()
            # run_dev binds each selector to the shared index.
            paths = run(
                TEST, OUT, {a: models[a] for a in arms}, lambda: index, require_frozen
            )
            print("Wrote", *[p.name for p in paths])
        elif args.command == "rerun":
            require(args.arm is not None, "Name the arm to rerun")
            index = factory()
            path = rerun(
                TEST, OUT, args.arm, models[args.arm], args.reason, lambda: index,
                require_frozen,
            )  # fmt: skip
            print("Wrote", path.name)
        else:
            write_summary(TEST, OUT, PUBLIC, PRIVATE / "review" / "scores.json")
            print("Wrote", PUBLIC)
    except (ValueError, FileExistsError) as exc:
        raise SystemExit(str(exc)) from None
