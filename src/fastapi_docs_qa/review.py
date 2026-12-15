"""Blinded human review of two answer arms (M5).

`packet` merges both arms' answers to answerable questions and clarifications of
ambiguous ones, drops identical duplicates and shuffles them with a fixed seed.
The packet shows no arm, timing or trace; the arm mapping lives in a separate key.
`subset` optionally freezes a smaller review: every item of the retrieval-miss
questions plus a seeded random sample of whole questions. `grade` asks the owner
for judgments and saves after each item. `score` refuses partial grading or
changed inputs, then unblinds: in full when every item is graded, otherwise as a
labeled estimate from the subset.

Everything else is scored by rule, following DECISIONS.md: a decline succeeds only
on an unanswerable question; an answer to an unanswerable or ambiguous question,
a clarification of a non-ambiguous question and an error all fail. The expected
action for an ambiguous question is a clarification, as in the action score.
"""

import argparse
import hashlib
import json
import math
import random
from pathlib import Path
from typing import Any

from .evaluation import ROOT, contains, link, require

SEED = 20261215
SUBSET_SEED = 20261216
SUBSET_SIZE = 30
ARMS = {
    "baseline": "results/dev-rerank-semantic-baseline.json",
    "verifier-v3": "results/dev-clause-fusion-verified-v3.json",
}
DIR = ROOT / "review" / "m5"
ANSWERABLE = ("single", "multi")
# M5 asked whether claims were supported by their cited lines; for quoted answers
# that was always true (27/27). New packets ask whether the citations establish
# the answer. Each packet stores its wording; packets without it use M5's.
M5_QUESTIONS = {
    "answer": "All rubric items correct?",
    "clarify": "Does it resolve the labeled ambiguity?",
    "supported": "Every claim supported by its cited lines?",
}
QUESTIONS = {
    **M5_QUESTIONS,
    "supported": "Do the cited lines establish the answer to the question?",
}


def reviewed(row, case):
    """True when the response needs a human judgment."""
    return (row["action"] == "answer" and case["kind"] in ANSWERABLE) or (
        row["action"] == "clarify" and case["kind"] == "ambiguous"
    )


def build_packet(arms, cases, lines, seed=SEED):
    merged: dict[str, dict[str, Any]] = {}
    for arm, rows in arms.items():
        for cid, case in cases.items():
            row = rows[cid]
            if not reviewed(row, case):
                continue
            body = {"case": cid, "action": row["action"], "text": row["text"],
                    "citations": row["citations"]}  # fmt: skip
            digest = hashlib.sha256(
                json.dumps(body, sort_keys=True).encode()
            ).hexdigest()
            if digest not in merged:
                for ref in row["citations"]:
                    require(ref in lines, f"Citation {ref} missing from evidence")
                merged[digest] = {"body": body, "arms": []}
            merged[digest]["arms"].append(arm)
    order = sorted(merged)
    random.Random(seed).shuffle(order)
    width = max(2, len(str(len(order))))
    items, key = [], {}
    for n, digest in enumerate(order, 1):
        body, case = merged[digest]["body"], cases[merged[digest]["body"]["case"]]
        item = f"R{n:0{width}d}"
        items.append(
            {
                "item": item,
                "case": body["case"],
                "kind": case["kind"],
                "question": case["question"],
                "rubric": case["rubric"],
                "action": body["action"],
                "text": body["text"],
                "citations": [
                    {"ref": r, "link": link(r), "line": lines[r]}
                    for r in body["citations"]
                ],
            }
        )
        key[item] = {"case": body["case"], "arms": merged[digest]["arms"]}
    packet = {"seed": seed, "questions": QUESTIONS, "items": items}
    return packet, {"seed": seed, "items": key}


def done(item, judgment):
    return (
        judgment is not None
        and isinstance(judgment.get("correct"), bool)
        and (item["action"] != "answer" or isinstance(judgment.get("supported"), bool))
        and "note" in judgment
    )


def pending(packet, judgments, only=None):
    return [
        i["item"]
        for i in packet["items"]
        if (only is None or i["item"] in only)
        and not done(i, judgments["items"].get(i["item"]))
    ]


QUIT = object()


def yes_no(ask, prompt):
    while True:
        reply = ask(prompt + " [yes/no/quit] ").strip().lower()
        if reply == "quit":
            return QUIT
        if reply in ("yes", "no"):
            return reply == "yes"


def grade(packet, judgments, ask, show, save, only=None):
    """Ask for each pending item; an item is saved only once it is complete."""
    todo = set(pending(packet, judgments, only))
    total = len(packet["items"]) if only is None else len(only)
    for item in packet["items"]:
        if item["item"] not in todo:
            continue
        left = len(pending(packet, judgments, only))
        show(
            f"\n{item['item']} ({total - left + 1}/{total}) {item['case']} {item['kind']}"
        )
        show(f"Question: {item['question']}")
        show("Rubric:\n" + "\n".join(f"  - {r}" for r in item["rubric"]))
        show(f"Response ({item['action']}):\n{item['text']}")
        for n, c in enumerate(item["citations"], 1):
            show(f"[{n}] {c['ref']} {c['link']}\n    {c['line']}")
        wording = packet.get("questions", M5_QUESTIONS)
        question = wording["answer" if item["action"] == "answer" else "clarify"]
        correct = yes_no(ask, question)
        if correct is QUIT:
            return
        supported = None
        if item["action"] == "answer":
            supported = yes_no(ask, wording["supported"])
            if supported is QUIT:
                return
        note = ask("Note (optional, Enter to skip) ").strip()
        if note.lower() == "quit":
            return
        judgments["items"][item["item"]] = {
            "correct": correct,
            "supported": supported,
            "note": note,
        }
        save()


def wilson(k, n, z=1.959964):
    if n == 0:
        return (None, None)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (round(centre - margin, 4), round(centre + margin, 4))


def mcnemar(b, c):
    """Exact two-sided McNemar test on discordant pairs."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, j) for j in range(min(b, c) + 1))
    return min(1.0, 2 * tail / 2**n)


def outcome(row, case, judgment):
    """Return (success, correct, supported, rule_scored) for one response."""
    if judgment is None:
        ok = row["action"] == "decline" and case["kind"] == "unanswerable"
        return ok, ok, None, True
    if row["action"] == "clarify":
        return judgment["correct"], judgment["correct"], None, False
    cited = bool(row["citations"]) and all(
        any(contains(p, c) for p in row["ranked"]) for c in row["citations"]
    )
    ok = judgment["correct"] and judgment["supported"] and cited
    return ok, judgment["correct"], judgment["supported"], False


def retrieval_misses(arms, cases):
    """Answerable questions whose labeled evidence is not all in the top five."""
    rankings = {
        json.dumps([r[c]["ranked"] for c in sorted(cases)]) for r in arms.values()
    }
    require(len(rankings) == 1, "Arms retrieved different passages")
    rows = next(iter(arms.values()))
    return sorted(
        cid
        for cid, case in cases.items()
        if case["kind"] in ANSWERABLE
        and not all(
            any(contains(p, g) for p in rows[cid]["ranked"]) for g in case["evidence"]
        )
    )


def judged_by_arm(key, judgments, arms):
    by_arm: dict[str, dict[str, Any]] = {arm: {} for arm in arms}
    for item, entry in key["items"].items():
        for arm in entry["arms"]:
            by_arm[arm][entry["case"]] = judgments["items"].get(item)
    return by_arm


def score(packet, key, judgments, arms, cases):
    require(not pending(packet, judgments), "Grading is incomplete")
    require(key["seed"] == packet["seed"], "Key does not match packet")
    by_arm = judged_by_arm(key, judgments, arms)
    miss = retrieval_misses(arms, cases)
    results, success = {}, {}
    for arm, rows in arms.items():
        stats: dict[str, Any] = {"n": 0, "success": 0, "correct": 0, "answers_reviewed": 0,
                 "supported": 0, "rule_scored": 0, "false_declines": 0,
                 "retrieval_miss_success": 0}  # fmt: skip
        success[arm] = {}
        for cid, case in cases.items():
            row = rows[cid]
            judgment = by_arm[arm].get(cid)
            require(
                (judgment is not None) == reviewed(row, case), f"Key mismatch {cid}"
            )
            ok, correct, supported, rule = outcome(row, case, judgment)
            stats["n"] += 1
            stats["success"] += ok
            stats["correct"] += correct
            stats["rule_scored"] += rule
            if supported is not None:
                stats["answers_reviewed"] += 1
                stats["supported"] += supported
            stats["false_declines"] += (
                row["action"] == "decline" and case["kind"] in ANSWERABLE
            )
            stats["retrieval_miss_success"] += ok and cid in miss
            success[arm][cid] = ok
        stats["success_ci95"] = wilson(stats["success"], stats["n"])
        results[arm] = stats
    names = list(arms)
    only = {
        a: sum(success[a][c] and not success[b][c] for c in cases)
        for a, b in (names, names[::-1])
    }
    return {
        "mode": "full",
        "arms": results,
        "retrieval_miss": miss,
        "paired": {"only": only, "mcnemar_p": round(mcnemar(*only.values()), 4)},
    }


def choose_subset(key, misses, size=SUBSET_SIZE, seed=SUBSET_SEED):
    """All items of the retrieval-miss questions, then whole questions drawn at
    random until the item count reaches `size`. Uses no response or judgment."""
    items: dict[str, list[str]] = {}
    for item, entry in sorted(key["items"].items()):
        items.setdefault(entry["case"], []).append(item)
    forced = sorted(c for c in misses if c in items)
    population = sorted(c for c in items if c not in forced)
    order = list(population)
    random.Random(seed).shuffle(order)
    total, sampled = sum(len(items[c]) for c in forced), []
    for case in order:
        if total >= size:
            break
        sampled.append(case)
        total += len(items[case])
    chosen = [i for c in forced + sampled for i in items[c]]
    return {"seed": seed, "size": size, "forced": forced, "sampled": sampled,
            "population": population, "items": sorted(chosen)}  # fmt: skip


def score_subset(packet, key, judgments, arms, cases, subset):
    """Estimate success out of 50 from rule outcomes, the retrieval-miss census
    and the sampled pass rate applied to unsampled reviewable responses."""
    only = set(subset["items"])
    require(not pending(packet, judgments, only), "Subset grading is incomplete")
    require(key["seed"] == packet["seed"], "Key does not match packet")
    by_arm = judged_by_arm(key, judgments, arms)
    forced, sampled = set(subset["forced"]), set(subset["sampled"])
    population = set(subset["population"])
    results, success = {}, {}
    for arm, rows in arms.items():
        known, miss_ok, sample_ok, sample_n, unsampled = 0, 0, 0, 0, 0
        success[arm] = {}
        for cid, case in cases.items():
            row = rows[cid]
            need = reviewed(row, case)
            if need and cid in population and cid not in sampled:
                unsampled += 1
                continue
            judgment = by_arm[arm].get(cid)
            require((judgment is not None) == need, f"Key mismatch {cid}")
            ok = outcome(row, case, judgment)[0]
            success[arm][cid] = ok
            if need and cid in sampled:
                sample_n += 1
                sample_ok += ok
            else:
                known += ok
            if cid in forced:
                miss_ok += ok
        rate = sample_ok / sample_n if sample_n else None
        estimate = (
            known + sample_ok + (unsampled * rate if rate is not None else 0)
            if rate is not None or unsampled == 0
            else None
        )
        results[arm] = {
            "known_success": known,
            "sample": {
                "success": sample_ok,
                "n": sample_n,
                "unsampled": unsampled,
                "ci95": list(wilson(sample_ok, sample_n)),
            },
            "estimated_success": None if estimate is None else round(estimate, 1),
            "retrieval_miss": {"success": miss_ok, "n": len(forced)},
        }
    names = list(arms)
    paired = sorted(sampled)
    only_ok = {
        a: sum(success[a][c] and not success[b][c] for c in paired)
        for a, b in (names, names[::-1])
    }
    return {
        "mode": "subset",
        "note": "Estimates: rule outcomes and the retrieval-miss census are exact; "
        "unsampled reviewable responses take the arm's sampled pass rate.",
        "arms": results,
        "retrieval_miss": sorted(forced),
        "paired": {
            "questions": len(paired),
            "only": only_ok,
            "mcnemar_p": round(mcnemar(*only_ok.values()), 4),
        },
    }


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_rows(path):
    return {r["id"]: r for r in json.loads(Path(path).read_text())["rows"]}


def write_json(path, data, exclusive=False):
    text = json.dumps(data, indent=2, ensure_ascii=False) + "\n"
    if exclusive:
        with Path(path).open("x") as f:
            f.write(text)
        return
    tmp = Path(path).with_suffix(".tmp")
    tmp.write_text(text)
    tmp.replace(path)


def relative(path, root):
    return Path(path).resolve().relative_to(Path(root).resolve()).as_posix()


def write_packet(out, reports, dev, cases, lines, seed=SEED, root=ROOT):
    """Paths in the key are relative to `root`, so the key works in any checkout."""
    out = Path(out)
    require(not (out / "packet.json").exists(), f"Packet exists in {out}")
    arms = {name: load_rows(path) for name, path in reports.items()}
    packet, key = build_packet(arms, cases, lines, seed)
    key["files"] = {relative(p, root): sha256(p) for p in [*reports.values(), dev]}
    key["reports"] = {name: relative(p, root) for name, p in reports.items()}
    key["dev"] = relative(dev, root)
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "packet.json", packet, exclusive=True)
    write_json(out / "key.json", key, exclusive=True)
    return packet


def load_judgments(out):
    out = Path(out)
    digest = sha256(out / "packet.json")
    path = out / "judgments.json"
    if not path.exists():
        return {"packet_sha256": digest, "items": {}}
    judgments = json.loads(path.read_text())
    require(judgments["packet_sha256"] == digest, "Judgments belong to another packet")
    return judgments


def load_inputs(out, root):
    out = Path(out)
    key = json.loads((out / "key.json").read_text())
    for path, digest in key["files"].items():
        require(
            sha256(Path(root) / path) == digest,
            f"Changed since the packet was built: {path}",
        )
    arms = {name: load_rows(Path(root) / p) for name, p in key["reports"].items()}
    return key, arms


def write_subset(out, cases, size=SUBSET_SIZE, seed=SUBSET_SEED, root=ROOT):
    out = Path(out)
    require(not (out / "subset.json").exists(), f"Subset exists in {out}")
    key, arms = load_inputs(out, root)
    subset = choose_subset(key, retrieval_misses(arms, cases), size, seed)
    subset["packet_sha256"] = sha256(out / "packet.json")
    write_json(out / "subset.json", subset, exclusive=True)
    return subset


def load_subset(out):
    path = Path(out) / "subset.json"
    if not path.exists():
        return None
    subset = json.loads(path.read_text())
    require(
        subset["packet_sha256"] == sha256(Path(out) / "packet.json"),
        "Subset belongs to another packet",
    )
    return subset


def run_grade(out, ask=input, show=print, all_items=False):
    """Grade the frozen subset when one exists, unless all_items is set."""
    out = Path(out)
    packet = json.loads((out / "packet.json").read_text())
    judgments = load_judgments(out)
    subset = None if all_items else load_subset(out)
    only = None if subset is None else set(subset["items"])
    grade(
        packet,
        judgments,
        ask,
        show,
        lambda: write_json(out / "judgments.json", judgments),
        only,
    )
    total = len(packet["items"]) if only is None else len(only)
    left = len(pending(packet, judgments, only))
    show(f"\n{total - left}/{total} graded.")


def write_scores(out, cases, root=ROOT):
    """Full scores when every item is graded, otherwise the subset estimate."""
    out = Path(out)
    require(not (out / "scores.json").exists(), f"Scores exist in {out}")
    packet = json.loads((out / "packet.json").read_text())
    key, arms = load_inputs(out, root)
    judgments = load_judgments(out)
    subset = load_subset(out)
    if pending(packet, judgments) and subset is not None:
        result = score_subset(packet, key, judgments, arms, cases, subset)
    else:
        result = score(packet, key, judgments, arms, cases)
    result["inputs"] = {**key["files"], "packet": judgments["packet_sha256"],
                        "judgments": sha256(out / "judgments.json")}  # fmt: skip
    write_json(out / "scores.json", result, exclusive=True)
    return result


def main():
    from .answer import evidence
    from .evaluation import DEV, load_dev
    from .retrieval import corpus

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["packet", "subset", "grade", "score"])
    parser.add_argument(
        "--split",
        choices=["dev", "heldout"],
        default="dev",
        help="heldout reviews the private M8 reports; files stay in .private/",
    )
    parser.add_argument("--dir", type=Path)
    parser.add_argument(
        "--all", action="store_true", help="Grade every item, not only the subset"
    )
    args = parser.parse_args()
    try:
        if args.split == "heldout":
            from . import heldout

            cases = {c["id"]: c for c in heldout.load_test(heldout.TEST)}
            reports = {a: heldout.report_path(heldout.OUT, a) for a in heldout.ARMS}
            labels, folder = heldout.TEST, args.dir or heldout.PRIVATE / "review"
        else:
            cases = {c["id"]: c for c in load_dev()}
            reports = {name: ROOT / p for name, p in ARMS.items()}
            labels, folder = DEV, args.dir or DIR
        if args.command == "packet":
            lines = evidence(corpus(layout="context"))
            packet = write_packet(folder, reports, labels, cases, lines)
            print(f"{len(packet['items'])} items written to {folder}")
        elif args.command == "subset":
            require(args.split == "dev", "The held-out protocol grades every response")
            subset = write_subset(folder, cases)
            print(
                f"{len(subset['items'])} items from {len(subset['forced'])} "
                f"retrieval-miss and {len(subset['sampled'])} sampled questions"
            )
        elif args.command == "grade":
            run_grade(folder, all_items=args.all)
        else:
            result = write_scores(folder, cases)
            if args.split == "dev":
                print(json.dumps(result, indent=2))
            else:  # keep held-out IDs off the terminal log
                print(f"Scores written to {folder / 'scores.json'}")
    except ValueError as exc:
        raise SystemExit(str(exc)) from None
