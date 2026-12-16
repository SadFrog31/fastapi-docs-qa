"""v3 grid runner: collect signals once on CPU, score every grid point offline.

Commands (development data only; both sets are used for tuning):
  collect  --output results/v3-signals.json     retrieval + line ranking, needs NOMIC_GGUF
  grid     --signals F --output results/v3-grid.json   offline, no model
  confirm  --settings JSON --output results/v3-confirm-....json   live Gated run

The F2-b cascade needs live GPU generation and is not part of the offline grid.
Short-dev labels must all be owner-verified before `collect` or `confirm` runs.
"""

import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
from time import perf_counter
from typing import Any

from . import gates, shortdev
from .answer import CLARIFY, CONTEXT_K, DECLINE, Semantic, generate, response, run_dev
from .answer import summarize as summarize_rows
from .evaluation import DEV, SOURCE, load_dev, require

# Pre-registered in DECISIONS.md before any scored run. Do not edit after runs.
GRID = {
    "pages": (2, 3, 4, 5),
    "tau": (0.01, 0.02, 0.03, 0.04, 0.05, 0.075, 0.10),
    "theta": (0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70),
    "coverage": (0.0, 0.25, 0.34, 0.50, 0.67),
}
# F2-b band around the chosen theta (live GPU runs only, with owner approval).
# Offsets from the chosen theta: low = theta - 0.05, high = theta + 0.05.
BAND = (-0.05, 0.05)
# SHA-256 of GRID and BAND, also recorded in DECISIONS.md. A change to either
# fails every command until both records are updated, which shows in the diff.
REGISTERED = "53c48760f0cbf1032a69b54b80c556a176981a0c4acfdd135f6671bfb0949e42"


def grid_sha256():
    data = json.dumps(
        {"grid": GRID, "band": BAND}, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(data.encode()).hexdigest()


def check_registered():
    require(
        grid_sha256() == REGISTERED,
        "Grid differs from the pre-registered hash in DECISIONS.md",
    )


TARGETS = {
    "short_answered": ("≥", 20),
    "unanswerable_answered": ("≤", 2),
    "false_declines": ("≤", 6),
    "ambiguous_clarified": ("≥", 6),
    "dev_action": ("≥", 42),
    "dev_spans": ("≥", 29),
    "p50_ms": ("≤", 1500.0),
}


def collect(index, cases) -> list[dict[str, Any]]:
    """Retrieve and rank once per question; record what the gates read."""
    semantic = Semantic(index.dense.encode)
    passages = {p.ref: p for p in index.rows}
    signals = []
    for case in cases:
        question = case["question"]
        start = perf_counter()
        semantic.best = math.nan
        ranked, cosines = index.search_scored(question, CONTEXT_K)
        proposal = generate(question, [passages[r] for r in ranked], semantic.rank)
        signals.append(
            {
                "id": case["id"],
                "question": question,
                "ranked": ranked,
                "cosines": cosines,
                "best": None if math.isnan(semantic.best) else semantic.best,
                "proposal": proposal,
                "ms": round(1000 * (perf_counter() - start), 3),
            }
        )
    return signals


def decide(signal, settings, texts, headings) -> dict[str, Any]:
    """Mirror gates.BoundGated on recorded signals (F1 and F2-a only)."""
    require(settings["decline"] == "weak", "The cascade needs a live run")
    question, proposal = signal["question"], signal["proposal"]
    refs, cosines = signal["ranked"][:CONTEXT_K], signal["cosines"][:CONTEXT_K]
    if signal["best"] is None and proposal["action"] == "decline":
        return proposal  # no evidence lines: generate declines before any gate
    if settings["clarify"] == "spread":
        vague = gates.clarify_spread(question, refs, pages=settings["pages"])
    else:
        vague = gates.clarify_margin(question, cosines, headings, tau=settings["tau"])
    if vague:
        return response("clarify", CLARIFY)
    if proposal["action"] == "error":
        return proposal
    weak = gates.weak_evidence(
        question,
        signal["best"],
        texts[refs[0]],
        theta=settings["theta"],
        coverage=settings["coverage"],
    )
    return response("decline", DECLINE) if weak else proposal


def rows_for(signals, settings, texts, headings):
    return [
        {
            "id": s["id"],
            "ranked": s["ranked"],
            **decide(s, settings, texts, headings),
            "ms": s["ms"],
        }
        for s in signals
    ]


def p50(values):
    ordered = sorted(values)
    return ordered[math.ceil(0.5 * len(ordered)) - 1]


def targets(
    dev_rows, dev_cases, short_rows, short_cases, latency=True
) -> dict[str, dict]:
    """Every pre-registered target. With latency=False (offline grid), p50 is
    reported with met=None: collect timings are noisy, so `confirm` applies it."""
    dev = summarize_rows(dev_rows, dev_cases, prefix="D")
    short = summarize_rows(short_rows, short_cases, prefix="S")

    def count(rows, cases, kind, action):
        return sum(
            r["action"] == action and c["kind"] == kind
            for r, c in zip(rows, cases, strict=True)
        )

    values = {
        "short_answered": count(short_rows, short_cases, "single", "answer")
        + count(short_rows, short_cases, "multi", "answer"),
        "unanswerable_answered": dev["answers_on_unanswerable"]
        + short["answers_on_unanswerable"],
        "false_declines": dev["false_declines"] + short["false_declines"],
        "ambiguous_clarified": count(dev_rows, dev_cases, "ambiguous", "clarify"),
        "dev_action": dev["action_ok"],
        "dev_spans": dev["evidence_spans_touched"],
        "p50_ms": p50([r["ms"] for r in dev_rows]),
    }
    result = {}
    for name, (sign, bound) in TARGETS.items():
        value = values[name]
        met = value >= bound if sign == "≥" else value <= bound
        result[name] = {"value": value, "target": f"{sign}{bound}", "met": met}
    if not latency:
        result["p50_ms"]["met"] = None
    # Informational, used only to break ties between points that meet every target.
    result["short_action"] = {"value": short["action_ok"], "target": None, "met": True}
    return result


def settings_grid():
    for pages, theta, coverage in itertools.product(
        GRID["pages"], GRID["theta"], GRID["coverage"]
    ):
        yield (
            "F1-A+F2-a",
            {
                "clarify": "spread",
                "decline": "weak",
                "pages": pages,
                "theta": theta,
                "coverage": coverage,
            },
        )
    for tau, theta, coverage in itertools.product(
        GRID["tau"], GRID["theta"], GRID["coverage"]
    ):
        yield (
            "F1-B+F2-a",
            {
                "clarify": "margin",
                "decline": "weak",
                "tau": tau,
                "theta": theta,
                "coverage": coverage,
            },
        )


def evaluate_grid(dev_signals, dev_cases, short_signals, short_cases, texts, headings):
    points = []
    for candidate, settings in settings_grid():
        measures = targets(
            rows_for(dev_signals, settings, texts, headings),
            dev_cases,
            rows_for(short_signals, settings, texts, headings),
            short_cases,
            latency=False,
        )
        points.append(
            {
                "candidate": candidate,
                "settings": settings,
                "measures": measures,
                "met": all(m["met"] for m in measures.values() if m["met"] is not None),
            }
        )
    return points


def choose(points):
    """Pre-registered: most correct actions, then fewest false declines, then
    fewest unanswerable answered, then first in grid order."""
    eligible = [(i, p) for i, p in enumerate(points) if p["met"]]
    if not eligible:
        return None

    def key(item):
        i, p = item
        m = p["measures"]
        return (
            -(m["dev_action"]["value"] + m["short_action"]["value"]),
            m["false_declines"]["value"],
            m["unanswerable_answered"]["value"],
            i,
        )

    return min(eligible, key=key)[1]


def label_sets():
    short_all = shortdev.load()
    shortdev.require_verified(short_all)
    short = [c for c in short_all if c["id"].startswith("S")]
    return load_dev(), short


def digests():
    return {
        "dev_sha256": hashlib.sha256(DEV.read_bytes()).hexdigest(),
        "short_sha256": hashlib.sha256(shortdev.PATH.read_bytes()).hexdigest(),
        "commit": SOURCE["commit"],
        "grid_sha256": grid_sha256(),
    }


def write(path: Path, data):
    with path.open("x") as f:  # never overwrite a saved report
        json.dump(data, f, indent=2, ensure_ascii=False)
        f.write("\n")


def main():
    from .retrieval import build, corpus

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["collect", "grid", "confirm"])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--signals", type=Path)
    parser.add_argument("--settings", help="JSON settings for confirm")
    args = parser.parse_args()
    require(not args.output.exists(), f"Report exists at {args.output}")
    check_registered()
    dev_cases, short_cases = label_sets()
    if args.command == "collect":
        index = build("clause-fusion", "context")
        data = {
            **digests(),
            "grid": GRID,
            "dev": collect(index, dev_cases),
            "short": collect(index, short_cases),
        }
        write(args.output, data)
        return
    if args.command == "grid":
        require(args.signals is not None, "Pass --signals")
        assert args.signals is not None
        signals = json.loads(args.signals.read_text())
        require(all(signals[k] == v for k, v in digests().items()), "Labels changed")
        require(signals["grid"] == json.loads(json.dumps(GRID)), "Grid changed")
        rows = corpus(layout="context")
        texts = {p.ref: p.text for p in rows}
        headings = gates.heading_terms(rows)
        points = evaluate_grid(
            signals["dev"], dev_cases, signals["short"], short_cases, texts, headings
        )
        chosen = {
            name: choose([p for p in points if p["candidate"] == name])
            for name in ("F1-A+F2-a", "F1-B+F2-a")
        }
        write(args.output, {**digests(), "chosen": chosen, "points": points})
        for name, point in chosen.items():
            print(
                name, "none meets every target" if point is None else point["settings"]
            )
        return
    require(args.settings is not None, "Pass --settings")
    assert args.settings is not None
    settings = json.loads(args.settings)
    model = gates.Gated(**settings)

    def factory():
        return build("clause-fusion", "context")

    dev_rows = run_dev(factory, model, cases=dev_cases)
    short_rows = run_dev(factory, model, cases=short_cases)
    result = targets(dev_rows, dev_cases, short_rows, short_cases)
    write(
        args.output,
        {
            **digests(),
            "settings": settings,
            "targets": result,
            "dev": dev_rows,
            "short": short_rows,
        },
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
