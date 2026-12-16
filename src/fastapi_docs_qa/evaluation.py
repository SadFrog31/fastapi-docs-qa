"""Development evaluation only. Never read or score the private test set."""

import argparse
import json
import os
import re
from collections import Counter
from pathlib import Path

# Data, the page cache, reports and the private split live in the project
# checkout, not in the installed package. QA_ROOT points at it (default: cwd).
ROOT = Path(os.environ.get("QA_ROOT") or Path.cwd()).resolve()
DATA = ROOT / "data"
DEV = DATA / "dev.jsonl"
try:
    SOURCE = json.loads((DATA / "sources.json").read_text())
except FileNotFoundError:
    raise SystemExit(
        f"Missing {DATA / 'sources.json'}. Run from the project checkout or set QA_ROOT."
    ) from None
TEST_SLOTS = 100
KINDS = {"single": 1, "multi": 2, "unanswerable": 0, "ambiguous": 0}
ACTIONS = {
    "single": "answer",
    "multi": "answer",
    "unanswerable": "decline",
    "ambiguous": "clarify",
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def span(value):
    """Inclusive, one-based Markdown line numbers at the pinned revision."""
    match = (
        re.fullmatch(r"([a-z/-]+):([1-9]\d*)-([1-9]\d*)", value)
        if isinstance(value, str)
        else None
    )
    require(match is not None, "Expected page:start-end")
    assert match is not None  # narrowed by require() above
    page, first, last = match.groups()
    require(page in SOURCE["pages"], "Page outside corpus")
    require(
        int(first) <= int(last) <= SOURCE["pages"][page]["lines"], "Invalid line range"
    )
    return page, int(first), int(last)


def link(value):
    page, first, last = span(value)
    return f"https://github.com/fastapi/fastapi/blob/{SOURCE['commit']}/docs/en/docs/tutorial/{page}.md?plain=1#L{first}-L{last}"


def nonempty(value):
    return isinstance(value, str) and bool(value.strip())


def validate(case, prefix="D"):
    require(
        isinstance(case, dict)
        and set(case) == {"id", "status", "kind", "question", "rubric", "evidence"},
        "Invalid fields",
    )
    require(
        isinstance(case["id"], str)
        and re.fullmatch(prefix + r"[0-9]{3}", case["id"]) is not None,
        "Development IDs only" if prefix == "D" else f"Expected {prefix}-prefixed IDs",
    )
    require(case["status"] in ("draft", "verified"), "Invalid status")
    require(nonempty(case["question"]), "Empty question")
    kind = case["kind"]
    require(nonempty(kind) and kind in KINDS, "Invalid question kind")
    evidence = case["evidence"]
    require(
        isinstance(evidence, list) and len(evidence) == KINDS[kind],
        "Wrong evidence count",
    )
    ranges = [span(s) for s in evidence]
    if kind == "multi":
        (a, b, c), (d, e, f) = ranges
        require(a != d or c < e or f < b, "Multi-passage evidence must be disjoint")
    rubric = case["rubric"]
    require(
        isinstance(rubric, list)
        and len(rubric) == max(1, len(evidence))
        and all(map(nonempty, rubric)),
        "Missing rubric",
    )


def load_dev():
    cases = [json.loads(line) for line in DEV.read_text().splitlines()]
    require(bool(cases), "Empty development set")
    seen = set()
    questions = set()
    for case in cases:
        validate(case)
        key = " ".join(case["question"].casefold().split())
        require(
            case["id"] not in seen and key not in questions, "Duplicate question or ID"
        )
        seen.add(case["id"])
        questions.add(key)
    return cases


def contains(outer, inner):
    a, b, c = span(outer)
    d, e, f = span(inner)
    return a == d and b <= e and f <= c


def recall_at_k(required, ranked, k):
    require(type(k) is int and k > 0, "k must be positive")
    require(isinstance(ranked, list), "Missing ranked passages")
    for item in ranked:
        span(item)
    if not required:
        return None
    return sum(
        any(contains(row, gold) for row in ranked[:k]) for gold in required
    ) / len(required)


def complete_at_k(required, ranked, k):
    """Whether the first k passages cover every required span.

    One passage can cover several spans; partial overlaps do not count.
    Return None for a question without required evidence.
    """
    recall = recall_at_k(required, ranked, k)
    return None if recall is None else recall == 1


def score(
    case, *, ranked, action, text, citations, correct=None, supported=None, k=5,
    prefix="D",
):  # fmt: skip
    """Human judgments concern the whole answer and all of its claims."""
    validate(case, prefix=prefix)
    require(case["status"] == "verified", "Unreviewed label")
    require(action in ("answer", "decline", "clarify", "error"), "Unknown action")
    require(isinstance(citations, list) and isinstance(text, str), "Malformed output")
    require(nonempty(text) or action == "error", "Missing response")
    require(
        all(v is None or type(v) is bool for v in (correct, supported)),
        "Expected human boolean or null",
    )
    recall = recall_at_k(case["evidence"], ranked, k)
    expected = ACTIONS[case["kind"]]
    result = {
        "recall": recall,
        "action_ok": action == expected,
        "error": action == "error",
        "correct": None,
        "citation_valid": None,
        "supported": None,
        "success": False,
    }
    if action == "answer":
        require(
            type(correct) is bool and type(supported) is bool,
            "Review answer and support separately",
        )
        valid = bool(citations)
        for ref in citations:
            try:
                span(ref)
                valid = valid and any(contains(r, ref) for r in ranked[:k])
            except ValueError:
                valid = False
        result.update(
            correct=correct,
            citation_valid=valid,
            supported=supported,
            success=action == expected and correct and valid and supported,
        )
    else:
        require(not citations and supported is None, "Only answers may cite evidence")
        if action == "clarify":
            require(
                type(correct) is bool, "Review whether clarification resolves ambiguity"
            )
            result.update(correct=correct, success=action == expected and correct)
        else:
            require(correct is None, "No answer to grade")
            result["success"] = action == "decline" and action == expected
    return result


def review(cases):
    import webbrowser

    for case in cases:
        if case["status"] == "verified":
            continue
        print("\n", case["id"], case["kind"], case["question"])
        for rule in case["rubric"]:
            print(" •", rule)
        urls = [link(ref) for ref in case["evidence"]]
        for url in urls:
            print(url)
        if not urls:
            print("Check the full selected corpus and alternative interpretations.")
        while True:
            choice = input("open sources / verify / skip / quit > ").strip()
            if choice == "open sources":
                for url in urls:
                    webbrowser.open_new_tab(url)
            elif choice == "quit":
                return
            elif choice == "skip":
                break
            elif choice == "verify":
                current = load_dev()
                require(current == cases, "File changed. Restart review.")
                case["status"] = "verified"
                temp = DEV.with_suffix(".tmp")
                with temp.open("x", encoding="utf-8") as file:
                    for row in cases:
                        file.write(
                            json.dumps(row, separators=(",", ":"), ensure_ascii=False)
                            + "\n"
                        )
                temp.replace(DEV)
                break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command", choices=["check", "review", "ready", "test-template"]
    )
    args = parser.parse_args()
    cases = load_dev()
    print(
        "Development",
        len(cases),
        dict(Counter(c["kind"] for c in cases)),
        dict(Counter(c["status"] for c in cases)),
    )
    print("Pinned pages", len(SOURCE["pages"]))
    print("FastAPI", SOURCE["version"], SOURCE["commit"])
    if args.command == "review":
        review(cases)
    if args.command == "ready" and any(c["status"] != "verified" for c in cases):
        parser.error("DRAFT labels remain. Development scoring disabled.")
    if args.command == "test-template":
        path = DATA.parent / ".private" / "test.jsonl"
        path.parent.mkdir(mode=0o700, exist_ok=True)
        with path.open("x") as file:
            for n in range(1, TEST_SLOTS + 1):
                print(
                    json.dumps(
                        {
                            "id": f"T{n:03}",
                            "status": "draft",
                            "kind": "",
                            "question": "",
                            "rubric": [],
                            "evidence": [],
                        }
                    ),
                    file=file,
                )
        print("Created empty slots", TEST_SLOTS, path)


if __name__ == "__main__":
    main()
