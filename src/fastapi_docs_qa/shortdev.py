"""Short-question development set (v3). Owner-verified labels only are scored.

S-prefixed rows are new short or keyword-style questions. D-prefixed rows are
controls copied unchanged from data/dev.jsonl. This module reuses the frozen
validator and never writes to dev.jsonl.
"""

import argparse
import json
import sys
from collections import Counter

from .evaluation import DATA, link, load_dev, require, validate

PATH = DATA / "short-dev.jsonl"


def load(path=PATH):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    require(bool(rows), "Empty short-dev set")
    dev = {c["id"]: c for c in load_dev()}
    dev_questions = {" ".join(c["question"].casefold().split()) for c in dev.values()}
    seen, questions = set(), set()
    for case in rows:
        is_control = isinstance(case, dict) and str(case.get("id", "")).startswith("D")
        if is_control:
            require(dev.get(case["id"]) == case, "Control differs from dev.jsonl")
        else:
            validate(case, prefix="S")
        key = " ".join(case["question"].casefold().split())
        require(
            is_control or key not in dev_questions, "Repeats a development question"
        )
        require(
            case["id"] not in seen and key not in questions, "Duplicate question or ID"
        )
        seen.add(case["id"])
        questions.add(key)
    return rows


def require_verified(cases):
    require(
        all(c["status"] == "verified" for c in cases),
        "All labels must be verified by the owner",
    )


def save(cases, path):
    temp = path.with_suffix(".tmp")
    with temp.open("x", encoding="utf-8") as file:
        for row in cases:
            file.write(
                json.dumps(row, separators=(",", ":"), ensure_ascii=False) + "\n"
            )
    temp.replace(path)


def interactive():
    return sys.stdin.isatty()


def review(cases, path=PATH):
    """Walk draft rows. Only the owner's typed `verify` changes a status.

    Refuses piped input, so a script cannot verify labels on the owner's behalf.
    This is a guardrail, not a security boundary.
    """
    require(interactive(), "Review needs an interactive terminal")
    for case in cases:
        if case["status"] == "verified":
            continue
        print("\n", case["id"], case["kind"], case["question"])
        for rule in case["rubric"]:
            print(" •", rule)
        for ref in case["evidence"]:
            print(link(ref))
        if not case["evidence"]:
            print("Check the full corpus for any answer.")
        while True:
            choice = input("verify / skip / quit > ").strip()
            if choice == "quit":
                return
            if choice == "skip":
                break
            if choice == "verify":
                require(load(path) == cases, "File changed. Restart review.")
                case["status"] = "verified"
                save(cases, path)
                break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["check", "review"])
    args = parser.parse_args()
    cases = load()
    print(
        "Short-dev",
        len(cases),
        dict(Counter(c["kind"] for c in cases)),
        dict(Counter(c["status"] for c in cases)),
    )
    if args.command == "review":
        review(cases)


if __name__ == "__main__":
    main()
