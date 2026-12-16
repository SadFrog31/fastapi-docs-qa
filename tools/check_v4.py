"""v4 short-question set: templates, checks and readiness for owner-written labels.

    python tools/check_v4.py template          # data/short-v4.jsonl, 40 empty slots
    python tools/check_v4.py check             # counts, lengths, duplicates, status
    python tools/check_v4.py ready             # fails unless complete and verified
    python tools/check_v4.py template-confirm  # OWNER ONLY: .private/, 20 empty slots
    python tools/check_v4.py check-confirm     # OWNER ONLY: prints IDs and counts only

Every question and label is written and verified by the owner. Agents may run
`template`, `check` and `ready` only; the confirmation split in .private/ is
never read by an agent before the final run of a chosen candidate. Reports name
IDs, never question text. This is evaluation tooling, not answering code, and it
reuses the frozen validator unchanged.
"""

import json
import re
import statistics
import sys
from pathlib import Path

from fastapi_docs_qa.evaluation import DATA, load_dev, require, validate

PATH = DATA / "short-v4.jsonl"
SHORT_DEV = DATA / "short-dev.jsonl"
CONFIRM = DATA.parent / ".private" / "short-v4-confirm.jsonl"
COUNTS = {"ambiguous": 15, "single": 15, "unanswerable": 10}
CONFIRM_COUNTS = {"ambiguous": 7, "single": 8, "unanswerable": 5}
MIN_WORDS, MAX_WORDS = 3, 8
EMPTY = {"status": "draft", "kind": "", "question": "", "rubric": [], "evidence": []}


def words(question: str) -> int:
    return len(question.split())


def key(question: str) -> str:
    return " ".join(re.findall(r"\w+", question.casefold()))


def is_empty(row) -> bool:
    return {k: v for k, v in row.items() if k != "id"} == EMPTY


def template(path: Path, prefix: str, n: int):
    path.parent.mkdir(mode=0o700, exist_ok=True)
    with path.open("x", encoding="utf-8") as f:  # never overwrite labels
        for i in range(1, n + 1):
            f.write(json.dumps({"id": f"{prefix}{i:03}", **EMPTY}) + "\n")


def load(path: Path, prefix: str) -> list[dict]:
    require(path.exists(), f"{path.name} not found. Run the template command first.")
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    for row in rows:
        require(
            isinstance(row, dict)
            and re.fullmatch(prefix + r"[0-9]{3}", str(row.get("id"))) is not None,
            f"Expected {prefix}-prefixed IDs",
        )
        if not is_empty(row):
            validate(row, prefix=prefix)
    return rows


def known_questions() -> set[str]:
    known = {key(c["question"]) for c in load_dev()}
    if SHORT_DEV.exists():
        known |= {
            key(json.loads(line)["question"])
            for line in SHORT_DEV.read_text().splitlines()
        }
    return known


def report(rows: list[dict], counts: dict[str, int], known: set[str]) -> dict:
    filled = [r for r in rows if not is_empty(r)]
    problems = []
    if len(rows) != sum(counts.values()):
        problems.append(f"expected {sum(counts.values())} slots, found {len(rows)}")
    by_kind = {kind: [r for r in filled if r["kind"] == kind] for kind in counts}
    for row in filled:
        if row["kind"] not in counts:
            problems.append(f"{row['id']}: kind {row['kind']} is not used in this set")
    for kind, target in counts.items():
        if len(by_kind[kind]) > target:
            problems.append(f"too many {kind}: {len(by_kind[kind])} > {target}")
    for row in filled:
        n = words(row["question"])
        if not MIN_WORDS <= n <= MAX_WORDS:
            problems.append(f"{row['id']}: {n} words, expected {MIN_WORDS}-{MAX_WORDS}")
    seen: dict[str, str] = {}
    for row in filled:
        k = key(row["question"])
        if k in known:
            problems.append(f"{row['id']}: repeats a dev or short-dev question")
        if k in seen:
            problems.append(f"{row['id']}: duplicates {seen[k]}")
        seen.setdefault(k, row["id"])
    medians = {
        kind: statistics.median(words(r["question"]) for r in group)
        for kind, group in by_kind.items()
        if group
    }
    if len(medians) > 1 and max(medians.values()) - min(medians.values()) > 1:
        problems.append(f"median word counts differ by more than 1: {medians}")
    found = {kind: len(group) for kind, group in by_kind.items()}
    verified = sum(r["status"] == "verified" for r in filled)
    return {
        "slots": len(rows),
        "filled": len(filled),
        "empty": len(rows) - len(filled),
        "counts": found,
        "verified": verified,
        "medians": medians,
        "problems": problems,
        "ready": not problems
        and found == counts
        and len(filled) == len(rows)
        and verified == len(filled),
    }


def main(argv=None):
    commands = ("template", "check", "ready", "template-confirm", "check-confirm")
    argv = sys.argv[1:] if argv is None else argv
    require(len(argv) == 1 and argv[0] in commands, f"Usage: {' | '.join(commands)}")
    command = argv[0]
    if command == "template":
        template(PATH, "V", sum(COUNTS.values()))
        return
    if command == "template-confirm":
        template(CONFIRM, "C", sum(CONFIRM_COUNTS.values()))
        return
    if command == "check-confirm":
        known = known_questions()
        if PATH.exists():
            known |= {key(r["question"]) for r in load(PATH, "V") if not is_empty(r)}
        result = report(load(CONFIRM, "C"), CONFIRM_COUNTS, known)
    else:
        result = report(load(PATH, "V"), COUNTS, known_questions())
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if command == "ready":
        require(result["ready"], "The v4 set is not complete and owner-verified")


if __name__ == "__main__":
    main()
