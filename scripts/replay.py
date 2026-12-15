"""Rerun development evaluations and compare them with the saved reports.

Timing fields (`*_ms`, `*_s`) are ignored; every other value in the saved
report must match, row by row. Saved reports are only read, never written.

    python scripts/replay.py            # BM25 reports (no model needed; used by CI)
    python scripts/replay.py --dense    # also dense, hybrid, clause-fusion and answers

`--dense` needs the `dense` extra and NOMIC_GGUF. Historical reports from
earlier code (dev-rerank-extract/guided/semantic.json, probe summaries) are
archived evidence and are not replayed.
"""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

RESULTS = Path("results")
RETRIEVAL = [
    ("dev-bm25.json", "bm25", "original", False),
    ("dev-bm25-context.json", "bm25", "context", False),
    ("dev-nomic.json", "nomic", "original", True),
    ("dev-nomic-context.json", "nomic", "context", True),
    ("dev-hybrid-context.json", "hybrid", "context", True),
    ("dev-rerank-context.json", "clause-fusion", "context", True),
]
ANSWERS = [
    ("dev-rerank-guided-baseline.json", "guided"),
    ("dev-rerank-semantic-baseline.json", "semantic"),
]
ALIASES = {"rerank": "clause-fusion"}


def timing(key):
    return key.endswith(("_ms", "_s")) or key == "ms"


def differences(saved, fresh, path="$"):
    """Differences in values the saved report contains, ignoring timing."""
    if isinstance(saved, dict) and isinstance(fresh, dict):
        out = []
        for key, value in saved.items():
            if timing(key):
                continue
            if key not in fresh:
                out.append(f"{path}.{key}: missing from the fresh run")
                continue
            if key == "engine":
                value = ALIASES.get(value, value)
            out += differences(value, fresh[key], f"{path}.{key}")
        return out
    if isinstance(saved, list) and isinstance(fresh, list):
        if len(saved) != len(fresh):
            return [f"{path}: {len(saved)} saved items, {len(fresh)} fresh"]
        return [
            d
            for i, (a, b) in enumerate(zip(saved, fresh, strict=True))
            for d in differences(a, b, f"{path}[{i}]")
        ]
    return [] if saved == fresh else [f"{path}: saved {saved!r}, fresh {fresh!r}"]


def qa(*args):
    result = subprocess.run(
        [sys.executable, "-m", "fastapi_docs_qa", *args],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode:
        raise SystemExit(f"qa {' '.join(args)} failed:\n{result.stderr[-2000:]}")
    return result.stdout


def check(name, fresh):
    saved = json.loads((RESULTS / name).read_text())
    found = differences(saved, fresh)
    print(("SAME " if not found else "DIFF ") + name)
    for line in found[:10]:
        print("    " + line)
    return not found


def main():
    parser = argparse.ArgumentParser(description="Replay saved development reports.")
    parser.add_argument("--dense", action="store_true", help="include dense reports")
    args = parser.parse_args()
    ok = True
    for name, engine, layout, dense in RETRIEVAL:
        if dense and not args.dense:
            continue
        out = qa("retrieval", "evaluate", "--engine", engine, "--layout", layout)
        ok &= check(name, json.loads(out))
    if args.dense:
        with tempfile.TemporaryDirectory() as work:
            for name, model in ANSWERS:
                path = Path(work) / name
                qa("answer", "evaluate", "--model", model, "--output", str(path))
                ok &= check(name, json.loads(path.read_text()))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
