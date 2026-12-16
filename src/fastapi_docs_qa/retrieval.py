"""Reproducible, local retrieval baselines over pinned FastAPI tutorial pages."""

import argparse
import hashlib
import json
import math
import os
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, median
from time import perf_counter
from urllib.request import urlopen

from .evaluation import (
    DATA,
    SOURCE,
    complete_at_k,
    contains,
    link,
    load_dev,
    recall_at_k,
    require,
)
from .hybrid import (
    ALIASES,
    CLAUSE_FUSION,
    DEPTH,
    LEXICAL_WEIGHT,
    MAX_CLAUSES,
    Hybrid,
    canonical,
)

CACHE = DATA.parent / ".cache" / "tutorial"
LIMIT = 1200
TAIL_LIMIT = 400
STOP = frozenset(
    re.findall(
        r"\w+",
        "a an and are as at be can do does for from how i in is it my of on or that the this to what when where which who why with",
    )
)


@dataclass(frozen=True)
class Passage:
    ref: str
    heading: str
    text: str
    source_lines: tuple[tuple[int, str], ...] = ()


def _windows(page, heading, lines, marker=None, previous=()):
    while lines:
        end = 0
        size = 0
        for _, line in lines:
            if size + len(line) > LIMIT:
                break
            size += len(line) + 1
            end += 1
        require(end > 0, "Single line exceeds chunk limit")
        start = lines[0][0]
        body = lines[:end]
        if marker:
            start, title = marker
            # The heading is already indexed. Repeat it in the body only
            # when needed to separate a sibling's tail from this section.
            budget = min(TAIL_LIMIT, LIMIT - size - len(title) - 1)
            tail = []
            for number, line in reversed(previous):
                cost = len(line) + bool(tail)
                if cost > budget:
                    break
                tail.append((number, line))
                budget -= cost
                start = number
            if tail:
                body = [*reversed(tail), marker, *body]
            marker = None
        yield Passage(
            f"{page}:{start}-{lines[end - 1][0]}",
            heading,
            "\n".join(line for _, line in body),
            tuple(body),
        )
        if end == len(lines):
            break
        # Overlap one line when it fits alongside the next one.
        overlap = end > 1 and len(lines[end - 1][1]) + len(lines[end][1]) + 1 <= LIMIT
        lines = lines[end - int(overlap) :]


def chunks(page, text, layout="original"):
    require(layout in ("original", "context"), "Unknown layout")
    marker = None
    previous = ()
    headings = {}
    lines = []
    fence = None
    for i, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line:
            continue
        if fence:
            line = re.sub(r"</?(?:font|span|u|strong)\b[^>]*>", "", line)
            if line.startswith(fence):
                fence = None
        elif line.startswith(("```", "~~~")):
            fence = line[:3]
        elif match := re.match(r"^(#{1,6})\s+(.+)", line):
            yield from _windows(
                page, " / ".join(headings.values()), lines, marker, previous
            )
            depth = len(match[1])
            if layout == "context":
                previous = lines if depth == max(headings, default=0) else ()
                marker = (i, line)
            lines = []
            headings = {d: h for d, h in headings.items() if d < depth}
            headings[depth] = match[2]
            continue
        elif line.startswith(("{*", "///", "<img ")):
            continue
        else:
            line = re.sub(r"<[^>]+>", "", line)
            line = re.sub(r"\[([^\]]+)\]\([^)]*\)(?:\{[^}]*\})?", r"\1", line).strip()
        if line:
            lines.append((i, line))
    yield from _windows(page, " / ".join(headings.values()), lines, marker, previous)


def check_blob(page, raw):
    digest = hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()
    require(digest == SOURCE["pages"][page]["blob"], f"Wrong digest for {page}")


def fetch():
    for page in SOURCE["pages"]:
        file = CACHE / (page + ".md")
        if file.exists():
            check_blob(page, file.read_bytes())
            continue
        url = f"https://raw.githubusercontent.com/fastapi/fastapi/{SOURCE['commit']}/docs/en/docs/tutorial/{page}.md"
        with urlopen(url, timeout=20) as response:
            raw = response.read(1_000_000)
        check_blob(page, raw)
        file.parent.mkdir(parents=True, exist_ok=True)
        with file.open("xb") as out:
            out.write(raw)


def corpus(folder=CACHE, layout="original"):
    passages = []
    for page in SOURCE["pages"]:
        data = (folder / (page + ".md")).read_bytes()
        check_blob(page, data)
        passages.extend(chunks(page, data.decode(), layout))
    return passages


class BM25:
    def __init__(self, rows):
        self.rows = rows
        self.db = sqlite3.connect(":memory:")
        self.db.execute(
            "CREATE VIRTUAL TABLE docs USING fts5(heading, body, tokenize='porter unicode61')"
        )
        self.db.executemany(
            "INSERT INTO docs VALUES (?,?)", ((p.heading, p.text) for p in rows)
        )

    def search(self, question, k):
        require(type(k) is int and k > 0, "Invalid cutoff")
        words = dict.fromkeys(
            w for w in re.findall(r"[^\W_]+", question.casefold()) if w not in STOP
        )
        if not words:
            return []
        query = " OR ".join(f'"{w}"' for w in words)
        result = self.db.execute(
            "SELECT rowid FROM docs WHERE docs MATCH ? ORDER BY bm25(docs), rowid LIMIT ?",
            (query, k),
        )
        return [self.rows[i - 1].ref for (i,) in result]


def normalized(vectors, count, dim=None):
    require(len(vectors) == count, "Missing embeddings")
    for v in vectors:
        require(v and (dim is None or len(v) == dim), "Embedding dimension mismatch")
        require(
            all(type(x) in (float, int) and math.isfinite(x) for x in v),
            "Invalid embedding",
        )
        norm = math.hypot(*v)
        require(0 < norm < math.inf, "Invalid embedding norm")
        dim = len(v)
        yield tuple(x / norm for x in v)


class Dense:
    def __init__(self, rows: list[Passage], encode):
        require(bool(rows), "Empty corpus")
        self.rows = rows
        self.encode = encode
        # Group similar lengths to reduce CPU time spent on padding.
        ordered = sorted(rows, key=lambda row: len(row.text))
        vectors = {}
        dim = None
        for start in range(0, len(rows), 8):
            batch = ordered[start : start + 8]
            outputs = encode(
                [f"search_document: {row.heading}\n{row.text}" for row in batch]
            )
            for row, vec in zip(
                batch, normalized(outputs, len(batch), dim), strict=True
            ):
                vectors[row.ref] = vec
                dim = len(vec)
        self.vectors = [vectors[r.ref] for r in rows]
        self.by_ref = vectors
        # Query vectors of the last search_many (single-worker use only).
        self.last_queries = {}

    def search(self, question, k):
        require(type(k) is int and k > 0, "Invalid cutoff")
        return self.search_many([question], k)[0]

    def search_many(self, questions, k):
        require(type(k) is int and k > 0, "Invalid cutoff")
        vectors = self.query_vectors(questions)
        self.last_queries = dict(zip(questions, vectors, strict=True))
        return [self._rank(q, k) for q in vectors]

    def query_vector(self, question):
        """The normalized query vector, reused from the last search_many."""
        cached = self.last_queries.get(question)
        return cached if cached is not None else self.query_vectors([question])[0]

    def query_vectors(self, questions):
        vectors = self.encode(["search_query: " + q for q in questions])
        return list(normalized(vectors, len(questions), len(self.vectors[0])))

    def cosines(self, query, refs):
        """Cosine of a normalized query vector with each passage, by ref."""
        return [math.sumprod(self.by_ref[ref], query) for ref in refs]

    def _rank(self, q, k):
        scores = [math.sumprod(v, q) for v in self.vectors]
        return [
            self.rows[i].ref
            for i in sorted(range(len(scores)), key=scores.__getitem__, reverse=True)[
                :k
            ]
        ]


def search_results(index, question, k):
    require(0 < len(question.strip()) <= 512, "Provide a question of 1–512 characters")
    passages = {p.ref: p for p in index.rows}
    return [
        {
            "ref": ref,
            "url": link(ref),
            "heading": passages[ref].heading,
            "text": passages[ref].text,
        }
        for ref in index.search(question, k)
    ]


def probes(index, questions, k):
    rows = []
    for question in questions:
        start = perf_counter()
        ranked = index.search(question, k)
        rows.append(
            {
                "question": question,
                "ranked": ranked,
                "ms": round(1000 * (perf_counter() - start), 3),
            }
        )
    return {"mode": "ungraded", "k": k, "rows": rows}


def summarize_probes(report, questions):
    require(report["mode"] == "ungraded", "Expected diagnostic probes")
    require([r["question"] for r in report["rows"]] == questions, "Probe set changed")
    return {
        "engine": report["engine"],
        "layout": report.get("layout", "original"),
        "queries": len(questions),
        "passages": report["passages"],
        "build_s": report["build_s"],
        "median_query_ms": median(r["ms"] for r in report["rows"]),
    }


def evaluate(build, k):
    cases = load_dev()
    require(
        all(c["status"] == "verified" for c in cases),
        "Review all draft labels before scoring",
    )
    start = perf_counter()
    index = build()
    build_s = perf_counter() - start
    rows = []
    for c in cases:
        start = perf_counter()
        ranked = index.search(c["question"], k)
        ms = 1000 * (perf_counter() - start)
        gold = c["evidence"]
        recall = recall_at_k(gold, ranked, k)
        complete = complete_at_k(gold, ranked, k)
        rr = None
        if c["kind"] == "single":
            rr = next(
                (1 / i for i, r in enumerate(ranked, 1) if contains(r, gold[0])), 0
            )
        rows.append(
            {
                "id": c["id"],
                "kind": c["kind"],
                "ranked": ranked,
                "recall": recall,
                "complete": complete,
                "rr": rr,
                "ms": round(ms, 3),
            }
        )

    def average(key, kind=None):
        values = [
            r[key]
            for r in rows
            if r[key] is not None and (not kind or r["kind"] == kind)
        ]
        return mean(values) if values else None

    return {
        "commit": SOURCE["commit"],
        "k": k,
        "build_s": round(build_s, 3),
        "mean_recall": average("recall"),
        "multi_complete": average("complete", "multi"),
        "single_mrr": average("rr"),
        "unanswerable_with_hits": sum(
            bool(r["ranked"]) for r in rows if r["kind"] == "unanswerable"
        ),
        "mean_query_ms": average("ms"),
        "rows": rows,
    }


def build(engine, layout="original"):
    engine = canonical(engine)
    rows = corpus(layout=layout)
    if engine == "bm25":
        return BM25(rows)
    from .nomic import load_encoder

    require(bool(os.getenv("NOMIC_GGUF")), "Set NOMIC_GGUF to the pinned model file")
    dense = Dense(rows, load_encoder(Path(os.environ["NOMIC_GGUF"])))
    if engine == "nomic":
        return dense
    require(engine in ("hybrid", CLAUSE_FUSION), "Unknown engine")
    return Hybrid(BM25(rows), dense, use_clauses=engine == CLAUSE_FUSION)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=["fetch", "inspect", "search", "probe", "summary", "evaluate"],
    )
    parser.add_argument(
        "--engine",
        choices=["bm25", "nomic", "hybrid", CLAUSE_FUSION, *ALIASES],
        default="bm25",
    )
    parser.add_argument("--layout", choices=["original", "context"], default="original")
    parser.add_argument("-k", type=int, default=5)
    parser.add_argument("question", nargs="?")
    args = parser.parse_intermixed_args()
    args.engine = canonical(args.engine)
    try:
        require(1 <= args.k <= 100, "Choose k between 1 and 100")
        if args.command == "fetch":
            fetch()
        if args.command in ("fetch", "inspect"):
            report = {
                "commit": SOURCE["commit"],
                "pages": len(SOURCE["pages"]),
                "passages": len(corpus(layout=args.layout)),
            }
        elif args.command == "summary":
            questions = (DATA / "probes.txt").read_text().splitlines()
            suffix = "" if args.layout == "original" else "-context"
            report = [
                summarize_probes(
                    json.loads(
                        (
                            DATA.parent / "results" / (engine + suffix + ".json")
                        ).read_text()
                    ),
                    questions,
                )
                for engine in ("bm25", "nomic")
            ]
        elif args.command == "probe":
            start = perf_counter()
            index = build(args.engine, args.layout)
            report = {
                "engine": args.engine,
                "build_s": round(perf_counter() - start, 3),
                "commit": SOURCE["commit"],
                "passages": len(index.rows),
                **probes(index, (DATA / "probes.txt").read_text().splitlines(), args.k),
            }
        elif args.command == "search":
            require(bool(args.question and args.question.strip()), "Missing question")
            report = search_results(
                build(args.engine, args.layout), args.question, args.k
            )
        else:
            report = {
                "engine": args.engine,
                **evaluate(lambda: build(args.engine, args.layout), args.k),
            }
        if isinstance(report, dict):
            report.update(
                layout=args.layout,
                max_chars=LIMIT,
                sibling_chars=TAIL_LIMIT if args.layout == "context" else 0,
            )
            if report.get("engine") in ("hybrid", CLAUSE_FUSION):
                report.update(
                    candidate_depth=max(DEPTH, args.k),
                    lexical_weight=LEXICAL_WEIGHT,
                    rrf_constant=1,
                    max_clauses=MAX_CLAUSES if args.engine == CLAUSE_FUSION else 0,
                )
        print(json.dumps(report, indent=2, ensure_ascii=False))
    except (ValueError, OSError, ImportError, sqlite3.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
