"""Check a running service end to end: routes, contracts, errors, metrics and logs.

    python scripts/live_check.py --base http://127.0.0.1:8000 --engine bm25
    docker compose logs qa > /tmp/qa.log
    python scripts/live_check.py --base ... --engine bm25 --logs /tmp/qa.log

Uses only the standard library. Never stores a rating: the feedback check sends an
unknown response ID and expects 404.
"""

import argparse
import json
import re
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

QUESTION = "What happens when I raise HTTPException inside a helper?"
GITHUB = "https://github.com/fastapi/fastapi/blob/"


@dataclass
class Result:
    name: str
    ok: bool
    detail: str = ""


def http_send(base):
    def send(method, path, body=None, content_type="application/json"):
        request = urllib.request.Request(
            base.rstrip("/") + path, data=body, method=method
        )
        if body is not None:
            request.add_header("Content-Type", content_type)
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                return response.status, dict(response.headers), response.read()
        except urllib.error.HTTPError as error:
            return error.code, dict(error.headers), error.read()

    return send


def lower(headers):
    return {k.lower(): v for k, v in headers.items()}


def as_json(body):
    try:
        return json.loads(body)
    except (ValueError, TypeError):
        return None


def run(send, engine, question=QUESTION):
    results = []
    state = {}

    def check(name, fn):
        try:
            ok, detail = fn()
        # A failure in one check must not hide the others. OSError covers urllib.
        except (KeyError, TypeError, ValueError, AttributeError, OSError) as exc:
            ok, detail = False, f"{type(exc).__name__}: {exc}"
        results.append(Result(name, bool(ok), detail))

    def post(path, payload):
        return send("POST", path, json.dumps(payload).encode())

    def error(status, code, *request):
        def fn():
            got, _, body = send(*request)
            data = as_json(body) or {}
            actual = data.get("error", {}).get("code")
            return got == status and (code is None or actual == code), f"{got} {actual}"

        return fn

    def health():
        status, _, body = send("GET", "/health")
        return status == 200 and as_json(body) == {"status": "ok"}, str(status)

    def ready():
        status, _, body = send("GET", "/ready")
        data = as_json(body) or {}
        return status == 200 and data.get("engine") == engine, json.dumps(data)

    def answers_200():
        _, _, body = send("GET", "/metrics")
        data = as_json(body) or {}
        return data["routes"]["/v1/answers"]["statuses"].get("200", 0)

    def search():
        status, _, body = post("/v1/search", {"question": question, "k": 2})
        data = as_json(body) or {}
        hits = data.get("hits", [])
        ok = (
            status == 200
            and data.get("engine") == engine
            and 1 <= len(hits) <= 2
            and all(h["url"].startswith(GITHUB) for h in hits)
        )
        return ok, f"{status} engine={data.get('engine')} hits={len(hits)}"

    def answer():
        state["before"] = answers_200()
        status, headers, body = post("/v1/answers", {"question": question})
        data = as_json(body) or {}
        state["request_id"] = lower(headers).get("x-request-id", "")
        citations, links = data.get("citations", []), data.get("links", [])
        sources = data.get("sources", [])
        ok = (
            status == 200
            and data.get("engine") == engine
            and data.get("action") in ("answer", "decline", "clarify")
            and len(citations) == len(links) == len(sources)
            and all(link.startswith(GITHUB) and "#L" in link for link in links)
            and all(
                isinstance(s["line_index"], int) and s["line_index"] >= 0
                for s in sources
            )
            and (data.get("action") == "answer") == bool(citations)
        )
        return ok, f"{status} {data.get('action')} citations={len(citations)}"

    def request_id():
        rid = state.get("request_id", "")
        return re.fullmatch(r"[0-9a-f]{32}", rid) is not None, rid

    def metrics_count():
        after = answers_200()
        return after == state["before"] + 1, f"{state['before']} -> {after}"

    long_question = {"question": "x" * 513}
    check("health", health)
    check("ready engine", ready)
    check("search", search)
    check("answer alignment", answer)
    check("request id", request_id)
    check("metrics count", metrics_count)
    check(
        "invalid encoding 400",
        error(400, "bad_request", "POST", "/v1/answers", b'{"question": "\xff"}'),
    )
    check(
        "invalid json 422", error(422, "invalid_request", "POST", "/v1/answers", b"{")
    )
    check(
        "long question 422",
        error(422, "invalid_request", "POST", "/v1/answers",
              json.dumps(long_question).encode()),
    )  # fmt: skip
    check(
        "k over 100 422",
        error(422, "invalid_request", "POST", "/v1/search",
              json.dumps({"question": question, "k": 101}).encode()),
    )  # fmt: skip
    check(
        "extra field 422",
        error(422, "invalid_request", "POST", "/v1/answers",
              json.dumps({"question": question, "debug": True}).encode()),
    )  # fmt: skip
    check(
        "unknown feedback 404",
        error(404, "unknown_response", "PUT", "/v1/feedback",
              json.dumps({"response_id": "0" * 32, "rating": "helpful"}).encode()),
    )  # fmt: skip
    check("unknown route 404", error(404, "not_found", "GET", "/no-such-route"))
    return results


def check_logs(text, request_id, question=QUESTION):
    rows = []
    for line in text.splitlines():
        start = line.find("{")
        if start >= 0 and (row := as_json(line[start:])) and isinstance(row, dict):
            rows.append(row)
    found = any(r.get("request_id") == request_id for r in rows)
    leaked = question in text
    return Result(
        "logs",
        found and not leaked,
        f"request id found={found} question leaked={leaked}",
    )


def exit_code(results):
    return 0 if all(r.ok for r in results) else 1


def main():
    parser = argparse.ArgumentParser(description="Check a running service end to end.")
    parser.add_argument("--base", default="http://127.0.0.1:8000")
    parser.add_argument("--engine", required=True, choices=["bm25", "clause-fusion"])
    parser.add_argument("--logs", help="Saved service log to check after the run")
    parser.add_argument(
        "--request-id", help="Request ID from an earlier run, for --logs only"
    )
    args = parser.parse_args()
    if args.logs and args.request_id:
        results = [check_logs(Path(args.logs).read_text(), args.request_id)]
    else:
        results = run(http_send(args.base), args.engine)
    for r in results:
        print(f"{'PASS' if r.ok else 'FAIL'}  {r.name:<22} {r.detail}")
    return exit_code(results)


if __name__ == "__main__":
    sys.exit(main())
