# Local operations

Run from the checkout with Python 3.12. Keep this unauthenticated service on loopback. Use one Uvicorn worker so the model, SQLite index, and counters share one process.

## Start

```bash
uv run --locked qa retrieval fetch
docker compose config -q
docker compose up --build -d --wait
```

This starts BM25 with guided extraction. The image includes the pinned Markdown and license. Labels, reports, virtual environments and model weights stay outside. Building requires package and image downloads. Startup verifies the corpus locally.

For semantic answers, set [NOMIC_GGUF](DECISIONS.md#local-nomic-setup) to an absolute file path readable by container UID 10001. The override installs CPU dependencies and mounts the file read-only. Allow time for indexing.

```bash
docker compose -f compose.yaml -f compose.dense.yaml config -q
docker compose -f compose.yaml -f compose.dense.yaml up --build -d --wait
```

Use the same file flags for subsequent commands in dense mode. Set `QA_PORT` to change the host port or `QA_TIMEOUT_SECONDS` to change the positive, finite response deadline (default 30). For a [native launch](README.md#local-http-service), use the same deadline and `--no-access-log`.

### Strict mode (experimental)

`QA_VERIFY=1` adds the [evidence verifier](DECISIONS.md#evidence-verification) to semantic answers. It applies only to the dense clause-fusion engine and is ignored with `QA_ENGINE=bm25`. It needs a native launch with the [Nomic setup](DECISIONS.md#local-nomic-setup) and a local Ollama with the pinned model. Compose does not pass `QA_VERIFY`, and the containers cannot reach loopback Ollama. Run `qa model check` first, adding `QA_OLLAMA_TRANSPORT=windows` when the code runs in WSL and Ollama on Windows. Expect about 4 s per answer (p50) and 6–11 s at p95 in development runs, within the default 30 s deadline. A failed verifier call returns 500 without a fallback to the baseline.

## Verify and observe

```bash
base="http://127.0.0.1:${QA_PORT:-8000}"
curl -fsS "$base/health"
curl -fsS "$base/ready"
curl -isS "$base/v1/answers" --json '{"question":"What does HTTP status code 204 mean?"}'
curl -fsS "$base/metrics"
docker compose logs --tail 30 qa
```

Expect 200 from each route. Check the engine and documentation revision in readiness, the source links in the answer and the incremented answer count. Match `X-Request-ID` with `request_id` in the application log. It records route, status, action, engine and milliseconds. It omits question text, query strings, response bodies and caller-supplied IDs. Successful probes skip logging.

JSON metrics reset on restart. Each API route reports lifetime HTTP status counts and nearest-rank p50 and p95 in milliseconds over its latest 256 calls, including errors. Empty windows return null. Check status counts alongside percentiles because fast rejections can lower latency. Actions count successful answer requests, including declines and clarifications. They do not measure correctness.

### Live check

`scripts/live_check.py` checks a running service with the standard library only. It covers health, readiness and engine, search links, answer citation/link/source alignment, the request ID, the metrics count and the error contract: 400 encoding, 422 JSON, length, `k` and extra fields, 404 feedback and route. It never stores a rating. With `--logs` and `--request-id` it confirms the log has the answer's request ID and not the question. `npm run test:browser` takes `QA_BASE_URL`, `QA_WIDTHS` and `QA_SHOTS`. It fails on console errors, page errors, failed requests, responses of 400 or above, and horizontal overflow. It also runs a keyboard-only flow (Tab to the question, Enter, Tab to a source, Enter, Escape) that checks visible focus and focus return.

```bash
QA_PORT=18080 docker compose up --build -d --wait
.venv/bin/python scripts/live_check.py --base http://127.0.0.1:18080 --engine bm25
QA_BASE_URL=http://127.0.0.1:18080 QA_SHOTS=bm25 npm run test:browser
```

**Run on 2026-12-15 (WSL2, Docker 29.1.3, Chromium from playwright-core 1.61.1):**

| Mode | API checks | Logs | Browser | Startup |
|---|---|---|---|---|
| BM25 | 13/13 pass | pass | 1280, 390, 320 px pass | container healthy 17 s after `up --build`, image cached; service 16 ms |
| Dense (clause fusion) | 13/13 pass | pass | 1280, 390 px pass | container healthy 164 s after `up --build`, including the dense image build; indexing 57.9 s |

Dense answer latency over that session's 11 calls, including 4 fast rejections, was p50 41 ms and p95 1.8 s. That sample is too small to set a deadline. Screenshots of every step are in `output/playwright/<mode>/`, which git ignores. Two viewport captures from dense mode are kept in [docs/screenshots](docs/screenshots).

Findings:
- Raw Markdown showed in places: single-asterisk emphasis, list bullets, code inside bold, and backticks in preview headings. **Fixed after the run.** The UI now renders these as text nodes only, and `2 * 3 * 4` stays literal. A UI test covers it, the browser check passed again in both modes, and the screenshots were retaken.
- The question box's focus ring is faint (12.5% opacity), but the form border also turns teal.
- A full-page capture draws the sticky composer over the feedback row. A real viewport has no overlap at 1280, 390 or 320 px.

## Triage

| Signal | Likely cause | Response |
|---|---|---|
| Startup fails during digest verification | Missing or modified source | Run `qa retrieval fetch`. If a page fails its digest, move that page aside, fetch again and rebuild. |
| Dense startup fails | Missing, unreadable or wrong weights | Verify the mount, UID permissions and SHA-256 against `src/fastapi_docs_qa/nomic.py`. |
| 422 | Invalid payload | Check the schema at `/docs` before retrying. |
| 503 with busy worker | Another request owns the worker | Honor `Retry-After` and reduce concurrency. |
| 504 followed by 503 | The original job is still running | Check `busy` and wait for completion. Review p95 before changing the deadline. |
| 500 | Processing failed | Locate the request ID, check readiness and reproduce with a non-sensitive example. |
| Qwen answers return `error`, or 500 with `QA_VERIFY=1` | Ollama unreachable, wrong model or digest | Run `qa model check`. From WSL with Ollama on Windows, set `QA_OLLAMA_TRANSPORT=windows`. Never pull or retag models to make the check pass. |
| Ollama stops mid-run and its log shows “GPU discovery watchdog timed out” | GPU or driver on the Windows host, not the request | Restart Ollama, check the GPU driver and rerun `qa model check`. Keep the partial report, mark it invalid and write the rerun to a new file. |

To fall back from dense to BM25, run the base `docker compose up --build -d --wait` and confirm the engine at `/ready`. Stop with `docker compose down`.

## Feedback storage

The first vote creates `.local/feedback.sqlite3`. Set `QA_FEEDBACK_DIR` to choose another writable directory. Compose stores it under `/var/lib/qa` on the named `ratings` volume. Use `docker compose exec qa qa feedback` to summarize it. Keep the volume when rebuilding. Saved votes remain until you remove the database or volume.

Send `PUT /v1/feedback` with the answer’s `X-Request-ID` as `response_id`, a `rating` of `helpful` or `unhelpful` and an optional negative `reason` from the API schema. A retry or edit replaces the vote for that response. The last 256 successful answer responses in the current process can be rated. A restart expires those IDs and keeps stored ratings. A 404 means the user must ask again. For a 500 check directory permissions and free space.
