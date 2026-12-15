# FastAPI Docs QA

Developers maintaining an older API need answers that match their installed version. The web app, CLI and HTTP service retrieve FastAPI 0.115.12 documentation and can quote cited lines, decline or ask for clarification.

## Project overview

On 34 answerable development questions, hybrid retrieval with clause-based rank fusion reached **86.76% mean recall@5**, up from 69.12% for BM25 on identical passages. The final quotes touched 31 of 44 required evidence spans. A blinded human review of a 31-item subset estimates that only about 17 of 50 baseline responses are fully correct; see [human review results](DECISIONS.md#human-review-results).

```text
Web UI / CLI → BM25 + Nomic → rank fusion → clause-based rank fusion
             → answer with line citations, clarify, or decline
```

[Retrieval results](#verified-development-results) · [Evaluation design](DECISIONS.md) · [Runbook](OPERATIONS.md)

## Try it locally

Use Python 3.12 with SQLite FTS5. Fetch verifies each page against the [pinned inventory](data/sources.json) and reuses local files. Only missing pages require network access.

```bash
uv sync --locked --extra service --extra test
.venv/bin/qa retrieval fetch
.venv/bin/qa retrieval search "What response body goes with 204?" -k 1
.venv/bin/python -m unittest -q
```

The example returns the HTTP status code section. The output includes cleaned text and a GitHub link to the raw Markdown lines. To try the dense baseline, use the [local Nomic setup](DECISIONS.md#local-nomic-setup).

## Local HTTP service

See [local operations](OPERATIONS.md) for Docker Compose, request IDs, JSON metrics and troubleshooting.

Run from this checkout after fetching the pages. The lightweight example uses BM25 and guided extraction.

```bash
QA_ENGINE=bm25 .venv/bin/qa serve
```

Open the [web app](http://127.0.0.1:8000/) and ask a question. Select **Source** to see the cited line highlighted in its retrieved passage. The GitHub link opens the pinned Markdown. Each question stands alone. **New chat** or a page reload clears the in-memory thread.

The app uses local assets. Node is only needed for UI tests. With Node 24, run `npm ci` and `npm test`. For desktop and mobile checks, run `npx playwright-core install chromium` and `npm run test:browser` with the BM25 service running.

Open [interactive API docs](http://127.0.0.1:8000/docs) or use another terminal.

```bash
curl -s http://127.0.0.1:8000/ready
curl -s http://127.0.0.1:8000/v1/answers --json '{"question":"What happens when I raise HTTPException inside a helper?"}'
curl -s http://127.0.0.1:8000/v1/search --json '{"question":"What response body goes with 204?","k":2}'
```

For the evaluated semantic pipeline, run `uv sync --locked --extra dense --extra service --extra test`, follow the [Nomic setup](DECISIONS.md#local-nomic-setup) and omit `QA_ENGINE=bm25`. Run `python -m unittest -q tests.test_service` to test the API. Keep this unauthenticated service on loopback.

Answers use `answer`, `clarify` or `decline`. Match citation number 1 to the first entry in both `citations` and `links`. See [service behavior](DECISIONS.md#service-behavior) for limits and errors.

## Feedback

Choose **Helpful** or **Not helpful** on an answer, clarification or decline. Negative ratings accept an optional reason. Changing your vote replaces it. **New chat** clears the screen and keeps saved ratings.

Run `qa feedback` for aggregate counts and the most frequent source references in negatively rated responses. See [storage and retention](OPERATIONS.md#feedback-storage). Ratings do not alter the evaluation set.

## Cited responses

```bash
qa answer ask --engine bm25 "What happens when I raise HTTPException inside a helper?"
qa answer summary
qa answer review
```

### Current development baseline

| Development check | [Guided](results/dev-rerank-guided-baseline.json) | [Semantic](results/dev-rerank-semantic-baseline.json) | Target |
|---|---:|---:|---:|
| Expected action | 43/50 | 44/50 | ≥90% |
| Answers on unanswerable cases | 6/8 | 6/8 | ≤1/8 |
| False declines | 1/34 | 0/34 | ≤4/34 |
| Answers citing retrieved lines | 39/39 | 40/40 | 100% |
| Evidence spans touched | 20/44 | 31/44 | ≥30/44 |
| Maximum lines quoted | 3 | 4 | ≤4 |

The default semantic pipeline touched every required span on 22/34 answerable questions. BM25 defaults to guided extraction. The table uses the same hybrid retrieval with clause scoring for both selectors.

**Human review (subset of 31 items, one grader).** The action score overstates quality. An estimated 17.4/50 baseline responses are correct, supported and cited, against 22.4/50 for strict mode. The ranges overlap. All six answers on retrieval misses were wrong. See [human review results](DECISIONS.md#human-review-results). Semantic selection produced 40 answers and 8 generic clarifications. A citation can point to a real line while failing to establish the requested fact. The action score gives credit for choosing to clarify even when the prompt may be too vague.

**Strict mode (experimental, opt-in).** A local Qwen check can require cited evidence for every requested fact before it answers. Run `qa answer ask --model verified` or start the dense service with `QA_VERIFY=1`. Both need the [local Ollama setup](DECISIONS.md#generation-and-review). In development it declined 8/8 unanswerable questions but met only 33/50 expected actions, with 10 false declines, so the default is unchanged. See [evidence verification](DECISIONS.md#evidence-verification).

The [original extraction](results/dev-rerank-extract.json), [historical guided](results/dev-rerank-guided.json) and [historical semantic](results/dev-rerank-semantic.json) reports remain archived. Removing development-specific rules reduced guided action matches from 49 to 43 and semantic matches from 50 to 44. Retrieval rankings stayed identical across all 50 questions. Other ranking choices were tuned on development data.

For guided and semantic models, `summary`, `evaluate` and `review` use files ending in `-baseline.json`. Review writes each judgment to the selected file. Pass `--output` to read or write another file and keep the saved reports unchanged. New runs are named `dev-clause-fusion-*.json`; the archived `dev-rerank-*` reports predate the rename and are still found. Enter `quit` to pause. To reproduce in a checkout without the baseline files, use `qa answer evaluate` with the [local Nomic setup](DECISIONS.md#local-nomic-setup). Add `--model guided` for the other selector.

## Verified development results

Both layouts produce 251 passages from 24 pages. The original layout can contain 37 of 44 required spans. Context includes headings and bounded sibling overlap, making all 44 reachable.

| Engine and layout | Recall@5 | Multi complete@5 | Single MRR@5 | Mean query ms |
|---|---:|---:|---:|---:|
| [BM25 original](results/dev-bm25.json) | 60.29% | 1/10 | 0.550 | 0.14 |
| [BM25 context](results/dev-bm25-context.json) | 69.12% | 2/10 | 0.633 | 0.15 |
| [Nomic original](results/dev-nomic.json) | 67.65% | 1/10 | 0.643 | 37.93 |
| [Nomic context](results/dev-nomic-context.json) | 76.47% | 2/10 | 0.653 | 45.29 |
| [Hybrid context](results/dev-hybrid-context.json) | 83.82% | 4/10 | 0.696 | 52.81 |
| [Clause fusion context](results/dev-rerank-context.json) | **86.76%** | **6/10** | **0.719** | 72.36 |

Only clause fusion met all [three development targets](DECISIONS.md#hybrid-retrieval). It gained complete coverage on D027, D031 and D033 over hybrid and lost D032. The local index took 57 seconds to build.

Recall averages 24 single and 10 multi questions. All runs returned hits for all 8 unanswerable questions. Retrieval alone cannot decide when to abstain or clarify the 8 ambiguous questions. CPU timings exclude index builds and vary by run. See [clause-fusion misses](DECISIONS.md#development-failures).

Use `--layout context` with search, inspect or evaluate. The default is `original`. The saved `summary` probes are ungraded.

With the [local Nomic setup](DECISIONS.md#local-nomic-setup), compare the two candidates using the same interpreter.

```bash
qa retrieval evaluate --engine hybrid --layout context -k 5
qa retrieval evaluate --engine clause-fusion --layout context -k 5
```

## Review and evaluate

```bash
qa labels check
qa labels review
qa labels ready
qa retrieval evaluate --engine bm25 --layout context -k 5
```

The blinded answer review uses `qa review packet`, `qa review subset`, `qa review grade` (resumable, enter `quit` to pause; `--all` for every item) and `qa review score`. See the [review protocol](DECISIONS.md#human-review-protocol).

`python scripts/replay.py` reruns the BM25 evaluations and checks them against the saved reports, ignoring timing. Add `--dense` with the [local Nomic setup](DECISIONS.md#local-nomic-setup) to replay the dense, hybrid, clause-fusion and answer baselines too. [CI](.github/workflows/ci.yml) runs Ruff, Pyright, the unit and UI tests, the BM25 replay and a Docker smoke test on every push.

Use `open sources` to inspect the proposed evidence, `verify` to confirm one complete label, `skip` to defer, or `quit` to stop. Quit before editing [dev.jsonl](data/dev.jsonl). Reset any edited case to draft. Verify negative cases against the whole selected corpus. Scoring refuses drafts. The private test set remains outside version control.
