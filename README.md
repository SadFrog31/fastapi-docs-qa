# FastAPI Docs QA

Developers maintaining an older API need answers that match their installed version. The web app, CLI and HTTP service retrieve FastAPI 0.115.12 documentation and can quote cited lines, decline or ask for clarification.

## Project overview

On 34 answerable development questions, hybrid retrieval with clause reranking reached **86.76% mean recall@5**, up from 69.12% for BM25 on identical passages. The final quotes touched 31 of 44 required evidence spans. Human review of answer quality is pending.

```text
Web UI / CLI → BM25 + Nomic → rank fusion → clause reranking
             → answer with line citations, clarify, or decline
```

[Retrieval results](#verified-development-results) · [Evaluation design](DECISIONS.md) · [Runbook](OPERATIONS.md)

## Try it locally

Use Python 3.12 with SQLite FTS5. Fetch verifies each page against the [pinned inventory](data/sources.json) and reuses local files. Only missing pages require network access.

```bash
python3 retrieval.py fetch
python3 retrieval.py search "What response body goes with 204?" -k 1
python3 -m unittest -q
```

The example returns the HTTP status code section. The output includes cleaned text and a GitHub link to the raw Markdown lines. To try the dense baseline, use the [local Nomic setup](DECISIONS.md#local-nomic-setup).

## Local HTTP service

See [local operations](OPERATIONS.md) for Docker Compose, request IDs, JSON metrics and troubleshooting.

Run from this checkout after fetching the pages. The lightweight example uses BM25 and guided extraction.

```bash
python -m pip install -e '.[service,test]'
QA_ENGINE=bm25 python -m uvicorn service:app --host 127.0.0.1 --port 8000 --no-access-log
```

Open the [web app](http://127.0.0.1:8000/) and ask a question. Select **Source** to see the cited line highlighted in its retrieved passage. The GitHub link opens the pinned Markdown. Each question stands alone. **New chat** or a page reload clears the in-memory thread.

The app uses local assets. Node is only needed for UI tests. With Node 24, run `npm ci` and `npm test`. For desktop and mobile checks, run `npx playwright-core install chromium` and `npm run test:browser` with the BM25 service running.

Open [interactive API docs](http://127.0.0.1:8000/docs) or use another terminal.

```bash
curl -s http://127.0.0.1:8000/ready
curl -s http://127.0.0.1:8000/v1/answers --json '{"question":"What happens when I raise HTTPException inside a helper?"}'
curl -s http://127.0.0.1:8000/v1/search --json '{"question":"What response body goes with 204?","k":2}'
```

For the evaluated semantic pipeline, install `.[dense,service,test]`, follow the [Nomic setup](DECISIONS.md#local-nomic-setup) and omit `QA_ENGINE=bm25`. Run `python -m unittest -q tests.test_service` to test the API. Keep this unauthenticated service on loopback.

Answers use `answer`, `clarify` or `decline`. Match citation number 1 to the first entry in both `citations` and `links`. See [service behavior](DECISIONS.md#service-behavior) for limits and errors.

## Feedback

Choose **Helpful** or **Not helpful** on an answer, clarification or decline. Negative ratings accept an optional reason. Changing your vote replaces it. **New chat** clears the screen and keeps saved ratings.

Run `python3 feedback.py` for aggregate counts and the most frequent source references in negatively rated responses. See [storage and retention](OPERATIONS.md#feedback-storage). Ratings do not alter the evaluation set.

## Cited responses

```bash
python3 answer.py ask --engine bm25 "What happens when I raise HTTPException inside a helper?"
python3 answer.py summary
python3 answer.py review
```

| Development check | [Original](results/dev-rerank-extract.json) | [Guided](results/dev-rerank-guided.json) | [Semantic](results/dev-rerank-semantic.json) | Target |
|---|---:|---:|---:|---:|
| Expected action | 35/50 | 49/50 | 50/50 | ≥90% |
| Answers on unanswerable cases | 6/8 | 0/8 | 0/8 | ≤1/8 |
| False declines | 5/34 | 1/34 | 0/34 | ≤4/34 |
| Answers citing retrieved lines | 39/39 | 33/33 | 34/34 | 100% |
| Evidence spans touched | 17/44 | 20/44 | 31/44 | ≥30/44 |
| Maximum lines quoted | 2 | 3 | 4 | ≤4 |

Reranking defaults to [semantic selection](DECISIONS.md#semantic-line-selection). BM25 defaults to guided extraction. Semantic selection touched all required spans on 22/34 answerable questions, up from 15/34. Mean response time rose from 60 to 643 ms, including on-demand line encoding and excluding index construction.

**Answer quality remains unverified.** Review the 34 answers and 8 clarifications. Use `--model guided` or `--model extract` for earlier reports.

Review saves each yes/no judgment in the report. Enter `quit` to pause. To reproduce, move the existing report aside and use `python answer.py evaluate` with the [local Nomic setup](DECISIONS.md#local-nomic-setup). See [generation and review](DECISIONS.md#generation-and-review) for the optional local model.

## Verified development results

Both layouts produce 251 passages from 24 pages. The original layout can contain 37 of 44 required spans. Context includes headings and bounded sibling overlap, making all 44 reachable.

| Engine and layout | Recall@5 | Multi complete@5 | Single MRR@5 | Mean query ms |
|---|---:|---:|---:|---:|
| [BM25 original](results/dev-bm25.json) | 60.29% | 1/10 | 0.550 | 0.14 |
| [BM25 context](results/dev-bm25-context.json) | 69.12% | 2/10 | 0.633 | 0.15 |
| [Nomic original](results/dev-nomic.json) | 67.65% | 1/10 | 0.643 | 37.93 |
| [Nomic context](results/dev-nomic-context.json) | 76.47% | 2/10 | 0.653 | 45.29 |
| [Hybrid context](results/dev-hybrid-context.json) | 83.82% | 4/10 | 0.696 | 52.81 |
| [Rerank context](results/dev-rerank-context.json) | **86.76%** | **6/10** | **0.719** | 72.36 |

Only reranking met all [three development targets](DECISIONS.md#hybrid-retrieval). It gained complete coverage on D027, D031 and D033 over hybrid and lost D032. The local index took 57 seconds to build.

Recall averages 24 single and 10 multi questions. All runs returned hits for all 8 unanswerable questions. Retrieval alone cannot decide when to abstain or clarify the 8 ambiguous questions. CPU timings exclude index builds and vary by run. See [reranker misses](DECISIONS.md#development-failures).

Use `--layout context` with search, inspect or evaluate. The default is `original`. The saved `summary` probes are ungraded.

With the [local Nomic setup](DECISIONS.md#local-nomic-setup), compare the two candidates using the same interpreter.

```bash
python retrieval.py evaluate --engine hybrid --layout context -k 5
python retrieval.py evaluate --engine rerank --layout context -k 5
```

## Review and evaluate

```bash
python3 evaluation.py check
python3 evaluation.py review
python3 evaluation.py ready
python3 retrieval.py evaluate --engine bm25 --layout context -k 5
```

Use `open sources` to inspect the proposed evidence, `verify` to confirm one complete label, `skip` to defer, or `quit` to stop. Quit before editing [dev.jsonl](data/dev.jsonl). Reset any edited case to draft. Verify negative cases against the whole selected corpus. Scoring refuses drafts. The private test set remains outside version control.
