# FastAPI Docs QA

Developers maintaining an older API need answers that match their installed version. This web app, CLI and HTTP service answer questions from the pinned **FastAPI 0.115.12** tutorial. Each response quotes cited source lines, asks for clarification or declines. Everything runs locally.

![Answer with numbered source buttons in the web app](docs/screenshots/desktop.png)

**Status:** development results only. The design is [frozen](docs/protocol.md) (tag `freeze-v1`) for a one-time held-out evaluation that has not run yet. See [STATUS.md](STATUS.md). [Mobile view](docs/screenshots/mobile.png).

```text
Web UI / CLI / API → BM25 + Nomic embeddings → rank fusion → clause fusion (top 5 passages)
                   → semantic line selection → answer with line citations, clarify, or decline
```

## Results (development set)

The 50 hand-labeled questions are 24 single-fact, 10 two-fact, 8 unanswerable and 8 ambiguous. Retrieval and line selection were **tuned on them**, so these numbers are optimistic. Intervals are Wilson 95%.

| Measure | Result |
|---|---|
| Retrieval recall@5 (34 answerable) | **86.8%**, against 69.1% for BM25 on the same passages |
| All required evidence in the top 5 | 28/34 (95% CI 66–92%), two-fact questions 6/10 |
| Expected action: answer, clarify or decline | 44/50 (76–94%) |
| **Human review:** fully correct, supported and cited | **estimated 17.4/50** (about 13–23) for the default. Blinded, one grader, a 31-item subset |
| Opt-in strict mode (local Qwen evidence check), same review | estimated 22.4/50 (about 18–26). The paired sample shows no difference (2 against 2, p = 1.0) |
| Answer latency, CPU, including retrieval | p50 0.8 s, p95 2.2 s |

Sources: [retrieval](results/dev-rerank-context.json), [answers](results/dev-rerank-semantic-baseline.json), [human review](review/m5/scores.json). Full tables and methods are in [DECISIONS.md](DECISIONS.md).

## What the evaluation changed

- **The action score overstated quality.** Picking the expected action 44/50 times looked strong. Blinded human grading estimates only about 17/50 fully correct responses. All six answers given without retrieved evidence were wrong ([review](DECISIONS.md#human-review-results)).
- **An LLM verifier was not made the default.** It declined every unanswerable question, but it fell to 33/50 expected actions (17 questions right only for the baseline, 6 only for the verifier, McNemar p = 0.035), and its targets were fixed before the run. It ships as opt-in strict mode ([evidence verification](DECISIONS.md#evidence-verification)).
- **More context made answers worse.** Giving the line selector 10 passages instead of 5 cut evidence spans touched from 31 to 25 of 44 ([follow-up](DECISIONS.md#retrieval-follow-up-wider-answer-context)).
- **The review itself had a flaw.** "Every claim supported by its cited lines?" is always true for quoted answers (27/27). The held-out protocol asks whether the citations establish the answer instead.

## How the numbers are protected

- Candidates are judged against targets stated in advance; the verifier reused the baseline's published targets. Every run is reported, including failed and invalid ones. Post-hoc choices are labeled.
- Human review is blinded and shuffled, with a fixed seed. The packet is committed before grading. The subset draw never reads responses or grades, and DECISIONS discloses the one item graded before the draw. Scoring refuses partial grading or changed inputs.
- `scripts/replay.py` reproduces the saved reports. CI runs lint, types, unit and UI tests, the replay and a Docker smoke test.
- **Design freeze:** [freeze-manifest.json](docs/freeze-manifest.json) hashes 31 code, config and data files plus the model and prompt pins. CI and the held-out runner refuse any change. The private held-out set runs once and only aggregates are published ([protocol](docs/protocol.md)).

## Try it locally

Use Python 3.12 with SQLite FTS5. Fetch verifies each page against the [pinned inventory](data/sources.json) and reuses local files. Only missing pages require network access.

```bash
uv sync --locked --extra service --extra test
.venv/bin/qa retrieval fetch
.venv/bin/qa retrieval search "What response body goes with 204?" -k 1
.venv/bin/python -m unittest -q
```

The search returns the HTTP status code section with cleaned text and a GitHub link to the raw Markdown lines. For the dense pipeline, follow the [local Nomic setup](DECISIONS.md#local-nomic-setup).

## Local HTTP service

See [local operations](OPERATIONS.md) for Docker Compose, request IDs, JSON metrics, the live check and troubleshooting. The lightweight example uses BM25 and guided extraction.

```bash
QA_ENGINE=bm25 .venv/bin/qa serve
```

Open the [web app](http://127.0.0.1:8000/) and ask a question. Select **Source** to see the cited line highlighted in its passage, with a link to the pinned Markdown. Each question stands alone, and **New chat** clears the thread.

```bash
curl -s http://127.0.0.1:8000/ready
curl -s http://127.0.0.1:8000/v1/answers --json '{"question":"What happens when I raise HTTPException inside a helper?"}'
curl -s http://127.0.0.1:8000/v1/search --json '{"question":"What response body goes with 204?","k":2}'
```

For the evaluated semantic pipeline, run `uv sync --locked --extra dense --extra service --extra test`, follow the [Nomic setup](DECISIONS.md#local-nomic-setup) and omit `QA_ENGINE=bm25`. Keep this unauthenticated service on loopback.

Answers use `answer`, `clarify` or `decline`. Citation number 1 matches the first entry in both `citations` and `links`. See [service behavior](DECISIONS.md#service-behavior) for limits and errors. [Interactive API docs](http://127.0.0.1:8000/docs) are served too.

**Strict mode (experimental, opt-in).** Run `qa answer ask --model verified`, or start the dense service natively with `QA_VERIFY=1`. A local Qwen model must find cited evidence for every requested fact before the service answers. It needs the [local Ollama setup](DECISIONS.md#generation-and-review) and takes about 4 s per answer.

**Feedback.** **Helpful** and **Not helpful** ratings, with an optional reason, are stored in local SQLite without question text. `qa feedback` summarizes them ([storage](OPERATIONS.md#feedback-storage)). Ratings never change the evaluation set.

The UI uses local assets. Node 24 is only needed for its tests: `npm ci && npm test`. Run `npm run test:browser` against a running service for desktop, mobile and keyboard checks.

## Current development baseline

| Development check | [Guided](results/dev-rerank-guided-baseline.json) | [Semantic](results/dev-rerank-semantic-baseline.json) | Target |
|---|---:|---:|---:|
| Expected action | 43/50 | 44/50 | ≥90% |
| Answers on unanswerable cases | 6/8 | 6/8 | ≤1/8 |
| False declines | 1/34 | 0/34 | ≤4/34 |
| Answers citing retrieved lines | 39/39 | 40/40 | 100% |
| Evidence spans touched | 20/44 | 31/44 | ≥30/44 |
| Maximum lines quoted | 3 | 4 | ≤4 |

BM25 defaults to guided extraction. The dense default uses semantic selection. Both use the same clause-fusion retrieval here. Archived reports ([original extraction](results/dev-rerank-extract.json), [historical guided](results/dev-rerank-guided.json), [historical semantic](results/dev-rerank-semantic.json)) predate removing development-specific rules, which cut action matches from 49 to 43 (guided) and from 50 to 44 (semantic).

| Engine and layout | Recall@5 | Two-fact complete@5 | Single MRR@5 | Mean query ms |
|---|---:|---:|---:|---:|
| [BM25 original](results/dev-bm25.json) | 60.29% | 1/10 | 0.550 | 0.14 |
| [BM25 context](results/dev-bm25-context.json) | 69.12% | 2/10 | 0.633 | 0.15 |
| [Nomic original](results/dev-nomic.json) | 67.65% | 1/10 | 0.643 | 37.93 |
| [Nomic context](results/dev-nomic-context.json) | 76.47% | 2/10 | 0.653 | 45.29 |
| [Hybrid context](results/dev-hybrid-context.json) | 83.82% | 4/10 | 0.696 | 52.81 |
| [Clause fusion context](results/dev-rerank-context.json) | **86.76%** | **6/10** | **0.719** | 72.36 |

Only clause fusion met all [three retrieval targets](DECISIONS.md#hybrid-retrieval). The context layout makes all 44 labeled spans reachable, against 37 for the original layout. CPU timings exclude index builds. See the [six retrieval misses](DECISIONS.md#development-failures).

## Reproduce and review

```bash
qa answer summary                         # baseline from the saved report
python scripts/replay.py                  # BM25 replay; add --dense with NOMIC_GGUF set
qa retrieval evaluate --engine clause-fusion --layout context -k 5   # needs NOMIC_GGUF
qa freeze check                           # the design still matches freeze-v1
qa labels check
```

New runs need `--output` with a new file name, because saved reports are never overwritten. The blinded review uses `qa review packet`, `subset`, `grade` (resumable; `--all` for every item) and `score` ([protocol](DECISIONS.md#human-review-protocol)). `qa labels review` walks through development labels. The private held-out set stays outside version control, and only `qa heldout` reads it, after the freeze check.

## Limits

- **Development data only so far.** The held-out run is pending.
- **One grader**, the author, with partial blinding.
- **Retrieval misses:** six of 34 answerable questions lack full evidence in the top 5, and no answer recovers from that.
- **Clarifications:** none of the sampled clarifications passed human review.
- **Scope:** the corpus is the tutorial only, at one pinned FastAPI version.

## Documentation

[STATUS.md](STATUS.md) (state and evidence) · [DECISIONS.md](DECISIONS.md) (evaluation design and results) · [OPERATIONS.md](OPERATIONS.md) (runbook) · [docs/protocol.md](docs/protocol.md) (held-out protocol)

MIT license. The FastAPI tutorial text is © Sebastián Ramírez, under the [MIT license](data/FASTAPI-LICENSE).
