# Current state (2026-12-16)

The one-time held-out evaluation (M8) has run and been graded. The default scored 41/100 on human-graded success and opt-in strict mode 67/100. Aggregates are in [results/heldout-aggregate.json](results/heldout-aggregate.json). The design is frozen at `freeze-v2`, which differs from `freeze-v1` only by a summary fix made after the run. Development results (50 tuned questions) are reported separately.

[Hosted CI](https://github.com/SadFrog31/fastapi-docs-qa/actions/runs/49570764216) passed on the freeze commit `7b078b8`. The run covered Ruff, Pyright, the unit tests, the BM25 replay, `qa freeze check` ("Design matches the freeze manifest"), the web UI tests and the Docker smoke test.

# Held-out evaluation (M8, 2026-12-15 to 2026-12-16)

The owner wrote and verified 100 cases after the freeze (48 single, 20 two-fact, 16 unanswerable, 16 ambiguous). Both arms ran once on 2026-12-15 with no errors. The owner graded all 130 answers and clarifications. Default: 41/100 (95% CI 32–51%); strict: 67/100 (57–75%); paired 2 against 28, exact McNemar p < 0.001. The default missed its targets for expected action (81/100), unanswerable answered (12/16) and spans touched (51/88). See [held-out results](DECISIONS.md#held-out-results-m8).

Three deviations are recorded in [docs/protocol.md](docs/protocol.md#recorded-deviations): `qa heldout summary` rejected held-out IDs and was fixed test first (`freeze-v2`; retrieval and answering untouched, development replays identical); a local AI tool transcribed the owner's grades; and that tool read the set locally after the run.

[docs/protocol.md](docs/protocol.md) was signed off on 2026-12-15. It pre-registers two arms: the default semantic pipeline and opt-in strict mode, with the human-graded success of the default as the main result. `qa heldout run` refuses to start if any of the 31 frozen files or the model and prompt pins have changed. It refuses drafts and repeats of development questions, and it runs each arm once. Only aggregates are published.

# Human review (development, M5)

The owner graded a blinded, frozen subset of 31 responses. The baseline is estimated at 17.4/50 fully correct, against 44/50 on expected action. Strict mode is estimated at 22.4/50. The paired sample shows no difference. Both arms failed all six questions whose evidence retrieval missed. Details are in [DECISIONS](DECISIONS.md#human-review-results) and [scores.json](review/m5/scores.json).

# Live checks (M6)

On 2026-12-15, `scripts/live_check.py` passed 13/13 API checks and the log check in both Docker modes: BM25 and dense clause fusion. The browser check passed at 1280, 390 and 320 px (BM25) and at 1280 and 390 px (dense). It covered keyboard-only use, visible focus and focus return, with no console errors, failed requests or horizontal overflow. The Markdown rendering found then was fixed, and both modes passed again. See [OPERATIONS](OPERATIONS.md#live-check).

# Experiments that did not ship

- **LLM evidence verifier as default:** it missed its targets (33/50 expected actions, 10 false declines) and is opt-in only. See [evidence verification](DECISIONS.md#evidence-verification).
- **Ten passages for the line selector:** evidence spans touched fell from 31 to 25 of 44. See the [follow-up](DECISIONS.md#retrieval-follow-up-wider-answer-context).
- **Qwen reranking:** skipped. It could reach at most three of the six misses, and it would add GPU time to every answer.

# Known issues

- Six of 34 answerable development questions lack full evidence in the top five, and one span is outside the top 50.
- No sampled clarification passed human review. The baseline's short-question prompt is generic.
- Strict mode needs a native launch with local Ollama. Compose does not pass `QA_VERIFY`.
- The question box's focus ring is faint, although the border also changes.
- One grader, the author, with partial blinding. Held-out grades were transcribed by a local AI tool without an independent check.
- The default answered 12 of 16 unanswerable held-out questions. Strict mode fixes that but stays opt-in: on 2026-12-16 the owner kept the pre-registered default because of strict mode's 4 s answers, 14/68 false declines and 1/16 clarifications.

# Reproduce

```bash
uv sync --locked --extra service --extra test
.venv/bin/qa retrieval fetch
.venv/bin/python -m unittest -q
.venv/bin/python scripts/replay.py
.venv/bin/qa freeze check
.venv/bin/qa answer summary
```

Add `--extra dense` and set `NOMIC_GGUF` ([setup](DECISIONS.md#local-nomic-setup)) to replay the dense reports with `scripts/replay.py --dense`.
