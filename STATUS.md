# Current state (2026-12-15)

The design is frozen at tag `freeze-v1`. The one-time held-out evaluation (M8) has not run. Its 100 private slots are still empty drafts, which the owner writes and verifies after the freeze. Every result in this repository comes from the 50 development questions that retrieval and line selection were tuned on.

[Hosted CI](https://github.com/SadFrog31/fastapi-docs-qa/actions/runs/49570764216) passed on the freeze commit `7b078b8`. The run covered Ruff, Pyright, the unit tests, the BM25 replay, `qa freeze check` ("Design matches the freeze manifest"), the web UI tests and the Docker smoke test.

# Held-out evaluation (pending)

[docs/protocol.md](docs/protocol.md) was signed off on 2026-12-15. It pre-registers two arms: the default semantic pipeline and opt-in strict mode. The main result will be the human-graded success of the default, and the owner grades every response. `qa heldout run` refuses to start if any of the 31 frozen files or the model and prompt pins have changed. It refuses drafts and repeats of development questions, and it runs each arm once. Only aggregates will be published, in `results/heldout-aggregate.json`.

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
- One grader, the author, with partial blinding.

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
