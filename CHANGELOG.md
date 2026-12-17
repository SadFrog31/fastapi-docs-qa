# Changelog

Dates are commit dates. Details and evidence are in [DECISIONS.md](DECISIONS.md) and [STATUS.md](STATUS.md).

## Planned (not started)

- Write the v4 short-question set (tooling and an empty template are already on `main`).
- Hosted-LLM comparison of strict mode on the existing development set (cost, latency, quality).

## 2026-12-16

- Fixed the held-out summary for T-prefixed cases; re-froze the design as `freeze-v2`.
- Published held-out aggregates (100 questions, blind-graded): default 41/100, strict mode 67/100.
- Kept the default after the held-out run; strict mode stays opt-in.
- Tested two clarify gates for short questions (v3). Neither met its targets, so the code was kept off `main` (closed PR #1).
- Added the v4 question-set plan, checking tool and template.

## 2026-12-15

- Removed development-specific answer rules and recorded the honest baseline.
- Packaged the `qa` CLI; added MIT license, lockfile, CI (type checks, replay verification, Docker smoke test).
- Added a local Ollama evidence verifier (three frozen prompt revisions). It ships as opt-in strict mode, not the default.
- Ran a blinded human review of answers (31 judgments).
- Tried a wider answer context (k=10); it failed its targets, so the default stays at 5.
- Recorded live Docker and browser checks; improved Markdown rendering in the web UI.
- Froze the held-out evaluation design (`freeze-v1`).

## 2026-12-14

- First version: cited answers from the pinned FastAPI 0.115.12 tutorial, evaluation harness, web UI and feedback.
