# Held-out evaluation protocol (M8)

**Status: frozen on 2026-12-15 (`freeze-v1`), re-frozen on 2026-12-16 (`freeze-v2`) after a summary-only fix; see [recorded deviations](#recorded-deviations).** [freeze-manifest.json](freeze-manifest.json) records 31 files and the model and prompt pins. The original is kept as [freeze-manifest-v1.json](freeze-manifest-v1.json) (commit `833c7bb`). Every held-out command refuses to run if a frozen file or pin changes, and CI runs `qa freeze check` on every push.

## Purpose

The 50 development questions were used to build and tune retrieval, line selection and the verifier prompt, so they overstate quality. The held-out set gives one unbiased measurement. It is not used for tuning, and it runs once.

## Systems (pre-registered)

| Arm | Pipeline | Pins |
|---|---|---|
| `default` | BM25 + Nomic clause fusion, context layout, 5 passages, semantic line selection (at most 4 lines) | Nomic GGUF SHA-256 `970aa74c…` |
| `strict` | Same retrieval and candidates, then the evidence verifier (prompt `verifier-v3`, temperature 0, seed 42) | `qwen3.5:9b`, digest `56671c2a…` |

The manifest records the exact values (`context_k`, `verifier`, `qwen_digest`, `nomic_sha256`, `python`). Retrieval weights, line selection and the verifier prompt were tuned on development data.

## Held-out set

- `.private/test.jsonl` holds 100 slots with T-prefixed IDs. On 2026-12-15 all 100 were empty drafts. The owner writes and verifies every case before the run.
- Use the development categories (single, multi, unanswerable, ambiguous) and the same label rules ([DECISIONS](../DECISIONS.md)). Avoid paraphrases of development questions and repeated facts. The runner refuses drafts, non-T IDs, duplicates and exact repeats of development questions.
- No model or agent reads the labels before the run. Errors from the runner report counts only, never content.

## Procedure

1. `qa freeze check` must pass.
2. `qa heldout run` answers every case once with both arms (about 7 minutes of GPU time for `strict`). Reports go to `.private/results/`. A second run is refused.
3. `qa review packet --split heldout`, then `qa review grade --split heldout`. The owner grades **every** answer and clarification, blinded and shuffled, as in M5. Declines, answers to unanswerable or ambiguous questions, clarifications of other kinds and errors are scored by rule.
4. `qa review score --split heldout` (complete grading only).
5. `qa heldout summary` writes the only public output, `results/heldout-aggregate.json`.

**Grading questions.** An answer is graded on two questions. Are all rubric items correct? Do the cited lines establish the answer to the question? A clarification is graded on whether it resolves the labeled ambiguity. The support question replaces M5's “every claim supported by its cited lines?”, which every quoted answer passed by construction. This was changed before the freeze.

## Metrics

**Primary:** the human-graded success of `default`, out of all held-out questions, with a Wilson 95% interval. Success means a correct, supported answer that cites retrieved lines, a correct clarification, or a decline of an unanswerable question.

**Secondary:**
- `strict` against `default` on paired success, with an exact McNemar test.
- Per arm, expected action, with a Wilson interval and broken down by kind.
- Unanswerable questions answered, false declines, citations inside retrieved context, evidence spans touched, errors and p50 latency.
- Retrieval recall@5 and multi-question complete@5.

**Targets.** These are reported as met or missed, scaled from development:
- expected action ≥ 90%;
- unanswerable answered ≤ 12.5%;
- false declines ≤ 12% of answerable questions;
- citations 100%;
- spans touched ≥ 68%;
- recall@5 ≥ 80%;
- multi complete@5 ≥ 50%.

**Development reference (not a target):** estimated success out of 50 was 17.4 (`default`) and 22.4 (`strict`), from a 31-item subset.

## Deviations

- **Infrastructure failure.** If Ollama stops (for example, a GPU watchdog timeout), `qa heldout rerun --arm <arm> --reason "<why>"` replaces an arm only when its report contains errors. The failed report is kept as `-invalid-N`, and the rerun is logged in `.private/results/deviations.json`.
- **No reruns for poor results.** No code, prompt or setting changes after the freeze, and no relabeling after the run.
- **Anything else** that departs from this protocol is listed below with its date and reason, and reported with the results.

### Recorded deviations

1. **Summary bug fixed in frozen code (2026-12-16, `freeze-v2`).** After both arms ran, `qa heldout summary` failed: the shared per-case scorer accepted only development IDs, so it rejected every held-out case that skips human grading (declines, clarifications, rule-scored answers). The fix lets the held-out summary pass its `T` prefix; development scoring is unchanged. A test now covers rule-scored held-out rows. No file used to retrieve or answer changed, the run reports were not rerun or edited, and the development replays and baseline summary (44/50, 31/44) are identical. Only `answer.py` (summary), `evaluation.py` (scorer) and `heldout.py` changed; the new manifest records them.
2. **Grade entry (2026-12-16).** The owner graded all 130 items but did not enter them through `qa review grade`. A local AI tool transcribed the owner's answers into a copy of the frozen packet (byte-identical packet and key) and wrote the judgments file, which was then copied unchanged into `.private/review/` and scored. The transcription was not checked independently.
3. **Held-out exposure (2026-12-16).** That local tool read the review packet, which contains the held-out questions, rubrics and responses, after the run. Nothing left the machine. The set's held-out status for this run is unaffected; reuse in future evaluations should account for the exposure.

## Publication

Only aggregates are published: counts, rates, intervals and test statistics. Per-question rows, IDs, questions, answers and citations stay in `.private/` so the set remains usable.

## Limits

- **One grader:** the owner, who knows both systems.
- **Partial blinding:** the baseline's generic clarifications are recognizable.
- **Precision:** 100 questions give intervals of roughly ±10 points.
- **Retrieval misses:** they cap both arms, as M5 showed.

## Sign-off

Signed off by the repository owner on 2026-12-15. The design was frozen at commit `833c7bb`, and the manifest and this sign-off are tagged `freeze-v1`. The held-out cases are written after the freeze.

On 2026-12-16 the owner approved deviations 1–3. The summary fix and the new manifest are tagged `freeze-v2`.
