# Evaluation decisions

**Corpus.** [FastAPI tutorial](https://github.com/fastapi/fastapi/tree/628c34e0cae200564d191c95d7edea78c88c4b5e/docs/en/docs/tutorial), release 0.115.12, [MIT notice](data/FASTAPI-LICENSE). Only raw Markdown listed in the inventory counts. Ignore include directives, code in other files, images and external links. Each inventory entry records the Git blob and line count.

**Labels.** Each JSON line has an ID, review status, kind, question, rubric and evidence. Use `page:start-end` with inclusive source lines. A single question requires one fact. A multi-passage question needs two independent facts with disjoint evidence in rubric order. Cite the smallest sufficient ranges. Unanswerable questions explain the missing information. Ambiguous ones specify which distinction the user must resolve. Neither has required evidence.

**Retrieval.** For each answerable question measure the fraction of required ranges contained in the first k passages. Same-file matches, partial overlaps and repeats earn no extra credit. Average over answerable questions and report multi-passage complete coverage separately. Record the cutoff and chunking configuration. An equivalent passage absent from the labels is a possible annotation error.

**Response review.** First grade factual correctness against every rubric item. Then inspect the cited lines for every material claim, including extra claims. Require both judgments and a valid citation inside retrieved context for an answer to pass. Report each separately. Declining succeeds only for unanswerable requests. A clarification must resolve the labeled ambiguity. Count errors separately and keep them in the denominator. Report false declines on answerable cases and unsupported answers on negatives.

**Split discipline.** Use only human-verified development cases for iteration. The owner writes private test cases with T-prefixed IDs, keeping paraphrase families and repeated facts out of development. Target 100 cases across the same categories. Use `qa labels test-template` once in a new checkout. It refuses to overwrite an existing file. The only test-set reader is the one-time held-out runner (`qa heldout`). It checks the design freeze before it opens the labels, and it reports aggregates only. Agree on thresholds after baselines and freeze the design before any held-out scoring; see the [held-out protocol](docs/protocol.md).

**Complete coverage.** `complete_at_k` returns true when recall reaches 100% and preserves `None` for questions without required evidence.

## Retrieval baselines

Use heading boundaries and at most 1,200 body characters per passage. Keep one line of overlap when it fits. Headings provide context for ranking. Cite the original line range even when Markdown markup or include directives were removed. The parser targets these tutorial pages. It aborts on oversized lines.

The default `original` layout starts citations at the first body line. Six labeled spans start on headings and one crosses a section boundary. With `--layout context`, the first window cites its indexed heading. It also includes up to 400 characters of whole lines from the immediately preceding sibling when they fit with the intervening heading and the full window. This covers the comparison of bytes and spooled uploads in D017. Later windows stay unchanged.

SQLite FTS5 combines non-stopwords with OR and uses Porter stemming and BM25. Nomic uses the [model card's task prefixes](https://huggingface.co/nomic-ai/nomic-embed-text-v1.5), masked mean pooling, layer normalization and unit vectors. Exact cosine ranking is cheap for this corpus. Neither branch uses a relevance threshold. In particular, a nonempty result on an unsupported question does not count as a correct answer.

## Hybrid retrieval

Before comparing candidates we set three development targets at k=5. Mean recall must reach 80%, complete coverage must reach 5/10 multi questions, and mean query latency must stay at or below 150 ms.

`hybrid` pools the top 50 from each engine. Reciprocal rank fusion avoids comparing unrelated score scales. At one-based rank r, Nomic adds 1/(1+r) and BM25 adds 0.5/(1+r). Nomic had higher baseline recall. Ties follow first appearance, dense first.

`clause-fusion` (formerly `rerank`) keeps that pool. It is rank fusion over clauses, not a learned reranker. For questions containing “and” or “but”, split at those words and sentence boundaries. Batch up to four distinct fragments of three or more words with the full query. Add each fragment’s fusion scores to existing candidates. This can surface a second topic but can also strip context. The same local model handles every query.

We explored rank offsets, clause weights and penalties for repeated pages on development data. Page penalties displaced useful same-page evidence. These results reflect tuning on 50 cases and need independent validation.

## Local Nomic setup

The optional CPU adapter reads only the exact F16 GGUF identified by SHA-256 in [nomic.py](src/fastapi_docs_qa/nomic.py). It converts the wordpiece vocabulary and maps the weights into Transformers NomicBertModel in memory. All weights must match. This avoids starting a server, executing model code from a download or changing the installed Ollama model. Numerical equivalence with Ollama has not been established.

Use an environment with the optional dependencies in [pyproject.toml](pyproject.toml). For a clean setup, run `uv sync --locked --extra dense`, which takes PyTorch from the CPU index. For an existing installation, point NOMIC_GGUF at the local Ollama model blob. The following example assumes WSL with the Windows user directory mounted.

```bash
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
export NOMIC_GGUF="/mnt/c/Users/$WINDOWS_USER/.ollama/models/blobs/sha256-970aa74c0a90ef7482477cf803618e776e173c007bf957f635f1015bfcfef0e6"
python -m unittest -v tests.test_nomic
qa retrieval probe --engine bm25
qa retrieval probe --engine nomic
qa retrieval evaluate --engine nomic --layout context -k 5
```

Set WINDOWS_USER first. The last command requires human-reviewed labels. Probes operate on a separate text file. Inspect the returned rankings alongside the [pinned pages](data/sources.json). Build and timing values vary. No source text, model weights or private test labels are included in the saved results.

## Development failures

All six incomplete cases in the [clause-fusion top five](results/dev-rerank-context.json). Causes are hypotheses.

| Case | Observed miss | Likely cause |
|---|---|---|
| D009 | Updates and nesting displaced `Body(embed=True)`. | “Removing” suggests editing an existing item. |
| D013 | Header examples missed the conversion rule at lines 41–43. | The identifier matches examples more closely than the rule. |
| D025 | Neither requiredness nor the numeric bound appeared. | “Limit” suggests pagination and the second clause loses the number. |
| D030 | Cookie retrieved, header conversion missed. | The header fragment names an ID without saying “header”. |
| D032 | Hybrid found the schema rule, clause fusion lost it. | Splitting separated “dependency” from “schema”. |
| D034 | Set retrieved, query list missed. | “Tags” favors nested models and API metadata. |


## Generation and review

The extractive baseline ranks cleaned lines from the top five by query overlap divided by the square root of the line’s distinct term count plus five. With fewer than three query terms it asks for detail unless a nonempty query has no matches. Otherwise it quotes up to two lines and declines below two matched terms or 35% coverage. These are initial heuristics. The run averaged 74.78 ms including retrieval after index construction.

Five unsupported answers illustrate the limits of matching words. D035 found spooling but no byte threshold. D036 found scheduling but no crash retry policy. D037 found repeated headers but no proxy limit. D039 confused an example response with deployed routes. D042 treated deprecation history as a release forecast.

For optional synthesis use `qa answer ask --engine bm25 --model qwen "How do I declare repeated headers?"` with `qwen3.5:9b` in a local Ollama. Only the question and indexed evidence accompany the instructions. Each claim must reference a supplied line. Before each request the client requires the pinned tag as a local GGUF with the pinned digest, rejecting remote models. Requests go to loopback only. When Ollama runs on Windows and the code in WSL, set `QA_OLLAMA_TRANSPORT=windows` to send the same request through the Windows `curl.exe`; there is no fallback between transports. Responses are capped at 8 MiB with 5 s metadata and 120 s generation deadlines. Failures carry fixed codes and become an `error` action. `qa model check` verifies the setup without generating. The transport and model checks are tested with mocks. One live question through the Windows transport returned a cited answer on 2026-12-15; answer quality is not yet reviewed.

Review checks correctness before showing cited lines for support. Score all cases, including errors. A matching action or valid citation alone cannot establish success.

### Current development baseline

We removed the external-topic veto, the quantity filter and its semantic bypass, and the topic-specific clarification table. Short questions still receive the generic prompt when the existing identifier and overlap checks allow it. Retrieval and line scoring remain unchanged. Both selectors answered six unsupported questions. For example, D035 retrieved upload types without establishing a byte threshold. The [current results](README.md#current-development-baseline) measure action selection and evidence overlap. See the [human review results](#human-review-results) for answer quality.

### Guided extraction (historical)

We tuned these rules on development questions. Decline requests about deployment state, forecasts and benchmarks. For quantities require a number next to the requested unit. For short questions ask a topic-specific clarification unless the wording supplies a concrete identifier or measurement. Prefer lines with identifiers, rule language and additional query terms. Return up to three lines. These heuristics may reject valid questions or miss unfamiliar wording.

A span is counted as touched if any cited line falls inside it. This diagnostic can overstate support for multi-line facts and miss equivalent evidence elsewhere. The original scorer and review criteria remain unchanged.

Five cases to inspect in the guided report are D001 (a path example displaced ordering), D005 (JSON body terms favored forms), D013 (alias examples displaced header conversion), D025 (a default of 100 matched instead of an upper bound) and D027 (a multipart question fell below the word overlap threshold).

### Semantic line selection

In the historical run we kept the four action and citation targets and required at least 30/44 labeled spans touched with at most four quoted lines per answer. Retrieval stayed fixed. The guided overlap check can use four lines. Declines and clarifications bypass semantic ranking. The historical run also bypassed it for explicit quantity checks.

For other answers, reuse Nomic to rank distinct lines in the five retrieved passages. Weight the full question 75% and its most similar clause 25%, using the full question alone when there are no clauses. Add 0.04 for rule wording and 0.05 for a shared number. Keep up to four lines within 0.10 of the highest score. Cache line vectors in memory during the run. We chose the weights and cutoff on development data after trying cosine alone, clause scoring and page diversity.

Review these misses in the semantic report. D005 favored form encoding over the explicit Query rule. D011 found Field usage but missed the import. D027 favored slow processing over spooled uploads. D028 lost the async callable rule when middleware timing dominated. D031 retrieved credentials settings without the wildcard restriction.

## Evidence verification

**Outcome: the verifier failed its targets, so the semantic baseline stays the default.** It remains available as an opt-in strict mode (`--model verified`, `QA_VERIFY=1`). All results are development runs on the 50 labels. See the [human review results](#human-review-results) for graded answer quality.

**Method.** [verify.py](src/fastapi_docs_qa/verify.py) keeps retrieval and the semantic candidate lines unchanged. The pinned local Qwen model lists the facts the question asks for and, for each, the evidence keys that state it, and then picks answer, clarify or decline. Code enforces the contract. Unknown keys count as no support. An answer must support every fact or it becomes a decline. A clarification is 1–300 characters. The answer text quotes the cited lines. Each row records a `verifier` trace. The prompt names no development case.

**Revisions.** We allowed two prompt revisions on development data and committed each prompt before its runs. v1 required verbatim statements, split questions into extra facts, never clarified and failed on three invented keys. v2 accepts facts that follow directly from a stated rule, keeps the user's level of detail, defines when to clarify and treats unknown keys as no support. v3 keeps one fact unless the question asks for several, accepts a deciding rule without the user's names, and clarifies instead of answering several interpretations. The revision budget is used up. No further prompt tuning on development data.

**Targets.** The same targets as the [baseline table](README.md#current-development-baseline): expected action ≥45/50, unanswerable answered ≤1/8, false declines ≤4/34, citations inside retrieved context 100%, spans touched ≥30/44.

| Run | Expected action | Unanswerable answered | False declines (evidence in top 5) | Ambiguous clarified | Spans touched | Errors | p50 / p95 |
|---|---:|---:|---:|---:|---:|---:|---:|
| [Semantic baseline](results/dev-rerank-semantic-baseline.json) | 44/50 | 6/8 | 0/34 | 8/8* | 31/44 | 0 | 0.8 / 2.2 s |
| [Verifier v1](results/dev-clause-fusion-verified-v1.json) | 29/50 | 0/8 | 11/34 (6) | 0/8 | 25/44 | 3 | 4.5 / 6.9 s |
| [v1 repeat](results/dev-clause-fusion-verified-v1-repeat.json) | 31/50 | 0/8 | 10/34 (5) | 0/8 | 26/44 | 2 | 4.5 / 6.6 s |
| [Verifier v2](results/dev-clause-fusion-verified-v2.json) | 32/50 | 0/8 | 11/34 (6) | 1/8 | 25/44 | 0 | 4.1 / 6.2 s |
| [v2 repeat](results/dev-clause-fusion-verified-v2-repeat.json) | 32/50 | 0/8 | 11/34 (6) | 1/8 | 25/44 | 0 | 4.0 / 6.1 s |
| [Verifier v3](results/dev-clause-fusion-verified-v3.json) | 33/50 | 0/8 | 10/34 (5) | 1/8 | 27/44 | 0 | 4.2 / 7.3 s |
| [v3 repeat](results/dev-clause-fusion-verified-v3-repeat.json) | 33/50 | 0/8 | 10/34 (5) | 1/8 | 27/44 | 0 | 4.3 / 10.7 s |
| [Qwen synthesis only](results/dev-clause-fusion-qwen.json) (reference, one run) | 30/50 | 0/8 | 8/34 (4) | 0/8 | 24/44 | 4 | 2.8 / 4.7 s |

\* The baseline asks one generic question for short queries. It is not a specific clarification. v3's one clarification (D049) was specific: “Do you want to prevent duplicate header values or duplicate body field values?”

v3 met the unanswerable target (0/8) and the citation target (29/29 answers cite retrieved lines, at most four lines). It missed expected action (33/50), false declines (10/34) and spans (27/44). Latency is the nearest-rank percentile over 50 questions, including retrieval, and varies with the GPU.

**Paired comparison.** On expected action, 17 questions were correct only for the baseline and 6 only for v3 (exact McNemar p = 0.035). By kind, v3 was better on unanswerable questions (8/8 against 2/8) and worse on ambiguous (1/8 against 8/8), single (17/24 against 24/24) and multi (7/10 against 10/10). Retrieval rankings were identical across all arms.

**Retrieval split.** 6 of 34 answerable questions lack full evidence in the top five (D009, D013, D025, D030, D032, D034; see [development failures](#development-failures)). v3 declined 5 of them, which may be correct behavior. The baseline answered all 6, probably without full support. The other 5 v3 false declines had the evidence retrieved and are verifier errors. Human review (M5) decides which answers are supported.

**Stability.** Each verifier prompt ran twice. v1 changed 2 of 50 actions between runs. v2 and v3 changed none. A repeat of the Qwen-only reference was stopped before it finished and left no report.

**Invalid runs.** [v2](results/dev-clause-fusion-verified-v2-ollama-stopped.json) and [v2 repeat](results/dev-clause-fusion-verified-v2-repeat-ollama-stopped.json) runs ending in `-ollama-stopped` are kept but excluded. Windows Ollama stopped mid-run, and its log showed a GPU discovery watchdog timeout.

**Next.** Improve retrieval for the six misses before more verifier work. The verifier cannot answer a question whose evidence was never retrieved.

## Human review protocol

Written before any grading. The owner grades the [semantic baseline](results/dev-rerank-semantic-baseline.json) and the first [verifier v3 run](results/dev-clause-fusion-verified-v3.json) with [review.py](src/fastapi_docs_qa/review.py). The Qwen-only reference is excluded.

`qa review packet` writes `review/m5/packet.json` with 67 items. These are answers to answerable questions (58) and clarifications of ambiguous ones (9). Identical responses are merged, but none were identical across arms. Items are shuffled with seed 20261215. Each item shows the question, kind, rubric, response and the cited source lines, without arm, timing or trace. The arm mapping and the SHA-256 of both reports and the labels are in `review/m5/key.json`. Both files are committed before grading starts.

`qa review grade` asks two questions. Is it correct? For an answer, every rubric item must hold. For a clarification, it must resolve the labeled ambiguity. Is every claim supported by its cited lines? This is asked for answers only. Judgments go to `review/m5/judgments.json`, bound to the packet's hash.

The other 33 responses are scored by rule, as in the action score. A decline succeeds only on an unanswerable question. An answer to an unanswerable question (6 baseline) or to an ambiguous one (5 v3) fails. Declines of answerable questions (10 v3) are false declines. Success for an answer requires a correct grade, a supported grade and every citation inside the retrieved passages. Success for a clarification requires a correct grade.

`qa review score` refuses incomplete grading or changed inputs. It reports, per arm, success out of 50 with a Wilson 95% interval, correct and supported counts, and success on the six retrieval misses. It adds an exact McNemar test on paired success.

**Subset (owner's choice, fixed before grading).** To cut grading time the owner grades a subset. `qa review subset` writes `review/m5/subset.json` with 31 items. These are every item of the six retrieval-miss questions (7 items) and 14 of the other 36 reviewable questions, drawn whole with seed 20261216 until at least 30 items are chosen. The draw uses only labels, rankings and the key, never a response or a judgment. `qa review grade` then asks only subset items. `qa review score` reports, per arm:

- exact rule outcomes;
- an exact census of the retrieval misses;
- the pass rate of sampled reviewable responses with a Wilson 95% interval;
- an **estimated** success out of 50 that applies that rate to the unsampled reviewable responses;
- an exact McNemar test on the 14 sampled questions.

One item (R01, the first in the packet) was graded in full mode before the subset was drawn. It lies inside the subset, and the draw does not read judgments. The packet was rebuilt only to make the key's paths relative and is byte-identical. The full 67-item review remains possible with `qa review grade --all`. The sample is small (20 baseline and 11 verifier items), so the intervals are wide.

**Limits.** There is one grader, who knows both systems. Blinding is partial: the baseline's eight clarifications share one generic text, and v3's single clarification is specific. The defaults do not change in M5. Any change waits for the design freeze.

## Human review results

The owner graded all 31 subset items on 2026-12-15 and left no notes. Scores are in [scores.json](review/m5/scores.json) and the judgments in [judgments.json](review/m5/judgments.json). These are development results from a single grader.

| | Baseline | Verifier v3 |
|---|---:|---:|
| Retrieval-miss questions passed (census) | 0/6 | 0/6 |
| Sampled reviewable responses passed | 6/14 (43%, CI 21–67%) | 6/10 (60%, CI 31–83%) |
| Sampled answers correct | 6/11 | 6/9 |
| Sampled clarifications that resolve the ambiguity | 0/3 | 0/1 |
| Exact rule-scored successes | 2 | 8 |
| **Estimated success out of 50** | **17.4** (about 13–23) | **22.4** (about 18–26) |
| Paired, sampled questions: passed only by this arm | 2 | 2 |

The ranges apply the Wilson interval of the sampled rate to the unsampled responses. They are approximate. McNemar on the 14 sampled questions gives p = 1.0.

**Findings.**
- **The action score overstated quality.** The baseline matched the expected action on 44/50 questions, but an estimated 17 of 50 responses are correct, supported and cited.
- **Answers on missing evidence are wrong.** All six baseline answers on the retrieval misses were graded incorrect. v3 declined five of them, which counts as a false decline, and answered D030 incorrectly. Neither arm can succeed there without better retrieval.
- **No clarification passed.** That includes v3's specific D049 question.
- **The estimate favors v3, but the evidence is weak.** v3 scores 22.4 against 17.4. The ranges overlap, and the paired sample shows no difference (2 against 2). Most of v3's advantage comes from declining unanswerable questions by rule.

**Post-hoc observation: the support question did not discriminate.** Every graded answer was marked supported (27/27). Both arms answer by quoting the cited lines verbatim, so “every claim supported by its cited lines?” is true by construction. Correctness carried all the signal. Future reviews of extractive answers should ask whether the cited lines answer the question, not whether they back the quoted text. The frozen protocol was not changed for this review.

**Decision.** The default stays the semantic baseline, as fixed in the protocol. Before the design freeze (M7), improve retrieval for the six misses and clarification quality. Neither arm passed a miss question or a sampled clarification.

## Retrieval follow-up: wider answer context

After M5, we tried to recover the six retrieval misses. A top-50 diagnostic placed the missing spans at these ranks: D032 at 6, D013 at 9, D009 at 13, D034 at 30, D025 at 49, and D030 outside the top 50. Complete coverage of the 34 answerable questions is 28 at k=5, 29 at k=8, 30 at k=10 and 31 at k=15. This diagnostic was run on development data.

**Candidate 1: give the semantic selector 10 passages instead of 5** (`qa answer evaluate --context-k 10`). Retrieval and the four-line limit stay unchanged. The targets were set before the run: spans touched ≥33/44, expected action ≥44/50, unanswerable answered ≤6/8, no false declines, at most four lines.

| Development run | Spans in context | Spans touched | Expected action | Unanswerable answered | False declines | Citations in context | p50 / p95 |
|---|---:|---:|---:|---:|---:|---:|---:|
| [Semantic baseline, k=5](results/dev-rerank-semantic-baseline.json) | 37/44 | 31/44 | 44/50 | 6/8 | 0 | 40/40 | 0.8 / 2.2 s |
| [Candidate 1, k=10](results/dev-clause-fusion-semantic-k10.json) | 40/44 | **25/44** | 43/50 | 7/8 | 0 | 41/41 | 0.9 / 3.1 s |

**Candidate 1 failed every target except false declines.** It touched the D013 span, but lost spans on D007, D008, D014, D015, D021, D029 and D031. 37 of 156 quoted lines came from passages 6–10 and displaced better lines. D038, an unanswerable question, changed from a decline to an answer. More context helps only if the line selector can rank it, and this one cannot. The default stays at five passages.

While running it we found that the answer summary counted citations and retrieved spans only within the first five passages. It now uses the whole answer context. Saved reports have exactly five passages, so their numbers are unchanged, and the dense replay matches all eight reports.

## Held-out results (M8)

Run once on 2026-12-15 under the [signed protocol](docs/protocol.md), on 100 owner-written cases (48 single, 20 two-fact, 16 unanswerable, 16 ambiguous) that no agent read before the run. Both arms finished without errors. The owner graded all 130 answers and clarifications in a blinded, shuffled packet (two identical responses merged); the other 68 responses were scored by rule. Source: [heldout-aggregate.json](results/heldout-aggregate.json).

| Held-out | Default | Strict | Target |
|---|---:|---:|---:|
| Human-graded success | **41/100** (0.319–0.508) | **67/100** (0.573–0.754) | primary |
| Expected action | 81/100 | 71/100 | ≥90% |
| Single / two-fact / unanswerable / ambiguous action | 47/48 · 18/20 · 4/16 · 12/16 | 37/48 · 17/20 · 16/16 · 1/16 | |
| Answers on unanswerable | 12/16 | 0/16 | ≤12.5% |
| False declines | 3/68 | 14/68 | ≤12% |
| Evidence spans touched | 51/88 | 67/88 | ≥68% |
| Citations from retrieved lines (true by construction) | 100% | 100% | 100% |
| Graded answers judged supported | 37/65 | 50/54 | |
| p50 latency | 0.37 s | 4.18 s | |

Retrieval (shared): recall@5 0.882, two-fact complete@5 17/20, both above target. Paired human success: 2 questions only the default got right, 28 only strict (exact McNemar p = 8.7×10⁻⁷; the aggregate file rounds it to 0.0).

**Findings.**
- The default scored above its development estimate (41% against about 35%, on different questions), but missed three of its seven targets. Its main failure is answering unanswerable questions.
- Strict mode won clearly. 12 points of the gap come from declining all 16 unanswerable questions; the rest come from answerable questions, where it touched more evidence spans (67 against 51 of 88). It paid with 14 false declines, ten times the latency and only one clarification of 16 ambiguous questions.
- The new support question discriminated, unlike M5's (37 of 65 default answers supported).
- Development showed no paired difference (2 against 2), but only on a 31-item subset. The held-out comparison grades every response on 100 questions.

**Decision.** As pre-registered, the reported primary result is the default's 41/100, and the default does not change on the strength of this run. Making strict mode the default is a new, post-hoc decision for the owner; it would trade latency, false declines and clarification for correctness.

**Deviations.** A summary-only bug was fixed after the run (`freeze-v2`), the owner's grades were transcribed by a local AI tool, and that tool read the set locally. See [recorded deviations](docs/protocol.md#recorded-deviations).

## v3 answer stage: targets (pre-registered)

**Where the code is.** The v3 code (`shortdev.py`, `gates.py`, `v3grid.py`, their tests and the scored-search refactor) was not merged into `main`: it changes frozen files, and the default did not change. The owner closed [closed PR #1](https://github.com/SadFrog31/fastapi-docs-qa/pull/1) unmerged and deleted its branch. The code stays recoverable at commit `c7290da` (`refs/pull/1/head`). Modules and commands named in this section refer to that commit.

Written and committed on 2026-12-16, before any candidate ran. An audit found that the dense default asks for clarification on any question with three or fewer content terms and no identifier, so "How do I upload a file?" gets the generic prompt. The 8/8 clarify score on development comes from question length: ambiguous questions are 5–9 words and answerable ones 9–23. The 35% word-overlap decline rule answered 6/8 unanswerable development questions and 12/16 held-out. The held-out results above stay as the historical record. freeze-v2 is spent.

**Measurement set.** [data/short-dev.jsonl](data/short-dev.jsonl) adds 24 short or keyword-style answerable questions (S001–S024) and 6 unanswerable ones (S025–S030), with the 8 ambiguous development questions (D043–D050) copied unchanged as controls. The agent drafted the S rows; only the owner marks them verified (`python -m fastapi_docs_qa.shortdev review`). No candidate is scored until all are verified. Both development and short-dev are used for tuning, and results are reported separately for each.

**Candidates.** At most two per change, one function each, no new dependencies:
- **F1, clarify gate** (replaces the length rule on the semantic path; BM25 guided keeps it). F1-A: clarify when no identifier is named and the top 5 passages span at least P distinct pages. F1-B: clarify when no feature is named (identifier or a query stem found in corpus headings) and the dense margin (top-1 cosine minus the top-5 mean) is below τ.
- **F2, answerability.** (a) Decline when the best line's semantic cosine is below θ, or fewer than a fraction c of query terms appear in the top passage. (b) Run the existing verifier only when (a)'s score falls inside an uncertainty band, and adopt only its decline decision. (b) uses live GPU generation and runs only with the owner's approval.

Thresholds P, τ, θ, c and the (b) band are tuned on development and short-dev. Their grids are recorded here in a separate commit before the first scored run.

| Measure | Set | Target |
|---|---|---|
| Answer action on answerable short questions | short-dev (24) | ≥20/24 (≥80%) |
| Unanswerable questions answered | dev + short-dev (14) | ≤2 |
| False declines | dev + short-dev answerable (58) | ≤6 |
| Ambiguous clarified | dev (8) | ≥6/8 |
| Development action and spans | dev.jsonl | ≥42/50 and ≥29/44 (baseline 44/50, 31/44) |
| p50 latency, CPU, with retrieval | dev | ≤1.5 s |

**Selection.** A combination becomes the candidate default only if it meets every target. If several do, pick the lowest development p50 latency. If none does, report that and keep the current default. Targets are not loosened afterwards, and any post-hoc choice is labeled post-hoc. The default changes only with an owner-approved `freeze-v3` and a recorded reason. A fresh owner-written confirmation set after freeze-v3 is a separate, later task.

### v3 grids and procedure (pre-registered)

Committed on 2026-12-16, before any scored run and before any signal value was computed on development or short-dev data. The short-dev labels were still drafts. The values are in `v3grid.py` at commit `c7290da` (closed PR #1), and the runner refuses to score a signals file collected under a different grid or changed labels.

| Threshold | Gate | Grid |
|---|---|---|
| P, distinct pages in the top 5 | F1-A | 2, 3, 4, 5 |
| τ, top-1 cosine minus top-5 mean | F1-B | 0.01, 0.02, 0.03, 0.04, 0.05, 0.075, 0.10 |
| θ, best line's full-question cosine | F2-a | 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70 |
| c, share of query terms in the top passage | F2-a | 0, 0.25, 0.34, 0.50, 0.67 |
| Cascade band around the chosen θ | F2-b | θ−0.05 to θ+0.05 (one fixed band; amended, see below) |

That gives 140 F1-A+F2-a points and 245 F1-B+F2-a points.

**Procedure.**
1. `python -m fastapi_docs_qa.v3grid collect` runs retrieval and line ranking once per question on CPU (50 development and 30 short-dev questions) and saves the signals. This needs every short-dev label verified.
2. `grid` scores every point offline with the same gate functions and the same `summarize` used for saved reports. A test checks that offline decisions equal the live `Gated` model.
3. Within each candidate, the chosen point meets every target except p50 latency (applied in step 4), then has the most correct actions (development plus short-dev), then the fewest false declines, then the fewest unanswerable questions answered, then comes first in grid order.
4. `confirm` runs each chosen point end to end through the live `Gated` model. These confirmation runs are the reported results. Their development p50 decides between candidates, as registered above. Both candidates do the same computation, so a latency difference between them is mostly timing noise.

**Amendment (2026-12-16, before any scored run).** An evaluation-integrity review of the branch found loopholes, and these changes close them. No signal had been collected and no label verified when they were made.
- The F2-b band had four possible settings and no rule for choosing between them. It is now one fixed band, θ−0.05 to θ+0.05.
- The grid applied the p50 target to `collect` timings, which are noisy and omit the gates. The grid now reports p50 without applying it, and `confirm` applies every target, including p50.
- The grid was checked only against the source file, so an edited grid could be collected under a new file name. The SHA-256 of the grid and band is now `53c48760f0cbf1032a69b54b80c556a176981a0c4acfdd135f6671bfb0949e42`. Every `v3grid` command refuses to run if they differ, and a test checks that this document records the same hash.
- `shortdev review` refuses piped input. `data/short-dev.jsonl` is on the local guard list that blocks agent file edits. Both are guardrails, not security boundaries: label verification still rests on the owner.
- New tests check that offline grid decisions equal the live model with no evidence lines, with a generation error and with fewer than five passages.

The review also noted possible bias in the agent-drafted short-dev set: every answerable question names a feature, there are no short ambiguous questions beyond the 8 development controls, and some topics overlap development questions. The owner decides on that during label review.

**F2-b, if approved.** The cascade keeps F2-a's coverage check. When that passes, it compares the best line's cosine with the band: below the band declines, above it answers, and inside it the verifier decides, with only its decline adopted. It runs only on the chosen F1 setting, and only with the owner's approval of GPU time.

### v3 results (development and short-dev, both used for tuning)

**Outcome: no candidate met the targets, so the semantic baseline stays the default.**

The owner verified all 30 short-dev rows on 2026-12-16 and changed statuses only, not questions or evidence. The SHA-256 of `data/short-dev.jsonl` is `4689b657…`. `collect` ran once on CPU over 50 development and 30 short-dev questions, with no errors. Sources: [signals](results/v3-signals.json) and [grid](results/v3-grid.json).

The table gives the range each measure took across each candidate's grid points.

| Target | Set | F1-A + F2-a (140 points) | F1-B + F2-a (245 points) |
|---|---|---:|---:|
| Short answerable answered ≥20/24 | short-dev | 9–24 | 14–24 |
| Unanswerable answered ≤2/14 | dev + short-dev | 0–13 | 0–14 |
| False declines ≤6/58 | dev + short-dev | 0–43 | 0–43 |
| Ambiguous clarified ≥6/8 | dev | 0–8 | 0 at every point |
| Development action ≥42/50 | dev | 8–34 | 9–34 |
| Development spans ≥29/44 | dev | 1–31 | 1–31 |

No point met more than three of these six targets. Development p50 in `collect` was 794 ms. It is reported but not applied, because the grid leaves latency to `confirm`. The pre-registered procedure runs `confirm` only on a point that meets every target, so neither candidate was confirmed.

**Why, from the same signals.** The clarify gate runs before any F2 gate, and F2 can only turn answers into declines. So each clarify setting caps the short-dev answers at the number of short answerable questions it leaves unclarified, whatever the F2 setting.

| F1 setting | Dev ambiguous clarified | Short answerable left unclarified | Dev answerable clarified |
|---|---:|---:|---:|
| F1-A, P=2 | 8/8 | 14/24 | 14/34 |
| F1-A, P=3 | 4/8 | 22/24 | 8/34 |
| F1-A, P=4 | 2/8 | 24/24 | 2/34 |
| F1-A, P=5 | 0/8 | 24/24 | 0/34 |
| F1-B, τ=0.01–0.05 | 0/8 | 24/24 | 0/34 |
| F1-B, τ=0.075 or 0.10 | 0/8 | 23/24 | 1/34 |

- F1-A reaches 6/8 ambiguous clarified only at P=2. There it leaves at most 14/24 short questions unclarified and clarifies 14/34 answerable development questions. The spread of pages in the top 5 does not separate short answerable questions from ambiguous ones.
- F1-B never clarified. All 8 ambiguous development questions contain a corpus heading term, so the named-feature test treats each as naming a feature. This is a post-hoc observation about the design, not a tuned fix.
- F2-b was not run. It runs after the clarify gate and can only remove answers, so no band could meet the ambiguous and short-dev targets together. No GPU time was used.

**Limitations.** The agent drafted the short-dev questions. The review flagged that every answerable question names a feature, that topics overlap development questions, and that there are no short ambiguous questions beyond the 8 development controls. The owner kept the rows unchanged. Each measure comes from one run.

**Decision.** As registered, the default stays the semantic baseline, and the targets are not loosened. The opt-in gate model (`gates.Gated`) was not merged; it is preserved in closed PR #1 at commit `c7290da`, and `main` keeps the semantic default unchanged. A new design for the clarify gate would need new targets, set before it runs.

## v4 short-question set (plan)

**Status (2026-12-16): not pursued.** The owner decided to stop and keep the semantic baseline as the default. No v4 question was written, and no target or candidate exists. `tools/check_v4.py` and the empty template `data/short-v4.jsonl` stay in the repository in case the work resumes. If it does, the plan below applies unchanged.

Agreed with the owner on 2026-12-16, before any question was written. v3 could not test a clarify gate: its 8 ambiguous controls were longer than its short answerable questions, and its answerable questions were agent drafts that a review flagged as biased. v4 fixes the measurement first. No gate design or target exists yet.

| Set | File | IDs | Ambiguous | Answerable (single) | Unanswerable |
|---|---|---|---:|---:|---:|
| Tuning | `data/short-v4.jsonl` | V001–V040 | 15 | 15 | 10 |
| Confirmation | `.private/short-v4-confirm.jsonl` | C001–C020 | 7 | 8 | 5 |

**Rules.**
- The owner writes and verifies every question and label. No agent drafts any.
- Every question is 3–8 words. Within each set, the median word counts of the three kinds differ by at most one word.
- No exact or normalized repeat of a development or short-dev question. The owner also avoids paraphrases of the spent held-out set, which no agent reads.
- About half the answerable questions name no identifier. Unanswerable topics are absent from the 24 pinned pages, or ask for deployment state, a forecast or a benchmark.
- The confirmation split is written at the same sitting and stays in `.private/`. No agent reads it until the final run of a chosen candidate. Until then only the owner runs `check-confirm`, which prints IDs and counts, never question text.

**Tooling.** [tools/check_v4.py](tools/check_v4.py) writes empty templates and reports counts, word lengths, duplicates and verification status. It reuses the frozen validator unchanged. It is evaluation tooling, not answering code, and sits outside the freeze patterns, so adding it needs no re-freeze. Any candidate that changes answering code still needs an owner-approved `freeze-v3` before it becomes the default.

**Order.**
1. The owner writes both sets.
2. `ready` passes, and the tuning set is committed.
3. v4 targets and candidates are committed.
4. Tuning runs.
5. One confirmation run of the chosen candidate.

## Service behavior

Load the pinned context index once per process. A single worker owns SQLite and the model cache. Startup fails on missing or changed pages or unavailable required weights. The service never fetches pages. `GET /health` checks the event loop. `GET /ready` reports the loaded engine and documentation revision, including while busy.

Both POST routes accept a trimmed question of 1–512 characters. Search allows an integer k from 1 to 100 and defaults to 5. Answers always retrieve five. Declines and clarifications return 200 without citations.

Errors include `error.code` and `error.message`. Invalid encoding returns 400. Invalid JSON, fields and ranges return 422. Internal failures return 500 without exception details. Concurrent work receives 503 with `Retry-After: 1`. After 30 seconds the caller receives 504 and the worker remains reserved until completion.

## Web interface

The existing service serves the app and returns a `sources` array alongside citations and links in the same order. Each preview carries the cleaned passage and a zero-based `line_index` for the cited line. A second search could return different passages. The browser renders questions and excerpts as text with limited inline formatting. Chat history stays in the tab and the API receives only the current question.

## Feedback

Store one SQLite row per rated response with the request ID, revision, engine, action, cited ranges, rating, optional category and update time. The server supplies the context. Questions and generated text stay out of the database. Review repeated source references as possible issues. Voluntary ratings are subject to selection bias and cannot establish answer accuracy.
