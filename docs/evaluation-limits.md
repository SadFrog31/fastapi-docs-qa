# Evaluation limits

Facts only; sources in brackets.

- One grader: the owner, who knows both systems. [docs/protocol.md "One grader"; README.md "One grader"]
- Blinding is partial: the baseline's generic clarifications are recognizable. [docs/protocol.md "Partial blinding"]
- Held-out grades were transcribed by a local AI tool from the owner's answers, and the transcription was not checked independently. [docs/protocol.md "Grade entry"; README.md]
- The 100-question held-out set ran once and is spent for clean reuse; intervals are about ±10 points. [README.md; DECISIONS.md "Run once on 2026-12-15"]
- Retrieval, line selection and the verifier prompt were tuned on the 50 development questions, so development numbers are optimistic. [docs/protocol.md; README.md]
- Development and held-out results are reported in separate sections; the one live question (2026-12-15) was not quality-reviewed. [README.md results sections; DECISIONS.md "One live question"]
- The corpus is the FastAPI 0.115.12 tutorial only; nothing is claimed beyond it. [DECISIONS.md "Corpus"]
- `tools/paired_interval.py` gives a Newcombe interval for the published paired counts. It is supplementary and never a decision criterion. [results/heldout-aggregate.json; docs/protocol.md]
