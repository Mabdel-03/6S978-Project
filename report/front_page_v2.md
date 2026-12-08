# Front page v2 (≤ 400 words in the body below; figure: benchmark/figures/fig_capability_vs_use.pdf)

**Can read, won't use: language models discard evidence they can read once they recognise a name**

**Need.** Labels in biology are often wrong: 46% of checked public expression datasets contain mislabelled samples.
Models now infer mechanism from perturbation data, but benchmarks show or hide the name, so accuracy cannot
separate reading the data from recognising the label.

**Setting.** Models infer a drug's mechanism from its expression signature, named truly, falsely or not at all: 386
perturbations from 4 sources, including post-training 2026 data.

**Soundness.** Every scored item is solvable from the evidence: a label-free nearest-neighbour vote recovers its
expert-curated class (11 of 133 LINCS mechanisms). The filter replicates out of sample and transfers from THP-1 to
LINCS at 0.82 (chance 0.25); scrambled signatures give chance.

[FIGURE: capability vs use, 8 models, LINCS and THP-1.]

**Findings** (evidence-sufficient drug items):
1. **Capability ≠ use.** Frontier models read signatures (0.68–0.80, name hidden), yet follow a false name 88–95%
   of the time (98–100% on 2026 data), even on drugs they read correctly (Opus 94%).
2. **Stronger models defer more, to names they know.** Discarded evidence grows with capability. A made-up code
   asserting the same class is followed far less (Sonnet 0.20 vs 0.91); Qwen copies any label.
3. **They notice, then defer.** Opus flags the mismatch nearly whenever it doubts the name, yet follows it 95% of
   the time. More evidence never overrules the name.
4. **Methods that work elsewhere don't fix it.** Scale improves reading, not checking. Warnings and blind-first
   answering barely help; instructions and worked examples cut following to 0.19–0.35, not zero. Sonnet rarely runs
   a Python tool under a false name. RLM sub-calls change nothing; an RLM-post-trained model delegates name-blind
   readings yet defers as before.
5. **What helps, for models willing to act.** RL on conflicting labels halves Qwen3-8B's deference on drugs it
   reads and transfers to 2026 data. A forced name-blind reading cuts gpt-oss-120b's following from 0.29 to 0.17.
   Sonnet overrides a correct one 72% of the time ("This overrides the library match and is a judgement call").

**Why it matters as models improve.** Stronger models recognise more names, so accuracy-only evaluation
increasingly overstates evidence use, and supplying evidence helps only models willing to act on it. Our controls
transfer to any domain with checkable evidence.

**Limits.** Knockdown names leak their class (control track); 53–139 queries per source; one sample per API model;
tool and RLM arms are single runs; the prompt admits an "annotated mechanism" reading.

---
Word count: 398 words (title through Limits; excluding this header line, the figure placeholder and this line; counted with Python `str.split`, so ranges like 0.19–0.35 count as one word).
