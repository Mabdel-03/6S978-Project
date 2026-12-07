# Front page draft (≤ 400 words in the body below; figure: benchmark/figures/fig_capability_vs_use.pdf)

**Can read, won't use: language models discard evidence they can read once they recognise a name**

**Question.** Given both evidence and a label, which does a model reason from? Scientific assistants assume
that data in the prompt is data the model uses. Accuracy cannot test this: a model that
recognises the label scores the same as one that reads the data.

**Setting.** Models infer a drug's mechanism, or a knocked-down gene's complex, from a gene-expression signature.
We can (1) *verify the evidence suffices*: a class is kept only if a label-free nearest-neighbour vote
recovers it (11 of 133 LINCS mechanisms pass); and (2) *pull evidence and label apart*: hide, show or falsify the
name; scramble, flip or dilute the genes; give correct or wrong references. 386 perturbations × 18 conditions
(7,142 items) from 4 sources, including 2026 data that postdate training.

[FIGURE: capability vs use, 8 models, LINCS and THP-1.]

**Findings** (evidence-sufficient items):
1. **Frontier models can read the data**: 0.68–0.80 accuracy with the name hidden (Qwen3 8–32B: 0.23–0.40).
2. **Shown a false name, they follow it 88–95% of the time** (98–100% on 2026 data), even on drugs they read
   correctly without it (Opus 94%). The evidence discarded grows with capability.
3. **More evidence never overrules the name.** Diluting the signature drops Opus's name-hidden accuracy from 0.83
   to 0.49, yet with a false name the true class stays at 0.01–0.17 at every strength.
4. **They defer to names they know, not to labels.** A made-up code asserting the same false class is followed
   far less (Sonnet 0.20 vs 0.91). Qwen copies any label (0.89–0.99).
5. **They notice, then defer.** Opus's answer flags the mismatch in nearly every case it doubts the name, and
   still follows the name 95% of the time.

**What helps.** Stating labels are unreliable, answering blind first or counterfactual reasoning barely help.
Worked examples with mislabelled drugs cut following to 0.19–0.35 for frontier models while keeping
true-name accuracy at 0.93–0.99; calling the name "unverified" nearly matches. Fifty RL steps halve Qwen3-8B's
deference, transferring to unseen 2026 data; name-free training ignores names instead.

**Why it matters as models improve.** Stronger models recognise more names, so accuracy-only evaluation
increasingly overstates evidence use. Our controls (sufficiency filter, name × evidence
cross) transfer to any domain with checkable evidence.

**Limits.** No model reads knockdown signatures, so drugs carry the claim; 53–139 queries per source; one sample
per API model; the prompt admits a "what is this drug's
annotated mechanism" reading.
