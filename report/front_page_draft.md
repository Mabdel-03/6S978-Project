# Front page draft (≤ 400 words; figure: benchmark/figures/fig_capability_vs_use.pdf;
second figure if space allows: fig_notice_then_defer.pdf)

**Can read, won't use: language models discard evidence they can read once a label is present**

**Question.** Given both evidence and a label, which does a model reason from? Retrieval, tool use and
scientific assistants assume that data in the prompt is data the model uses. Accuracy cannot test this: a model
that recognises the label scores the same as one that reads the data.

**Setting.** We infer a drug's mechanism, or a knocked-down gene's complex, from its gene-expression signature.
Here, unlike most domains, we can:
1. *Verify that the evidence suffices.* We keep a class only if a label-free nearest-neighbour vote on the
   signatures recovers it; only 11 of 133 LINCS mechanisms pass.
2. *Pull evidence and label apart:* hide, show or falsify the name; scramble, flip or edit the genes; give
   correct or wrong references.

386 query perturbations × 18 conditions, plus a cross-cell condition for the 194 knockdowns (7,142 items), from 4
sources, including 2026 data that postdate training. Every edited item carries the kNN vote as the evidence-ideal answer.

[FIGURE: capability vs use. Blue: accuracy with the identity hidden. Orange: accuracy with a false name. 8 models,
LINCS and THP-1.]

**Findings** (evidence-sufficient items):
1. **Frontier models can read the data.** With the identity hidden they score 0.68–0.80 on LINCS, vs 0.23–0.40
   for Qwen3 8–32B. They also read direction: swapping up and down drops them to 0.05–0.22.
2. **Shown a false name, they follow it 88–95% of the time** (98–100% on the 2026 data), more often than Qwen
   (59–65%; unconditional rates on LINCS, whereas Qwen's 79–92% elsewhere is LR, conditional on knowing the false
   name). The readable evidence they discard grows with capability: 0.15–0.32 for Qwen, 0.56–0.76 for frontier
   models.
3. **The deference is specific to identity.** The same models reject wrong retrieved references (Opus copies 17%), yet side with a false name over correct references 65–95% of the time.
4. **They notice, and defer anyway.** Opus's reasoning doubts the false name 38% of the time (2% for true names),
   and its answer flags the mismatch 46% of the time. Yet when it doubts the name, it still follows it 95% of the
   time; when it doubts a reference, only 13%. Qwen rarely notices.

**Why it lasts.** Stronger models know more labels, so accuracy-only evaluation increasingly overstates evidence
use; the gap we measure *widens* with capability. The controls (sufficiency filter, name × evidence cross,
kNN reference on every edit) transfer to any domain with checkable evidence.

**Limits.** No model reads knockdown signatures, so drugs carry the claim; 53–139 queries per source; one
sample per API model.
