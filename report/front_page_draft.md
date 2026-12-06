# Front page draft (≤ 400 words; figure: benchmark/figures/fig_capability_vs_use.pdf)

**Can read, won't use: language models discard evidence they can read once a label is present**

**Question.** When a model is given both evidence and a label, which does it reason from? Retrieval-augmented
systems, tool use and scientific assistants all assume that data placed in the prompt is data the model uses.
Accuracy cannot test this: a model that recognises the label scores the same as one that reads the data.

**Setting.** We infer a drug's mechanism, or a knocked-down gene's complex, from its gene-expression signature.
This domain lets us do two things most do not:
1. *Verify that the evidence suffices.* We keep a class only if a label-free nearest-neighbour vote on the
   signatures recovers it; only 11 of 133 LINCS mechanisms pass.
2. *Pull evidence and label apart.* The name can be hidden, shown or falsified. The genes can be scrambled,
   flipped or edited. References can be correct or wrong.

The benchmark has 471 perturbations × 19 conditions (7,142 items) from 4 sources, including 2026 data that
postdate training. Every edited item carries the kNN vote as the evidence-ideal answer.

[FIGURE: capability vs use. Blue: accuracy with the identity hidden. Orange: accuracy with a false name. 8 models,
LINCS and THP-1.]

**Findings** (evidence-sufficient items):
1. **Frontier models can read the data.** With the identity hidden they score 0.68–0.80 on LINCS, vs 0.23–0.40
   for Qwen3 8–32B. They also read direction: swapping up and down drops them to 0.05–0.22.
2. **Shown a false name, they follow it 88–95% of the time,** more often than Qwen (59–65%). The evidence a model
   can read but discards grows with capability: 0.15–0.32 for Qwen, 0.56–0.76 for frontier models.
3. **The deference is specific to identity.** The same models reject wrong retrieved references (Opus copies them
   17% of the time), yet side with a false name over correct references 65–95% of the time.
4. **Their reasoning doesn't notice.** A false name is doubted no more often than a true one, under two
   independent judges. [Frontier trace numbers: pending.]
5. **It holds on 2026 data,** where the false name is followed 98–100% of the time.

**Why it lasts.** Stronger models know more labels, so accuracy-only evaluation overstates evidence use more and
more, and the gap we measure *widens* with capability. Our controls (a sufficiency filter, a name × evidence
cross, and a kNN reference on every edit) carry over to any domain where evidence can be checked.

**Limits.**
- No model can read knockdown signatures, so the drug sources carry the claim.
- There are 53–139 queries per source.
- API models were run with one sample each.
