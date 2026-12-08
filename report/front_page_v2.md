# Front page v2 (≤ 400 words in the body below; figures: benchmark/figures/fig_gene_v2.png and fig_gene_v2_frontier.png for genes, fig_capability_vs_use.pdf for drugs)

**The data decide, the models don't read them: LLMs answer perturbation questions from the stated label**

**Need.** Labels in biology are often wrong: 46% of checked public expression datasets contain mislabelled samples.
Benchmarks show or hide the name, so accuracy cannot separate reading the data from recognising the label.

**Setting.** From an expression signature, models infer what a CRISPRi knockdown disrupted (Perturb-seq) or a
drug's mechanism (LINCS; 2026 THP-1 data), with the name withheld, true or false.

**Soundness.** The data, not the name, determine the answer: a label-free nearest-neighbour vote recovers the
class (genes 0.83/0.84 vs about 0.6 from the symbol alone, chance 0.10; every scored drug item), held-out halves
replicate, and shuffled labels pass no class. Signatures are masked of all class genes. A confound, now controlled:
the knockdown question ("which complex does the gene belong to?") invited a lookup; dropping "belong to" cut
gpt-oss's false-name following with a Python tool from 0.93 to 0.48.

[FIGURE: gene track v2, reading vs following, open and frontier models.]

**Findings.**
1. **Genes: whatever label the model can place decides the answer.** Name withheld, Qwen3 8–32B and gpt-oss-120b
   score 0.18–0.26 (0.77–0.82 with labelled references). They follow a known false gene name 0.56–0.70 and a
   made-up code annotated with a false class 0.70–0.90.
2. **More capable models defer more.** On 100 knockdowns, Sonnet 5.5, GPT-6.2-sol and Gemini 3.8 Flash read
   barely better than open models (0.34–0.36 vs 0.17–0.29, name withheld) but follow a known false gene name
   0.95–0.96 (open 0.56–0.69), even on knockdowns they read correctly.
3. **A tool helps only if used.** With Python over the references, gpt-oss reads at 0.84 and follows a false gene
   name 0.13 (3 samples). Sonnet reads at 0.87 but runs code on only 17% of false-name queries (81% name
   withheld) and follows the name 0.87.
4. **Drugs: capability ≠ use.** Without tools, frontier models read drug signatures (0.68–0.80, name hidden) yet
   follow a false name 88–95% of the time (98–100% on 2026 data), even when read correctly; rewording changes
   nothing.
5. **Other fixes fail.** Raw data as files raise gpt-oss's drug following (0.29 to 0.46); no
   biology-specialised model beats its base; prompting cuts following to 0.19–0.35, not zero.

**Why it matters.** Supplying evidence helps only models that act on it.

**Limits.** Mostly one sample per API model; RLM, wording and Sonnet tool arms are single runs on 100 queries;
Sonnet chose when to run code, so code-use splits are not causal; 6/16 pre-registered gene pathways confirmed.

---
Word count: 398 words (title through Limits; excluding the header line, the figure placeholder and this line; counted with `wc -w`, so ranges like 0.19–0.35 count as one word).
