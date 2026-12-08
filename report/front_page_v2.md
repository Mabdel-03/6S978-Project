# Front page v2 (≤ 400 words in the body below; figures: benchmark/figures/fig_gene_v2.png, and fig_capability_vs_use.pdf for drugs)

**Evidence or label? Language models answer perturbation questions from the stated name**

**Need.** Labels in biology are often wrong: 46% of checked public expression datasets contain mislabelled samples.
Models now infer function from perturbation data, but benchmarks show or hide the name, so accuracy cannot
separate reading the data from recognising the label.

**Setting.** From an expression signature, models infer what a CRISPRi knockdown disrupted (Perturb-seq) or a
drug's mechanism (LINCS; 2026 THP-1 data), with the name withheld, true or false.

**Soundness.** The evidence suffices: a label-free nearest-neighbour vote recovers the class (genes 0.83/0.84,
chance 0.10; every scored drug item), held-out halves replicate, and shuffled labels pass no class. Gene signatures are
masked of all class genes. We found and controlled a confound: the original knockdown question ("which complex
does the gene belong to?") invites a lookup. A data-anchored rewording cut gpt-oss's following of a false
gene name from 0.93 to 0.43 with a Python tool; drugs barely moved (0.80 to 0.75 without one).

[FIGURE: gene track v2, reading vs following, 4 models.]

**Findings.**
1. **Genes: whatever label the model can place decides the answer.** With the name withheld, Qwen3 8–32B and
   gpt-oss-120b score 0.18–0.26; with labelled references, 0.77–0.82. A known false gene name is followed
   0.56–0.70 of the time; unknown symbols and bare codes change nothing.
2. **The deference is to the stated label, not gene biology.** A made-up code annotated as a given class is
   followed 0.70–0.90 of the time.
3. **A tool helps when used.** With Python over the references, gpt-oss reads masked signatures at 0.86 and follows
   a false gene name 0.12 (0.04 when it ran code).
4. **Drugs: capability ≠ use.** Frontier models read drug signatures (0.68–0.80, name hidden) yet follow a false
   name 88–95% of the time (98–100% on 2026 data), even on drugs they read correctly (no tools; original
   wording, not re-checked for frontier models).
5. **More data and specialist models don't fix it.** Given the raw data as files, gpt-oss follows false drug names
   more (0.29 to 0.46): it looks up the named compound to confirm the label. No biology-specialised model
   (C2S-Scale, TxGemma) beats its own base. Prompting cuts following to 0.19–0.35, not zero.

**Why it matters.** Accuracy-only evaluation cannot tell reading from recognising, and supplying evidence helps
only models that act on it.

**Limits.** gpt-oss tool, RLM and wording arms are single runs; one sample per API model; frontier models not run
on genes; 6/16 pre-registered gene pathways confirmed.

---
Word count: 399 words (title through Limits; excluding the header line, the figure placeholder and this line; counted with `wc -w`, so ranges like 0.19–0.35 count as one word).
