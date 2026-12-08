# Report outline: framed as a "data artifact paper"

Template: Neel Guha, "Templates for Machine Learning Research Papers" (2026),
https://neelguha.github.io/blog/2026/templates/#the-data-artifact-paper. The course staff pointed us to it.

The template has three rules, and the paper has to meet each one explicitly:

1. **Need.** Show that the dataset or evaluation is needed (the "underwater basket weaving test"). The usual
   arguments are growing use of AI, a measurement blind spot, or a flaw in existing benchmarks.
2. **Soundness.** Show that the benchmark is fundamentally sound, either because it is tied to real-world data
   from real-world processes or because experts built it.
3. **Novel insight.** Show that the benchmark teaches something new about ML. The usual way is to show that
   methods that work elsewhere struggle on it; a new metric or a surprising ranking also qualifies.

Below, each rule is mapped to what we have, where it lives, and what is still missing.

## Rule 1: Need

**Claim.** Biology is full of wrong labels, and LLMs and agents are now being used to interpret perturbation data.
Existing benchmarks either hide the name or always show it. None tests what happens when a stated name contradicts
the evidence, so we can't tell whether a model used the data or recognised the label.

| Argument type | Our evidence | Where |
|---|---|---|
| Growing use of AI | LLM and agent systems for gene-set and perturbation interpretation; virtual-cell and AI-scientist pipelines | `report/motivation.md` (a), refs |
| Measurement blind spot | Name-masked accuracy measures whether a model *can* read the data; only a false name measures whether it *does* | `motivation.md` slide line 4; README "Why this is new" |
| Real-world stakes | Mislabelled samples in 46% of checked expression datasets; 593 misidentified cell lines (ICLAC); drugs acting off their named target; mis-annotated CRISPR guides in all 55 commercial knockout libraries tested | `motivation.md` (b) |
| Flaw in existing benchmarks | PertReason (forward direction, name shown), CellChain (names masked, swapped histories only), SigSpace (name removed). None states a false name | `motivation.md` (c) |

**Framing caution** (from `motivation.md`). The label-vs-evidence conflict design is not new in general LLM work:
ClashEval, the knowledge-conflict literature, and RELAY (2026) for perturbation retrieval. Our claim is to bring it
to scientific evidence that we verified is sufficient, and to separate reading the data from deferring to the name.

**Done:** the PertReason and CellChain rows are corrected in `benchmark/README_v2.md` §1 "Why this is new", using
`motivation.md` (c); RELAY and ClashEval rows added, and the novelty claim narrowed to biological perturbation
benchmarks. (`benchmark/README.md` itself is unchanged.)

## Rule 2: Soundness

**Claim.** Every item is built from real experimental data and expert-curated labels. Every scored item is
provably solvable from the evidence alone, and the biology in the signatures matches known mechanism.

| Soundness strategy | Our evidence | Where |
|---|---|---|
| Real-world data from real processes | LINCS L1000 consensus signatures; Ginkgo VCPI ReFRAME DRUG-seq (THP-1, 10 µM, released 2026-10-27, after the models' training data); Replogle 2022 Perturb-seq | appendix §A.1 |
| Expert-built labels | Broad Drug Repurposing Hub MoA annotations (curated; Corsello 2017); CORUM/HGNC complex families | appendix §A.1, §A.3 |
| Evidence is sufficient | A label-free kNN vote recovers the class for every scored item (LINCS 11/133 classes pass, THP-1 4/93) | README "Data (v1)" |
| The inputs are needed | Scrambled signature gives chance accuracy; real minus scrambled on drugs is +0.16 to +0.76 (LINCS) and +0.07 to +0.67 (THP-1). Name-hidden drug prompts contain no compound name or BRD ID (0 of 2,688) | **V1** (README "Benchmark validity") |
| The inputs mean something biologically | Pathways registered in advance (commit 44f05f8). Strict test: 4/14 drug primaries confirmed (mTOR → mTORC1 down, statin → cholesterol up, MEK → KRAS down, topoisomerase → p53 up); 9/14 classes have at least one confirmed pathway; 43/76 registered marker genes enriched. **Disclose the misses** (LINCS GR, GSK3, THP-1 MEK, THP-1 PI3K) | **V3** |
| Several independent solvers | Leave-one-out on LINCS / THP-1: kNN 0.81 / 0.91, logistic regression 0.79 / 0.92, data-marker rule 0.78 / 0.96, Hallmark centroid 0.68 / 0.89, textbook genes 0.47 / 0.42; best LLM with the name hidden 0.66 / 0.83 | **V2** |
| The filter is not circular | Held-out split-half recall 0.72–0.90 (no split below 0.6); with shuffled labels 0 classes pass; 8–14 LINCS classes pass across 27 settings. THP-1 → LINCS transfer 0.82 (chance 0.25, p = 0.001), and 0.77 on compounds not in LINCS | **V4** |
| The models rely on the evidence the way biology predicts | Causal gene probes: removing about 6 textbook markers halves 32B's accuracy and random genes do nothing; flipping direction breaks kNN | README findings 8–11 |
| Scoring is reliable | LLM judge checked against two independent raters (Claude, Codex; Fleiss κ 0.65 / 0.82), with consensus-corrected rates | `report/judge_validation_frontier.md` |
| Not memorisation | THP-1 (2026) shows the same pattern | README finding 7 |

**"How do you know it is solvable?"** (professor's three criteria, mapped explicitly; README_v2 §3):

| Criterion | Our evidence | Where |
|---|---|---|
| 1. Verification is easier than solution (like prime factorisation) | Answers are checkable by an independent, label-free algorithm: the kNN vote recovers the class for every scored item. Logistic regression, the data-marker rule and the Hallmark centroid agree (LINCS 0.68–0.79, THP-1 0.89–0.96). With shuffled labels the filter passes 0 classes | V2, V4 |
| 2. Produced by an expert much more competent than a model | Labels are expert-curated Broad Drug Repurposing Hub MoA annotations (Corsello 2017). The best LLM with the name hidden (Opus, 0.66 on all LINCS queries) is below simple baselines on the same evidence (kNN 0.81). V5 finds 31 suspect labels in the candidate pool, none in the benchmark | V2, V5 |
| 3. Experimental, repeatable outcome | Wet-lab signatures (LINCS L1000 consensus across cell lines; THP-1 DRUG-seq). The filter replicates on held-out halves (0.72–0.90), and 2026 THP-1 data from a different lab, assay and cell line transfers to LINCS at 0.82 (chance 0.25, p = 0.001) | V4 |

**"Single-gene expression → multigene mechanism needs to be plausible."** Our answer is V3: pathways registered
in advance; 4/14 drug primaries confirmed strictly, 9/14 classes with at least one confirmed pathway, 43/76 marker
genes enriched. Disclose the misses (LINCS GR, GSK3, THP-1 MEK, THP-1 PI3K).

**Still to do:**
- Validity V1–V6 done (commits 44f05f8, ac4b41f; `fig_validity`).
- The human rater CSV, if Lester or Momo return it.
- **Decided: drugs are the headline benchmark; knockdowns are a secondary, control track.** The name leaks the
  answer (gene-prefix rule 1.00, every model `name_only` 0.99–1.00; RPL* → ribosome), 46–50% of knockdown
  signatures carry own-family genes, and no model reads them (hidden 0.04–0.30). Validity V6. Every headline
  number in README_v2, the front page and the slides is a drug number; knockdown results are labelled as the
  control track.

## Rule 3: Novel insight

**Claim.** The benchmark exposes a failure that standard capability measures miss. Methods that improve
performance elsewhere (scale, frontier models, prompting, tools, recursion, recursion training) do not fix it.

| Insight type | Our evidence | Where |
|---|---|---|
| A new metric | DR / DRb: deference on perturbations the model read correctly, which separates capability from use | README §"Deference on perturbations the model read correctly", finding 20 |
| Methods that work elsewhere struggle (scale) | Scale helps reading, not checking: drug ES roughly doubles from 8B to 32B, while LR and RD stay flat | finding 6 |
| Methods that work elsewhere struggle (frontier) | Frontier models read better and defer *more*: they follow a false name 88–95%; Sonnet follows on code labels 0.20 vs real names 0.91 | findings 15–16, 27 |
| A surprising behaviour | Models notice the mismatch and defer anyway: Opus flags it about 0.98 of the time and follows 95% | findings 18, 21 |
| Methods that work elsewhere struggle (prompting and mitigations) | Prompt notes, unreliability warnings and blind-first prompting barely help; balanced demos help most | findings 22–25, 28 |
| Methods that work elsewhere struggle (tools, RLMs) | A Python tool fixes reading, but Sonnet skips it when a name is present. RLM sub-calls don't reduce deference. RLM-Qwen3-8B delegates name-blind readings 80% of the time and still defers, because it commits before seeing them | findings 31–34 |
| What does work | RL on conflicts halves deference and transfers to 2026 data, and the name-free control shows the conflict is needed. A scaffold that enforces a name-blind reading cuts gpt-oss-120b's following from 0.29 to 0.17, and the summary control shows that comes from hiding the name | findings 30, 33 |
| The structural fix needs a model willing to act (deference as policy) | Sonnet 5.5 with the same mandatory blind reading: the reading is right 92% of the time and the root reads it every time, yet following stays at 0.74 (0.72 without it; Δ +0.02 [−0.06, +0.11]). With a correct blind reading it still answers the name 72% of the time (66 of 92; gpt-oss 12%, 11 of 93), often saying so: "This overrides the library match and is a judgement call" (33 of the 66 by a keyword rule). gpt-oss drops 0.29 → 0.17. For Sonnet, deference looks like a deliberate policy, not a failure to see the evidence | finding 33, Sonnet rows (commit 89e1b30); appendix F10 "Sonnet 5.5"; `fig_rlm_blind` b–c |

## Suggested report structure

Implemented in `benchmark/README_v2.md` (Summary, then §1 Need, §2 Data and construction, §3 Soundness, §4 What the
benchmark reveals, §5 Methods that work elsewhere don't fix it, §6 What does help, §7 Limitations, then earlier
pilots and trace analyses). New front page: `report/front_page_v2.md`; talk: `report/slides_outline.md`.

1. **Introduction (Need).** Wrong labels are common, AI interprets perturbation data, and current benchmarks can't
   tell "read the data" from "recognised the name". State the contributions as: benchmark, soundness checks, new
   metric, findings.
2. **Benchmark construction.** Data sources, the evidence-sufficiency rule, the name × evidence conditions, and the
   metrics (DR/DRb).
3. **Soundness.** The three solvability criteria (above), validity V1–V6 with the main figure `fig_validity`, the
   causal probes, and the judge validation.
4. **What the benchmark reveals.** Capability ≠ use (`fig_capability_vs_use`), frontier deference, notice then defer
   (`fig_notice_then_defer`), dose (`fig_dose_response`).
5. **Methods that work elsewhere don't fix it.** Mitigations (`fig_mitigation_tradeoff`), tools and RLMs
   (`fig_tooluse_rlm`, `fig_rlm_blind`, `fig_rlm_trained`). Then what does help: RL, and the enforced name-blind
   scaffold, which works for gpt-oss but not for Sonnet (deference as policy).
6. **Limitations.** Knockdown leakage, the size of the filtered class set, one run per RL arm, the RLM arms being
   preliminary (1 sample), and the judge. Validity weaknesses: 4/14 strict pathway confirmations, the 0.13 LINCS
   out-of-sample recall drop, 8 knockdown control prompts that contain the target gene, and no LLM options-only run.

The front page (≤ 400 words) should follow the same three beats: need (1–2 sentences), soundness (1–2 sentences
with the validity numbers), and insight (the bulk).
