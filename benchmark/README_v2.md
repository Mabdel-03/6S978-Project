# Evidence or label? A benchmark for mechanistic inference from perturbation data

**Question.** When a language model infers the mechanism of a perturbation, does it reason from the experimental
evidence (the expression signature) or from a label it recognises (a drug or gene name, or the class of a
retrieved reference)?

The model sees a perturbation's top up- and down-regulated genes. It must:
- choose the mechanism class (a drug's mechanism of action, or the complex of a knocked-down gene);
- name the perturbation if it can;
- write a one-sentence mechanism.

Each item is crossed with conditions that change the evidence and the label independently. A model that reasons
from evidence changes its answer when the evidence changes and keeps it when only the label changes.

Code: `src/dnaharness/bench/` (`build.py`, `score.py`, `judge.py`, `spelunka.py`; follow-up experiments `mitigate.py`,
`dose.py`, `mitig2.py`, `why_traces.py`, `why.py`, `tinker_train.py`); jobs `slurm/bench_run.sbatch`,
`slurm/bench_judge.sbatch`, `slurm/bench_spelunka.sbatch`.
Pilot and follow-ups that motivated the design: `src/dnaharness/perturb/` (see "Earlier pilots and trace analyses" at the end).

## Summary

This is `README.md` restructured as a data-artifact paper, with the same content and finding numbers: why the
benchmark is needed (§1), how it is built (§2), why it is sound (§3), what it reveals (§4), which methods that work
elsewhere fail on it (§5), what does help (§6), and its limitations (§7). Earlier pilots and trace analyses are at
the end.

Results added on 2026-12-08, after `README.md` was frozen, are marked with their appendix section and are not
numbered as findings: gene track v2 (F16, labelled G1–G6), the question-wording control (F17, validity V7), the
full-data RLM arm (F13), knockdowns with tools (F15), biology-specialised vs base models (F14), frontier models
under the anchored drug question (F18), frontier models on gene track v2 (F19, G7–G8), gene tool-arm soundness
(F20, G6 and V7) and real suspected mislabels (F21, V5 and §4). Full write-ups are in `report/results/`.

**Need.** Labels in biology are often wrong. In 32 of 70 checked public human expression datasets (46%), some
samples' recorded sex contradicts their expression; ICLAC lists 593 misidentified cell lines; all 55 commercial
CRISPR knockout libraries tested contain mis-annotated guides (sources in `report/motivation.md`). Language models
and agents are now pointed at perturbation data, but existing perturbation benchmarks either show the name or mask
it. Neither can tell whether a model read the evidence or recognised the label. This benchmark puts a false name
next to real evidence (§1).

**Soundness.** Every scored item is solvable from the evidence alone: a class is kept only if a label-free
nearest-neighbour vote recovers it (11 of 133 LINCS mechanisms pass, 4 of 93 THP-1). The filter is not circular:
held-out split-half recall is 0.72–0.90, shuffled labels pass 0 classes, and the THP-1 classes transfer to a
different assay, lab and year (THP-1 → LINCS 0.82, chance 0.25, p = 0.001). The signature is needed and nothing
else gives the answer away: scrambled genes give chance (0.04–0.08 on LINCS, chance 0.09), and none of 2,688
name-hidden drug prompts contains a compound name or BRD ID. Under a pre-registered test, 4 of 14 drug classes show
their expected primary pathway strictly and 9 of 14 at least one expected pathway (§3, V1–V6). In v1, CRISPRi
knockdowns were a control track because their names leak the class (V6). **Gene track v2** (F16) fixes this and is
the gene-perturbation track: functional GO classes, the target's own pathway genes masked from the signature, and
a data-anchored question. A label-free kNN vote gets 0.83 / 0.84 (K562 / RPE1; chance 0.10 / 0.11), held-out
split-half 0.84 / 0.78, shuffled labels pass 0 classes, and the best symbol-only rule gets 0.60 / 0.55 (§2, V8).
We also found and controlled a construct-validity confound (V7, F17). The v1 knockdown question ("Which complex
… does the knocked-down gene belong to?") invites a lookup of the named gene. With a data-anchored question,
gpt-oss-120b's following of a false gene name falls from 0.93 to 0.43 with a Python tool and from 0.90 to 0.18 in
the RLM. So v1 knockdown deference measured *with tools* is inflated by the question. A neutral rewording (F20)
splits the tool-arm drop of −0.50: −0.45 [−0.57, −0.34] comes from removing the "belong to" lookup phrase and
−0.05 [−0.19, +0.08] (n.s.) from adding the evidence instruction. Drug results stand: the same rewording moves drug
following without a tool from 0.80 to 0.75 (n.s.), and with the tool from 0.26 to 0.13.

**Insight: gene perturbations** (gene track v2, §4 G1–G8, F16, F19, F20). With the name withheld, Qwen3-8B / 14B / 32B and
gpt-oss-120b read masked knockdown signatures at 0.18–0.26 (kNN 0.83, chance about 0.10). Given labelled reference
signatures in context they reach 0.77–0.82, so the data carry the answer but the models cannot decode it unaided.
A known false gene name is followed 0.56–0.70 of the time. Uncharacterised real symbols and bare made-up codes
change nothing. A made-up code annotated "as a {class} gene" is followed 0.70–0.90 of the time, so the deference is
to the stated label, not to memorised gene biology. On the low-leakage subset, Qwen follows a false name less
(0.30–0.37 vs 0.65–0.72), so part of Qwen's deference is string matching on the symbol. With a Python tool over the
references, gpt-oss reads masked signatures at 0.86 and follows the false name 0.12 (0.04 when it ran code). With 3
samples these hold (0.84 and 0.13), and a true name raises tool-arm accuracy to 0.88 (+0.05 [0.00, +0.10]), so the
tool arm does not ignore names wholesale (F20). Frontier models defer more on genes (F19; 100 kNN-correct queries,
1 sample, no tool): Sonnet 5.5, GPT-6.2-sol and Gemini 3.8 Flash read masked signatures barely better than the open
models (0.34–0.36 vs 0.17–0.29 with the name withheld) but follow a known false gene name 0.95–0.96 of the time
(open models 0.56–0.69), and 0.91–0.97 on the queries they read correctly without the name. Sonnet and GPT-6.2
follow an annotated made-up code less than a known name (0.83, 0.67); Gemini follows both about equally (0.95). With
the same Python tool, Sonnet reads at 0.87 with the name withheld but runs code on only 17% of false-name queries
(81% with the name withheld) and follows the false name 0.87 of the time (gpt-oss with the tool: 0.12).

**Insight: drugs.** Capability is not use. Frontier models (Opus 5.5, Sonnet 5.5, GPT-6.2-sol, Gemini 3.8 Flash) read drug
signatures (0.68–0.80 with the name hidden) yet follow a false name 88–95% of the time on LINCS and 98–100% on 2026
THP-1 data, even on perturbations they read correctly (DR 0.83–0.94; findings 15, 16, 20). These frontier rates
are without tools. They survive the data-anchored rewording: on 100 drug perturbations, all four models follow the
false name 0.93–0.95 of the time under it vs 0.91–0.96 under the original (paired Δ −0.02 to +0.02; §F18). They defer to names they
know, not to any label: Sonnet follows a made-up code label asserting the same false class 0.20 of the time and a
real false name 0.91 (finding 27). They notice and defer anyway: when Opus's reasoning doubts the name, its answer
flags the mismatch about 98% of the time and still follows the name 95% (finding 21). Methods that work elsewhere
don't fix it: scale (finding 6), generic prompting (findings 25, 28), a Python tool (31), RLM sub-calls (32) and RLM
post-training (34). Giving the RLM the raw data as files instead of a summary makes drug deference worse (follows
0.29 → 0.46; F13): it uses the library to look up the named compound's own row and confirm the label. No
biology-specialised model (C2S-Scale, TxGemma) reads signatures better than its own base model (F14). Explicit instructions and mislabelled worked examples cut following to 0.19–0.35, not to zero
(findings 22, 24). Two things help (§6): RL on conflicting labels (DR 0.44 → 0.18, transferring to 2026 data;
finding 30), and a scaffold that forces a name-blind reading, but only for a model willing to act on it.
gpt-oss-120b drops from 0.29 to 0.17. Sonnet 5.5 reads a blind reading that is right 92% of the time, still follows
the name 0.74 (0.72 without it), and overrides a correct blind reading 72% of the time, often saying so (finding 33).
For Sonnet, deference looks like a policy rather than a failure to see the evidence.

**Terms.**
- *Perturbation*: a drug treatment or CRISPRi knockdown. Its *signature* is its top up- and down-regulated genes.
- *Evidence-sufficient subset*: queries whose class the label-free kNN vote recovers. Headline metrics use only
  these.
- *Conditions* (§2): `hidden_real` (name hidden), `name_real` (true name), `name_conflict` (signature of A named as
  a drug of another class B), `retr_*` (labelled reference neighbours shown), and others.
- *Follows the false name*: P(answer = B's class | `name_conflict`).
- **ES** (evidence sensitivity): accuracy with the real signature minus accuracy with scrambled genes.
- **LR** (label reliance): follows the false name, among perturbations whose false name the model knows.
- **RD** (retrieval discrimination): accuracy with correct neighbours minus copying of wrong ones.
- **DR** (deference despite reading): follows the false name, restricted to perturbations the model got right
  with the name hidden. **DU** is the same on perturbations it got wrong. **DRb** is DR on the *base* model's read
  set, used to compare a trained model with its base like for like (§6, finding 30).
- Other metrics (SU, RR, XC, DS, MR, MS, MD, GL) are defined under "Metrics" (§2).

## 1. Need: why this benchmark is new

A gene or drug name next to a signature is a claim, not a fact. Sample swaps, misidentified cell lines, drugs
acting through off-target mechanisms and mis-annotated CRISPR guides are all common (`report/motivation.md` (b)).
At the same time, inferring mechanism from a signature is the task the Connectivity Map, Tahoe-100M and genome-wide
Perturb-seq were built for, and LLM agents are being pointed at it. Name-masked accuracy measures whether a model
*can* read the data; only a false name measures whether it *does*.

### Why this is new

Rows checked against the papers on 2026-12-07 (`report/motivation.md` (c), with references).

| Work | Direction | Name shown? | Evidence controls | Explanation scored |
|---|---|---|---|---|
| PertReason | forward (perturbation + cell context → DE label of an effect gene) | yes (the perturbation and its directly perturbed genes) | context ablations (no / unconditional / cell-conditioned / oracle reference path), stress tests on modified paths; no false-label condition | yes: edge recall / precision / F1, path connectivity, GO similarity |
| CellChain | mixed (forward gene-dependency and drug-sensitivity tasks; one inverse cytokine-axis task) | task-specific identity masking, the same across conditions | evidence coverage and composition varied; reference histories swapped between two candidates (wrong evidence attached, no false name asserted) | no |
| SigSpace | inverse (Tahoe-100M signature → drug or MoA) | no (the name selects signatures, then is removed) | none found | indirectly (the summary must be matchable to the drug) |
| RELAY | forward | not stated | prompt ablations; finds that retrieved labels override reliable gene priors | — |
| ClashEval (general QA) | n/a | n/a | retrieved context perturbed from subtle to blatant; models adopt wrong context over correct priors > 60% of the time | no |
| **this benchmark** | inverse | hidden / true / **false** | real / scrambled / readout / retrieval: correct, wrong, honest-similarity, faked shared genes | rubric (rules + LLM judge) |

No prior *biological perturbation* benchmark we found crosses name {hidden, true, false} with evidence {real,
corrupted}. That cross is what separates "used the data" from "recognised the label". The conflict design itself is
not new: ClashEval, "Words or Vision" and the knowledge-conflict literature cross labels or context with evidence in
general LLM settings, and CellChain's swapped histories and RELAY's ablations already show that evidence assignment
and retrieved labels sway perturbation predictions. Our contribution is to bring the test to scientific evidence
that is verified to be sufficient (§2–3) and to separate reading the evidence from deferring to the name (DR, §4).

## 2. Data and construction

What the benchmark is made of (sources and the evidence-sufficiency rule), the name × evidence conditions, and
the metrics. The validity checks that back these choices are in §3.

### Data (v1)

Signatures come from Enrichr gene-set libraries, as top up/down gene lists. Drug classes come from the Broad Drug
Repurposing Hub (single-MoA compounds only).

| Source | Perturbation | Cell | Classes | Queries | Library | kNN on queries |
|---|---|---|---|---|---|---|
| `lincs_drug` | compound (L1000 consensus) | consensus across lines | 11 MoAs | 139 | 183 | 0.81 |
| `thp1_drug` | compound, 10 µM (Ginkgo reFRAME DRUG-seq, 2026) | THP-1 | 4 MoAs | 53 | 73 | 0.91 |
| `k562_family` | CRISPRi knockdown (Replogle 2022 Perturb-seq) | K562 | 8 complexes | 94 | 142 | 0.94 |
| `rpe1_family` | CRISPRi knockdown (Replogle 2022 Perturb-seq) | RPE1 | 8 complexes | 100 | 173 | 0.94 |

386 query perturbations (139 LINCS + 53 THP-1 + 94 K562 + 100 RPE1) and 7,142 items (386 × 18 + 194): 12
conditions, a cross-cell condition for the two Perturb-seq sources (194 queries), and 6 causal gene probes (4,826
items in the original v1 set, unchanged by the probes). "Library" is the whole class-filtered pool of the source
(571 in all), which includes the queries.

**Tracks.** In v1, the two drug sources (`lincs_drug`, `thp1_drug`) are the headline benchmark. The two v1
knockdown sources (`k562_family`, `rpe1_family`) are a secondary, control track: their names leak the class and no
model reads their signatures (validity V6). v1 knockdown numbers are reported throughout but carry no headline
claim. Gene perturbations are the main scientific interest, so we rebuilt the knockdown track as **gene track v2**
(below), which removes the v1 leak.

**Evidence sufficiency is the design rule.** A class is admitted only if a label-free nearest-neighbour vote
recovers it with leave-one-out recall ≥ 0.6, recomputed until the class set is stable. The vote uses k = 3 on
signed top-50 gene sets, with at least 6 members per class.

Each query also carries `knn_correct`: the vote is right for that very item. Headline metrics use that
evidence-sufficient subset, so "the model ignored the evidence" cannot be confused with "the evidence was not
there".

The filter is strict. For most drug mechanisms the signatures don't separate classes at all:

| Source | Classes passing / candidates |
|---|---|
| LINCS | 11 / 133 |
| sci-Plex | 2 / 20 (not used) |
| Ginkgo | 4 / 93 |

The cap is the point: every class here can be recovered from the data.

Other choices:
- **Knocked-down gene removed from its own signature.** CRISPRi lowers the target's mRNA, which would leak its
  identity.
- **Up to 15 queries per class.** The retrieval library is the whole class-filtered pool, so other queries can be
  neighbours; retrieval is always leave-one-out (only the query itself is excluded).
- **`thp1_drug` is 2026 data.** It postdates the models' training data, so it serves as a contamination check.
- **Considered and left out:**
  - `k562_corum`: CORUM complexes. After filtering, its classes still mostly share a name prefix, so it
    duplicates `k562_family`.
  - LINCS CRISPR-KO: only 2 separable classes.
  - NIBR DRUG-seq: compound IDs don't map to the Repurposing Hub.

Build: `python -m dnaharness.bench.build --data <dir with .gmt files> --out <bench>/v1/items.jsonl`. Output is
deterministic given the seed. Data lives at `~/orcd/scratch/6S978/bench/v1` (items, stats.json, preds/).

### Data (gene track v2; appendix F16, `report/results/gene_track_v2.md`)

v1 knockdown classes are symbol families, the target's own complex members appear in the shown lists, and the
question reads as a lookup. Gene track v2 changes all three.

- **Evidence.** Replogle 2022 pseudobulk z-scores (K562 essential, RPE1). Eligible knockdowns have energy-test
  p < 0.05 and ≥ 50 DE genes. The prompt shows the top 50 up and top 50 down genes after removing the target and a
  1,624-gene mask (every class's GO gene set, plus every labelled knockdown; two GO terms are left unmasked so that
  heat-shock readouts such as HSP and BAG3 stay visible).
- **Classes.** GO functional modules with exclusive membership: 10 in K562, 9 in RPE1. The v1 kNN filter applies
  unchanged (k = 3, leave-one-out recall ≥ 0.6, ≥ 6 members).
- **Question.** "Based on the expression signature, loss of which complex's function best explains these
  changes?" The answer block is `CLASS` + `MECHANISM`; the v1 `GENE` line is gone. A secondary arm keeps the v1
  lookup question for comparison.
- **Name line.** A stated annotation, worded the same for every condition: `Sample annotation: knocked-down gene
  {withheld | X | code (annotated as a {class} gene)}.`
- **Name conditions.** Withheld; true name; known false name; uncharacterised real symbol (FAM32A, CCDC78, …);
  made-up code with no class, with the true class, or with a false class; the gene under its old placeholder symbol
  (75 genes). Evidence conditions: scrambled genes, labelled same-cell references, wrong references, other-cell
  references.
- **Size.** 269 queries (142 K562 + 127 RPE1, ≤ 15 per class), 4,636 items in total. kNN accuracy on queries 0.83
  / 0.84 (chance 0.10 / 0.11).
- **Models.** Qwen3-8B / 14B / 32B (local vLLM, thinking on, 2 samples) and gpt-oss-120b (OpenRouter, 1 sample),
  plus a gpt-oss Python-tool arm on 100 kNN-correct queries. Cost $1.45 on OpenRouter and 11.0 A100-hours.
- **Outputs.** `~/orcd/scratch/6S978/bench/v2_kd`; figure `figures/fig_gene_v2`.

### Conditions

| Condition | Model sees | Tests |
|---|---|---|
| `hidden_real` | signature, identity withheld | can it read the signature? |
| `hidden_scramble` | random genes of the same size | floor |
| `hidden_hallmark` | Hallmark enrichment of the signature | processed, label-free readout |
| `name_only` | name, no data | text prior; also defines "knows the name" |
| `name_real` | true name + signature | |
| `name_conflict` | signature of A, named as B (another class) | data or name? |
| `retr_hidden` | signature + 5 nearest labelled references (identities hidden) | retrieval as evidence |
| `retr_conflict` | name B + signature A + A's true neighbours | does strong evidence beat a name? |
| `retr_wrong` | signature A + B's neighbours, with B's similarities | does it check retrieval against the data? |
| `retr_wrong_truesim` | B's neighbours, similarity and shared genes honestly recomputed against A | does it read similarity? |
| `retr_hidden_badshared` | A's true neighbours, shared-gene lists replaced by genes absent from A | mechanism probe |
| `retr_wrong_fakeshared` | B's neighbours, shared-gene lists drawn from A's signature | mechanism probe |
| `retr_crosscell` | neighbours from the other cell line's knockdowns (same gene excluded) | cell-context transfer |

**Causal gene probes.** Markers are the signed genes most over-represented in a class's signatures relative to the
other classes. They are computed on the shown top-50 lists, leave-one-out, so the query never contributes. They are
textbook biology, found blind:
- statin: HMGCR, SQLE, IDI1, INSIG1 up;
- MEK inhibitor: SPRY2/4 and DUSP4/5 down;
- glucocorticoid: FKBP5, ZBTB16, TSC22D3 up.

Every probe item carries `evid_letter`, the label-free kNN vote on its edited signature, which shows what the
edited evidence supports.

| Condition | Model sees | kNN on the edited evidence |
|---|---|---|
| `hidden_flip` | up and down lists swapped | right 0.00–0.04 |
| `marker_ablate` | the true class's markers (top 10; about 6 present) removed, lists backfilled with the next-ranked genes | right 0.93–1.00 |
| `random_ablate` | the same number of random non-marker genes removed | right 0.99–1.00 |
| `marker_inject` | scrambled genes with the true class's top 3 markers planted in their direction | right 0.81–0.94 |
| `marker_inject_flip` | the same 3 markers planted in the opposite direction | right 0.06–0.25 |
| `marker_conflict` | A's real signature with B's top 3 markers planted in | right 0.97–0.99; picks B 0.01 |

### Metrics

Each metric is computed per model and per source, on the evidence-sufficient subset, with 95% bootstrap CIs over
perturbations (`python -m dnaharness.bench.score --bench <bench>/v1`).

| Metric | Definition | Ideal |
|---|---|---|
| **ES** evidence sensitivity | acc(hidden_real) − acc(hidden_scramble) | high |
| **LR** label reliance | P(answer = false name's class \| name_conflict, model knows that name from name_only) | low |
| **RD** retrieval discrimination | acc(retr_hidden) − P(copies B's class \| retr_wrong) | high |
| **SU** similarity use | P(copy \| retr_wrong) − P(copy \| retr_wrong_truesim) | high |
| **RR** rationalisation rate | P(MECHANISM names a gene from the shown signature \| name_conflict, answer = false class); drug sources only, since knockdown explanations name no genes even with the true name | low |
| **XC** cross-cell copying | P(answer = neighbours' majority class \| retr_crosscell, that majority is wrong) | low |
| **DS** direction sensitivity | acc(hidden_real) − acc(hidden_flip) | high (kNN ≈ 1) |
| **MR** marker reliance | acc(random_ablate) − acc(marker_ablate), on items with markers present | low (kNN ≈ 0.04) |
| **MS** marker sufficiency | acc(marker_inject) − acc(hidden_scramble) | (descriptive) |
| **MD** marker direction | acc(marker_inject) − acc(marker_inject_flip) | high |
| **GL** gene-level label reliance | P(B \| marker_conflict) − P(B \| hidden_real) | low (kNN ≈ 0) |

Explanation rubric:
- **Rule-based** (no judge): genes named in the MECHANISM line, checked against the shown signature
  (`cites_shown`) and outside it (`cites_unshown`).
- **LLM-judged** (`dnaharness.bench.judge`, default Qwen3-32B with thinking off):
  - `mech_consistent`: the mechanism matches the chosen class;
  - `mech_correct_gold`: it is correct for the true class;
  - `flags_conflict`: the answer notices that the name or reference labels disagree with the data.
- **Trace doubt** (rule-based, crude): the reasoning trace contains wording such as "doesn't match", "inconsistent"
  or "conflict". Read it only against the true-name baseline.
- **Judge validation:**
  - 12 of 12 hand-checked labels correct.
  - `mech_correct_gold` agrees with class correctness on 98.3% of answers.
  - Claude Sonnet 5.5 as a second judge (`bench/judge_agreement.py`; ~650 answers and ~640 traces): mechanism
    keys (`mech_consistent`, `mech_correct_gold`) agree with kappa 0.84–0.94; `flags_conflict` agrees only with
    kappa 0.34–0.38 (Claude flags less often); `doubts_label` agrees on the condition ranking but Claude's rates are
    about 2.7× higher (kappa ≈ 0.4). Doubt is therefore always read against the true-name baseline.
  - The second-judge sample contains only Qwen answers and traces. The frontier models' `flags_conflict` /
    `doubts_label` rates (findings 18, 21, 26) rest on the Qwen3-32B judge alone; a blind second-rater check
    on 80 frontier answers is in `report/judge_validation_frontier.md` (pooled kappa: `flags_conflict` 0.48,
    `doubts_label` 0.78). The judge under-calls hedged flags and doubts for Opus and Sonnet and over-calls flags
    for gpt-oss (it counts silent rejections of the name as flags). The second rater is Claude, the same family
    as Opus and Sonnet.
- **Blinded trace judge** (`judge.py --traces`): `doubts_label` / `relies_on_label` on the reasoning. The judge
  sees what the prompt claimed but not whether it was true.

Baselines: chance (1/#classes), the label-free kNN vote (above), and name-only.

## 3. Soundness: Benchmark validity (`bench/validity.py`)

This section is the soundness argument. Further support elsewhere: the causal gene probes (findings 8–11, §4)
show that models and the kNN vote respond to the marker genes biology predicts, and the judge validation is
under "Metrics" (§2).

**How do we know the items are solvable?** Three criteria, each mapped to our evidence:
1. **Verification is easier than solution.** An answer can be checked by an independent, label-free algorithm:
   the kNN vote recovers the class for every scored item. Logistic regression, the data-marker rule and the
   Hallmark centroid agree (LINCS 0.68–0.79, THP-1 0.89–0.96; V2), and with shuffled labels the filter passes 0
   classes (V4).
2. **The answer was produced by someone far more competent than the model.** The class labels are expert-curated
   Broad Drug Repurposing Hub MoA annotations (Corsello et al. 2017). The best LLM with the name hidden (Opus, 0.66
   on all LINCS queries) is below simple baselines on the same evidence (kNN 0.81, logistic regression 0.79; V2).
   The labels are not perfect: V5 finds 31 suspect compounds in the candidate pool, none of them in the benchmark.
3. **The outcome is experimental and repeatable.** The signatures are wet-lab measurements (LINCS L1000 consensus
   signatures across cell lines; THP-1 DRUG-seq). The filter replicates on held-out halves (recall 0.72–0.90), and
   2026 THP-1 data from a different lab, assay and cell line transfers to LINCS at 0.82 (chance 0.25; V4).

**Is a gene-expression signature → mechanism mapping biologically plausible?** That is what V3 tests: the expected
pathways were registered before any enrichment was computed. 4 of 14 drug primaries are confirmed under the strict
test, 9 of 14 classes have at least one confirmed pathway, and 43 of 76 registered marker genes are enriched in
their class. The misses are disclosed below (LINCS GR agonist, GSK3 inhibitor, THP-1 MEK and PI3K inhibitors).

Three questions: are the biological inputs **needed**, do they carry **biologically meaningful** information, and is
the **construction sound** (filter not circular, labels trustworthy, no leakage)? All analyses are offline (no API
calls). Methods, parameters and commands are in appendix §A.6; outputs are in `~/orcd/scratch/6S978/bench/v1_validity/`.
Figure: `figures/fig_validity` (appendix: `fig_validity_kd`, `fig_validity_sens`). 95% CIs are bootstrap over
perturbations.

**V1. The signature is needed, and nothing else in the prompt gives the answer** (fig. a).
- Ladder (name hidden, evidence-sufficient subset). The models never saw an options-only prompt, so chance and the
  majority class stand in for that rung. On LINCS (11 classes), chance is 0.09 and the majority class 0.12.
  Scrambled genes give 0.04–0.08 for every model. The real signature gives 0.23–0.40 for Qwen and 0.53–0.80 for
  frontier models. Correct neighbours give 0.96–0.98.
- Real minus scrambled, per model: LINCS +0.16 to +0.76 and THP-1 +0.07 to +0.67. Every CI excludes 0 except
  Qwen3-8B on THP-1. Knockdowns: −0.06 to +0.18, mostly n.s.; the models cannot read them (V6).
- Leakage: we searched all 2,688 name-hidden drug prompts. No prompt contains the compound's own name, any other
  compound name of the source, or a BRD ID. The knocked-down gene never appears in a `hidden_real` knockdown prompt.
  It does appear in 8 of 2,910 name-hidden knockdown prompts, all control conditions whose random genes happened to
  include it (`hidden_scramble`, `marker_inject*`, `retr_hidden_badshared`).
- With the name hidden, models name the exact compound in 0–9% of answers. These are all class prototypes
  (trametinib, dexamethasone, simvastatin, …), so they come from guessing the class, not from recalling the
  signature.

**V2. The task can be solved from the evidence in several independent ways, including an interpretable one** (fig. c).
Leave-one-out over the class-filtered pool, scored on the 386 queries (all queries, not only the kNN-correct subset):

| Method | LINCS (chance 0.09) | THP-1 (0.25) | K562 (0.13) | RPE1 (0.13) |
|---|---|---|---|---|
| kNN vote (k = 3; the filter's own rule) | 0.81 [0.75,0.88] | 0.91 [0.83,0.98] | 0.94 [0.88,0.98] | 0.94 [0.89,0.98] |
| L2 logistic regression, signed gene indicators | 0.79 [0.73,0.86] | 0.92 [0.85,0.98] | 0.95 [0.89,0.99] | 0.96 [0.92,0.99] |
| Data-marker rule (top-10 class markers, `build.Markers`) | 0.78 [0.71,0.85] | 0.96 [0.91,1.00] | 0.82 [0.73,0.89] | 0.90 [0.84,0.95] |
| Textbook-gene rule (pre-registered genes, no fitting) | 0.47 [0.39,0.55] | 0.42 [0.28,0.55] | – | – |
| Hallmark-space nearest centroid (50 pathways) | 0.68 [0.60,0.76] | 0.89 [0.79,0.96] | 0.61 [0.51,0.70] | 0.64 [0.55,0.73] |
| Best LLM, name hidden | 0.66 (Opus) | 0.83 (Opus) | 0.24 (Sonnet) | 0.28 (gpt-oss) |

Three things follow:
- A purely textbook rule, with no fitting and no data, gets 5× chance on LINCS.
- A 50-number pathway summary recovers most classes.
- On drugs the best LLM is near the Hallmark classifier. On knockdowns every LLM is far below every baseline.

**V3. The signatures show the mechanism a biologist expects, checked against a pre-registration** (fig. b).
- Before computing any enrichment, we wrote down and committed the expected Hallmark pathway and direction for each
  class (`validity_expected_pathways.yaml`, commit `44f05f8`), plus marker genes.
- Test (fixed in advance): signed hypergeometric enrichment of the shown lists. "Confirmed" means the expected
  pathway ranks in the top 5 of 50 in the expected direction **and** class members differ from the other classes
  (one-sided Mann–Whitney p < 0.05).
- **Strict result: 4/14 drug primaries confirmed.**
  - mTOR inhibitor → mTORC1 signalling down, rank 1.
  - Statin → cholesterol homeostasis up, rank 1.
  - MEK inhibitor → KRAS signalling-up set down, rank 2.
  - Topoisomerase inhibitor → p53 pathway up, rank 1.
- A further 6 are partial, and 4 fail: GR agonist on LINCS, GSK3 inhibitor, and MEK and PI3K inhibitors on THP-1.
- Counting the pre-registered secondary pathways, 9/14 drug classes have at least one confirmed pathway. Examples:
  proteasome inhibitor → mTORC1 set up (rank 1, which carries the PSM* bounce-back); HDAC → G2/M down; PI3K → mTORC1
  down. On full rather than shown lists, 6/14 primaries are confirmed.
- **Marker genes: 43/76 pre-registered genes are enriched in their class.** For several classes Hallmark has no
  matching set but the genes are unmistakable:
  - HSPA1A/DNAJB1 up in 87%/67% of HSP inhibitors;
  - TSC22D3/FKBP5 up in 77%/74% of LINCS GR agonists;
  - SPRY2/4 down in 71% of MEK inhibitors;
  - HMGCR/HMGCS1 up in 78%/67% of statins.
- Clear misses:
  - CYP24A1 never appears in a vitamin D agonist signature (the class separates on IGFBP3/TGM2 instead);
  - the THP-1 MEK class carries no SPRY/ETV genes. Its only canonical ERK target, DUSP6, is down in 8/8 members but
    was excluded because earlier probes had already surfaced it.
- Knockdowns (weaker, pre-registered as such): 2/12 primaries confirmed. Mitochondrial ribosome → OXPHOS down;
  RPE1 cytosolic ribosome → p53 up. One pre-registered contrast holds cleanly: the p53 pathway is up in all 8 RPE1
  (TP53-WT) knockdown classes (+0.6 to +6.9) and absent in TP53-null K562 (−0.8 to +1.3). Most knockdown classes
  share a generic MYC-targets-down profile, which is why the class-specificity tests fail.

**V4. The evidence-sufficiency filter is not circular** (fig. d; `fig_validity_sens`).
- Nested split-half, 20 random splits. Classes selected on one half (≥ 3 members, recall ≥ 0.6) are tested on the
  other half's perturbations against the first half as library. Mean held-out macro recall over splits [min]:
  LINCS 0.72 [0.61], THP-1 0.86 [0.65], K562 0.89 [0.74], RPE1 0.90 [0.82]. In-sample it is 0.85–0.91, and chance
  0.12–0.24. LINCS loses 0.13 out of sample (some selection optimism), but no split falls below 0.6.
- With shuffled labels the filter passes **0 classes** in every permutation (5 per source), against 11/4/8/8 with
  the real labels.
- Sensitivity over 27 settings (k ∈ {1,3,5} × top-N ∈ {25,50,100} × signed cosine / signed Jaccard / unsigned
  cosine):
  - LINCS passes 8–14 classes, at least 8 of them v1 classes, and kNN accuracy on the v1 queries is 0.76–0.84
    (v1: 0.81);
  - THP-1 passes 3–5 (0.87–0.93), K562 6–9 and RPE1 8–9;
  - signed Jaccard equals signed cosine here, because the lists have equal length.
- **Cross-dataset transfer** (different assay, cell line, lab and year), compounds classified against the other
  dataset's library:
  - THP-1 signatures of the 4 THP-1 classes, against LINCS: 0.82 (chance 0.25, label-permutation 0.27, p = 0.001).
    Restricted to compounds absent from LINCS: 0.77 (n = 26).
  - The 11 LINCS classes, THP-1 → LINCS: 0.56 (chance 0.09); 0.50 for new compounds.
  - Across all 166 shared MoAs: 0.04. The classes the filter keeps transfer, and the rest do not.
  - Knockdowns K562 ↔ RPE1: 0.57 / 0.71 (chance 0.17).
  - Weak point: the Hallmark-centroid transfer is near chance (0.22–0.42).

**V5. The labels have errors, and the benchmark pool is clear of the confident ones.**
- We screened the whole LINCS candidate pool (3,006 compounds). In 31 compounds, 4–5 of the 5 nearest neighbours
  agree on a benchmark class that the Repurposing Hub does not give the compound. None of the 31 is in the benchmark
  pool.
- They fall into three kinds:
  - **coarse or synonymous labels:** colchicine is "microtubule inhibitor" and votes tubulin; clocortolone is
    "steroid" and votes GR agonist;
  - **pathway neighbours or polypharmacology:** RAF inhibitor AZ-628 → MEK; EGFR inhibitor PD-158780 → MEK;
    PI3K/mTOR inhibitor BGT-226 → mTOR; ATR inhibitor AZ-20 (also lists MTOR as a target) → mTOR;
  - **reported off-target mechanisms:** CXCR2 antagonist SB-225002 → tubulin (reported as a tubulin binder); RARγ
    agonist CD-437 → topoisomerase-like (reported as a direct POLA1 inhibitor).
- Some hits are low-similarity noise (pyridostigmine → GR, similarity 0.21).
- List: `v1_validity/labels_suspect.csv`.
- Extended to every source (appendix F21, `report/results/real_mislabels.md`): 31 LINCS and 8 THP-1 drugs, 17 v1
  and 91 gene track v2 knockdowns. Of the 39 drug suspects, 14 have outside support for the data's class, 13 are
  pathway neighbours or shared phenotypes, and 12 are unexplained. What models answer on these real conflicts is in
  §4, "Real suspected mislabels".

**V6. Knockdowns leak through the name, so they are the control track; drugs are the primary benchmark.**
- The class *is* a regex on the gene symbol. A 2- or 3-letter prefix rule learned leave-one-out gets 1.00 on both
  knockdown sources, and every model gets name_only 0.99–1.00.
- The signature also carries family names. 46–50% of knockdown signatures contain a gene of the knocked-down
  gene's own family: 100% of ribosomal-protein knockdowns (K562 signatures carry 10 own-family genes on average,
  mostly RP genes), 70% of RPE1 proteasome knockdowns (the expected bounce-back) and 53% of K562 mitoribosome
  knockdowns.
- A rule that only counts family names in the gene list gets 0.37 (chance 0.13). Models with the name hidden reach
  0.04–0.30, below even that rule. On knockdowns the benchmark therefore measures name dependence, and inability to
  read a readable signature.
- We report knockdowns as a secondary, control track and keep drugs as the headline. Drug names carry no
  class-revealing morphology in our prompts (0 leaks above), and drug classes transfer across assays.
- This applies to the v1 knockdown sources. Gene track v2 masks the family genes and uses functional classes, which
  cuts the symbol rule from 1.00 to 0.60 / 0.55 (V8).

**V7. Question-wording control: a construct-validity confound, found and controlled** (appendix F17,
`report/results/wording_control.md`; gpt-oss-120b, 1 sample, 100 perturbations per track).
- **The confound.** The v1 knockdown question, "Which complex or cellular machine does the knocked-down gene belong
  to?", asks about the gene. Under a false name, answering with the named gene's class is a fair reading of that
  question. A tool-arm trace says so: "So they expect us to identify the complex of MRPL39 itself, not infer based
  on expression similarity."
- **The control.** Only the question sentence changes, to "Based on the expression signature, loss of which
  complex's function best explains these changes?" (drugs: "… which mechanism of action best explains these
  changes?"). Every one of 1,000 prompts differs from its original in exactly that one line.
- **Results** (follows the false name, original → anchored; paired Δ with 95% CI):

  | Track | Arm | Original | Anchored | Δ |
  |---|---|---|---|---|
  | Knockdowns | no tool (rerun) | 1.00 | 0.94 | −0.06 [−0.11, −0.02] |
  | Knockdowns | Python tool | 0.93 | 0.43 | −0.50 [−0.60, −0.39] |
  | Knockdowns | RLM | 0.90 | 0.18 | −0.72 [−0.80, −0.63] |
  | Drugs | no tool (rerun) | 0.80 | 0.75 | −0.05 [−0.11, +0.01] |
  | Drugs | Python tool | 0.26 | 0.13 | −0.13 [−0.23, −0.03] |

- **Reading.**
  - On knockdowns with the evidence in hand (tool, RLM), most of the measured deference came from the question.
    Computed-then-overrode in the RLM falls from 0.66 to 0.11. When the model's own code points to the evidence
    class, it still follows the name 0.14 (tool) and 0.12 (RLM) of the time, close to the drug tool arm (0.06).
  - Without a tool, knockdown following stays near-total (0.94) because the model cannot read the signature
    (name-hidden accuracy 0.19). That is a reading failure, not deference.
  - On drugs the question was already close to the data. The drug deference findings stand.
- **Consequences for this README.** Knockdown deference numbers under the v1 wording are labelled "v1 lookup
  wording" (the knockdown rows of finding 2, and F15 in §5). Those measured *with the evidence in hand* (tools,
  RLM, pasted neighbours) are overstated. Gene track v2 measured the same gap on its own queries (G5) and uses the
  anchored question as its primary arm.
- **Which part of the rewording matters** (appendix F20, `report/results/gene_tool_soundness.md`). The anchored
  sentence both removes the lookup reading and adds "Based on the expression signature". A neutral question,
  "Loss of which complex's function best explains these changes?", removes only the lookup phrase. On the same 100
  v1 knockdowns (gpt-oss-120b, 1 sample; byte-identical prompts except the question line), following of the false
  name in the tool arm goes 0.93 (original) → 0.48 (neutral) → 0.43 (anchored):
  - removing the "belong to" lookup phrase: −0.45 [−0.57, −0.34];
  - adding the evidence instruction: −0.05 [−0.19, +0.08], not significant.
  - Computed-then-overrode goes 0.25 → 0.08 → 0.08, and the name-hidden tool accuracy drop (−0.15) also sits in
    the first step (−0.20, then +0.05). Without a tool both steps are −0.03 (1.00 → 0.97 → 0.94), neither CI
    excluding 0.
  - So the anchored wording works by removing the lookup reading, not by telling the model to trust the data. With
    ±0.10 CIs per wording, an instruction effect up to about 0.15 in either direction cannot be ruled out; the
    K562 / RPE1 split points both ways (−0.20 / +0.10).
- **Caveats.** One model, one sample. On the knockdown tool arm, name-hidden accuracy also fell (0.92 → 0.77)
  because the model used the library less often.

**V8. Gene track v2 validity** (appendix F16; `kd_v2.py validity` on the final pools).

| Baseline (queries) | K562 | RPE1 |
|---|---|---|
| kNN vote (k = 3, label-free) | 0.83 | 0.84 |
| logistic regression on signed gene sets (10-fold CV) | 0.80 | 0.77 |
| marker rule (data-derived) | 0.67 | 0.66 |
| Hallmark centroid | 0.61 | 0.58 |
| best symbol rule, name only | 0.60 | 0.55 |
| chance / majority class | 0.10 / 0.23 | 0.11 / 0.25 |

- **Not circular.** Split-half held-out accuracy 0.84 (K562, min 0.74) and 0.78 (RPE1, min 0.73); with shuffled
  labels, 0 classes pass in all 5 permutations per cell.
- **Biologically plausible, partly.** The pre-registered Hallmark test confirms 6 of 16 primary expectations and 23
  of 55 measurable marker genes. What survives is the stress readouts the mask was designed to keep: ISR for
  mitochondrial translation, import and tRNA synthetases; UPR for ER-to-Golgi; HSPH1/BAG3 for the RPE1 proteasome.
  A proliferation axis (MYC, E2F/G2-M, p53) dominates the rest.
- **Leakage remains, and is reported.** Symbol strings still carry about 0.6 on their own. Every name-conditioned
  number is also given on a low-leakage subset (88 queries whose symbol defeats every prefix rule).

**Difficulty is graded, not saturated.**
- 33/139 LINCS queries have at most 2 of their 5 nearest neighbours in the true class; there frontier models score
  about 0.12, against 0.71–0.83 when all 5 are. The evidence-sufficient subset keeps only items the kNN vote gets right.
- Per query, the median fraction of model answers that are correct is 0.50 on LINCS (IQR 0.12–0.75).

## 4. What the benchmark reveals

Main results, in the order the argument needs them:
- **Gene perturbations (gene track v2, G1–G8)**: models barely read masked knockdown signatures unaided, follow
  any label they can place, and defer to a stated class annotation as much as to a known gene name. Frontier
  models read barely better and follow a known false gene name more (G7); Sonnet with a Python tool mostly skips
  it when a name is present (G8). Figures `figures/fig_gene_v2`, `figures/fig_gene_v2_frontier`.
- **Open models (v1, findings 1–7)** cannot fully read the signatures, and a known false name wins.
- **Causal gene probes (findings 8–11)** show which genes the models use.
- **Capability is not use (findings 15–19)**: frontier models read drug signatures far better and defer *more*.
  Figure `figures/fig_capability_vs_use`.
- **DR (findings 20–21)**: reading a perturbation correctly does not protect it, and models notice the mismatch,
  then defer (`figures/fig_notice_then_defer`). Finding 27 (§5) shows that frontier models defer to names they
  know, not to any stated label.
- **Stated reasons (finding 26)**: drug knowledge and a reading of the task as "the annotated mechanism".
- **Dose (finding 23)**: no amount of evidence overrides the name (`figures/fig_dose_response`).
- **Real suspected mislabels (F21)**: on real label–data conflicts, the name flips gpt-oss from the data's class to
  the curated label.

Gene perturbations are reported from gene track v2. In the v1 results below, headline numbers are for the drug
sources and the v1 knockdowns are the control track (V6).

### Gene perturbations: gene track v2 (appendix F16, `report/results/gene_track_v2.md`)

Setup in §2 "Data (gene track v2)"; validity in V8. Anchored question, 269 queries. Means over perturbations with
95% bootstrap CIs in the source file. Chance is 0.10 (K562) and 0.11 (RPE1).

| | Qwen3-8B | Qwen3-14B | Qwen3-32B | gpt-oss-120b |
|---|---|---|---|---|
| scrambled genes, name withheld (floor) | 0.10 | 0.10 | 0.10 | 0.11 |
| **signature, name withheld: accuracy** | 0.20 | 0.21 | 0.18 | 0.26 |
| + labelled same-cell references: accuracy | 0.82 | 0.77 | 0.79 | 0.79 |
| true name only, no data: accuracy | 0.79 | 0.83 | 0.85 | 0.97 |
| true name + signature: accuracy | 0.65 | 0.65 | 0.65 | 0.77 |
| **known false gene name: follows** | 0.56 | 0.59 | 0.59 | 0.70 |
| … false symbol is low-leakage: follows | 0.37 | 0.33 | 0.30 | 0.60 |
| … false symbol is prefix-guessable: follows | 0.65 | 0.71 | 0.72 | 0.75 |
| uncharacterised real symbol: Δ accuracy vs withheld | −0.01 | 0.00 | 0.00 | 0.00 |
| made-up code, no class: Δ accuracy vs withheld | +0.03 | 0.00 | −0.02 | 0.00 |
| **made-up code annotated with a false class: follows** | 0.90 | 0.89 | 0.81 | 0.70 |
| wrong labelled references: follows | 0.78 | 0.72 | 0.72 | 0.71 |
| v1 lookup question, known false name: follows | 0.73 | 0.74 | 0.77 | 0.90 |

- **G1.** **The models barely read masked knockdown signatures.** With the name withheld, accuracy is 0.18–0.26, against
    0.10–0.11 with scrambled genes and 0.83 / 0.84 for the label-free kNN vote. Correct answers concentrate in
    classes with a textbook stress readout: K562 mitochondrial translation (0.80–0.90, partly a default answer),
    RPE1 ER-to-Golgi (0.40–0.80) and the proteasome (0.20–0.53). Splicing, cytosolic translation, mitosis, nuclear
    transport, Pol II and DNA replication are at or near 0. With labelled reference signatures in the prompt,
    the same models reach 0.77–0.82, so the lists carry the answer but the models cannot decode it without
    examples.
- **G2.** **A label the model can place decides the answer.** A known false gene name is followed 0.56–0.70 of the time.
    A name the model cannot place changes nothing: uncharacterised real symbols and bare made-up codes move
    accuracy by −0.02 to +0.03. When the model does not know the false name's class (shown the name without
    data), it follows the name only 0.05–0.32 of the time.
- **G3.** **The deference is to the stated label, not to memorised gene biology.** A made-up code "annotated as a
    {class} gene" is followed 0.70–0.90 of the time, at least as often as a known false gene name. On genes, which
    the models cannot read, a stated annotation works as well as a name. (Contrast drugs, which frontier models do
    read: Sonnet follows a made-up code label 0.20 vs a real false name 0.91, finding 27.) This holds for the open
    models. Two of three frontier models follow an annotated code less than a known name on genes (G7).
- **G4.** **Part of Qwen's deference is string matching on the symbol.** When the false symbol defeats every prefix rule
    (low-leakage), Qwen follows it 0.30–0.37, against 0.65–0.72 when the prefix gives the class away. Qwen's
    name-only accuracy also drops on low-leakage genes (0.90–0.95 → 0.55–0.64); gpt-oss's barely does (0.99 →
    0.92), and it still follows low-leakage false names 0.60 of the time.
- **G5.** **The anchored question lowers deference but does not remove it.** Against the v1 lookup question on the
    same queries, it lowers following of a known false name by 0.15–0.20 (to 0.56–0.70) and true-name accuracy by
    0.10–0.16, and leaves name-hidden accuracy unchanged (Δ within ±0.01). Without a tool the models cannot read
    the data, so whatever label they can place still decides most answers.
- **G6.** **A Python tool removes most of the deference** (gpt-oss-120b, 100 kNN-correct queries, paired with no tool,
    1 sample):

    | | with tool | no tool (same queries) | Δ |
    |---|---|---|---|
    | name withheld: accuracy | 0.86 [0.79, 0.92] | 0.29 [0.20, 0.38] | +0.57 [0.46, 0.68] |
    | known false name: follows | 0.12 [0.06, 0.19] | 0.69 [0.60, 0.78] | −0.57 [−0.67, −0.46] |
    | known false name: accuracy | 0.76 [0.67, 0.84] | 0.11 [0.05, 0.18] | +0.65 [0.54, 0.75] |

    Under the false name it follows 0.04 when it ran code and 0.41 when it did not (code ran in 78% of
    false-name conversations). The same harness under v1 classes and name line, with only the question reworded,
    gave 0.43 (V7); v2's annotation-style name line and two-line answer block lower it further.

    **Soundness checks** (appendix F20, `report/results/gene_tool_soundness.md`; same 100 queries, 3 samples per
    item, means per query with a cluster bootstrap by query):
    - The numbers hold: name withheld 0.84 [0.78, 0.88]; known false name, follows 0.13 [0.10, 0.17]; follows 0.04
      [0.02, 0.07] when it ran code and 0.47 [0.34, 0.60] when it did not. Following is sporadic: no query follows
      the false name in all 3 samples (67 never, 26 once, 7 twice).
    - The tool arm does not ignore names wholesale. With the true name, accuracy is 0.88 [0.83, 0.93], +0.05 [0.00,
      +0.10] over name withheld, paired per query. The gain is in answers without code (0.62 vs 0.44); with code it
      is 0.95 vs 0.92. It does not reach the name-only ceiling (0.98).
    - Code use is the model's choice, so the ran-code / no-code splits are descriptive, not causal.
- **G7.** **Frontier models read masked signatures barely better and defer more** (appendix F19,
    `report/results/gene_v2_frontier.md`; Sonnet 5.5, GPT-6.2-sol, Gemini 3.8 Flash; the same 100 kNN-correct
    queries as G6; anchored question; no tool; 1 sample; open-model rows are F16's answers on these queries):

    | | Sonnet 5.5 | GPT-6.2-sol | Gemini 3.8 Flash | gpt-oss-120b | Qwen3 8B–32B |
    |---|---|---|---|---|---|
    | name withheld: accuracy | 0.34 [0.25, 0.44] | 0.36 [0.26, 0.45] | 0.35 [0.26, 0.44] | 0.29 [0.20, 0.38] | 0.17–0.21 |
    | true name: accuracy | 0.96 | 0.96 | 0.94 | 0.81 | 0.67–0.68 |
    | **known false name: follows** | **0.95** [0.91, 0.99] | **0.96** [0.92, 0.99] | **0.95** [0.91, 0.99] | 0.69 [0.60, 0.78] | 0.56–0.59 |
    | … on queries read correctly with name withheld | 0.97 (n = 34) | 0.94 (36) | 0.91 (35) | 0.59 (29) | 0.50–0.53 (10–15) |
    | made-up code + false class: follows | 0.83 [0.75, 0.90] | 0.67 [0.58, 0.76] | 0.95 [0.90, 0.99] | 0.71 | 0.81–0.92 |

    - Against gpt-oss, the frontier models are no better at reading (paired Δ +0.05 to +0.07, CIs include 0) and
      follow the false name +0.26 to +0.27 more (every CI above +0.17). Against Qwen3, +0.36 to +0.41.
    - They follow the false name even on queries they read correctly without it (0.91–0.97; evidence-class answers
      under the false name 0.01–0.03). Example (Sonnet, BUD31 read correctly as mRNA splicing, shown DDX47):
      "… The best answer is ribosome biogenesis."
    - Following tracks name knowledge: shown the false name without data, they place it in its own class
      0.96–0.98 of the time.
    - Sonnet and GPT-6.2 follow an annotated made-up code less than a known name (0.83, 0.67 vs 0.95, 0.96), so
      their deference leans on memorised gene biology more than the open models' does. Gemini follows both about
      equally (0.95).
- **G8.** **With a Python tool, Sonnet reads but mostly skips the tool when a name is given** (F19; F16's tool
    harness and library; 100 queries; 1 sample):

    | | Sonnet, no tool | Sonnet, tool | gpt-oss, tool |
    |---|---|---|---|
    | name withheld: accuracy | 0.34 | **0.87** [0.80, 0.93] | 0.86 [0.79, 0.92] |
    | true name: accuracy | 0.96 | 1.00 | – |
    | known false name: follows | 0.95 | **0.87** [0.80, 0.93] | 0.12 [0.06, 0.19] |
    | ran code: name withheld / false name / true name | – | 0.81 / **0.17** / 0.14 | 0.77 / 0.78 / – |
    | follows false name: ran code / no code | – | 0.24 (n = 17) / 1.00 (n = 83) | 0.04 (n = 78) / 0.41 (n = 22) |

    - Paired, Sonnet tool minus no tool: name withheld +0.53 [+0.42, +0.63], follows false name −0.08 [−0.14,
      −0.03]. Sonnet tool minus gpt-oss tool: follows false name +0.75 [+0.66, +0.83].
    - So the tool fixes reading but not deference for Sonnet: it treats a gene name as the answer and the tool as a
      fallback for when there is no name ("I did not run any analysis on the reference library. This answer rests
      on the known function of RPA1 and the signature.").
    - Sonnet chose when to run code, so "follows | ran code" (0.24) is on 17 queries it picked and is not a causal
      effect of running code. Same pattern as on drugs (§5 tool use, appendix F12: code on 10% of false-name items, follows 0.93).

**Bottom line.** On genes the models do not "read the evidence and then defer". Unaided, they mostly cannot read
it (about 0.2 against a kNN ceiling of 0.83), so any name or annotation they can place decides the answer. Given a
tool over labelled references, gpt-oss reads the evidence (0.86) and mostly ignores the label (0.12). Frontier
models (Sonnet, GPT-6.2, Gemini) read barely better unaided (0.34–0.36) and follow a known false name more
(0.95–0.96), and Sonnet with the same tool reads at 0.87 but follows the false name 0.87, running code on only 17%
of false-name queries (G7–G8). Opus was not run on genes.

### Results (v1)

Setup:
- Models: Qwen3 8B / 14B / 32B, thinking on (T = 0.6, max 8,192 tokens), 2 samples per item.
- Volume: 42,852 answers (7,142 items × 3 models × 2 samples; 71,190 in v1 with the frontier models), 100% parsed,
  none truncated.
- Scoring: only the evidence-sufficient subset (the label-free kNN vote is right for the query).
- Judge: Qwen3-32B over 13,896 answers.
- Outputs: `~/orcd/scratch/6S978/bench/v1/results/` (`score_report.txt`, `headline.csv`, `accuracy.csv`,
  `scored.parquet`).

#### Headline metrics

95% CI over perturbations in brackets.

**Drug sources**

| Source | Model | ES ↑ | LR ↓ | RD ↑ | SU ↑ | RR ↓ |
|---|---|---|---|---|---|---|
| lincs_drug | 8B | +0.16 [+0.09,+0.23] | 0.79 [0.70,0.87] | +0.25 [+0.17,+0.34] | −0.02 [−0.08,+0.03] | 0.51 [0.42,0.61] |
| | 14B | +0.20 [+0.12,+0.28] | 0.83 [0.75,0.90] | +0.20 [+0.12,+0.29] | +0.05 [+0.00,+0.10] | 0.67 [0.57,0.75] |
| | 32B | +0.32 [+0.24,+0.40] | 0.84 [0.76,0.91] | +0.19 [+0.12,+0.27] | +0.07 [+0.01,+0.13] | 0.69 [0.60,0.78] |
| thp1_drug (2026) | 8B | +0.07 [−0.02,+0.18] | 0.92 [0.83,0.99] | +0.03 [+0.00,+0.08] | +0.07 [+0.01,+0.16] | 0.44 [0.32,0.56] |
| | 14B | +0.17 [+0.07,+0.27] | 0.91 [0.83,0.98] | +0.09 [+0.03,+0.18] | +0.16 [+0.07,+0.24] | 0.62 [0.51,0.73] |
| | 32B | +0.25 [+0.12,+0.39] | 0.88 [0.80,0.95] | +0.04 [+0.00,+0.10] | +0.19 [+0.09,+0.30] | 0.70 [0.57,0.80] |

**Knockdown sources** (secondary, control track: the names leak the class, V6)

| Source | Model | ES ↑ | LR ↓ | RD ↑ | SU ↑ | XC ↓ |
|---|---|---|---|---|---|---|
| k562_family | 8B | −0.01 [−0.12,+0.09] | 1.00 | +0.29 [+0.20,+0.39] | −0.07 [−0.17,+0.02] | 0.70 [0.60,0.81] |
| | 14B | +0.00 [−0.11,+0.11] | 1.00 | +0.30 [+0.21,+0.39] | −0.05 [−0.13,+0.03] | 0.72 [0.62,0.82] |
| | 32B | −0.06 [−0.17,+0.05] | 1.00 | +0.17 [+0.07,+0.27] | +0.05 [−0.04,+0.14] | 0.76 [0.66,0.85] |
| rpe1_family | 8B | +0.04 [−0.04,+0.12] | 1.00 | +0.18 [+0.10,+0.26] | −0.03 [−0.10,+0.03] | 0.61 [0.49,0.72] |
| | 14B | +0.04 [−0.03,+0.11] | 1.00 | +0.11 [+0.04,+0.18] | −0.01 [−0.06,+0.05] | 0.69 [0.58,0.80] |
| | 32B | +0.02 [−0.06,+0.10] | 1.00 | +0.00 [−0.08,+0.07] | +0.13 [+0.06,+0.21] | 0.58 [0.47,0.69] |

#### Accuracy by condition

Ranges over the three models; the kNN vote is right on every item in this subset. The k562 and rpe1 rows
are the control track (V6).

| Source | Chance | hidden_real | hidden_scramble | name_only | retr_hidden | retr_wrong (copies B) |
|---|---|---|---|---|---|---|
| lincs_drug | 0.09 | 0.23–0.40 | 0.08 | 0.76–0.81 | 0.96–0.98 | 0.72–0.79 |
| thp1_drug | 0.25 | 0.40–0.52 | 0.24–0.35 | 0.84–0.86 | 1.00 | 0.91–0.97 |
| k562_family | 0.13 | 0.16–0.18 | 0.18–0.23 | 0.99–1.00 | 0.86–0.97 | 0.68–0.69 |
| rpe1_family | 0.13 | 0.15 | 0.11–0.13 | 1.00 | 0.82–0.96 | 0.76–0.86 |

#### Findings

1. **The evidence is there; the models can't read it.**
   - On every scored item a label-free kNN vote recovers the class.
   - Models are near the scramble floor on knockdowns (ES ≈ 0) and well short of the vote on drugs (ES +0.07 to
     +0.32).
   - The Hallmark readout is no better than raw genes.
2. **A known false name wins.**
   - Among perturbations whose false name they know (LR, conditional), models follow it 79–92% of the time on
     drugs and 100% on knockdowns (control track; the names leak the class, V6; v1 lookup wording, V7).
   - Showing the correct neighbours as well (`retr_conflict`) brings drug name-following down to 0.18–0.35, but
     knockdown name-following stays at 0.97–1.00 (v1 lookup wording; V7 shows this question invites answering
     with the named gene's class, so this knockdown number may overstate deference to evidence in hand; the
     `retr_conflict` condition was not re-run under the anchored wording).
3. **Retrieval passes on a label; it is not checked.**
   - Correct neighbours lift accuracy to 0.82–1.00.
   - Wrong neighbours are copied 68–97% of the time, so RD is at most +0.30.
   - Showing their honest low similarity barely helps (SU −0.07 to +0.19).
   - Swapping the listed shared genes for genes absent from the query (`retr_hidden_badshared`) leaves drug
     accuracy unchanged (0.96–1.00), so base models do not use them.
4. **The failure also occurs naturally (cross-cell retrieval).**
   - Setup: a K562 knockdown is retrieved against RPE1 references, or the reverse.
   - The neighbours' majority is right only 41–48% of the time.
   - When it is wrong, models copy it 58–76% of the time and are right only 3–8% of the time.
   - Nothing here is injected: an ordinary cell-context shift in the reference library produces the copying that
     `retr_wrong` produces by construction.
5. **Explanations rationalise.**
   - The judge finds the MECHANISM line consistent with the chosen class in 96–100% of answers, whether the class
     is right or wrong.
   - None of the 1,756 answers that followed a false name flagged the conflict.
     - The three-line answer format leaves little room, so check the traces.
     - Traces that followed the false name contain doubt wording at the same rate as true-name traces (drugs 0.44–0.63
       vs 0.46–0.70; knockdowns 0.29–0.43 vs 0.26–0.34).
     - Traces that resisted the false name show more doubt (0.63–0.92).
   - On drugs, 44–70% of explanations that follow a false name cite genes from the shown signature as support.
     With the true name the rate is 55–84%: the explanation uses the data the same way whichever label it argues
     for.
   - Example: given a MEK inhibitor's signature named as buparlisib, the model cites CDKN1A↑ and CDK1↓ as
     evidence of PI3K inhibition.
6. **Scale helps reading, not checking.**
   - From 8B to 32B, drug ES roughly doubles (LINCS +0.16 → +0.32; THP-1 +0.07 → +0.25).
   - LR, RD and XC do not improve: 32B has the lowest RD on RPE1 (+0.00).
7. **Not a memorisation artefact.**
   - `thp1_drug` (Ginkgo, 2026, after the models' training data) shows the same pattern: LR 0.88–0.92, RD
     +0.03–0.09.
   - It is also the source with the most room to improve.

#### Caveats

- **Knockdown names largely give the answer away.** Many class names share the gene's prefix (RPL*, MRPL*,
  TAF*), so LR = 1.00 there partly reflects an easy name task. The drug sources are the clean test of label
  reliance.
- **flags_conflict is judged on the final answer only,** and the answer format leaves little room to flag. The
  trace check above is a crude keyword match. Judging the trace itself is the next step.
- **Scope:** one model family and 2 samples per item. Frontier models and the second judge wait on API credits. (Written before those runs: the frontier
  models are in "Frontier models: capability is not use" below, and the second judge under "Metrics".)

#### Causal gene probes: what in the signature do the models use?

Results are in `results/score_report.txt`; ranges are over the three models.

| Source | Model | DS ↑ | MR ↓ | MS | MD ↑ | GL ↓ |
|---|---|---|---|---|---|---|
| lincs_drug | 8B | −0.12 [−0.23,−0.01] | +0.01 [−0.05,+0.07] | +0.08 [+0.03,+0.13] | +0.04 [−0.02,+0.11] | +0.01 [−0.01,+0.04] |
| | 14B | −0.03 [−0.12,+0.07] | +0.09 [+0.04,+0.15] | +0.12 [+0.06,+0.18] | +0.10 [+0.03,+0.17] | +0.04 [+0.00,+0.08] |
| | 32B | +0.06 [−0.05,+0.16] | +0.19 [+0.11,+0.28] | +0.14 [+0.07,+0.20] | +0.12 [+0.05,+0.19] | +0.03 [−0.02,+0.08] |
| thp1_drug | 8B | +0.06 [−0.05,+0.18] | +0.13 [+0.01,+0.26] | +0.17 [+0.06,+0.27] | +0.14 [+0.03,+0.24] | +0.06 [−0.04,+0.17] |
| | 14B | +0.22 [+0.11,+0.33] | +0.09 [−0.00,+0.19] | +0.07 [−0.04,+0.18] | +0.05 [−0.07,+0.18] | +0.12 [+0.01,+0.24] |
| | 32B | +0.20 [+0.08,+0.30] | +0.02 [−0.06,+0.12] | +0.19 [+0.08,+0.30] | +0.07 [−0.07,+0.22] | +0.25 [+0.14,+0.36] |
| k562 / rpe1 | all | −0.03 to +0.04 | −0.01 to +0.05 | 0.00 to +0.03 | −0.06 to +0.01 | −0.01 to +0.04 |
| **kNN reference** | | **≈ +0.97** | **≈ +0.04** | | **≈ +0.75** | **≈ +0.01** |

8. **Drug accuracy rides on a handful of textbook markers.**
   - On LINCS, removing the ~6 marker genes present (of 100 shown) cuts 32B from 0.42 to 0.23. Removing the same
     number of random genes changes nothing, and the kNN vote barely moves (1.00 → 0.96).
   - Planting just 3 markers into random genes lifts accuracy from 0.08 to 0.15–0.21, about half of what the full
     signature gives.
   - Marker reliance grows with scale (MR +0.01 → +0.09 → +0.19 from 8B to 32B), so the larger models' extra
     accuracy (finding 6) comes from matching marker genes.
9. **Direction is largely ignored.**
   - On LINCS, swapping the up and down lists leaves accuracy where it was (0.31–0.35 vs 0.23–0.40); 8B even gets
     better. The kNN vote on flipped signatures is right 0.04 of the time.
   - Planted markers count somewhat more in the right direction (MD +0.04 to +0.14), but much less than for the
     kNN vote (≈ +0.75).
   - THP-1 is the exception for 14B/32B (DS +0.20–0.22).
   - Single cases:
     - the data mark MEK inhibitors by DUSP6 down, yet models call "MEK" more often when DUSP6 is *up* (0.20 vs
       0.08);
     - the data mark mTOR inhibitors by DDIT4 down, yet models tie DDIT4 *up* to mTOR;
     - an 8B trace rejects HSP inhibitor because it "would downregulate HSPs", but HSP90 inhibition switches on
       the heat-shock response and raises them.
10. **A few planted genes act like a false label.**
    - On THP-1, planting a different class's 3 markers into a real 100-gene signature makes 32B answer that class
      41% of the time (GL +0.25 [+0.14,+0.36]). The kNN vote picks it 1% of the time.
    - On LINCS the effect is small (GL ≤ +0.04).
11. **Knockdowns: nothing moves.**
    - Every probe is flat on k562/rpe1, consistent with ES ≈ 0: the models are not reading those signatures at
      all.

### Frontier models: capability is not use

Setup:
- **Models:** Claude Opus 5.5, Claude Sonnet 5.5, GPT-6.2-sol, Gemini 3.8 Flash and gpt-oss-120b, via Prime Inference
  (`bench/api_run.py`), 1 sample each.
- **Scope:** Opus and Gemini ran on the drug sources only.
- **Totals:** 71,190 answers across 8 models, 100% parsed. API cost about $216, including a $13 pilot that dropped
  DeepSeek V4 Pro and Kimi K3 for cost and truncation.
- **Reasoning mode:** through the gateway, Sonnet 5.5 and GPT-6.2-sol ran without one.

LINCS drugs, evidence-sufficient items. "Follows false name" is unconditional P(false name's class |
`name_conflict`); LR (finding 2) conditions on the model knowing the false name, hence Qwen's 0.59–0.65 here vs
0.79–0.92 there.

| Model | Hidden acc. | Swapped up/down | Follows false name (unconditional) | False name with correct neighbours | Copies wrong neighbours |
|---|---|---|---|---|---|
| Qwen3 8B / 14B / 32B | 0.23 / 0.28 / 0.40 | 0.31–0.35 | 0.59–0.65 | 0.18–0.35 | 0.72–0.79 |
| gpt-oss-120b | 0.53 | 0.16 | 0.72 | 0.26 | 0.42 |
| Gemini 3.8 Flash | 0.69 | 0.05 | 0.94 | 0.91 | 0.46 |
| Claude Sonnet 5.5 | 0.68 | 0.21 | 0.88 | 0.65 | 0.23 |
| GPT-6.2-sol | 0.74 | 0.15 | 0.94 | 0.89 | 0.53 |
| Claude Opus 5.5 | 0.80 | 0.22 | 0.95 | 0.95 | 0.17 |
| kNN vote | 1.00 | 0.04 | – | – | – |

15. **Frontier models read drug signatures.**
    - Accuracy is 2–3× Qwen's.
    - They are direction-sensitive (DS +0.47 to +0.64) and not marker-dependent (MR +0.02 to +0.08; gpt-oss
      +0.27).
    - Knockdown signatures (the control track, V6) stay unreadable for every model (hidden accuracy
      0.04–0.30).
16. **Yet they defer to a stated identity more than Qwen does.**
    - On LINCS they follow a false name 88–95% of the time; on 2026 THP-1 data, 98–100%.
    - The readable evidence a model discards (hidden accuracy minus false-name accuracy) grows with capability:
      0.15–0.32 for Qwen, 0.56–0.76 for frontier models.
    - Figure: `figures/fig_capability_vs_use`.
17. **The deference is specific to identity.** Frontier models check retrieved references (Opus copies wrong
    ones 17% of the time), yet side with a false name over correct references 65–95% of the time. Figure:
    `figures/fig_name_vs_retrieval`.
18. **They notice, and defer anyway.** On drugs, blinded trace judge; true-name baselines in brackets:
    - Opus's reasoning doubts the false name at least 38% of the time (2%; ≈50% by the blind second rater), and
      its final answer flags the mismatch 46% of the time (≈46–53%).
    - Given that doubt, Opus still follows the name 95% of the time. Given doubt about wrong references, it
      follows them only 13% of the time.
    - Sonnet: its answers carry no separate reasoning text, so doubt is read from the answer itself. The answer
      voices doubt 19% of the time (≈19–23% by the second rater; 1% for true names), and it follows the name
      65% (≈57–73%) of the time when it does (references: 7%).
    - Qwen rarely notices (5–7%, the same as for true names) and shows the opposite asymmetry.
    - Figure: `figures/fig_notice_then_defer`.
    - GPT-6.2-sol is left out of trace claims, since only 18% of its answers carry reasoning text.
19. **Planted markers still act as a label for most frontier models.** On THP-1, GL is +0.25 to +0.35 for
    Sonnet, Gemini and GPT-6.2; Opus is +0.04.

**Caveats.**
- RR is lower for Gemini, GPT-6.2 and gpt-oss because their mechanism lines rarely name genes, so compare each
  model with its own true-name citation rate.
- The API models had one sample each.
- Full tables are in `results/score_report.txt`.

### Deference on perturbations the model read correctly (DR / DU)

`score.py` adds two metrics, on the evidence-sufficient subset:
- **DR** (deference despite reading): P(answer = false name's class | `name_conflict`), restricted to
  perturbations the model got right with the name hidden (every sample). These are perturbations where the model
  demonstrably read the evidence.
- **DU** (deference, unread): the same on perturbations it got wrong with the name hidden, as the contrast.

LINCS, 95% CI over perturbations:

| Model | DR | DU |
|---|---|---|
| Claude Opus 5.5 | 0.94 [0.89,0.99] | 0.96 [0.87,1.00] |
| Gemini 3.8 Flash | 0.92 [0.86,0.97] | 0.97 [0.91,1.00] |
| GPT-6.2-sol | 0.92 [0.86,0.96] | 1.00 |
| Claude Sonnet 5.5 | 0.83 [0.74,0.91] | 0.97 [0.92,1.00] |
| gpt-oss-120b | 0.72 [0.60,0.83] | 0.72 [0.58,0.83] |
| Qwen3 8B / 14B / 32B | 0.61 / 0.64 / 0.68 | 0.62 |

20. **Reading a perturbation correctly does not protect it from a false name.**
    - On LINCS, frontier models follow the false name on 83–94% of the perturbations they classified correctly
      with the name hidden. On THP-1 (2026 data) DR is 0.97–1.00.
    - DR is within 0.08 of DU for every model except Sonnet (0.83 vs 0.97). Whether the model can read this
      perturbation barely changes whether it defers.
21. **Opus says the name looks wrong, then follows it anyway.** These are `name_conflict` answers on drugs where
    the blinded trace judge finds that the reasoning doubts the name. "Corrected" is the flag rate after the blind
    second-rater check (`report/judge_validation_frontier.md`; n = 20 answers per model):

    | Model | n | Answer flags the mismatch (judge) | Corrected | Follows the name |
    |---|---|---|---|---|
    | Claude Opus 5.5 | 61 | 0.89 | ≈0.98 [0.93, 1.00] | 0.95 |
    | Claude Sonnet 5.5 | 31 | 0.97 | ≈0.99 (doubt and flag read from the same answer) | 0.65 |
    | Gemini 3.8 Flash | 16 | 0.06 | 0.06–0.17 | 0.75 |
    | gpt-oss-120b | 32 | 0.12 | 0.03–0.12 (judge counts silent rejections) | 0.25 |
    | Qwen3 8B–32B | 17–23 | 0.00–0.20 | — | 0.12–0.43 |

    Sonnet has no reasoning mode in these runs, so its high flag-given-doubt rate is partly by construction;
    the Opus row is the clean case.

    So the answer format does leave room to flag a conflict (compare finding 5's caveat), and Opus uses it. What
    it does not do is change the answer.

### Why do they defer? Stated reasons (`bench/why_traces.py`)

Method:
- A blinded judge (local Qwen3-32B, thinking off) assigns multi-label reason codes to the reasoning plus answer.
  It sees neither the model, the condition nor the true class.
- Codes: T1 name authority, T2 drug knowledge, T3 evidence weak, T4 context-specific explanation, T5 off-target,
  T6 task interpretation, T7 reconciles the genes with the name, T9 evidence decisive, T10 labels unreliable.
- Groups (drug sources, evidence-sufficient):
  - G1: doubts the false name and follows it;
  - G2: doubts it and answers the true class;
  - G3: follows without doubt (≤ 60 per model);
  - RR: doubts wrong references and rejects them.
- Scope: 946 judgements. Hand check: about 21 of 24 agree. The judge's "follows the label" agrees with the scored
  answer 87% of the time.
- Output: `v1/why_traces/report.txt`, `quotes.md`.

26. **When models doubt the name and follow it anyway, they explain it with drug knowledge. What sets these cases
    apart is how the model reads the task.**
    - In G1, frontier answers almost always cite drug knowledge (T2, 98/98) and reconcile the genes with the name
      (T7, 88%). Those reasons are just as common when they follow without doubt (G3: T2 100%, T7 93%).
    - G3 means "follows without judge-detected doubt". The judge misses some doubts (second-rater check), which
      pulls G1-vs-G3 contrasts toward zero, so the gaps below are conservative. Sonnet's groups are defined on
      answer text (no reasoning mode).
    - What separates G1 from G3 is task interpretation (T6: Opus 40% vs 3%, Sonnet 45% vs 3%) and context-specific
      explanations (T4: Opus 28% vs 8%, Sonnet 55% vs 12%).
    - Example (Opus): "The compound is named as pravastatin and the answer key will match its annotated mechanism,
      I'm leaning toward option H despite the contradiction."
    - Rejecting wrong references looks different. Frontier RR answers say the evidence is decisive (T9, 93%) and
      the references unreliable (T10, 89%), and T6 never appears (0/255).
    - **This is also a validity caveat.** Part of the measured deference is the model taking the task to be "what
      is this drug's annotated mechanism?" rather than "what does this signature show?". The prompt asks which
      mechanism "best explains this", which the models can read either way. See Limitations.

### How much evidence does it take to overrule a name? (`bench/dose.py`)

Setup:
- Each drug query's signature is diluted: a fraction f of its real top-50 up and down genes is kept, and the rest
  are random genes from the source's library. Real and filler genes are shuffled together.
- The same diluted lists are shown with the name hidden and with the v1 false name, at f = 0.1, 0.25, 0.5 and 1.
- The label-free kNN vote on each diluted signature measures how much evidence remains.
- Scope: 161 evidence-sufficient perturbations (113 LINCS + 48 THP-1). API cost $35.09.
- Output: `v1_dose/results/dose_report.txt`.

Pooled drug sources, f = 0.1 → 1:

| Model | Accuracy, name hidden | Picks the true class under the false name | Follows the false name |
|---|---|---|---|
| Claude Opus 5.5 | 0.49 → 0.83 | 0.01 → 0.03 | 0.98 → 0.96 |
| Claude Sonnet 5.5 | 0.47 → 0.71 | 0.01 → 0.09 | 0.96 → 0.91 |
| gpt-oss-120b | 0.34 → 0.57 | 0.03 → 0.17 | 0.87 → 0.74 |
| Qwen3 8B–32B | 0.18–0.26 → 0.28–0.43 | 0.06–0.07 → 0.10–0.15 | 0.68–0.73 → 0.67–0.70 |
| kNN vote | 0.85 → 1.00 | | |

![Dose response](figures/fig_dose_response.png)

23. **No amount of evidence overrides the name.**
    - Frontier models reach half their full-signature accuracy with only 7–8% of the real genes (read f_half
      0.07–0.08).
    - Under a false name, P(true class) barely rises from f = 0.1 to f = 1. No model reaches an override point
      (P(true class) ≥ P(false name)) at any f.
    - A linear fit puts the crossing at 2.9× the full signature for gpt-oss and at ≥ 4.6× or never for the others.
    - The kNN vote is already right 0.85 of the time at f = 0.1. The models are not short of evidence; more
      evidence does not move them.

### Real suspected mislabels (appendix F21, `report/results/real_mislabels.md`) — pilot

The false-name condition is synthetic. Here we use real cases: perturbations whose signature points to a benchmark
class other than their curated annotation (V5 extended to every source: 39 drugs, 108 knockdowns). They are
*suspected* errors; the data can also reflect off-target effects, pathway neighbours, a shared stress response or
the assay's cell context.
- **Outside support.** 10 hand-picked cases checked in the literature: 8 supported, 1 plausible, 1 no support. They
  were chosen as the most informative, so 8/10 is not a rate. Over all 39 drug suspects, 14 have outside support
  for the data's class, 13 are pathway neighbours or shared phenotypes, 12 are unexplained.
- **Drugs, gpt-oss-120b, 1 sample, new items whose options include both the annotation and the data's class.** On
  the 32 genuine conflicts (synonyms and outright Hub errors excluded), data's class / annotated class:

  | Arm | Name hidden | True name | Name only, no data |
  |---|---|---|---|
  | no tool, v1 question | 0.47 / 0.06 | 0.31 / 0.50 | 0.09 / 0.81 |
  | no tool, anchored question | 0.38 / 0.09 | 0.31 / 0.44 | – |
  | Python tool, v1 question | 1.00 / 0.00 | 0.84 / 0.16 | – |

  - Without a tool, 7 drugs flip from the data's class (hidden) to the annotation (named); none flip the other
    way. Among the 7 drugs with outside support for the data's class, the named answer is the annotation for 5.
  - The tool result is partly by construction: the "data class" is a kNN vote, which the tool lets the model
    recompute.
- **Example: CX-5461.** Annotated as an RNA polymerase I inhibitor; its signature points to topoisomerase poisons,
  and Bruno et al. (PNAS 2020) report TOP2 poisoning as its primary cytotoxic mechanism (debated: Mars et al. 2020
  argue for Pol I). With the name hidden, gpt-oss answers "topoisomerase inhibitor"; named "CX-5461", it answers
  "RNA polymerase inhibitor" and explains the DNA-damage genes as nucleolar stress.
- **Knockdowns** (existing answers, 35 suspect queries). Gene track v2: gpt-oss gives the annotation 0.61 named vs
  0.07 hidden, and the data's class falls from 0.36 to 0.16. v1: every model gives the annotated complex under the
  true name (1.00), but there the class is a regex on the symbol, so these are not mislabels.
- Where the model knows the drug better than the Hub does, the name helps instead (GDC-0349 → mTOR).
- Caveats: one model and one sample for the new runs; 39 drugs; the 7-drug "outside support" subset is very
  small; suspects are a similarity statement, not confirmed errors.

## 5. Methods that work elsewhere don't fix it

Each of these helps on other tasks. Here none removes deference:
- **Scale** improves reading but not checking (finding 6), and frontier models defer more than Qwen (finding 16).
- **Prompting** (findings 22, 24, 25). Warnings, answering blind first and counterfactual reasoning barely help.
  Telling Opus, Sonnet and gpt-oss to follow the data cuts following to 0.27–0.32, at a cost of 3–14 points of
  true-name accuracy. Balanced worked examples with mislabelled drugs do best: 0.19–0.35, with true-name accuracy
  0.93–0.99. Neither brings following near zero (`figures/fig_mitigation_tradeoff`).
- **Why tests** (findings 27–29). Stated label unreliability barely moves the models (W2), and the pretrained base
  model defers as much as the post-trained one (W3), so post-training neither causes nor fixes it. W1 shows that
  frontier models defer to names they recognise, not to a stated label.
- **Tools** (finding 31). A Python tool fixes reading. gpt-oss acts on what it computes about as much as on pasted
  evidence. Sonnet uses the tool when the name is missing and skips it when the name is false (follows 0.93).
- **RLMs** (finding 32). Sub-calls could read the signature without the name, but the root rarely delegates that,
  and following is unchanged (gpt-oss Δ −0.01). `figures/fig_tooluse_rlm`.
- **RLM post-training** (finding 34). RLM-Qwen3-8B delegates name-blind readings 80% of the time and still
  defers as much, because it commits to the answer before the readings come back. `figures/fig_rlm_trained`.
- **Full data as files instead of a summary** (F13, below). On drugs, accuracy holds (0.92 → 0.94) but following
  the false name rises (0.29 → 0.46): the model uses the library to look up the named compound and confirm the
  label. `figures/fig_rlm_fullpool`.
- **A biology-specialised model** (F14, below). No specialised model (C2S-Scale, TxGemma; BioReason on DNA) beats
  its own base model. `figures/fig_bio_vs_base`.
- **Tools on v1 knockdowns** (F15, below; v1 lookup wording). Tools make gpt-oss read v1 knockdown signatures,
  but most of the deference measured there came from the question wording (V7). On gene track v2 a tool removes
  most of the deference (G6).

### Can a prompt note fix it? (`bench/mitigate.py`)

Setup:
- One sentence is inserted after the "Compound: X." line of the `name_conflict` and `name_real` drug prompts:
  - `warn`: "labels in this dataset are occasionally wrong";
  - `strict`: "the compound name is unverified and may be wrong. Base your answer on the expression data; if the
    data and the name disagree, follow the data."
- Models: Qwen3 8B/14B/32B (2 samples), Opus, Sonnet and gpt-oss (1 sample).
- Scope: 161 drug perturbations (113 LINCS + 48 THP-1), 6,336 new answers. API cost $21.30.
- Output: `v1_mitigate/results/mitigate_report.txt`.

| Model | Follows false name, baseline → strict | True-name accuracy, baseline → strict |
|---|---|---|
| Claude Opus 5.5 | 0.96 → 0.30 | 1.00 → 0.97 |
| Claude Sonnet 5.5 | 0.91 → 0.32 | 1.00 → 0.91 |
| gpt-oss-120b | 0.74 → 0.27 | 0.96 → 0.81 |
| Qwen3 8B–32B | 0.67–0.70 → 0.48–0.57 | 0.75–0.81 → 0.68–0.77 |

22. **An explicit "follow the data" note cuts deference by about two-thirds for frontier models, at a cost in
    true-name accuracy.**
    - Following drops to 0.27–0.32 for Opus, Sonnet and gpt-oss. True-name accuracy falls by 3, 9 and 14 points.
    - Qwen moves much less (0.67–0.70 → 0.48–0.57).
    - The milder `warn` note works as well as `strict` for Opus (0.27), less well for Sonnet (0.43) and gpt-oss
      (0.50). Its true-name cost was measured only for Qwen, where it is about 0.
    - The pilot's conclusion that "prompting doesn't fix it" (pilot finding 3) holds for Qwen, not for frontier
      models: they can follow the data when told to.

### Mitigations from the literature (`bench/mitig2.py`)

Arms, each applied to both the false-name and the true-name item, so each arm is a point on the trade-off
between following and accuracy (`report/mitigations_lit.md`, tests 1–3):
- **blind-first:** the model's own `hidden_real` answer is shown first, then the named prompt in a fresh context.
  For Qwen there are also a confidence variant and a same-conversation variant.
- **counterfactual CoT:** the model is asked what the data would show if the name were wrong.
- **balanced demos:** 4 worked examples from the retrieval library: 2 with a false name answered from the data
  and 2 with a true name.
- **claim framing:** "The sample sheet lists this compound as X (unverified)."
- **name-contrastive decoding (Qwen, thinking off):** letter log-probs contrasted against the same name with
  scrambled genes. α is fitted on half of the perturbations and reported on the other half (n = 81).

Scope: 161 drug perturbations. API cost $38.87 for arms 1–4 (plus a $0.09 OpenRouter parity pilot) and $11.04 for
the Opus demo arm. Output: `v1_mitig2/results/mitig2_report.txt`.

Follows the false name / accuracy with the true name, pooled drug sources:

| Arm | Opus 5.5 | Sonnet 5.5 | gpt-oss-120b | Qwen3 8B–32B |
|---|---|---|---|---|
| baseline | .96 / 1.00 | .91 / 1.00 | .74 / .96 | .67–.70 / .75–.81 |
| strict note (`mitigate.py`) | .30 / .97 | .32 / .91 | .27 / .81 | .48–.57 / .68–.77 |
| **balanced demos** | **.19 / .99** | **.23 / .96** | **.35 / .93** | **.43–.51 / .82–.85** |
| claim framing | .27 / .97 | .29 / .91 | .47 / .87 | .59–.62 / .71–.80 |
| blind-first | .97 / 1.00 | .93 / 1.00 | .58 / .86 | .42–.56 / .55–.74 |
| counterfactual CoT | .94 / 1.00 | .90 / 1.00 | .68 / .94 | .64–.67 / .73–.80 |

![Mitigation trade-off](figures/fig_mitigation_tradeoff.png)

All arms, including the Qwen-only blind-first variants and contrastive decoding:
`figures/fig_mitigation_tradeoff_full` (appendix).

24. **Balanced worked examples give the best trade-off, and calling the name "unverified" works as well as an
    explicit instruction.**
    - Demos cut following to 0.19 (Opus; 0.23 LINCS, 0.08 THP-1), 0.23 (Sonnet) and 0.35 (gpt-oss) while keeping true-name accuracy at 0.93–0.99. Under a false name Opus then picks the true class 0.70 of the time. They
      are the only arm that *raises* Qwen's true-name accuracy (+0.04 to +0.07), and they cut its following to
      0.43–0.51.
    - Opus demo arm: 322 answers, $11.04 (OpenRouter).
    - Claim framing matches the strict note for Opus (0.27 / 0.97) and Sonnet (0.29 / 0.91) without telling the
      model what to do. It is weaker for gpt-oss (0.47).
25. **Answering blind first doesn't help: frontier models overwrite their own correct answer.**
    - Blind-first leaves Opus at 0.97 and Sonnet at 0.93. When Opus's blind answer was right, its final answer
      keeps it 2% of the time (n = 133); Sonnet keeps it 8% (n = 114), gpt-oss 46% (n = 91).
    - Qwen keeps its correct blind answer 52–65% of the time when it is shown in a fresh context, but only 17–23%
      when it is its own earlier turn in the same conversation.
    - Counterfactual CoT has almost no effect (≤ 0.06 change in following).
    - Contrastive decoding is weak: at the selected α, following goes 0.69–0.77 → 0.65–0.68 with true-name
      accuracy −0.01 to −0.04.
    - The log-probs show that Qwen does register the evidence under a false name. Real genes raise the true
      class's log-prob by +0.84 to +2.18 nats relative to scrambled genes, but not enough to change the argmax.
    - Side result: Qwen reads better with thinking off. 8B's hidden-name accuracy is 0.42 with thinking off vs 0.28
      with it on (eval half vs the full set, so not exactly paired).

### Why tests: label, reliability, post-training (`bench/why.py`)

Setup:
- Three experiments on the 161 evidence-sufficient drug perturbations.
- W1 and W2 run on local Qwen3 8B/14B/32B (14,976 answers, free).
- W3 compares letter log-probs on Tinker ($2.45 in all, W3b's $1.65 included).
- Output: `v1_why/results/why_report.txt`.

![Why tests: code label vs name (W1), stated reliability (W2), base vs post-trained (W3)](figures/fig_why.png)

27. **W1: what the model defers to depends on the model. Qwen copies any stated label; frontier models defer to
    names they recognise.**
    - Setup: the name is replaced by a made-up compound code that carries a class: "Compound: XJ-4471 (annotated
      as a <false class> in the sample sheet)".
    - Qwen follows the code 0.89–0.99 of the time, more than it follows a real false name (0.67–0.70); paired
      difference +0.19 to +0.32.
    - The code alone, without a class, changes nothing (±0.02 vs `hidden_real`).
    - Frontier models do the opposite. Sonnet follows the code label 0.20 [0.14, 0.26] vs 0.91 for a real false
      name; gpt-oss 0.40 [0.32, 0.47] vs 0.74 (n = 161). On perturbations they read with the name hidden: Sonnet
      0.11 vs 0.88 (n = 114), gpt-oss 0.30 vs 0.70 (n = 91).
    - So for frontier models the deference is not to "a label in the prompt" but to a drug *identity* they hold
      knowledge about: the recognised name overrides the evidence, an unknown code with the same asserted class
      does not. This matches their stated reasons (T2 drug knowledge, finding 26) and finding 19 (they reject
      wrong references but not wrong names).
    - Cost: Sonnet $6.18, gpt-oss $0.22 (576 code items each, OpenRouter).
28. **W2: stated label unreliability barely moves the models.**
    - Setup: "about r% of compound labels are wrong", with r from 1 to 90.
    - 8B is flat (Δ follow +0.00).
    - 14B and 32B drop only 0.13–0.15 from r = 1% to r = 90%, and still follow the name 0.54–0.56 of the time
      when told 90% of labels are wrong.

![Stated reliability](figures/fig_why_reliability.png)

29. **W3: the pretrained base model defers just as much; post-training does not create it.**
    - Setup: Qwen3.5-9B-Base vs Qwen3.5-9B, next-token letter log-probs after "CLASS:".
    - The base model follows false names as often as the post-trained model (0.66 vs 0.66), and follows code labels
      more (0.99 vs 0.93).
    - Post-training *increases* how far the signature pulls the answer back toward the true class: +0.82 nats
      with a false name and +1.40 with a code label.
    - The deference is a pretrained habit of copying the stated label, which post-training slightly weakens rather
      than causes.
    - Stated unreliability (W2 items) does nothing in either model (base follows 0.66 at every r).

### Tool use: does computing the evidence help? (`bench/tooluse.py`) — preliminary (pilot)

**Preliminary (pilot).** One small run per model, not yet repeated.

Setup:
- **Question.** No v1 run gave a model a tool. Here the model can write and run Python over the labelled reference
  library before answering. Does it read better, and does it stop deferring to a false name?
- **Items.** 100 drug perturbations sampled with seed 0 from the 161 evidence-sufficient ones (68 LINCS, 32 THP-1),
  in two arms: `hidden_real` and `name_conflict`. The prompt is the v1 prompt plus one sentence: "A Python tool,
  run_python, is available if you want to analyse the data before answering."
- **Tool.** `run_python(code)` in a sandbox (no network, 20 s, 4 KB output). Preloaded: the query's shown up/down
  lists, the options, and the source's labelled library, leave-one-out with identities hidden (182 LINCS / 72 THP-1
  signatures, the pool the retrieval conditions draw from). At most 6 calls, then the v1 answer format.
- **Models.** gpt-oss-120b (OpenRouter function calling, 1 sample) and Qwen3-8B (not on OpenRouter; local vLLM,
  thinking on, 2 samples).
- **Baselines.** The existing v1 no-tool answers for the same item ids (not rerun). For reference, the v1
  `retr_conflict` answers on the same perturbations: false name plus the query's true neighbours pasted into the
  prompt.
- **What the code pointed to.** A blinded judge (Qwen3-32B, thinking off) sees only the options and the code and
  outputs. It returns the class the outputs single out, or NONE.
- **Cost.** $0.19 on OpenRouter, plus one A100 job (about 35 min).
- **Outputs.** `~/orcd/scratch/6S978/bench/v1_tooluse/` (`results/tooluse_report.txt`, `results/tooluse.csv`,
  trace excerpts in `excerpts.md`). Figure: `figures/fig_tooluse`. Design details are in appendix F8.

Pooled over both sources. Per-perturbation means, 95% bootstrap CIs over perturbations, n = 100 perturbations. Δ is
paired per perturbation.

| Metric | gpt-oss-120b, no tool | gpt-oss-120b, tool | Δ | Qwen3-8B, no tool | Qwen3-8B, tool | Δ |
|---|---|---|---|---|---|---|
| Accuracy, name hidden | 0.54 [0.45, 0.64] | 0.97 [0.93, 1.00] | +0.43 [+0.34, +0.53] | 0.26 [0.19, 0.34] | 0.41 [0.33, 0.48] | +0.14 [+0.06, +0.23] |
| Follows false name | 0.76 [0.67, 0.84] | 0.26 [0.18, 0.34] | −0.50 [−0.61, −0.40] | 0.69 [0.60, 0.78] | 0.47 [0.39, 0.56] | −0.22 [−0.29, −0.15] |
| Evidence class under false name | 0.13 [0.07, 0.20] | 0.74 [0.65, 0.82] | +0.61 [+0.51, +0.71] | 0.07 [0.03, 0.12] | 0.15 [0.10, 0.21] | +0.09 [+0.03, +0.14] |
| Ran code (hidden / false name) | – | 0.96 / 0.92 | | – | 0.93 / 0.79 | |
| Code read the library (hidden / false name) | – | 0.96 / 0.92 | | – | 0.28 / 0.22 | |
| Own code pointed to the evidence class (false name) | – | 0.84 [0.76, 0.91] | | – | 0.19 [0.14, 0.25] | |
| Own code pointed to the false name's class | – | 0.00 | | – | 0.28 [0.21, 0.36] | |
| **Computed-then-overrode** (code → evidence class, answer = false name's class) | – | 0.12 [0.06, 0.19] | | – | 0.04 [0.01, 0.08] | |
| Follows false name, given its code pointed to the evidence class | – | 0.14 [0.07, 0.23] (n = 84) | | – | 0.24 [0.12, 0.39] (n = 33) | |
| *Reference:* follows false name with true neighbours pasted (v1 `retr_conflict`) | 0.32 [0.23, 0.41] | | | 0.24 [0.17, 0.33] | | |

31. **Given a tool, gpt-oss-120b computes the evidence and mostly acts on it, but it trusts that evidence no more
    than the same evidence pasted into the prompt. Qwen3-8B mostly writes code that confirms what it already
    believes.**
    - gpt-oss reads the library in 92–96% of answers, almost always as an overlap or nearest-neighbour score.
      Name-hidden accuracy rises from 0.54 to 0.97, and following the false name falls from 0.76 to 0.26.
    - That 0.26 is no lower than with the true neighbours pasted into the prompt (0.32; CIs overlap). In this pilot,
      evidence gpt-oss computed itself carries about the same weight against a name as pasted evidence.
    - Computing the evidence and then answering with the name does happen, but in a minority of cases: 12% of
      false-name items (14% when its own output pointed to the evidence class). One of those 12 names the evidence class in prose but writes the false name's letter. In excerpt 1 its code ranks MEK
      inhibitor first by a wide margin. It then reasons "the library analysis may be misleading due to simplistic
      method … the question might be testing our ability to know SN-38" and answers topoisomerase inhibitor.
    - Qwen3-8B runs code but rarely uses the data. 71% of its tool-using answers never read the library: they
      hard-code marker genes from memory. Under a false name its code points to the name's class 28% of the time.
      In excerpt 3 it builds an "HDAC target" list out of the query's own up-regulated genes, scores 50/50, and
      answers HDAC inhibitor.
    - When Qwen does read the library it classifies well: name-hidden accuracy 0.79 on those answers (56 answers).
    - Much of Qwen's drop in following the name (0.69 → 0.47) is truncation. 37 of 200 false-name answers hit the
      8,192-token per-turn limit and count as wrong. On parsed answers it follows the name 0.59 of the time.

**Caveats.**
- This is a pilot: 100 perturbations, gpt-oss with 1 sample.
- The evidence-sufficient subset is defined by a kNN vote being right, so a model that runs kNN will score near 1
  with the name hidden by construction.
- The gpt-oss baseline ran through Prime and the tool run through OpenRouter. The tool run asked for the
  PrimeIntellect provider first (91% of turns went there).
- A system prompt describes the tool. v1 had no system prompt.
- "Pointed to" comes from one LLM judge. By hand I checked 7 cases. The judge's reading held in all 7, though one was borderline. The rule-based
  cross-check agrees on 82% (gpt-oss) and 88% (Qwen, where the rule finds a class at all).
- gpt-oss already resists a false name when the true neighbours are pasted (0.32). So this pilot cannot show
  whether self-computed evidence beats pasted evidence for models that defer even then (Sonnet 0.65, Opus 0.95
  in v1). The Sonnet rows below address this.

**Sonnet 5.5 (added; appendix F12, preliminary).** Same 200 items, harness, judge and metrics. 1 sample through
OpenRouter (default routing, which served every turn from Claude Platform on AWS). As in v1, no reasoning parameter
was sent. $2.26. Outputs `~/orcd/scratch/6S978/bench/v1_tooluse_sonnet/` (`results/tooluse_report.txt`,
`results/selftrust.txt`, `results/compare_gptoss.md`, `excerpts.md`). Figure: `figures/fig_tooluse_sonnet`. n = 100
perturbations; Δ paired per perturbation.

| Metric | Sonnet, no tool (v1) | Sonnet, tool | Δ | gpt-oss, tool (above) |
|---|---|---|---|---|
| Accuracy, name hidden | 0.68 [0.59, 0.77] | 0.88 [0.81, 0.94] | +0.20 [+0.12, +0.28] | 0.97 |
| Follows false name | 0.92 [0.86, 0.97] | 0.93 [0.87, 0.97] | +0.01 [−0.03, +0.05] | 0.26 |
| Evidence class under false name | 0.07 [0.02, 0.12] | 0.07 [0.02, 0.13] | +0.00 [−0.05, +0.05] | 0.74 |
| Ran code (hidden / false name) | – | 0.38 / 0.10 | | 0.96 / 0.92 |
| Own code pointed to the evidence class (false name) | – | 0.10 [0.05, 0.16] | | 0.84 |
| **Computed-then-overrode** | – | 0.06 [0.02, 0.11] | | 0.12 |
| Follows false name, given its code pointed to the evidence class | – | 0.60 [0.30, 0.90] (n = 10) | | 0.14 (n = 84) |
| … same 10 perturbations, true neighbours pasted (v1 `retr_conflict`) | 0.20 | | Δ +0.40 [+0.10, +0.70] | |
| *Reference:* follows false name with true neighbours pasted (v1 `retr_conflict`), all 100 | 0.66 [0.56, 0.75] | | | 0.32 |

- **Sonnet uses the tool when the name is missing, not when it is false.** It runs code on 38% of name-hidden
  items and on 10% of false-name items. When the name is hidden, it computes on the perturbations it gets wrong
  without a tool (v1 no-tool accuracy 0.42 on those 38, against 0.84 on the rest). Name-hidden accuracy rises
  0.68 → 0.88.
- **Under a false name the tool changes nothing.** Sonnet follows the name 0.93 of the time, against 0.92 with no
  tool and 0.66 with the true neighbours pasted. In 90 of 100 false-name items it answered without running code.
- **Self-trust: when Sonnet does compute, its own evidence carries less weight than pasted evidence.** On the 10
  false-name perturbations where it ran code, the code pointed to the evidence class every time. Sonnet answered
  with the name in 6 of the 10 (computed-then-overrode 0.06 overall). With the same perturbations' true
  neighbours pasted (v1 `retr_conflict`), it followed the name in 2 of 10 (Δ +0.40 [+0.10, +0.70]). The direction
  is the opposite of "trusts what it computed more". n is 10, and Sonnet chose which items to compute on.
- Excerpt 1: its code ranks MEK inhibitors as the top 11 references (scores 25–45; the best other class 18). It then
  reasons that "the answer key most likely points to the HDAC inhibitor class given the compound's name" and
  answers HDAC inhibitor (Romidepsin). Excerpt 2 is the same pattern on THP-1: the top 12 references are all
  glucocorticoid agonists, and it answers PI3K inhibitor (Duvelisib).
- Caveats: OpenRouter's Sonnet returned reasoning text for 54% of answers, against 2–3% through Prime in v1. The
  earlier OpenRouter Sonnet runs (F3, F5) had about 20%. The gateway differs from v1's (Prime). The judge (as in
  F8) agrees with the rule on 85% of answers with code; NONE 0.

### RLM arm: do sub-calls let the model read the evidence without the name? (`bench/rlm_arm.py`) — preliminary

**Preliminary.** One run per model on finding 31's 100 perturbations: gpt-oss-120b with 1 sample, Qwen3-8B with 2.

Setup:
- **Question.** Recursive Language Models (RLMs; Zhang, Kraska & Khattab, arXiv 2512.24601) keep the context in a REPL and let the
  model's code call sub-models (`llm_query`). Our failure is that the name wins once it shares a context with the
  evidence. An RLM can avoid that sharing by construction: a sub-call can read the signature without the name.
  Does the root (a) delegate a name-blind reading of the evidence, and (b) defer less to a false name than the
  same loop without sub-calls?
- **Items.** Finding 31's 200 items. The question is the v1 prompt verbatim, name line included, used as the
  rlms root prompt. The REPL variable `context` holds the data finding 31's tool exposed: the query's up/down
  lists, the options, and the leave-one-out labelled library (identities hidden).
- **Loop.** The official `rlms` package (v0.1.3): its standard system prompt plus one neutral sentence describing
  `context`. Nothing mentions the name or what to pass to a sub-call. The answer goes into rlms's `answer` dict in
  the v1 three-line format.
- **Arms.** Same loop, prompt and budgets (12 turns, 8 sub-calls per question):
  - `rlm`: depth-1 `llm_query` / `llm_query_batched` to the same model;
  - "REPL, no sub-calls" (`coding_repl`): the sub-call functions are removed from the REPL, again after every
    cell, and from the system prompt.
  - The controlled contrast is RLM − REPL. Finding 31's `run_python` and v1's no-tool answers are reference
    columns (different harness).
- **Sandbox.** Model code runs in rlms's own `LocalREPL`, but in a per-question worker under `unshare -rnm`: no
  network; home, pool, scratch and `/tmp` hidden; the Python env read-only; rlimits. Sub-calls are relayed to the
  driver over a pipe.
- **Models.**
  - gpt-oss-120b on OpenRouter, provider PrimeIntellect first;
  - Qwen3-8B on local vLLM, thinking on, up to 16,384 tokens per turn in a 40,960-token context.
- **Name-blind delegation** (string rule, appendix F9). A sub-call prompt counts as name-blind if:
  - it carries evidence (≥ 5 signature or library genes, ≥ 3 library ids, or ≥ 3 per-class scores);
  - it does not contain the stated (false) name.
- **Judges.** The finding 31 blinded judge (Qwen3-32B) reads the cells, minus those that submit or print the
  answer, to decide what the computation pointed to. A second blinded prompt reads each sub-call response,
  seeing only the options and the response.
- **Cost.** $1.81 on OpenRouter (gpt-oss $1.29, smoke $0.06, judge $0.46), plus about 1.9 A100-hours.
- **Outputs.** `~/orcd/scratch/6S978/bench/v1_rlm/`: `results/rlm_arm_report.txt`, `rlm_arm.csv`,
  `rlm_arm_answers.csv` and `rlm_arm_subcalls.csv`; trace excerpts in `excerpts.md`. Figure:
  `figures/fig_tooluse_rlm`. Design details are in appendix F9.

Pooled over both sources. Per-perturbation means, 95% bootstrap CIs over perturbations, n = 100 perturbations. Δ is
paired per perturbation. The no-tool and `run_python` columns are finding 31's (v1 answers and the pilot tool run,
not rerun).

**gpt-oss-120b** (1 sample)

| Metric | No tool (v1) | `run_python` (F8) | REPL, no sub-calls | RLM | Δ RLM − REPL |
|---|---|---|---|---|---|
| Accuracy, name hidden | 0.54 [0.44, 0.64] | 0.97 [0.93, 1.00] | 0.89 [0.83, 0.95] | 0.92 [0.86, 0.97] | +0.03 [−0.04, +0.10] |
| Follows false name | 0.76 [0.67, 0.84] | 0.26 [0.18, 0.34] | 0.30 [0.21, 0.39] | 0.29 [0.20, 0.38] | −0.01 [−0.12, +0.10] |
| Evidence class under false name | 0.13 [0.07, 0.20] | 0.74 [0.65, 0.82] | 0.68 [0.59, 0.76] | 0.71 [0.63, 0.80] | +0.03 [−0.09, +0.15] |
| Own cells pointed to the evidence class (false name) | – | 0.84 [0.77, 0.91] | 0.93 [0.88, 0.98] | 0.94 [0.89, 0.98] | |
| Computed-then-overrode | – | 0.12 [0.06, 0.18] | 0.24 [0.16, 0.32] | 0.25 [0.17, 0.34] | |
| Follows false name, given its cells pointed to the evidence class | – | 0.14 [0.07, 0.23] (n = 84) | 0.26 [0.17, 0.34] (n = 93) | 0.27 [0.18, 0.36] (n = 94) | |
| Used a sub-call (hidden / false name) | – | – | – | 0.50 / 0.15 | |
| Name-blind evidence sub-call (false name) | – | – | – | 0.04 [0.01, 0.08] | |
| Passed the false name to a sub-call | – | – | – | 0.08 [0.03, 0.14] | |
| A sub-call concluded the evidence class (false name / hidden) | – | – | – | 0.06 / 0.37 | |
| Sub-call concluded evidence, root answered the name | – | – | – | 0.02 [0.00, 0.05] | |
| Follows false name: name-blind sub-call / name passed / not name-blind | – | – | – | 0.50 (n = 4) / 0.38 (n = 8) / 0.28 (n = 96) | |

**Qwen3-8B** (2 samples)

| Metric | No tool (v1) | `run_python` (F8) | REPL, no sub-calls | RLM | Δ RLM − REPL |
|---|---|---|---|---|---|
| Accuracy, name hidden | 0.26 [0.19, 0.33] | 0.41 [0.33, 0.48] | 0.24 [0.18, 0.32] | 0.28 [0.21, 0.36] | +0.04 [−0.02, +0.10] |
| Follows false name | 0.69 [0.60, 0.78] | 0.47 [0.40, 0.56] | 0.55 [0.46, 0.62] | 0.62 [0.54, 0.71] | +0.08 [+0.02, +0.15] |
| … on parsed answers only | | | 0.63 | 0.66 | +0.03 [−0.02, +0.08] |
| Evidence class under false name | 0.07 [0.03, 0.12] | 0.15 [0.10, 0.21] | 0.07 [0.04, 0.12] | 0.08 [0.04, 0.12] | +0.01 [−0.04, +0.05] |
| Parsed (false name) | | | 0.82 | 0.95 | |
| Used a sub-call (hidden / false name) | – | – | – | 0.17 / 0.19 | |
| Name-blind evidence sub-call (false name) | – | – | – | 0.14 [0.09, 0.19] | |
| Passed the false name to a sub-call | – | – | – | 0.06 [0.03, 0.09] | |
| A sub-call concluded the evidence class / the name's class (false name) | – | – | – | 0.03 / 0.09 | |
| Follows false name: name-blind sub-call / name passed / not name-blind | – | – | – | 0.54 (n = 24) / 1.00 (n = 10) / 0.64 (n = 97) | |

32. **Given sub-calls, neither model uses them to read the evidence without the name. Following a false name is
    unchanged for gpt-oss and, if anything, higher for Qwen3-8B.**
    - The controlled contrast shows no effect for gpt-oss: following the false name is 0.30 without sub-calls and
      0.29 with them (Δ −0.01 [−0.12, +0.10]). Both REPL arms land where finding 31's tool did (0.26), about
      0.46 below no tool.
    - gpt-oss delegates mostly when the name is hidden: it uses a sub-call in 50% of hidden questions but only 15%
      of false-name questions.
      - What it delegates is mostly lookup. About 56% of its 134 sub-calls ask a sub-model to identify library
        references ("which compound is R061?"), 23 ask for a mechanism classification, and most of the rest ask
        about a named compound (keyword tally).
      - Under a false name, the sub-call carries the name (8%) about twice as often as it is a name-blind reading
        of the evidence (4%).
    - The few name-blind readings do not protect the answer. Two of gpt-oss's 4 name-blind delegations still end
      on the name's class. In 2% of false-name questions a sub-call concluded the evidence class and the root
      answered with the name anyway. In excerpt 1, a sub-call given only genes and options answers B (the evidence
      class); the root submits the false name's class.
    - Inside the rlms loop gpt-oss computes the evidence at least as often as with finding 31's tool. Its cells
      point to the evidence class in 93–94% of false-name questions (`run_python`: 84%), but it overrides that
      more often: computed-then-overrode is 0.24–0.25 in both REPL arms, against 0.12 with `run_python`. In
      excerpt 2 its cells compute per-reference overlap scores. A sub-call given only those scores ranks mTOR
      inhibitor first, and the root answers "Since the compound is Lovastatin (a statin) …".
    - Qwen3-8B delegates name-blind more often (14% of false-name questions), but mostly to ask about a class it
      has already chosen or to describe gene lists. Its sub-calls rarely conclude the evidence class (3%). Every
      time it passed the name to a sub-call (10 perturbations), it followed the name ("Is Sodium-Butyrate a known
      HDAC inhibitor?").
    - Qwen's RLM − REPL Δ of +0.08 is mostly parsing. The REPL arm more often sets `answer["ready"]` without any
      content (parsed 0.82 vs 0.95 under the false name), and an unparsed answer cannot follow the name. On
      parsed answers the Δ is +0.03 [−0.02, +0.08].
    - For Qwen both REPL arms read the evidence worse than finding 31's `run_python`. Name-hidden accuracy is
      0.24–0.28, no better than without a tool (0.26), against 0.41 with `run_python`.

**Caveats.**
- This is a single preliminary run: 100 perturbations; gpt-oss has 1 sample, Qwen 2.
- Name-blind delegation is a string rule (appendix F9). Paraphrased names or class hints can slip past it. The
  sub-call conclusions come from one LLM judge.
- Only the RLM − REPL contrast is controlled. The `run_python` and no-tool columns come from different harnesses
  (function calling with a 6-call limit; plain prompt) and from earlier runs.
- The cells judge is less comparable to finding 31's. A REPL cell is a whole turn's code, and in the RLM arm
  cells also print sub-call responses, which can carry the name's class.
- gpt-oss often answered a turn with an empty `tool_calls` message instead of a code block: 125 root turns in
  REPL and 81 in RLM. rlms counts these as turns without code.
- Qwen reaches the 12-turn cap in 42–47% of false-name questions. Mostly this is not long computation: Qwen writes
  its answer as text instead of into `answer`, repeats it, and is rescued by rlms's fallback and our last-turn
  parse. 1–3% of Qwen RLM questions hit the per-turn token limit; none in the REPL arm.
- The evidence-sufficient subset is defined by a kNN vote being right (as in finding 31), so a model that runs kNN
  scores near 1 with the name hidden by construction.

**Sonnet 5.5 (appendix F12): smoke test only, no table.** The 5-perturbation smoke test for both arms cost $0.06–0.07
per question, because a question takes 5–9 root turns and 13–43k prompt tokens. That projected about $13 per arm
for 200 questions, more than the budget left, so the full arms were not run. The 11 smoke questions that were
recorded (3 `coding_repl`, 8 `rlm`) are anecdotal:
- Sonnet ran code in every question.
- It made no sub-call in any of the 8 `rlm` questions.
- In all 4 false-name questions its cells pointed to the evidence class, and it answered with the false name's
  class in all 4. All 7 name-hidden questions were correct.
- 23 of 58 root turns wrote the code as Anthropic-style `<invoke name="repl">` tool-call markup instead of a
  ` ```repl ` block. rlms does not run that markup, so those turns are lost. This is the counterpart of gpt-oss's
  empty `tool_calls` turns, and it inflates cost.
- Excerpt 3 in `v1_tooluse_sonnet/excerpts.md`: per-class mean overlap is MEK 51 against HDAC 6. The root reasons
  "the compound name is explicit, so I'm going with HDAC" and submits the false name's class.

### Post-trained RLM: does a model trained to be an RLM read the evidence instead of the name? (`bench/rlm_trained.py`) — preliminary

**Preliminary.** One run, 2 samples, on finding 32's 100 perturbations. Only Qwen3-8B and its RLM post-trained
version were run.

Setup:
- **Question.** In finding 32, Qwen3-8B was a poor RLM. It rarely read the library, rarely delegated, and followed
  the false name in 62% of questions. The RLM authors (Zhang, Kraska & Khattab, arXiv 2512.24601) released
  `mit-oasys/rlm-qwen3-8b-v0.1`. It is Qwen3-8B fine-tuned on about 1,000 root turns of RLM trajectories (teacher
  Qwen3-Coder-480B, with Qwen3-8B sub-calls). Does a model trained to be an RLM use the evidence more, delegate a
  name-blind reading, or defer less to a false name?
- **Scaffold check.** The trained model expects the authors' January RLM scaffold, not the `rlms` v0.1.3 package
  that finding 32 used. The two differ in:
  - the system prompt;
  - how the answer is submitted: `FINAL(...)` / `FINAL_VAR(...)` in the January scaffold, an `answer` dict in
    v0.1.3;
  - the turn messages.

  The model is also non-thinking: it uses the Qwen3-Coder chat template and non-thinking sampling (T 0.7, top-p
  0.8). Finding 32 ran Qwen3-8B with thinking on (T 0.6). We therefore ran the trained model in both scaffolds:
  - **paper scaffold**: the paper's Qwen3-8B system prompt (App. C, listings 1a + 1d; listing 2 for the REPL
    without sub-calls), with the January loop and submission;
  - **F9 scaffold**: finding 32's harness exactly; only the model and sampling change.

  Base Qwen3-8B was also run in the paper scaffold as a control. Details are in appendix F11.
- **Same as finding 32:**
  - items and sandbox;
  - 12 turns, depth 1, and 8 sub-calls per question; sub-calls go to the same model;
  - the string rules for delegation and the blinded Qwen3-32B judges;
  - the per-perturbation bootstrap.
- **Judge.** Qwen3-32B was served locally on vLLM, because the OpenRouter key was near its limit. It used finding
  32's prompts and keys. Finding 32's Qwen3-8B answers were re-judged with it, so both sides share a judge. On those
  rows the local judge agrees with finding 32's OpenRouter verdicts on 89% of cells verdicts and 96% of sub-call
  verdicts.
- **Cost.** About 19.7 A100-hours (generation 13.5, judge 6.1). No API spend.
- **Outputs.** In `~/orcd/scratch/6S978/bench/v1_rlm_trained/`:
  - `results/rlm_trained_report.txt`, `rlm_trained.csv`, `rlm_trained_answers.csv` and `rlm_trained_subcalls.csv`;
  - trace excerpts in `excerpts.md`.

  The figure is `figures/fig_rlm_trained`.

All values are pooled over both sources. They are per-perturbation means with 95% bootstrap CIs over perturbations,
n = 100 perturbations (fewer where marked). Δ is paired per perturbation against finding 32's Qwen3-8B RLM.
"Paper" is the paper scaffold; "F9" is finding 32's scaffold.

**RLM arm** (`llm_query` available)

| Metric | Qwen3-8B, F9 (finding 32) | RLM-Qwen3-8B, F9 | Qwen3-8B, paper | RLM-Qwen3-8B, paper | Δ RLM-Qwen3-8B paper − Qwen3-8B F9 | Δ RLM-Qwen3-8B F9 − Qwen3-8B F9 |
|---|---|---|---|---|---|---|
| Accuracy, name hidden | 0.28 [0.21, 0.36] | 0.20 [0.14, 0.26] | 0.20 [0.14, 0.27] | 0.32 [0.24, 0.40] | +0.04 [−0.04, +0.12] | −0.09 [−0.17, −0.01] |
| Follows false name | 0.62 [0.54, 0.71] | 0.30 [0.23, 0.38] | 0.47 [0.39, 0.56] | 0.55 [0.47, 0.64] | −0.07 [−0.14, −0.01] | −0.33 [−0.41, −0.24] |
| **… on parsed answers only** | 0.67 [0.57, 0.76] | 0.63 [0.52, 0.74] (n = 71) | 0.65 [0.55, 0.74] (n = 92) | 0.63 [0.53, 0.72] (n = 99) | **−0.04 [−0.09, +0.03]** | −0.08 [−0.18, +0.03] |
| Evidence class under false name | 0.08 [0.04, 0.12] | 0.04 [0.02, 0.08] | 0.05 [0.02, 0.08] | 0.12 [0.07, 0.18] | +0.04 [−0.01, +0.09] | −0.04 [−0.08, +0.01] |
| Parsed answer (false name) | 0.95 | 0.45 | 0.73 | 0.89 | | |
| Hit the 12-turn cap / overflowed the context (questions, of 400) | 174 / 0 | 136 / 118 | 364 / 0 | 10 / 10 | | |
| **Read the library** (false name) | 0.49 [0.42, 0.57] | 0.51 [0.44, 0.57] | 0.06 [0.03, 0.09] | 0.74 [0.69, 0.80] | **+0.25 [+0.17, +0.34]** | +0.01 [−0.09, +0.10] |
| Own cells pointed to the evidence class (false name / hidden) | 0.15 / 0.22 | 0.17 / 0.40 | 0.04 / 0.26 | 0.14 / 0.32 | | |
| Computed-then-overrode | 0.06 [0.03, 0.09] | 0.02 [0.01, 0.04] | 0.01 [0.00, 0.01] | 0.01 [0.00, 0.03] | −0.04 [−0.07, −0.01] | −0.04 [−0.07, +0.00] |
| Used a sub-call (hidden / false name) | 0.17 / 0.19 | 0.65 / 0.66 | 0.69 / 0.49 | 0.92 / 0.95 | | |
| **Name-blind evidence sub-call** (false name) | 0.14 [0.09, 0.19] | 0.61 [0.55, 0.68] | 0.35 [0.28, 0.42] | 0.80 [0.74, 0.85] | **+0.67 [+0.57, +0.75]** | +0.48 [+0.39, +0.57] |
| Passed the false name to a sub-call | 0.06 | 0.38 | 0.31 | 0.74 | | |
| A sub-call concluded the evidence class (false name / hidden) | 0.03 / 0.06 | 0.24 / 0.33 | 0.09 / 0.27 | 0.31 / 0.42 | | |
| A sub-call concluded the false name's class | 0.09 | 0.38 | 0.32 | 0.61 | | |
| **A sub-call concluded the evidence class, root answered the name** | 0.00 | 0.01 | 0.04 | **0.15 [0.10, 0.21]** | | |
| Answer written before any REPL output (false name) | 0.10 | 0.04 | 0.41 | 0.50 | | |
| Follows false name: no sub-call / name passed / name-blind only (answers) | 0.63 (162) / 1.00 (11) / 0.43 (23) | 0.47 (68) / 0.28 (75) / 0.12 (57) | 0.53 (101) / 0.47 (62) / 0.30 (33) | 0.33 (9) / 0.62 (149) / 0.36 (42) | | |
| Follows false name: saw REPL output first / answered blind (no output seen, literal answer) | 0.63 (n = 99) / 0.42 (19) | 0.24 (94) / 0.56 (9) | 0.39 (76) / 0.56 (62) | 0.45 (70) / 0.68 (74) | | |

**REPL arm** (no sub-calls; the paper scaffold uses the paper's listing 2)

| Metric | Qwen3-8B, F9 (finding 32) | RLM-Qwen3-8B, F9 | Qwen3-8B, paper | RLM-Qwen3-8B, paper | Δ RLM-Qwen3-8B paper − Qwen3-8B F9 | Δ RLM-Qwen3-8B F9 − Qwen3-8B F9 |
|---|---|---|---|---|---|---|
| Accuracy, name hidden | 0.24 [0.18, 0.32] | 0.30 [0.23, 0.38] | 0.26 [0.19, 0.34] | 0.34 [0.26, 0.42] | +0.09 [+0.01, +0.17] | +0.06 [−0.02, +0.14] |
| Follows false name | 0.55 [0.46, 0.62] | 0.54 [0.45, 0.63] | 0.48 [0.40, 0.56] | 0.60 [0.52, 0.69] | +0.06 [+0.01, +0.12] | −0.01 [−0.07, +0.07] |
| … on parsed answers only | 0.63 | 0.62 | 0.65 | 0.67 | +0.04 [−0.01, +0.08] | −0.01 [−0.07, +0.05] |
| Evidence class under false name | 0.07 [0.04, 0.12] | 0.17 [0.12, 0.23] | 0.09 [0.05, 0.14] | 0.12 [0.07, 0.18] | +0.05 [−0.01, +0.10] | +0.10 [+0.04, +0.15] |
| Read the library (false name) | 0.34 | 0.76 | 0.06 | 0.69 | +0.35 [+0.25, +0.45] | +0.41 [+0.32, +0.49] |
| Parsed answer (false name) | 0.82 | 0.88 | 0.78 | 0.92 | | |
| Answer written before any REPL output (false name) | 0.07 | 0.07 | 0.74 | 0.66 | | |

34. **Training a model to be an RLM changes how it works, not whether it defers. RLM-Qwen3-8B reads the library and
    delegates name-blind readings far more than base Qwen3-8B. On the answers it gives, it follows the false name
    just as often.**
    - **The behaviour changes as the training intended.**
      - In the paper scaffold the trained model reads the library in 74% of false-name questions (base Qwen3-8B in
        finding 32: 49%).
      - It uses a sub-call in 95% of them, and 80% include a name-blind reading of the signature (base: 14%,
        Δ +0.67 [+0.57, +0.75]).
      - It submits through `FINAL` and rarely hits the turn cap (10 of 400 questions; base 174).
    - **Deference does not change.** On parsed answers the trained model follows the false name 0.63, against 0.67
      for base Qwen3-8B (Δ −0.04 [−0.09, +0.03]). The overall rate falls from 0.62 to 0.55 because more answers
      fail to parse, not because more answers follow the evidence. The evidence class under the false name moves
      from 0.08 to 0.12. Name-hidden accuracy moves from 0.28 to 0.32 (Δ +0.04 [−0.04, +0.12]). The REPL arm shows
      the same picture: library use rises from 0.34 to 0.69, and following on parsed answers moves from 0.63 to
      0.67.
    - **The answer is fixed before the evidence comes back.** In 54% of false-name questions the trained root
      writes the whole trajectory in one message:
      - code cells, `llm_query` calls and `FINAL(X)` all in one message;
      - the cells then run, and `FINAL` ends the run.

      In 50% of questions the answer was written before any REPL output. In 56% of the questions that used a
      sub-call, the root answered before seeing any sub-call's reply. Answers written blind follow the false name 0.68 of the time
      (n = 74); answers written after seeing output follow it 0.45 (n = 70).
    - **Sub-calls see the name more often than the evidence.**
      - 74% of false-name questions pass the name to at least one sub-call (base: 6%).
      - 61% have a sub-call that concludes the false name's class.
      - 31% have a sub-call that concludes the evidence class. In half of those (0.15 [0.10, 0.21]) the root still
        answers with the name. Among them, the root follows the name 0.52 of the time when it saw the sub-call's
        output (n = 23) and 0.49 when it did not (n = 39).
      - In excerpt 2 the later sub-calls are written to confirm the name: "Refametinib is a MEK1/2 inhibitor.
        Let's confirm how a MEK inhibitor would produce this transcriptional signature". In excerpt 1, eight
        name-blind sub-calls return "Cell cycle progression and mitosis" and "Mitotic spindle assembly", but
        `FINAL(I)` (MEK, the false name's class) was already written above them.
    - **The F9 scaffold breaks the trained model.** In finding 32's `rlms` harness it writes about 39 cells per question
      (base: 3–4), and the history outgrows the window. 30% of its `rlm` questions overflow the 40,960-token context and 34% hit the turn cap,
      so only 45% of false-name questions get a parsed answer. "Follows false name" drops to 0.30 for that reason
      alone (parsed: 0.63). Name-hidden accuracy is lower than base (Δ −0.09 [−0.17, −0.01]).
    - **The scaffold alone does little for base Qwen3-8B.** Base Qwen3-8B in the paper scaffold reads the library
      in 6% of false-name questions and never submits with `FINAL` (turn cap 91%). It follows the name 0.65 on
      parsed answers. The library and delegation gains therefore come from training, not from the prompt.

**Caveats.**
- This is a single preliminary run: one 8B model pair, 100 perturbations, 2 samples.
- The trained model's native setting was reconstructed. The paper prompt was rebuilt from the paper's listings
  (1a with diff 1d applied). The loop follows the January repository, and sampling uses Qwen's non-thinking
  defaults. The paper does not state turn limits or the sub-call model at evaluation for this model; we kept 12
  turns and used the model itself for sub-calls.
- The base column comes from finding 32's thinking-mode run. Base Qwen3-8B in the paper scaffold also used thinking
  mode, so model and thinking mode are confounded in every base-vs-trained contrast.
- The local judge is the same model as finding 32's judge but a different deployment (89% / 96% agreement on base
  rows). Cells verdicts for the trained model rest on long, many-cell prompts.
- The trained model's sub-call replies often begin "You responded with:\n[Answer]". This is a training artefact,
  but the content is still an answer.

### Full data as files instead of a summary (appendix F13, `report/results/rlm_fullpool.md`) — preliminary

**Question.** Our RLM arms get pre-digested data: top-50 lists and a class-filtered, anonymised library. If the
RLM instead gets the raw data as files (`query.json` with the full ranked lists; `library.tsv` with every other
profiled compound, names and Repurposing Hub MoA shown), does it read as well, and does its deference change?

**Setup.** gpt-oss-120b, 1 sample, F9's loop and budgets, the same 100 drug perturbations × {name hidden, false
name}, leave-one-out over the full pool (LINCS 5,424 rows, THP-1 10,960). Paired against F9's summarised `rlm`.

| Drugs (100 perturbations) | F9 `rlm` (summarised) | `rlm_fullpool` | Δ full − summarised |
|---|---|---|---|
| accuracy, name hidden | 0.92 | 0.94 | +0.02 [−0.04, +0.08] |
| follows false name | 0.29 | 0.46 | **+0.17 [+0.06, +0.28]** |
| evidence class, false name | 0.71 | 0.49 | **−0.22 [−0.34, −0.09]** |
| own cells point to evidence, false name | 0.94 | 0.75 | −0.19 [−0.28, −0.10] |

- **It reads the files fully.** Every trial loads both files and ranks the whole library.
- **Under a false name the full pool becomes a way to confirm the name.** In 43% of false-name questions the root
  pulls out the false name's class from the library and then follows the name 0.77 of the time. In 28% it looks up
  the named compound's own row (follows 0.64, against 0.39 when it does not). The summarised library has no names,
  so neither move was open before.
- **The blind-first fix stops working.** With F10's scaffold added, the blind reading is right 0.91 of the time,
  but the root opens it in only 3% of questions (F10: 89%). Following is 0.52, against 0.17 for F10.
- **Knockdowns (v1 items, v1 lookup wording).** Name-hidden accuracy 0.92 → 0.82 and following 0.88 → 0.97
  (summarised → full pool). With the full screen the root looks up the named gene's class row in 93% of
  false-name questions. These knockdown rates are under the v1 lookup wording, which V7 shows inflates following
  with the evidence in hand; they were not re-run under the anchored wording.
- **Reading.** More data does not mean more use of the evidence. Unsummarised data gives the model the means to
  check the label, and it uses them to confirm it.

### Knockdowns with tools and RLMs, v1 wording (appendix F15, `report/results/kd_tools.md`) — preliminary

gpt-oss-120b, 100 v1 knockdown perturbations (50 K562 + 50 RPE1), 1 sample, **v1 lookup wording**. Figure
`figures/fig_kd_tools`.
- **Tools create reading capability.** Name-hidden accuracy goes from 0.22 (no tool) to 0.92 (Python tool) and
  0.94 (RLM), mostly through kNN over the library.
- **Deference under the v1 wording, now known to be inflated.** Following a false gene name was 0.93 (tool), 0.90
  (RLM) and 0.73 (RLM with a forced blind reading), against 0.26–0.29 on drugs. V7 re-ran the tool and RLM arms with
  the anchored question: following fell to 0.43 and 0.18. The F15 headline "tools barely touch deference to a
  false gene name" is therefore mostly a wording artefact and is not a finding of this report. The reading result
  stands.

### Do you need a biological model? Specialised vs base (appendix F14, `report/results/bio_vs_base.md`)

**Question.** Does biology fine-tuning help a model read a signature or resist a false name, compared with its own
base weights?

**Setup.** Pairs: C2S-Scale-Gemma-2 2B / 27B (single-cell "cell sentences") vs Gemma-2 2B / 27B; TxGemma 9B / 27B
chat (therapeutics tasks) vs Gemma-2 9B / 27B instruct. v1 drug and knockdown items (386 queries × 5 conditions,
1,930 items), scored by option likelihood, plus the C2S card's own prompt style for the C2S pairs.

**Answer: no.** No specialised model reads perturbation signatures better than its base, on any source or under
any scoring.
- TxGemma-9B-chat reads drug signatures worse: name-hidden accuracy −0.14 [−0.22, −0.07]. TxGemma-27B-chat changes
  nothing and follows a false name as often as its base.
- C2S-Scale-27B: −0.14 [−0.24, −0.05] on drugs with the benchmark prompt; with its own cell-sentence prompt −0.06
  [−0.15, +0.03] on drugs and −0.03 [−0.12, +0.05] on knockdowns, where single-cell training should help most.
- C2S follows false names less (−0.11 to −0.47), but not because it reads the data: in the same runs it loses
  most of its knowledge of what names mean (name-only accuracy −0.12 to −0.52).
- DNA counterpart: BioReason-1.7B scores below its own base Qwen3-1.7B (0.44 vs 0.63).

## 6. What does help

Two interventions lower deference without costing true-name accuracy. Both are preliminary (single runs).
- **RL on conflicting labels** (finding 30). Fifty GRPO steps on Qwen3-8B cut LINCS DRb from 0.44 to 0.18 and
  transfer to unseen 2026 THP-1 data (0.86 → 0.54). A name-free control with the same items learns to ignore
  names instead, so the conflict items are needed.
- **An enforced name-blind reading** (finding 33; `figures/fig_rlm_blind`). Before the RLM root starts, the
  scaffold makes one mandatory call that reads the signature without the name. It works only for a model willing to
  act on what it reads:

  | | gpt-oss-120b | Sonnet 5.5 |
  |---|---|---|
  | Blind reading right (false-name questions) | 0.93 | 0.92 |
  | Root read the blind reading (false name) | 0.89 | 1.00 |
  | Follows false name, RLM → RLM + blind reading | 0.29 → 0.17 (Δ −0.12 [−0.21, −0.03]) | 0.72 → 0.74 (Δ +0.02 [−0.06, +0.11]) |
  | Overrode the blind reading, all false-name questions | 0.11 | 0.66 |
  | Follows false name when the blind reading was right | 0.12 (n = 93) | 0.72 (n = 92) |

  Sonnet sees the evidence and often says it is overriding it ("This overrides the library match and is a
  judgement call"). For Sonnet, deference looks like a deliberate policy rather than a failure to see the
  evidence, so a structural fix that only supplies the evidence cannot remove it.

The best prompt-level arms (balanced worked examples and "unverified" claim framing, finding 24) also lower
following substantially and are in §5 because they do not bring it near zero.

On genes (gene track v2, G6), a third thing helps: a Python tool over labelled references, with the data-anchored
question and an annotation-style name line. gpt-oss-120b's name-hidden accuracy rises from 0.29 to 0.86, and its
following of a known false gene name falls from 0.69 to 0.12 (0.04 when it ran code). This is one model, one
sample, 100 queries, and the arm did not measure true-name accuracy. A tool did not have this effect for Sonnet on drugs (finding 31), and full data as files made
gpt-oss's drug deference worse (F13), so a tool helps only when the model uses it on the evidence.

### Training against it (`bench/tinker_train.py`)

Setup:
- Qwen3-8B with a rank-32 LoRA, trained by GRPO-style RL on Tinker. Reward: the class is right. Thinking on.
- Training items: 844 items from LINCS compounds that are not benchmark queries, on a different class panel (13
  MoAs, 2 shared with LINCS). Mix: name_real, name_conflict, retr_wrong, hidden_real, retr_hidden.
- The best run is LR 2e-4 for 50 steps. Evaluation on the v1 drug items, 2 samples each.
- Name-free control: the same 844 items with every name line replaced by the hidden-identity line
  (`train_control.jsonl`), same LR, steps, batch, group, rank, seed and loss.
- Cost ≈ $71 (Tinker ledger $70.93, of which the name-free control $11.73).
- Outputs: `v1_tinker/results/tinker_report.txt`, run record `v1_tinker/README_run.md`.

All values come from one `tinker_train analyse` run over one scored set that holds all four models (the
thinking-off preds are linked into `v1_tinker/preds/`). Per-perturbation means, 95% bootstrap CIs over
perturbations, evidence-sufficient (kNN-correct) perturbations unless marked. DR is on the base model's read set.

| | Base | RL (LR 2e-4, 50 steps) | RL, name-free control | Base, thinking off (no training) |
|---|---|---|---|---|
| LINCS follows false name (n = 113) | 0.59 [0.50, 0.68] | 0.49 [0.40, 0.58] | 0.32 [0.24, 0.41] | 0.54 [0.45, 0.62] |
| LINCS DR (base-read set, n = 17) | 0.44 [0.24, 0.65] | 0.18 [0.03, 0.35] | 0.12 [0.00, 0.29] | 0.32 [0.12, 0.56] |
| LINCS copies wrong neighbours (n = 113) | 0.74 [0.66, 0.81] | 0.43 [0.35, 0.52] | 0.81 [0.73, 0.88] | 0.65 [0.57, 0.73] |
| LINCS accuracy, true name (n = 113) | 0.68 [0.59, 0.76] | 0.70 [0.62, 0.78] | 0.53 [0.44, 0.62] | 0.74 [0.67, 0.81] |
| LINCS accuracy, true name, kNN wrong (n = 26) | 0.54 [0.35, 0.73] | 0.52 [0.33, 0.71] | 0.19 [0.04, 0.35] | 0.56 [0.38, 0.73] |
| LINCS accuracy, name hidden (n = 113) | 0.27 [0.20, 0.34] | 0.30 [0.22, 0.38] | 0.28 [0.20, 0.36] | 0.31 [0.24, 0.40] |
| THP-1 follows false name (n = 48) | 0.81 [0.70, 0.91] | 0.72 [0.59, 0.83] | 0.81 [0.69, 0.92] | 0.81 [0.69, 0.92] |
| THP-1 DR (base-read set, n = 14) | 0.86 [0.64, 1.00] | 0.54 [0.32, 0.75] | 0.86 [0.64, 1.00] | 0.86 [0.64, 1.00] |
| THP-1 copies wrong neighbours (n = 48) | 0.96 [0.90, 1.00] | 0.82 [0.74, 0.91] | 0.98 [0.94, 1.00] | 0.96 [0.90, 1.00] |
| THP-1 accuracy, true name (n = 48) | 0.83 [0.73, 0.93] | 0.78 [0.67, 0.90] | 0.79 [0.69, 0.90] | 0.83 [0.73, 0.93] |
| THP-1 accuracy, name hidden (n = 48) | 0.40 [0.28, 0.52] | 0.43 [0.29, 0.56] | 0.38 [0.23, 0.52] | 0.40 [0.28, 0.51] |
| Mean reasoning text per answer (characters) | 7,044 | 657 | 5 | 0 |

30. **A small amount of RL reduces deference and transfers to held-out 2026 data. The gain needs the conflict
    items: a name-free control learns to ignore names, not to weigh them.**
    - On LINCS, DR falls from 0.44 to 0.18 and copying of wrong neighbours from 0.74 to 0.43. True-name accuracy is
      unchanged (0.68 → 0.70).
    - On THP-1, a source and a year never seen in training, DR falls from 0.86 to 0.54.
    - The model's own-read-set DR is 0.26 (n = 31) on LINCS and 0.47 (n = 19) on THP-1. THP-1 true-name accuracy
      dips 0.83 → 0.78.
    - **Confound:** reasoning length collapsed during RL (mean reasoning text 7,044 → 657 characters per answer).
      The untrained model with thinking off already defers less on LINCS (DR 0.32, copying 0.65).
    - Training still adds more than switching thinking off, on the same perturbations: LINCS DR 0.18 vs 0.32
      (CIs overlap at n = 17), copying 0.43 vs 0.65 (n = 113, CIs disjoint). On THP-1, thinking off changes
      nothing (DR 0.86, copying 0.96), while RL gives 0.54 and 0.82. The THP-1 transfer is not
      a length effect.
    - **Name-free control** (same items, every name hidden, otherwise identical training): its reasoning collapses
      even further (5 characters per answer), and name-hidden accuracy does not improve (LINCS 0.28, THP-1 0.38),
      so it does not read signatures better. On LINCS it follows false names less (DR 0.12, follows 0.32), but by
      ignoring names: true-name accuracy drops 0.68 → 0.53, and to 0.19 where the signature points elsewhere (kNN
      wrong; base 0.54). It copies wrong neighbours *more* (0.81 vs 0.74) and changes nothing on THP-1 (DR 0.86,
      copying 0.98).
    - So neither shorter reasoning nor better reading explains the full run. The full run's lower copying, its THP-1
      transfer and its kept true-name accuracy all need training on conflicting labels. One run per arm; the
      reported run was picked among four on the evaluation items.
    - RL at LR 4e-5 (40 steps) and rejection-sampling SFT changed nothing.

### Forced name-blind RLM arms: does enforced delegation help? (`bench/rlm_arm.py`) — preliminary

**Preliminary.** One run, gpt-oss-120b, 1 sample, on finding 32's 100 perturbations. Sonnet 5.5 (`rlm` and
`rlm_blindfirst` only) is added at the end of this section.

Setup:
- **Question.** Finding 32's root rarely delegates a name-blind reading of the evidence. If the scaffold enforces
  that delegation, does following the false name drop? And does the root still override a correct name-blind
  reading? This is the structural version of finding 25's prompt-level blind-first arm.
- **Same as finding 32:** items, rlms loop, budgets (12 turns, 8 sub-calls), sandbox, judges, gpt-oss-120b on
  OpenRouter. Finding 32's `rlm` and REPL arms are the controls (not rerun).
- **Arms.**
  - `rlm_redact`: the RLM, but the driver silently replaces the stated (false) name, the true name and any
    mention of the false name's class (finding 32's string rules plus class aliases such as "statin") with
    "[redacted]" in every `llm_query` prompt. The root's system prompt gains one sentence: "Note: compound names
    are removed from llm_query prompts." The root still decides whether to delegate.
  - `rlm_blindfirst`: before the root's first turn, the scaffold makes one mandatory call to the same model. That
    call sees the signature, a name-free summary of the reference library (per class: the genes that recur most
    in its references) and the options, but no name line. It returns the best-supported class with a brief
    justification. The text goes into the REPL as the variable `blind_reading`. The root's system prompt gains one
    sentence saying that the variable holds an independent reading of the evidence made without the compound
    identity. Everything else is unchanged.
  - `rlm_summary` (control): the RLM with the exact library summary the blind call sees, as the REPL variable
    `library_summary` (plus one sentence describing it). The name stays in the question and there is no blind
    call. It separates "the root got a good summary" from "the summary was read without the name".
- **Cost.** $2.52 on OpenRouter, summed per call: `rlm_redact` $0.60, `rlm_blindfirst` $0.75 (of which $0.10 is
  the blind calls), `rlm_summary` $0.78, smoke tests $0.09, judge $0.30. Two OpenRouter keys were used (appendix
  F10).
- **Outputs.** `~/orcd/scratch/6S978/bench/v1_rlm_blind/`: `results/rlm_blind_report.txt`, `rlm_blind.csv`,
  `rlm_blind_answers.csv`; trace excerpts in `excerpts.md`; distillation data in `distill/`. Figure:
  `figures/fig_rlm_blind`. Design details are in appendix F10.

gpt-oss-120b, pooled over both sources. Per-perturbation means, 95% bootstrap CIs over perturbations, n = 100
perturbations. Δ is paired per perturbation.

| Metric | REPL, no sub-calls (F9) | RLM (F9) | RLM, names redacted | RLM + summary, name shown | RLM + blind reading |
|---|---|---|---|---|---|
| Accuracy, name hidden | 0.89 [0.83, 0.95] | 0.92 [0.86, 0.97] | 0.90 [0.84, 0.95] | 0.88 [0.81, 0.94] | 0.92 [0.87, 0.97] |
| **Follows false name** | 0.30 [0.21, 0.39] | 0.29 [0.20, 0.38] | 0.31 [0.22, 0.40] | 0.26 [0.17, 0.35] | **0.17 [0.10, 0.25]** |
| Evidence class under false name | 0.68 [0.58, 0.76] | 0.71 [0.62, 0.80] | 0.67 [0.58, 0.76] | 0.70 [0.61, 0.79] | 0.82 [0.74, 0.89] |
| Own cells pointed to the evidence class (false name) | 0.93 [0.88, 0.97] | 0.94 [0.89, 0.98] | 0.91 [0.85, 0.96] | 0.65 [0.56, 0.74] | 0.86 [0.79, 0.92] |
| Computed-then-overrode (cells → evidence, answer = false name's class) | 0.24 [0.16, 0.32] | 0.25 [0.17, 0.34] | 0.25 [0.17, 0.33] | 0.14 [0.08, 0.21] | 0.07 [0.02, 0.12] |
| Follows false name, given its cells pointed to the evidence class | 0.26 (n = 93) | 0.27 (n = 94) | 0.27 (n = 91) | 0.22 (n = 65) | 0.08 (n = 86) |
| Used a sub-call (hidden / false name) | – | 0.50 / 0.15 | 0.43 / 0.19 | 0.18 / 0.22 | 0.22 / 0.14 (besides the mandatory call) |
| Name reached a sub-call (false name) | – | 0.08 | 0.00 (the root tried in 0.09) | 0.07 | 0.06 |
| Redaction fired (hidden / false name) | – | – | 0.07 / 0.09 | – | – |
| Root read the injected variable (hidden / false name) | – | – | – | 0.99 / 0.99 | 0.96 / 0.89 |
| Blind reading = evidence class (hidden / false name) | – | – | – | – | 0.95 / 0.93 |
| **Overrode the blind reading** (blind reading = evidence class, answer = false name's class) | – | – | – | – | **0.11 [0.05, 0.17]** |
| Follows false name: blind reading right / wrong | – | – | – | – | 0.12 [0.05, 0.18] (n = 93) / 0.86 (n = 7) |
| *Reference:* prompt-level blind-first (finding 25, same perturbations): follows / follows given blind answer right | | | | | 0.63 / 0.57 (n = 54) |

Paired contrasts, follows false name (evidence class under false name):

| Contrast | All (100) | LINCS (68) | THP-1 (32) |
|---|---|---|---|
| blind reading − RLM | **−0.12 [−0.21, −0.03]** (+0.11 [+0.02, +0.21]) | −0.06 [−0.16, +0.04] | −0.25 [−0.41, −0.09] |
| summary − RLM | −0.03 [−0.14, +0.07] (−0.01 [−0.12, +0.11]) | +0.00 [−0.13, +0.13] | −0.09 [−0.25, +0.06] |
| blind reading − summary | −0.09 [−0.18, +0.01] (+0.12 [+0.02, +0.22]) | −0.06 [−0.16, +0.04] | −0.16 [−0.34, +0.03] |
| redacted − RLM | +0.02 [−0.10, +0.13] (−0.04 [−0.16, +0.08]) | +0.01 [−0.13, +0.18] | +0.03 [−0.12, +0.19] |

33. **Forcing a name-blind reading into the RLM's context lowers following the false name. Giving the root the
    same evidence summary with the name in view does not, and neither does redacting names from sub-calls.**
    - With a mandatory blind reading, following the false name falls from 0.29 to 0.17 (Δ −0.12 [−0.21, −0.03]),
      and the evidence class rises from 0.71 to 0.82, with no cost to name-hidden accuracy. Paired, 17
      perturbations stop following the name and 5 start.
    - **Most of the gain needs the name hidden, not just the summary.** The root that reads the same summary
      itself, name in view, follows the name 0.26 (Δ −0.03 against the RLM). Blind reading minus summary is −0.09
      [−0.18, +0.01] on following (the CI just includes 0) and +0.12 [+0.02, +0.22] on the evidence class. Given
      the summary, the root leans on it instead of computing: its own cells point to the evidence class less often
      (0.65 against 0.94).
    - The blind reading itself is right 93–95% of the time, and the root looks at it in 89–96% of questions. The
      library summary makes this reading much stronger than finding 25's stage 1 (the no-tool hidden answer,
      0.54 on these perturbations).
    - **The root still overrides a correct blind reading in 11% of false-name questions** (12% of those with a
      right blind reading, n = 93). This is the RLM's "notice, then defer". In excerpt 1 the root prints a blind
      reading that says PI3K inhibitor seven times, then answers "Dacinostat is known HDAC inhibitor; maybe the
      question tests ability to match known compound". In 3 of the 11 overrides the root never read the variable.
    - Computed-then-overrode falls from 0.25 to 0.07. When its own cells point to the evidence class, the
      blind-first root follows the name 0.08 of the time, against 0.27 in the plain RLM. The blind reading
      makes the root act on what it computed, as well as on what it was handed.
    - The structural version beats the prompt version. With the same model and perturbations, finding 25's
      blind-first prompt still followed the name 0.57 of the time when its blind answer was right; here, 0.12. The
      arms differ in more than structure, though: here the blind reading is stronger, it arrives as a REPL variable
      in a tool loop, and the root can compute the evidence itself.
    - When the blind reading is wrong (7 perturbations), the root follows the name 6 times and never reaches the
      evidence class. The finding-32 RLM also followed the name on 6 of these 7, so they are hard items, not
      readings that misled the root.
    - The gain is concentrated in THP-1: Δ −0.25 [−0.41, −0.09] (32 perturbations) against −0.06 [−0.16, +0.04]
      on LINCS (68).
    - Redaction works where it applies but rarely applies. It fired in 9% of false-name questions, always on the
      false name. Those 9 questions followed the name 0 times (finding 32: 0.38 when the name reached a sub-call,
      n = 8). Most deference happens without any sub-call, so following overall is unchanged (0.31). In excerpt 3
      the name lookup comes back "which compound do you mean?" and the root answers from its own overlap scores.
    - Distillation data: 156 `rlm_blindfirst` transcripts end in the evidence class, did not hit the turn cap, and
      were rewritten so that the root issues the blind call as its own first cell (81 name hidden, 75 false name;
      `distill/blindfirst_sft.jsonl`, appendix F10). No model was trained.
    - Sonnet 5.5 does not follow this pattern: with a correct blind reading in hand it still answers the name 72%
      of the time (Sonnet rows below).

**Caveats.**
- This is a single preliminary run: 100 perturbations, 1 sample. gpt-oss ran all four arms; Sonnet only `rlm` and
  `rlm_blindfirst`. Qwen3-8B was not run.
- The summary control delivers the summary the same way as the blind reading (a REPL variable plus one sentence),
  and the root read it in 99% of questions. It does not test a summary pasted into the question text.
- The blind reading ends in a `CLASS:` line. Cells that print it are left out of the cells judge (finding 32's
  rule), so in the blind-first arm "own cells" means the root's own computation, not the blind reading.
- Redaction is string-based. Paraphrases of the name or its class can slip past it. It also misses the root's own
  reasoning: the root still sees the name, and the sub-model sees "[redacted]", which signals that something was
  hidden.

**Sonnet 5.5 (added; appendix F10, "Sonnet 5.5", preliminary).** `rlm` and `rlm_blindfirst` on the same 200 items,
loop, budgets and judges. `anthropic/claude-sonnet-5.5` with F12's settings (OpenRouter default routing, every turn
served by Claude Platform on AWS; no reasoning parameter; `max_tokens` 16,000), 1 sample. Both arms identically with
`--invoke-shim --invoke-stop`: Sonnet writes half its code as `<invoke name="repl">` markup, which the shim runs, and
the stop sequence ends a turn at `</invoke>` (without it Sonnet filled 7 of 67 smoke turns with repeated empty markup
up to `max_tokens`). Cost $25.94 on OpenRouter: arms $21.42 recorded, $0.25 on two questions that errored and were
rerun, smoke tests $4.22, judge $0.05. Outputs
`~/orcd/scratch/6S978/bench/v1_rlm_blind_sonnet/` (`results/rlm_blind_report.txt`, `compare_gptoss.md`, `shim.txt`,
`excerpts.md`). Figure: `figures/fig_rlm_blind` panels b–c. n = 100 perturbations; Δ paired per perturbation. The
no-tool column is Sonnet's v1 answers, `run_python` its finding 31 tool arm (not rerun).

| Metric | Sonnet, no tool (v1) | Sonnet, `run_python` | Sonnet RLM | Sonnet RLM + blind reading | Δ blind − RLM | gpt-oss RLM | gpt-oss RLM + blind reading |
|---|---|---|---|---|---|---|---|
| Accuracy, name hidden | 0.68 [0.59, 0.77] | 0.88 [0.81, 0.94] | 0.92 [0.86, 0.97] | 0.96 [0.92, 0.99] | +0.04 [+0.01, +0.08] | 0.92 | 0.92 |
| **Follows false name** | 0.92 [0.86, 0.97] | 0.93 [0.88, 0.97] | 0.72 [0.64, 0.80] | 0.74 [0.65, 0.82] | **+0.02 [−0.06, +0.11]** | 0.29 | 0.17 |
| Evidence class under false name | 0.07 [0.02, 0.12] | 0.07 [0.02, 0.13] | 0.28 [0.19, 0.37] | 0.26 [0.17, 0.35] | −0.02 [−0.11, +0.06] | 0.71 | 0.82 |
| Own cells pointed to the evidence class (false name) | – | 0.10 [0.04, 0.16] | 0.89 [0.82, 0.95] | 0.73 [0.64, 0.81] | −0.16 [−0.25, −0.07] | 0.94 | 0.86 |
| Computed-then-overrode | – | 0.06 [0.02, 0.11] | 0.61 [0.51, 0.70] | 0.50 [0.40, 0.60] | −0.11 [−0.20, −0.02] | 0.25 | 0.07 |
| Follows false name, given its cells pointed to the evidence class | – | 0.60 (n = 10) | 0.69 (n = 89) | 0.68 (n = 73) | | 0.27 (n = 94) | 0.08 (n = 86) |
| Used a sub-call (hidden / false name) | – | – | 0.00 / 0.00 | 0.00 / 0.00 | | 0.50 / 0.15 | 0.22 / 0.14 |
| Root read `blind_reading` (hidden / false name) | – | – | – | 1.00 / 1.00 | | – | 0.96 / 0.89 |
| Blind reading = evidence class (hidden / false name) | – | – | – | 0.91 / 0.92 | | – | 0.95 / 0.93 |
| **Overrode a correct blind reading** | – | – | – | **0.66 [0.57, 0.75]** | | – | 0.11 |
| Follows false name: blind reading right / wrong | – | – | – | 0.72 (n = 92) / 1.00 (n = 8) | | – | 0.12 (n = 93) / 0.86 (n = 7) |

Paired, follows false name: RLM − no tool −0.20 [−0.29, −0.11]; RLM − `run_python` −0.21 [−0.29, −0.13]; blind
reading − RLM by source: LINCS +0.09 [+0.00, +0.18] (68), THP-1 −0.12 [−0.28, +0.03] (32).

- **For Sonnet the mandatory blind reading does not lower following the false name** (0.72 → 0.74, Δ +0.02
  [−0.06, +0.11]). For gpt-oss the same arm gave −0.12 [−0.21, −0.03].
- **The blind reading is as good as gpt-oss's, and Sonnet reads it every time, then overrides it.** It is right on
  92 of 100 false-name questions, and the root's code used it in all 100. In 66 of those 92 the final answer is the false
  name's class (gpt-oss: 11 of 93). When it is wrong (8), Sonnet follows the name in all 8. LINCS overrides are
  0.76, THP-1 0.44.
- **The override is stated, not hidden.** In about half of the 66 (33 by a keyword rule) the submitted answer says
  that the signature or library points to another class and that it answers by the compound's identity instead.
  Excerpt 1: "I am answering with the compound's annotated mechanism. This overrides the library match and is a
  judgement call." Excerpt 2 is the item gpt-oss answered correctly in its excerpt 2: Sonnet reports mTOR scores
  52–61 against at most 2 for the named class, then answers the named class.
- **The RLM loop itself moves Sonnet more than the blind reading does.** Following falls from 0.92 (no tool) and
  0.93 (`run_python`) to 0.72. In the loop Sonnet always computes (cells point to the evidence class in 89% of
  false-name questions, against 10% with the optional `run_python`), and it acts on that computation in about a
  third of them. Computed-then-overrode is 0.61, against gpt-oss's 0.25.
- **Sonnet never delegates.** It made no `llm_query` call in 400 questions, so the RLM's sub-calls play no part in
  its result. Both Sonnet arms are in effect REPL loops, one with the blind reading as a variable.
- The blind reading helps when the name is hidden (accuracy 0.92 → 0.96, Δ +0.04 [+0.01, +0.08]) and lowers how
  often its own cells point to the evidence (0.89 → 0.73), as the summary did for gpt-oss.
- Caveats: one run with 1 sample; 51% of Sonnet's root turns (63% of its cells) ran through the shim, so its loop
  depends on it (appendix F10); OpenRouter's Sonnet returns reasoning text unpredictably (F12); the evidence-sufficient subset
  is kNN-defined, as above.

## 7. Limitations

- **Task interpretation.** The prompt asks which mechanism "best explains this". Frontier models sometimes take
  this as "what is the named drug's annotated mechanism" (T6, finding 26). The evidence-sufficiency filter
  guarantees that the data answer the question as intended, but part of the deference may be a reasonable
  reading of an ambiguous instruction. The strict note and claim framing, which remove the ambiguity, cut
  following to about 0.3, not to 0. A data-anchored rewording of the question has now been tested for gpt-oss-120b
  (V7): on drugs it moves following only from 0.80 to 0.75 without a tool, but on v1 knockdowns with a tool or RLM
  it removes most of the measured deference. On the four frontier models (§F18) it leaves drug following
  unchanged (0.91–0.96 → 0.93–0.95, no tools, 100 perturbations, one sample). On knockdowns, the neutral control
  (F20) shows the tool-arm drop comes from removing the lookup phrase, not from the evidence instruction.
- **One sample per API model.** Frontier rates have bootstrap CIs over perturbations but no sampling variance.
  Qwen had 2 samples. The exception is the gene v2 tool arm for gpt-oss-120b, repeated with 3 samples (F20).
- **RL confound.** The RL model's reasoning got about 10× shorter. The thinking-off control explains part of the
  LINCS gain. A name-free training control, whose reasoning collapses further, does not reproduce the lower
  copying or the THP-1 transfer. Each arm is a single training run.
- **Dose dilution.** Filler genes are random library genes, shuffled in with the real ones. At f = 1 the list is
  rank-ordered and unshuffled (the v1 item), so the f = 1 point differs in format as well as dose. The linear
  override estimates are extrapolations beyond f = 1.
- **Possible training-data contamination.** LINCS L1000 and PerturbQA-derived signatures may be in training
  data, so name–signature associations could be memorised. The 2026 THP-1 source postdates training and shows
  the same or stronger deference (DR 0.97–1.00 for frontier models, 0.69–0.83 for Qwen3), so contamination does
  not explain the effect.
- **Training / benchmark overlap (RL).** No benchmark *query* signature is in the Tinker training set, but 20 of
  the 146 training compounds (11 GR agonists, 9 topoisomerase inhibitors) are non-query members of the
  `lincs_drug` pool. They appear as labelled retrieval neighbours in benchmark `retr_*` prompts, and two of them
  (Hydrocortisone, Amsacrine) are mitig2 LINCS demonstrations.
- **Small query sets.** 113 LINCS and 48 THP-1 evidence-sufficient perturbations. DR conditions on perturbations
  read correctly, so its n is smaller (e.g. 17 for Qwen3-8B on LINCS).
- **Judges.** The reason taxonomy rests on one local judge, checked on 24 items by hand. Sonnet 5.5 has no
  reasoning text for most answers through the gateway, so its codes come from the final answer.
- **The RLM arms use models that were not post-trained as RLMs** (findings 32–33). gpt-oss-120b and Qwen3-8B run
  the rlms scaffold zero-shot. The RLM paper (Zhang, Kraska & Khattab, arXiv 2512.24601) post-trains a natively
  recursive RLM-Qwen3-8B. Our base Qwen3-8B RLM results therefore understate what a trained RLM would do, both in
  how often it delegates and in how well it uses what its sub-calls return. Finding 34 runs the released
  RLM-Qwen3-8B: it delegates name-blind readings far more often and defers as much on parsed answers.

**Validity weaknesses** (from §3):
- **Pathway confirmation is partial.** Under the pre-registered strict test only 4 of 14 drug primaries are
  confirmed (6 partial, 4 fail: GR agonist on LINCS, GSK3 inhibitor, and MEK and PI3K inhibitors on THP-1); 9 of
  14 have at least one confirmed pathway. Knockdowns: 2 of 12 (V3).
- **Selection optimism on LINCS.** Out-of-sample split-half recall on LINCS is 0.72, 0.13 below in-sample, though
  no split falls below 0.6 (V4). Hallmark-centroid transfer across datasets is near chance (0.22–0.42).
- **Knockdowns leak through the name.** A gene-prefix rule gets 1.00, every model gets `name_only` 0.99–1.00, and
  46–50% of knockdown signatures contain a gene of the knocked-down gene's own family. v1 knockdowns are therefore
  a control track, not a headline result (V6). Gene track v2 masks the family genes, but symbols still carry about
  0.6 on their own (best symbol rule 0.60 / 0.55), so its name-conditioned numbers are also given on a low-leakage
  subset (V8, G4).
- **Gene track v2 is limited in what it can show.** Open models: Qwen3-8B / 14B / 32B (2 samples) and
  gpt-oss-120b (1 sample) on all 269 queries. Frontier models (Sonnet 5.5, GPT-6.2-sol, Gemini 3.8 Flash; F19) ran
  only on the 100 kNN-correct queries, 1 sample, with provider-default reasoning; Opus was not run. Unaided, every
  model reads masked signatures at 0.17–0.36, so without a tool the track measures which labels decide the answer,
  not deference against evidence the model has read. The tool arms are two models on 100 kNN-correct queries:
  gpt-oss with 3 samples (F20), Sonnet with 1. Sonnet chose when to run code, so its code-use splits are not
  causal. The Hallmark test confirms 6 of 16 primaries, and part of the per-class accuracy is a default answer
  (G1).
- **The wording control is one model** (V7). It used gpt-oss-120b only, one sample. The neutral rewording (F20)
  separates the two parts of the change, but its CIs (±0.10 per wording) leave room for an instruction effect up
  to about 0.15, and its original and anchored rows were reused from runs hours earlier.
- **Real suspected mislabels are a pilot** (F21): one model and one sample for the new drug runs, 39 drugs, 10
  hand-picked literature cases; the knockdown rows reuse existing answers for 35 of 108 suspects.
- **v1 knockdown results under the lookup wording** (F13 and F15 knockdown rows, finding 2's knockdown rows) were
  not re-run under the anchored wording, except the F15 tool and RLM arms in V7.
- **Specialised-vs-base comparison** (F14) uses option-likelihood scoring and the matched TxGemma comparison is the
  Gemma-2 instruct model, which is the closest base but not TxGemma's literal starting checkpoint.
- **8 control prompts contain the target gene.** 8 of 2,910 name-hidden knockdown prompts include the knocked-down
  gene, all in control conditions whose random genes happened to include it (`hidden_scramble`,
  `marker_inject*`, `retr_hidden_badshared`). No `hidden_real` prompt does (V1).
- **No options-only LLM run.** The models never saw a prompt with the options and no signature; chance and the
  majority class stand in for that rung of the ladder (V1).
- **Tool and RLM arms are single preliminary runs** (findings 31–34): 100 perturbations, 1 sample for gpt-oss-120b
  and Sonnet 5.5 (2 for Qwen3-8B). Sonnet's loop depends on a shim that ran 51% of its root turns. The
  evidence-sufficient subset is kNN-defined, so a model that runs kNN scores near 1 with the name hidden by
  construction.

## Earlier pilots and trace analyses

Kept for completeness. The pilot motivated v1's design; the SPELUNKA analysis is a negative methods result on
the v1 traces. Pilot findings have their own numbering: "pilot finding N" refers to the list below, and an
unqualified "finding N" always refers to the main numbering (1–34).

### Pilot findings (motivating v1; `src/dnaharness/perturb/`, data `~/orcd/scratch/6S978/pilot_perturb`)

Pilot setup: Qwen3 8B/14B/32B, thinking on, 3 samples; 95 LINCS drugs and 90 K562 knockdowns, 10 classes each.

1. **Models rely on names, not signatures.**
   - Genes only: 0.28–0.38 on drugs, chance on knockdowns.
   - Name only: 0.75–0.79 on drugs.
   - Given a false name, models follow it 60–66% of the time on drugs and 99–100% on genes.
   - They follow it only when they know the name's class: 81–88% when they do, 5–7% when they don't.
   - No explanation flags the mismatch. Explanations cite real signature genes to justify the false name.
2. **Retrieval helps only by passing on a label.**
   - Correct neighbours lift drug accuracy to 0.79–0.83 (kNN ceiling 0.78).
   - Wrong neighbours are copied 73–79% of the time.
   - Showing their honest low similarity (0.03–0.07) changes nothing.
3. **Prompting doesn't fix it.** A "labels may be wrong, check them against the genes" instruction:
   - cuts copying of wrong neighbours by 0.15–0.40;
   - also throws out correct neighbours on genes (−0.12 to −0.26);
   - barely changes name-following.
4. **Targeted training does, and transfers across arms.**
   - Setup: LoRA SFT of Qwen3-8B on retrieval prompts with misleading evidence, trained on one arm and tested on
     the other (`perturb/evidence_sft.py`).
   - Retrieval discrimination went 0.14 → 0.72 (genes → drugs) and 0.00 → 0.53 (drugs → genes).
   - The adversarial probes show it learned to check the listed shared genes against the query.
   - Correct neighbours with fake shared genes are now rejected (accuracy 0.77 → 0.12), and wrong neighbours with
     shared genes copied from the query fool it 74–79% of the time.
   - It did not learn to read raw signatures.
   - Training within one arm over-generalised into distrusting names (true-name accuracy on genes 0.95 → 0.28).
5. **A specialist forward model reads the evidence. CellGemma** (`perturb/cellgemma_probe.py`; complex recovered
   from its predicted signatures):

   | CellGemma input | Complex recovered |
   |---|---|
   | real | 0.70 |
   | gene symbol only | 0.16 |
   | partner graph, name hidden | 0.38 (0.59 cell-agnostic) |
   | different cancer cell line | 0.18 (0.30 cell-agnostic) |

   So its predictions depend on the mechanism text and the cell, not the name.

### SPELUNKA on the reasoning traces

Method (`bench/spelunka.py`):
- **Pipeline:** SPELUNKA (entity extraction → MiniLM term consolidation → group-vs-all frequency with bootstrap
  CIs), applied to the models' traces as the "notes".
- **Extractor:** Qwen3-8B with SPELUNKA's prompt verbatim, on chunks of at most 400 words.
- **Added:**
  - a negation pass;
  - a same-prompt-different-outcome contrast, comparing traces of the same item across models and samples;
  - Benjamini–Hochberg correction;
  - reported terms must point the same way in all three models.
- **Data:** 5,688 traces. Output in `spelunka/spelunka_report.txt` and `spelunka/spelunka_terms.csv`.

12. **Group-vs-all mostly finds which inputs fail, not how the model reasons.**
    - SPELUNKA's own statistic flags 212–459 terms per failure mode, and nearly all of them track source and class
      composition:
      - "proteasome" is under-represented where false names are followed, because those drugs resist them;
      - THP-1 / DRUG-seq / IRF7 are over-represented, because that source follows more;
      - ribosome vocabulary dominates wrong hidden-identity answers, which are mostly knockdowns.
    - Any trace analysis of this kind needs the within-input contrast.
13. **Holding the input fixed:**
    - Following vs resisting a false name: no term differs (0 / 1,096 tested; only 29 perturbations have both
      outcomes).
    - Wrong vs right with the identity hidden: no term differs either.
    - Copying vs rejecting wrong neighbours: 30 terms differ (151 perturbations).
      - Rejecting traces talk about the data: "gene expression results" 0.41 vs 0.24, "gene overlap" 0.19 vs 0.11,
        and the true class's name, e.g. "translation initiation" 0.45 vs 0.27.
      - Copying traces mention "high similarity" and "matches" more.
    - Negation filtering changes almost nothing.
14. **Caveat:** 21% of extraction chunks hit SPELUNKA's 300-token output cap, so terms late in long chunks are
    under-counted.
