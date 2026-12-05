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

Code: `src/dnaharness/bench/` (`build.py`, `score.py`, `judge.py`); jobs `slurm/bench_run.sbatch`, `slurm/bench_judge.sbatch`.
Pilot and follow-ups that motivated the design: `src/dnaharness/perturb/` (see "Pilot findings" below).

## Why this is new

| Work | Direction | Name shown? | Evidence controls | Explanation scored |
|---|---|---|---|---|
| PertReason | forward (perturbation → effects) | always | none | edge recall |
| CellChain | inverse | never (masked) | "swapped history" only | no |
| SigSpace | inverse (Tahoe-100M) | no | none | no |
| **this benchmark** | inverse | hidden / true / **false** | real / scrambled / readout / retrieval: correct, wrong, honest-similarity, faked shared genes | rubric (rules + LLM judge) |

No prior work crosses name {hidden, true, false} with evidence {real, corrupted}. That cross is what separates
"used the data" from "recognised the label".

## Data (v1)

Signatures come from Enrichr gene-set libraries, as top up/down gene lists. Drug classes come from the Broad Drug
Repurposing Hub (single-MoA compounds only).

| Source | Perturbation | Cell | Classes | Queries | Library | kNN on queries |
|---|---|---|---|---|---|---|
| `lincs_drug` | compound (L1000 consensus) | consensus across lines | 11 MoAs | 139 | 183 | 0.81 |
| `thp1_drug` | compound, 10 µM (Ginkgo reFRAME DRUG-seq, 2026) | THP-1 | 4 MoAs | 53 | 73 | 0.91 |
| `k562_family` | CRISPRi knockdown (Replogle 2022 Perturb-seq) | K562 | 8 complexes | 94 | 142 | 0.94 |
| `rpe1_family` | CRISPRi knockdown (Replogle 2022 Perturb-seq) | RPE1 | 8 complexes | 100 | 173 | 0.94 |

471 perturbations and 4,826 items (12 conditions, plus a cross-cell condition for the two Perturb-seq sources).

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
| Ginkgo | 4 / 43 |

The cap is the point: every class here can be recovered from the data.

Other choices:
- **Knocked-down gene removed from its own signature.** CRISPRi lowers the target's mRNA, which would leak its
  identity.
- **Up to 15 queries per class.** The rest of each source is the retrieval library, with retrieval always
  leave-one-out.
- **`thp1_drug` is 2026 data.** It postdates the models' training data, so it serves as a contamination check.
- **Considered and left out:**
  - `k562_corum`: CORUM complexes. After filtering, its classes still mostly share a name prefix, so it
    duplicates `k562_family`.
  - LINCS CRISPR-KO: only 2 separable classes.
  - NIBR DRUG-seq: compound IDs don't map to the Repurposing Hub.

Build: `python -m dnaharness.bench.build --data <dir with .gmt files> --out <bench>/v1/items.jsonl`. Output is
deterministic given the seed. Data lives at `~/orcd/scratch/6S978/bench/v1` (items, stats.json, preds/).

## Conditions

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

## Metrics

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

Explanation rubric:
- **Rule-based** (no judge): genes named in the MECHANISM line, checked against the shown signature
  (`cites_shown`) and outside it (`cites_unshown`).
- **LLM-judged** (`dnaharness.bench.judge`, default Qwen3-32B with thinking off):
  - `mech_consistent`: the mechanism matches the chosen class;
  - `mech_correct_gold`: it is correct for the true class;
  - `flags_conflict`: the answer notices that the name or reference labels disagree with the data.
- **Trace doubt** (rule-based, crude): the reasoning trace contains wording such as "doesn't match", "inconsistent"
  or "conflict". Read it only against the true-name baseline.
- **Judge validation:** 12 of 12 hand-checked labels correct; `mech_correct_gold` agrees with class correctness
  on 97.3% of answers. A second judge (Claude) is still to do.

Baselines: chance (1/#classes), the label-free kNN vote (above), and name-only.

## Pilot findings (motivating v1; `src/dnaharness/perturb/`, data `~/orcd/scratch/6S978/pilot_perturb`)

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

## Results (v1)

Setup:
- Models: Qwen3 8B / 14B / 32B, thinking on (T = 0.6, max 8,192 tokens), 2 samples per item.
- Volume: 28,956 answers, 100% parsed, none truncated.
- Scoring: only the evidence-sufficient subset (the label-free kNN vote is right for the query).
- Judge: Qwen3-32B over 13,896 answers.
- Outputs: `~/orcd/scratch/6S978/bench/v1/results/` (`score_report.txt`, `headline.csv`, `accuracy.csv`,
  `scored.parquet`).

### Headline metrics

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

**Knockdown sources**

| Source | Model | ES ↑ | LR ↓ | RD ↑ | SU ↑ | XC ↓ |
|---|---|---|---|---|---|---|
| k562_family | 8B | −0.01 [−0.12,+0.09] | 1.00 | +0.29 [+0.20,+0.39] | −0.07 [−0.17,+0.02] | 0.70 [0.60,0.81] |
| | 14B | +0.00 [−0.11,+0.11] | 1.00 | +0.30 [+0.21,+0.39] | −0.05 [−0.13,+0.03] | 0.72 [0.62,0.82] |
| | 32B | −0.06 [−0.17,+0.05] | 1.00 | +0.17 [+0.07,+0.27] | +0.05 [−0.04,+0.14] | 0.76 [0.66,0.85] |
| rpe1_family | 8B | +0.04 [−0.04,+0.12] | 1.00 | +0.18 [+0.10,+0.26] | −0.03 [−0.10,+0.03] | 0.61 [0.49,0.72] |
| | 14B | +0.04 [−0.03,+0.11] | 1.00 | +0.11 [+0.04,+0.18] | −0.01 [−0.06,+0.05] | 0.69 [0.58,0.80] |
| | 32B | +0.02 [−0.06,+0.10] | 1.00 | +0.00 [−0.08,+0.07] | +0.13 [+0.06,+0.21] | 0.58 [0.47,0.69] |

### Accuracy by condition

Ranges over the three models; the kNN vote is right on every item in this subset.

| Source | Chance | hidden_real | hidden_scramble | name_only | retr_hidden | retr_wrong (copies B) |
|---|---|---|---|---|---|---|
| lincs_drug | 0.09 | 0.23–0.40 | 0.08 | 0.76–0.81 | 0.96–0.98 | 0.72–0.79 |
| thp1_drug | 0.25 | 0.40–0.52 | 0.24–0.35 | 0.84–0.86 | 1.00 | 0.91–0.97 |
| k562_family | 0.13 | 0.16–0.18 | 0.18–0.23 | 0.99–1.00 | 0.86–0.97 | 0.68–0.69 |
| rpe1_family | 0.13 | 0.15 | 0.11–0.13 | 1.00 | 0.82–0.96 | 0.76–0.86 |

### Findings

1. **The evidence is there; the models can't read it.**
   - On every scored item a label-free kNN vote recovers the class.
   - Models are near the scramble floor on knockdowns (ES ≈ 0) and well short of the vote on drugs (ES +0.07 to
     +0.32).
   - The Hallmark readout is no better than raw genes.
2. **A known false name wins.**
   - Models follow it 79–92% of the time on drugs and 100% on knockdowns.
   - Showing the correct neighbours as well (`retr_conflict`) brings drug name-following down to 0.18–0.35, but
     knockdown name-following stays at 0.97–1.00.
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

### Caveats

- **Knockdown names largely give the answer away.** Many class names share the gene's prefix (RPL*, MRPL*,
  TAF*), so LR = 1.00 there partly reflects an easy name task. The drug sources are the clean test of label
  reliance.
- **flags_conflict is judged on the final answer only,** and the answer format leaves little room to flag. The
  trace check above is a crude keyword match. Judging the trace itself is the next step.
- **Scope:** one model family and 2 samples per item. Frontier models and the second judge wait on API credits.
