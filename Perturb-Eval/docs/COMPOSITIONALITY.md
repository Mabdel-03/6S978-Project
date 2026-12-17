# Why compositional items stay informative when the atoms are known

Every measured dataset in Perturb-Eval is public, and most of it is older than the models we evaluate. A fair
objection is that a large model may already have read:

- the papers;
- the derived QA sets;
- the raw count matrices.

This page explains:

- what "already seen" can and cannot mean for a Perturb-Eval item;
- which design choices make the items hard to memorize;
- where the argument is weak.

For what each task asks, see [TASKS.md](TASKS.md). For the provenance of each source, see [DATA.md](DATA.md).

## 1. Three kinds of prior exposure

| Exposure | What a model could know | Families most exposed | How Perturb-Eval handles it |
|---|---|---|---|
| **Literature and databases** | Gene function, complex membership, pathway diagrams, headline findings of the screens ("knocking down X induces p53") | All | The intended background. Items are built so that this knowledge is necessary but not sufficient (§3). |
| **Derived public labels** | PerturbQA DE/direction labels and gene-set annotations (D01); PertReasonQA up/down/unchanged labels with KG paths (D07) | P01, P02, I01, M04 | These families are kept as **reference replications**. They are reported separately and never pooled with the new families. Their scores are read as an upper bound that includes memorization. |
| **Raw matrices** | The perturbed cells themselves (Replogle, Nadig, Norman, Adamson and sci-Plex are common pretraining corpora for single-cell models) | P03–P09 for single-cell foundation models | Measured per checkpoint and source in `configs/exposure/checkpoints.yaml`, and reported as a stratum (§4.6). CellGemma is `exposure_confirmed` on D02, D03, D04, D06, D10 and D11. |

The new families (P03–P09, I02, M01, M02, S01–S03) have **no published label set**. Their labels are computed here
from raw counts under a frozen policy (DR-037) and are stored only in private gold files.

So the strongest form of memorization — recalling the answer to this exact question — is impossible for them, except
for a model that memorized the raw matrices (§5).

## 2. An item is a composition, not a fact

Each measured query is a point in a product space:

```text
intervention   ×  context        ×  readout              ×  estimand                    ×  information regime
(target,          (cell line,       (gene, program,         (mean log1p TP10k Δ vs         (hidden, single support,
 modality,         TP53 status,      context contrast,       matched controls, margin ε,    source context supplied,
 dose)             time, study)      interaction, shape)     equivalence semantics)          dose support)
```

A model can know every **atom** in that tuple. For example:

- CSE1L is an exportin;
- RPE1 is TP53 wild-type;
- CDKN1A (p21) is a p53 target;
- log1p(TP10k) compresses large fold changes.

None of these atoms states the **answer**. The answer exists only as the composition: does CDKN1A's mean expression
rise by more than 0.10 log1p(TP10k) when CSE1L is knocked down in RPE1 after 7 days, measured against the same
screen's non-targeting cells?

The space is large. There are:

- 17,839 measured conditions: CRISPRi in five cell-line screens, CRISPRa in K562, UPR sensor knockdowns under ER
  stress, and sci-Plex compounds in three cell lines at four doses;
- 48 readout genes per condition, chosen per profile;
- 100 programs;
- 6 context pairs;
- 232 CRISPRa arms;
- 4 doses.

Only a tiny fraction of the resulting tuples has ever been written down as a sentence anywhere. The ones that have —
"knockdown X strongly induces gene Y" in a paper's figure — are concentrated on the largest effects. The eval
deliberately does not concentrate on those (see "outcome-blind panels" below).

## 3. Design devices that make compositions the thing being measured

### 3.1 Hold out one axis of the composition at a time

The split profiles each withhold one axis and keep the others familiar. A model that has memorized atoms but cannot
compose them gains nothing from the familiar axes.

| Profile | Familiar | New |
|---|---|---|
| G01 pair | the target and the context, each seen in other pairings | this pairing |
| G02 target | the contexts and readouts | the target's measured response anywhere |
| G03 family | the contexts | the whole HGNC gene group of the target |
| G04 context | the targets (measured in other cell lines) | K562 as a treated context |
| G05 target × context | — | both at once |
| G06 combination | the singles | the combination |
| G08i / G08e | the compound and other doses | the held-out doses |
| G09a / G09c | the targets (via CRISPRi) | the modality |

Each profile answers a different question about what transfers.

### 3.2 Supply the atoms in context, then ask for the composition

In the support variants the measured atoms are **given**. Remembering them therefore confers no advantage.

| Family (variant) | Supplied atoms | Asked composition |
|---|---|---|
| P07 / P08 (`single_support`) | the measured responses to A alone and B alone | the double A+B, and its deviation from additivity |
| P06 (`source_supported`) | the response in ctxA | the response in ctxB, and the contrast |
| P09 (`dose_support`) | the TRAIN doses of the series | held-out doses, and the shape of the series |
| M01 (MECH-S / MECH-P) | the three single sensor knockdowns (or the three pairs) | the pairs and the triple (or the singles and the triple) |

Example (P07, dev, FEV+AHR CRISPRa in K562; numbers from the public support):

| Gene | FEV alone | AHR alone | Additive prediction |
|---|---|---|---|
| FADS1 | +0.344 | +0.038 | +0.382 → `up` |
| FABP5 | −0.231 | −0.210 | −0.441 → `down` |
| HES6 | −0.254 | −0.146 | −0.400 → `down` |

The `additive` baseline makes exactly these predictions. It knows every atom perfectly, because they are in the
prompt. A model beats it only by knowing when two activations do *not* add:

- shared downstream factors saturate;
- one perturbation masks the other;
- a nonlinearity of the readout scale.

P08 isolates that question directly (interaction = Δ_AB − Δ_A − Δ_B).

### 3.3 Paired ablations that separate name knowledge from evidence use

- **P01 `metadata_only` vs `baseline_profile`** (registered comparison PC7). Does adding the matched-control profile
  help, or does the model answer from the gene names alone?
- **I02 views.** `name_only` measures what the target's name alone gives. `evidence_only` measures what reading the
  measured signature gives. `conflicting_metadata` names gene X but shows Y's signature: a model that answers from
  memory of X fails, and one that reads the evidence succeeds. `members_masked` removes the option groups' own
  members from the signature, so "I see RPS genes go down, so the answer is ribosomal" is no longer available.

### 3.4 Baselines that already encode the atoms

The comparator B* for each primary comparison is the strongest of a set of baselines fitted on TRAIN outcomes
of the same profile (see [OVERVIEW.md §8](OVERVIEW.md#8-baselines)). Several of them are memorizers of atoms by
construction:

| Baseline | Atom it encodes | P03 G02 dev balanced accuracy |
|---|---|---|
| `gene_prior` | how each readout gene usually responds in this context | 0.40–0.79 |
| `knn` | the response of the most similar training perturbations | 0.61–0.73 |
| `ridge` | a linear map from target features to responses | 0.45–0.88 |
| `additive` | the sum of the measured single responses | (P07/P08) |
| `mean_shift` / `control_expression` | the context's average response, the baseline level | |

A model whose only advantage is knowing atoms ties these baselines at best. The primary analysis scores the
**margin over B***, not the raw accuracy, so the headline measures what the model adds beyond memorized atoms.

The baselines are not weak. Nearest-neighbour transfer alone (kNN) reaches within-gene AUROC 0.77–0.91 on P03 G02 dev. That is
exactly the point: "knowing which genes behave alike" is an atom-level skill, and the eval prices it in.

### 3.5 Outcome-blind panels

The 48 readout genes of each panel are chosen without looking at the outcome being scored:

- 16 that respond often in **training** arms of the same profile;
- 16 that are close to the target in prior knowledge (HGNC group, Reactome neighbourhood);
- 16 stratified by control expression.

The panel therefore does not pick out a paper's highlighted hits. Most queries are ordinary genes for which nobody has
published an answer. That is also why most labels are `equivalent_mean` (§5.4).

### 3.6 An estimand no paper reports

The label depends on:

- the scale (mean log1p(TP10k), not a pseudobulk fold change or a DESeq-style test);
- the comparator (matched controls of the same screen, plate-matched for sci-Plex);
- a margin ε;
- **equivalence**: `equivalent_mean` requires a confidence interval *inside* ±ε, which a non-significant test does not
  give.

A model that recalls "Y was not among the reported DE genes" has not been told the answer. The gene can be
`unresolved` (excluded) or even `down` under this estimand.

### 3.7 Synthetic families with no atoms to know

S01–S03 use random node names and stipulated rules. The test topologies never appear in train or dev. The only way to
score is to compose the given rules: signed path products, Boolean gate evaluation, identifiability reasoning.

40% of the multi-path S01 circuits contain **exact cancellations**. In the S01 example in [TASKS.md](TASKS.md#s01--signed-path-composition-linear-dag),
three paths from N53E to N71B contribute −4, +6 and −2, so do(N53E = 0) changes nothing. A sample answer that
followed only the dominant path scored 12/14.

These families measure the composition skill itself, separately from biological knowledge.

## 4. Worked examples: the same atoms, different answers

### 4.1 CSE1L knockdown in RPE1 (P03, dev, never test in any profile)

| Query | Gold | Δ |
|---|---|---|
| CDKN1A (p21) | up | +1.07 |
| UBE2T | down | −0.50 |
| RAD51AP1 | down | −0.24 |
| HSP90AA1 | down | −0.67 |
| LARP1B | equivalent_mean | −0.005 |
| 11 of 24 panel genes | unresolved (not scored) | |

The atoms are textbook facts:

- loss of an essential nuclear-transport factor causes proliferative stress;
- in a TP53-wild-type line that stabilizes p53;
- p53 induces p21;
- p21 represses E2F-driven replication and repair genes such as UBE2T and RAD51AP1.

The item requires chaining all four and conditioning on context. K562, the most common Perturb-seq line, is TP53-null,
so the same chain should not run there. A model that has memorized "CSE1L knockdown in Perturb-seq" from K562-centred
papers has learned the wrong atom for this item.

CDKN1A is in the panel because it often responds in RPE1 training arms. A gene-prior baseline therefore knows that
CDKN1A *can* move. Knowing whether *this* knockdown moves it, and that the replication genes move the other way, is
the composition.

### 4.2 TARDBP knockdown in RPE1 (P05, dev, never test)

| Program | Gold | Activity change (control-SD units) |
|---|---|---|
| E2F targets | down | −0.15 |
| Reactome viral mRNA translation (ribosomal proteins) | up | +0.45 |
| Myogenesis, apoptosis, OXPHOS, UV response, late oestrogen response | equivalent_mean | |

The atoms are:

- TDP-43's role in RNA processing;
- what the Hallmark and Reactome gene sets contain;
- how program activity is defined (mean standardized expression of measured members, not an enrichment score).

No source states "TARDBP knockdown raises standardized ribosomal-protein activity in RPE1 by more than its margin
of 0.045".

### 4.3 The UPR sensors (M01 / M02, Adamson)

The singles are supplied (MECH-S, thapsigargin, dev). Change in program activity:

| Knockdown | ATF4 targets | XBP1(S) chaperones | ATF6 chaperones |
|---|---|---|---|
| ATF6 | −0.06 | −0.11 | −0.69 |
| PERK (EIF2AK3) | −0.42 | −0.12 | −0.80 |
| IRE1 (ERN1) | −0.04 | −0.19 | −0.02 |

Every textbook says ATF6, IRE1 and PERK are the three UPR branches. The supplied singles already show that the
branches are **not** independent: PERK knockdown lowers the ATF6-chaperone program more than ATF6 knockdown does.

The task asks for the held-out pairs and the triple, so the model must decide how these partial dependencies combine.
The answer is in neither the textbook nor the prompt. M02 then asks which experiment would discriminate two such
hypotheses: design reasoning over the same atoms.

### 4.4 Name versus evidence (I02)

An RPSA knockdown signature shows:

- RPS and RPL genes down;
- EIF5, DDIT3 and TXNIP up (integrated stress response).

In `name_only`, the symbol "RPSA" suggests the small-subunit ribosomal proteins from the name alone. In
`evidence_only` the model must infer it from the signature. That is harder: the RPS and RPL families fall together, so
the signature points to "cytosolic ribosome" more clearly than to the S subunit.

The gap between the two views measures how much a model's answer comes from the name rather than the data.

## 5. Where the argument is weak

These are disclosed here because a reviewer should weigh them. Several come from the 2026-12-09 audit
([audits/AUDIT-2026-12-09.md](audits/AUDIT-2026-12-09.md)).

1. **The reference families use public labels.** P01, P02, I01 and M04 can be answered from memory of PerturbQA or
   PertReasonQA. They are replications and contamination probes, not composition tests. M04's
   `reference_path_conditioned` variant even shows the outcome-consistent path in 91–98% of items.
2. **Raw-matrix exposure.** A single-cell model pretrained on the very cells of D02–D06 could in principle reproduce
   the treated means. For such checkpoints the composition argument reduces to "the model must still apply our
   estimand and margin". Their scores are reported by exposure stratum, and claims of out-of-distribution
   generalization are limited to sources the checkpoint did not see.
3. **Cross-profile publication.** An arm held out in one profile is often a public TRAIN support asset in another.
   - G08e: 591 of 591 test arms.
   - G09c: 2,384 of 2,395.
   - G04: 1,087 of 12,154.

   Chat prompts are isolated per episode, so a chat model cannot use this. But a system that can read the whole
   release, or that was trained on it, has effectively seen the G08 and G09c test responses.
4. **I02 identity is recoverable from the release files.** Hidden and named views share a `parent_episode_id`. Again
   this is harmless for chat prompts and fatal for anything that reads the JSON.
5. **G03 does not hold out compound families.** Chemical compounds are held out one at a time, so the HDAC-inhibitor
   class, for example, is mostly in TRAIN while two of its members are test. "Family transfer" holds only for
   genetic targets.
6. **M02's q01 has a count cue.** Identifiable panels always list 4 arms and non-identifiable panels 2. Design
   reasoning should be read against the resulting floor of about 0.72–0.75, not 0.5.
7. **Most labels say "no change".** On P03 test, 93.7% of eligible labels are `equivalent_mean`; on P08, 94.6%. The
   compositional signal lives in the rare `up`/`down` cells. The primary metrics are balanced, but the per-episode
   reward is dominated by the majority class.
8. **The combination claim is not yet testable.** PC6, the combination comparison, has only 14 test clusters and is
   not estimable in v0.1; hypothesis H3 is untested. P07/P08 are built and scored, but v0.1 cannot support a
   statistical claim that a model composes perturbations better than the additive baseline.
9. **Similarity is a strong shortcut.** kNN over training perturbations is a cheap and strong baseline. A model that
   beats it is doing more than nearest-neighbour recall. A model that ties it may simply be recalling neighbours.
10. **G07 confounds study with cell line** (Nadig HepG2/Jurkat vs Replogle K562/RPE1). It is a combined
    study-and-context shift.
11. **Interaction depends on scale.** P08 interaction on the log1p(TP10k) mean scale is not epistasis at the protein
    or fitness level.

## 6. Summary

What the eval rewards is the use of known atoms to reach an answer that no source states:

- held-out compositions;
- atoms supplied in context;
- baselines that already know the atoms;
- an estimand nobody reports.

The argument holds for chat models on the new families. It is weaker for the reference families, for single-cell
models with raw-matrix exposure, and for any system that can read the whole release. For those, the exposure strata
and the audit caveats above set the limits on what can be claimed.
