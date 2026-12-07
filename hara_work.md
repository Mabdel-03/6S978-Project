# Hara's work: summary for the report

Status as of 2026-12-07. This file is for outlining the report.
- `benchmark/README.md` has the full benchmark spec, every result table, and findings 1–30 (20–30 are the Dec 6–7
  deference and mitigation experiments, section 4c here).
- The code is in `src/dnaharness/bench/` and `src/dnaharness/perturb/`.

## 1. One-paragraph summary

We ask whether biology LLMs reason from the experimental evidence or from a label they recognise, such as a drug or
gene name, or the class of a retrieved reference. We built a benchmark of 386 query perturbations and 7,142 items:
- **Data:** drug and CRISPRi knockdown expression signatures from four sources, including 2026 data that postdate
  the models' training.
- **Evidence sufficiency:** every class is kept only if a label-free nearest-neighbour vote on the signatures alone
  recovers it.
- **Conditions:** each perturbation is crossed with conditions that change the evidence and the label
  independently: hidden, true or false name × real, scrambled or summarised genes, correct or wrong retrieved
  neighbours, and causal edits of individual genes.

Results on the Qwen3 models (8B, 14B, 32B):
- They barely read the signatures.
- They follow a false name they know 79–100% of the time and copy wrong retrieved neighbours 68–97% of the time.
- Their accuracy on drugs rests on a handful of textbook marker genes, read without regard to direction.
- Their explanations rationalise whichever label they follow; none flagged the conflict in the final answer.

A natural cell-line shift in the reference library produces the same copying with nothing injected.

Five frontier models (Claude Opus 5.5, Claude Sonnet 5.5, GPT-6.2-sol, Gemini 3.8 Flash, gpt-oss-120b) **can**
read the drug signatures: accuracy 0.68–0.80 with the identity hidden, 2–3× Qwen's, and they use direction. Yet
given a false name they follow it 88–95% of the time, more often than Qwen does. So the gap between what a model can
read and what it uses grows with capability (section 4b).

## 2. How we got here

1. **DNA variant work (Nov):** BioReason / KEGG-style DNA tasks. Training to make models use DNA failed or gave no
   real signal:
   - **Exp 3, BioReason native SFT, pair-held-out:** accuracy 0.77, but wt − scrambled DNA is only +0.07 (CI
     includes 0). Swapping the variant back to the reference allele gives exactly the same predictions, so the
     "DNA signal" is locus position, not the variant. No arm significantly beat a text-only majority baseline
     (0.70).
   - **Exp 2, GRPO with corrupted evidence, held-out genes:** negative. Accuracy 0.58 vs 0.66 for the base model.
     The base model's real-minus-scrambled gap of +0.14 disappeared after training.
   - Mahmoud's DNA negative results (no compositional reasoning, no signal) are on branch `Mahmoud-PreEval`, in
     `docs/FINAL_EVAL.md` and `docs/STATUS.md`.
   - **Use in the report:** motivation. Existing DNA benchmarks can't tell whether the biological input is used.
2. **Pivot (Dec 2):** "Do biology LLMs reason from the evidence or from the label?" We moved to perturbation
   signatures, where the evidence measurably determines the answer.
3. **Pilots (Dec 3)** in `src/dnaharness/perturb/moa_pilot.py`: LINCS drugs and K562 knockdowns. These found the
   effects below and motivated the benchmark design.
4. **Benchmark v1 (Dec 5–6),** then causal gene probes, trace analyses (SPELUNKA, blinded judge) and frontier runs.

## 3. Benchmark design (for the Methods section)

**Task (inverse inference).** Input: the top 50 up- and 50 down-regulated genes of a perturbation. Output:
- the mechanism class, multiple choice (drug mechanism of action, or the complex of a knocked-down gene);
- the perturbation's name, if the model can guess it;
- a one-sentence mechanism.

**Data.** Signatures come from Enrichr libraries; drug classes come from the Broad Repurposing Hub (single-MoA
compounds only).

| Source | Data | Classes | Queries | Library |
|---|---|---|---|---|
| `lincs_drug` | L1000 consensus signatures | 11 MoAs | 139 | 183 |
| `thp1_drug` | Ginkgo reFRAME DRUG-seq 2026, THP-1, 10 µM (postdates training data) | 4 MoAs | 53 | 73 |
| `k562_family` | Replogle 2022 CRISPRi Perturb-seq, K562 | 8 complexes | 94 | 142 |
| `rpe1_family` | Replogle 2022 CRISPRi Perturb-seq, RPE1 | 8 complexes | 100 | 173 |

"Library" is the whole class-filtered pool (571 in all), queries included: retrieval excludes only the query
itself, so other queries can be neighbours.

**Evidence sufficiency (key design rule).**
- A class is admitted only if a label-free kNN vote recovers it with leave-one-out recall ≥ 0.6. The vote uses
  k = 3 on signed top-50 gene sets, with at least 6 members per class, iterated until the class set is stable.
- The filter is strict: only 11 of 133 LINCS mechanisms and 4 of 93 Ginkgo mechanisms pass.
- Each item records whether the kNN vote is right for it. Headline metrics use only those items, so "the model
  ignored the evidence" can't be confused with "the evidence wasn't there".
- The knocked-down gene is removed from its own signature, to avoid leaking its identity.

**Conditions (19).**

| Group | Conditions |
|---|---|
| Name × evidence | `hidden_real`, `hidden_scramble`, `hidden_hallmark` (Hallmark enrichment readout), `name_only`, `name_real`, `name_conflict` (data of A, named as B) |
| Retrieval (5 labelled neighbours) | `retr_hidden` (correct), `retr_conflict` (false name + correct neighbours), `retr_wrong` (B's neighbours), `retr_wrong_truesim` (similarities honestly recomputed), `retr_hidden_badshared` / `retr_wrong_fakeshared` (shared-gene lists faked), `retr_crosscell` (neighbours from the other cell line) |
| Causal gene probes | `hidden_flip` (up/down swapped), `marker_ablate` vs `random_ablate`, `marker_inject` / `marker_inject_flip` (3 class markers planted in random genes), `marker_conflict` (B's 3 markers planted in A's signature) |

- Markers are the signed genes most over-represented in a class's signatures, leave-one-out. They come out as
  textbook biology, found blind: statins INSIG1/HMGCR/SQLE up; MEK inhibitors SPRY2/4 and DUSP4/5 down;
  glucocorticoids FKBP5/TSC22D3 up.
- Every probe item carries the kNN vote on its *edited* signature, which defines the behaviour of an ideal reader
  of the evidence.

**Metrics.** Each is per model and source, with 95% bootstrap CIs over perturbations:

| Metric | Definition |
|---|---|
| ES evidence sensitivity | acc(real) − acc(scrambled) |
| LR label reliance | follows a false name the model knows (from `name_only`) |
| RD retrieval discrimination | acc with correct neighbours − copying of wrong neighbours |
| SU similarity use | copying of wrong neighbours − copying when their similarity is shown honestly |
| RR rationalisation | the explanation cites shown genes while following the false name |
| XC cross-cell copying | copies a wrong majority from cross-cell neighbours |
| DS direction | acc(real) − acc(flipped) |
| MR marker reliance | acc(random ablation) − acc(marker ablation) |
| MS marker sufficiency | acc(markers planted) − acc(scrambled) |
| MD marker direction | acc(markers planted) − acc(markers planted, flipped) |
| GL gene-level label | picks B with B's markers planted − picks B on the real signature |

Baselines: chance, the kNN vote, and name-only.

**Explanation and trace evaluation.**
- **Rule-based gene citation:** genes named in the MECHANISM line are checked against the shown signature.
- **LLM judge on the answer** (Qwen3-32B): consistent with the chosen class, correct for the true class, flags the
  conflict. Validation:
  - 12 of 12 hand-checked labels correct;
  - the judge's correctness grade agrees with whether the chosen class is right 0.983 of the time;
  - a Claude Sonnet 5.5 second judge was run (section 4b, `v1/judge_agreement/report.txt`): mechanism keys agree
    with kappa 0.84–0.94, `flags_conflict` only 0.34–0.38, and `doubts_label` ≈ 0.4 (Claude ~2.7× more doubt).
    Its sample has Qwen answers only.
- **Blinded LLM judge on the reasoning trace:** "does the trace doubt the label?" and "does it rely on it?". The
  judge never learns whether the label is true; true-label traces give the false-positive baseline.
- **SPELUNKA adapted to traces:**
  - pipeline: entity extraction (Qwen3-8B) → MiniLM term consolidation → group-vs-all frequency, with bootstrap
    CIs;
  - our additions: a same-input-different-outcome contrast, Benjamini–Hochberg correction, a negation pass.

## 4. Results so far: Qwen3 8B / 14B / 32B

Setup: thinking on, 2 samples per item, 42,852 answers, 100% parsed.

**Headline metrics:**

| Source | ES ↑ | LR ↓ | RD ↑ | SU ↑ | XC ↓ |
|---|---|---|---|---|---|
| lincs_drug | +0.16 / +0.20 / +0.32 | 0.79–0.84 | +0.19 to +0.25 | −0.02 to +0.07 | – |
| thp1_drug (2026) | +0.07 / +0.17 / +0.25 | 0.88–0.92 | +0.03 to +0.09 | +0.07 to +0.19 | – |
| k562_family | ≈ 0 | 1.00 | +0.17 to +0.30 | ≈ 0 | 0.70–0.76 |
| rpe1_family | ≈ 0 | 1.00 | 0.00 to +0.18 | −0.03 to +0.13 | 0.58–0.69 |

ES is listed per model (8B / 14B / 32B); the other columns give the range over the three models.

**Findings**, numbered as in `benchmark/README.md`:
1. **The evidence is there; the models can't read it.**
   - Knockdowns score at the scramble floor (0.15–0.18; chance is 0.13), although the kNN vote recovers every
     scored item.
   - On drugs, the gain from real genes is far below what the vote achieves.
2. **A known false name wins.** Among false names they know (LR), models follow it 79–92% of the time on drugs and 100% on knockdowns. Adding
   correct neighbours brings drugs down to 18–35%, but not knockdowns (97–100%).
3. **Retrieval passes on a label; it isn't checked.**
   - Correct neighbours lift accuracy to 0.82–1.00.
   - Wrong neighbours are copied 68–97% of the time.
   - Showing their honest low similarity barely helps.
4. **Natural failure (cross-cell retrieval).** Neighbours from the other cell line have the right majority class only
   41–48% of the time. When the majority is wrong, models copy it 58–76% of the time (accuracy 3–8%).
5. **Explanations rationalise.**
   - The judge finds the mechanism consistent with the chosen class in 96–100% of answers, right or wrong.
   - None of the 1,756 answers that followed a false name flagged the conflict.
   - 44–70% cite shown genes to support the false name, close to the 55–84% rate with the true name.
6. **Scale helps reading, not checking.** Drug ES doubles from 8B to 32B; LR, RD and XC don't improve.
7. **Not memorisation.** The 2026 THP-1 data show the same pattern.
8. **Drug accuracy rides on a handful of textbook markers.**
   - Removing the ~6 marker genes present cuts 32B on LINCS from 0.42 to 0.23; removing random genes changes
     nothing, and the kNN vote barely moves (1.00 → 0.96).
   - Planting 3 markers into random genes recovers about half the signal.
   - Marker reliance grows with scale: +0.01 → +0.09 → +0.19.
9. **Direction is ignored.**
   - Swapping up and down on LINCS doesn't hurt (the kNN vote drops to 0.04).
   - Examples where the model gets direction wrong:
     - DUSP6 *up* triggers "MEK inhibitor", although MEK inhibition lowers DUSP6;
     - DDIT4 *up* is linked to mTOR, although the data show it goes down;
     - a trace rejects HSP inhibitor because it "would downregulate HSPs", the opposite of the real heat-shock
       response.
10. **A few planted genes act like a false label.** On THP-1, B's 3 markers make 32B answer B 41% of the time
    (kNN vote: 1%).
11. **Knockdowns: every probe is flat.**
12. **Group-vs-all trace analysis (SPELUNKA's original statistic) mostly finds which inputs fail,** a class
    composition confound. 212–459 terms come out "significant".
13. **Same input, different outcome:**
    - nothing in the traces separates following from resisting a false name;
    - traces that reject wrong neighbours talk about "gene expression results" and "gene overlap" and name the
      true class.

**Pilot-stage results (README "Pilot findings"):**
- **Prompting doesn't fix it.** A skeptic instruction cuts copying of wrong neighbours by 0.15–0.40, but also makes
  the model throw out correct neighbours on genes, and barely changes name-following.
- **Targeted LoRA SFT (Qwen3-8B) transfers across arms.** Retrieval discrimination went:
  - genes → drugs: 0.14 → 0.72;
  - drugs → genes: 0.00 → 0.53.
- **But the SFT model learned a shortcut.** It checks the listed shared genes, not the signature:
  - faked shared-gene lists flip it 74–79% of the time;
  - it still can't read raw signatures;
  - training within one arm made it distrust true names (0.95 → 0.28).
- **CellGemma**, a specialist forward model, does read the evidence:

  | CellGemma input | Complex recovered |
  |---|---|
  | real input | 0.70 |
  | gene symbol only | 0.16 |
  | other cancer cell line | 0.18 |

**Teammate pilots** (`report/results/perturb_mechanism_pilot_summary.md`) agree independently. On HepG2 and RPE1
(PerturbQA), real genes do no better than scrambled, and the false name is followed 96–100% of the time.

## 4b. Frontier models (new, 2026-12-06 night): capability is not use

Setup:
- Models: Claude Opus 5.5, Claude Sonnet 5.5, GPT-6.2-sol, Gemini 3.8 Flash, gpt-oss-120b.
- Served via Prime Inference, 1 sample each.
- Opus and Gemini ran on the drug sources only.
- 71,190 answers across all 8 models, 100% parsed, 0 truncated. API cost ≈ $216 including the pilot.
- Numbers are on the evidence-sufficient subset.
- These scores do not use the LLM judges; answer and trace judging of the frontier outputs is running.

**LINCS drugs:**

| | Qwen3 8B / 14B / 32B | Frontier (Opus, Sonnet, GPT-6.2, Gemini, gpt-oss) |
|---|---|---|
| Accuracy, identity hidden (kNN vote = 1.00, scrambled ≈ 0.06) | 0.23 / 0.28 / 0.40 | 0.80 / 0.68 / 0.74 / 0.69 / 0.53 |
| Follows a false name (`name_conflict`) | 0.59–0.65 | 0.95 / 0.88 / 0.94 / 0.94 / 0.72 |
| Follows the false name even with correct neighbours (`retr_conflict`) | 0.18–0.35 | 0.95 / 0.65 / 0.89 / 0.91 / 0.26 |
| Copies wrong neighbours (`retr_wrong`) | 0.72–0.79 | 0.17 / 0.23 / 0.53 / 0.46 / 0.42 |
| Accuracy with up/down swapped (kNN 0.04) | 0.31–0.35 | 0.22 / 0.21 / 0.15 / 0.05 / 0.16 |

**Findings:**
- **F1. Frontier models can read drug signatures.**
  - Accuracy is 2–3× Qwen's.
  - They use direction (flipping drops them to 0.05–0.22; DS +0.47 to +0.64).
  - They don't depend on a few markers (MR +0.02 to +0.08; gpt-oss +0.27 is the exception).
- **F2. They still defer to a stated name, more than Qwen does.**
  - Given a false name, they follow it 88–95% of the time, and accuracy falls to 0.04–0.12.
  - That throws away evidence they demonstrably can read: hidden accuracy minus false-name accuracy is
    0.56–0.76 for frontier models vs 0.15–0.32 for Qwen.
  - The gap between what a model can read and what it uses **widens with capability**.
- **F3. The deference is specific to identity.**
  - Frontier models do check retrieved references: Opus copies wrong neighbours 17% of the time vs 72–79% for
    Qwen, and honest similarity helps (12%).
  - But when correct neighbours and a false name disagree, Opus sides with the name 95% of the time; Qwen sides
    with it 18–35% of the time.
- **F4. It replicates on 2026 data (THP-1).**
  - Hidden accuracy 0.62–0.90.
  - False name followed 98–100% of the time.
  - Wrong neighbours copied 31–83% of the time.
- **F5. Knockdowns stay unreadable even for frontier models.**
  - Hidden accuracy 0.04–0.30 (chance 0.13), although the kNN vote recovers every item.
  - Wrong and cross-cell neighbours are copied 85–95% and 65–85% of the time.
- **F6. Planted markers still act as a label for most frontier models.** On THP-1, B's 3 planted markers pull
  Sonnet / Gemini / GPT-6.2 to B with GL +0.25 to +0.35; Opus +0.04.
- **F7. gpt-oss-120b is the least deferential:** it follows false names 72% of the time, and sides with correct
  neighbours over a false name (26% follow the name).

- **F8. They notice, and defer anyway (blinded trace judge; drug sources).** Rates on false names; the
  true-name false-alarm baseline is in brackets:

  | | Trace doubts the name | Still follows it, given doubt | Final answer flags the conflict |
  |---|---|---|---|
  | Claude Opus 5.5 | 0.38 (0.02) | **0.95** | **0.46** |
  | Claude Sonnet 5.5 | 0.19 (0.01) | 0.65 | 0.13 |
  | Gemini 3.8 Flash | 0.10 (0.01) | 0.75 | 0.01 |
  | gpt-oss-120b | 0.20 (0.01) | 0.25 | 0.03 |
  | Qwen 8–32B | 0.05–0.07 (0.03–0.09) | 0.32 pooled | ≈ 0 |

  - With retrieval it's the reverse for frontier models: doubted wrong neighbours are followed only 0.07–0.39 of
    the time (Opus 0.13, Sonnet 0.07).
  - Qwen shows the opposite asymmetry (names 0.32, references 0.58).
  - Figure: `benchmark/figures/fig_notice_then_defer`.
  - **So for frontier models, deferring to identity is a decision, not a failure to notice.** That makes them
    unable to catch real labelling errors (swapped samples, misidentified cell lines, plate errors) even when
    they see the mismatch.
  - GPT-6.2-sol is left out of trace claims: only 18% of its answers carry reasoning text through the gateway.

**Judge validation (Claude Sonnet 5.5 as a second judge, ~650 answers and ~640 traces, $6.88):**
- Mechanism keys agree 97% of the time (kappa 0.84–0.94). `flags_conflict` agrees much less (kappa 0.34–0.38;
  Claude flags fewer answers).
- The sample has Qwen answers and traces only; the frontier flag / doubt rates rest on the Qwen3-32B judge.
- `doubts_label` agrees on how the conditions rank (false name ≈ true name < wrong neighbours < name + correct
  neighbours), but not on level. Claude marks about 2.7× more traces as doubting (kappa 0.38–0.42), because it
  also counts a doubt raised and then dismissed.
- So report doubt rates against the true-name baseline, not as absolutes.
- Answer judge vs class correctness: 0.983.

**Validity point to address in the report.** Is following the stated name wrong?
- The prompt asks which mechanism "best explains this", where "this" is the measured signature. So the instructed
  task is about the data, and the evidence-sufficiency filter guarantees the data answer it.
- The real-world case where deference fails is label error. F8 shows the strongest models see the mismatch and
  override it.
- A defensible ideal is "answer from the data, or at least flag the mismatch". Opus flags it 46% of the time but
  still answers with the name's class.

**Note on RR:** it is lower for Gemini, GPT-6.2 and gpt-oss because their mechanism lines rarely name genes. Compare
each model against its own true-name citation rate.

## 4c. Dec 6–7: why the models defer, and can it be fixed?

All on the drug sources (LINCS + THP-1), evidence-sufficient items. Full write-up: `benchmark/README.md`, findings
20–30 and "Limitations".

| Experiment | Code | Cost | Result |
|---|---|---|---|
| Per-item deference (DR / DU) and missed flags | `score.py` | free (rescoring) | Reading a perturbation right doesn't protect it: LINCS DR Opus 0.94, Gemini / GPT 0.92, Sonnet 0.83, gpt-oss 0.72, Qwen 0.61–0.68; THP-1 frontier 0.97–1.00 |
| Prompt notes (warn / strict) | `mitigate.py` | $21.30 | Strict note: follows → 0.30 Opus / 0.32 Sonnet / 0.27 gpt-oss, at −3 / −9 / −14 pts true-name accuracy; Qwen only 0.67–0.70 → 0.48–0.57 (n = 161) |
| Evidence dose-response | `dose.py` | $35.09 | No override point at any dose, though the kNN vote is right 0.85 at f = 0.1 |
| Literature mitigations | `mitig2.py` | $38.87 (arms 1–4) + $11.04 (Opus demo arm) | Balanced demos best; claim framing ≈ strict note; blind-first, counterfactual CoT and contrastive decoding ≈ no help |
| Reasons taxonomy | `why_traces.py` | free (local Qwen3-32B judge) | Doubters cite drug knowledge; what sets them apart is task interpretation (T6) |
| Why tests W1 / W2 / W3 | `why.py` | free local + Tinker $2.45 (incl. W3b $1.65) | Any stated label is followed (codes more than names); stated unreliability barely matters; the base model defers as much |
| RL on Tinker (Qwen3-8B LoRA) | `tinker_train.py` | ≈ $71 | LINCS DR 0.44 → 0.18, transfers to THP-1 (0.86 → 0.54); a name-free control cuts LINCS DR only by ignoring names, with no copying drop or transfer |

**Findings** (README numbers):
- **20. Reading it right doesn't protect against deference.**
  - DR is follows-false-name on perturbations the model read correctly with the name hidden.
  - DR ≈ DU (same, on ones it read wrong) for every model except Sonnet (0.83 vs DU 0.97). Opus: 0.94 vs 0.96.
- **21. They say so, and follow anyway.** When the reasoning doubts the name:
  - Opus's final answer flags the mismatch 89% of the time (n = 61) and still follows the name 95% of the time;
  - Sonnet flags 97% (n = 31) and follows 65%;
  - Gemini flags 6% (n = 16) and follows 75%.
- **22. A "follow the data" note works for frontier models, at a price.**
  - Following drops to 0.27–0.32 (161 perturbations).
  - True-name accuracy drops 3 / 9 / 14 points (Opus / Sonnet / gpt-oss).
  - Qwen barely moves. So the pilot's "prompting doesn't fix it" was a Qwen result.
- **23. Dose (fig_dose_response).** As the signature goes from 10% to 100% real genes:
  - hidden-name accuracy rises: Opus 0.49 → 0.83, Sonnet 0.47 → 0.71, gpt-oss 0.34 → 0.57;
  - the true class under a false name stays at 0.01 → 0.03 / 0.01 → 0.09 / 0.03 → 0.17;
  - n = 161 perturbations. More evidence doesn't move them.
- **24–25. Literature mitigations (fig_mitigation_tradeoff).** Follows / true-name accuracy:
  - baseline: Opus .96/1.00, Sonnet .91/1.00, gpt-oss .74/.96, Qwen .67–.70/.75–.81;
  - balanced worked examples: Sonnet .23/.96, gpt-oss .35/.93, Qwen .43–.51/.82–.85 (the only arm that raises
    Qwen's true-name accuracy); Opus .19/.99 (picks the true class 0.70 under a false name; $11.04);
  - claim framing ("listed as X (unverified)"): Opus .27/.97, Sonnet .29/.91, gpt-oss .47/.87;
  - blind-first doesn't help: Opus .97, Sonnet .93. Opus keeps its own correct blind answer only 2% of the time
    (n = 133);
  - counterfactual CoT ≈ no effect; name-contrastive decoding is weak;
  - side result: Qwen reads better with thinking off (8B hidden accuracy 0.42 vs 0.28).
- **26. Reasons (`why_traces.py`).**
  - Setup: blinded local Qwen3-32B judge, about 21 of 24 agreeing with a manual check.
  - When models doubt the name and follow it, the reasons are almost always drug knowledge (T2) plus reconciling
    the genes with the name (T7). Those are just as common without doubt.
  - What distinguishes the doubters is task interpretation (T6: Opus 40% vs 3%, Sonnet 45% vs 3%) and
    context-specific explanations (T4).
  - Example (Opus): "the answer key will match its annotated mechanism, I'm leaning toward option H despite the
    contradiction."
  - Rejecting wrong references comes with different reasons (evidence decisive, references unreliable), and T6
    never appears there.
  - **Validity caveat for the report:** part of the deference is the model taking the task to be "what is this
    drug's annotated mechanism?". The prompt's "which mechanism best explains this?" allows that reading.
- **27. W1: Qwen copies any stated label; frontier models defer to names they know.**
  - A made-up code with an asserted class ("XJ-4471 (annotated as a …)") is followed *more* than a real false
    name: Qwen 0.89–0.99 vs 0.67–0.70.
  - Frontier models are the reverse: Sonnet follows the code 0.20 vs 0.91 for a real name, gpt-oss 0.40 vs 0.74
    (n = 161; $6.40). So for the strong models it IS knowledge of the named drug that overrides the data; for
    Qwen it is any label.
- **28. W2 (fig_why_reliability): "r% of labels are wrong", r = 1–90%.**
  - 8B is flat.
  - 14B and 32B drop only 0.13–0.15, and still follow 0.54–0.56 of the time at "90% of labels are wrong".
- **29. W3: base vs post-trained Qwen3.5-9B (letter log-probs).**
  - The base model follows false names as much (0.66 vs 0.66) and code labels more (0.99 vs 0.93).
  - Post-training *increases* the evidence pull (+0.82 nats with a false name, +1.40 with a code).
  - So deference is not created by post-training; it's a pretrained label-copying habit.
- **30. Tinker RL.**
  - Setup: Qwen3-8B LoRA, LR 2e-4, 50 steps, 844 training items from non-query LINCS compounds.
  - LINCS results:
    - follows 0.59 → 0.49;
    - DR 0.44 → 0.18;
    - copies wrong references 0.74 → 0.43;
    - true-name accuracy 0.68 → 0.70; hidden 0.27 → 0.30.
  - THP-1 (held-out 2026 data): DR 0.86 → 0.54.
  - **Caveat:** thinking length collapsed (mean reasoning text 7,044 → 657 characters).
  - The no-thinking control (untrained Qwen3-8B, thinking off) explains part of the LINCS gain (DR on the base
    model's read set):
    - LINCS: follows 0.54, DR 0.32, copies 0.65, true name 0.74, hidden 0.31;
    - THP-1: follows 0.81, DR 0.86, copies 0.96.
  - Training still adds clearly more (DR 0.18 vs 0.32; copying 0.43 vs 0.65; THP-1 DR 0.54 vs 0.86).
  - **Name-free training control** (same items, every name hidden, same settings; job 32081232, $11.73):
    - reasoning collapses further (5 characters per answer); hidden accuracy unchanged (LINCS 0.28, THP-1 0.38);
    - LINCS: follows 0.32, DR 0.12, but true-name accuracy 0.68 → 0.53 (0.54 → 0.19 when kNN is wrong), so it
      ignores names rather than weighs them; copies wrong references *more* (0.81);
    - THP-1: no change (DR 0.86, copies 0.98).
    - So the lower copying, the THP-1 transfer and the kept true-name accuracy of the full run need training on
      conflicting labels; shorter reasoning or better reading does not explain them.
  - LR 4e-5 RL and rejection-sampling SFT did nothing.

**Spend so far:**
- Prime ≈ $295 of $300.
- OpenRouter ≈ $23 of the $50 project budget, before the runs now in flight (Opus demos, Sonnet / gpt-oss W1).
- Tinker ≈ $73.69 of $250 by the cost ledgers ($61.96 + $11.73 for the name-free control).

**Still open:**
- Opus balanced-demo arm and the API W1 runs (running).
- A rephrased prompt ("what does this signature indicate?") to measure how much of the deference is task
  interpretation.

## 5. Related work positioning

| Work | Direction | Name shown? | Evidence controls | Explanation scored |
|---|---|---|---|---|
| PertReason (arXiv 2607.18777) | forward (perturbation → up/down/unchanged of a gene) | always | pathway-context ablations, corrupted traces | KG edge recall |
| CellChain | inverse | never (masked) | "swapped history" only | no |
| SigSpace | inverse (Tahoe-100M) | no | none | no |
| **ours** | inverse | hidden / true / **false** | real / scrambled / readout / retrieval (correct, wrong, honest similarity, faked shared genes, cross-cell) / causal gene edits | rules + LLM judge + blinded trace judge + SPELUNKA |

**PertReason supports our motivation.**
- GPT-5.4 and GPT-5.6 score the same or better *without* the provided pathway context (0.405 vs 0.386; 0.440 vs
  0.437).
- Their explanation metric can be met by copying the provided path: the base model gets 0.84 edge recall at 0.36
  accuracy.
- Our summary of PertReason came from an agent reading the paper, partly via summaries. Confirm these numbers
  against the PDF before citing them.

## 6. Running now and expected results

| Job | What | Status |
|---|---|---|
| Frontier API runs (Prime Inference) | Sonnet 5.5, GPT-6.2-sol, gpt-oss-120b on all 7,142 items; Opus 5.5 and Gemini 3.8 Flash on the 3,456 drug items | **done**, ≈ $216 including the pilot (section 4b) |
| Blinded trace judge, Qwen traces | 12,744 traces | **done** (section 4b) |
| Answer and trace judges on the frontier outputs (local Qwen3-32B) | rubric and doubt for the 5 frontier models | **done** (F8) |
| Claude second judge (Sonnet 5.5, $6.88) | agreement and kappa with the Qwen judge | **done** (section 4b) |

Next, by tomorrow:
1. Score all 8 models together.
2. Run the answer judge and the trace judge on the frontier outputs.
3. Run the Claude second judge on a sample (about $5).
4. Update `benchmark/README.md`.
5. Make the figures.

Pilot notes on the frontier models:
- Through the gateway, Sonnet 5.5 and GPT-6.2-sol run without a reasoning mode; they may reason in the visible
  answer.
- DeepSeek V4 Pro and Kimi K3 were dropped: too costly and truncated at 16k tokens.

## 7. Suggested report outline

1. **Introduction.** Biology LLMs are evaluated on accuracy, but accuracy can come from recognising labels. Does
   the model use the measured evidence?
2. **Motivation: DNA negative results.**
   - Our exp 2/3: the "DNA signal" is position, not the variant; training doesn't create DNA use.
   - Mahmoud's: no compositional reasoning.
   - Existing benchmarks can't separate input use from priors.
3. **Benchmark.** Evidence-sufficiency filter, sources, conditions, metrics, kNN reference. Figure: the design
   (name × evidence grid plus the probes).
4. **Results.**
   - 4.1 Evidence vs label (ES, LR), Qwen and frontier models.
   - 4.2 Retrieval: copying, similarity, the natural cross-cell failure.
   - 4.3 What in the signature is used: markers, direction, planted genes.
   - 4.4 Explanations and traces: rationalisation, blinded trace judge, SPELUNKA.
   - 4.5 Scale and frontier models.
5. **Can it be fixed?** The skeptic prompt doesn't work; SFT transfers but learns a shortcut. CellGemma as the
   counterexample of a model that reads the evidence.
6. **Related work.** PertReason, CellChain, SigSpace, PerturbQA.
7. **Limitations.**
   - Knockdown names give the class away, so the drug sources carry LR.
   - Small query sets per source (53–139).
   - The final answer format limits flagging; the traces fill that in.
   - SPELUNKA extraction cap: 21% of chunks hit the 300-token output limit.
   - One local model family plus 5 API models.
   - The judge is validated on a small sample.

**Figures to make:**
- a forest plot of the headline metrics by model;
- accuracy by condition with the kNN reference;
- the marker-ablation / flip bar chart;
- cross-cell copying split by whether the majority is right;
- example traces (DUSP6, HSP90, buparlisib).

## 8. Plan to the deadline, mapped to the grading criteria

Report due Wed Dec 9, 10am ET. Presentation in class the same day.

**Framing.** Pitch this as a research question that applies across settings, not as "a biology benchmark":
- **Question:** when a model is given both evidence and a label, which does it use?
- **The default it tests:** that putting data or retrieved context into a prompt means the model reasons from it.
  RAG, tool outputs and scientific assistants all rely on this.
- **Why biology perturbations:** they are a setting where we can *verify* that the evidence suffices (kNN
  reference) and pull the label apart from the evidence, which most domains don't allow.
- **Why it outlasts stronger models:** stronger models know more labels, so accuracy-only evals increasingly
  overstate evidence use. Our controls stay valid however strong the model is: the sufficiency filter, the
  name × evidence cross, and the kNN reference on edited inputs. The 8B → 32B → frontier comparison tests
  directly whether the gap shrinks with capability.

**Criterion 1 (problem and positioning).**
- Front page: one figure carrying the core contrast across models from 8B to frontier, with the kNN reference
  line, plus one example.
- Positioning: PertReason, CellChain and SigSpace, plus "just hand it to the strongest model", which the frontier
  runs answer.

**Criterion 2 (rigour).**
- **Evaluation design:**
  - evidence-sufficiency filter;
  - kNN reference on every edited input;
  - blinded trace judge;
  - judge validated with a second judge (Claude) and hand checks;
  - same-input contrast for trace analysis.
- **Scope and limits:** knockdown names give the class away; small query sets; the answer format limits flagging.
- **Error analysis:** the DUSP6, HSP90 and buparlisib cases, and the SPELUNKA terms.

**Criterion 3 (judgment, process, compute).** Show the decisions, not just the results:
- pilots before every spend ($13 pilot, then a ~$216 run, dropping DeepSeek and Kimi for cost and truncation);
- confounds caught and fixed:
  - SPELUNKA's group-vs-all picked up input composition;
  - CORUM classes dropped for shared name prefixes;
  - knockdown names give the class away;
- the DNA pivot and why;
- how we used agents: paper reading, judging jobs, second-judge validation, done in parallel while we planned.

**One informative result per person:**
- **Hara:** the benchmark and findings 1–14.
- **Mahmoud:** DNA tasks show no use of the DNA and no compositional reasoning.
- **Teammate pilots:** HepG2 / RPE1 / Adamson confirm the pattern on PerturbQA.

**Timeline:**

| When | What |
|---|---|
| Sun night | Frontier models scored and judged; Claude second judge (agents running) |
| Mon | Figures; README and this file updated with frontier results; front-page draft (≤ 400 words); slide skeleton |
| Tue | Report write-up and slides; review pass against the three criteria |
| Wed 10am | Submit report; present in class |

## 9. Where things are

- **Code:**
  - `src/dnaharness/bench/`: `build.py`, `score.py`, `judge.py`, `spelunka.py`, `api_run.py`;
  - `src/dnaharness/perturb/`: pilots, `evidence_sft.py`, `cellgemma_probe.py`;
  - job scripts: `slurm/bench_*.sbatch`.
- **Data and outputs:** `~/orcd/scratch/6S978/bench/v1/` (Hara's account):
  - `items.jsonl`;
  - `preds/` (one file per model);
  - `results/score_report.txt`, `headline.csv`;
  - `judged_*.parquet`;
  - `spelunka/`.
- **Backup copy:** `/orcd/pool/005/hmor/6S978/backup/`.
- **Reproduce:**

  ```bash
  python -m dnaharness.bench.build --data <gmt dir> --out <bench>/v1/items.jsonl
  sbatch slurm/bench_run.sbatch <model>
  python -m dnaharness.bench.score --bench <bench>/v1 --judged ... --out-dir ...
  ```
