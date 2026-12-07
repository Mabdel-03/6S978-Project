# DR-006 — Frozen C2S perturbation completion is exploratory

Date: 2026-12-07 · Status: accepted · Code: `models/c2s.py`, `services/c2s_engine.py`,
`configs/models/serving.yaml` (`profile_systems`) · Checkpoints: C2S-Pythia-410m @51f7c9d4, C2S-Scale-Gemma-2-2B
@5ddf28b8, C2S-Scale-Gemma-2-27B @44c2ff7d

## Context
Upstream perturbation prediction (cell2sentence tutorial 10) is a **fine-tuning recipe**. The released
checkpoints were not trained on that template. The cards document only the cell-type prompt.

## Decision
* **Frozen use.**
  * The frozen checkpoints get tutorial 10's prompt verbatim, as ported in bio_reasoning's c2s_bench at
    @6599c9d5. Perturbation phrases are "CRISPRi knockdown of SYM", "CRISPRa activation of SYM" and
    "<drug> at <dose> nM".
  * Decoding is greedy, as upstream. The budget is `4 × genes + 32`, capped by the 8,192-token context, with
    no stop strings.
  * Results are reported as **exploratory** in their own table.
  * Adapted variants (train-only fine-tunes with the tutorial recipe) are separate systems (`regime: adapted`).
* **Control sentence (DEVIATION from single cells).** The top 1,000 genes of the matched-control pseudobulk.
  Ties are broken by symbol, a fixed rule.
* **Readout.**
  * Every sentence is read back with the C2S rank model, `log1p = a + b·log10(1 + rank)`. It is fit by least
    squares on the control profile itself, which is public input with no outcome used.
  * Δ̂ = predicted value − control value, with an absent gene valued 0. A copy of the control gives Δ̂ = 0.
  * Ranked endpoints come from |Δ̂| (T-M05). Closed classes use the same train-only calibrator path as
    CellGemma (DR-016 item 6).
* **Parity.**
  * The card's cell-type example on fixed real sci-Plex3 control cells must give the identical greedy answer
    on HF and vLLM.
  * Tutorial-10 prompts must agree by the greedy criteria declared in `configs/models/parity.yaml` (`c2s`)
    before any output existed.
  * Eligibility for the main tables is frozen on dev: a system whose dev sentences are mostly invalid or
    copies is reported, not tuned.
