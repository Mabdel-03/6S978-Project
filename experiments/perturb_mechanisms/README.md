# Perturb-seq mechanism review

This experiment asks whether an LLM can explain an observed expression signature using the measurements it was given. The Replogle K562 gene arm supplies a ranked list of expression changes for each knockdown. The listed changes summarize the response across cells. Claims about intermediate causal steps need support from independent experiments. [Replogle et al.](https://pubmed.ncbi.nlm.nih.gov/35688146/)

## Public datasets

The local downloads are under `data/raw/perturb-mechanisms/`. The [dataset manifest](datasets.json) records the source URLs, checksums and verified coverage. PerturbQA's tables are pinned to the recorded Git revision. The downloaded data and generated prompts are stored in Git-ignored paths.

| Source | Local files | Role in the benchmark |
| --- | --- | --- |
| Replogle K562 via Enrichr | `enrichr/PerturbSeq_ReplogleK562.gmt` and `enrichr/MSigDB_Hallmark_2020.gmt` | Supply signed response signatures and the pathway gene sets used by the existing pilot. The unchanged loader finds 157 eligible knockdowns across ten classes. [Enrichr library catalog](https://maayanlab.cloud/Enrichr/#libraries) · [Replogle et al.](https://pubmed.ncbi.nlm.nih.gov/35688146/) |
| PerturbQA K562 | `perturbqa/k562-dir.csv`, `k562_pert-gse.json` and `k562_gene-gse.json` in that directory | Check expression direction on the official test split. The enrichment reference files provide expert labels for 52 perturbation groups and 25 expressed-gene groups. Those annotations describe the groups using Replogle data and have no published train/test split. [PerturbQA paper](https://arxiv.org/html/2502.21290v1) · [Files and attribution](https://github.com/Genentech/PerturbQA#data-attribution-and-license) |
| PerturbQA RPE1 and HepG2 | `perturbqa/rpe1-dir.csv` and `perturbqa/hepg2-dir.csv` | Use the official splits for a cross-cell-line comparison. RPE1 is from the Replogle study. HepG2 is from the Nadig screen. The shared measurement is the direction of expression change. [PerturbQA documentation](https://github.com/Genentech/PerturbQA#differential-expression-and-direction-of-change) · [Nadig dataset](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE264667) |
| Adamson K562 unfolded protein response | `adamson/adamson_2016_upr_epistasis.h5ad` | Use this independent study for a narrow set of questions about pathway branches. Its single and combined perturbations allow checks against the response in different intervention groups. The processed file has 15,006 cells and 20 intervention labels. Match the context of each claim before treating a figure result as support. [Adamson et al., Figure 3](https://pmc.ncbi.nlm.nih.gov/articles/PMC5315571/#F3) · [Processed dataset](https://pertpy.scverse.org/en/1.5.0/api/data/pertpy.data.adamson_2016_upr_epistasis.html) |

A fresh render at `runs/perturb-mechanism-data-20261205/items_gene_v2_fresh.jsonl` contains 810 prompts for 90 knockdowns. Of those targets, 20 occur in the official PerturbQA K562 direction test split, covering 279 perturbation–gene pairs. The full eligible pilot pool contains 36 test targets. Use the 20 matched targets for an initial comparison on direction, and preserve the published test labels. The explanation review can draw from the broader K562 pilot because it scores a different outcome. The fresh prompts have their own provenance. Use the original prompt archive for any existing ORCD predictions.

## Run the pilot

Run these commands from the repository root on ORCD in the team's `dnaharness` serving environment. `PILOT` points to the directory with the existing items and predictions. You can point it to a copy in your own scratch space. The `prepare` step also runs on a CPU on a local machine with those files and the package installed. On PowerShell, use the equivalent local paths and `$env:PYTHONPATH = 'src'` if the package is unavailable.

```bash
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export PILOT="${PILOT:-$HOME/orcd/scratch/6S978/pilot_perturb}"
```

**Reuse archived predictions.** Supply the exact v2 item file used to generate the predictions. Pilot IDs are positional and reused when regenerating items, so archive the items with their matching predictions. Use one prediction file per model or thinking setting. The default selection is up to 24 perturbations sampled across the available classes with seed 0, and the default response is sample 0 for each prompt. The same three conditions are required for every selected perturbation and model.

```bash
python -m dnaharness.perturb.mechanism_review prepare \
  --items "$PILOT/items_gene.jsonl" \
  --preds "$PILOT/preds_gene_Qwen3-8B.jsonl" \
  --out "$PILOT/mechanism_review_v1"
```

**Collect fresh predictions if needed.** If the v2 items are missing, use the existing `moa_pilot build --task gene --set v2` with the team's `PILOT/data` directory, which must contain `PerturbSeq_ReplogleK562.gmt` and `MSigDB_Hallmark_2020.gmt`. Freeze the subset before inference, then run the existing pilot on it. The Slurm job uses the configured `DNAH_ROOT` serving environment and expects `logs/` to exist in the submission directory.

```bash
python -m dnaharness.perturb.mechanism_review select \
  --items "$PILOT/items_gene.jsonl" --out "$PILOT/items_gene_review.jsonl"
mkdir -p logs
TASKS=gene SET=_review sbatch slurm/moa_pilot.sbatch Qwen/Qwen3-8B
```

After the job completes, use `items_gene_review.jsonl` and `preds_gene_review_Qwen3-8B.jsonl` in `prepare`. The chosen outputs include the real signature with the identity hidden, a randomly scrambled signature with the identity hidden, and the real signature paired with an incorrect name. Every condition also includes a generic explanation that is given the correct class. This baseline checks whether the rubric awards credit for linking an explanation to the specific measurements.

### Isolated ORCD run with Transformers

The `lesterhg` ORCD checkout does not contain the perturb pilot module or the shared `DNAH_ROOT` serving environment. An isolated run can use `transformers_infer.py` and the existing CUDA/Transformers image at `/orcd/scratch/orcd/013/lesterhg/astra-native-20261128.kzvj1V/evo2-30869827.sif`. It downloads the pinned public Qwen3-8B revision to the run's own `hf_home` on the regular CPU partition, then runs inference on one L40S GPU. This avoids edits to the existing checkout and keeps the model cache with the run artifacts.

Place these files in a new run directory, create its `logs/` directory, and submit the two jobs in order:

```bash
sbatch download_model.sbatch
# Wait for the download job to complete successfully.
sbatch run_transformers.sbatch
```

The inference job reads `items_gene_review.jsonl` and writes one response per prompt to `preds_gene_review_Qwen3-8B.jsonl`. The sampler follows the pilot's temperature, top-p and top-k settings and enables Qwen thinking. `MAX_NEW_TOKENS` sets the generation cap (2,048 by default); `OUTPUT_NAME` selects a separate output file when comparing caps. Each output records the pinned model revision, cap and finish reason. `finish: "length"` marks responses that hit the cap.

In the 2026-12-05 pilot, 42 of 72 responses hit the 2,048-token cap before producing a parseable final answer. The frozen 72 prompts were rerun with a 4,096-token cap; 12 responses hit that higher cap, 62 class answers parsed, and 61 mechanisms were available for human review. These are completion and parsing diagnostics, not mechanism-quality scores. Keep the original run and the longer-cap rerun as separate artifacts.

## Review and score

1. Ask a curator to fill `references.csv` from the literature, independently of the model answers. For each case, include a primary source, the experimental result supporting the link from the perturbed process to the observed response, and any competing explanations or limits. A missing or inconclusive source should be recorded as such. Hold the reference sheet fixed for both reviewers.
2. Give each reviewer a separate copy of `review.csv`. Each row contains the displayed prompt, the model's class answer and its explanation. Model identities, explicit condition labels and the answer key are in `key.json`, which the coordinator keeps during review. Reviewers can first grade grounding against the prompt, then consult the curated reference sheet by `case_id` when grading support. A reviewer may infer the condition from the prompt.
3. Fill `grounding` and `support` using the labels below. Add a short `notes` entry with the cited expression change or the reason for uncertainty. If no explanation parsed, the scorer keeps the response in the model's denominator and gives no explanation credit.

| Field | Label | Use when |
| --- | --- | --- |
| `grounding` | `grounded` | The explanation uses at least one measured expression change from the displayed prompt, gives the correct direction and links it to the explanation. |
| `grounding` | `unsupported` | The explanation is generic or gives no verifiable link to a displayed change. |
| `grounding` | `contradicted` | The explanation cites a direction or measurement that disagrees with the prompt. |
| `support` | `supported` | The independent experimental reference supports the proposed link from the process to the response in the relevant context. |
| `support` | `plausible` | The proposed link is consistent with the evidence, but the reference leaves it unresolved or supports multiple explanations. |
| `support` | `contradicted` | The independent evidence conflicts with the proposed explanation. |
| `support` | `unassessable` | The explanation lacks a testable link, or the references give too little evidence to assess it. |

```bash
R="$PILOT/mechanism_review_v1"
python -m dnaharness.perturb.mechanism_review summarize \
  --key "$R/key.json" --reviews "$R/reviewer_1.csv" "$R/reviewer_2.csv" \
  --out "$R/summary.json"
```

Use `grounded_and_supported` as the primary explanation score. Both reviewers must mark an answer grounded and supported. The summary includes class accuracy, the number of correct classes without a grounded and supported explanation, reviewer agreement and disagreements, and the differences between conditions with paired bootstrap intervals over perturbations. A correct class with a missing explanation, an inconclusive reference or reviewer disagreement can all contribute to that count. The per-rating counts help distinguish these cases. The intervals describe this pilot's sampled cases and one response per prompt.
