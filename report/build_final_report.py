"""Render the completed negative study from saved aggregate measurements."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads((ROOT / path).read_text())


def pct(value):
    return f'{100 * value:.2f}%'


def interval(values, units='%'):
    return f'[{100*values[0]:.2f}, {100*values[1]:.2f}] {units}'


registry = read('frozen_candidates.json')
assert registry['all_attempts_closed'] and not registry['candidates']
baseline = {p: read(f'runs/baseline/{p}_metrics.json') for p in ('dev', 'held_out', 'all')}
original = read('runs/baseline_dev/dev_metrics.json')
names = {1: 'Centering', 2: 'Gene-token ablation', 3: 'Contrast-span amplification'}
dev = [('Original (matched dev)', original, 'Reference', 'runs/baseline_dev/dev_probes.json')]
for number, name in names.items():
    decision = read(f'runs/attempt{number}/dev_selection.json')
    assert decision['status'] == 'rejected_on_dev'
    for random in (False, True):
        dev.append((name + (' random control' if random else ''),
                    read(f'runs/attempt{number}/' + ('random_' if random else '') + 'dev_metrics.json'),
                    'Control only' if random else 'Rejected on dev',
                    f'runs/attempt{number}/' + ('random_' if random else '') + 'predictions_dev_probes.json'))

lines = ['# BioReason weight-space programming: final report', '',
'''**No analytical edit passed the predeclared dev rule.** All three independent
attempts and their fixed random controls are complete. Centering disrupted
generation; gene-token ablation reduced both primary metrics; amplifying the
paired DNA-difference span increased the shuffled-DNA gap but left minority
accuracy unchanged. There is no retained candidate and no claim of a successful
weight-space intervention.

The [original task](task.md) and [user-approved amendment](protocol_amendment.md)
define the study. Both baseline replication gates passed. All attempts were
closed and an [empty candidate registry](frozen_candidates.json) was frozen
before any edited-model held-out or full-cohort evaluation. None was run.
The regression guard and final full-dataset regression gate are **not evaluated**
for rejected edits; they are not reported as passing.

## Main dev results

All entries below use the same 96 dev queries, 37 genomes, ordering, chunks and
Blackwell hardware. Minority accuracy has denominator 22. Shuffle is the mean
of three fixed shuffles; the gap is intact minus that mean. Conflict is the
fraction following the DNA donor's disease label.
''',
'| Model | Intact | Shuffled | Gap (pp) | Minority | Conflict | Disposition |',
'| --- | ---: | ---: | ---: | ---: | ---: | --- |']
for name, data, status, _ in dev:
    m = data['overall']
    lines.append(f"| {name} | {pct(m['intact_accuracy'])} | {pct(m['shuffled_accuracy_mean'])} | {100*m['intact_minus_shuffled']:+.2f} | {round(m['minority_accuracy']*m['minority_n'])}/{m['minority_n']} ({pct(m['minority_accuracy'])}) | {pct(m['evidence_conflict_follow_dna'])} | {status} |")
lines += ['', '''The rule requires **both** minority accuracy and the intact-minus-shuffled
gap to rise strictly. Attempt 3 has 6/22 minority answers correct, exactly the
matched original count, despite a +3.47-point gap. It therefore fails. The
centering random control improves both selection metrics, but it was one fixed
random direction, never an analytical candidate. Promoting it after observing
accuracy would constitute the prohibited accuracy-based search over random
weight values. No candidate was revised, combined or replaced using feedback.

![All dev edits and fixed controls with genome-bootstrap intervals](figures/dev_edit_results.svg)

## Uncertainty and paired comparisons

Intervals resample genomes 5,000 times, seed 0. Change intervals use paired
resamples against the matched original. Query-level exact McNemar tests assume
independent pairs; shared genomes violate that assumption, so these p-values
must be read alongside the clustered intervals. Dev results are exploratory
selection measurements, not held-out evidence.
''',
'| Analytical edit | Accuracy change 95% CI (pp) | Minority change 95% CI (pp) | Gap change 95% CI (pp) | McNemar gained/lost; p |',
'| --- | ---: | ---: | ---: | --- |']
for number, name in names.items():
    d = read(f'runs/attempt{number}/dev_metrics.json')
    ci, test = d['bootstrap_95'], d['mcnemar']
    cells = [interval(ci[key], 'pp') for key in ('intact_accuracy_change_vs_baseline', 'minority_accuracy_change_vs_baseline', 'intact_minus_shuffled_change_vs_baseline')]
    lines.append(f"| {name} | {' | '.join(cells)} | {test['gained']}/{test['lost']}; {test['exact_two_sided_p']:.6g} |")
lines += ['', '''The third edit's intervals include zero for all three changes. Its observed
gap increase is inconclusive even before applying the failed minority criterion.
Full intervals, random-control comparisons, minority McNemar results, and
PRNP/non-PRNP and original-train/test-val strata are in the
[machine-readable results](report/results/metrics.csv) and
[expanded table](report/results/table.md). Underlying JSON files also retain
per-stratum intervals. Small minority strata can have degenerate conditional
bootstrap intervals; these do not establish population certainty.

## Baseline replication and population differences
''',
'| Original, decoded in full cohort | Intact | Three-shuffle mean | Gap (pp) | Minority | Conflict |',
'| --- | ---: | ---: | ---: | ---: | ---: |']
for population, d in baseline.items():
    m = d['overall']
    lines.append(f"| {population} (n={m['n']}) | {pct(m['intact_accuracy'])} | {pct(m['shuffled_accuracy_mean'])} | {100*m['intact_minus_shuffled']:+.2f} | {pct(m['minority_accuracy'])} | {pct(m['evidence_conflict_follow_dna'])} |")
full = baseline['all']
lines += ['', f'''Full-cohort intact accuracy is **1,198/1,449 = 82.6777%**, within 0.01 of
the required 0.823. Shuffle accuracies are 1,197/1,449, 1,188/1,449 and
1,193/1,449; their mean **82.3096%** is within 0.01 of 0.814. The gate applies to
the mean. The full-cohort gap is +0.3681 percentage points, with 95% interval
{interval(full['bootstrap_95']['intact_minus_shuffled'], 'pp')}. Conflict follows
the DNA donor only 1.93% of the time. These are measurements of the original
model, not evidence that any edit improved it.

BF16 greedy generations changed when dev queries were batched alone rather
than inside the full cohort. For that reason a separate original dev reference
was run **before the first edit**, using precisely the candidate batching. It
scored 52/96 overall and 6/22 minority, with gap zero. A repeated intact run
reproduced all 96 input hashes, visible generations and parsed labels exactly.
The full-cohort-derived dev score (54/96) is not used for edit selection.
Earlier RTX/A100/A6000 outputs are archived separately and never substituted
into the Blackwell comparisons. Deterministic settings do not imply numerical
invariance across hardware or batch context.

## Data and frozen evaluation

The upstream subset reconstruction matches every mandatory count: 1,449 total
queries, 37 labels, original train/test/val 1,159/146/144; subset 165 queries,
14 identical-question groups, 63 genomes, 12 labels, six genes, 98 PRNP queries,
and original train/test/val 126/19/20. The subset has 118 strict-majority,
41 minority and six tied-maximum queries. Minority means frequency strictly
below the maximum within identical question text; tied maxima are excluded.

| Partition | Queries | Genomes | Minority | Original train/test/val |
| --- | ---: | ---: | ---: | --- |
| Dev | 96 | 37 | 22 | 71/13/12 |
| Held-out | 69 | 26 | 19 | 55/6/8 |
| Guard | 1,283 | 648 | Not a selection metric | 1,032/127/124 |

Seed 0 splits genomes within each gene; every gene occurs on both sides.
The guard excludes the subset and all held-out genomes. One outside-subset
query is excluded because its genome is held out. Cached intact pair overlap
is zero between dev/held-out and guard/held-out.

“Held-out” denotes the split for this editing study. **55/69 held-out queries
carry the dataset's original-train tag**; this is not a fresh model-training
test set. Only required aggregate unedited baselines were inspected there;
no held-out examples guided editing.

Evo2 `evo2_1b_base`, layer `blocks.20.mlp.l3`, was frozen. The upstream
cropping/truncation and permutation preprocessing produced **9,802 unique
token-level tensors, 71.79 GiB**, once, covering all 1,449 queries and all four
DNA conditions. The cache was preserved through interruptions and never
regenerated. Exact upstream prompt and Evo2 input IDs matched on eight dev
queries. Sources, revisions and hashes are in `data/audit.json`,
`data/raw/sources.json`, and the frozen cache manifest.

The original checkpoint is `mims-harvard/bio-posttrain-qwen3-1.7b-dna-sft`,
revision `0fc8d19d6a0fc3046cc3aa7b75e3627c4e2f225f`. The nominal “1.7B” name is
retained, but the actual untied-head checkpoint plus projector contains
**2,035,674,112 stored values**, the denominator for edit percentages.
Stored weights are FP32; neural inference uses BF16. vLLM 0.11.0, Torch 2.8.0
with CUDA 12.8 and greedy temperature-zero decoding use a 2,048-output-token
limit, fixed seed 0 and chunks of 12. Prefix caching is disabled.

`eval.py` applies the upstream answer-segment, punctuation and longest-label
substring rules over 37 canonical labels; unmapped answers count as wrong.
Missing or duplicate predictions error. Conflict donors have different question
text and disease labels within the same reporting partition. Residual hooks
capture the last prompt position during ordinary prefill without another
held-out neural pass. [The harness](frozen_eval.json) was frozen after the
baseline gate and before any edited accuracy; its hashes still verify.

## Diagnosis and exact edits

The [pre-edit diagnosis](diagnosis.md) hypothesized that a common projected
DNA offset obscures useful variation. Its source centroid norm was 1.09976;
the centroid accounts for 94.44% of **genome-mean** energy but only **38.52% of
individual-token** energy. These are different denominators. DNA norms are
comparable to text norms, and the projector has effective rank about 1,201/1,920;
neither a general magnitude shortage nor rank collapse was observed.

On 91 eligible dev generations from 36 genomes, equal-genome average attention
to DNA decreases from 4.816% at the last prompt position to 1.847% near the
reconstructed visible answer marker. Five generations lack that marker.
The answer read teacher-forces re-tokenized visible text in a different backend;
original generation token IDs were not retained. Context length and kernel
differences limit interpretation. This is an approximate descriptive read,
not causal localization. No routing patch was performed.

![Paired attention diagnostic](figures/dev_attention_read.svg)

Every edit starts from the original weights. All proposals, coefficients and
controls were fixed before any edited-model accuracy was seen. No optimizer,
neural training, fitted-label coefficients, accuracy-selected directions or
combined edits were used.

| Attempt | Stored values changed | % of full model + projector | Delta L2 norm |
| --- | ---: | ---: | ---: |''']
for number, name in names.items():
    metadata = read(f'attempts/attempt{number}/delta.json')
    lines.append(f"| {name} | {metadata['changed_values']:,} | {metadata['percentage_changed']:.10f}% | {metadata['frobenius_norm']:.9f} |")
lines += ['', '''1. **Centering:** subtract the equal-genome, token-weighted dev centroid
   from `dna_projection.bias`, coefficient exactly one. This preserves pair
   differences before quantization. It instead produced 0/96 correct answers,
   95 unmapped answers and 96/96 output-length terminations. The proposed
   offset removal is not sufficient and severely disrupts this checkpoint.
2. **Gene-token ablation:** zero the ten original input-embedding rows used by
   MET, NRAS, PRNP, PSAP, RET and VHL in dev question contexts. The untied output
   head and projector are unchanged. These BPE pieces also occur elsewhere, so
   this intervention affects more than gene-name positions. It lowers overall
   and minority accuracy and produces a negative DNA gap; it does not support
   this ablation as a useful shortcut repair.
3. **Contrast-span amplification:** let U span all 37 dev variant-minus-reference
   projected means, P=UUᵀ and mu the predeclared centroid. Compose the original
   projector with `y -> mu + (I+P)(y-mu)`: delta_W=P W and delta_b=P(b-mu).
   The multiplier is exactly two in the full span, one orthogonally; no direction
   subset is selected. The median pair norm is 0.00644. Pair differences can
   include cropping and indel effects, so the span is not assumed to isolate
   pathogenic signal. Its dev gap rises but minority accuracy does not.

Fixed seed-0 random controls match tensors, actual stored-value support and
per-tensor L2 norms. Projector controls use Gaussian directions; gene ablation
uses random signs preserving each absolute coefficient. FP64 accumulation
avoids large-tensor FP32 norm error. Attempt 3 stores exact FP64 differences
between rounded FP32 targets and originals; one ideal update rounds away, giving
3,934,207 actual changed values. A minimum representable step handles an erased
control entry without accuracy resampling. Applied-weight checks verify support
and norms, with maximum relative projector norm error about 1.1e-9. BF16 runtime
effects are recorded separately and need not have identical support.

## Label-fitted diagnostics and controls

These fits are diagnostics only; no fitted coefficient is written into neural
weights. Primary probes use standardization inside five genome-grouped folds,
fixed C=0.1, seed 0, on concatenated mean reference/variant projector features
and all residual layers. Bootstrap intervals condition on the saved out-of-fold
predictions. Each reporting population is cross-validated independently:
a held-out-population probe is **not** a classifier trained on dev and deployed
to held-out genomes.

| Dev model | Projected probe | Final residual probe | Final residual minority |
| --- | ---: | ---: | ---: |''']
for name, _, _, filename in dev:
    probes = read(filename)['probes']
    projected, final = probes['projected_dna_ref_var_concatenated'], probes['residual_after_block_28']
    lines.append(f"| {name} | {pct(projected['accuracy'])} | {pct(final['accuracy'])} | {pct(final['minority_accuracy'])} |")
lines += ['', '''Centering leaves linearly decodable information in residuals despite failed
generation. Probe decodability does not show that the decoder uses that
information causally. All-layer baseline curves and intervals are in the
[accuracy figure](figures/primary_baseline_probes_accuracy.svg),
[minority figure](figures/primary_baseline_probes_minority.svg) and linked CSV.
Every edited/control per-layer probe and interval is retained in its run JSON.

The text-only majority reference reproduces the paper's ten-seed five-fold
score at **70.8485%** on the 165 subset. The separate seed-0 control is 72.73%
there, 69.79% on dev, 65.22% on held-out and 96.34% on all queries. DNA shuffling
cannot affect it, so its gap is zero. Its dev/full minority accuracy is zero,
but held-out-population CV minority accuracy is **42.11%**: a globally minority
label can become common in that population's training folds. Minority accuracy
alone therefore does not establish DNA use.

A separate upstream-style reference probe (fixed C=1, ten five-fold seeds)
scores 72.12% on raw variant Evo2 means, 95% genome-bootstrap interval
[62.30, 79.60]%, containing the paper's 73.6% reference. This is **not an exact
numerical replication**. Projected reference-plus-variant means score 72.73%
[63.11, 80.15]%. This diagnostic used existing frozen-cache summaries, no new
Evo2/Qwen forward and no hyperparameter selection. See
[reference_probe_165.json](runs/reference_probe_165.json).

## Budgets, artifacts and resource accounting
''']
audit = read('runs/forward_budget_audit.json')
lines += ['| Attempt | Charged dev calls, including failures | Limit | Guard calls | Limit |',
          '| --- | ---: | ---: | ---: | ---: |']
for number, counts in audit['attempt_budgets'].items():
    lines.append(f"| {number} | {counts['dev_calls_including_failures']} | 50 | {counts['guard_calls_including_original_reference']} | 5 |")
lines += ['', '''Attempt 1 includes setup/diagnostic calls, five matched-reference conditions
and one intact repeat, plus its edit/control runs. Failed and interrupted calls
remain charged. Chunks are internal to one logical cohort/condition call.
There are zero edited-model final calls. Rejected edits are not evaluated on
the guard, so guard calls are zero and no guard accuracy was inspected.

The full [forward-pass log](forward_pass_log.jsonl),
[budget audit](runs/forward_budget_audit.json), original Evo2 log and frozen
manifests are retained. Twenty-five local tests passed, and the three numerical
delta/control tests also passed in the pinned remote Torch environment.
Hardware changes and interrupted runs are documented in [ledger.md](ledger.md)
and [setup_notes.md](setup_notes.md). No partial result is mixed into the primary
baseline. An interrupted unscored two-token setup default was corrected before
primary evaluation. The local watchdog interruption was identified and its
active-job check repaired before recovery.

Each `attempts/attempt{1,2,3}/` contains immutable `proposal.json`, analytical
`delta.pt`/`delta.json`, `random_delta.pt`/`random_delta.json`, and applied-weight
verification records. The proposal's historical `proposed_not_applied` field
is not current status; final dispositions are in `attempts/final_plan.json`.
`apply_delta.py` verifies original tensors and deltas, writes a separate edited
checkpoint, and never edits Evo2. For example, against the exact original
checkpoint:

```bash
python apply_delta.py --checkpoint checkpoints/original \\
  --delta attempts/attempt3/delta.pt --output checkpoints/reproduced_attempt3
```

The local `infra/primary_study_results.tar.gz` is a checksum-verified snapshot
of raw generations, intact features, deltas and analysis/runtime sources.
`infra/recovery_primary_study_receipt.json` records archive hash, feature CRC
and condition counts. It excludes credentials, raw Evo2 cache and large Qwen
checkpoints; the model revision is public and deltas are sufficient to recreate
edited checkpoints. The GPU was terminated after backup; the raw-cache disk
was then deleted with explicit user approval. Active pod and disk lists are
confirmed empty, with **$17.89 posted total and $0/hour ongoing resource charges**.
The raw Evo2 tensors are no longer retained; their saved summaries, provenance,
analysis features and public inputs remain. Recreating the raw cache requires
another encoding run. Full accounting is in [ledger.md](ledger.md), subject to
any delayed provider adjustment. No Tinker calls were made and Colab was
not used. Optional Phase 6 was not undertaken.

## Interpretation

The baseline shows a small, uncertain full-cohort DNA-shuffle gap and low
DNA-following conflict frequency, while probes recover substantial label
information. None of the three tested analytical interventions satisfies the
dev retention criterion. Centering specifically damages generation; ablation
does not help; span amplification yields an inconclusive gap change without
minority improvement. These results reject the tested repairs under this
protocol. They do not establish that every prediction ignores DNA or that
another intervention could not work. No edited held-out effectiveness or
full-dataset safety claim is available.

Sources: [Bio-Mirage paper](https://arxiv.org/html/2610.00898v1),
[Bio-Mirage code](https://github.com/mims-harvard/bio-mirage),
[Bio-Posttrain code](https://github.com/mims-harvard/bio-posttrain),
[BioReason code](https://github.com/bowang-lab/BioReason), and
[weight-space programming experiments](https://rikiyat.github.io/blog/weight-space-programming/).
Exact checked-out commits are recorded in the data audit.
''']
(ROOT / 'report.md').write_text('\n'.join(lines), encoding='utf-8')
print('Rendered final report from frozen aggregate measurements.')
