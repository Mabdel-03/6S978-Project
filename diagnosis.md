# Pre-edit diagnosis

Historical record: the measurements and hypotheses below preceded edited-model
accuracy. All three tests are now complete and rejected on dev. Final results,
controls and limitations are in [report.md](report.md); the hypotheses below
are preserved rather than rewritten after seeing their outcomes.

Recorded from the completed unedited intact run while the shuffled baseline
controls are still running. No edited-model result informed this diagnosis.

After GPU interruptions, the current primary GPU started a fresh baseline.
The edit formula and unlabeled source are unchanged; all eventual
selection and final comparisons use the fresh baseline on matching hardware.
The initial RTX proposal is preserved beside the revised proposal. Among the
first 528 matched unedited queries, text-token and projected-DNA hashes match
exactly, but 70 parsed answers differ across GPUs. The preliminary RTX
generation metrics below therefore cannot serve as the current edit counterfactual.

The specific claim to test is: **the common offset of projected DNA tokens
suppresses the influence of genome-specific variation on disease decoding;
subtracting that offset in the projector bias will improve minority-label
accuracy and the intact-minus-shuffled gap on development genomes.**

The evidence supports testing this claim, but does not establish it causally:

- The original model answers 55/96 development queries correctly (57.29%),
  including 5/22 minority queries (22.73%).
- Fixed, standardized, five-fold genome-grouped diagnostic probes score 69/96
  from mean-pooled projected DNA (71.88%) and 74/96 from the last prompt token
  after the final block (77.08%). Their minority accuracies are 19/22 (86.36%)
  and 13/22 (59.09%). These probes fit labels; their coefficients never enter
  the model weights. The final-residual accuracy interval is 63.74–88.14%, and
  its minority interval is 0–85.71%, using a genome-cluster bootstrap conditional
  on the fitted out-of-fold predictions. The small number of minority genomes
  makes this uncertainty substantial.
- The shared centroid of the 37 development genomes' projected token means has
  norm 1.09976 and accounts for 94.44% of their mean-vector energy. The median
  genome-mean norm is 1.12981; after subtracting the centroid it is 0.24297.
  This is a statistic of genome means, **not** a claim that 94.44% of individual
  token energy is constant.
- The bf16 projector has effective rank about 1200.88 of 1920 possible input
  dimensions. The median text embedding norm is 1.58070. These measurements
  do not support a simple rank-collapse diagnosis.

Label information remains recoverable in the late prompt residual, so it is
too strong to say that Qwen discards all DNA information. The proposed test
concerns whether an input offset weakens its use during decoding. Attention
measurements below refine this prior. The completed baseline has now passed its
intact and mean-shuffle gates. Probe separability alone does not prove the model's answer causally
depends on DNA.

The dev-only attention read on the current GPU adds two measurements:

- Across all individual projected tokens, the shared dev centroid accounts
  for **38.52%** of mean squared token norm. DNA-token norm quantiles
  (5th/50th/95th) are 1.314/1.664/2.251, compared with
  1.055/1.581/1.836 for text embeddings. The model therefore has no general
  shortage of DNA embedding magnitude. Centering will remove a substantial
  common component while retaining variation; whether that helps is unproven.
- On 91 dev generations with a visible `Answer:` marker (36 genomes), mean
  attention mass on DNA falls from **4.816%** at the last prompt token to
  **1.847%** at the reconstructed answer prefix. Both averages give equal
  weight to each eligible genome. Five dev generations lack that marker.
  The [attention figure](figures/dev_attention_read.svg) shows all heads and
  layers. Some heads attend strongly to DNA; the overall mean does not imply
  every head ignores it.

The answer diagnostic teacher-forces re-tokenized visible generated text using
the original checkpoint in Hugging Face. Original generated token IDs were not
saved, and omitted special tokens or different kernel arithmetic can change
the reconstructed state. It is an approximate read, not a measurement of the
exact original decoding trajectory. The drop also includes the effect of a
longer context and is not a causal estimate. No gold labels enter either read.
The centering formula and coefficient remain those recorded before these
diagnostics; no edited accuracy has been observed.

The proposed edit changes only `dna_projection.bias`: subtract the equal-genome
mean of the intact development projected tokens, weighting reference/variant
means by their token counts. This changes 2,048 values, or 0.0001006055% of the
2,035,674,112 stored Qwen-plus-projector values. Reference/variant differences
are preserved by this translation before inference quantization. The offset
uses no labels, fitted probe, accuracy-selected coefficient, or optimizer.

An improvement must satisfy both dev selection metrics and the aggregate
regression guard. The fixed seed-0, support/norm-matched random edit will test
whether any gain is specific to this direction. A null result or failed guard
will count against retaining the edit. No weight edit is applied until the
complete original-model replication gate passes and the harness is frozen.

Sources are the aggregate `runs/dev_baseline_probes.json` and
`runs/cached_projection_statistics.json`, with runtime and data provenance in
the setup notes and `data/` manifests. The bias-centering proposal is recorded
in `attempts/attempt1/proposal.json` before delta construction.

Two independent tests were also specified before observing any edited accuracy:

- [Attempt 2](attempts/attempt2/proposal.json) tests the gene-name shortcut by
  zeroing ten original input-embedding rows covering the six dev gene names.
  This changes 20,480 values (0.0010061%). The BPE pieces also occur elsewhere,
  so the aggregate guard is necessary. Its seed-0 random-sign control preserves
  every update magnitude, and hence support and norm, both in stored FP32
  weights and after the runtime BF16 cast. This property was checked on the
  actual original rows before evaluating an edit.
- [Attempt 3](attempts/attempt3/proposal.json) tests whether paired allele
  variation is underweighted. It doubles the complete rank-37 span of dev
  reference/variant mean differences, preserves the shared centroid, and
  leaves orthogonal components unchanged. The affine map is implemented by
  composing the original projector with that fixed transformation. It changes
  3,934,207 stored values (0.1932631%) after FP32 rounding; its analytical
  transformation uses the derived rank-37 map. Median paired-difference norm is 0.00644, and mean squared paired
  difference is 0.00505 of between-genome variation. These differences may
  include cropping or indel effects, so they are not assumed to isolate
  pathogenic information. Its control is one fixed seed-0 Gaussian direction
  with matched support and per-tensor norm.

Each attempt starts from the original tensors, has its own pass budget, and
must improve both dev metrics before the separate aggregate guard is run.
No gene-token subset, contrast direction subset, ablation strength or contrast
multiplier will be selected using accuracy. No edits are combined.
