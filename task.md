# Task: weight-space programming on BioReason (DNA) to make it use its Evo2 embeddings

## Your role
You are the weight-space programmer. You will read and directly edit the weights
of a small biological reasoning model, without gradient descent, so that its
disease predictions depend more on its DNA embeddings. Then you will measure
honestly whether that worked.

## Background
- Weight-space programming (WSP): an LLM reads a network's weights, reasons about
  what each part computes, and writes new values directly. No optimizer, no
  training loop. Reference: "Sparks of Weight-Space Programming" (Takehi, Teoh,
  Zhang, Khattab, Nov 2026), https://rikiyat.github.io/blog/weight-space-programming/
  Read Experiments 7 and 8 first; they are the closest to this task.
- The problem: "When Do Biological Reasoning Models Use Their Biological Inputs?"
  (arXiv 2610.00898) shows BioReason barely uses its Evo2 DNA embeddings. Shuffling
  the DNA leaves accuracy almost unchanged, yet a linear probe on the same
  embeddings predicts the label. The signal reaches the LLM and is ignored.
  Code: https://github.com/mims-harvard/bio-mirage
- Model: mims-harvard/bio-posttrain-qwen3-1.7b-dna-sft (Hugging Face). Merged
  Qwen3-1.7B plus dna_projection.pt, a linear map from Evo2 hidden size 1920 to
  text hidden size 2048. Evo2 evo2_1b_base is frozen and not in the repo. Take
  the embedding layer name and other settings from dna_model_config.json.
  Loader and training code: https://github.com/mims-harvard/bio-posttrain and
  https://github.com/bowang-lab/BioReason
- Data: wanglab/kegg (1,449 queries: 1,159 train, 146 test, 144 val; 37 disease
  labels). Fields: question, answer, reasoning, reference_sequence,
  variant_sequence.

## Resources and spending caps
- Prime Intellect ($200 credit, but considering this is a preview, spend at most $80): rent one GPU pod for all model work. Choose the
  cheapest GPU with at least 24 GB memory and attach a persistent disk. Terminate
  the pod whenever you are not running something. Hard cap: $80. Keep a ledger
  (hourly rate, hours, running total) in ledger.md.
- Tinker ($250 credit): a LoRA fine-tuning and sampling API over a fixed list of
  base models. It probably cannot host this model (custom weights, injected
  embeddings); check the docs. Do not use it for the core work. Its only use here
  is the optional Phase 6. Hard cap: $50.
- Google Colab: do not use unless I approve it.
- If you approach a cap, stop and report.

## Rules for what counts as weight-space programming
Allowed:
- Any analysis of the weights themselves (norms, SVD, composing matrices). Free.
- Budgeted forward passes on the dev split. One forward pass is one batched run
  over up to the whole dev split under one input condition, returning outputs,
  activations, or attention. Maximum 50 per attempt. Log every one.
- Edits you derive by reasoning, including directions computed from activation
  statistics (difference of means, principal directions).
Not allowed:
- Backpropagation, optimizers, or any training loop on the edited model.
- Random, evolutionary, or grid search over weight values scored by accuracy.
- Editing Evo2. Only dna_projection.pt and the Qwen weights may change.
Flag separately: any edit whose values come from fitting to labels (for example,
writing a fitted probe into the weights). Report these as "label-fitted", never
mixed with the main results.

## Phase 0: setup
1. Create the pod, clone the three repos, install dependencies, start ledger.md.
2. Evo2 can be hard to install. If it still fails after about two hours of
   effort, stop and report what failed.

## Phase 1: data
1. Rebuild the 165-query "genome-dependent" subset. First look in bio-mirage for
   an existing ID list or script. Otherwise: group all 1,449 queries by identical
   question text; keep groups with more than one distinct (reference, variant)
   pair and more than one disease label.
2. Verify against the paper: 165 queries, 14 text groups, 63 genomes, 12 labels,
   6 genes, 98 PRNP queries, 126/19/20 across train/test/val. If the counts do
   not match, stop and report.
3. Split the 63 genomes into dev (about 60%) and held-out (about 40%), seed 0,
   with every gene in both. All queries for a genome go to the same side. Tag
   each query with its original split.
4. Cache Evo2 embeddings once, using the repo's own preprocessing: intact, and
   shuffled (both sequences permuted) with 3 seeds. Cover all 1,449 queries.

## Phase 2: baseline and a frozen evaluation script
1. Write eval.py and freeze it before any editing. Deterministic decoding.
   Scoring as in the paper's Appendix A.2: lower-case, strip punctuation except
   hyphens, apostrophes and slashes, map to the 37 labels by substring match with
   the longest label first; no match counts as wrong.
2. Metrics, each on dev, held-out, and all 1,449:
   a. Accuracy with intact DNA.
   b. Accuracy with shuffled DNA (mean over 3 seeds), and the gap a minus b.
   c. Minority-label accuracy: accuracy on queries whose label is not the most
      common label for their question text. A model that ignores DNA scores
      near zero here. This is the primary metric.
   d. Linear-probe accuracy for the label from mean-pooled projected embeddings
      and from the residual stream at the last prompt token, per layer (5 folds
      grouped by genome).
   e. Evidence conflict: Evo2 from query A with text from query B; the share of
      answers that follow A.
3. Gate: on all 1,449 the unedited model should score about 0.823 intact and
   0.814 shuffled. If you are off by more than 0.01, stop and debug.
4. Reference points on the 165 subset: text-only majority predictor 0.708, Evo2
   linear probe 0.736. The paper's 1.7B SFT checkpoints scored about 0.45 to 0.56.

## Phase 3: read (no edits yet)
Find where the DNA signal is lost. Write diagnosis.md with one specific,
testable claim. Things worth checking:
- Projector: singular values, and norms of projected DNA tokens against text
  token embeddings.
- Attention: for each head, attention from the answer position to DNA positions
  against the gene-name tokens.
- Routing: patch DNA-position activations between two genomes that share a
  question text but differ in label; find the layers where the answer changes.
The paper's probe result suggests the projector keeps the signal and the LLM
does not read it. Treat that as a prior to test.

## Phase 4: write
1. Propose the smallest edit that tests your diagnosis. Before running, record
   the tensors touched, the number and percentage of weights changed, and the
   effect you predict.
2. Apply and evaluate on dev only. Keep an edit only if minority-label accuracy
   and the intact-minus-shuffled gap both rise and accuracy on all 1,449 falls
   by no more than 0.01.
3. Make up to 3 independent attempts, each from the original weights, each with
   its own 50-pass budget. Save every edit as a delta file plus an apply script.

## Phase 5: final evaluation
1. Freeze one candidate per attempt. Run held-out once per candidate. Do not
   inspect held-out examples before this.
2. Controls: (a) a random edit to the same tensors with the same number of
   weights and the same norm; (b) the edited model on shuffled DNA; (c) the
   text-only majority baseline.
3. Report 95% bootstrap intervals and a paired McNemar test against the unedited
   model. Held-out is only about 65 queries, so say plainly when a difference is
   within noise. Report PRNP and non-PRNP separately, and original-train against
   original-test/val separately.

## Phase 6 (optional, only if Phases 1 to 5 are finished)
Rerun Phases 3 and 4 with an open-weights model sampled through Tinker as the
programmer, using the same harness and budget. Report whether it finds a
working edit.

## Deliverables
- report.md: the diagnosis, each edit and its rationale, a results table
  (unedited, each attempt, each control) across all metrics, and a clear
  statement of what did and did not work. Negative results are acceptable.
- Delta files and apply scripts, eval.py, the forward-pass log, ledger.md.

## When to stop and ask
Counts or baselines that do not replicate, an install that will not work, a
spending cap, or any step where you would have to break a rule above to proceed.