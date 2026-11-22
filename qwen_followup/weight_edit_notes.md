# Input gene-token ablation interface

`weight_edit.py` implements one fixed, label-free edit for the original
`Qwen/Qwen3-1.7B-Base` input embedding. It neither loads models nor reads benchmark
files. The caller supplies the pinned original checkpoint and original dev
question strings; the caller owns checkpoint/revision and population validation.
Preparation requires at least one whole-word occurrence of each of MET, NRAS,
PRNP, PSAP, RET and VHL. It gathers the tokenizer IDs overlapping those mentions
in their actual question contexts. Shared subword IDs also affect other uses of
those IDs, which is inherent to a stored embedding-row edit.

```python
from qwen_followup.weight_edit import (
    prepare_proposal, save_proposal, load_proposal, install_variant,
)

proposal = prepare_proposal(model, tokenizer, [row["question"] for row in dev_rows])
paths = save_proposal(proposal, proposal_directory)  # refuses replacement
# Later processes use the frozen artifact rather than preparing another edit:
proposal = load_proposal(proposal_directory)

model.eval()
with install_variant(model, proposal, "original") as edit:
    # Runner compares its outputs against the plain original checkpoint.
    pass
baseline_copy_audit = edit.report  # exit_checks are populated after exit

for variant in ("gene_ablation", "random_sign"):
    with install_variant(model, proposal, variant) as edit:
        # Runner performs the authorized evaluation here.
        pass
    audit = edit.report
```

`proposal.manifest` is JSON-compatible and records token support, question and
tokenization hashes, full original input/output weight hashes, stored dtype,
original tie status, PyTorch version, delta norm, changed-value count and payload
hashes. `proposal.proposal_sha256` identifies the frozen manifest. The artifact
contains `proposal.json` and the small CPU tensor payload `sparse_delta.pt`.
Neither file contains question text, labels, DNA or full embedding matrices.

The ablation delta equals minus each selected original stored weight. The only
control uses seed 0 and independent signs drawn in sorted-token-ID, row-major
order on the ablation's nonzero coordinates. Each control coordinate has exactly
the same absolute delta as its ablation counterpart. Its stored target is zero
or twice the original value, so matching survives BF16/FP16/FP32/FP64 storage;
nonfinite targets or any stored mismatch are rejected. There is no fitting,
strength parameter, optimizer, seed search or candidate selection.

Each context independently clones the original input `nn.Embedding` on its
current device and verifies an exact copy before changing selected rows. The
original embedding Parameter remains attached to the tied output head. Every
arm checks the original full input/output hashes before entering and restores
the original input module on exit, including exceptions. Exit audits verify
both original input and output weight values and objects. The module never calls
an output-head setter or `tie_weights`. Do not resize, train, re-tie, or save the
temporarily modified model inside a context: its published configuration still
describes tied embeddings. Offloaded/meta, quantized and max-norm embeddings are
outside this interface.

Local verification used a tiny tied fake model and tokenizer without checkpoint
or benchmark access. Checks passed in BF16, FP16, FP32 and FP64 for exact original
logits, multi-token gene spans, excluded non-gene substrings, deterministic
proposal preparation, zero ablation rows, matched stored control support and
magnitudes, unchanged output head, independent arms and exception restoration.
Proposal round-trip, replacement rejection, payload tampering, held-out partition
rejection and incomplete dev gene coverage were checked as well. System Python
with PyTorch 2.9.1+cpu ran these tests; the local Qwen environment's CUDA DLL import
was unavailable during this check. Real-Qwen generation equivalence and all
experimental scoring remain the runner's responsibility.
