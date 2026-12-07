# DR-021 — I02 publishes only training-arm signatures; classes are selected on a private train/dev pool

Status: accepted (2026-12-07) · Scope: I02 (spec §7 I02) · Task card: `docs/task_cards/I02.md`

## Context
I02 gives the model a measured response and asks which process the knocked-down gene belongs to. The response must be
shown, so a held-out outcome would become a public input. If I02 used G02-test targets, as a plain reading of "classes
from train/dev, evaluate on test" suggests, the release would publish the measured outcomes of arms that P03–P05
hide under G02. T-L04/T-L06 then fail at the release level, even though each episode is isolated (T-L08).

## Decision
1. Every signature I02 publishes is a **G02-train** arm. It is exported through `export_support` with
   `SupportPolicy("G02")`, which refuses dev/test arms before writing, and the export is re-audited on disk (a non-train
   handle is a hard stop).
2. G02-train genes are split by a salted gene hash into two halves:
   - a private **design** half. Together with the G02-dev arms it forms the selection pool, which is never published.
   - a published **evaluation** half.

   So class choice and evidence sufficiency come only from training and development data, and the evaluation targets
   are disjoint from the design genes.
3. **Cross-profile visibility.** Most evaluation arms are held out in another profile (G04/G07 context and study
   holdouts). This is recorded per episode and in a release-level manifest. Isolation per input packet (T-L08) and
   profile-checked support/retrieval keep these signatures out of every prediction input. No result claims that an
   I02 signature is unseen.
4. **Identity hiding.** The public step hard-stops (exit 3) if a hidden target's id or symbol appears in an
   identity-hidden episode, and readthrough loci containing the target are never displayed.
5. **Controls.** `corrupted` and `conflicting_metadata` carry no class gold and are reported as controls only.
   `members_masked` and the co-member-share stratum address the spec's class-prefix shortcut requirement.

## Consequences
- I02 measures interpretation of a training arm's signature. It does not measure prediction for an unseen target. That
  is the spec's intent: "Supply measured signatures explicitly; label the task `interpretation`."
- Class counts are skewed toward the cytosolic ribosome, so macro metrics with a gene-clustered bootstrap are primary.
- Changing the design (classes, thresholds, views) means a new `design_version` and a rebuild.
