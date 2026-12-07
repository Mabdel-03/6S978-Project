"""Registered build decisions (spec 24.3): every deviation, unsupported item and judgment call, with rationale and
evidence, appended idempotently to $R/bm/regmech/decision_log.jsonl by `regmech decisions record`.

Decisions taken inside a pipeline stage (e.g. D-COUNT-BLANK in `source audit`) are recorded by that stage; this
module holds the ones fixed at planning time or after reading a stage's output.
"""
from __future__ import annotations

from typing import List

from .provenance import record_decision

DECISIONS: List[dict] = [
    dict(decision_id="D-AUTHOR-REPRO", requirement_id="REQ-MEAS-005", previous_value="author_reproduction run",
         new_value="author_reproduction not run in v1 (recorded unsupported)",
         rationale="DESeq2 rlog is unavailable in the environment and the author method borrows strength across "
                   "days; the benchmark estimator benchmark_log_ratio_v1 is the only scored normalization.",
         evidence="no R/DESeq2 on the cluster envs (checked 2026-12-05)"),
    dict(decision_id="D-TEMPORAL", requirement_id="REQ-SPLIT-004", previous_value="temporal holdout",
         new_value="temporal holdout not built in v1",
         rationale="Only 3 timepoints; B_transport covers conditional cross-day prediction as a secondary track.",
         evidence="spec 8.4 optional split"),
    dict(decision_id="D-TOOLS-ARM", requirement_id="REQ-HARBOR-010", previous_value="tools arm",
         new_value="tools arm deferred (P2)",
         rationale="Needs a new versioned SIF with the scanner and closed egress; the sandbox shares the host network.",
         evidence="Harbor 0.27 singularity env: network_mode public"),
    dict(decision_id="D-TRIPLES", requirement_id="REQ-DATA-006", previous_value="triple panel analyses",
         new_value="triples kept in the grouping graph only; no triple tasks in v1 (P2)",
         rationale="19 families x 8 states exceed the 4-handle native limit and are too few for inference.",
         evidence="source audit: 19 triple families"),
    dict(decision_id="D-CONTINUOUS-ONLY", requirement_id="REQ-TARGET-004", previous_value="class claims",
         new_value="continuous-only release: equivalence_margin_log2 = null; no unconditional class claims",
         rationale="No preregistered equivalence margin; classify_interval refuses to run without one.",
         evidence="targets.classify_interval"),
    dict(decision_id="D-EVO2-CACHE", requirement_id="REQ-NATIVE-003", previous_value="as-served blocked cache",
         new_value="primary native cache = official-path evo2_cache_te via served alias bioreason-1.7b-te; "
                   "blocked cache = secondary condition full_native@blocked",
         rationale="The blocked Evo2 path corrupts Evo2-1B embeddings on this cluster (VEP study).",
         evidence="memory: project-vep-benchmark (encoder bug)"),
    dict(decision_id="D-MOTIF-DBS", requirement_id="REQ-DATA-008", previous_value=None,
         new_value="JASPAR 2024 CORE vertebrates non-redundant (solver-facing scanner facts/features); HOCOMOCO "
                   "v11 core HUMAN mono (private verification of the source labels)",
         rationale="The authors' reclustered PWM set is not public; both databases are pinned by sha256.",
         evidence="configs/regmech/motifs.yaml"),
    dict(decision_id="D-MOTIF-NAMES", requirement_id="REQ-DATA-008", previous_value="match on HOCOMOCO id prefix",
         new_value="match source names on id prefix OR the official HOCOMOCO annotation gene symbol",
         rationale="HOCOMOCO v11 ids are UniProt entry names (P53_HUMAN = TP53); 8/38 names (ATF6, CBFB, HOXA1, "
                   "NR2F1, POU1F1, RELA, TFAP2A, TP53) match only via the pinned annotation table; a test asserts "
                   "every match is the same gene. Per-row match_rule recorded.",
         evidence="bm/regmech/motifs/source_motif_verification_summary.json"),
    dict(decision_id="D-MOTIF-VERIFY", requirement_id="REQ-DATA-008",
         previous_value="dna_design_context = source-verified motif identities",
         new_value="source motif labels presented as computational cluster labels only; the verification "
                   "sub-criterion is a shortfall (disrupted among hits 0.889 < 0.90; in-window hit rate 0.187), "
                   "so no condition claims verified motif identity and motif facts are JASPAR scanner output "
                   "labelled computed",
         rationale="HOCOMOCO recovers a minority of the authors' intended sites (2.5-3x enrichment over shifted "
                   "control windows); a shortfall limits only the motif-facts profile (plan A3).",
         evidence="source_motif_verification_summary.json: 504/567 disrupted, 567/3034 hit in window"),
    dict(decision_id="D-HOMOLOGY", requirement_id="REQ-SPLIT-002", previous_value="80/80 or 95/95",
         new_value="near-homology edge = identity >= 0.90 and coverage >= 0.90 (Biopython local, both orientations, "
                   "cross-checked with MMseqs2) OR shared non-low-complexity exact 40-mer; the 24 families with an "
                   "80/80 cross-split neighbour are flagged homology80_cross_split (sensitivity subset)",
         rationale="80/80 merges into a 28-family component; 90/90 keeps the largest component at 10 families "
                   "(0.65%) and MMseqs2 finds 0 cross-component pairs at 90/90.",
         evidence="grouping/kim2021_v1_9708bbe971/grouping_report.json", touches_labels_or_splits=True),
    dict(decision_id="D-ANSWER-PROTOCOL", requirement_id="REQ-SCORE-001", previous_value="JSON only",
         new_value="primary regmech.answer.v1 JSON for every model + separately named regmech.answer_min.v1 "
                   "(last line `Answer: <number>`, single primary primitive); never pooled",
         rationale="User decision 2026-12-05; keeps native models without JSON skill measurable.",
         evidence="user AskUserQuestion answer 2026-12-05"),
    dict(decision_id="D-WRONG-DNA", requirement_id="REQ-COND-006", previous_value=None,
         new_value="matched_wrong_dna_v1: donor = family of the same split and identical ordered label from a "
                   "different component, nearest on (spacing bin, GC tertile), tie broken by hmac; the donor's four "
                   "inserts AND their sequence-derived design windows replace the recipient's; measured values, "
                   "context and labels stay the recipient's",
         rationale="Keeps the prompt internally consistent so the only corrupted association is DNA <-> outcome.",
         evidence="episodes.match_wrong_dna"),
    dict(decision_id="D-DISPLAY-ROUNDING", requirement_id="REQ-TARGET-002", previous_value=None,
         new_value="displayed measured values rounded to 2 decimals; A gold uses displayed values; B gold epsilon "
                   "uses displayed visible singles and the unrounded measured y11",
         rationale="Exact-composition scoring must be reproducible from what the solver sees.",
         evidence="scoring.py docstring"),
    dict(decision_id="D-A-SOURCE", requirement_id="REQ-SPLIT-005", previous_value="all tracks from the release split",
         new_value="B tracks draw families from the release split (dev pilot / eval locked); A_observed, A_premise, "
                   "atomic and protocol_sanity draw from TRAIN families only",
         rationale="A tracks display all four measured states; drawing them from dev/eval families would publish a "
                   "held-out family's withheld y11 in another task of the same release. The A capability (exact "
                   "composition from displayed values) does not depend on family novelty.",
         evidence="episodes.py module docstring; harbor_export visibility audit (hidden never in visible)",
         touches_labels_or_splits=True),
    dict(decision_id="D-ANNOT-PROFILE", requirement_id="REQ-COND-003", previous_value="annotations_only via dna_design_context minus DNA",
         new_value="versioned profile extension design_annotations_only: constructs carry design state, role, length "
                   "and intended-disruption windows with motif cluster labels, but no sequence (no dna, no handle)",
         rationale="Spec 3.3 lists the annotations_only ablation but no profile id for it; a distinct id keeps the "
                   "allowlist renderer and the ablation contrast H1 unambiguous.",
         evidence="contracts.PROFILES; configs/regmech/conditions.yaml b_missing_annotations"),
    dict(decision_id="D-TRANSPORT-VIS", requirement_id="REQ-TARGET-006", previous_value=None,
         new_value="B_transport shows all four source-day states plus the three target-day singles; only target-day "
                   "y11 is hidden; delta_epsilon is secondary (displayed source epsilon, displayed target singles)",
         rationale="Conditional cross-day transport: the source-day epsilon is evidence, the target-day y11 is the "
                   "single scored primitive, same bounded loss as B_missing.",
         evidence="episodes.build_b_transport; visibility_manifest.jsonl"),
    dict(decision_id="D-G9-B4", requirement_id="REQ-STEP0-004", previous_value="B4 = GBT on y00/y10/y01/day/labels",
         new_value="B4 = GBT on everything annotations_only shows (visible values, day, motif cluster labels, "
                   "intended-disruption window coordinates, positions, spacing); the plan-literal set is kept as "
                   "B4a; best-without-DNA = min OOF over B0-B4a/B4; strong-with-DNA = B10 (nested stack, no "
                   "selection among DNA models)",
         rationale="ISV must compare against the information H1's comparator (annotations_only) actually has; "
                   "window coordinates are visible there, so they cannot count as sequence value.",
         evidence="baselines.py docstring; configs/regmech/gates.yaml G9"),
    dict(decision_id="D-G9-RIDGE", requirement_id="REQ-STEP0-004", previous_value="RidgeCV (efficient LOO)",
         new_value="ridge alpha chosen by component-grouped 5-fold CV on the bounded loss; DNA ridges fit the "
                   "residual of B3 (isotonic global epistasis); composed features with < 20 nonzero training rows "
                   "dropped; all predictions clipped to the training epsilon 0.5-99.5% range",
         rationale="Rows of one family share DNA features across 3 days, so LOO GCV leaked and under-regularized "
                   "(JASPAR ridge scored worse than the constant on dev before the fix).",
         evidence="step0 dev losses before/after (B7 0.478 -> 0.229)"),
    dict(decision_id="D-G9-NOISE", requirement_id="REQ-STEP0-003", previous_value="crossed barcode x replicate split-half",
         new_value="reliability(eps) = Spearman-Brown replicate split-half ({b1,b2} vs {b3,b4}) minus the shared "
                   "plasmid-DNA variance share; L_oracle from se_eps_uncond; barcode-bootstrap SE as sensitivity",
         rationale="Barcode-level halves need the raw barcode table per replicate (not cached by the measure "
                   "stage); replicate halves share the DNA term, which is subtracted explicitly.",
         evidence="baselines.noise_ceiling"),
    dict(decision_id="D-G9-B9-UNIQUE", requirement_id="REQ-STEP0-004", previous_value="B9 trained on one row per "
         "(family, state, construct)", new_value="B9 trains on one row per (construct, day); ridge SVD falls back "
         "gesdd -> gesvd -> Gram eigen route (count reported in g9.json svd_fallbacks)",
         rationale="A WT insert shared by several families of one region was repeated per family: over-weighted and "
                   "exactly rank-deficient, and numpy's gesdd failed to converge on it (step-0 job 31853341). The "
                   "shared constructs lie in one component, so de-duplication cannot cross folds.",
         evidence="logs/bm/cpu_regmech-g9_31853341.out; fallback routes agree with gesdd to 1e-12 on rank-deficient "
                  "test matrices"),
    dict(decision_id="D-C-NEUTRAL-SIM", requirement_id="REQ-CTRL-002", previous_value="neutral patterns: best "
         "HOCOMOCO match < 0.6 of max", new_value="neutral patterns matched in length, IUPAC degeneracy, palindromy "
         "and GC (+-1), at IUPAC distance >= 3 from every real pattern (both strands, every placement) and from each "
         "other; no motif-similarity veto in v1", rationale="No similarity function is wired into the generator "
         "(motif_similarity_fn=None); prior interference is measured instead by the real/neutral x named/anonymous "
         "x pro/counter strata, which are reported separately.", evidence="controlled_v1 manifest: "
         "neutral_similarity_checked=false, min_neutral_pattern_distance=3"),
    dict(decision_id="D-C-E2-SIBLING", requirement_id="REQ-CTRL-004", previous_value="E2 = same DNA with a context "
         "flip or a sibling graph", new_value="E2 = same DNA and context, sibling graph with one literal's polarity "
         "toggled (atom or context leaf); twins share the E2 sibling", rationale="A polarity toggle stays inside the "
         "set's NP-canonical class (the holdout unit), so E2 never leaks a held-out structure class, and it changes "
         "gold by construction.", evidence="controlled.py docstring; audit matched_set_invariant_violations = 0"),
    dict(decision_id="D-C-DECISIVE", requirement_id="REQ-CTRL-006", previous_value="composition-decisive classes",
         new_value="a set is composition-decisive when the LP-optimised twin distribution leaves every single atom "
         "<= 0.6 balanced accuracy for the base output; dev/eval target 0.5 at depths 2-4", rationale="Per-set "
         "decisiveness is what the single-atom shortcut reader can exploit; class-level labels would not bound it.",
         evidence="controlled_v1 audit composition_decisive_eval_fraction 0.537 (>= 0.30); by depth 1:0.27 2:0.68 "
                  "3:0.64 4:0.56"),
    dict(decision_id="D-C-LEAVES6", requirement_id="REQ-CTRL-003", previous_value="depth 1-4 at matched leaf counts",
         new_value="n_leaves = 6 at every depth (4-5 atoms + 1-2 context leaves)", rationale="With 5 leaves depth 4 "
         "admits only 2 NP classes (alternating and/or chains): too few for three disjoint class pools.",
         evidence="configs/regmech/controlled_v1.yaml"),
    dict(decision_id="D-C-MARKOV-TRAIN", requirement_id="REQ-CTRL-001", previous_value="draft_v1 corpus",
         new_value="controlled_v1: 3rd-order Markov backgrounds fit on the 919 TRAIN-split WT inserts of "
         "region_holdout_v1 (147,040 bases); draft_v1 superseded", rationale="Backgrounds must not carry dev/eval "
         "sequence statistics; no background is shared across splits.", evidence="controlled_v1 manifest markov "
         "train_sha256 a9d1842b...; audit backgrounds_disjoint_across_splits = 0"),
    dict(decision_id="D-C-DEFTEXT", requirement_id="REQ-CTRL-002", previous_value="spacing definitions name match "
         "starts s1, s2", new_value="spacing definitions name match starts p, q (some match ... starting at position "
         "p ...); C raw/native use synthetic-sequence representation lines (no assay orientation)",
         rationale="Construct ids are s1/s2, so s1/s2 as positions were ambiguous; semantics unchanged (exists x in "
                   "starts(pattern_1), y in starts(pattern_2) with lo <= y - x <= hi).",
         evidence="prompt review of rendered c_raw tasks (smoke_v2 build)"),
    dict(decision_id="D-C-PILOT-SIZE", requirement_id="REQ-RUN-002", previous_value="pilot C: 300 dev sets per "
         "condition", new_value="pilot C: 150 dev sets for c_symbolic/c_raw/c_native, 100 (nested) for the minimal "
         "variants, all 200 atoms; eval: all 600 sets, 200 for the minimal variants", rationale="The pilot calibrates "
         "budget, truncation, prompt clarity and set-level variance (n_req); 150 sets (about 75 from held-out "
         "classes) suffice and halve the C pilot cost. Subsets are one seeded shuffle of set ids, so conditions "
         "pair exactly.", evidence="configs/regmech/conditions.yaml n_sets; controlled_episodes.episodes_for_release"),
    dict(decision_id="D-CHATNT-UNSUPPORTED", requirement_id="REQ-MODEL-001", previous_value="ChatNT in the matrix "
         "for atomic and single-construct binary C (batch)", new_value="ChatNT declared unsupported in v1 "
         "(capability registry), before any outcome", rationale="The released ChatNT interface takes one sequence, "
         "<= 512 English tokens and answers by first-token Yes/No. The smallest DNA-bearing RegMech prompt "
         "(c_atoms_native: 1.8k-char instruction + 1.9k-char inputs, ~900 tokens) does not fit, and neither JSON nor "
         "the minimal protocol is reachable. A compressed ChatNT-only question would be a different instrument whose "
         "scores could not be compared with any other cell.", evidence="pilot_v1 instruction/inputs sizes; "
         "bm/models/chatnt.py (bio-mirage ChatNTTorch protocol)"),
    dict(decision_id="D-SERVE-READY", requirement_id="REQ-RUN-001", previous_value="serve_and_run waited 15 min for "
         "vLLM, then started trials whether or not the server was up", new_value="waits DNAH_VLLM_WAIT_SEC (default "
         "3600 s) for vLLM and DNAH_GATEWAY_WAIT_SEC (default 900 s) for the gateway, and aborts the allocation "
         "before any trial if either is not up", rationale="The first GPU smoke "
         "loaded weights over a congested NFS for > 15 min; trials would have all ended as server errors. Aborting "
         "keeps every trial's execution status meaningful.", evidence="smoke jobs 31929751-55 (cancelled before any "
         "trial); slurm/serve_and_run.sbatch"),
    dict(decision_id="D-SENS-IMPL", requirement_id="REQ-STATS-003", previous_value="analysis_plan.yaml lists four "
         "B sensitivity analyses without an implementation", new_value="bm/regmech/analysis.sensitivity: every "
         "variant re-scores the SUBMITTED y11 (no submitted primitive -> loss 1) after first reproducing the scorer's "
         "loss with the original gold; c/2 and 2c; the high-precision subset (measure.py definition); y11 from "
         "replicates b1-b3; gold redraw y11 ~ N(y11_measured, Sigma_y11) per family with the 3x3 cross-day block of "
         "the family covariance (1000 draws, a point estimate of each H1/H2 contrast per draw, 2.5/97.5% quantiles)",
         rationale="Implemented before any pilot or eval outcome was read. A redraw of y11 alone is exact for this "
         "loss because the displayed singles are fixed inputs; keeping the cross-day block preserves the within-family "
         "correlation that the family-level aggregation depends on.", evidence="analysis.py sensitivity(); "
         "tests/regmech/test_regmech_report.py (reproduction < 1e-12)"),
    dict(decision_id="D-BUDGET-16K", requirement_id="REQ-RUN-002", previous_value="the truncation rule names a 16k "
         "budget without a decoding policy for it", new_value="decoding policy regmech_sampled_16k (= regmech_sampled "
         "with max_tokens 16384) registered before the pilot outcome; bm/regmech/m2.py selects it per model when the "
         "pilot truncation exceeds 5% (32B) / 10% (small models); the batch runner takes the policy and budget from "
         "the model's plan cell, exactly as the Harbor path does", rationale="The branch of the rule must exist before "
         "the pilot is read, and both execution paths must apply the same budget.", evidence="configs/models.yaml; "
         "batch.cell_for; tests/regmech/test_regmech_batch.py"),
    dict(decision_id="D-PILOT-PREEMPTABLE", requirement_id="REQ-RUN-001", previous_value="pilot allocations on A100 "
         "partitions pi_manoli / ou_bcs_normal / pi_tpoggio only", new_value="1.7B/4B Harbor and batch allocations "
         "may also start on mit_preemptable (A100, PreemptMode=REQUEUE); qwen3-32b stays on 80 GB A100 partitions",
         rationale="The A100 partitions were saturated. A preempted allocation is requeued and resumes its Harbor job "
         "(only unfinished trials re-run; an interrupted trial never produced a scored answer) or its batch "
         "answers.jsonl, so preemption costs GPU time, not validity. TP2 32B does not fit 40 GB A100s.",
         evidence="slurm/serve_and_run.sbatch resume branch; batch.py resume; pilot run regmech_pilot-f1d0fef0"),
    dict(decision_id="D-EVAL-STAGES", requirement_id="REQ-RUN-003", previous_value="plan E3 stages S0-S5 without "
         "per-stage attempts in a plan file", new_value="three eval plans derived from the M2 freeze list "
         "(m2.py plans): eval_core = the six B_missing P0 conditions x 3 attempts; eval_bsec = B secondary "
         "(oracle facts, minimal protocol, permuted, panel, transport) x the derived secondary attempts; eval_exact = "
         "sanity, atomic, A and C (exact-scored) x 1 attempt; per-model policy/budget from the freeze list",
         rationale="Attempts reduce run-to-run noise where the loss is continuous and the contrasts are paired; "
         "exact-scored tracks aggregate over episodes and matched sets.", evidence="m2.eval_plans"),
    dict(decision_id="D-PILOT-HARDWARE", requirement_id="REQ-RUN-001", previous_value="pilot allocations on A100 "
         "only (D-PILOT-PREEMPTABLE)", new_value="2026-12-06, with the user's permission to use every partition they "
         "can reach: queued pilot chunks re-targeted in place (scontrol update) to one full GPU type each -- qwen3-1.7b "
         "chunks and qwen3-4b a1 to L40S (mit_normal_gpu / mit_preemptable); the te/vep tail chunks, both "
         "bioposttrain batch attempts and qwen3-32b c4/c5 to A100 (pi_manoli / pi_tpoggio / ou_bcs_normal / "
         "ou_bcs_low / mit_preemptable); 1-GPU serve jobs at 16 CPU / 128 GB; never B200 / RTX PRO 6000 (vLLM JIT "
         "needs nvcc), never a bare gpu:1; the user's single ou_bcs_high slot left free",
         rationale="GPU type is not part of the declared serving configuration: model, revision, dtype (bf16), "
         "tensor parallelism, max_model_len and decoding are identical, and every trial's gateway echo still checks "
         "seed, decoding and slots. Answers are sampled, so the bf16 kernel differences between GPU generations are "
         "below the run-to-run variance the attempts already measure; the pilot freezes budget/attempts, not "
         "hardware-specific numbers. The GPU name is logged per allocation.",
         evidence="slurm job records (sacct) for regmech_pilot-f1d0fef0; serve_and_run.sbatch has no "
                  "GPU-type branch besides the MIG refusal"),
]


def record_all() -> List[dict]:
    return [record_decision(**d) for d in DECISIONS]
