# DR-031 — GX-b: extended sources D08/D09/D11 through the core pipeline; D09 knockdown-strength rule KD-1

Status: accepted (2026-12-07). Sections 4 (KD-1), 5 (fold rules) and 6 (P06 pairs) were frozen and committed to this
file **before** any D09/D11 outcome, strength or label was computed. Drafted as DR-028; renumbered DR-031 because DR-028 was taken concurrently by the P04 scorer record (DR-028-p04-gold-selected-scoring). · Gate: GX-b · Code `data/importers/geo10x_v3.py`,
`data/importers/tahoe.py`, `data/gx_extend.py`, `data/titration.py`, `data/pubchem.py`, `gx_cli.py` · Config
`configs/field_maps_gx.yaml`, `configs/gx.yaml` · Outputs `$PE/canonical/{D08,D09,D11}`, `$PE/derived/outcomes/{D08,D09,D11}`,
`$PE/derived/gx/` · Builds on DR-008 (controls), DR-014 (plate-matched vehicle), DR-015 (family designs), DR-017
(determinism), DR-022 (acquisition and lineage plan).

## Context

GX-a acquired D08 (Replogle 2020), D09 (Jost 2020) and the frozen Tahoe-100M subset R-D11-1 (DR-022). GX-b runs them
through the same pipeline as D02–D06: importer, canonical CSR store with an integrality proof and a library-size
cross-check, construct tables, lineage, matched-control outcomes, labels under the frozen core label policy
(`configs/labels.yaml`), and a class-sufficiency report. The core artifacts for D01–D07 (stores, outcomes, labels,
splits, tasks, releases) must stay byte-identical, and the core label policy must not change.

## Decisions

### 1. Placement: an extension field map and an extension output root

The core commands (`labels summarize`, `splits build`, `labels responsiveness`, `tasks build`, `data exposure`, G2)
iterate every source in `configs/field_maps.yaml` and glob the family directories under `derived/labels/<v>/` and
`derived/panels/<v>/`. If D08/D09/D11 were added there, the next core run would change existing artifacts. For
example, `labels summarize --freeze` would see contexts without labels, the parity gate would fail, and a splits
rebuild could move existing assignments. So:

- The extended sources are declared in **`configs/field_maps_gx.yaml`**. The core loader reads it only when asked
  (`build.load_field_maps(name)`, `file_specs(field_maps=...)`).
- Per-source artifacts use the usual per-source locations: `canonical/<sid>/`, `canonical/<sid>/_tables/` and
  `derived/outcomes/<sid>/`. Core commands never iterate these source ids.
- Everything that core commands glob or rebuild goes under **`$PE/derived/gx/`**: lineage, exposure, splits,
  responsiveness, family labels and panels, the strength table, sufficiency and the receipt.

### 2. Importers and measurement scale

- **D08/D09** (`geo10x_v3`): cellranger-3 MatrixMarket files.
  - The `coordinate integer` header, the declared dimensions and nnz, index ranges, non-negativity and the
    absence of duplicated coordinates are checked on the full file. Any failure stops the import.
  - CRISPR guide-capture rows are removed from the matrix. Their per-cell UMI totals are recorded
    (`guide_capture_umi`) and never enter the library size.
  - Library size = Gene Expression row sum (`total_counts`).
  - Cell filters (from the publisher's calls): `has_identity`, `good_coverage`, `number_of_cells == 1`.
- **D11** (`tahoe`): streamed shard by shard; never loaded whole.
  - Each shard is re-hashed against its receipt, and the receipt must equal the lock.
  - Every row must start with the CLS marker. Counts must be non-negative integers; a fractional or negative value
    stops the import. Explicitly stored zeros (11 in the whole subset) are dropped and counted per shard
    (`explicit_zeros_dropped`), exactly as the core CSR store drops them (INCIDENT-2026-12-07-gxb-d11, closed).
    Tokens must be known and unique within a row.
  - Rows are joined to `obs_metadata` (`pass_filter == full`; plate, sample, drug and cell line must agree) and to
    `sample_metadata` (one compound per well, dose in µM).
  - **One canonical store per cell line** (50 stores, files `tahoe100m_R-D11-1_<CVCL>`), so that each store and each
    outcome job stays within node memory.
  - Library size = publisher `tscp_count`, which equals the stored row sum for every cell (checked per part and per
    store).
  - Dose: `dose_nM` = µM × 1000 (50, 500, 5,000 nM). Vehicle: `DMSO_TF`. Drug names are whitespace-stripped.

### 3. Contexts, controls, interventions

- **D08 exp1-5**: gem groups 1–5 are five 10x platforms (3' v2, 3' v3 × 2, 5' × 2). Each platform is one context
  with its own non-targeting controls (`sgNegCtrl*`). `sgQARS` is ambiguous in HGNC and stays unresolved and
  excluded; it is not pinned to a guess.
- **D08 exp6/exp7/exp8, D09**: gem groups are 10x lanes of one pooled culture (identical design per lane). The
  context is the sample. Controls are the sample's non-targeting cells pooled across lanes, as for D02 gem groups
  (DR-008). This is the "same sample / gem group" control.
- **D08 exp6**: the intervention is the order-free gene pair `crispri:A+B`. Arms with a second sgRNA of the same
  gene are the same gene-level arm.
- **D08 exp7 (CRISPRi) and exp8 (CRISPRa)**: single-guide vectors (gene + non-targeting partner) and same-gene
  dual-guide vectors are distinct constructs of one intervention. The primary construct is the one with the most
  cells (C4).
- **D09**: each sgRNA (parent `_00` and mismatched variants) is its own condition. The intervention key carries
  the guide as `strength` (`crispri:HGNC:x#<gene>_<strand>_<pos>-<lib>_<variant>`, with '+' written 'p'). The
  numeric strength itself is defined by KD-1 (section 4).
- **D11**: the context is the cell line. The matched control is the `DMSO_TF` wells on the arm's own plate
  (plate-matched, DR-014). In R-D11-1, 545 of the 549 compound × dose arms sit on a single plate (3 sit on two
  plates and 1 on six). The three doses of a compound sit on different plates: plate 1/7 carries 50 nM only, plate
  2/8 carries 500 nM, and plate 3/9 carries 5,000 nM; plates 2/3/8/9 also carry some 50 nM arms. **Dose is therefore
  confounded with plate.**
  This is recorded on every D11 P09 row (`dose_plate_confounded: true`). Each dose's own plate vehicle removes the
  plate main effect, but not a plate × compound interaction.
- **Key classification (DR-038).** GX code classifies intervention keys only through `data/interventions.key_modality`
  and `is_combination`. No Tahoe drug name contains "+": 0 of the 380 names in `sample_metadata` (379 drugs plus
  `DMSO_TF`), so 0 D11 conditions are affected. `gx splits` refuses to run if any new unit's modality disagrees
  with the helpers.

### 4. D09 knockdown-strength rule KD-1 (frozen before use)

KD-1 uses the measured expression of the **target gene only**, in perturbed vs non-targeting control cells of the
same context. No other gene's outcome is read.

1. **Target feature.** The target's HGNC sum-group column in the store's mapped universe (features table). If the
   target is not in the universe, its series is `unresolved_target_feature`.
2. **Per-cell expression.** tp10k_c = 10⁴ × count_c(target) / library_c. The library is the same `library_size`
   column the outcomes use.
3. **Means.** m_g = mean of tp10k over the cells of guide arm g. m_0 = mean of tp10k over the context's
   non-targeting control cells (the outcomes' control pool).
4. **Control gate.** The target must be detected (count > 0) in ≥ 10% of control cells, and m_0 > 0. Otherwise the
   series is `target_below_detection` and is not built. This is the same detection threshold as the label policy.
5. **Strength.** kd_g = 1 − m_g / m_0, the knockdown fraction. It is not clipped: a negative value means no
   knockdown and is reported as such.
6. **Levels.** The QC-passing guide arms of one target (≥ 50 cells, ≥ 100 matched control cells) are its strength
   levels. They are ranked by kd ascending (weakest knockdown first; ties by guide id). A series needs ≥ 4 levels.
   Guides with < 50 cells are reported and never pooled into neighbours.
7. **Panel exclusion.** The target gene and its readthrough constituents are excluded from every P09t panel and
   label. The strength is a design covariate here, never a label.
8. **Determinism.** Computed once into `$PE/derived/gx/D09_strength.parquet` (sha256 in the GX-b receipt). The
   growth `relative_activity` is carried as a secondary covariate only and never used as a strength or label.

### 5. Split extension (additive) and fold rules (frozen before use)

Existing assignments for D01–D07 are never recomputed or moved. Each profile is extended by
`data/gx_extend.extend_profile`:

- **Groups.** The groups of the new units are computed with the profile's own grouping over the union graph: the
  core material graph plus the GX edges (section 7), harden_soft, and target identity / families where the profile
  uses them.
- **Group already holds core nodes.** The new unit **inherits** the group's single existing partition. If the
  group's core nodes span more than one partition, the new unit bridges groups that are already separated. It gets
  `excluded_bridges_partitions` and is never placed. Core nodes are never re-keyed.
- **Group holds only new units.** The group gets `partition_for(salted_u(salt, key))` with the profile's own salt,
  fractions and key rule (the smallest target for target-grouped profiles, otherwise the smallest node).
- **Leave-group-out profiles** (G04, G09a, G09c) mark held-out axis values as test and extend the train/dev
  sub-split by the same rule. G05 is recomputed for new nodes from the extended G02 and G04.
- **Profile membership.** G06 gains D08 exp6 (its declared `sources` are extended to `[D04, D08]` in
  `configs/gx.yaml` only). G07 stays restricted to D02/D03 and new units get no G07 assignment.
- A test (`tests/unit/test_gxb_splits_extend.py`) proves that every existing assignment is unchanged.
- **Dose folds.** **D11 G08i** test = 500 nM (interior level), **G08e** test = 5,000 nM (top level); the other
  doses are train and there is no dev, as for D06. **D09 G08ti** (titration interpolation) test = KD-1 ranks
  2 … n−1, **G08te** (extrapolation) test = rank n (strongest knockdown); the rest are train. These are new
  profile ids under `derived/gx/splits/`.

### 6. Family scope and P06 pairs (frozen before use)

- **P03/P04**: every QC-passing primary arm of every D08 sample and every D09 guide. Labels come from the core
  `build_context_labels` under the frozen policy. *Amended before any label was computed:* D11 P03/P04 are not
  built at GX-b. The gate's D11 families are P06 and P09, and 50 cell lines × 549 arms would be about 12× the D06
  label build. The D11 stores, outcomes and responsiveness support a later build unchanged.
- **P07/P08**: D08 exp6 only, on G06 held-out doubles with both singles measured (the 36 complete pairs). Built with
  the core `build_interaction_labels`.
- **M02**: D08 exp6 arms are ready. The M02 task build is outside GX-b.
- **P06 (D11)**: matched compound × dose contrasts between cell lines. The pairs are fixed now, from design metadata
  only: **A549 (CVCL_0023) vs each of the other 49 cell lines**. A549 is the line shared with D06 (DR-022).
  Role `chemical`, match `compound_dose`, primary margin ε_C = 0.15 (core).
- **P09 (D11)**: dose order (50, 500, 5,000 nM). Three levels, so `dose_shape` runs over 3 labels. Complete series
  only. Rows are flagged `dose_plate_confounded`.
- **P09t (D09)**: KD-1 levels in rank order; `dose_shape` over n levels. Complete series only.
- **P10**: stays `conditional`. No ChEMBL audit has been run, so no P10 pairs are built.

### 7. Lineage extension

The core graphs are copied and extended into `derived/gx/lineage/{material,targets}.json`. Core node ids and edges are
kept verbatim.

- **Hard `shared_guide_reagent`.** A D08 exp7 condition whose guide (sgID with the `_posA/_posB` suffix removed) is
  in a D02 **K562** arm's guide set is linked to that arm. A D09 parent `_00` guide is linked the same way. Same
  reagent, same cell line, same lab. Material components therefore never span cell lines (T-L01 is re-checked).
- **Soft links.** `shared_target_same_modality`: D08 exp8 CRISPRa ↔ D04 CRISPRa conditions of the same HGNC target
  (K562). `same_compound_other_screen`: D11 ↔ D06 conditions of the same compound (PubChem parent CID) in the same
  cell line. Soft links are not hardened; `harden_soft` stays `near_replicate_screen`.
- **Target identity (hard, in the target graph).** `same_pubchem_parent`: compound targets whose PubChem parent CIDs
  are equal, i.e. salt forms and aliases, within D11 and between D11 and D06. CIDs:
  - D11 uses the shard `pubchem_cid`.
  - D06 names are resolved by PubChem PUG REST name → CID. Parent CIDs come from
    `cids_type=parent`.
  - The responses are pinned under `$PE/raw/REF_PUBCHEM/` with a receipt.
  - A name that does not resolve is linked only by exact normalized-name equality.

### 8. Label policy

Labels are computed only after `configs/labels.yaml` exists. The run asserts
`LabelPolicy(bootstrap_draws=…).sha256() == labels.yaml.policy_sha256` and uses that policy unchanged. Outcomes use
the core default policy (identical seed, draws and keys).

Responsiveness for the new contexts follows the core rule (`labels.responsiveness_by_profile`):
- A new context with train arms in a profile uses its own train fraction.
- A new context without train arms pools over every context, core and new, that has train arms in that profile.
- Core contexts enter through their frozen core responsiveness files, read and never written. The hit counts are
  restored exactly (`rint(frac × n_train)`).
- The pooling is `gx_extend.pooled_responsiveness`. `tests/unit/test_gxb_responsiveness.py` checks it against
  the core function.

### 9. Development-exposure labels of the new units

The T-L10 inventory (`locks/exposure/inventory.v1.json`) is keyed by core source id, so it can never match a
D08/D09/D11 condition. The core rule (`data/exposure.condition_status`) would report such a condition as
`audited_no_known_overlap`, but nobody audited these sources. GX units are therefore labelled as follows:
- `development_exposed:<level>` when the inventory matches.
- `development_exposed_via_D02_target:<level>` for a D08/D09 CRISPRi unit whose target has a D02 target-level
  entry in the same cell line (same lab, line and system).
- `not_in_exposure_inventory` otherwise.

The label is used for coverage reporting only; assignments do not depend on it. Pretraining exposure (for example
CellGemma on Tahoe) is a separate axis, recorded on the cards.

## Consequences

- No core artifact changes. The hash guard (`$PE/scratch/gxb/hash_guard.py`) is run before and after.
- The extended families live beside the core ones and are not yet in `tasks build`. Wiring them into tasks or
  releases is a separate decision.
- D11 P09 and P06 carry the plate/dose confound and the study shift. D09 P09t depends on KD-1, and any change to
  KD-1 is a new label version.
