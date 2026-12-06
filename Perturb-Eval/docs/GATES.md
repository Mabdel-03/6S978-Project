# Gate log (spec §22; plan "Phases and gates")

Status values: passed | failed | not_applicable(reason). "Not run" is never "passed".

| Gate | Date | Status | Evidence |
|---|---|---|---|
| G0 (WP0 contracts) | 2026-12-06 | passed | 79 unit/integration tests: unknown/nested-unknown fields rejected; chemical dose/compound explicit; CRISPRa/i/titration distinct; missing usage ≠ 0; NaN rejected; S01 two oracles agree on 40 random SCMs + smoke analytic answer (−2 → down); scorer oracle=1, nop=0 coverage, abstain/contradictory/duplicate/unknown-query/drift fixtures; verifier run as `python3 -I -B` refuses reward on hash mismatch / in_progress / tampered private episode; Harbor TaskConfig TOML round-trip (docker + singularity) loses no field; `import perturb_eval` loads no torch/transformers; registries list all 20 families with blocked reasons; unresolved sources/models visible. |
