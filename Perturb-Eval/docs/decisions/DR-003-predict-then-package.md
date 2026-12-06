# DR-003 — Predict-then-package with ledger replay and a live audit

Date: 2026-12-06 · Status: accepted · Gate evidence: G1 (replay hit, live-audit byte equality, zero-event regrade)

GPU jobs send every planned request through the same front-end and append each typed response to an
append-only, hash-sealed ledger keyed by
`request_id = H(run_id, system_config_sha256, model_manifest_sha256, episode_public_sha256, view, draw)`.
CPU Harbor jobs then package trials with the agent in `replay` mode (`served_from = ledger_replay`). A
deterministic, outcome-blind selection (`int(request_id[:8], 16) < fraction · 2^32`, default 2%) bypasses the
ledger and regenerates live; the front-end records byte equality for deterministic configs (distributional
comparison for sampled ones). A deterministic mismatch is a hard stop (served config ≠ declared).
Smoke and pilot stages run fully live. A ledger miss in replay is an infrastructure error, never a zero.
