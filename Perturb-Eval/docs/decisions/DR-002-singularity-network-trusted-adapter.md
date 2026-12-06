# DR-002 — Singularity tasks declare `network_mode = "public"` with a trusted host-side adapter

Date: 2026-12-06 · Status: accepted · Gate evidence: G1 receipt `runs/g1-20261206T224614Z`

## Context
Spec §16 prescribes `network_mode = "no-network"` and a non-root `agent.user`. On ORCD, Harbor 0.27's
Singularity backend raises `ValueError` for `no-network`, runs sandboxes with `--fakeroot` (uid 0 inside),
and shares the host network namespace. There is no Docker or Podman on ORCD.

## Decision
* HPC task trees declare `network_mode = "public"` and record the real posture in metadata:
  `backend_profile = "orcd_singularity"`, `network_enforcement = "host_shared_trusted_adapter"`.
* No model code ever executes inside the sandbox. The trusted `PerturbEvalAgent` runs host-side, calls a
  127.0.0.1 front-end with a bearer token read from a mode-600 file that is not visible inside sandboxes, and
  uploads only validated artifacts. The sandbox is a file-exchange boundary, not a model jail.
* `harbor lint` findings on HPC trees: `root-agent` (fakeroot by backend design; nothing untrusted runs as
  that uid) and `unpinned-image` (the image is a local SIF path pinned by `metadata.sif_sha256`, verified
  against `sif/perturb-eval-cpu.lock.json` before every run) are accepted.
* Docker export trees keep spec §16 exactly (`no-network`, `user = "agent"`, digest-pinned base) and lint
  clean; their runtime is unvalidated on ORCD (DR-010).

## Evidence (G1 probe)
Agent and verifier sandboxes: host paths ($PE, /orcd, /home/<user>, /nfs, repo) invisible; no /solution;
private names absent; agent-written /tmp and /app canaries invisible to the separate verifier. Raw TCP egress
succeeds (host network); HTTP to example.com failed. Reported as-is, never claimed as network isolation.

## Consequence
Results produced on ORCD must not be described as network-isolated. Any future in-sandbox model execution
would require a different backend and a new decision record.
