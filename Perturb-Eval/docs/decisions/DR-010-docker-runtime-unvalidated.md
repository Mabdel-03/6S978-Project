# DR-010 — Docker task-tree runtime is unvalidated on ORCD

Date: 2026-12-06 · Status: accepted

ORCD provides neither Docker nor Podman. Docker export trees (spec §16.2 layout, `no-network`, non-root
`agent`, separate verifier image with pinned pydantic/numpy, digest-pinned `python:3.12-slim`) are validated
statically only: Harbor `TaskConfig` TOML round trip without field loss and `harbor lint --select ALL` with no
findings. Every release manifest and report labels the Docker runtime `unvalidated (no Docker on ORCD)`.
