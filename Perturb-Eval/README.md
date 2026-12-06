# Perturb-Eval v0.1.0

A Harbor-0.27 benchmark of language-based biological models for single-cell perturbation outcome prediction,
use of biological inputs, and mechanism competence (spec: `Perturb-Eval_spec.md`).

* Package: `perturb_eval` (`src/`), CLI `perturb-eval`. Core installs/imports no torch/transformers.
* Runtime root (data, envs, releases, runs): `PERTURB_EVAL_ROOT` (default via `configs/root.yaml`:
  `/orcd/compute/bcs/001/mabdel03/perturb-eval`). Nothing large or private is committed.
* Orchestration env: `$PERTURB_EVAL_ROOT/envs/pe-orch` (Python 3.12, `harbor==0.27.0`).

```bash
PE=/orcd/compute/bcs/001/mabdel03/perturb-eval
$PE/envs/pe-orch/bin/perturb-eval doctor
$PE/envs/pe-orch/bin/perturb-eval schemas export
$PE/envs/pe-orch/bin/python -m pytest Perturb-Eval/tests -q
```

Gate status and decisions: `docs/GATES.md`, `docs/decisions/`.
