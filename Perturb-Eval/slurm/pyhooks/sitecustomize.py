"""Loaded at interpreter startup when Perturb-Eval/slurm/pyhooks is on PYTHONPATH (set by the PE sbatch
scripts for the `harbor` CLI only). Installs the Harbor 0.27 Singularity fixes ported from 6S978
slurm/pyhooks/sitecustomize.py (blob da25e091): the sandbox reaper and the port-collision guard."""
try:
    from perturb_eval.harbor.hpc import reaper as _r
    _r.install()
except Exception as _e:  # never break interpreter startup
    import sys
    print(f"[pe] sandbox reaper not installed: {_e}", file=sys.stderr)
try:
    from perturb_eval.harbor.hpc import guard as _g
    _g.install()
except Exception as _e:  # never break interpreter startup
    import sys
    print(f"[pe] singularity guard not installed: {_e}", file=sys.stderr)
