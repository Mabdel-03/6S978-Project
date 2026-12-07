"""Loaded by Python at startup when this directory is on PYTHONPATH (serve_and_run.sbatch sets it for
the `harbor` CLI only). Installs two Harbor 0.27 Singularity fixes:
  * the sandbox reaper: the environment leaks the whole sandbox process tree after every trial -- see
    dnaharness/harbor_ext/sandbox_reaper.py;
  * the port-collision guard: two concurrent trials could be handed the same server port and the second
    would silently run inside the first one's container -- see dnaharness/harbor_ext/singularity_guard.py
    (opt out with DNAH_SINGULARITY_GUARD=0)."""
try:
    from dnaharness.harbor_ext import sandbox_reaper as _r
    _r.install()
except Exception as _e:  # never break interpreter startup
    import sys
    print(f"[dnah] sandbox reaper not installed: {_e}", file=sys.stderr)
try:
    from dnaharness.harbor_ext import singularity_guard as _g
    _g.install()
except Exception as _e:  # never break interpreter startup
    import sys
    print(f"[dnah] singularity guard not installed: {_e}", file=sys.stderr)
