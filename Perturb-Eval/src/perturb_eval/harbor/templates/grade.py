#!/usr/bin/env python3
"""Perturb-Eval verifier entrypoint. Run as: /usr/bin/python3 -I -B /tests/grade.py

Only the trusted runtime next to this file is placed on sys.path (never /app, cwd or artifacts).
"""
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE / "runtime"))

from perturb_eval.scoring.grader import main  # noqa: E402

if __name__ == "__main__":
    args = sys.argv[1:]
    if args:
        raise SystemExit(main(*args))
    raise SystemExit(main(str(_HERE), "/logs/artifacts", "/logs/verifier"))
