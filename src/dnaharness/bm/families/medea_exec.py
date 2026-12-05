"""Tiny helper for chained sbatch command files: `python -m dnaharness.bm.families.medea_exec <python> <args...>`
re-executes the given interpreter (another env) with the remaining args, keeping the environment."""
import os
import sys

if __name__ == "__main__":
    os.execv(sys.argv[1], sys.argv[1:])
