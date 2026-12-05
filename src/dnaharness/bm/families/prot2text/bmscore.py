"""Run BioMirage's own Prot2Text-V2 scorers (score_A.py, score_B.py, analyze.py; unmodified) on any device.

The driver scripts hard-code Scorers(device="cuda"); this wrapper only swaps the device (so the BERTScore pass
can run on a CPU node), then calls each script's main() exactly as its command line would.

    python -m dnaharness.bm.families.prot2text.bmscore [--device cpu] [--skip-analyze]
"""
from __future__ import annotations

import argparse
import os
import sys

from dnaharness.bm.families.prot2text import BIOMIRAGE


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--skip-analyze", action="store_true")
    a = ap.parse_args(argv)
    sys.path.insert(0, os.environ["BM_DRIVER"])
    import scoring  # noqa: E402
    import score_A  # noqa: E402
    import score_B  # noqa: E402
    orig = scoring.Scorers

    def dev_scorers(device="cuda", **kw):
        return orig(device=a.device, **kw)
    score_A.Scorers = dev_scorers
    score_B.Scorers = dev_scorers
    sys.argv = ["score_A.py", "--gen-dir", str(BIOMIRAGE / "runs" / "genA")]
    score_A.main()
    if (BIOMIRAGE / "runs" / "genB" / "generations_shard00of01.jsonl").exists():
        sys.argv = ["score_B.py", "--gen-dir", str(BIOMIRAGE / "runs" / "genB")]
        score_B.main()
    if not a.skip_analyze:
        import analyze  # noqa: E402
        sys.argv = ["analyze.py"]
        try:
            analyze.main()
        except Exception as e:  # noqa: BLE001  (needs all 3 shuffle seeds)
            print(f"analyze.py not run to completion: {type(e).__name__}: {e}", flush=True)


if __name__ == "__main__":
    main()
