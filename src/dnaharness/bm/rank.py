"""Collect the ranking-table rows of every family (results/bm/<family>/summary.md, the table under the
'Ranking-table row' heading or any markdown row whose first cell names the family) into one table.

    python -m dnaharness.bm.rank            # prints the merged table
"""
from __future__ import annotations

import re
from pathlib import Path

from dnaharness.config import REPO_ROOT

HEADER = ("| Family | Metric | model wt | model shuf | text | bio probe | joint | resid | gap | Verdict |\n"
          "|---|---|---|---|---|---|---|---|---|---|")


def rows():
    out = []
    for p in sorted((REPO_ROOT / "results" / "bm").glob("*/summary.md")):
        txt = p.read_text()
        m = re.search(r"#+\s*Ranking[- ]table row[s]?\s*\n(.*?)(?:\n#|\Z)", txt, re.S | re.I)
        block = m.group(1) if m else txt
        for line in block.splitlines():
            line = line.strip()
            if not line.startswith("|") or line.startswith("|---") or line.lower().startswith("| family"):
                continue
            out.append((p.parent.name, line))
    return out


def main():
    print(HEADER)
    for _, line in rows():
        print(line)


if __name__ == "__main__":
    main()
