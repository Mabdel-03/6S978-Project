"""RegMech test fixtures: a synthetic BuildData (families with designed scrambles + family_day measurements) so the
episode builders, writer and verifier run without the real source; and `real_root` for the source-truth tests
(skipped when the pinned data are absent)."""
import random
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[2]
REAL_ROOT = Path(re.search(r"^root:\s*(\S+)", (REPO / "configs" / "paths.yaml").read_text(), re.M).group(1))
BUILD_ID = "kim2021_v1_9708bbe971"


def _scramble(seq, s, e, rg):
    w = list(seq[s:e])
    for _ in range(20):
        rg.shuffle(w)
        if "".join(w) != seq[s:e]:
            break
    return seq[:s] + "".join(w) + seq[e:]


def synthetic_build(n_per_split=(8, 6, 6), seed=7):
    from dnaharness.bm.regmech.episodes import BuildData
    rg = random.Random(seed)
    fam_rows, fd_rows = [], []
    labels = [("KLF12", "CEBPA"), ("TP53", "GRHL2"), ("TFAP2A", "MAFB")]
    k = 0
    for split, n in zip(("train", "dev", "eval"), n_per_split):
        for i in range(n):
            k += 1
            ma, mb = labels[k % len(labels)]
            ref = "".join(rg.choice("ACGT") for _ in range(160))
            pa, pb = rg.randrange(10, 60), rg.randrange(90, 150)
            wa, wb = (pa - 5, pa + 5), (pb - 5, pb + 5)
            s10 = _scramble(ref, *wa, rg)
            s01 = _scramble(ref, *wb, rg)
            s11 = _scramble(_scramble(ref, *wa, rg), *wb, rg)
            fid = f"f_{k:012x}"
            fam_rows.append({"family_id": fid, "motif_a": ma, "motif_b": mb, "label_ordered": f"{ma},{mb}",
                             "pair_key": "|".join(sorted((ma, mb))), "insert_00": ref, "insert_10": s10,
                             "insert_01": s01, "insert_11": s11, "construct_00": f"c_{k:04d}00",
                             "construct_10": f"c_{k:04d}10", "construct_01": f"c_{k:04d}01",
                             "construct_11": f"c_{k:04d}11", "pos_a": pa, "pos_b": pb, "win_a_start": wa[0],
                             "win_a_end": wa[1], "win_b_start": wb[0], "win_b_end": wb[1], "spacing": pb - pa,
                             "gc_fraction": sum(c in "GC" for c in ref) / 160})
            comp = f"g_{split}{i // 2:03d}"           # pairs of families share a component
            for d in (0, 3, 6):
                y = {s: rg.gauss(-0.5, 0.8) for s in ("00", "10", "01", "11")}
                eps = y["11"] - y["10"] - y["01"] + y["00"]
                fd_rows.append({"family_id": fid, "day": d, **{f"y{s}": v for s, v in y.items()}, "epsilon": eps,
                                "additive_y11": y["10"] + y["01"] - y["00"], "split": split, "component_id": comp,
                                "label_ordered": f"{ma},{mb}", "pair_key": "|".join(sorted((ma, mb))),
                                "eligible_main": True, "q8_excluded": False, "high_precision": True,
                                "homology80_cross_split": False, "se_eps_mod": 0.3, "eps_lo95_mod": eps - 0.6,
                                "eps_hi95_mod": eps + 0.6})
    fam = pd.DataFrame(fam_rows).set_index("family_id", drop=False)
    fd = pd.DataFrame(fd_rows)
    q = {"p05": -1.5, "p25": -1.0, "p50": -0.6, "p75": -0.1, "p95": 0.9}
    card = {f"day{d}": {"activity_quantiles": q, "four_construct_contrast_quantiles": q, "median_se_activity": 0.15}
            for d in (0, 3, 6)}
    hits = pd.DataFrame([{"seq_id": fam_rows[0]["construct_00"], "motif_id": "MA0001.1", "name": "TEST1",
                          "start": 20, "end": 28, "strand": "+", "score": 9.5, "threshold": 8.0}])
    return BuildData(families=fam, fd=fd, scale_card=card, c=2.05, hits=hits, gc_tertiles=(0.45, 0.55))


@pytest.fixture(scope="session")
def synth():
    return synthetic_build()


@pytest.fixture(scope="session")
def conditions():
    from dnaharness.bm.regmech.episodes import load_conditions
    return load_conditions()


@pytest.fixture(scope="session")
def real_root():
    p = REAL_ROOT / "bm" / "regmech"
    if not (p / "curated" / BUILD_ID / "families.parquet").exists():
        pytest.skip("real RegMech source build absent")
    return p
