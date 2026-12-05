"""Build bm-abun: functional surfaces, dual-phenotype variants, matched pairs, splits.

  python -m dnaharness.bm.families.abun.build_data sites     # surfaces from UniProt + complexes
  python -m dnaharness.bm.families.abun.build_data variants  # join abundance x function
  python -m dnaharness.bm.families.abun.build_data pairs     # matched-pair items per split
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import re
import sys

import numpy as np
import pandas as pd

from . import common as G

AA3 = {"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E",
       "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F",
       "PRO": "P", "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V", "MSE": "M"}
SUB = re.compile(r"^([A-Z])(\d+)([A-Z])$")


# ---- structures ----------------------------------------------------------------------------------
def _cif_atoms(path):
    """Minimal mmCIF _atom_site reader. Returns a list of per-atom dicts."""
    hdr, rows, inloop = [], [], False
    with open(path) as fh:
        for ln in fh:
            if ln.startswith("_atom_site."):
                hdr.append(ln.strip().split(".")[1])
                inloop = True
                continue
            if inloop:
                if ln.startswith(("#", "loop_", "_")):
                    break
                p = ln.split()
                if len(p) >= len(hdr):
                    rows.append(dict(zip(hdr, p)))
    return rows


def _xyz(r):
    return (float(r["Cartn_x"]), float(r["Cartn_y"]), float(r["Cartn_z"]))


def _best_offset(rows, chain, seq):
    """The integer offset o with UniProt[auth_seq_id + o] == the modelled residue. A complex may use
    a different construct numbering or a homologous allele, so this is measured, never assumed."""
    obs = {}
    for r in rows:
        if r["auth_asym_id"] == chain and r["group_PDB"] == "ATOM":
            try:
                i = int(r["auth_seq_id"])
            except ValueError:
                continue
            a = AA3.get(r["label_comp_id"])
            if a:
                obs[i] = a
    best = (0, -1.0, 0)
    for o in range(-40, 41):
        ok = tot = 0
        for i, a in obs.items():
            j = i + o
            if 1 <= j <= len(seq):
                tot += 1
                ok += seq[j - 1] == a
        if tot >= 50 and ok / tot > best[1]:
            best = (o, ok / tot, tot)
    return best


def _uniprot_sites():
    """ACT_SITE and BINDING only. SITE is deliberately excluded: it is a catch-all that holds
    protease cleavage positions and toxin contacts, which are not the measured function."""
    d = json.load(open(G.UNIPROT / "uniprot_dual.json"))
    out, seqs = {}, {}
    for e in d["results"]:
        if e.get("entryType") == "Inactive":
            continue
        acc = e["primaryAccession"]
        seqs[acc] = e["sequence"]["value"]
        ss = set()
        for f in e.get("features", []):
            if f["type"] in ("Active site", "Binding site"):
                s, t = f["location"]["start"].get("value"), f["location"]["end"].get("value")
                if s and t:
                    ss.update(range(s, t + 1))
        out[acc] = sorted(ss)
    return out, seqs


def cmd_sites(_a):
    anno, seqs = _uniprot_sites()
    out = {}
    for prot, spec in G.SURFACE.items():
        if prot in G.EXCLUDE:
            continue
        acc = G.ACC[prot]
        if spec[0] == "uniprot":
            if not anno.get(acc):
                print(f"[sites] {prot}: no ACT_SITE/BINDING -- skipped")
                continue
            out[prot] = {"source": "UniProt ACT_SITE/BINDING", "offset": 0,
                         "numbering_identity": 1.0, "n_checked": 0, "iface": anno[acc]}
        else:
            _, pdb, chain, partner = spec
            rows = _cif_atoms(G.CPLX / f"{pdb}.cif")
            o, ident, n = _best_offset(rows, chain, seqs[acc])
            if ident < G.MIN_IDENTITY:
                print(f"[sites] {prot}: {pdb} identity {ident:.3f} < {G.MIN_IDENTITY} -- REFUSED")
                continue
            tgt = [r for r in rows if r["auth_asym_id"] == chain and r["group_PDB"] == "ATOM"]
            if isinstance(partner, tuple):
                prt = [r for r in rows if r["label_comp_id"] in partner]
            else:
                prt = [r for r in rows if r["auth_asym_id"] == partner and r["group_PDB"] == "ATOM"]
            X = np.array([_xyz(r) for r in prt])
            near = {}
            for r in tgt:
                try:
                    i = int(r["auth_seq_id"]) + o
                except ValueError:
                    continue
                d = float(np.linalg.norm(X - np.array(_xyz(r)), axis=1).min())
                near[i] = min(near.get(i, 1e9), d)
            iface = sorted(i for i, d in near.items() if d <= G.IFACE_A and 1 <= i <= len(seqs[acc]))
            out[prot] = {"source": pdb, "offset": o, "numbering_identity": round(ident, 4),
                         "n_checked": n, "iface": iface}
        s = out[prot]
        print(f"[sites] {prot:14s} {len(s['iface']):3d} residues  identity={s['numbering_identity']:.3f}"
              f"  <- {s['source']}")
    G.V1.mkdir(parents=True, exist_ok=True)
    (G.V1 / "sites.json").write_text(json.dumps(out, indent=1))
    print(f"[sites] wrote {len(out)} surfaces to {G.V1/'sites.json'}")


def structure(prot):
    """CB (CA fallback) coordinates from the AlphaFold model, keyed by UniProt residue number."""
    out = {}
    for ln in open(G.AF2 / f"{G.ACC[prot]}.pdb"):
        if ln.startswith("ATOM") and ln[12:16].strip() in ("CB", "CA"):
            i = int(ln[22:26])
            if ln[12:16].strip() == "CB" or i not in out:
                out[i] = np.array([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])])
    return out


def geometry(prot, sites):
    """burial = neighbours within BURIAL_A; sitedist = distance to the nearest surface residue."""
    c = structure(prot)
    ks = sorted(c)
    X = np.stack([c[k] for k in ks])
    D = np.linalg.norm(X[:, None] - X[None], axis=-1)
    burial = dict(zip(ks, (D < G.BURIAL_A).sum(1) - 1))
    idx = [n for n, k in enumerate(ks) if k in sites]
    sitedist = dict(zip(ks, D[:, idx].min(1))) if idx else {}
    return burial, sitedist


# ---- variants ------------------------------------------------------------------------------------
def cmd_variants(_a):
    sites = {k: set(v["iface"]) for k, v in json.load(open(G.V1 / "sites.json")).items()}
    ids = {v for p, pr in G.PAIRS.items() if p in sites for v in pr}
    fs = sorted(glob.glob(str(G.PG / "*.parquet")))
    df = pd.concat([pd.read_parquet(f) for f in fs])
    df = df[df.DMS_id.isin(ids)]
    df = df[~df.mutant.str.contains(":")]
    rows = []
    for prot, (ab_id, fn_id) in G.PAIRS.items():
        if prot not in sites:
            continue
        ab = df[df.DMS_id == ab_id].set_index("mutant")
        fn = df[df.DMS_id == fn_id].set_index("mutant")
        burial, sitedist = geometry(prot, sites[prot])
        for m in ab.index.intersection(fn.index):
            g = SUB.match(m)
            if not g:
                continue
            pos = int(g.group(2))
            if pos not in burial or pos not in sitedist:
                continue
            rows.append({"prot": prot, "mut": m, "wt": g.group(1), "pos": pos, "mt": g.group(3),
                         "ab": float(ab.DMS_score[m]), "fn": float(fn.DMS_score[m]),
                         "ab_bin": int(ab.DMS_score_bin[m]), "fn_bin": int(fn.DMS_score_bin[m]),
                         "burial": int(burial[pos]), "sitedist": round(float(sitedist[pos]), 3),
                         "seq": ab.mutated_sequence[m]})
    v = pd.DataFrame(rows)
    v["ab_q"] = v.groupby("prot").ab.rank(pct=True)
    v["fn_q"] = v.groupby("prot").fn.rank(pct=True)
    v.to_parquet(G.V1 / "variants.parquet")
    print(f"[variants] {len(v):,} variants with both phenotypes over {v.prot.nunique()} proteins")
    print(v.groupby("prot").agg(n=("mut", "size"), norm_dead=("fn_bin", lambda s: 0)).to_string())


# ---- matched pairs -------------------------------------------------------------------------------
def sample_pairs(variants, rng, cap, ab_match=None, route=None):
    """One item: two variants of ONE protein matched on measured abundance percentile, one with
    function retained and one lost, with the two function scores separated by >= MARGIN_SD assay SDs.

    Matching on abundance is the whole construction: it is what holds the biconditional at chance,
    so the only thing left to read is where the substitution sits relative to the functional surface.
    """
    am = G.AB_MATCH if ab_match is None else ab_match
    out = []
    df = pd.DataFrame(variants) if not isinstance(variants, pd.DataFrame) else variants
    if df.empty:
        return out
    # A per-protein quota, not a global early return. Taking items greedily in groupby order filled
    # a 3,000-item split from a single protein, which would have made the clustered CI meaningless.
    groups = list(df.groupby("prot"))
    quota = max(1, cap // max(1, len(groups)))
    for prot, g in groups:
        sd = g.fn.std()
        if not np.isfinite(sd) or sd == 0:
            continue
        alive, dead = g[g.fn_bin == 1], g[g.fn_bin == 0]
        uses: dict = {}
        taken = 0
        for i in rng.permutation(len(dead)):
            if taken >= quota:
                break
            d = dead.iloc[int(i)]
            if uses.get(d.mut, 0) >= G.MAX_USES:
                continue
            cand = alive[(abs(alive.ab_q - d.ab_q) <= am) & (abs(alive.fn - d.fn) >= G.MARGIN_SD * sd)]
            cand = cand[[uses.get(m, 0) < G.MAX_USES for m in cand.mut]]
            if route == "surface":          # held-out route: the dead one must be AT the surface
                if d.sitedist >= G.SITE_NEAR_A:
                    continue
            elif route == "stability":      # ... or away from it, lost through destabilisation
                if d.sitedist < G.SITE_NEAR_A:
                    continue
            if len(cand) == 0:
                continue
            a = cand.iloc[int(rng.integers(len(cand)))]
            uses[d.mut] = uses.get(d.mut, 0) + 1
            uses[a.mut] = uses.get(a.mut, 0) + 1
            first_dead = bool(rng.integers(2))
            x, y = (d, a) if first_dead else (a, d)
            out.append({"prot": prot, "gold": "first" if first_dead else "second",
                        "ab_q": round(float((d.ab_q + a.ab_q) / 2), 4),
                        "first": {"mut": x.mut, "wt": x.wt, "pos": int(x.pos), "mt": x.mt,
                                  "ab": round(float(x.ab), 4), "ab_q": round(float(x.ab_q), 4),
                                  "burial": int(x.burial), "sitedist": float(x.sitedist)},
                        "second": {"mut": y.mut, "wt": y.wt, "pos": int(y.pos), "mt": y.mt,
                                   "ab": round(float(y.ab), 4), "ab_q": round(float(y.ab_q), 4),
                                   "burial": int(y.burial), "sitedist": float(y.sitedist)},
                        "d_fn": round(float(abs(d.fn - a.fn) / sd), 3)})
            taken += 1
    return out[:cap]


def cmd_pairs(a):
    v = pd.read_parquet(G.V1 / "variants.parquet")
    rng = np.random.default_rng(G.SEED)
    prots = sorted(str(x) for x in v.prot.unique())
    n_eval = max(1, int(round(len(prots) * G.EVAL_FRACTION)))
    shuffled = [str(x) for x in rng.permutation(prots)]
    eval_p, train_p = sorted(shuffled[:n_eval]), sorted(shuffled[n_eval:])
    (G.V1 / "split.json").write_text(json.dumps({"train": train_p, "eval": eval_p}, indent=1))
    print(f"[pairs] held-out proteins: {eval_p}")
    print(f"[pairs] training proteins: {train_p}")
    plan = {"pairs-all": (prots, None), "pairs-id": (train_p, None), "pairs-ood": (eval_p, None),
            "pairs-route": (prots, "surface")}
    for name, (keep, route) in plan.items():
        sub = v[v.prot.isin(keep)]
        items = sample_pairs(sub, np.random.default_rng(G.SEED), G.MAX_ITEMS[name], a.ab_match, route)
        p = G.V1 / f"{name}.pairs.jsonl"
        with open(p, "w") as fh:
            for it in items:
                fh.write(json.dumps(it) + "\n")
        first = sum(i["gold"] == "first" for i in items) / max(1, len(items))
        print(f"[pairs] {name:12s} {len(items):5d} items over {len({i['prot'] for i in items})} "
              f"proteins; gold first={first:.3f} -> {p}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="abun.build_data")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("sites").set_defaults(fn=cmd_sites)
    sub.add_parser("variants").set_defaults(fn=cmd_variants)
    p = sub.add_parser("pairs")
    p.add_argument("--ab_match", type=float, default=None)
    p.set_defaults(fn=cmd_pairs)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
