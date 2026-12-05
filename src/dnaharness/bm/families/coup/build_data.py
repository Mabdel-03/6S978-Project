"""Stage 1 of bm-coup: MegaScale -> annotated triples -> domain clusters -> matched pairs.

    python -m dnaharness.bm.families.coup.build_data triples    # 1-2 min, writes v1/triples.jsonl.gz
    python -m dnaharness.bm.families.coup.build_data clusters   # mmseqs2 easy-cluster -> split.json
    python -m dnaharness.bm.families.coup.build_data pairs      # matched pairs per split

A triple is a double mutant plus both of its singles, all three measured in the same domain with a
95% CI no wider than G.CI_MAX. Coupling is ddG_double - (ddG_1 + ddG_2) with
ddG = deltaG(wt) - deltaG(variant), so positive ddG means destabilizing and negative coupling means
the double is less destabilizing than the sum (the common case: see common.py).

Annotations are everything an oracle might need and nothing a task may show: C-beta distance, a
burial proxy (neighbours within G.BURIAL_A), sequence separation, residue identities, the three ddG
values with their propagated error, the WT stability budget and the saturation flags.
"""
from __future__ import annotations

import argparse
import collections
import glob
import gzip
import json
import math
import random
import statistics as st
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from dnaharness.bm.families.coup import common as G      # noqa: E402

AA3 = {"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E",
       "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F",
       "PRO": "P", "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V"}
MMSEQS = G.ROOT / "tools" / "mmseqs_dl" / "mmseqs" / "bin" / "mmseqs"


def _num(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def _structures() -> dict:
    """domain -> {resi: {"aa", "CB"/"CA": xyz}} from the AlphaFold_model_PDBs config."""
    import pyarrow.parquet as pq
    f = glob.glob(f"{G.RAW}/AlphaFold_model_PDBs/**/*.parquet", recursive=True)[0]
    t = pq.read_table(f)
    out = {}
    for nm, txt in zip(t.column("name").to_pylist(), t.column("pdb").to_pylist()):
        res = {}
        for line in (txt or "").splitlines():
            if not line.startswith("ATOM"):
                continue
            atom = line[12:16].strip()
            if atom not in ("CB", "CA"):
                continue
            try:
                ri = int(line[22:26])
                xyz = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
            except ValueError:
                continue
            res.setdefault(ri, {"aa": AA3.get(line[17:20].strip(), "X")})[atom] = xyz
        out[nm] = res
    return out


def _pos(res: dict, i: int):
    e = res.get(i)
    return (e.get("CB") or e.get("CA")) if e else None


def _dist(a, b) -> float:
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def _burial(res: dict, i: int) -> int:
    """Neighbours whose C-beta sits within G.BURIAL_A -- the standard cheap burial proxy."""
    c = _pos(res, i)
    if c is None:
        return -1
    return sum(1 for j, e in res.items()
               if j != i and (p := (e.get("CB") or e.get("CA"))) and _dist(c, p) < G.BURIAL_A)


def cmd_triples(a):
    import pyarrow.parquet as pq
    struct = _structures()
    cols = ["mut_type", "WT_name", "deltaG", "deltaG_95CI", "aa_seq"]
    dom = collections.defaultdict(lambda: {"wt": [], "sing": {}, "dbl": {}, "seq": None})
    for f in sorted(glob.glob(f"{G.RAW}/dataset2/**/*.parquet", recursive=True)):
        t = pq.read_table(f, columns=cols)
        c = {k: t.column(k).to_pylist() for k in cols}
        for i in range(t.num_rows):
            m, w = c["mut_type"][i] or "", c["WT_name"][i]
            g, ci = _num(c["deltaG"][i]), _num(c["deltaG_95CI"][i])
            if g is None:
                continue
            d = dom[w]
            if m == "wt":
                d["wt"].append(g)
                d["seq"] = d["seq"] or c["aa_seq"][i]
            elif ":" in m:
                d["dbl"][m] = (g, ci)
            elif m and m[0].isalpha() and m[-1].isalpha() and m[1:-1].isdigit():
                d["sing"][m] = (g, ci)

    G.V1.mkdir(parents=True, exist_ok=True)
    n, bad_num, no_struct = 0, 0, set()
    burial_cache: dict = {}
    with gzip.open(G.V1 / "triples.jsonl.gz", "wt") as out:
        for w, d in sorted(dom.items()):
            res = struct.get(w)
            if not d["wt"] or not res:
                if not res:
                    no_struct.add(w)
                continue
            g_wt = st.median(d["wt"])
            bc = burial_cache.setdefault(w, {})
            for m, (g_d, ci_d) in sorted(d["dbl"].items()):
                sa, sb = m.split(":")
                if sa not in d["sing"] or sb not in d["sing"]:
                    continue
                (g_a, ci_a), (g_b, ci_b) = d["sing"][sa], d["sing"][sb]
                cis = [ci_d, ci_a, ci_b]
                if any(x is None or x > G.CI_MAX for x in cis):
                    continue
                pa, pb = int(sa[1:-1]), int(sb[1:-1])
                if res.get(pa, {}).get("aa") != sa[0] or res.get(pb, {}).get("aa") != sb[0]:
                    bad_num += 1
                    continue
                ca, cb = _pos(res, pa), _pos(res, pb)
                if ca is None or cb is None:
                    continue
                dd_a, dd_b, dd_d = g_wt - g_a, g_wt - g_b, g_wt - g_d
                add = dd_a + dd_b
                for p in (pa, pb):
                    if p not in bc:
                        bc[p] = _burial(res, p)
                rec = {
                    "domain": w, "designed": G.is_designed(w), "dom_len": len(d["seq"] or ""),
                    "seq": d["seq"], "mut": m, "sub_a": sa, "sub_b": sb, "pos_a": pa, "pos_b": pb,
                    "wt_a": sa[0], "mt_a": sa[-1], "wt_b": sb[0], "mt_b": sb[-1],
                    "seq_sep": abs(pa - pb), "d3": round(_dist(ca, cb), 3),
                    "burial_a": bc[pa], "burial_b": bc[pb],
                    "ddg_a": round(dd_a, 4), "ddg_b": round(dd_b, 4), "ddg_d": round(dd_d, 4),
                    "add": round(add, 4), "coup": round(dd_d - add, 4),
                    "err": round(math.sqrt(sum((x / 2.0) ** 2 for x in cis)) * 2.0, 4),
                    "g_wt": round(g_wt, 4), "g_d": round(g_d, 4),
                    "headroom": round(g_wt - add, 4),
                }
                rec["unsaturated"] = rec["g_d"] >= G.UNFOLDED_FLOOR and rec["headroom"] >= G.HEADROOM_MIN
                rec["resolvable"] = abs(rec["coup"]) > rec["err"]
                out.write(json.dumps(rec) + "\n")
                n += 1

    with open(G.V1 / "domains.fasta", "w") as fa:
        for w, d in sorted(dom.items()):
            if d["seq"] and w in struct:
                fa.write(f">{w}\n{d['seq']}\n")
    print(f"[triples] wrote {n} to {G.V1/'triples.jsonl.gz'}")
    print(f"[triples] numbering mismatches dropped: {bad_num}; domains without a structure: {len(no_struct)}")


def load_triples(require_struct: bool = True) -> list:
    with gzip.open(G.V1 / "triples.jsonl.gz", "rt") as f:
        return [json.loads(l) for l in f]


def cmd_clusters(a):
    """Cluster domains at G.CLUSTER_ID identity and split CLUSTERS (never domains) into train/eval,
    so an eval domain has no homolog in training. Designed domains cluster alone by construction."""
    if not MMSEQS.exists():
        raise SystemExit(f"mmseqs not found at {MMSEQS}")
    tmp = G.V1 / "mmseqs_tmp"
    pref = G.V1 / "clu"
    subprocess.run([str(MMSEQS), "easy-cluster", str(G.V1 / "domains.fasta"), str(pref), str(tmp),
                    "--min-seq-id", str(G.CLUSTER_ID), "-c", str(G.CLUSTER_COV), "--cov-mode", "0",
                    "-s", "7.5", "-v", "1"], check=True)
    rep = {}
    with open(f"{pref}_cluster.tsv") as f:
        for line in f:
            r, m = line.split()
            rep[m] = r
    (G.V1 / "clusters.tsv").write_text("".join(f"{m}\t{r}\n" for m, r in sorted(rep.items())))

    tri = load_triples()
    usable = collections.Counter()
    for t in tri:
        if t["unsaturated"] and t["resolvable"]:
            usable[rep.get(t["domain"], t["domain"])] += 1
    clusters = sorted(usable)
    rng = random.Random(G.SEED)
    rng.shuffle(clusters)
    n_eval = max(1, int(round(G.EVAL_FRACTION * len(clusters))))
    ev = sorted(clusters[:n_eval])
    tr = sorted(clusters[n_eval:])
    (G.V1 / "split.json").write_text(json.dumps(
        {"eval_clusters": ev, "train_clusters": tr,
         "member_to_cluster": rep, "cluster_id": G.CLUSTER_ID}, indent=2))
    print(f"[clusters] {len(rep)} domains -> {len(set(rep.values()))} clusters; "
          f"{len(usable)} carry usable triples")
    print(f"[clusters] train {len(tr)} clusters, eval {len(ev)} clusters")


def _match(x, y, add_match: float | None = None) -> bool:
    """Within one domain headroom = g_wt - add with g_wt constant, so matching `add` matches headroom
    automatically; the headroom tolerance only bites across domains. The first screen used
    ADD_MATCH = 0.30 and both the "larger additive prediction" and the (identical) "less headroom"
    shortcut scored 0.567, over the 0.55 bar -- residual additive signal was leaking."""
    return (abs(x["add"] - y["add"]) <= (G.ADD_MATCH if add_match is None else add_match)
            and abs(x["headroom"] - y["headroom"]) <= G.HEADROOM_MATCH)


def sample_pairs(tri: list, rng: random.Random, cap: int, contrast: bool = False,
                 add_match: float | None = None) -> list:
    """Matched pairs of doubles from one domain: same additive prediction and stability headroom,
    |coupling| differing by more than the propagated error. Gold is the double that deviates more
    from additivity; presentation order is balanced 50/50.

    contrast=True additionally demands one double be contacting (< G.CONTACT_A) and the other distant
    (>= G.DISTANT_A). That was the original design and MegaScale cannot support it: its double-mutant
    library is focused, touching a median of 4 distinct positions per domain, and only 17 of 189
    domains carry any double at >= 12 A (docs/MECHANISM_EVAL_PLAN.md section 13). The default mode
    keeps the same matching discipline but lets the two doubles differ in burial, distance within
    contact, and side-chain chemistry -- the structural context the coupling law actually turns on.
    """
    by_dom = collections.defaultdict(list)
    for t in tri:
        if t["unsaturated"]:
            by_dom[t["domain"]].append(t)
    out, uses = [], collections.Counter()
    for dom in sorted(by_dom):
        pool = by_dom[dom]
        if contrast:
            left = [t for t in pool if t["d3"] < G.CONTACT_A]
            right = [t for t in pool if t["d3"] >= G.DISTANT_A]
        else:
            left = right = list(pool)
        if not left or not right:
            continue
        rng.shuffle(left)
        rng.shuffle(right)
        seen: set = set()
        for f in right:
            for nx in left:
                if nx["mut"] == f["mut"]:
                    continue
                # In the default mode left and right are the same pool, so (x, y) and (y, x) would
                # both be emitted: the same item twice, which would inflate n and correlate items.
                key = frozenset((f["mut"], nx["mut"]))
                if key in seen:
                    continue
                if uses[(dom, f["mut"])] >= G.MAX_USES or uses[(dom, nx["mut"])] >= G.MAX_USES:
                    continue
                if not _match(f, nx, add_match):
                    continue
                err = math.sqrt(f["err"] ** 2 + nx["err"] ** 2)
                if abs(abs(f["coup"]) - abs(nx["coup"])) <= G.MARGIN_MULT * err:
                    continue
                winner = nx if abs(nx["coup"]) > abs(f["coup"]) else f
                a, b = (nx, f) if rng.random() < 0.5 else (f, nx)
                out.append({
                    "domain": dom, "designed": f["designed"], "first": a, "second": b,
                    "gold": "first" if winner is a else "second",
                    "gold_contact": winner["d3"] < G.CONTACT_A, "pair_err": round(err, 4),
                    "d_coup": round(abs(abs(a["coup"]) - abs(b["coup"])), 4),
                })
                seen.add(key)
                uses[(dom, f["mut"])] += 1
                uses[(dom, nx["mut"])] += 1
                break
    rng.shuffle(out)
    return out[:cap]


def cmd_pairs(a):
    split = json.loads((G.V1 / "split.json").read_text())
    rep = split["member_to_cluster"]
    ev, tr = set(split["eval_clusters"]), set(split["train_clusters"])
    tri = load_triples()
    rng = random.Random(G.SEED + 1)
    sets = {
        "pairs-ood": [t for t in tri if rep.get(t["domain"], t["domain"]) in ev],
        "pairs-id": [t for t in tri if rep.get(t["domain"], t["domain"]) in tr],
        "pairs-designed": [t for t in tri if t["designed"]],
    }
    for name, pool in sets.items():
        ps = sample_pairs(pool, rng, G.MAX_ITEMS[name], contrast=a.contrast,
                          add_match=a.add_match)
        with open(G.V1 / f"{name}.pairs.jsonl", "w") as f:
            for p in ps:
                f.write(json.dumps(p) + "\n")
        doms = {p["domain"] for p in ps}
        cls = {rep.get(d, d) for d in doms}
        gc = sum(p["gold_contact"] for p in ps)
        gf = sum(p["gold"] == "first" for p in ps)
        print(f"[pairs] {name:16s} {len(ps):5d} pairs over {len(doms):3d} domains / {len(cls):3d} clusters"
              f"  contacting-is-gold {gc/max(1,len(ps)):.3f}  first-is-gold {gf/max(1,len(ps)):.3f}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("triples", "clusters"):
        sub.add_parser(name)
    s = sub.add_parser("pairs")
    s.add_argument("--contrast", action="store_true",
                   help="demand one contacting and one distant double (MegaScale cannot fill this)")
    s.add_argument("--add_match", type=float, default=None,
                   help="override G.ADD_MATCH, the kcal/mol tolerance on the additive prediction")
    a = ap.parse_args(argv)
    {"triples": cmd_triples, "clusters": cmd_clusters, "pairs": cmd_pairs}[a.cmd](a)


if __name__ == "__main__":
    main()
