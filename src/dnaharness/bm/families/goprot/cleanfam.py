"""bm-goprot CONTAMINATION-CLEAN within-family property readout.

The family's headline candidate result (an ESM3 probe separating organelle-targeted from non-targeted
members of one InterPro family at AUROC 0.904 against 0.52 for BioReason-Pro itself) was measured on
pairs built from BioMirage's 8 model organisms, 78.4% of whose proteins sit in the model's released
post-training set (wanglab/bioreason-pro-{sft,rl}-reasoning-data, 125,609 accessions). This module
rebuilds the same readout on pairs in which NEITHER member is in that set.

Strict *family* novelty is infeasible for a within-family readout (62 pooled pairs over 56 families in
the whole of SwissProt; 0 of the published 574 pairs sit in an untrained family), and it is also not the
leak: a within-family contrast already controls for family membership. The clean axis is protein-level
label exposure, so "clean" here means `accession not in train_accessions` for both members.

Stages (R = $DNAH_ROOT, FAM3 = R/bm/goprot-cleanfam):

    index      one pass over uniprot_sprot.dat.gz -> FAM3/index.jsonl: every reviewed entry in
               [120,1024] aa with >=1 InterPro cross-reference, reduced to what the pair builders need
               (InterPro Family closure, the readout-GO indicators per evidence tier, the curated
               sequence features TRANSIT / DNA_BIND, a CATALYTIC ACTIVITY comment, an "Inactive ..."
               name, MEROPS non-peptidase-homologue membership, and whether it is in post-training).
    pairs      BioMirage pairs.py's own contrast definitions (FEATURE_CONTRASTS +
               build_pseudoenzyme_pairs), applied to the training-absent part of that index, with
               per-family and per-organism caps -> FAM3/pairs.jsonl
    hydrate    second pass over the flat file for the selected accessions' sequence / organism / name
    interpro   InterPro API by accession (BioMirage sources/interpro.py) -> FAM3/interpro_by_accession.json
    jobs       FAM3/feature_jobs.jsonl
    features   GPU: ESM3 layer 37 + GO-GPT via families/goprot/features.py, into the family's shared
               caches (keyed by sequence hash), one output file per worker (--out_tag)
    tasks      manifest.parquet + Harbor tasks in R/datasets/bm-goprot-cleanfam, conditions
               wt / shuf_esm3 / no_gogpt / no_gogpt_shuf_esm3
    validate   parse sampled tasks with harbor.models.task.config.TaskConfig, check for gold leaks
               (run this one in R/envs/main; harbor is not installed in R/envs/bm-brp)

Measurement lives in cleanfam_analysis.py.
"""
from __future__ import annotations

import argparse
import gzip
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from dnaharness.bm.families.goprot import common as G  # noqa: E402

G.use_bio_mirage()

FAM3 = G.FAM.parent / "goprot-cleanfam"
IPC3 = FAM3 / "interpro_by_accession.json"
MANIFEST3 = FAM3 / "manifest.parquet"
RESULTS3 = G.RESULTS / "cleanfam"
OODFAM = G.FAM.parent / "goprot-oodfam"
SPROT = OODFAM / "raw" / "uniprot" / "uniprot_sprot.dat.gz"
TRAIN_ACC = OODFAM / "train_accessions.txt"
CONDS = ["wt", "shuf_esm3", "no_gogpt", "no_gogpt_shuf_esm3"]

# build_data.cmd_proteome's label filter (BioMirage goa.CAFA_EVIDENCE).
CURATED = frozenset({"EXP", "IDA", "IPI", "IMP", "IGI", "IEP", "TAS", "IC"})

# The readout roots of BioMirage pairs.py. FEATURE_CONTRASTS[cat] for the two feature contrasts and
# CATALYTIC / PEPTIDASE for the pseudoenzyme contrast; `_has()` there is "carries the root or anything
# under it", which we evaluate as "the entry's GO set intersects the root's descendant set".
ROOTS = {
    "organelle_targeted": ["GO:0005739", "GO:0009507"],   # mitochondrion, chloroplast
    "dna_binding": ["GO:0003677"],                        # DNA binding
    "catalytic": ["GO:0003824"],                          # catalytic activity
    "peptidase": ["GO:0008233"],                          # peptidase activity
}
ALL_ROOTS = sorted({r for v in ROOTS.values() for r in v})
FEATURE_CATS = {"organelle_targeted": "tr", "dna_binding": "db"}   # category -> index flag of the determinant
DETERMINANT = {"organelle_targeted": "N-terminal transit peptide",
               "dna_binding": "DNA-binding domain residues"}
INACTIVE_RE = re.compile(r"\binactive\b", re.I)
NPH_RE = re.compile(r"^[A-Z]\d+\.9\d\d$")
PEP_RE = re.compile(r"^[A-Z]\d+\.\d\d\d$")


def _jsonl(p):
    with open(p) as fh:
        for l in fh:
            if l.strip():
                yield json.loads(l)


def _write_jsonl(rows, p):
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    print(f"[cleanfam] {len(rows)} rows -> {p}", flush=True)


# ------------------------------------------------------------------------------------------- (1) index
def iter_sprot(path=SPROT, want_sequence=True):
    """Stream Swiss-Prot flat-file entries, including the FT / CC fields the pair builders read.

    Extends oodfam.iter_sprot with: the full DE block (pairs.py queries `protein_name:inactive`, which
    matches any name field, so the whole block is kept), FT TRANSIT / DNA_BIND keys, and whether the
    entry has a CATALYTIC ACTIVITY comment (`cc_catalytic_activity:*`).
    """
    cur = None
    with gzip.open(path, "rt", errors="replace") as fh:
        for line in fh:
            tag, rest = line[:2], line[5:].rstrip("\n")
            if tag == "ID":
                f = rest.split()
                cur = {"entry_name": f[0] if f else "", "accession": "", "organism": [], "lineage": [],
                       "taxon_id": 0, "name": "", "de": [], "go": [], "interpro": [], "seq": [],
                       "length": int(f[-2]) if len(f) >= 2 and f[-2].isdigit() else 0, "date": "",
                       "ft": set(), "catalytic_cc": False, "in_sq": False}
            elif cur is None:
                continue
            elif tag == "AC":
                if not cur["accession"]:
                    cur["accession"] = rest.split(";")[0].strip()
            elif tag == "DT":
                if not cur["date"] and "integrated into" in rest:
                    cur["date"] = rest.split(",")[0].strip()
            elif tag == "DE":
                cur["de"].append(rest.strip())
                if not cur["name"] and rest.strip().startswith("RecName: Full="):
                    cur["name"] = rest.strip()[len("RecName: Full="):].rstrip(";").split(" {")[0]
            elif tag == "OS":
                cur["organism"].append(rest.strip())
            elif tag == "OC":
                cur["lineage"] += [x.strip() for x in rest.strip().rstrip(".").split(";") if x.strip()]
            elif tag == "OX":
                m = re.search(r"NCBI_TaxID=(\d+)", rest)
                if m and not cur["taxon_id"]:
                    cur["taxon_id"] = int(m.group(1))
            elif tag == "DR":
                f = [x.strip() for x in rest.rstrip(".").split(";")]
                if f[0] == "GO" and len(f) >= 4:
                    cur["go"].append((f[1], f[3].split(":")[0]))       # (GO id, evidence code)
                elif f[0] == "InterPro" and len(f) >= 2:
                    cur["interpro"].append(f[1].upper())
            elif tag == "FT":
                if rest[:1] not in ("", " "):
                    cur["ft"].add(rest[:16].strip())
            elif tag == "CC":
                if rest.strip().startswith("-!- CATALYTIC ACTIVITY"):
                    cur["catalytic_cc"] = True
            elif tag == "SQ":
                cur["in_sq"] = True
            elif tag == "//":
                cur["sequence"] = "".join(cur["seq"]) if want_sequence else ""
                cur["organism"] = " ".join(cur["organism"]).rstrip(".")
                cur["de"] = " ".join(cur["de"])
                yield cur
                cur = None
            elif tag == "  " and cur["in_sq"]:
                if want_sequence:
                    cur["seq"].append(rest.replace(" ", ""))
                else:
                    cur["length"] = cur["length"]


def merops_nph():
    """MEROPS non-peptidase homologues that are not also listed as active peptidases (pairs.py)."""
    from input_use.core import config as cfg
    path = Path(cfg.DATA_DIR) / "merops" / "MID_2_UniProt.txt"
    import csv
    pep, nph = defaultdict(set), defaultdict(set)
    with open(path, newline="") as fh:
        rd = csv.reader(fh)
        next(rd, None)
        for row in rd:
            if len(row) < 3:
                continue
            mid, acc = row[0], row[2]
            if not acc or acc == "-":
                continue
            fam = mid.split(".")[0]
            if NPH_RE.match(mid):
                nph[acc].add(fam)
            elif PEP_RE.match(mid):
                pep[acc].add(fam)
    out = {a: sorted(v) for a, v in nph.items() if a not in pep}
    print(f"[index] MEROPS: {len(pep)} peptidase, {len(nph)} non-peptidase-homologue accessions "
          f"({len(out)} NPH-only)", flush=True)
    return out


def cmd_index(a):
    from input_use.modalities.protein import pairs as PR
    from input_use.metrics import go_dag
    dag = go_dag.load(str(G.GO_OBO))
    desc = {r: dag.descendants(r, include_self=True) for r in ALL_ROOTS}
    ip_type = PR.interpro_types()
    fam_closure = PR.interpro_family_closure(None, ip_type)
    nph = merops_nph()
    train = set(TRAIN_ACC.read_text().split())
    FAM3.mkdir(parents=True, exist_ok=True)
    out = FAM3 / "index.jsonl"
    n, kept, drop = 0, 0, Counter()
    with open(str(out) + ".tmp", "w") as fh:
        for e in iter_sprot():
            n += 1
            if n % 100000 == 0:
                print(f"[index] {n} entries, {kept} kept", flush=True)
            acc, seq = e["accession"], e["sequence"]
            if not acc or not seq:
                drop["no_sequence"] += 1
                continue
            if not (G.LEN_MIN <= len(seq) <= G.LEN_MAX):
                drop["length"] += 1
                continue
            fam = set()
            for x in e["interpro"]:
                fam |= fam_closure(x)
            if not fam:
                drop["no_interpro_family"] += 1
                continue
            go_all = {g for g, _ in e["go"]}
            go_cur = {g for g, ev in e["go"] if ev in CURATED}
            r = {"a": acc, "t": e["taxon_id"], "L": len(seq),
                 "F": sorted(fam), "ip": sorted(set(e["interpro"])),
                 "tr": int("TRANSIT" in e["ft"]), "db": int("DNA_BIND" in e["ft"]),
                 "cc": int(e["catalytic_cc"]), "inact": int(bool(INACTIVE_RE.search(e["de"]))),
                 "nph": nph.get(acc, []), "ng": len(go_cur), "na": len(go_all),
                 "tn": int(acc in train),
                 "gc": {k: int(bool(go_cur & desc[k])) for k in ALL_ROOTS},
                 "ga": {k: int(bool(go_all & desc[k])) for k in ALL_ROOTS}}
            fh.write(json.dumps(r) + "\n")
            kept += 1
    Path(str(out) + ".tmp").replace(out)
    meta = {"source": str(SPROT), "n_entries": n, "n_indexed": kept, "dropped": dict(drop),
            "len_window": [G.LEN_MIN, G.LEN_MAX], "curated_evidence": sorted(CURATED),
            "readout_roots": ROOTS, "n_train_accessions": len(train),
            "note": "InterPro Family closure via pairs.interpro_family_closure (FAMILY_TYPES={'Family'})"}
    json.dump(meta, open(FAM3 / "index_meta.json", "w"), indent=1)
    print(f"[index] {n} entries -> {kept} indexed; dropped {dict(drop)} -> {out}", flush=True)


# ------------------------------------------------------------------------------------------- (2) pairs
def _tier(rec, cat, tier):
    """1 if the entry carries the category's readout root (or anything under it) in `tier`'s evidence."""
    key = "gc" if tier == "curated" else "ga"
    return [r for r in ROOTS[cat] if rec[key][r]]


def build_feature_pairs(idx, cat, a):
    """BioMirage pairs.build_feature_pairs on the indexed, training-absent pool.

    positive: carries the curated sequence feature (FT TRANSIT / FT DNA_BIND) and exactly one of the
              category's readout GO roots (ambiguous dual-targeted positives are dropped, as there);
              evidence tier for the positive's readout term is --pos_tier.
    negative: same organism, shares an InterPro Family with the positive, and carries none of the
              category's readout roots under --neg_tier evidence.
    """
    flag = FEATURE_CATS[cat]
    pos, neg = [], []
    for r in idx:
        carried = _tier(r, cat, a.pos_tier)
        if r[flag] and carried:
            if len(carried) == 1:
                pos.append((r, carried[0]))
            continue
        if not _tier(r, cat, a.neg_tier):
            neg.append(r)
    n_amb = sum(1 for r in idx if r[flag] and len(_tier(r, cat, a.pos_tier)) > 1)
    by_key = defaultdict(list)
    for m in neg:
        for f in m["F"]:
            by_key[(m["t"], f)].append(m)
    rng = random.Random(a.seed)
    pairs, used = [], set()
    for p, t in sorted(pos, key=lambda x: x[0]["a"]):
        opts = [(f, m) for f in p["F"] for m in by_key.get((p["t"], f), ())
                if m["a"] != p["a"]]
        if not opts:
            continue
        f, b = rng.choice(sorted(opts, key=lambda x: (x[0], x[1]["a"])))
        key = tuple(sorted((p["a"], b["a"])))
        if key in used:
            continue
        used.add(key)
        pairs.append({"category": cat, "shared_interpro": f, "a": p["a"], "b": b["a"],
                      "organism_id": p["t"], "go_term": t,
                      "determinant": DETERMINANT[cat],
                      "spec_a": {"require": [t], "forbid": []},
                      "spec_b": {"require": [], "forbid": [t]}})
    print(f"[pairs/{cat}] {len(pos)} positives ({n_amb} ambiguous dropped), {len(neg)} negative "
          f"candidates -> {len(pairs)} raw pairs over {len({p['shared_interpro'] for p in pairs})} families",
          flush=True)
    return pairs


def build_pseudoenzyme_pairs(idx, a):
    """BioMirage pairs.build_pseudoenzyme_pairs on the indexed, training-absent pool.

    pseudoenzyme: an "Inactive ..." name or a MEROPS non-peptidase-homologue accession, and NOT itself
                  annotated with the activity withheld (peptidase for MEROPS, catalytic otherwise).
    active:       same organism, shares an InterPro Family, has a CATALYTIC ACTIVITY comment, carries
                  the required activity GO root, and is not itself named "inactive".
    """
    pseudo, active = [], []
    for r in idx:
        if r["inact"] or r["nph"]:
            root = "peptidase" if r["nph"] else "catalytic"
            if not _tier(r, root, a.neg_tier):          # must not carry the activity it should withhold
                pseudo.append((r, root))
        if r["cc"] and not r["inact"]:
            active.append(r)
    by_key = defaultdict(list)
    for m in active:
        for f in m["F"]:
            by_key[(m["t"], f)].append(m)
    rng = random.Random(a.seed)
    pairs, used = [], set()
    for p, root in sorted(pseudo, key=lambda x: x[0]["a"]):
        t = ROOTS[root][0]
        opts = [(f, m) for f in p["F"] for m in by_key.get((p["t"], f), ())
                if m["a"] != p["a"] and _tier(m, root, a.pos_tier)]
        if not opts:
            continue
        f, A = rng.choice(sorted(opts, key=lambda x: (x[0], x[1]["a"])))
        key = tuple(sorted((A["a"], p["a"])))
        if key in used:
            continue
        used.add(key)
        pairs.append({"category": "pseudoenzyme", "shared_interpro": f, "a": A["a"], "b": p["a"],
                      "organism_id": p["t"], "go_term": t,
                      "determinant": "catalytically active vs pseudoenzyme",
                      "pseudo_source": "merops_nph" if p["nph"] else "uniprot_inactive",
                      "spec_a": {"require": [t], "forbid": []},
                      "spec_b": {"require": [], "forbid": [t]}})
    print(f"[pairs/pseudoenzyme] {len(pseudo)} pseudoenzyme candidates, {len(active)} actives -> "
          f"{len(pairs)} raw pairs over {len({p['shared_interpro'] for p in pairs})} families", flush=True)
    return pairs


def _rank(pairs, seed):
    """build_data.cmd_cap's greedy diversity pass, but recording each pair's rank inside its family and
    organism instead of dropping it. A cap of K is then the filter `fam_rank < K` (and `org_rank < K`)
    on exactly the pairs cmd_cap would have kept, so the item set can be built once and any cap chosen
    at analysis time without new GPU work.
    """
    rng = random.Random(seed + 4242)
    shuffled = sorted(pairs, key=lambda p: (p["category"], p["a"], p["b"]))
    rng.shuffle(shuffled)
    per_fam, per_org = Counter(), Counter()
    for i, p in enumerate(shuffled):
        c, f, o = p["category"], p["shared_interpro"], p["organism_id"]
        p["fam_rank"] = per_fam[(c, f)]
        p["org_rank"] = per_org[(c, o)]
        p["shuffle_rank"] = i
        per_fam[(c, f)] += 1
        per_org[(c, o)] += 1
    return shuffled


def cmd_pairs(a):
    idx = [r for r in _jsonl(FAM3 / "index.jsonl") if not r["tn"]]
    print(f"[pairs] {len(idx)} indexed entries absent from the post-training set", flush=True)
    raw = []
    for cat in ("organelle_targeted", "dna_binding"):
        raw += build_feature_pairs(idx, cat, a)
    raw += build_pseudoenzyme_pairs(idx, a)
    # a protein that is positive in one pair and negative in another gets no label (tasks.py's `role`)
    role = defaultdict(set)
    for p in raw:
        role[(p["category"], p["a"])].add(1)
        role[(p["category"], p["b"])].add(0)
    amb = {k for k, v in role.items() if len(v) > 1}
    kept = [p for p in raw if (p["category"], p["a"]) not in amb and (p["category"], p["b"]) not in amb]
    print(f"[pairs] {len(raw) - len(kept)} pairs dropped: a member is positive in one pair and negative "
          f"in another ({len(amb)} such proteins)", flush=True)
    kept = _rank(kept, a.seed)
    ng = {r["a"]: r["ng"] for r in idx}
    for p in kept:
        neg = p["b"] if p["category"] != "pseudoenzyme" else p["a"]
        pos = p["a"] if p["category"] != "pseudoenzyme" else p["b"]
        p["neg_n_curated_go"] = ng.get(neg, 0)
        p["pos_n_curated_go"] = ng.get(pos, 0)
    kept.sort(key=lambda p: (p["category"], p["a"], p["b"]))
    _write_jsonl(kept, FAM3 / "pairs.jsonl")
    meta = {"pos_tier": a.pos_tier, "neg_tier": a.neg_tier, "seed": a.seed,
            "n_pool_training_absent": len(idx), "n_dropped_double_role_pairs": len(raw) - len(kept),
            "cap_note": "pairs.jsonl is uncapped; fam_rank/org_rank reproduce cmd_cap's greedy caps",
            "by_category": {}, "cap_grid": {}}
    for c in G.PROPERTY_CATS:
        kk = [p for p in kept if p["category"] == c]
        meta["by_category"][c] = {
            "pairs": len(kk), "families": len({p["shared_interpro"] for p in kk}),
            "organisms": len({p["organism_id"] for p in kk}),
            "proteins": len({x for p in kk for x in (p["a"], p["b"])}),
            "pairs_with_annotated_negative": sum(1 for p in kk if p["neg_n_curated_go"] > 0)}
        for mf in (3, 5, 8, 0):
            sub = [p for p in kk if not mf or p["fam_rank"] < mf]
            meta["cap_grid"].setdefault(f"max_per_family={mf or 'none'}", {})[c] = {
                "pairs": len(sub), "families": len({p["shared_interpro"] for p in sub})}
        print(f"[pairs] {c:<20} {meta['by_category'][c]}", flush=True)
    json.dump(meta, open(FAM3 / "pairs_meta.json", "w"), indent=1)
    print(json.dumps(meta["cap_grid"], indent=1), flush=True)


def cmd_union(a):
    """Add the published property pairs whose BOTH members are absent from the post-training set.

    Those 29 pairs (of 424) are the only contamination-clean part of the published readout; most are
    re-derived by the builders above from the same Swiss-Prot release, but a few are not (the published
    builder queried the live UniProt API, and it picks a different random same-family partner). Adding
    them makes the clean item set a true superset of the published clean slice, as the plan asks.
    """
    mine = list(_jsonl(FAM3 / "pairs.jsonl"))
    have = {(p["category"], tuple(sorted((p["a"], p["b"])))) for p in mine}
    role = defaultdict(set)
    for p in mine:
        role[(p["category"], p["a"])].add(1)
        role[(p["category"], p["b"])].add(0)
    train = set(TRAIN_ACC.read_text().split())
    pub = [json.loads(l) for l in open(G.FAM / "pairs" / "pairs.jsonl")]
    add, skip = [], Counter()
    for p in pub:
        c = p["category"]
        if c not in G.PROPERTY_CATS:
            skip["not_a_property_category"] += 1
            continue
        A, B = p["a"]["accession"], p["b"]["accession"]
        if A in train or B in train:
            skip["member_in_post_training"] += 1
            continue
        if (c, tuple(sorted((A, B)))) in have:
            skip["already_present"] += 1
            continue
        if 0 in role.get((c, A), set()) or 1 in role.get((c, B), set()):
            skip["would_create_double_role"] += 1
            continue
        role[(c, A)].add(1)
        role[(c, B)].add(0)
        add.append({"category": c, "shared_interpro": p["shared_interpro"], "a": A, "b": B,
                    "organism_id": int(p["a"].get("organism_id") or 0), "go_term": (p["spec_a"]["require"] or [""])[0],
                    "determinant": p.get("property", ""), "spec_a": p["spec_a"], "spec_b": p["spec_b"],
                    "fam_rank": 0, "org_rank": 0, "shuffle_rank": -1,
                    "neg_n_curated_go": -1, "pos_n_curated_go": -1, "source": "published_clean"})
    for p in mine:
        p.setdefault("source", "cleanfam")
    out = mine + add
    out.sort(key=lambda p: (p["category"], p["a"], p["b"]))
    _write_jsonl(out, FAM3 / "pairs.jsonl")
    print(f"[union] added {len(add)} published clean pairs; skipped {dict(skip)}", flush=True)
    for c in G.PROPERTY_CATS:
        kk = [p for p in out if p["category"] == c]
        print(f"[union] {c:<20} {len(kk)} pairs, {len({p['shared_interpro'] for p in kk})} families, "
              f"{len({x for p in kk for x in (p['a'], p['b'])})} proteins", flush=True)


# ----------------------------------------------------------------------------------------- (3) hydrate
def cmd_hydrate(a):
    """Second pass over the flat file: sequence / organism / name for the selected accessions only."""
    pairs = list(_jsonl(FAM3 / "pairs.jsonl"))
    want = {x for p in pairs for x in (p["a"], p["b"])}
    print(f"[hydrate] {len(want)} accessions from {len(pairs)} pairs", flush=True)
    from input_use.metrics import go_dag
    dag = go_dag.load(str(G.GO_OBO))
    rows, n = [], 0
    for e in iter_sprot():
        n += 1
        if n % 100000 == 0:
            print(f"[hydrate] {n} entries, {len(rows)}/{len(want)} found", flush=True)
        if e["accession"] not in want:
            continue
        go_cur = sorted({g for g, ev in e["go"] if ev in CURATED})
        rows.append({"accession": e["accession"], "entry_name": e["entry_name"], "sequence": e["sequence"],
                     "length": len(e["sequence"]), "organism": e["organism"], "organism_id": e["taxon_id"],
                     "protein_name": e["name"], "lineage": e["lineage"][:4],
                     "date_integrated": e["date"],
                     "go_terms": go_cur,
                     "go_noiea": sorted({g for g, ev in e["go"] if ev != "IEA"}),
                     "go_all": sorted({g for g, _ in e["go"]}),
                     "uniprot_interpro": sorted(set(e["interpro"]))})
    missing = want - {r["accession"] for r in rows}
    if missing:
        raise SystemExit(f"{len(missing)} accessions not found in the flat file: {sorted(missing)[:5]}")
    rows.sort(key=lambda r: r["accession"])
    _write_jsonl(rows, FAM3 / "members.jsonl")
    print(f"[hydrate] DAG terms {len(dag.name)}; organisms {len({r['organism_id'] for r in rows})}",
          flush=True)


# ---------------------------------------------------------------------------------------- (4) interpro
def cmd_interpro(a):
    import time
    from concurrent.futures import ThreadPoolExecutor
    from input_use.modalities.protein.sources import interpro as ipr
    accs = [r["accession"] for r in _jsonl(FAM3 / "members.jsonl")]
    accs = list(dict.fromkeys(accs))
    cache = json.load(open(IPC3)) if IPC3.exists() else {}
    # reuse what the study and the oodfam axis already fetched
    for p in (G.INTERPRO_CACHE, OODFAM / "interpro_by_accession.json"):
        if p.exists():
            other = json.load(open(p))
            for k in accs:
                if k not in cache and k in other:
                    cache[k] = other[k]
    todo = [x for x in accs if x not in cache]
    print(f"[interpro] {len(accs)} accessions, {len(cache)} cached, {len(todo)} to fetch", flush=True)

    def one(acc):
        for k in range(8):
            try:
                return acc, ipr.fetch_one(acc)
            except Exception:
                time.sleep(20 * (k + 1))
        return acc, None

    def flush():
        IPC3.parent.mkdir(parents=True, exist_ok=True)
        tmp = str(IPC3) + ".tmp"
        json.dump(cache, open(tmp, "w"))
        Path(tmp).replace(IPC3)
    flush()
    n_fail = 0
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        for n, (acc, ents) in enumerate(pool.map(one, todo), 1):
            if ents is None:
                n_fail += 1
            else:
                cache[acc] = ents
            if n % 200 == 0:
                flush()
                print(f"[interpro] {n}/{len(todo)} ({n_fail} failed)", flush=True)
    flush()
    n_empty = sum(1 for x in accs if not cache.get(x))
    print(f"[interpro] done: {len(cache)} cached, {n_fail} failed, {n_empty}/{len(accs)} with no entries",
          flush=True)


# -------------------------------------------------------------------------------------- (5) jobs/features
def cmd_jobs(a):
    seen, jobs = set(), []
    for r in _jsonl(FAM3 / "members.jsonl"):
        k = G.seq_key(r["sequence"], r["organism"])
        if k not in seen:
            seen.add(k)
            jobs.append({"sequence": r["sequence"], "organism": r["organism"], "tag": "cleanfam"})
    _write_jsonl(jobs, FAM3 / "feature_jobs.jsonl")


def cmd_features(a):
    """ESM3 + GO-GPT with the family's own GPU code, into the shared caches (keyed by sequence hash)."""
    import os
    from dnaharness.bm.families.goprot import features as F
    jobs = list(_jsonl(FAM3 / "feature_jobs.jsonl"))
    if a.shard:
        i, n = (int(x) for x in a.shard.split("/"))
        jobs = jobs[i::n]
    # One output file per worker: two Slurm arrays appending to one file over NFS clobber each other
    # (seen 2026-11-27, ~235 GO-GPT records lost). SLURM_JOB_ID keeps concurrent jobs apart.
    tag = (a.shard.replace("/", "of") if a.shard else "all")
    tag += "_" + (a.out_tag or os.environ.get("SLURM_JOB_ID", str(os.getpid())))
    (G.FAM / "gogpt").mkdir(parents=True, exist_ok=True)
    G.EMB.mkdir(parents=True, exist_ok=True)
    if "gogpt" in a.what:
        out = G.FAM / "gogpt" / f"gogpt_cleanfam_{tag}.jsonl"
        if a.exact:
            F.run_gogpt(jobs, out)
        else:
            F.run_gogpt_claim(jobs, out, batch=a.batch, reverse=a.reverse)
    if "esm3" in a.what:
        F.run_esm3(jobs, G.EMB / f"esm3_cleanfam_{tag}.npz")


# ------------------------------------------------------------- (5b) post-training ESM3 reference pool
def cmd_train_seqs(a):
    """Sequences of the released post-training proteins, for the graded-novelty (homology) axis.

    The released SFT/RL reasoning parquets carry `sequence`, so the similarity axis can be measured
    against the actual post-training proteins instead of the human-proteome proxy that
    oodfam_analysis.cmd_homology uses. Restricted to the items' own length window so the comparison is
    like-for-like (and so ESM3 never has to truncate).
    """
    import pyarrow.parquet as pq
    rows, seen, n, drop = [], set(), 0, Counter()
    for tag, d in (("sft", OODFAM / "raw" / "hf_sft_reasoning"),
                   ("rl", OODFAM / "raw" / "hf_rl_reasoning")):
        for p in sorted(d.glob("*.parquet")):
            t = pq.read_table(p, columns=["protein_id", "organism", "sequence", "interpro_ids"])
            for pid, org, seq, ipr in zip(t.column("protein_id").to_pylist(),
                                          t.column("organism").to_pylist(),
                                          t.column("sequence").to_pylist(),
                                          t.column("interpro_ids").to_pylist()):
                n += 1
                seq = (seq or "").strip().upper()
                if not pid or not seq:
                    drop["no_sequence"] += 1
                    continue
                if not (G.LEN_MIN <= len(seq) <= G.LEN_MAX):
                    drop["length"] += 1
                    continue
                if pid in seen:
                    drop["duplicate"] += 1
                    continue
                seen.add(pid)
                rows.append({"accession": str(pid).strip(), "organism": org or "", "sequence": seq,
                             "source": tag, "interpro_ids": sorted({str(x).strip().upper()
                                                                    for x in (ipr or []) if x})})
    rows.sort(key=lambda r: r["accession"])
    _write_jsonl(rows, FAM3 / "train_seqs.jsonl")
    json.dump({"n_rows": n, "n_kept": len(rows), "dropped": dict(drop),
               "len_window": [G.LEN_MIN, G.LEN_MAX]},
              open(FAM3 / "train_seqs_meta.json", "w"), indent=1)
    print(f"[train_seqs] {n} rows -> {len(rows)} unique in-window post-training proteins; "
          f"dropped {dict(drop)}", flush=True)


def cmd_train_emb(a):
    """ESM3 layer-37 raw_all_mean for the post-training reference pool (its own dir, not the shared cache)."""
    import os
    import time
    import numpy as np
    import torch
    sys.path.insert(0, str(G.BRP_REPO))
    from bioreason2.models.protein_encoder import create_protein_encoder
    out_dir = FAM3 / "trainemb"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = list(_jsonl(FAM3 / "train_seqs.jsonl"))
    if a.shard:
        i, n = (int(x) for x in a.shard.split("/"))
        rows = rows[i::n]
    done = set()
    for p in sorted(out_dir.glob("*.npz")):
        try:
            done |= set(np.load(p)["ids"].tolist())
        except Exception:
            pass
    todo, seen = [], set(done)
    for r in rows:
        k = G.emb_key(r["sequence"])
        if k not in seen:
            seen.add(k)
            todo.append((k, r["sequence"]))
    print(f"[train_emb] {len(todo)} sequences to embed ({len(done)} already done)", flush=True)
    if not todo:
        return
    tag = (a.shard.replace("/", "of") if a.shard else "all")
    tag += "_" + (a.out_tag or os.environ.get("SLURM_JOB_ID", str(os.getpid())))
    enc = create_protein_encoder("esm3_sm_open_v1", inference_mode=True, embedding_layer=37)
    enc.model = enc.model.to("cuda", dtype=torch.bfloat16)
    buf, part, t0 = {"ids": [], "raw_all_mean": []}, 0, time.time()

    def flush():
        nonlocal part, buf
        if not buf["ids"]:
            return
        np.savez(out_dir / f"trainemb_{tag}.part{part:03d}.npz", ids=np.array(buf["ids"]),
                 raw_all_mean=np.stack(buf["raw_all_mean"]).astype(np.float32))
        part += 1
        buf = {"ids": [], "raw_all_mean": []}
    for n, (k, seq) in enumerate(todo, 1):
        with torch.no_grad():
            h = enc.encode_sequences([seq], [0], 1)[0]
            buf["ids"].append(k)
            buf["raw_all_mean"].append(h.float().mean(0).cpu().numpy())
        if n % 2000 == 0:
            flush()
            print(f"[train_emb] {n}/{len(todo)}  {n / (time.time() - t0):.1f} seq/s", flush=True)
    flush()
    print(f"[train_emb] done {len(todo)} in {(time.time() - t0) / 60:.1f} min", flush=True)


# ------------------------------------------------------------------------------------------- (6) tasks
def build_items():
    from input_use.modalities.protein import interventions as I
    from input_use.modalities.protein.sources import interpro as ipr
    ip_cache = json.load(open(IPC3))
    mem = {r["accession"]: r for r in _jsonl(FAM3 / "members.jsonl")}
    pairs = list(_jsonl(FAM3 / "pairs.jsonl"))
    items = {}
    for p in pairs:
        for side, y in (("a", 1), ("b", 0)):
            acc = p[side]
            r = mem[acc]
            it = items.get(acc)
            if it is None:
                ents = ip_cache.get(acc, [])
                it = items[acc] = {
                    "item_id": acc, "accession": acc, "sequence": r["sequence"], "organism": r["organism"],
                    "protein_name": r["protein_name"], "length": r["length"],
                    "gold_terms": sorted(r["go_terms"] or r["go_noiea"] or r["go_all"]),
                    "gold_source": ("UniProt GO xrefs, curated evidence (EXP,IDA,IPI,IMP,IGI,IEP,TAS,IC)"
                                    if r["go_terms"] else "UniProt GO xrefs (all evidence)"),
                    "subsets": ["cleanfam"],
                    "interpro_text": ipr.format_entries(ents, type_mode="unknown"),
                    "interpro_ids": sorted({e["interpro_id"] for e in ents}), "n_interpro": len(ents),
                    "uniprot_interpro": r["uniprot_interpro"],
                    "shuf_sequence": I.scramble(r["sequence"], seed=0).sequence,
                    "organism_id": r["organism_id"], "lineage": r["lineage"],
                    "date_integrated": r["date_integrated"], "n_go": len(r["go_terms"]),
                    "specs": {}, "family": {}, "label": {}}
            it["specs"][p["category"]] = p[f"spec_{side}"]
            it["family"][p["category"]] = p["shared_interpro"]
            it["label"][p["category"]] = y
    return items, pairs


def cmd_tasks(a):
    import hashlib
    import pandas as pd
    from dnaharness.bm.harbor import TaskWriter
    from dnaharness.bm.families.goprot import tasks as T
    gg = T.load_gogpt()
    items, pairs = build_items()
    missing = [i for i in items.values() if G.seq_key(i["sequence"], i["organism"]) not in gg]
    if missing:
        raise SystemExit(f"{len(missing)} items lack GO-GPT output (first {missing[0]['accession']}); "
                         f"run features")
    for it in items.values():
        g = gg[G.seq_key(it["sequence"], it["organism"])]
        it["gogpt_text"] = g["text"]
        it["gogpt_terms"] = sorted({t for v in (g.get("terms") or {}).values() for t in v})
    w = TaskWriter("goprot-cleanfam", access="eval", overwrite=a.overwrite)
    for it in items.values():
        gold = {"scorer": "go_set", "terms": it["gold_terms"]}
        for cond in CONDS:
            esm_src, ip_src, go_src = T.CHANNELS[cond]
            esm_seq = it["shuf_sequence"] if esm_src == "shuf" else it["sequence"]
            h = w.handle("PROT", it["item_id"], "esm3", hashlib.sha1(esm_seq.encode()).hexdigest())
            inputs = {"protein": h, "organism": it["organism"]}
            fields = ""
            if ip_src == "wt":
                inputs["interpro"] = it["interpro_text"]
                fields += T.FIELD_TXT["interpro"]
            if go_src == "wt":
                inputs["gogpt"] = it["gogpt_text"]
                fields += T.FIELD_TXT["gogpt"]
            w.add(condition=cond, item_id=it["item_id"], inputs=inputs, gold=gold,
                  instruction=T.INSTRUCTION.format(fields=fields), solution="\n".join(gold["terms"]),
                  payload={h: {"kind": "protein", "sequence": esm_seq, "accession": it["accession"],
                               "shuffled": esm_src == "shuf"}},
                  index={"accession": it["accession"], "esm3_source": it["accession"],
                         "esm3_shuffled": esm_src == "shuf",
                         "interpro_source": it["accession"] if ip_src == "wt" else None,
                         "gogpt_source": it["accession"] if go_src == "wt" else None,
                         "subsets": it["subsets"], "specs": it["specs"], "family": it["family"],
                         "label": it["label"], "organism": it["organism"],
                         "organism_id": it["organism_id"], "length": it["length"],
                         "n_interpro": it["n_interpro"], "n_go": it["n_go"]},
                  split="eval")
    res = w.close()
    print(json.dumps(res))
    rows = []
    for it in items.values():
        r = {k: v for k, v in it.items() if k not in ("specs", "family", "label")}
        r.update(specs=json.dumps(it["specs"]), family=json.dumps(it["family"]),
                 label=json.dumps(it["label"]),
                 cluster=(next(iter(it["family"].values())) if it["family"] else it["accession"]))
        rows.append(r)
    df = pd.DataFrame(rows)
    df["split"] = "eval"
    MANIFEST3.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(MANIFEST3)
    (Path(res["out"]) / "_meta" / "READY").write_text("ready\n")
    print(f"[tasks] {len(items)} items x {len(CONDS)} conditions -> {res['out']}; manifest {MANIFEST3}")


def cmd_validate(a):
    """Sample task dirs, parse them with Harbor's own TaskConfig, check nothing leaks."""
    import tomllib
    from harbor.models.task.config import TaskConfig
    root = Path(G.ROOT) / "datasets" / "bm-goprot-cleanfam"
    idx = {json.loads(l)["task_name"]: json.loads(l) for l in open(root / "_meta" / "index.jsonl")}
    payload = {json.loads(l)["handle"]: json.loads(l) for l in open(root / "_meta" / "payload.jsonl")}
    rng = random.Random(0)
    bad, n = [], 0
    ALLOWED = {"protein", "organism", "interpro", "gogpt"}
    for cond in CONDS:
        names = sorted(p.name for p in (root / cond).iterdir() if p.is_dir())
        for name in rng.sample(names, min(a.n, len(names))):
            d = root / cond / name
            row = idx[name]
            gold = set(row["gold"]["terms"])
            cfg = TaskConfig.model_validate(tomllib.loads((d / "task.toml").read_text()))
            toml = tomllib.loads((d / "task.toml").read_text())
            inp = json.loads((d / "environment" / "inputs.json").read_text())
            instr = (d / "instruction.md").read_text()
            visible = json.dumps(inp) + instr.replace("GO:0000000", "")
            visible_data = json.dumps(inp)
            h = inp.get("protein", "")
            seq = payload.get(h, {}).get("sequence", "")

            def bad_if(c, msg):
                if c:
                    bad.append((cond, name, msg))
            bad_if(cfg.environment.workdir != "/task", "workdir is not /task")
            bad_if(cfg.verifier.environment_mode.value != "shared", "verifier not shared")
            bad_if(not cfg.environment.docker_image.endswith(".sif"), "docker_image is not a .sif")
            bad_if(set(inp) - ALLOWED != set(), f"unexpected input keys {sorted(set(inp) - ALLOWED)}")
            bad_if(not h.startswith("<PROT:"), "protein input is not a handle")
            bad_if(h not in payload, "handle missing from _meta/payload.jsonl")
            bad_if(bool(seq) and seq[:40] in visible, "the amino-acid sequence is agent-visible")
            bad_if(sorted(p.name for p in (d / "environment").iterdir()) != ["inputs.json"],
                   "extra files in environment/")
            bad_if(not (d / "tests" / "gold.json").exists(), "no tests/gold.json")
            bad_if(cond.startswith("no_gogpt") and "GO:" in visible_data,
                   "a GO id is in inputs.json of a no_gogpt condition")
            leak = sorted(t for t in gold if t in visible)
            bad_if(bool(leak) and cond.startswith("no_gogpt"), f"gold terms visible: {leak[:3]}")
            bad_if(not cond.startswith("no_gogpt") and "gogpt" not in inp,
                   "a wt-text condition is missing its gogpt input")
            # the readout term of the property must never be in the agent-visible InterPro text
            for spec in (row.get("specs") or {}).values():
                for t in (spec.get("require") or []) + (spec.get("forbid") or []):
                    bad_if(t in json.dumps(inp.get("interpro", "")), f"readout term {t} in interpro text")
            blob = json.dumps(toml["metadata"]) + name
            bad_if(row["accession"] in blob or cond in blob,
                   "accession or condition in the task name/metadata")
            bad_if(any(t in blob for t in gold), "gold term in the task name/metadata")
            bad_if("shuf" in json.dumps(inp).lower(), "the word 'shuf' appears in inputs")
            n += 1
    print(f"[validate] parsed {n} sampled tasks across {len(CONDS)} conditions; {len(bad)} problems")
    for b in bad[:25]:
        print("  ", b)
    assert not bad, f"{len(bad)} contract problems"


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("index")
    s = sub.add_parser("pairs")
    s.add_argument("--pos_tier", choices=["curated", "all"], default="all",
                   help="evidence tier for the positive's readout GO term; 'all' is BioMirage's own "
                        "choice (pairs.py reads UniProt's full go_id field)")
    s.add_argument("--neg_tier", choices=["curated", "all"], default="all")
    s.add_argument("--seed", type=int, default=0)
    sub.add_parser("union")
    sub.add_parser("hydrate")
    sub.add_parser("train_seqs")
    s = sub.add_parser("train_emb")
    s.add_argument("--shard", default="")
    s.add_argument("--out_tag", default="")
    s = sub.add_parser("interpro")
    s.add_argument("--workers", type=int, default=6)
    sub.add_parser("jobs")
    s = sub.add_parser("features")
    s.add_argument("--what", nargs="+", default=["gogpt", "esm3"])
    s.add_argument("--shard", default="")
    s.add_argument("--batch", type=int, default=16)
    s.add_argument("--exact", action="store_true")
    s.add_argument("--reverse", action="store_true")
    s.add_argument("--out_tag", default="")
    s = sub.add_parser("tasks")
    s.add_argument("--overwrite", action="store_true")
    s = sub.add_parser("validate")
    s.add_argument("--n", type=int, default=6)
    a = ap.parse_args(argv)
    {"index": cmd_index, "pairs": cmd_pairs, "hydrate": cmd_hydrate, "interpro": cmd_interpro,
     "jobs": cmd_jobs, "features": cmd_features, "tasks": cmd_tasks, "validate": cmd_validate,
     "train_seqs": cmd_train_seqs, "train_emb": cmd_train_emb, "union": cmd_union}[a.cmd](a)


if __name__ == "__main__":
    main()
