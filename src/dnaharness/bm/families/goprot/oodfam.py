"""bm-goprot OOD-family axis: BioReason-Pro on InterPro families absent from its post-training data.

The family's only out-of-distribution split so far is the 325-protein temporal holdout, where the joint
probe does not beat the model. This module builds a *family-novelty* split instead, and a matched
in-distribution control, so the "unused ESM3 signal" gap can be measured where the text channel cannot
have been memorised.

Novelty is defined against the released post-training protein sets (option (a) of the plan):
  wanglab/bioreason-pro-sft-reasoning-data (124,367 rows)  +  wanglab/bioreason-pro-rl-reasoning-data
  (9,197 rows), both public, both carrying `protein_id` and `interpro_ids`.
T = every InterPro accession named by any training row; A = every training accession.

  ood   reviewed (SwissProt) non-human proteins, 120-1,024 aa, >=1 InterPro entry, >=1 curated GO term,
        accession not in A, and NO InterPro entry in T                 -> family-novel by construction
  ctrl  the same filters, but EVERY InterPro entry in T, matched 1:1 to the ood items on curated-GO count
        and sequence length (organism/taxonomic division preferred)    -> in-distribution control

Subcommands (R = $DNAH_ROOT, FAM2 = R/bm/goprot-oodfam):

    train_set   parse the two training parquets -> FAM2/train_{accessions,interpro}.txt + train_meta.json
    candidates  parse uniprot_sprot.dat.gz (same release as build_data) -> FAM2/candidates.jsonl,
                FAM2/human_families.json (InterPro + Pfam clans of the reviewed human proteome)
    select      novelty split + 1:1 matching -> FAM2/{ood,ctrl}_eval.jsonl + select_meta.json
    interpro    InterPro API by accession (BioMirage sources/interpro.py) -> FAM2/interpro_by_accession.json
    jobs        FAM2/feature_jobs.jsonl
    features    GPU: ESM3 layer 37 + GO-GPT, reusing families/goprot/features.py, writing into the
                family's shared emb/ and gogpt/ caches (keyed by sequence hash, so nothing is overwritten)
    tasks       manifest.parquet + Harbor tasks in R/datasets/bm-goprot-oodfam (TaskWriter), conditions
                wt / shuf_esm3 / no_gogpt / no_gogpt_shuf_esm3, identical contract to tasks.py
    score       cafaeval IA-weighted F_max per subset x condition with protein-bootstrap CIs, plus the
                naive / ESM3-kNN / InterPro2GO / GO-GPT-alone references on the same items
    probes      text / ESM3 / joint probes trained on the human proteome, tested on the ood and ctrl items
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

FAM2 = G.FAM.parent / "goprot-oodfam"
RAW2 = FAM2 / "raw"
IPC2 = FAM2 / "interpro_by_accession.json"
MANIFEST2 = FAM2 / "manifest.parquet"
RESULTS2 = G.RESULTS / "oodfam"
SPROT = RAW2 / "uniprot" / "uniprot_sprot.dat.gz"
PFAM_CLANS = RAW2 / "pfam" / "Pfam-A.clans.tsv.gz"
TRAIN_SRC = {"sft": RAW2 / "hf_sft_reasoning", "rl": RAW2 / "hf_rl_reasoning"}
CONDS = ["wt", "shuf_esm3", "no_gogpt", "no_gogpt_shuf_esm3"]
SUBSETS = ["ood", "ctrl"]
# build_data.cmd_proteome's label filter (BioMirage goa.CAFA_EVIDENCE); the GAF exists for human only, so
# for other organisms the same evidence codes are read off the entry's GO cross-references.
CURATED = frozenset({"EXP", "IDA", "IPI", "IMP", "IGI", "IEP", "TAS", "IC"})
ACC_RE = re.compile(r"^[OPQ][0-9][A-Z0-9]{3}[0-9]$|^[A-NR-Z][0-9][A-Z][A-Z0-9]{2}[0-9]$"
                    r"|^[A-NR-Z][0-9][A-Z][A-Z0-9]{2}[0-9][A-Z][A-Z0-9]{2}[0-9]$")
N_TARGET = 800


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
    print(f"[oodfam] {len(rows)} rows -> {p}", flush=True)


# --------------------------------------------------------------------------------------- (1) train set
def cmd_train_set(a):
    """Accessions and InterPro families of the released post-training data."""
    import pyarrow.parquet as pq
    accs, fams, per = set(), set(), {}
    orgs = Counter()
    for tag, d in TRAIN_SRC.items():
        files = sorted(d.glob("*.parquet"))
        if not files:
            raise SystemExit(f"no parquet in {d}")
        na, nf, nrow = set(), set(), 0
        for p in files:
            t = pq.read_table(p, columns=["protein_id", "organism", "interpro_ids"])
            for pid, org, ipr in zip(t.column("protein_id").to_pylist(), t.column("organism").to_pylist(),
                                     t.column("interpro_ids").to_pylist()):
                nrow += 1
                if pid:
                    na.add(str(pid).strip())
                orgs[org or ""] += 1
                for x in (ipr or []):
                    if x:
                        nf.add(str(x).strip().upper())
        per[tag] = {"files": [p.name for p in files], "n_rows": nrow, "n_accessions": len(na),
                    "n_interpro": len(nf)}
        accs |= na
        fams |= nf
        print(f"[train_set] {tag}: {nrow} rows, {len(na)} accessions, {len(nf)} InterPro entries", flush=True)
    bad = sorted(x for x in accs if not ACC_RE.match(x))
    FAM2.mkdir(parents=True, exist_ok=True)
    (FAM2 / "train_accessions.txt").write_text("\n".join(sorted(accs)) + "\n")
    (FAM2 / "train_interpro.txt").write_text("\n".join(sorted(fams)) + "\n")
    meta = {"sources": {"sft": "wanglab/bioreason-pro-sft-reasoning-data",
                        "rl": "wanglab/bioreason-pro-rl-reasoning-data"},
            "per_source": per, "n_accessions": len(accs), "n_interpro_families": len(fams),
            "n_organisms": len(orgs), "n_malformed_accessions": len(bad),
            "malformed_examples": bad[:20], "top_organisms": orgs.most_common(15)}
    json.dump(meta, open(FAM2 / "train_meta.json", "w"), indent=1)
    print(f"[train_set] union: {len(accs)} accessions, {len(fams)} InterPro families, "
          f"{len(orgs)} organisms ({len(bad)} malformed accessions)", flush=True)


# ------------------------------------------------------------------------------------- (2) candidates
def iter_sprot(path=SPROT):
    """Stream UniProtKB/Swiss-Prot flat-file entries (the fields this study needs)."""
    cur = None
    with gzip.open(path, "rt", errors="replace") as fh:
        for line in fh:
            tag, rest = line[:2], line[5:].rstrip("\n")
            if tag == "ID":
                f = rest.split()
                cur = {"entry_name": f[0] if f else "", "accession": "", "organism": [], "lineage": [],
                       "taxon_id": 0, "name": "", "go": [], "interpro": [], "pfam": [], "seq": [],
                       "length": int(f[-2]) if len(f) >= 2 and f[-2].isdigit() else 0, "date": "",
                       "in_sq": False}
            elif cur is None:
                continue
            elif tag == "AC":
                if not cur["accession"]:
                    cur["accession"] = rest.split(";")[0].strip()
            elif tag == "DT":
                if not cur["date"] and "integrated into" in rest:
                    cur["date"] = rest.split(",")[0].strip()
            elif tag == "DE":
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
                    cur["go"].append((f[1], f[2], f[3].split(":")[0]))     # (GO id, 'C:name', evidence)
                elif f[0] == "InterPro" and len(f) >= 2:
                    cur["interpro"].append(f[1].upper())
                elif f[0] == "Pfam" and len(f) >= 2:
                    cur["pfam"].append(f[1].upper())
            elif tag == "SQ":
                cur["in_sq"] = True
            elif tag == "//":
                cur["sequence"] = "".join(cur["seq"])
                cur["organism"] = " ".join(cur["organism"]).rstrip(".")
                yield cur
                cur = None
            elif tag == "  " and cur["in_sq"]:
                cur["seq"].append(rest.replace(" ", ""))


def _pfam_clans():
    clan = {}
    if PFAM_CLANS.exists():
        with gzip.open(PFAM_CLANS, "rt", errors="replace") as fh:
            for l in fh:
                f = l.rstrip("\n").split("\t")
                if len(f) >= 2 and f[0].startswith("PF") and f[1].startswith("CL"):
                    clan[f[0].upper()] = f[1].upper()
    return clan


def cmd_candidates(a):
    """One pass over SwissProt: eligible non-human candidates + the human proteome's families/clans."""
    clan = _pfam_clans()
    cand, n, drop = [], 0, Counter()
    hs_ipr, hs_clan, hs_pfam, n_hs = set(), set(), set(), 0
    for e in iter_sprot():
        n += 1
        if n % 100000 == 0:
            print(f"[candidates] {n} entries, {len(cand)} kept", flush=True)
        if e["taxon_id"] == 9606:
            n_hs += 1
            hs_ipr |= set(e["interpro"])
            hs_pfam |= set(e["pfam"])
            hs_clan |= {clan[p] for p in e["pfam"] if p in clan}
            continue
        seq = e["sequence"]
        if not e["accession"] or not seq:
            drop["no_sequence"] += 1
            continue
        if not (G.LEN_MIN <= len(seq) <= G.LEN_MAX):
            drop["length"] += 1
            continue
        if not e["interpro"]:
            drop["no_interpro"] += 1
            continue
        go_cur = sorted({g for g, _, ev in e["go"] if ev in CURATED})
        if not go_cur:
            drop["no_curated_go"] += 1
            continue
        cand.append({"accession": e["accession"], "entry_name": e["entry_name"], "sequence": seq,
                     "length": len(seq), "organism": e["organism"], "organism_id": e["taxon_id"],
                     "protein_name": e["name"], "lineage": e["lineage"][:4],
                     "date_integrated": e["date"], "go_terms": go_cur,
                     "go_noiea": sorted({g for g, _, ev in e["go"] if ev != "IEA"}),
                     "uniprot_interpro": sorted(set(e["interpro"])),
                     "pfam": sorted(set(e["pfam"])),
                     "pfam_clans": sorted({clan[p] for p in e["pfam"] if p in clan})})
    cand.sort(key=lambda d: d["accession"])
    _write_jsonl(cand, FAM2 / "candidates.jsonl")
    json.dump({"interpro": sorted(hs_ipr), "pfam": sorted(hs_pfam), "clans": sorted(hs_clan),
               "n_human_entries": n_hs},
              open(FAM2 / "human_families.json", "w"))
    meta = {"source": str(SPROT), "n_entries": n, "n_human_entries": n_hs, "n_candidates": len(cand),
            "dropped": dict(drop), "evidence_codes": sorted(CURATED),
            "len_window": [G.LEN_MIN, G.LEN_MAX], "n_pfam_clans_mapped": len(clan),
            "human_interpro": len(hs_ipr), "human_pfam_clans": len(hs_clan)}
    json.dump(meta, open(FAM2 / "candidates_meta.json", "w"), indent=1)
    print(f"[candidates] {n} SwissProt entries -> {len(cand)} eligible non-human candidates; "
          f"dropped {dict(drop)}", flush=True)


# ----------------------------------------------------------------------------------------- (3) select
def _division(lin):
    """Coarse taxonomic division used for the matched control (first informative lineage ranks)."""
    if not lin:
        return "?"
    d = lin[0]
    if d == "Eukaryota" and len(lin) > 1:
        return f"Eukaryota/{lin[1]}"
    return d


def _pools(a):
    """Candidates split by novelty of their InterPro family set against the training families.

    phase 'pool': families are UniProt's InterPro cross-references only (no API call needed yet).
    phase 'final': the family set is the union of those and the InterPro API entries that go into the
    model's prompt, so a protein the API annotates with a trained family is not called novel.
    """
    import pandas as pd
    train_acc = set((FAM2 / "train_accessions.txt").read_text().split())
    train_fam = set((FAM2 / "train_interpro.txt").read_text().split())
    used = set(pd.read_parquet(G.MANIFEST).accession)
    hum = json.load(open(FAM2 / "human_families.json"))
    hs_ipr, hs_clan = set(hum["interpro"]), set(hum["clans"])
    api = json.load(open(IPC2)) if (a.phase == "final" and IPC2.exists()) else {}
    cand = [c for c in _jsonl(FAM2 / "candidates.jsonl")
            if c["accession"] not in train_acc and c["accession"] not in used]
    print(f"[select] {len(cand)} candidates after dropping training and already-evaluated accessions "
          f"(phase {a.phase}, {len(api)} InterPro-API records)", flush=True)
    ood_c, ctrl_c, n_mixed, n_noapi = [], [], 0, 0
    for c in cand:
        acc = c["accession"]
        if a.phase == "final" and acc not in api:
            n_noapi += 1
            continue
        ipr_api = sorted({e["interpro_id"] for e in api.get(acc, [])})
        f = set(c["uniprot_interpro"]) | set(ipr_api)
        c["interpro_api"] = ipr_api
        c["n_interpro"] = len(ipr_api)       # entries in the prompt's InterPro block
        c["family_set"] = sorted(f)
        c["n_go"] = len(c["go_terms"])
        c["division"] = _division(c["lineage"])
        c["shares_human_family"] = bool(f & hs_ipr)
        c["shares_human_clan"] = bool(set(c["pfam_clans"]) & hs_clan)
        c["frac_families_trained"] = round(len(f & train_fam) / max(len(f), 1), 4)
        if not f:
            n_mixed += 1
        elif not (f & train_fam):
            ood_c.append(c)
        elif f <= train_fam:
            ctrl_c.append(c)
        else:
            n_mixed += 1
    print(f"[select] family-novel {len(ood_c)}, fully in-distribution {len(ctrl_c)}, mixed/dropped "
          f"{n_mixed}, no API record {n_noapi}", flush=True)
    return ood_c, ctrl_c, n_mixed, len(cand), len(train_acc), len(train_fam)


def cmd_pools(a):
    """Phase 1: the uncapped novelty pools, so the InterPro API is fetched for everything it may need."""
    a.phase = "pool"
    ood_c, ctrl_c, *_ = _pools(a)
    _write_jsonl(sorted(ood_c, key=lambda c: c["accession"]), FAM2 / "ood_pool.jsonl")
    _write_jsonl(sorted(ctrl_c, key=lambda c: c["accession"]), FAM2 / "ctrl_pool.jsonl")


def _match_quality(ood, ctrl):
    """Per-pair differences between an ood item and its control (what the control is meant to equalise)."""
    o = {c["accession"]: c for c in ood}
    rel, dip, dgo, same_org, same_div = [], [], [], 0, 0
    for c in ctrl:
        t = o.get(c["matched_to"])
        if t is None:
            continue
        rel.append(abs(c["length"] - t["length"]) / max(t["length"], 1))
        dip.append(c["n_interpro"] - t["n_interpro"])
        dgo.append(c["n_go"] - t["n_go"])
        same_org += c["organism_id"] == t["organism_id"]
        same_div += c["division"] == t["division"]
    rel.sort()
    n = max(len(rel), 1)
    return {"n_pairs": len(rel), "same_organism": same_org, "same_division": same_div,
            "rel_length_diff_median": round(rel[len(rel) // 2], 4) if rel else None,
            "rel_length_diff_mean": round(sum(rel) / n, 4),
            "rel_length_diff_p90": round(rel[int(0.9 * (len(rel) - 1))], 4) if rel else None,
            "n_go_diff": sorted(Counter(dgo).items()),
            "n_interpro_diff": sorted(Counter(dip).items())}


def cmd_select(a):
    a.phase = "final"
    ood_c, ctrl_c, n_mixed, n_cand, n_tacc, n_tfam = _pools(a)
    if a.require_clan_novel:
        before = len(ood_c)
        ood_c = [c for c in ood_c if not c["shares_human_clan"] and not c["shares_human_family"]]
        print(f"[select] clan/human-family filter on the ood pool: {before} -> {len(ood_c)}", flush=True)
    train_fam = set((FAM2 / "train_interpro.txt").read_text().split())
    rng = random.Random(G.SEED + 7)

    def pick(pool, n, max_per_fam, max_per_org):
        pool = sorted(pool, key=lambda d: d["accession"])
        rng.shuffle(pool)
        per_fam, per_org, out = Counter(), Counter(), []
        for c in pool:
            key = c["family_set"][0]
            if per_fam[key] >= max_per_fam or per_org[c["organism_id"]] >= max_per_org:
                continue
            per_fam[key] += 1
            per_org[c["organism_id"]] += 1
            out.append(c)
            if len(out) >= n:
                break
        return out
    ood = pick(ood_c, a.n, a.max_per_family, a.max_per_organism)
    # 1:1 matched control. Curated-GO count is matched exactly where possible (then +-1, +-3); inside that
    # band a cost picks the candidate closest on InterPro-entry count (the amount of prompt text, which is
    # intrinsically lower for novel families), then on log length, with a preference for the same organism
    # and the same taxonomic division.
    import math
    by_go, by_div = defaultdict(list), defaultdict(list)
    for c in ctrl_c:
        by_go[c["n_go"]].append(c)
        by_div[(c["division"], c["n_go"])].append(c)
    for d in (by_go, by_div):
        for v in d.values():
            v.sort(key=lambda c: c["accession"])
    taken, ctrl, per_fam, per_org, tiers = set(), [], Counter(), Counter(), Counter()

    def cost(c, t):
        return (a.w_interpro * abs(min(c["n_interpro"], 8) - min(t["n_interpro"], 8))
                + a.w_length * abs(math.log(max(c["length"], 1) / max(t["length"], 1)))
                + (0.0 if c["organism_id"] == t["organism_id"] else a.w_organism))

    def best(cands, t):
        ok = [c for c in cands if c["accession"] not in taken
              and per_fam[c["family_set"][0]] < a.max_per_family
              and per_org[c["organism_id"]] < a.max_per_organism]
        return min(ok, key=lambda c: (cost(c, t), c["accession"])) if ok else None
    # most constrained first: the fewest control candidates in the item's (n_go, InterPro-count) cell
    cell = Counter((c["n_go"], min(c["n_interpro"], 8)) for c in ctrl_c)
    for c in sorted(ood, key=lambda d: (cell[(d["n_go"], min(d["n_interpro"], 8))], d["accession"])):
        hit, tier = None, ""
        for tier, cands in (("division+n_go", by_div.get((c["division"], c["n_go"]), [])),
                            ("n_go", by_go.get(c["n_go"], [])),
                            ("n_go+-1", by_go.get(c["n_go"] - 1, []) + by_go.get(c["n_go"] + 1, [])),
                            ("n_go+-3", sum((by_go.get(c["n_go"] + k, []) for k in (-3, -2, 2, 3)), []))):
            hit = best(cands, c)
            if hit is not None:
                break
        if hit is None:
            tiers["unmatched"] += 1
            continue
        taken.add(hit["accession"])
        per_fam[hit["family_set"][0]] += 1
        per_org[hit["organism_id"]] += 1
        same = "organism" if hit["organism_id"] == c["organism_id"] else (
            "division" if hit["division"] == c["division"] else "other")
        hit = dict(hit, matched_to=c["accession"], match_tier=f"{tier}|{same}")
        ctrl.append(hit)
        tiers[f"{tier}|{same}"] += 1
    ood = [c for c in ood if c["accession"] in {x["matched_to"] for x in ctrl}] if a.drop_unmatched else ood
    ood.sort(key=lambda d: d["accession"])
    ctrl.sort(key=lambda d: d["accession"])
    _write_jsonl(ood, FAM2 / "ood_eval.jsonl")
    _write_jsonl(ctrl, FAM2 / "ctrl_eval.jsonl")

    def desc(rows):
        ln = sorted(r["length"] for r in rows)
        ng = sorted(r["n_go"] for r in rows)
        return {"n": len(rows), "n_organisms": len({r["organism_id"] for r in rows}),
                "n_first_families": len({r["family_set"][0] for r in rows}),
                "n_families": len({f for r in rows for f in r["family_set"]}),
                "mean_n_families": round(sum(len(r["family_set"]) for r in rows) / max(len(rows), 1), 2),
                "mean_frac_families_trained": round(
                    sum(r["frac_families_trained"] for r in rows) / max(len(rows), 1), 4),
                "median_length": ln[len(ln) // 2] if ln else 0,
                "mean_length": round(sum(ln) / max(len(ln), 1), 1),
                "median_n_go": ng[len(ng) // 2] if ng else 0,
                "mean_n_go": round(sum(ng) / max(len(ng), 1), 2),
                "mean_n_interpro_entries": round(sum(r["n_interpro"] for r in rows) / max(len(rows), 1), 2),
                "n_interpro_entries_hist": sorted(Counter(min(r["n_interpro"], 6) for r in rows).items()),
                "divisions": Counter(r["division"] for r in rows).most_common(8),
                "top_organisms": Counter(r["organism"] for r in rows).most_common(8),
                "share_interpro_with_human_proteome": round(
                    sum(r["shares_human_family"] for r in rows) / max(len(rows), 1), 4),
                "share_pfam_clan_with_human_proteome": round(
                    sum(r["shares_human_clan"] for r in rows) / max(len(rows), 1), 4)}
    meta = {"definition": "option (a): novelty vs the released SFT+RL post-training protein sets",
            "family_set": "UniProt InterPro cross-references + InterPro API entries (the prompt's text)",
            "n_training_accessions": n_tacc, "n_training_families": n_tfam,
            "n_candidates_total": n_cand, "n_family_novel_pool": len(ood_c),
            "n_in_distribution_pool": len(ctrl_c), "n_mixed_dropped": n_mixed,
            "caps": {"max_per_family": a.max_per_family, "max_per_organism": a.max_per_organism},
            "match_weights": {"interpro": a.w_interpro, "length": a.w_length, "organism": a.w_organism,
                              "division": a.w_division},
            "match_tiers": dict(tiers), "match_quality": _match_quality(ood, ctrl),
            "ood": desc(ood), "ctrl": desc(ctrl)}
    json.dump(meta, open(FAM2 / "select_meta.json", "w"), indent=1)
    print(json.dumps(meta, indent=1)[:4000], flush=True)


# --------------------------------------------------------------------------------------- (4) interpro
def cmd_interpro(a):
    import time
    from concurrent.futures import ThreadPoolExecutor
    from input_use.modalities.protein.sources import interpro as ipr
    files = [f for f in (a.files or ["ood_pool.jsonl", "ctrl_pool.jsonl"]) if (FAM2 / f).exists()]
    accs = [r["accession"] for f in files for r in _jsonl(FAM2 / f)]
    accs = list(dict.fromkeys(accs))
    cache = json.load(open(IPC2)) if IPC2.exists() else {}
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
        tmp = str(IPC2) + ".tmp"
        json.dump(cache, open(tmp, "w"))
        Path(tmp).replace(IPC2)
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
    n_empty = sum(1 for a_ in accs if not cache.get(a_))
    print(f"[interpro] done: {len(cache)} cached, {n_fail} failed, {n_empty}/{len(accs)} with no entries",
          flush=True)


# ------------------------------------------------------------------------------------------- (5) jobs
def cmd_shortlist(a):
    """Control candidates worth computing features for: the k best matches of every ood pool item.

    Lets the GPU stage (GO-GPT, ESM3) start while the InterPro API fetch is still running, and leaves
    spares so a candidate rejected by the API-based novelty check can be replaced without new GPU work.
    """
    ood = list(_jsonl(FAM2 / "ood_pool.jsonl"))
    ctrl = list(_jsonl(FAM2 / "ctrl_pool.jsonl"))
    by_org, by_div, by_go = defaultdict(list), defaultdict(list), defaultdict(list)
    for c in ctrl:
        by_org[(c["organism_id"], c["n_go"])].append(c)
        by_div[(c["division"], c["n_go"])].append(c)
        by_go[c["n_go"]].append(c)
    out, seen = [], set()
    for c in ood:
        got = 0
        for cands in (by_org.get((c["organism_id"], c["n_go"]), []),
                      by_div.get((c["division"], c["n_go"]), []),
                      by_go.get(c["n_go"], []),
                      by_go.get(c["n_go"] - 1, []) + by_go.get(c["n_go"] + 1, [])):
            for x in sorted(cands, key=lambda x: (abs(x["length"] - c["length"]) / c["length"], x["accession"])):
                if x["accession"] in seen:
                    continue
                seen.add(x["accession"])
                out.append(x)
                got += 1
                if got >= a.k:
                    break
            if got >= a.k:
                break
    _write_jsonl(out, FAM2 / "shortlist.jsonl")


def cmd_jobs(a):
    seen, jobs = set(), []
    for f in (a.files or ["ood_eval.jsonl", "ctrl_eval.jsonl"]):
        for r in _jsonl(FAM2 / f):
            k = G.seq_key(r["sequence"], r["organism"])
            if k not in seen:
                seen.add(k)
                jobs.append({"sequence": r["sequence"], "organism": r["organism"], "tag": "oodfam"})
    _write_jsonl(jobs, FAM2 / "feature_jobs.jsonl")


def cmd_features(a):
    """ESM3 + GO-GPT with the family's own GPU code (features.py), writing into the shared caches."""
    from dnaharness.bm.families.goprot import features as F
    jobs = list(_jsonl(FAM2 / "feature_jobs.jsonl"))
    if a.shard:
        i, n = (int(x) for x in a.shard.split("/"))
        jobs = jobs[i::n]
    # The output file must be unique per worker: two jobs appending to one file over NFS clobber each
    # other's records (seen on 2026-11-27: two arrays with the same NSHARD produced the same tag and
    # ~235 computed records were lost). SLURM_JOB_ID keeps concurrent jobs apart.
    import os
    tag = (a.shard.replace("/", "of") if a.shard else "all")
    tag += "_" + (a.out_tag or os.environ.get("SLURM_JOB_ID", str(os.getpid())))
    (G.FAM / "gogpt").mkdir(parents=True, exist_ok=True)
    G.EMB.mkdir(parents=True, exist_ok=True)
    if "gogpt" in a.what:
        out = G.FAM / "gogpt" / f"gogpt_oodfam_{tag}.jsonl"
        if a.exact:
            F.run_gogpt(jobs, out)
        else:
            F.run_gogpt_claim(jobs, out, batch=a.batch, reverse=a.reverse)
    if "esm3" in a.what:
        F.run_esm3(jobs, G.EMB / f"esm3_oodfam_{tag}.npz")


# ------------------------------------------------------------------------------------------ (6) tasks
def build_items():
    from input_use.modalities.protein import interventions as I
    from input_use.modalities.protein.sources import interpro as ipr
    ip_cache = json.load(open(IPC2))
    items = {}
    for f, subset in (("ood_eval.jsonl", "ood"), ("ctrl_eval.jsonl", "ctrl")):
        for r in _jsonl(FAM2 / f):
            acc = r["accession"]
            ents = ip_cache.get(acc, [])
            items[acc] = {
                "item_id": acc, "accession": acc, "sequence": r["sequence"], "organism": r["organism"],
                "protein_name": r["protein_name"], "length": r["length"], "gold_terms": r["go_terms"],
                "gold_source": "UniProt GO cross-references, curated evidence (EXP,IDA,IPI,IMP,IGI,IEP,TAS,IC)",
                "subsets": [subset], "interpro_text": ipr.format_entries(ents, type_mode="unknown"),
                "interpro_ids": sorted({e["interpro_id"] for e in ents}), "n_interpro": len(ents),
                "uniprot_interpro": r["uniprot_interpro"], "shuf_sequence": I.scramble(r["sequence"], seed=0).sequence,
                "organism_id": r["organism_id"], "division": r["division"], "n_go": r["n_go"],
                "pfam_clans": r["pfam_clans"], "shares_human_family": r["shares_human_family"],
                "shares_human_clan": r["shares_human_clan"], "date_integrated": r["date_integrated"],
                "matched_to": r.get("matched_to", ""), "match_tier": r.get("match_tier", "")}
    return items


def cmd_tasks(a):
    import pandas as pd
    from dnaharness.bm.harbor import TaskWriter
    from dnaharness.bm.families.goprot import tasks as T
    gg = T.load_gogpt()
    items = build_items()
    missing = [i for i in items.values() if G.seq_key(i["sequence"], i["organism"]) not in gg]
    if missing:
        raise SystemExit(f"{len(missing)} items lack GO-GPT output (first {missing[0]['accession']}); run features")
    for it in items.values():
        g = gg[G.seq_key(it["sequence"], it["organism"])]
        it["gogpt_text"] = g["text"]
        it["gogpt_terms"] = sorted({t for v in (g.get("terms") or {}).values() for t in v})
    w = TaskWriter("goprot-oodfam", access="eval", overwrite=a.overwrite)
    import hashlib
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
                         "subsets": it["subsets"], "organism": it["organism"],
                         "organism_id": it["organism_id"], "division": it["division"],
                         "length": it["length"], "n_interpro": it["n_interpro"], "n_go": it["n_go"],
                         "matched_to": it["matched_to"], "match_tier": it["match_tier"]},
                  split="eval")
    res = w.close()
    print(json.dumps(res))
    rows = []
    for it in items.values():
        rows.append({k: v for k, v in it.items()})
    df = pd.DataFrame(rows)
    df["split"] = "eval"
    df.to_parquet(MANIFEST2)
    (Path(res["out"]) / "_meta" / "READY").write_text("ready\n")
    print(f"[tasks] {len(items)} items x {len(CONDS)} conditions -> {res['out']}; manifest {MANIFEST2}")


def cmd_sources(a):
    """results/bm/goprot/oodfam/sources.json: every id, revision and snapshot this axis rests on."""
    import datetime
    import pandas as pd
    meta = lambda f: json.load(open(FAM2 / f)) if (FAM2 / f).exists() else None
    stamp = lambda p: (datetime.datetime.utcfromtimestamp(p.stat().st_mtime).isoformat() + "Z"
                       if p.exists() else None)
    tr = set((FAM2 / "train_accessions.txt").read_text().split()) if (FAM2 / "train_accessions.txt").exists() else set()
    hum = [json.loads(l)["accession"] for l in open(G.FAM / "proteome_all.jsonl")]
    old = pd.read_parquet(G.MANIFEST)
    out = {
        "post_training_protein_set": {
            "sft": {"hf": "wanglab/bioreason-pro-sft-reasoning-data",
                    "revision": "2cab301d674487c4d8536aff4353f2df3c5f8235",
                    "rows": "117,002 train + 7,365 validation", "gated": False},
            "rl": {"hf": "wanglab/bioreason-pro-rl-reasoning-data",
                   "revision": "4afefce8a57f1c4af696bd3c02f8a7cf911d6626", "rows": "9,197 train",
                   "gated": False, "note": "named as the training data on the bioreason-pro-rl model card"},
            "not_used": {"hf": "wanglab/cafa5", "gated": "manual",
                         "note": "holds the experiment_data_* configs; access was never requested and no "
                                 "token was used, so novelty rests on the two public reasoning-data repos"},
            "union": meta("train_meta.json"),
        },
        "candidate_source": {"file": str(SPROT), "downloaded": stamp(SPROT),
                             "url": "https://ftp.uniprot.org/pub/databases/uniprot/current_release/"
                                    "knowledgebase/complete/uniprot_sprot.dat.gz",
                             "last_modified_upstream": "2026-11-04 (UniProt release 2026_04, the release "
                                                       "build_data.py used for the human proteome)",
                             **(meta("candidates_meta.json") or {})},
        "pfam_clans": {"file": str(PFAM_CLANS), "downloaded": stamp(PFAM_CLANS),
                       "url": "https://ftp.ebi.ac.uk/pub/databases/Pfam/current_release/Pfam-A.clans.tsv.gz",
                       "last_modified_upstream": "2026-09-18"},
        "interpro": {"api": "https://www.ebi.ac.uk/interpro/api/entry/InterPro/protein/uniprot/<acc>/",
                     "cache": str(IPC2), "n_accessions": len(json.load(open(IPC2))) if IPC2.exists() else 0,
                     "interpro2go": str(G.RAW / "interpro2go")},
        "go": {"obo": str(G.GO_OBO), "ia_weights": str(G.IA),
               "note": "IA weights stay the human-GOA weights the family uses throughout"},
        "selection": meta("select_meta.json"),
        "training_overlap_of_existing_sets": {
            "human_proteome_pool": {"n": len(hum), "in_post_training": sum(a in tr for a in hum)},
            "study_eval_items": {"n": len(old), "in_post_training": int(sum(a in tr for a in old.accession))},
            "temporal_holdout": {
                "n": sum(1 for _ in open(G.FAM / "holdout_eval.jsonl")),
                "in_post_training": sum(json.loads(l)["accession"] in tr
                                        for l in open(G.FAM / "holdout_eval.jsonl"))},
        },
    }
    RESULTS2.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(RESULTS2 / "sources.json", "w"), indent=1)
    print(json.dumps(out["training_overlap_of_existing_sets"], indent=1))
    print(f"-> {RESULTS2 / 'sources.json'}")


def cmd_validate(a):
    """Sample a few task dirs and parse them with Harbor's own TaskConfig; check nothing leaks."""
    import tomllib
    from harbor.models.task.config import TaskConfig
    root = Path(G.ROOT) / "datasets" / "bm-goprot-oodfam"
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
            # the instruction tells the agent to write "GO identifiers (`GO:0000000`)" in every condition,
            # so that one placeholder is not a leak; everything else agent-visible is checked.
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
            blob = json.dumps(toml["metadata"]) + name
            bad_if(row["accession"] in blob or cond in blob, "accession or condition in the task name/metadata")
            bad_if(any(t in blob for t in gold), "gold term in the task name/metadata")
            # the same sequence under different conditions must not reveal which condition it is
            bad_if("shuf" in json.dumps(inp).lower(), "the word 'shuf' appears in inputs")
            n += 1
    print(f"[validate] parsed {n} sampled tasks across {len(CONDS)} conditions; {len(bad)} problems")
    for b in bad[:25]:
        print("  ", b)
    assert not bad, f"{len(bad)} contract problems"


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("train_set")
    sub.add_parser("candidates")
    sub.add_parser("pools")
    s = sub.add_parser("select")
    s.add_argument("--n", type=int, default=N_TARGET)
    s.add_argument("--max_per_family", type=int, default=3)
    s.add_argument("--max_per_organism", type=int, default=25)
    s.add_argument("--require_clan_novel", action="store_true",
                   help="also require no shared Pfam clan / InterPro entry with the reviewed human proteome")
    s.add_argument("--drop_unmatched", action="store_true", help="keep only ood items that got a control")
    s.add_argument("--w_interpro", type=float, default=1.0, help="matching cost per InterPro entry of difference")
    s.add_argument("--w_length", type=float, default=1.0, help="matching cost per unit |log length ratio|")
    s.add_argument("--w_organism", type=float, default=0.30)
    s.add_argument("--w_division", type=float, default=0.15)
    s = sub.add_parser("interpro")
    s.add_argument("--workers", type=int, default=6)
    s.add_argument("--files", nargs="*", default=None)
    s = sub.add_parser("shortlist")
    s.add_argument("--k", type=int, default=3)
    s = sub.add_parser("jobs")
    s.add_argument("--files", nargs="*", default=None)
    s = sub.add_parser("features")
    s.add_argument("--what", nargs="+", default=["gogpt", "esm3"])
    s.add_argument("--shard", default="")
    s.add_argument("--batch", type=int, default=16)
    s.add_argument("--exact", action="store_true")
    s.add_argument("--reverse", action="store_true")
    s.add_argument("--out_tag", default="", help="suffix keeping concurrent workers' files apart "
                                                 "(default: SLURM_JOB_ID)")
    s = sub.add_parser("tasks")
    s.add_argument("--overwrite", action="store_true")
    sub.add_parser("sources")
    s = sub.add_parser("validate")
    s.add_argument("--n", type=int, default=5)
    a = ap.parse_args(argv)
    {"train_set": cmd_train_set, "candidates": cmd_candidates, "pools": cmd_pools, "select": cmd_select,
     "interpro": cmd_interpro, "shortlist": cmd_shortlist, "jobs": cmd_jobs, "features": cmd_features,
     "tasks": cmd_tasks, "sources": cmd_sources, "validate": cmd_validate}[a.cmd](a)


if __name__ == "__main__":
    main()
