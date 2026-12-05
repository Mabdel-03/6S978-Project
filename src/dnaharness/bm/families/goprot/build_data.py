"""Stage 1 of bm-goprot: build the item sets with BioMirage's own data code.

    python -I -m ... (see slurm/bm/goprot_build.sh)  subcommands:
      proteome   reviewed human proteome with curated GOA labels, 120-1,024 aa (BioMirage A.1.2)
      holdout    reviewed UniProt entries created >= 2026-03-20 with a non-IEA GO term (build_holdout.py)
      pairs      within-family property pairs + GO NOT pairs (pairs.py builders, raw, uncapped)
      cap        BioMirage diversity caps on the raw pairs -> pairs.jsonl
      interpro   InterPro-by-accession for every eval protein (BioMirage sources/interpro.py)
      manifest   one row per eval protein + per conflict item -> manifest.parquet
      ia         information-accretion weights from the GOA snapshot (metrics/make_ia.py)

Every step reuses input_use.* functions; only orchestration and caching live here.
"""
from __future__ import annotations

import argparse
import gzip
import json
import random
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))  # <repo>/src for -I runs
from dnaharness.bm.families.goprot import common as G  # noqa: E402

G.use_bio_mirage()


def _gaf_plain() -> Path:
    if not G.GAF.exists():
        with gzip.open(str(G.GAF) + ".gz", "rb") as fi, open(str(G.GAF) + ".tmp", "wb") as fo:
            shutil.copyfileobj(fi, fo)
        Path(str(G.GAF) + ".tmp").rename(G.GAF)
    return G.GAF


def read_uniprot_tsv(path: Path):
    lines = path.read_text().rstrip("\n").split("\n")
    header = lines[0].split("\t")
    return [dict(zip(header, ln.split("\t"))) for ln in lines[1:]]


# ----------------------------------------------------------------------------------------- proteome
def cmd_proteome(a):
    from input_use.modalities.protein.sources import goa
    ann = goa.load_annotations(_gaf_plain(), taxon="taxon:9606")
    print("[proteome]", goa.summarise(ann))
    gt_all = ann.ground_truth()
    rows = read_uniprot_tsv(G.RAW / "uniprot_human_reviewed.tsv")
    kept, drop_nogo, drop_len = [], 0, 0
    for r in rows:
        acc, seq = r.get("Entry", ""), (r.get("Sequence") or "").strip()
        if not acc or not seq:
            continue
        if acc not in gt_all:
            drop_nogo += 1
            continue
        if not (G.LEN_MIN <= len(seq) <= G.LEN_MAX):
            drop_len += 1
            continue
        kept.append({"accession": acc, "sequence": seq, "organism": r.get("Organism", ""),
                     "protein_name": r.get("Protein names", ""), "length": len(seq),
                     "uniprot_interpro": [x for x in (r.get("InterPro") or "").split(";") if x],
                     "date_created": r.get("Date of creation", ""),
                     "go_terms": sorted(gt_all[acc])})
    kept.sort(key=lambda d: d["accession"])
    print(f"[proteome] {len(rows)} reviewed human entries; dropped {drop_nogo} without curated GO, "
          f"{drop_len} outside [{G.LEN_MIN},{G.LEN_MAX}] -> {len(kept)} eligible (paper: 14,102)")
    out = G.FAM / "proteome_all.jsonl"
    with open(out, "w") as fh:
        for k in kept:
            fh.write(json.dumps(k) + "\n")
    meta = {"gaf_version": ann.gaf_version, "gaf_generated": ann.generated,
            "goa_summary": goa.summarise(ann), "n_eligible": len(kept),
            "n_reviewed_entries": len(rows), "dropped_no_curated_go": drop_nogo, "dropped_length": drop_len}
    json.dump(meta, open(G.FAM / "proteome_meta.json", "w"), indent=1)
    print("->", out)


# ----------------------------------------------------------------------------------------- holdout
def cmd_holdout(a):
    from input_use.modalities.protein import build_holdout as BH
    cache = G.RAW / "holdout_candidates.json"
    if cache.exists():
        ents = json.load(open(cache))
    else:
        ents = BH.fetch_candidates(G.HOLDOUT_CUTOFF, G.LEN_MIN, G.LEN_MAX)
        json.dump(ents, open(cache, "w"))
    print(f"[holdout] {len(ents)} reviewed entries created >= {G.HOLDOUT_CUTOFF}, {G.LEN_MIN}-{G.LEN_MAX} aa")
    kept, drop_nogo = [], 0
    for e in ents:
        acc = e.get("primaryAccession")
        seq = ((e.get("sequence") or {}).get("value") or "").strip()
        if not acc or not seq:
            continue
        go = BH.curated_go(e)
        if not go:
            drop_nogo += 1
            continue
        org = e.get("organism") or {}
        name = ((e.get("proteinDescription") or {}).get("recommendedName") or {}).get("fullName", {}).get("value", "")
        kept.append({"accession": acc, "sequence": seq, "go_terms": sorted(go),
                     "organism": org.get("scientificName", ""), "organism_id": org.get("taxonId", 0),
                     "protein_name": name, "length": len(seq),
                     "date_created": (e.get("entryAudit") or {}).get("firstPublicDate", "")})
    kept.sort(key=lambda d: d["accession"])
    print(f"[holdout] dropped {drop_nogo} without a non-IEA GO term -> {len(kept)} eligible (paper, Aug 2026: 91)")
    # BioReason-Pro's prompt uses UniProt's organism name with the common name in brackets; the
    # holdout builder (and so the paper) uses `scientificName`, which we keep for comparability.
    with open(G.FAM / "holdout_all.jsonl", "w") as fh:
        for k in kept:
            fh.write(json.dumps(k) + "\n")
    orgs = Counter(k["organism"] for k in kept)
    json.dump({"n_candidates": len(ents), "n_dropped_no_curated_go": drop_nogo, "n_eligible": len(kept),
               "cutoff": G.HOLDOUT_CUTOFF, "top_organisms": orgs.most_common(25)},
              open(G.FAM / "holdout_meta.json", "w"), indent=1)


# ----------------------------------------------------------------------------------------- pairs
def _jsonable_pair(p):
    out = dict(p)
    for side in ("a", "b"):
        m = dict(out[side])
        for k, v in list(m.items()):
            if isinstance(v, set):
                m[k] = sorted(v)
        out[side] = m
    return out


def cmd_pairs(a):
    from input_use.modalities.protein import pairs as PR
    from input_use.core import config as cfg
    cats = a.categories
    outdir = G.FAM / "pairs"
    outdir.mkdir(parents=True, exist_ok=True)
    for cat in cats:
        f = outdir / f"raw_{cat}.jsonl"
        if f.exists() and not a.force:
            print(f"[pairs] {cat}: cached {f}")
            continue
        if cat == "pseudoenzyme":
            ps = PR.build_pseudoenzyme_pairs(PR.MODEL_ORGANISMS, G.LEN_MIN, G.LEN_MAX, 0, 0, data_dir=cfg.DATA_DIR)
        elif cat == "go_not":
            ps = PR.build_not_pairs(9606, str(_gaf_plain()), G.LEN_MIN, G.LEN_MAX, 0, min_ic=0.0, seed=0,
                                    data_dir=cfg.DATA_DIR)
        else:
            ps = PR.build_feature_pairs(cat, PR.MODEL_ORGANISMS, G.LEN_MIN, G.LEN_MAX, 0, 0, data_dir=cfg.DATA_DIR)
        with open(f, "w") as fh:
            for p in ps:
                fh.write(json.dumps(_jsonable_pair(p)) + "\n")
        print(f"[pairs] {cat}: {len(ps)} raw pairs -> {f}")


def cmd_cap(a):
    """pairs.py main()'s diversity caps, verbatim logic, applied to the cached raw pairs."""
    outdir = G.FAM / "pairs"
    pairs = []
    for cat in G.PAIR_CATS:
        pairs += [json.loads(l) for l in open(outdir / f"raw_{cat}.jsonl") if l.strip()]
    rng_cap = random.Random(0 + 4242)
    shuffled = list(pairs)
    rng_cap.shuffle(shuffled)
    terms_per_cat = defaultdict(set)
    for p in pairs:
        t = ((p.get("spec_a") or {}).get("require") or (p.get("spec_b") or {}).get("forbid") or ["?"])[0]
        terms_per_cat[p["category"]].add(t)
    term_capped = {c for c, ts in terms_per_cat.items() if len(ts) > 5}
    per_term, per_fam, per_cat = Counter(), Counter(), Counter()
    kept = []
    caps = {"pseudoenzyme": a.max_pseudo, "organelle_targeted": a.max_organelle, "dna_binding": a.max_dna,
            "go_not": a.max_not}
    for p in shuffled:
        t = ((p.get("spec_a") or {}).get("require") or (p.get("spec_b") or {}).get("forbid") or ["?"])[0]
        fam, cat = p.get("shared_interpro", "?"), p["category"]
        if a.max_per_term and cat in term_capped and per_term[(cat, t)] >= a.max_per_term:
            continue
        if a.max_per_family and per_fam[(cat, fam)] >= a.max_per_family:
            continue
        if caps.get(cat) and per_cat[cat] >= caps[cat]:
            continue
        per_term[(cat, t)] += 1
        per_fam[(cat, fam)] += 1
        per_cat[cat] += 1
        kept.append(p)
    before = Counter(p["category"] for p in pairs)
    after = Counter(p["category"] for p in kept)
    for c in G.PAIR_CATS:
        fams = {p["shared_interpro"] for p in kept if p["category"] == c}
        print(f"[cap] {c:<20} raw {before[c]:>5} -> {after[c]:>4} pairs, {len(fams)} families")
    with open(outdir / "pairs.jsonl", "w") as fh:
        for p in kept:
            fh.write(json.dumps(p) + "\n")
    json.dump({"max_per_term": a.max_per_term, "max_per_family": a.max_per_family, "caps": caps,
               "raw": dict(before), "kept": dict(after)}, open(outdir / "cap_meta.json", "w"), indent=1)


# ----------------------------------------------------------------------------------------- interpro
def cmd_interpro(a):
    from input_use.modalities.protein.sources import interpro as ipr
    accs = []
    # eval proteins first, then the rest of the human proteome (the probe pool, same InterPro source
    # as the model's prompt text)
    for f in ("proteome_eval.jsonl", "holdout_eval.jsonl"):
        p = G.FAM / f
        if p.exists():
            accs += [json.loads(l)["accession"] for l in open(p)]
    pp = G.FAM / "pairs" / "pairs.jsonl"
    if pp.exists():
        for l in open(pp):
            p = json.loads(l)
            accs += [p["a"]["accession"], p["b"]["accession"]]
    p = G.FAM / "proteome_all.jsonl"
    if p.exists():
        accs += [json.loads(l)["accession"] for l in open(p)]
    accs = list(dict.fromkeys(accs))
    print(f"[interpro] {len(accs)} accessions", flush=True)
    # BioMirage's fetch_many aborts the whole run (and loses everything since the last flush) on one
    # persistent HTTP 429. Same per-accession call (ipr.fetch_one), with backoff and frequent flushes.
    import time
    from concurrent.futures import ThreadPoolExecutor
    cache = json.load(open(G.INTERPRO_CACHE)) if G.INTERPRO_CACHE.exists() else {}
    todo = [x for x in accs if x not in cache]
    print(f"[interpro] {len(cache)} cached, {len(todo)} to fetch", flush=True)

    def one(acc):
        for k in range(8):
            try:
                return acc, ipr.fetch_one(acc)
            except Exception as e:
                time.sleep(20 * (k + 1))
        return acc, None

    def flush():
        tmp = str(G.INTERPRO_CACHE) + ".tmp"
        json.dump(cache, open(tmp, "w"))
        Path(tmp).replace(G.INTERPRO_CACHE)
    n_fail = 0
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        for n, (acc, ents) in enumerate(pool.map(one, todo), 1):
            if ents is None:
                n_fail += 1
            else:
                cache[acc] = ents
            if n % 200 == 0:
                flush()
                print(f"[interpro] {n}/{len(todo)} fetched ({n_fail} failed)", flush=True)
    flush()
    print(f"[interpro] done: {len(cache)} cached, {n_fail} failed", flush=True)


def cmd_sample(a):
    """Seeded eval subsamples: 1,500 proteome proteins (excluding holdout accessions), <=1,000 holdout."""
    prot = [json.loads(l) for l in open(G.FAM / "proteome_all.jsonl")]
    hold = [json.loads(l) for l in open(G.FAM / "holdout_all.jsonl")]
    hold_acc = {h["accession"] for h in hold}
    rng = random.Random(G.SEED)
    hs = sorted(hold, key=lambda d: d["accession"])
    rng.shuffle(hs)
    hs = sorted(hs[:a.n_holdout], key=lambda d: d["accession"])
    cand = [p for p in prot if p["accession"] not in hold_acc]
    rng2 = random.Random(G.SEED + 1)
    rng2.shuffle(cand)
    ps = sorted(cand[:a.n_proteome], key=lambda d: d["accession"])
    for name, rows in (("proteome_eval.jsonl", ps), ("holdout_eval.jsonl", hs)):
        with open(G.FAM / name, "w") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")
        print(f"[sample] {name}: {len(rows)}")


def cmd_ia(a):
    from input_use.metrics import make_ia
    ia, stats = make_ia.build_ia(_gaf_plain(), G.GO_OBO, taxon="taxon:9606")
    with open(G.IA, "w") as fh:        # make_ia.main's format
        for t in sorted(ia):
            fh.write(f"{t}\t{ia[t]:.6f}\n")
    print(f"[ia] {stats} -> {G.IA}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("proteome")
    sub.add_parser("holdout")
    s = sub.add_parser("pairs")
    s.add_argument("--categories", nargs="+", default=G.PAIR_CATS)
    s.add_argument("--force", action="store_true")
    s = sub.add_parser("cap")
    s.add_argument("--max_per_term", type=int, default=0)
    s.add_argument("--max_per_family", type=int, default=0)
    s.add_argument("--max_pseudo", type=int, default=0)
    s.add_argument("--max_organelle", type=int, default=0)
    s.add_argument("--max_dna", type=int, default=0)
    s.add_argument("--max_not", type=int, default=0)
    s = sub.add_parser("sample")
    s.add_argument("--n_proteome", type=int, default=1500)
    s.add_argument("--n_holdout", type=int, default=1000)
    s = sub.add_parser("interpro")
    s.add_argument("--workers", type=int, default=6)
    sub.add_parser("ia")
    a = ap.parse_args(argv)
    {"proteome": cmd_proteome, "holdout": cmd_holdout, "pairs": cmd_pairs, "cap": cmd_cap,
     "sample": cmd_sample, "interpro": cmd_interpro, "ia": cmd_ia}[a.cmd](a)


if __name__ == "__main__":
    main()
