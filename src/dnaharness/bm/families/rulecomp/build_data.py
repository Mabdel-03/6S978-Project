"""Stage 1 of bm-rulecomp: size the pool, download it, derive the property table, build the items.

    python -I -m dnaharness.bm.families.rulecomp.build_data <cmd>

      size    per-property counts from `x-total-results` alone -- no rows downloaded. This is the
              measurement that decides whether Tier 1 is viable at all, and it costs ~30 requests.
      pool    stream the shared pool to pool.jsonl (one row per protein)
      props   per-property accession sets -> properties.parquet with True / False / UNKNOWN
      rules   enumerate Tier-1 rules, drop the leaky and unbalanceable ones, report what was dropped
      items   the double-balanced corpus (rules.assign) -> items.jsonl
      report  the sizing and feasibility tables for results/bm/rulecomp/summary.md

Every count this module prints is a `?size=0` header read or a line count, never an estimate.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))      # <repo>/src for -I runs
from dnaharness.bm.families.rulecomp import common as G           # noqa: E402
from dnaharness.bm.families.rulecomp import rules as RL           # noqa: E402


def _session():
    import requests
    s = requests.Session()
    s.headers.update({"User-Agent": G.USER_AGENT})
    return s


def count(session, query: str, tries: int = 5) -> int:
    """Row count from the `x-total-results` header with `size=0`, so no rows cross the wire.

    A HEAD request returns 403 on this endpoint; a GET with size=0 is the working form."""
    for k in range(tries):
        r = session.get(G.UNIPROT_SEARCH, params={"query": query, "size": 0, "format": "json"},
                        timeout=120)
        if r.status_code == 200:
            return int(r.headers.get("x-total-results", -1))
        time.sleep(5 * (k + 1))
    raise RuntimeError(f"count failed after {tries} tries: {query!r}")


def stream_tsv(session, query: str, fields: Iterable[str], out: Path, tries: int = 5) -> int:
    """UniProt's `stream` endpoint to a TSV file. Returns the row count (excluding the header)."""
    params = {"query": query, "fields": ",".join(fields), "format": "tsv"}
    for k in range(tries):
        with session.get(G.UNIPROT_STREAM, params=params, stream=True, timeout=1800) as r:
            if r.status_code != 200:
                time.sleep(10 * (k + 1))
                continue
            tmp = out.with_suffix(out.suffix + ".tmp")
            n = 0
            with open(tmp, "wb") as fh:
                for chunk in r.iter_content(1 << 20):
                    fh.write(chunk)
                    n += chunk.count(b"\n")
            tmp.replace(out)
            return max(n - 1, 0)
    raise RuntimeError(f"stream failed after {tries} tries: {query!r}")


def read_tsv(path: Path) -> List[dict]:
    lines = path.read_text().rstrip("\n").split("\n")
    header = lines[0].split("\t")
    return [dict(zip(header, ln.split("\t"))) for ln in lines[1:] if ln]


# ------------------------------------------------------------------------------------------- size
def cmd_size(a):
    """The feasibility measurement, from headers only.

    Reports, per property: positives, the all-evidence count, the UNKNOWN band Tier 1 must exclude,
    and how many pool proteins therefore have a KNOWN value. Also the location-hierarchy check,
    because the whole location half of the registry depends on its answer."""
    s = _session()
    G.FAM.mkdir(parents=True, exist_ok=True)
    n_pool = count(s, G.POOL_QUERY)
    print(f"[size] pool: {n_pool} proteins\n       {G.POOL_QUERY}\n")
    out: Dict[str, object] = {"pool_query": G.POOL_QUERY, "n_pool": n_pool, "properties": {}}

    # The location vocabulary must be ancestor-propagated or every location negative is wrong.
    child_only = count(s, G.pool_query("cc_scl_term_exp:SL-0091 AND NOT cc_scl_term_exp:SL-0086"))
    child = count(s, G.pool_query("cc_scl_term_exp:SL-0091"))
    out["location_hierarchy"] = {"cytosol_SL-0091": child, "cytosol_not_cytoplasm": child_only,
                                 "propagated": child_only == 0}
    print(f"[size] location hierarchy: {child} pool proteins are Cytosol (SL-0091), of which "
          f"{child_only} are NOT also Cytoplasm (SL-0086)")
    print(f"       -> {'PROPAGATED' if child_only == 0 else 'NOT PROPAGATED: location negatives are wrong'}\n")

    print("%-16s %-9s %8s %8s %8s %8s" % ("property", "kind", "pos", "all", "unknown", "known"))
    for p in G.properties(tier=a.tier):
        pos = count(s, G.pool_query(p.positive))
        unk = count(s, G.pool_query(p.unknown)) if p.unknown else 0
        neg = count(s, G.pool_query(p.negative))
        known = pos + neg if p.kind == "location" else n_pool - unk
        out["properties"][p.key] = {"kind": p.kind, "tier": p.tier, "positive": pos, "negative": neg,
                                    "unknown": unk, "known": known, "query": p.positive}
        print("%-16s %-9s %8d %8d %8d %8d" % (p.key, p.kind, pos, pos + unk, unk, known))

    # the intersections that decide whether location x feature rules have candidates on both sides
    print("\n[size] location x feature joint positives (the thin side of an `and` rule):")
    joint: Dict[str, int] = {}
    for loc in G.LOCATIONS:
        row = []
        for f in (G.FEATURES_T1 if a.tier == 1 else G.FEATURES_T2):
            k = f"{loc.key}+{f.key}"
            joint[k] = count(s, G.pool_query(f"({loc.positive}) AND ({f.positive})"))
            row.append(f"{f.key}={joint[k]}")
        print(f"       {loc.key:<16} " + "  ".join(row))
    out["joint_positives"] = joint
    G.SIZING.write_text(json.dumps(out, indent=1))
    print(f"\n[size] -> {G.SIZING}")


# ------------------------------------------------------------------------------------------- pool
def cmd_pool(a):
    s = _session()
    G.RAW.mkdir(parents=True, exist_ok=True)
    tsv = G.RAW / "pool.tsv"
    if tsv.exists() and not a.force:
        print(f"[pool] cached {tsv}")
    else:
        n = stream_tsv(s, G.POOL_QUERY, G.POOL_FIELDS, tsv)
        print(f"[pool] streamed {n} rows -> {tsv}")
    rows = read_tsv(tsv)
    kept, drop_len, drop_seq, drop_ipr = [], 0, 0, 0
    for r in rows:
        seq = (r.get("Sequence") or "").strip()
        ipr = [x for x in (r.get("InterPro") or "").split(";") if x]
        if not seq:
            drop_seq += 1
            continue
        if not (G.LEN_MIN <= len(seq) <= G.LEN_MAX):
            drop_len += 1
            continue
        if not ipr:
            drop_ipr += 1
            continue
        kept.append({
            "accession": r["Entry"], "sequence": seq, "length": len(seq),
            "organism": r.get("Organism", ""), "organism_id": r.get("Organism (ID)", ""),
            "coarse_organism": G.coarse_organism(r.get("Taxonomic lineage", "")),
            "interpro": sorted(ipr), "n_interpro": len(ipr),
            "family": sorted(ipr)[0],                      # the grouping key: lowest InterPro id
            "annotation_score": r.get("Annotation", ""),
            "n_refs": len([x for x in (r.get("PubMed ID") or "").split(";") if x]),
            "n_locations": len([x for x in (r.get("Subcellular location [CC]") or "").split(";") if x]),
        })
    kept.sort(key=lambda d: d["accession"])
    with open(G.POOL, "w") as fh:
        for k in kept:
            fh.write(json.dumps(k) + "\n")
    fams = {k["family"] for k in kept}
    orgs: Dict[str, int] = {}
    for k in kept:
        orgs[k["coarse_organism"]] = orgs.get(k["coarse_organism"], 0) + 1
    print(f"[pool] {len(rows)} streamed; dropped {drop_seq} without a sequence, {drop_len} outside "
          f"[{G.LEN_MIN},{G.LEN_MAX}], {drop_ipr} without InterPro -> {len(kept)} in pool")
    print(f"[pool] {len(fams)} InterPro grouping keys; organisms {orgs}")
    print(f"[pool] -> {G.POOL}")


# ------------------------------------------------------------------------------------------- props
def _accessions(session, query: str, out: Path, force: bool) -> Set[str]:
    if not out.exists() or force:
        n = stream_tsv(session, query, ["accession"], out)
        print(f"       {n:>7} -> {out.name}", flush=True)
    return {r["Entry"] for r in read_tsv(out) if r.get("Entry")}


def cmd_props(a):
    """The property table: one row per pool protein, one column per property, values True/False/None.

    Membership comes from the SAME queries `size` counted, so the table and the sizing cannot
    disagree -- a per-protein re-derivation from a downloaded evidence column would be a second,
    independently wrong implementation of the evidence rules."""
    import pandas as pd
    s = _session()
    G.RAW.mkdir(parents=True, exist_ok=True)
    pool = [json.loads(l) for l in open(G.POOL) if l.strip()]
    in_pool = {p["accession"] for p in pool}
    print(f"[props] pool {len(in_pool)} proteins, tier {a.tier}")
    cols: Dict[str, Dict[str, Optional[bool]]] = {}
    stats = {}
    for p in G.properties(tier=a.tier):
        pos = _accessions(s, G.pool_query(p.positive), G.RAW / f"pos_t{a.tier}_{p.key}.tsv", a.force)
        unk: Set[str] = set()
        if p.unknown:
            unk = _accessions(s, G.pool_query(p.unknown), G.RAW / f"unk_t{a.tier}_{p.key}.tsv", a.force)
        pos &= in_pool
        unk &= in_pool
        col: Dict[str, Optional[bool]] = {}
        for acc in in_pool:
            col[acc] = True if acc in pos else (None if acc in unk else False)
        cols[p.key] = col
        stats[p.key] = {"true": len(pos), "unknown": len(unk),
                        "false": len(in_pool) - len(pos) - len(unk)}
        print(f"[props] {p.key:<16} true={len(pos):>6} unknown={len(unk):>6} "
              f"false={len(in_pool) - len(pos) - len(unk):>6}")
    rows = []
    for p in pool:
        acc = p["accession"]
        rows.append({"accession": acc, "family": p["family"], "length": p["length"],
                     "coarse_organism": p["coarse_organism"], "n_interpro": p["n_interpro"],
                     "annotation_score": p["annotation_score"], "n_refs": p["n_refs"],
                     **{k: cols[k][acc] for k in cols}})
    df = pd.DataFrame(rows).set_index("accession")
    out = G.PROPS_PARQUET if a.tier == 1 else G.PROPS_PARQUET.with_name("properties_t2.parquet")
    df.to_parquet(out)
    json.dump(stats, open(G.FAM / f"props_stats_t{a.tier}.json", "w"), indent=1)
    print(f"[props] {len(df)} rows x {len(cols)} properties -> {out}")


def load_props(tier: int = 1):
    import pandas as pd
    p = G.PROPS_PARQUET if tier == 1 else G.PROPS_PARQUET.with_name("properties_t2.parquet")
    return pd.read_parquet(p)


def props_by_protein(df, keys: Iterable[str]) -> Dict[str, Dict[str, Optional[bool]]]:
    """The dict form `rules.assign` wants. pandas round-trips a three-valued column as object dtype,
    but a NaN can creep in through a reindex, and a NaN that reached `rules.evaluate` would be
    truthy and silently become `True` -- so anything NaN-shaped is normalised back to None.

    Only used for the SELECTED proteins. Pool-scale statistics go through `table()` instead."""
    keys = list(keys)
    out = {}
    for acc, row in zip(df.index, df[keys].to_dict("records")):
        out[acc] = {k: (None if row[k] is None or row[k] != row[k] else bool(row[k])) for k in keys}
    return out


def table(df, keys: Iterable[str]) -> RL.Table:
    """The columnar view, built straight from the parquet columns without materialising 64,112 dicts.

    Unknown-ness is read with `isna`, and the value with `fillna(False).astype(bool)`. An earlier
    version used `x is True` / `x is False` to separate None from NaN, which is wrong in a way that
    produced no error: a column with no unknowns is narrowed by pandas to dtype `bool`, so its
    values are `numpy.bool_`, and `numpy.True_ is True` is **False**. All seven location columns
    therefore read as all-False, every rule lost its accept side, and the build reported that no
    rule survived. Identity against the Python singletons is never safe on a pandas column."""
    import numpy as np
    keys = list(keys)
    val = np.zeros((len(df), len(keys)), bool)
    known = np.zeros((len(df), len(keys)), bool)
    for j, k in enumerate(keys):
        col = df[k]
        known[:, j] = ~col.isna().to_numpy()
        val[:, j] = col.fillna(False).astype(bool).to_numpy()
    return RL.Table(keys, val, known, index=list(df.index))


# ------------------------------------------------------------------------------------------- rules
def cmd_rules(a):
    """Enumerate Tier-1 rules and drop the ones that cannot carry the family, saying which and why.

    Runs through `rules.Table`: the scalar path is 504 rules x 64,112 proteins per pass and three
    passes here, which the login node's watchdog killed on the first attempt."""
    df = load_props(a.tier)
    keys = [p.key for p in G.properties(tier=a.tier)]
    tb = table(df, keys)
    allr = G.tier1_rules() if a.tier == 1 else RL.enumerate_rules(keys, arity=2)
    print(f"[rules] {len(allr)} enumerated over {len({r.combo for r in allr})} combinations, "
          f"{tb.n} proteins")

    kept, counts = tb.drop_unbalanceable(allr, min_per_label=a.min_per_label)
    print(f"[rules] {len(kept)} have >= {a.min_per_label} candidate proteins on both sides "
          f"({len(allr) - len(kept)} dropped)")

    cor = tb.correlations(keys)
    det_drop, cor_drop, survivors = [], [], []
    for r in kept:
        d = tb.determination(r)
        if d["max"] == d["max"] and d["max"] > G.DETERMINATION_MAX:
            det_drop.append((r.rule_id, round(d["max"], 4)))
            continue
        x, y = sorted(r.props)
        c = cor.get(f"{x}|{y}", 0.0)
        if c == c and c > G.CORRELATION_MAX:
            cor_drop.append((r.rule_id, round(c, 4)))
            continue
        survivors.append(r)
    print(f"[rules] dropped {len(det_drop)} for single-property determination > "
          f"{G.DETERMINATION_MAX} (the 2-term and/or floor is 5/6 = 0.833, so the threshold clears "
          f"it by design)")
    for rid, v in det_drop[:6]:
        print(f"          {rid}  {v}")
    print(f"[rules] dropped {len(cor_drop)} for property correlation > {G.CORRELATION_MAX}")
    for rid, v in cor_drop[:6]:
        print(f"          {rid}  {v}")
    worst = sorted(cor.items(), key=lambda kv: -(kv[1] if kv[1] == kv[1] else -1))[:5]
    print("[rules] strongest property correlations: "
          + ", ".join(f"{k}={v:.3f}" for k, v in worst))

    if not survivors:
        raise SystemExit("[rules] no rule survived; loosen --min_per_label or revisit the registry")
    base = tb.base_rates(survivors)
    frac = tb.evaluable_fraction(survivors)
    print(f"[rules] {len(survivors)} survive over {len({r.combo for r in survivors})} combinations; "
          f"accept base rate {min(base.values()):.3f}-{max(base.values()):.3f} before balancing; "
          f"{frac:.3f} of (rule, protein) cells have a known answer")
    by_op: Dict[str, int] = {}
    for r in survivors:
        by_op[r.op] = by_op.get(r.op, 0) + 1
    print(f"[rules] by operator: {by_op}")
    with open(G.RULES_JSONL, "w") as fh:
        for r in survivors:
            fh.write(json.dumps({"rule_id": r.rule_id, "op": r.op, "combo": r.combo,
                                 "props": list(r.props), "arity": r.arity,
                                 "text": r.text(G.phrasing(a.tier)),
                                 "base_rate": base[r.rule_id],
                                 "candidates": list(counts[r.rule_id])}) + "\n")
    json.dump({"n_enumerated": len(allr), "n_balanceable": len(kept),
               "n_dropped_determination": len(det_drop), "n_dropped_correlation": len(cor_drop),
               "n_survivors": len(survivors), "by_op": by_op,
               "determination_dropped": det_drop[:80], "correlation_dropped": cor_drop[:80],
               "correlations": cor, "evaluable_fraction": frac, "min_per_label": a.min_per_label},
              open(G.FAM / f"rules_meta_t{a.tier}.json", "w"), indent=1)
    print(f"[rules] -> {G.RULES_JSONL}")


# ------------------------------------------------------------------------------------------- items
def select_proteins(accs: Sequence[str], family: Dict[str, str], *, n_target: int,
                    max_per_family: int, seed: int) -> List[str]:
    """Family-stratified selection: round-robin over InterPro families, so the corpus spreads over
    as many families as possible instead of taking whichever the pool happens to sort first.

    Family diversity is not cosmetic here -- `family` is the grouping key for every probe and for
    the held-out-family split, so a corpus concentrated in a few families cannot support either."""
    buckets: Dict[str, List[str]] = {}
    for acc in sorted(accs):
        buckets.setdefault(family.get(acc, "?"), []).append(acc)
    rng = random.Random(seed)
    for v in buckets.values():
        rng.shuffle(v)
    order = sorted(buckets)
    rng.shuffle(order)
    out: List[str] = []
    for depth in range(max_per_family):
        for f in order:
            if depth < len(buckets[f]):
                out.append(buckets[f][depth])
                if n_target and len(out) >= n_target:
                    return out
    return out


def cmd_items(a):
    """The double-balanced corpus. Both invariants are re-derived from the emitted items by
    `Assignment.check` before anything is written."""
    df = load_props(a.tier)
    keys = [p.key for p in G.properties(tier=a.tier)]
    tb = table(df, keys)
    rules = [RL.parse_rule(json.loads(l)["rule_id"]) for l in open(G.RULES_JSONL) if l.strip()]
    fam = dict(zip(df.index, df["family"]))

    mask = tb.eligible_mask(rules, a.b)
    eligible = [tb.index[i] for i, m in enumerate(mask) if m]
    print(f"[items] {len(rules)} rules; {len(eligible)} of {tb.n} proteins have >= {a.b} accepting "
          f"and >= {a.b} rejecting rules")
    if not eligible:
        raise SystemExit(f"[items] no protein is eligible at b={a.b}")

    # 4 items per protein (b accept + b reject, b=2), so n_proteins = n_items / 4
    n_target = a.n_items // (2 * a.b) if a.n_items else 0
    chosen = select_proteins(eligible, fam, n_target=n_target,
                             max_per_family=a.max_per_family, seed=G.SEED)
    print(f"[items] selected {len(chosen)} proteins over {len({fam.get(c) for c in chosen})} "
          f"InterPro families (cap {a.max_per_family}/family, target {n_target or 'all'})")

    sel = set(chosen)
    pbp = tb.to_mapping(keys, mask=[x in sel for x in tb.index])

    asg = RL.assign(rules, pbp, b=a.b, seed=G.SEED)
    asg.check()                                   # validity always, whatever size came out
    if asg.ok:
        asg.check(b=a.b)
    print(f"[items] {len(asg.items)} items from {len(asg.blocks)} blocks; "
          f"{asg.n_proteins} proteins used ({asg.n_proteins_dropped} dropped), "
          f"{len(asg.per_rule)} of {len(rules)} rules used")
    if not asg.ok:
        short = sorted(asg.shortfall.items(), key=lambda kv: -kv[1])
        print(f"[items] {len(short)} proteins below b={a.b} (max deficit {short[0][1]}); the corpus "
              f"is still exactly balanced -- blocks are closed under union -- just smaller")
    loads = sorted((n for n, _ in asg.per_rule.values()), reverse=True)
    print(f"[items] rule load: max {loads[0]}, median {loads[len(loads) // 2]}, min {loads[-1]}")
    fams_used = {fam.get(p) for p in asg.per_protein}
    print(f"[items] {len(asg.per_protein)} proteins over {len(fams_used)} InterPro families")
    with open(G.ITEMS_JSONL, "w") as fh:
        for it in asg.items:
            fh.write(json.dumps({"rule_id": it.rule_id, "accession": it.protein,
                                 "answer": "accept" if it.answer else "reject",
                                 "family": fam.get(it.protein, "?")}) + "\n")
    json.dump({"b": a.b, "n_items": len(asg.items), "n_blocks": len(asg.blocks),
               "n_eligible": len(eligible), "n_selected": len(chosen),
               "n_proteins_used": len(asg.per_protein), "n_families": len(fams_used),
               "n_rules_used": len(asg.per_rule), "requested": asg.requested,
               "n_short": len(asg.shortfall), "max_per_family": a.max_per_family,
               "n_items_target": a.n_items, "rule_load_max": loads[0], "rule_load_min": loads[-1]},
              open(G.FAM / f"items_meta_t{a.tier}.json", "w"), indent=1)
    print(f"[items] -> {G.ITEMS_JSONL}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("size", "pool", "props", "rules", "items"):
        s = sub.add_parser(name)
        s.add_argument("--tier", type=int, default=1, choices=(1, 2))
        if name in ("pool", "props"):
            s.add_argument("--force", action="store_true")
        if name == "rules":
            s.add_argument("--min_per_label", type=int, default=50)
        if name == "items":
            s.add_argument("--b", type=int, default=G.BLOCKS_PER_PROTEIN)
            s.add_argument("--max_per_family", type=int, default=G.MAX_PER_INTERPRO)
            s.add_argument("--n_items", type=int, default=0, help="0 = every eligible protein")
    a = ap.parse_args(argv)
    {"size": cmd_size, "pool": cmd_pool, "props": cmd_props, "rules": cmd_rules,
     "items": cmd_items}[a.cmd](a)


if __name__ == "__main__":
    main()
