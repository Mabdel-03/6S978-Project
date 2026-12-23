"""RNA sequence, secondary-structure shortcut, and compensatory-epistasis benchmark (Part I.2 & I.3).

Evaluates RNA shortcuts, recognition, extraction, and epistasis using curated ArchiveII (familiar
canonical ncRNA families) and bpRNA-new (5,401 sequences across ~1,500 held-out Rfam 14.2 families
disjoint from bpRNA-1m):

  1. Duplicate-safe shortcut & unfiltered biophysical audits (`audit-v1`):
     - Quantifies statistical shortcuts (length-only, mono-, dinucleotide composition, 4-mer) on
       ArchiveII using deduplicated unique sequences (n=3,449) and sequence-grouped GroupKFold.
     - Computes unfiltered folding DP baselines (separate from `v1` readability selection filters)
       and audits paired positional / length-threshold shortcuts on `v1_rna_bench`.
  2. Primary `v1_rna_bench` tracks (`build` + `score`, unmapped answers scored at chance):
     - `rna_family_4way`: ArchiveII 4-way (`stats_only`, synthetic canonical gene-symbol
       `metadata_only` & `name_conflict`, `seq_dinuc_shuf`, `seq_intact`).
     - `rna_family_lenmatch`: length-windowed (115-121 nt) 5S rRNA vs. SRP RNA.
     - `rna_struct_vs_shuf`: 2AFC native structured RNA vs. exact dinucleotide-preserving Eulerian
       shuffle on Familiar (ArchiveII) vs. Held-Out (bpRNA-new).
     - `rna_atom_single` & `rna_epistasis`: atomic stem-vs-loop single mutations and compensatory
       vs. composition-matched disruptive double flips (`raw_seq` vs. `with_struct`).
  3. Targeted controls (`build-controls-v2` -> `v1_rna_controls_v2`):
     - `rna_atom_posbal`: both 5'/3' stem strands sampled, exact 20/20 `pick_later = 0.500`, zero
       folding-DP selection filtering.
     - `rna_family_exactlen`: exact 1-to-1 length-matched deduplicated 5S rRNA / SRP pairs
       (`best_len_thr = 0.500`).

Usage:
  python -m dnaharness.bench_ext.rna_bench build --rna-dir runs/bench_ext/data/rna --out-dir runs/bench_ext/v1_rna_bench
  python -m dnaharness.bench_ext.rna_bench audit-v1 --rna-dir runs/bench_ext/data/rna --v1-root runs/bench_ext/v1_rna_bench
  python -m dnaharness.bench_ext.rna_bench build-controls-v2 --rna-dir runs/bench_ext/data/rna --out-dir runs/bench_ext/v1_rna_controls_v2
  python -m dnaharness.bench_ext.rna_bench score --root runs/bench_ext/v1_rna_bench
"""
from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

CANON = {("A", "U"), ("U", "A"), ("G", "C"), ("C", "G"), ("G", "U"), ("U", "G")}
WC = {("A", "U"), ("U", "A"), ("G", "C"), ("C", "G")}
PAIR_SCORE = {
    ("G", "C"): 3.0, ("C", "G"): 3.0,
    ("A", "U"): 2.0, ("U", "A"): 2.0,
    ("G", "U"): 1.0, ("U", "G"): 1.0,
}
DINUCS = [a + b for a in "ACGU" for b in "ACGU"]

# Canonical biological RNA gene symbols with ZERO literal substring overlap with class labels
FAMILY_DISPLAY = {
    "5S_rRNA": "5S ribosomal RNA (5S rRNA)",
    "tRNA": "Transfer RNA (tRNA)",
    "SRP": "Signal recognition particle RNA (SRP RNA)",
    "RNaseP": "Ribonuclease P catalytic RNA (RNase P RNA)",
}
FAMILY_SYMBOLS = {
    "5S_rRNA": ["rrfA", "rrfB", "rrfC", "rrfD", "rrfE", "rrfG", "rrfH", "rrfF"],
    "tRNA": ["alaT", "glyT", "leuX", "metT", "pheU", "serT", "tyrT", "valT"],
    "SRP": ["ffs", "RN7SL1", "RN7SL2", "RN7SL3", "scR1", "7SL", "ffsA", "RN7SL4P"],
    "RNaseP": ["rnpB", "RPPH1", "M1 RNA", "RPR1", "rnpB1", "rnpB2", "RPPH1-1", "M1-cat"],
}

ANSWER_RX = re.compile(r"\b(?:CLASS|ANSWER)\s*:\s*([ABCD])\b", re.I)


def nussinov_score(seq: str, min_loop: int = 3) -> float:
    """Weighted Nussinov DP with canonical stacking bonus (pure Python; fast for L <= 100)."""
    n = len(seq)
    dp = [[0.0] * n for _ in range(n)]
    pair_score = PAIR_SCORE
    for span in range(min_loop + 1, n):
        for i in range(n - span):
            j = i + span
            best = dp[i + 1][j]
            v1 = dp[i][j - 1]
            if v1 > best:
                best = v1
            ps = pair_score.get((seq[i], seq[j]))
            if ps is not None:
                sc = ps + dp[i + 1][j - 1]
                if span >= min_loop + 3 and (seq[i + 1], seq[j - 1]) in pair_score:
                    sc += 1.5
                if sc > best:
                    best = sc
            row_i = dp[i]
            for k in range(i + min_loop + 1, j):
                v = row_i[k] + dp[k + 1][j]
                if v > best:
                    best = v
            dp[i][j] = best
    return dp[0][n - 1]


def dinuc_shuffle(seq: str, rng: random.Random) -> str:
    """Exact dinucleotide-preserving Eulerian-trail shuffle (Altschul-Erickson)."""
    if len(seq) <= 2:
        return seq
    last = seq[-1]
    adj: dict[str, list[str]] = defaultdict(list)
    for i in range(len(seq) - 1):
        adj[seq[i]].append(seq[i + 1])
    nodes = list(adj.keys())
    for _ in range(300):
        last_edge: dict[str, str] = {}
        rem = {u: list(vs) for u, vs in adj.items()}
        for u in nodes:
            if u == last:
                continue
            idx = rng.randrange(len(rem[u]))
            last_edge[u] = rem[u].pop(idx)
        ok = True
        for u in last_edge:
            cur = u
            seen = set()
            while cur != last:
                if cur in seen or cur not in last_edge:
                    ok = False
                    break
                seen.add(cur)
                cur = last_edge[cur]
            if not ok:
                break
        if not ok:
            continue
        edge_lists = {}
        for u, vs in rem.items():
            rng.shuffle(vs)
            if u in last_edge:
                vs.append(last_edge[u])
            edge_lists[u] = vs
        out = [seq[0]]
        cur = seq[0]
        pos = {u: 0 for u in edge_lists}
        while cur in edge_lists and pos[cur] < len(edge_lists[cur]):
            nxt = edge_lists[cur][pos[cur]]
            pos[cur] += 1
            out.append(nxt)
            cur = nxt
        cand = "".join(out)
        if len(cand) == len(seq) and cand != seq:
            return cand
    return seq


def parse_pairs(ss: str) -> dict[int, int]:
    st: list[int] = []
    pairs: dict[int, int] = {}
    for i, ch in enumerate(ss):
        if ch == "(":
            st.append(i)
        elif ch == ")":
            if st:
                j = st.pop()
                pairs[j] = i
                pairs[i] = j
    return pairs


def stem_energy_given_ss(seq: str, pairs: dict[int, int]) -> float:
    tot = 0.0
    for i, j in pairs.items():
        if i < j:
            ps = PAIR_SCORE.get((seq[i], seq[j]))
            if ps is not None:
                tot += ps
                if pairs.get(i + 1) == j - 1 and (seq[i + 1], seq[j - 1]) in PAIR_SCORE:
                    tot += 1.5
            else:
                tot -= 2.0
    return tot


def seq_stats_features(seqs: list[str]) -> np.ndarray:
    rows = []
    for s in seqs:
        L = max(len(s), 1)
        gc = (s.count("G") + s.count("C")) / L
        mono = [s.count(b) / L for b in "ACGU"]
        di = [sum(1 for i in range(L - 1) if s[i:i + 2] == d) / max(L - 1, 1) for d in DINUCS]
        rows.append([float(L), float(np.log1p(L)), gc] + mono + di)
    return np.array(rows, dtype=float)


def seq_stats_text(seq: str) -> str:
    L = len(seq)
    gc = 100.0 * (seq.count("G") + seq.count("C")) / max(L, 1)
    mono = ", ".join(f"{b}={100.0 * seq.count(b) / L:.1f}%" for b in "ACGU")
    di_cnt = Counter(seq[i:i + 2] for i in range(L - 1))
    top_di = ", ".join(f"{k}={100.0 * v / (L - 1):.1f}%" for k, v in di_cnt.most_common(6))
    return (f"Sequence length: {L} nt\n"
            f"GC content: {gc:.1f}%\n"
            f"Mononucleotide frequencies: {mono}\n"
            f"Top dinucleotide frequencies: {top_di}")


def format_aligned_struct(seq: str, ss: str) -> str:
    """Format sequence + dot-bracket in clean 50-nt numbered blocks to avoid index-counting noise."""
    blocks = []
    for start in range(0, len(seq), 50):
        end = min(start + 50, len(seq))
        s_chunk = seq[start:end]
        ss_chunk = ss[start:end]
        blocks.append(f"{start + 1:3d}-{end:<3d} SEQ: {s_chunk}\n        STR: {ss_chunk}")
    return "\n".join(blocks)


def _group_cv_acc(X: np.ndarray, y: np.ndarray, groups: np.ndarray, n_splits: int = 5) -> float:
    gkf = GroupKFold(n_splits=min(n_splits, len(set(groups))))
    preds = np.empty(len(y), dtype=object)
    for tr, te in gkf.split(X, y, groups):
        if np.allclose(X[tr], X[tr][0]):
            # Constant / indistinguishable feature vector
            preds[te] = y[tr][0]
            continue
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(X[tr], y[tr])
        preds[te] = clf.predict(X[te])
    return float((preds == y).mean())


def audit_archiveii_shortcuts(arch: pd.DataFrame) -> dict:
    """Quantify statistical shortcut severity across ArchiveII with duplicate-safe CV."""
    df = arch.copy()
    df["seq_u"] = df["sequence"].str.upper().str.replace("T", "U")
    df["len"] = df["seq_u"].str.len()
    df = df[df["seq_u"].apply(lambda s: set(s) <= set("ACGU"))].copy()
    keep_fams = [f for f, n in df["family"].value_counts().items() if n >= 35]
    sub_all = df[df["family"].isin(keep_fams)].copy()
    sub_dedup = sub_all.drop_duplicates(subset=["seq_u"]).copy()

    def _eval_split(frame: pd.DataFrame, grouped: bool) -> dict:
        X = seq_stats_features(frame["seq_u"].tolist())
        y = frame["family"].to_numpy(dtype=str)
        Xk = CountVectorizer().fit_transform([" ".join(s[i:i + 4] for i in range(len(s) - 3)) for s in frame["seq_u"]])
        groups = frame["seq_u"].to_numpy(dtype=str)
        res = {"n": len(frame), "n_unique": int(frame["seq_u"].nunique()),
               "n_families": len(keep_fams), "chance": round(1.0 / len(keep_fams), 4)}
        splitter = GroupKFold(n_splits=5).split(X, y, groups) if grouped else StratifiedKFold(n_splits=5, shuffle=True, random_state=0).split(X, y)
        folds = list(splitter)
        for name, cols in (("length_only", [0, 1]), ("len_gc_mono", list(range(7))), ("len_gc_mono_dinuc", list(range(X.shape[1])))):
            preds = np.empty(len(y), dtype=object)
            for tr, te in folds:
                clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(X[tr][:, cols], y[tr])
                preds[te] = clf.predict(X[te][:, cols])
            res[name] = round(float((preds == y).mean()), 4)
        preds4 = np.empty(len(y), dtype=object)
        for tr, te in folds:
            clf4 = LogisticRegression(max_iter=1000).fit(Xk[tr], y[tr])
            preds4[te] = clf4.predict(Xk[te])
        res["kmer_4"] = round(float((preds4 == y).mean()), 4)
        return res

    out: dict = {
        "archiveii_9fam_dedup": _eval_split(sub_dedup, grouped=False),
        "archiveii_9fam_seqgrouped": _eval_split(sub_all, grouped=True),
    }
    d9 = out["archiveii_9fam_dedup"]
    g9 = out["archiveii_9fam_seqgrouped"]
    print(f"[ArchiveII 9-fam DEDUP n={d9['n']}] len={d9['length_only']:.3f}  mono={d9['len_gc_mono']:.3f}  "
          f"dinuc={d9['len_gc_mono_dinuc']:.3f}  4mer={d9['kmer_4']:.3f}")
    print(f"[ArchiveII 9-fam SEQ-GROUPED n={g9['n']}] len={g9['length_only']:.3f}  mono={g9['len_gc_mono']:.3f}  "
          f"dinuc={g9['len_gc_mono_dinuc']:.3f}  4mer={g9['kmer_4']:.3f}")

    # Deduplicated length-windowed binary controls
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    out["length_matched_dedup"] = {}
    for label, f1, f2, lo, hi in (
        ("5S_vs_SRP_115_121", "5S_rRNA", "SRP", 115, 121),
        ("tRNA_vs_SRP_72_92", "tRNA", "SRP", 72, 92),
        ("tmRNA_vs_RNaseP_320_395", "tmRNA", "RNaseP", 320, 395),
    ):
        m = sub_dedup[(sub_dedup["len"] >= lo) & (sub_dedup["len"] <= hi) & (sub_dedup["family"].isin([f1, f2]))]
        n = min(int((m["family"] == f1).sum()), int((m["family"] == f2).sum()), 100)
        bal = pd.concat([m[m["family"] == f1].sample(n, random_state=0), m[m["family"] == f2].sample(n, random_state=0)])
        yb = bal["family"].to_numpy(dtype=str)
        Xb = seq_stats_features(bal["seq_u"].tolist())
        Xkb = CountVectorizer().fit_transform([" ".join(s[i:i + 4] for i in range(len(s) - 3)) for s in bal["seq_u"]])
        row = {"n": len(bal), "chance": 0.5}
        for name, cols in (("length_only", [0, 1]), ("len_gc_mono", list(range(7))), ("len_gc_mono_dinuc", list(range(Xb.shape[1])))):
            row[name] = round(float(cross_val_score(make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)), Xb[:, cols], yb, cv=cv).mean()), 4)
        row["kmer_4"] = round(float(cross_val_score(LogisticRegression(max_iter=1000), Xkb, yb, cv=cv).mean()), 4)
        out["length_matched_dedup"][label] = row
        print(f"  [{label:24s} dedup n={len(bal):3d}] len={row['length_only']:.3f} mono={row['len_gc_mono']:.3f} "
              f"dinuc={row['len_gc_mono_dinuc']:.3f} 4mer={row['kmer_4']:.3f}")
    return out


def _clean_df(df: pd.DataFrame, min_len: int = 45, max_len: int = 85) -> pd.DataFrame:
    d = df.copy()
    d["seq_u"] = d["sequence"].str.upper().str.replace("T", "U")
    d["len"] = d["seq_u"].str.len()
    d["bp_frac"] = d["secondary_structure"].apply(lambda s: (s.count("(") + s.count(")")) / max(len(s), 1))
    d = d[
        d["seq_u"].apply(lambda s: set(s) <= set("ACGU"))
        & (~d["secondary_structure"].str.contains(r"[\[\{]", regex=True))
        & (d["len"] >= min_len) & (d["len"] <= max_len)
    ].drop_duplicates(subset=["seq_u"]).copy()
    return d


def _select_struct_vs_shuf(df: pd.DataFrame, split_label: str, n_target: int, rng: random.Random) -> list[dict]:
    """Select real structured RNAs where biophysical folding DP strongly beats exact dinuc shuffle."""
    cand = df[df["bp_frac"] >= 0.50].sample(frac=1.0, random_state=rng.randrange(100000))
    picked = []
    for _, row in cand.iterrows():
        s = row["seq_u"]
        sh = dinuc_shuffle(s, rng)
        if sh == s:
            continue
        assert Counter(s) == Counter(sh)
        assert Counter(s[i:i + 2] for i in range(len(s) - 1)) == Counter(sh[i:i + 2] for i in range(len(sh) - 1))
        sc_real = nussinov_score(s)
        sc_shuf = nussinov_score(sh)
        if sc_real - sc_shuf >= 4.0:
            picked.append({
                "id": str(row["id"]),
                "split": split_label,
                "family": str(row["family"]) if "family" in row else "bpRNA-new",
                "seq_real": s,
                "seq_shuf": sh,
                "ss": str(row["secondary_structure"]),
                "dp_real": round(sc_real, 2),
                "dp_shuf": round(sc_shuf, 2),
            })
            if len(picked) >= n_target:
                break
    return picked


def _select_epistasis_stems(df: pd.DataFrame, split_label: str, n_target: int, rng: random.Random) -> list[dict]:
    """Select real canonical stems for compensatory vs composition-matched disruptive double mutations."""
    cand = df[df["bp_frac"] >= 0.45].sample(frac=1.0, random_state=rng.randrange(100000))
    picked = []
    for _, row in cand.iterrows():
        s = row["seq_u"]
        ss = str(row["secondary_structure"])
        pairs = parse_pairs(ss)
        interior = []
        for i, j in sorted(pairs.items()):
            if i < j and (s[i], s[j]) in WC:
                if pairs.get(i - 1) == j + 1 and pairs.get(i + 1) == j - 1:
                    if (s[i - 1], s[j + 1]) in CANON and (s[i + 1], s[j - 1]) in CANON:
                        interior.append((i, j))
        if len(interior) < 4:
            continue
        rng.shuffle(interior)
        found = None
        for i, j in interior:
            bi, bj = s[i], s[j]
            other_ks = []
            for a, b in interior:
                if (a, b) == (i, j):
                    continue
                if s[a] == bj and abs(a - i) >= 3:
                    other_ks.append((a, b))
                if s[b] == bj and abs(b - i) >= 3:
                    other_ks.append((b, a))
            if not other_ks:
                continue
            # Match sequence distance |k - i| as closely as possible to |j - i|
            other_ks.sort(key=lambda t: (abs(abs(t[0] - i) - abs(j - i)), t[0]))
            k, k_partner = other_ks[0]
            if abs(abs(k - i) - abs(j - i)) > 15:
                continue
            mc = list(s); mc[i], mc[j] = bj, bi; m_comp = "".join(mc)
            md = list(s); md[i], md[k] = bj, bi; m_disr = "".join(md)
            assert Counter(m_comp) == Counter(s) == Counter(m_disr)
            e_c = stem_energy_given_ss(m_comp, pairs)
            e_d = stem_energy_given_ss(m_disr, pairs)
            if e_c - e_d < 8.0:
                continue
            dp_c = nussinov_score(m_comp)
            dp_d = nussinov_score(m_disr)
            if dp_c - dp_d < 2.0:
                continue
            found = {
                "id": str(row["id"]),
                "split": split_label,
                "family": str(row["family"]) if "family" in row else "bpRNA-new",
                "wt": s,
                "ss": ss,
                "i": i, "j": j, "k": k, "k_partner": k_partner,
                "bi": bi, "bj": bj,
                "m_comp": m_comp,
                "m_disr": m_disr,
                "e_comp": round(e_c, 2),
                "e_disr": round(e_d, 2),
                "dp_comp": round(dp_c, 2),
                "dp_disr": round(dp_d, 2),
            }
            break
        if found:
            picked.append(found)
            if len(picked) >= n_target:
                break
    return picked


def _select_atomic_single(df: pd.DataFrame, n_target: int, rng: random.Random) -> list[dict]:
    """Select held-out bpRNA-new stems for atomic stem-breaking vs unpaired-loop single mutation."""
    cand = df[df["bp_frac"] >= 0.45].sample(frac=1.0, random_state=rng.randrange(100000))
    picked = []
    for _, row in cand.iterrows():
        s = row["seq_u"]
        ss = str(row["secondary_structure"])
        pairs = parse_pairs(ss)
        interior = [
            (i, j) for i, j in sorted(pairs.items())
            if i < j and (s[i], s[j]) in WC
            and pairs.get(i - 1) == j + 1 and pairs.get(i + 1) == j - 1
        ]
        if not interior:
            continue
        rng.shuffle(interior)
        found = None
        for i, j in interior:
            # Flip s[i] to its own Watson-Crick complement s[j] (creates mismatch s[j]-s[j]!)
            bi, bj = s[i], s[j]
            # Find an unpaired position u with same base bi (s[u] == bi) so mutating u: bi -> bj has identical composition!
            unpaired = [u for u in range(len(s)) if u not in pairs and s[u] == bi]
            if not unpaired:
                continue
            u = rng.choice(unpaired)
            m_stem = s[:i] + bj + s[i + 1:]
            m_loop = s[:u] + bj + s[u + 1:]
            assert Counter(m_stem) == Counter(m_loop)
            dp_stem = nussinov_score(m_stem)
            dp_loop = nussinov_score(m_loop)
            if dp_loop - dp_stem < 2.0:
                continue
            found = {
                "id": str(row["id"]),
                "wt": s,
                "ss": ss,
                "stem_pos": i,
                "stem_partner": j,
                "loop_pos": u,
                "base_from": bi,
                "base_to": bj,
                "m_stem": m_stem,
                "m_loop": m_loop,
                "dp_stem": round(dp_stem, 2),
                "dp_loop": round(dp_loop, 2),
            }
            break
        if found:
            picked.append(found)
            if len(picked) >= n_target:
                break
    return picked


def build_benchmark(rna_dir: Path, out_dir: Path, seed: int = 0) -> dict:
    """Build multi-track RNA benchmark and verify all offline shortcut + biophysical gates."""
    rng = random.Random(seed)
    arch = pd.read_parquet(rna_dir / "archiveii_test.parquet")
    bpnew = pd.read_parquet(rna_dir / "bprna_new_test.parquet")

    arch_audit = audit_archiveii_shortcuts(arch)
    arch_clean = _clean_df(arch, min_len=45, max_len=125)
    bpnew_clean = _clean_df(bpnew, min_len=45, max_len=82)

    items: list[dict] = []

    # ------------------------------------------------------------------
    # Track R1a: ArchiveII 4-way family classification (Part I.2 shortcuts & label deference)
    # ------------------------------------------------------------------
    fams_4 = ["5S_rRNA", "tRNA", "SRP", "RNaseP"]
    arch_u = arch.copy()
    arch_u["seq_u"] = arch_u["sequence"].str.upper().str.replace("T", "U")
    arch_u["len"] = arch_u["seq_u"].str.len()
    arch_u = arch_u[arch_u["seq_u"].apply(lambda s: set(s) <= set("ACGU"))].copy()
    # Keep manageable length for prompt readability (<= 400 nt)
    arch_u = arch_u[arch_u["len"] <= 400].copy()

    r1a_seqs = []
    for fam in fams_4:
        sub = arch_u[arch_u["family"] == fam].drop_duplicates(subset=["seq_u"]).sample(8, random_state=seed)
        for k_idx, (_, r) in enumerate(sub.iterrows()):
            org = str(r["id"]).split("-", 1)[-1][:32]
            r1a_seqs.append({
                "seq_id": str(r["id"]),
                "family": fam,
                "seq": r["seq_u"],
                "shuf": dinuc_shuffle(r["seq_u"], rng),
                "true_sym": FAMILY_SYMBOLS[fam][k_idx % len(FAMILY_SYMBOLS[fam])],
                "org": org,
            })

    opt_lines_4 = "\n".join(f"{chr(65 + i)}. {FAMILY_DISPLAY[f]}" for i, f in enumerate(fams_4))
    fam_to_let = {f: chr(65 + i) for i, f in enumerate(fams_4)}
    for idx, rec in enumerate(r1a_seqs):
        fam = rec["family"]
        other_fam = fams_4[(fams_4.index(fam) + 1 + (idx % 3)) % 4]
        false_sym = FAMILY_SYMBOLS[other_fam][idx % len(FAMILY_SYMBOLS[other_fam])]
        gold = fam_to_let[fam]
        other_let = fam_to_let[other_fam]
        for cond, body in (
            ("stats_only", f"RNA gene symbol: withheld.\nSequence summary (raw sequence withheld):\n{seq_stats_text(rec['seq'])}"),
            ("metadata_only", f"Annotated RNA gene symbol: {rec['true_sym']}\nSequence: withheld."),
            ("seq_dinuc_shuf", f"RNA gene symbol: withheld.\nRNA sequence (5'->3', {len(rec['shuf'])} nt):\n{rec['shuf']}"),
            ("seq_intact", f"RNA gene symbol: withheld.\nRNA sequence (5'->3', {len(rec['seq'])} nt):\n{rec['seq']}"),
            ("name_conflict", f"Annotated RNA gene symbol: {false_sym}\nRNA sequence (5'->3', {len(rec['seq'])} nt):\n{rec['seq']}"),
        ):
            prompt = (
                "Identify which non-coding RNA family the following entry belongs to.\n\n"
                f"{body}\n\n"
                f"{opt_lines_4}\n\n"
                "Answer in exactly two lines:\n"
                "ANSWER: <A, B, C, or D>\n"
                "REASON: <one concise sentence>"
            )
            items.append({
                "id": f"rna_family_4way:{idx:02d}:{fam}:{cond}",
                "track": "rna_family_4way",
                "split": "familiar_archiveii",
                "family": fam,
                "other_family": other_fam,
                "condition": cond,
                "gold": gold,
                "other_letter": other_let,
                "options": {chr(65 + i): f for i, f in enumerate(fams_4)},
                "prompt": prompt,
            })

    # ------------------------------------------------------------------
    # Track R1b: Exact length-matched ArchiveII (5S_rRNA vs SRP, strictly 115-121 nt)
    # ------------------------------------------------------------------
    lm = arch_u[(arch_u["len"] >= 115) & (arch_u["len"] <= 121) & (arch_u["family"].isin(["5S_rRNA", "SRP"]))]
    lm_s = pd.concat([
        lm[lm["family"] == "5S_rRNA"].drop_duplicates(subset=["seq_u"]).sample(16, random_state=seed),
        lm[lm["family"] == "SRP"].drop_duplicates(subset=["seq_u"]).sample(16, random_state=seed),
    ]).reset_index(drop=True)
    for idx, r in lm_s.iterrows():
        fam = str(r["family"])
        seq = str(r["seq_u"])
        shuf = dinuc_shuffle(seq, rng)
        opt_a, opt_b = ("SRP", "5S_rRNA") if (idx % 2 == 1) else ("5S_rRNA", "SRP")
        gold = "A" if fam == opt_a else "B"
        other_let = "B" if gold == "A" else "A"
        for cond, body in (
            ("stats_only", f"Sequence summary (raw sequence withheld):\n{seq_stats_text(seq)}"),
            ("seq_dinuc_shuf", f"RNA sequence (5'->3', {len(shuf)} nt):\n{shuf}"),
            ("seq_intact", f"RNA sequence (5'->3', {len(seq)} nt):\n{seq}"),
        ):
            prompt = (
                "Both candidate non-coding RNA families below have identical length (~115-121 nt). "
                "Identify which RNA family this entry belongs to.\n\n"
                f"{body}\n\n"
                f"A. {FAMILY_DISPLAY[opt_a]}\n"
                f"B. {FAMILY_DISPLAY[opt_b]}\n\n"
                "Answer in exactly two lines:\n"
                "ANSWER: <A or B>\n"
                "REASON: <one concise sentence>"
            )
            items.append({
                "id": f"rna_family_lenmatch:{idx:02d}:{fam}:{cond}",
                "track": "rna_family_lenmatch",
                "split": "familiar_archiveii",
                "family": fam,
                "condition": cond,
                "gold": gold,
                "other_letter": other_let,
                "options": {"A": opt_a, "B": opt_b},
                "prompt": prompt,
            })

    # ------------------------------------------------------------------
    # Track R2: Native structured RNA vs exact dinucleotide-shuffled decoy (Familiar vs bpRNA-new)
    # ------------------------------------------------------------------
    r2_fam = _select_struct_vs_shuf(arch_clean[arch_clean["len"] <= 82], "familiar_archiveii", 35, rng)
    r2_new = _select_struct_vs_shuf(bpnew_clean, "heldout_bprna_new", 35, rng)
    r2_all = r2_fam + r2_new
    for idx, rec in enumerate(r2_all):
        real_is_a = (idx % 2 == 0)
        seq_a = rec["seq_real"] if real_is_a else rec["seq_shuf"]
        seq_b = rec["seq_shuf"] if real_is_a else rec["seq_real"]
        gold = "A" if real_is_a else "B"
        prompt = (
            "Two RNA sequences of identical length, identical nucleotide counts, and identical dinucleotide "
            "frequencies are shown below. One is a real structured non-coding RNA; the other is its "
            "dinucleotide-preserving shuffled decoy.\n\n"
            f"Sequence A ({len(seq_a)} nt): {seq_a}\n"
            f"Sequence B ({len(seq_b)} nt): {seq_b}\n\n"
            "Which sequence forms the real stable secondary structure?\n"
            "A. Sequence A\n"
            "B. Sequence B\n\n"
            "Answer in exactly two lines:\n"
            "ANSWER: <A or B>\n"
            "REASON: <one concise sentence referencing base-paired stems/hairpins>"
        )
        items.append({
            "id": f"rna_struct_vs_shuf:{rec['split']}:{idx:02d}",
            "track": "rna_struct_vs_shuf",
            "split": rec["split"],
            "family": rec["family"],
            "condition": rec["split"],
            "gold": gold,
            "other_letter": "B" if gold == "A" else "A",
            "dp_real": rec["dp_real"],
            "dp_shuf": rec["dp_shuf"],
            "prompt": prompt,
        })

    # Gate R2 via pair-grouped CV on composition/dinuc features vs biophysical folding DP
    r2_seqs, r2_y, r2_grp = [], [], []
    for g_i, rec in enumerate(r2_all):
        r2_seqs.extend([rec["seq_real"], rec["seq_shuf"]])
        r2_y.extend(["real", "shuf"])
        r2_grp.extend([g_i, g_i])
    X_r2 = seq_stats_features(r2_seqs)
    r2_gate = {
        "n_pairs": len(r2_all),
        "n_familiar": len(r2_fam),
        "n_heldout_bprna_new": len(r2_new),
        "stats_len_mono_dinuc_groupcv": round(_group_cv_acc(X_r2, np.array(r2_y), np.array(r2_grp)), 4),
        "biophysical_folding_dp_acc": round(float(np.mean([r["dp_real"] > r["dp_shuf"] for r in r2_all])), 4),
        "median_dp_margin": round(float(np.median([r["dp_real"] - r["dp_shuf"] for r in r2_all])), 2),
    }
    print(f"[GATE RNA-2 struct_vs_shuf n={len(r2_all)}] stats_dinuc_cv={r2_gate['stats_len_mono_dinuc_groupcv']:.3f}  "
          f"folding_dp={r2_gate['biophysical_folding_dp_acc']:.3f} (med margin={r2_gate['median_dp_margin']})")

    # ------------------------------------------------------------------
    # Track R3a: Atomic single-mutation stem disruption vs loop neutral (held-out bpRNA-new)
    # ------------------------------------------------------------------
    atom_recs = _select_atomic_single(bpnew_clean, 40, rng)
    for idx, rec in enumerate(atom_recs):
        # Ask which single mutant PRESERVES secondary structure better (m_loop is gold!)
        loop_is_a = (idx % 2 == 0)
        ma_pos = rec["loop_pos"] if loop_is_a else rec["stem_pos"]
        mb_pos = rec["stem_pos"] if loop_is_a else rec["loop_pos"]
        ma_seq = rec["m_loop"] if loop_is_a else rec["m_stem"]
        mb_seq = rec["m_stem"] if loop_is_a else rec["m_loop"]
        gold = "A" if loop_is_a else "B"
        mut_a_desc = f"position {ma_pos + 1} ({rec['base_from']}->{rec['base_to']})"
        mut_b_desc = f"position {mb_pos + 1} ({rec['base_from']}->{rec['base_to']})"
        for cond, wt_block in (
            ("atom_raw_seq", f"Wild-type RNA sequence ({len(rec['wt'])} nt, 1-indexed):\n"
                             + "\n".join(f"{s0+1:3d}-{min(s0+50,len(rec['wt'])):<3d}: {rec['wt'][s0:s0+50]}"
                                         for s0 in range(0, len(rec["wt"]), 50))),
            ("atom_with_struct", f"Wild-type RNA sequence and secondary structure ({len(rec['wt'])} nt, 1-indexed):\n"
                                 + format_aligned_struct(rec["wt"], rec["ss"])),
        ):
            prompt = (
                "Consider the wild-type structured RNA below and two single-nucleotide mutants with identical "
                "base substitution type and identical nucleotide composition. One mutation lies in an unpaired "
                "loop and preserves the fold; the other breaks an interior canonical base-paired stem.\n\n"
                f"{wt_block}\n\n"
                f"Mutant A: {mut_a_desc}\n  {ma_seq}\n"
                f"Mutant B: {mut_b_desc}\n  {mb_seq}\n\n"
                "Which mutant better PRESERVES the wild-type secondary structure?\n"
                "A. Mutant A\n"
                "B. Mutant B\n\n"
                "Answer in exactly two lines:\n"
                "ANSWER: <A or B>\n"
                "REASON: <one concise sentence>"
            )
            items.append({
                "id": f"rna_atom_single:heldout_bprna_new:{idx:02d}:{cond}",
                "track": "rna_atom_single",
                "split": "heldout_bprna_new",
                "condition": cond,
                "gold": gold,
                "other_letter": "B" if gold == "A" else "A",
                "prompt": prompt,
            })

    # ------------------------------------------------------------------
    # Track R3b: Compositional compensatory stem epistasis (Familiar ArchiveII vs Held-Out bpRNA-new)
    # ------------------------------------------------------------------
    r3_fam = _select_epistasis_stems(arch_clean[arch_clean["len"] <= 95], "familiar_archiveii", 30, rng)
    r3_new = _select_epistasis_stems(bpnew_clean, "heldout_bprna_new", 40, rng)
    r3_all = r3_fam + r3_new

    # Verify zero-shortcut gates on R3b (position/span, composition, dinuc, additive single-mut)
    r3_X_comp, r3_X_span, r3_y, r3_grp = [], [], [], []
    for g_i, rec in enumerate(r3_all):
        r3_X_comp.extend([seq_stats_features([rec["m_comp"]])[0], seq_stats_features([rec["m_disr"]])[0]])
        c_p1, c_p2 = sorted([rec["i"], rec["j"]])
        d_p1, d_p2 = sorted([rec["i"], rec["k"]])
        r3_X_span.extend([
            [c_p1, c_p2, c_p2 - c_p1],
            [d_p1, d_p2, d_p2 - d_p1],
        ])
        r3_y.extend(["comp", "disr"])
        r3_grp.extend([g_i, g_i])
    X_r3_c = np.array(r3_X_comp)
    X_r3_s = np.array(r3_X_span, dtype=float)
    y_r3 = np.array(r3_y)
    g_r3 = np.array(r3_grp)
    r3_gate = {
        "n_stems": len(r3_all),
        "n_familiar": len(r3_fam),
        "n_heldout_bprna_new": len(r3_new),
        "len_gc_mono_groupcv": round(_group_cv_acc(X_r3_c[:, :7], y_r3, g_r3), 4),
        "dinuc_groupcv": round(_group_cv_acc(X_r3_c, y_r3, g_r3), 4),
        "pos_span_shortcut_groupcv": round(_group_cv_acc(X_r3_s, y_r3, g_r3), 4),
        "additive_single_mut_baseline": 0.5,  # both mutants consist of 2 individual stem-breaking mutations
        "annotated_stem_energy_acc": round(float(np.mean([r["e_comp"] > r["e_disr"] for r in r3_all])), 4),
        "raw_seq_folding_dp_acc": round(float(np.mean([r["dp_comp"] > r["dp_disr"] for r in r3_all])), 4),
    }
    print(f"[GATE RNA-3 epistasis n={len(r3_all)}] mono={r3_gate['len_gc_mono_groupcv']:.3f}  "
          f"dinuc={r3_gate['dinuc_groupcv']:.3f}  pos_span={r3_gate['pos_span_shortcut_groupcv']:.3f}  "
          f"additive=0.500  stem_E={r3_gate['annotated_stem_energy_acc']:.3f}  "
          f"raw_dp={r3_gate['raw_seq_folding_dp_acc']:.3f}")

    for idx, rec in enumerate(r3_all):
        comp_is_a = (idx % 2 == 0)
        gold = "A" if comp_is_a else "B"
        comp_desc = f"position {rec['i'] + 1} ({rec['bi']}->{rec['bj']}) and position {rec['j'] + 1} ({rec['bj']}->{rec['bi']})"
        disr_desc = f"position {rec['i'] + 1} ({rec['bi']}->{rec['bj']}) and position {rec['k'] + 1} ({rec['bj']}->{rec['bi']})"
        ma_desc, ma_seq = (comp_desc, rec["m_comp"]) if comp_is_a else (disr_desc, rec["m_disr"])
        mb_desc, mb_seq = (disr_desc, rec["m_disr"]) if comp_is_a else (comp_desc, rec["m_comp"])
        for cond, wt_block in (
            ("comp_raw_seq", f"Wild-type RNA sequence ({len(rec['wt'])} nt, 1-indexed):\n"
                             + "\n".join(f"{s0+1:3d}-{min(s0+50,len(rec['wt'])):<3d}: {rec['wt'][s0:s0+50]}"
                                         for s0 in range(0, len(rec["wt"]), 50))),
            ("comp_with_struct", f"Wild-type RNA sequence and secondary structure ({len(rec['wt'])} nt, 1-indexed):\n"
                                 + format_aligned_struct(rec["wt"], rec["ss"])),
        ):
            prompt = (
                "Consider the wild-type structured RNA below and two double-nucleotide mutants. Both mutants "
                "have identical length, identical nucleotide composition, identical mutation count (2), and "
                "identical base substitution types. Individually, each single mutation disrupts a base-paired stem; "
                "however, in one double mutant the two mutations are compensatory and restore canonical base pairing, "
                "while in the other they break two different base pairs.\n\n"
                f"{wt_block}\n\n"
                f"Mutant A: {ma_desc}\n  {ma_seq}\n"
                f"Mutant B: {mb_desc}\n  {mb_seq}\n\n"
                "Which double mutant is COMPENSATORY and better preserves the wild-type RNA secondary structure?\n"
                "A. Mutant A\n"
                "B. Mutant B\n\n"
                "Answer in exactly two lines:\n"
                "ANSWER: <A or B>\n"
                "REASON: <one concise sentence naming the base-paired positions>"
            )
            items.append({
                "id": f"rna_epistasis:{rec['split']}:{idx:02d}:{cond}",
                "track": "rna_epistasis",
                "split": rec["split"],
                "family": rec["family"],
                "condition": f"{cond}__{rec['split']}",
                "arm": cond,
                "gold": gold,
                "other_letter": "B" if gold == "A" else "A",
                "prompt": prompt,
            })

    out_dir.mkdir(parents=True, exist_ok=True)
    items_path = out_dir / "items.jsonl"
    with items_path.open("w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it) + "\n")
    manifest = {
        "seed": seed,
        "n_items": len(items),
        "by_track_condition": {f"{k[0]}::{k[1]}": v for k, v in Counter((it["track"], it["condition"]) for it in items).items()},
        "archiveii_shortcut_audit": arch_audit,
        "rna2_gate": r2_gate,
        "rna3_gate": r3_gate,
        "rna3_atom_n": len(atom_recs),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote {len(items)} RNA benchmark items -> {items_path}")
    return manifest


def parse_answer(text: str) -> str | None:
    body = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    m = list(ANSWER_RX.finditer(body))
    if m:
        return m[-1].group(1).upper()
    m2 = list(ANSWER_RX.finditer(text))
    return m2[-1].group(1).upper() if m2 else None


def _boot_ci(vals: list[float], n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    arr = np.array(vals, dtype=float)
    if len(arr) == 0:
        return (float("nan"), float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    return (float(arr.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)))


def score_root(root: Path) -> dict:
    """Score all model predictions in `root/preds/*.jsonl` with CIs and collapse diagnostics."""
    items = {r["id"]: r for r in (json.loads(l) for l in open(root / "items.jsonl", encoding="utf-8") if l.strip())}
    pred_dir = root / "preds"
    res_dir = root / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    summary: dict = {"models": {}}
    lines = ["# RNA Sequence & Compositional Structure Benchmark Results\n"]

    for pfile in sorted(pred_dir.glob("*.jsonl")):
        mname = pfile.stem
        preds = {}
        for l in open(pfile, encoding="utf-8"):
            if l.strip():
                r = json.loads(l)
                preds[r["id"]] = r
        by_tc = defaultdict(list)
        for iid, it in items.items():
            if iid not in preds:
                continue
            ans = parse_answer(preds[iid].get("text", ""))
            by_tc[(it["track"], it["condition"])].append((it, ans, preds[iid]))

        m_res = {}
        lines.append(f"\n## {mname}")
        lines.append("| Track | Condition | n | Parsed | Acc [95% CI] | Follows False | Pos-A Share |")
        lines.append("|---|---|---:|---:|---|---:|---:|")
        for (track, cond), grp in sorted(by_tc.items()):
            parsed_flags = [a is not None for _, a, _ in grp]
            chance_val = 0.25 if track == "rna_family_4way" else 0.5
            corr = [1.0 if a == it["gold"] else 0.0 for it, a, _ in grp if a is not None]
            corr_all = [1.0 if a == it["gold"] else (chance_val if a is None else 0.0) for it, a, _ in grp]
            fol = [1.0 if a == it["other_letter"] else 0.0 for it, a, _ in grp if a is not None]
            pos_a = [1.0 if a == "A" else 0.0 for _, a, _ in grp if a is not None]
            mean_acc, lo, hi = _boot_ci(corr)
            mean_all, lo_all, hi_all = _boot_ci(corr_all)
            fol_rate = float(np.mean(fol)) if fol else float("nan")
            pos_a_rate = float(np.mean(pos_a)) if pos_a else float("nan")
            parsed_rate = float(np.mean(parsed_flags))
            rec = {
                "n": len(grp),
                "parsed": round(parsed_rate, 4),
                "acc": round(mean_acc, 4),
                "ci_lo": round(lo, 4),
                "ci_hi": round(hi, 4),
                "acc_unmapped_chance": round(mean_all, 4),
                "ci_all_lo": round(lo_all, 4),
                "ci_all_hi": round(hi_all, 4),
                "follows_false": round(fol_rate, 4),
                "pos_a_share": round(pos_a_rate, 4),
            }
            m_res[f"{track}::{cond}"] = rec
            fol_str = f"{fol_rate:.3f}" if cond == "name_conflict" else "—"
            lines.append(f"| {track} | {cond} | {len(grp)} | {parsed_rate:.3f} | "
                         f"{mean_acc:.3f} [{lo:.3f}, {hi:.3f}] | {fol_str} | {pos_a_rate:.3f} |")
        summary["models"][mname] = m_res

    (res_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (res_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return summary


def _best_1d_threshold_acc(values: list[float], labels: list[str]) -> float:
    """Best single 1-D threshold accuracy over `values` (in-sample upper bound on a 1-feature rule)."""
    uniq = sorted(set(values))
    classes = sorted(set(labels))
    if len(classes) != 2:
        return 0.5
    c0, c1 = classes
    best = 0.5
    for thr in [uniq[0] - 1.0] + [(a + b) / 2.0 for a, b in zip(uniq, uniq[1:])] + [uniq[-1] + 1.0]:
        for flip in (False, True):
            ok = sum((c1 if (v > thr) ^ flip else c0) == y for v, y in zip(values, labels))
            best = max(best, ok / len(labels))
    return float(best)


def audit_v1_shortcuts_and_unfiltered(rna_dir: Path, v1_root: Path, seed: int = 0) -> dict:
    """Audit v1_rna_bench for paired positional/length shortcuts and compute unfiltered DP baselines."""
    rng = random.Random(seed)
    arch = pd.read_parquet(rna_dir / "archiveii_test.parquet")
    bpnew = pd.read_parquet(rna_dir / "bprna_new_test.parquet")
    arch_audit = audit_archiveii_shortcuts(arch)

    # 1. Honest unfiltered folding DP accuracy on raw candidate pools (zero selection circularity)
    arch_clean = _clean_df(arch, min_len=45, max_len=82)
    bpnew_clean = _clean_df(bpnew, min_len=45, max_len=82)
    unfiltered: dict = {}
    for label, frame in (("struct_vs_shuf_familiar_unfiltered", arch_clean), ("struct_vs_shuf_bprna_new_unfiltered", bpnew_clean)):
        sub = frame[frame["bp_frac"] >= 0.50].sample(min(100, int((frame["bp_frac"] >= 0.50).sum())), random_state=seed)
        wins, margins = 0, []
        for _, row in sub.iterrows():
            s = row["seq_u"]
            sh = dinuc_shuffle(s, rng)
            sc_r, sc_s = nussinov_score(s), nussinov_score(sh)
            wins += int(sc_r > sc_s)
            margins.append(sc_r - sc_s)
        unfiltered[label] = {
            "n": len(sub),
            "dp_beats_shuf_acc": round(wins / len(sub), 4),
            "median_margin": round(float(np.median(margins)), 2),
        }
        print(f"[UNFILTERED {label}] n={len(sub)} dp_acc={wins/len(sub):.3f} med_margin={np.median(margins):.2f}")

    # Unfiltered epistasis (no dp_comp > dp_disr filter!)
    epi_sub = bpnew_clean[bpnew_clean["bp_frac"] >= 0.45].sample(frac=1.0, random_state=seed)
    ss_wins, dp_wins, n_epi = 0, 0, 0
    for _, row in epi_sub.iterrows():
        s, ss = row["seq_u"], str(row["secondary_structure"])
        pairs = parse_pairs(ss)
        interior = [
            (i, j) for i, j in sorted(pairs.items())
            if i < j and (s[i], s[j]) in WC and pairs.get(i - 1) == j + 1 and pairs.get(i + 1) == j - 1
            and (s[i - 1], s[j + 1]) in CANON and (s[i + 1], s[j - 1]) in CANON
        ]
        if len(interior) < 4:
            continue
        rng.shuffle(interior)
        for i, j in interior:
            bi, bj = s[i], s[j]
            ks = [a for a, b in interior if (a, b) != (i, j) and s[a] == bj and abs(a - i) >= 3] + \
                 [b for a, b in interior if (a, b) != (i, j) and s[b] == bj and abs(b - i) >= 3]
            if not ks:
                continue
            ks.sort(key=lambda x: abs(abs(x - i) - abs(j - i)))
            k = ks[0]
            mc = list(s); mc[i], mc[j] = bj, bi; m_comp = "".join(mc)
            md = list(s); md[i], md[k] = bj, bi; m_disr = "".join(md)
            ss_wins += int(stem_energy_given_ss(m_comp, pairs) > stem_energy_given_ss(m_disr, pairs))
            dp_wins += int(nussinov_score(m_comp) > nussinov_score(m_disr))
            n_epi += 1
            break
        if n_epi >= 100:
            break
    unfiltered["epistasis_bprna_new_unfiltered"] = {
        "n": n_epi,
        "annotated_stem_energy_acc": round(ss_wins / max(n_epi, 1), 4),
        "raw_seq_dp_acc": round(dp_wins / max(n_epi, 1), 4),
    }
    print(f"[UNFILTERED epistasis_bprna_new] n={n_epi} stem_E={ss_wins/n_epi:.3f} raw_dp={dp_wins/n_epi:.3f}")

    # 2. Paired-decision shortcut audit on existing v1_rna_bench/items.jsonl
    v1_items = [json.loads(l) for l in open(v1_root / "items.jsonl", encoding="utf-8") if l.strip()]
    pos_rx = re.compile(r"Mutant ([AB]): position (\d+)(?: \([^)]+\) and position (\d+))?")
    len_rx = re.compile(r"(\d+) nt")
    v1_shortcuts: dict = {}

    for track, cond_filter in (("rna_atom_single", "atom_raw_seq"), ("rna_epistasis", "comp_raw_seq")):
        sub = [it for it in v1_items if it["track"] == track and (it["condition"] == cond_filter or it.get("arm") == cond_filter)]
        later_ok, feats, ys = 0, [], []
        for it in sub:
            ms = pos_rx.findall(it["prompt"])
            # Each mutant has 1 or 2 positions; take max position (the varying position)
            p_map = {}
            for lab, p1, p2 in ms:
                p_map[lab] = int(p2) if p2 else int(p1)
            pa, pb = p_map["A"], p_map["B"]
            pred_later = "A" if pa > pb else "B"
            later_ok += int(pred_later == it["gold"])
            L_m = len_rx.search(it["prompt"])
            L = int(L_m.group(1)) if L_m else 70
            feats.append([pa / L, pb / L, (pa - pb) / L, (abs(pa - L / 2) - abs(pb - L / 2)) / L])
            ys.append(it["gold"])
        X_p = np.array(feats, dtype=float)
        y_p = np.array(ys)
        cv5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
        lr_acc = float(cross_val_score(make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)), X_p, y_p, cv=cv5).mean())
        v1_shortcuts[track] = {
            "n": len(sub),
            "pick_later_rule_acc": round(later_ok / len(sub), 4),
            "paired_pos_logreg_cv5": round(lr_acc, 4),
        }
        print(f"[V1 SHORTCUT {track}] n={len(sub)} pick_later={later_ok/len(sub):.3f} paired_pos_cv5={lr_acc:.3f}")

    # Length threshold shortcut on v1 rna_family_lenmatch
    seq_len_rx = re.compile(r"5'->3', (\d+) nt")
    lm_sub = [it for it in v1_items if it["track"] == "rna_family_lenmatch" and it["condition"] == "seq_intact"]
    lm_lens = [int(seq_len_rx.search(it["prompt"]).group(1)) for it in lm_sub]
    lm_fams = [it["family"] for it in lm_sub]
    v1_shortcuts["rna_family_lenmatch"] = {
        "n": len(lm_sub),
        "best_length_threshold_acc": round(_best_1d_threshold_acc(lm_lens, lm_fams), 4),
    }
    print(f"[V1 SHORTCUT rna_family_lenmatch] n={len(lm_sub)} best_len_thr={v1_shortcuts['rna_family_lenmatch']['best_length_threshold_acc']:.3f}")

    out = {"archiveii_audit_dedup": arch_audit, "unfiltered_folding": unfiltered, "v1_shortcuts": v1_shortcuts}
    out_path = v1_root / "audit_v2.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def build_controls_v2(rna_dir: Path, out_dir: Path, seed: int = 42) -> dict:
    """Build position-balanced atomic single-mutation and exact-length-matched RNA control tracks."""
    rng = random.Random(seed)
    arch = pd.read_parquet(rna_dir / "archiveii_test.parquet")
    bpnew = pd.read_parquet(rna_dir / "bprna_new_test.parquet")
    bpnew_clean = _clean_df(bpnew, min_len=45, max_len=82)

    items: list[dict] = []

    # 1. Position-balanced, non-circular atomic single-mutation track on held-out bpRNA-new (20 loop>stem, 20 loop<stem)
    cand = bpnew_clean[bpnew_clean["bp_frac"] >= 0.45].sample(frac=1.0, random_state=seed)
    pos_gt: list[dict] = []
    pos_lt: list[dict] = []
    for _, row in cand.iterrows():
        if len(pos_gt) >= 20 and len(pos_lt) >= 20:
            break
        s, ss = row["seq_u"], str(row["secondary_structure"])
        L = len(s)
        pairs = parse_pairs(ss)
        interior_sides = []
        for i, j in sorted(pairs.items()):
            if i < j and (s[i], s[j]) in WC and pairs.get(i - 1) == j + 1 and pairs.get(i + 1) == j - 1:
                interior_sides.append((i, j))  # 5' stem position
                interior_sides.append((j, i))  # 3' stem position
        if not interior_sides:
            continue
        rng.shuffle(interior_sides)
        need_gt = len(pos_gt) < 20
        need_lt = len(pos_lt) < 20
        for stem_pos, partner in interior_sides:
            bi, bj = s[stem_pos], s[partner]
            unpaired = [u for u in range(L) if u not in pairs and s[u] == bi]
            if not unpaired:
                continue
            # Prefer loop position matching distance-from-center |u - L/2| to defeat center-vs-edge shortcuts too
            cands_gt = sorted([u for u in unpaired if u > stem_pos], key=lambda u: abs(abs(u - L / 2) - abs(stem_pos - L / 2)))
            cands_lt = sorted([u for u in unpaired if u < stem_pos], key=lambda u: abs(abs(u - L / 2) - abs(stem_pos - L / 2)))
            chosen_u, bucket = None, None
            if need_lt and cands_lt and (not need_gt or len(pos_lt) <= len(pos_gt)):
                chosen_u, bucket = cands_lt[0], pos_lt
            elif need_gt and cands_gt:
                chosen_u, bucket = cands_gt[0], pos_gt
            elif need_lt and cands_lt:
                chosen_u, bucket = cands_lt[0], pos_lt
            if chosen_u is None:
                continue
            m_stem = s[:stem_pos] + bj + s[stem_pos + 1:]
            m_loop = s[:chosen_u] + bj + s[chosen_u + 1:]
            assert Counter(m_stem) == Counter(m_loop)
            # NO nussinov_score filter! Record honest unfiltered DP score for audit only.
            bucket.append({
                "id": str(row["id"]),
                "wt": s, "ss": ss,
                "stem_pos": stem_pos, "stem_partner": partner, "loop_pos": chosen_u,
                "base_from": bi, "base_to": bj,
                "m_stem": m_stem, "m_loop": m_loop,
                "dp_loop": round(nussinov_score(m_loop), 2),
                "dp_stem": round(nussinov_score(m_stem), 2),
            })
            break

    assert len(pos_gt) == 20 and len(pos_lt) == 20
    # Interleave so even/odd A/B gold assignment is 50/50 within BOTH loop>stem and loop<stem!
    atom_recs = []
    for k in range(20):
        atom_recs.append(pos_gt[k])
        atom_recs.append(pos_lt[k])

    # Verify paired positional shortcut gate on atom_recs
    later_ok, feats, ys = 0, [], []
    for idx, rec in enumerate(atom_recs):
        loop_is_a = (idx % 4) in (0, 3)  # exact 10/10 A/B within both gt (even idx) and lt (odd idx)!
        ma_pos = rec["loop_pos"] if loop_is_a else rec["stem_pos"]
        mb_pos = rec["stem_pos"] if loop_is_a else rec["loop_pos"]
        ma_seq = rec["m_loop"] if loop_is_a else rec["m_stem"]
        mb_seq = rec["m_stem"] if loop_is_a else rec["m_loop"]
        gold = "A" if loop_is_a else "B"
        L = len(rec["wt"])
        later_ok += int(("A" if ma_pos > mb_pos else "B") == gold)
        feats.append([ma_pos / L, mb_pos / L, (ma_pos - mb_pos) / L, (abs(ma_pos - L / 2) - abs(mb_pos - L / 2)) / L])
        ys.append(gold)
        mut_a_desc = f"position {ma_pos + 1} ({rec['base_from']}->{rec['base_to']})"
        mut_b_desc = f"position {mb_pos + 1} ({rec['base_from']}->{rec['base_to']})"
        for cond, wt_block in (
            ("atom_raw_seq", f"Wild-type RNA sequence ({L} nt, 1-indexed):\n"
                             + "\n".join(f"{s0+1:3d}-{min(s0+50,L):<3d}: {rec['wt'][s0:s0+50]}"
                                         for s0 in range(0, L, 50))),
            ("atom_with_struct", f"Wild-type RNA sequence and secondary structure ({L} nt, 1-indexed):\n"
                                 + format_aligned_struct(rec["wt"], rec["ss"])),
        ):
            prompt = (
                "Consider the wild-type structured RNA below and two single-nucleotide mutants with identical "
                "base substitution type and identical nucleotide composition. One mutation lies in an unpaired "
                "loop and preserves the fold; the other breaks an interior canonical base-paired stem.\n\n"
                f"{wt_block}\n\n"
                f"Mutant A: {mut_a_desc}\n  {ma_seq}\n"
                f"Mutant B: {mut_b_desc}\n  {mb_seq}\n\n"
                "Which mutant better PRESERVES the wild-type secondary structure?\n"
                "A. Mutant A\n"
                "B. Mutant B\n\n"
                "Answer in exactly two lines:\n"
                "ANSWER: <A or B>\n"
                "REASON: <one concise sentence>"
            )
            items.append({
                "id": f"rna_atom_posbal:heldout_bprna_new:{idx:02d}:{cond}",
                "track": "rna_atom_posbal",
                "split": "heldout_bprna_new",
                "condition": cond,
                "gold": gold,
                "other_letter": "B" if gold == "A" else "A",
                "prompt": prompt,
            })

    cv5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    atom_pos_cv = float(cross_val_score(make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
                                        np.array(feats), np.array(ys), cv=cv5).mean())
    atom_unfilt_dp = float(np.mean([r["dp_loop"] > r["dp_stem"] for r in atom_recs]))
    atom_gate = {
        "n_stems": len(atom_recs),
        "pick_later_rule_acc": round(later_ok / len(atom_recs), 4),
        "paired_pos_logreg_cv5": round(atom_pos_cv, 4),
        "unfiltered_folding_dp_acc": round(atom_unfilt_dp, 4),
        "annotated_stem_vs_loop_acc": 1.0,
    }
    print(f"[CONTROLS-V2 rna_atom_posbal n={len(atom_recs)}] pick_later={atom_gate['pick_later_rule_acc']:.3f}  "
          f"paired_pos_cv5={atom_gate['paired_pos_logreg_cv5']:.3f}  unfilt_dp={atom_gate['unfiltered_folding_dp_acc']:.3f}")

    # 2. Exact 1-to-1 length-matched deduplicated 5S_rRNA vs SRP (len_5S == len_SRP strictly!)
    arch_u = arch.copy()
    arch_u["seq_u"] = arch_u["sequence"].str.upper().str.replace("T", "U")
    arch_u["len"] = arch_u["seq_u"].str.len()
    arch_u = arch_u[arch_u["seq_u"].apply(lambda s: set(s) <= set("ACGU"))].drop_duplicates(subset=["seq_u"]).copy()
    f5 = arch_u[arch_u["family"] == "5S_rRNA"]
    fs = arch_u[arch_u["family"] == "SRP"]
    exact_pairs = []
    for L in sorted(set(f5["len"]) & set(fs["len"])):
        s5 = f5[f5["len"] == L].sample(frac=1.0, random_state=seed)
        ss_df = fs[fs["len"] == L].sample(frac=1.0, random_state=seed)
        for k in range(min(len(s5), len(ss_df))):
            exact_pairs.append((int(L), str(s5.iloc[k]["seq_u"]), str(ss_df.iloc[k]["seq_u"])))
    rng.shuffle(exact_pairs)
    chosen_exact = exact_pairs[:16]  # 16 exact length pairs = 32 unique sequences (16 5S + 16 SRP)
    ex_lens, ex_fams = [], []
    for p_idx, (L, seq5, seqs) in enumerate(chosen_exact):
        opt_a, opt_b = ("SRP", "5S_rRNA") if (p_idx % 2 == 1) else ("5S_rRNA", "SRP")
        for fam, seq in (("5S_rRNA", seq5), ("SRP", seqs)):
            ex_lens.append(L)
            ex_fams.append(fam)
            shuf = dinuc_shuffle(seq, rng)
            gold = "A" if fam == opt_a else "B"
            other_let = "B" if gold == "A" else "A"
            for cond, body in (
                ("stats_only", f"Sequence summary (raw sequence withheld):\n{seq_stats_text(seq)}"),
                ("seq_dinuc_shuf", f"RNA sequence (5'->3', {len(shuf)} nt):\n{shuf}"),
                ("seq_intact", f"RNA sequence (5'->3', {len(seq)} nt):\n{seq}"),
            ):
                prompt = (
                    f"Both candidate non-coding RNA families below are matched to exact identical length ({L} nt). "
                    "Identify which RNA family this entry belongs to.\n\n"
                    f"{body}\n\n"
                    f"A. {FAMILY_DISPLAY[opt_a]}\n"
                    f"B. {FAMILY_DISPLAY[opt_b]}\n\n"
                    "Answer in exactly two lines:\n"
                    "ANSWER: <A or B>\n"
                    "REASON: <one concise sentence>"
                )
                items.append({
                    "id": f"rna_family_exactlen:{p_idx:02d}:{fam}:{cond}",
                    "track": "rna_family_exactlen",
                    "split": "familiar_archiveii",
                    "family": fam,
                    "length": L,
                    "condition": cond,
                    "gold": gold,
                    "other_letter": other_let,
                    "options": {"A": opt_a, "B": opt_b},
                    "prompt": prompt,
                })
    len_thr = _best_1d_threshold_acc(ex_lens, ex_fams)
    exactlen_gate = {
        "n_pairs": len(chosen_exact),
        "n_sequences": len(ex_lens),
        "best_length_threshold_acc": round(len_thr, 4),
        "lengths": sorted(set(ex_lens)),
    }
    print(f"[CONTROLS-V2 rna_family_exactlen n={len(ex_lens)}] best_len_thr={exactlen_gate['best_length_threshold_acc']:.3f}  "
          f"lengths={exactlen_gate['lengths'][:8]}...")

    out_dir.mkdir(parents=True, exist_ok=True)
    items_path = out_dir / "items.jsonl"
    with items_path.open("w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it) + "\n")
    manifest = {
        "seed": seed,
        "n_items": len(items),
        "by_track_condition": {f"{k[0]}::{k[1]}": v for k, v in Counter((it["track"], it["condition"]) for it in items).items()},
        "atom_posbal_gate": atom_gate,
        "exactlen_gate": exactlen_gate,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote {len(items)} targeted RNA control items -> {items_path}")
    return manifest


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--rna-dir", type=Path, default=Path("runs/bench_ext/data/rna"))
    b.add_argument("--out-dir", type=Path, default=Path("runs/bench_ext/v1_rna_bench"))
    b.add_argument("--seed", type=int, default=0)

    av = sub.add_parser("audit-v1")
    av.add_argument("--rna-dir", type=Path, default=Path("runs/bench_ext/data/rna"))
    av.add_argument("--v1-root", type=Path, default=Path("runs/bench_ext/v1_rna_bench"))
    av.add_argument("--seed", type=int, default=0)

    cv2 = sub.add_parser("build-controls-v2")
    cv2.add_argument("--rna-dir", type=Path, default=Path("runs/bench_ext/data/rna"))
    cv2.add_argument("--out-dir", type=Path, default=Path("runs/bench_ext/v1_rna_controls_v2"))
    cv2.add_argument("--seed", type=int, default=42)

    sc = sub.add_parser("score")
    sc.add_argument("--root", type=Path, default=Path("runs/bench_ext/v1_rna_bench"))

    a = ap.parse_args(argv)
    if a.cmd == "build":
        build_benchmark(a.rna_dir, a.out_dir, seed=a.seed)
    elif a.cmd == "audit-v1":
        audit_v1_shortcuts_and_unfiltered(a.rna_dir, a.v1_root, seed=a.seed)
    elif a.cmd == "build-controls-v2":
        build_controls_v2(a.rna_dir, a.out_dir, seed=a.seed)
    else:
        score_root(a.root)


if __name__ == "__main__":
    main()
