"""RegMech motif scanner (dnaharness.bm.regmech.motifs): MEME parser, exact p-value thresholds, scan
coordinates/strand/tie semantics, batch scanning, and source-motif verification.

No network: inline MEME text and synthetic motifs (downloads are monkeypatched). Tests that read the pinned
database files skip when those files are absent from the real storage root."""
from __future__ import annotations

import hashlib
import io
import itertools
import re
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dnaharness.bm.regmech import motifs as M

_REPO = Path(__file__).resolve().parents[2]
# tests/conftest.py points DNAH_ROOT at a throwaway dir; the pinned DB files live under the real root.
_REAL_ROOT = re.search(r"^root:\s*(\S+)", (_REPO / "configs" / "paths.yaml").read_text(), re.M).group(1)
_REAL_MOTIF_DIR = Path(_REAL_ROOT) / "bm" / "regmech" / "motifs"
_CFG = M.load_motifs_cfg()


def _db_present(name: str) -> bool:
    d = _CFG["databases"][name]
    files = [d["filename"]] + ([d["annotation"]["filename"]] if d.get("annotation") else [])
    return all((_REAL_MOTIF_DIR / f).exists() for f in files)


needs_jaspar = pytest.mark.skipif(not _db_present("jaspar2024"), reason="pinned JASPAR file not downloaded")
needs_hocomoco = pytest.mark.skipif(not _db_present("hocomoco11"), reason="pinned HOCOMOCO files not downloaded")

MEME_TEXT = """MEME version 4

ALPHABET= ACGT

strands: + -

Background letter frequencies
A 0.25 C 0.25 G 0.25 T 0.25

MOTIF MA9999.1 Toy1
log-odds matrix: alength= 4 w= 3 E= 0
 -0.3  1.6 -9.0 -9.0
  1.9 -9.0 -2.3 -9.0
 -9.0 -9.0 -9.0  2.0
letter-probability matrix: alength= 4 w= 3 nsites= 20 E= 0
 0.200000  0.800000  0.000000  0.000000
 0.950000  0.000000  0.050000  0.000000
 0.000000  0.000000  0.000000  1.000000
URL http://example.invalid/MA9999.1

MOTIF TOY2_HUMAN.H11MO.0.B
letter-probability matrix: alength= 4 w= 2 nsites= 154
0.1\t0.2\t0.3\t0.4
0.25\t0.25\t0.25\t0.2500001
URL http://example.invalid/TOY2
"""

_RC = str.maketrans("ACGT", "TGCA")


def _rc(s: str) -> str:
    return s.translate(_RC)[::-1]


def _consensus_motif(cons: str, motif_id: str = "CONS", name: str = "", hi: float = 0.97) -> M.Motif:
    lo = (1.0 - hi) / 3.0
    p = np.full((len(cons), 4), lo)
    for i, c in enumerate(cons):
        p[i, "ACGT".index(c)] = hi
    return M.Motif(motif_id, name or motif_id, "test", "t1", p)


def _wq(pwm, res=0.001) -> np.ndarray:
    return np.rint(np.asarray(pwm) / res).astype(np.int64)


def _ref_window(word: str, wq: np.ndarray) -> int:
    return int(sum(wq[i, "ACGT".index(c)] for i, c in enumerate(word)))


# ----------------------------------------------------------------------------------------------- parser

def test_load_meme_inline_two_motifs(tmp_path):
    ms = M.load_meme(MEME_TEXT, source="toy", revision="r1")
    assert [m.motif_id for m in ms] == ["MA9999.1", "TOY2_HUMAN.H11MO.0.B"]
    assert [m.name for m in ms] == ["Toy1", "TOY2_HUMAN.H11MO.0.B"]  # no alternate name -> id
    assert all(m.source == "toy" and m.revision == "r1" for m in ms)
    assert ms[0].probs.shape == (3, 4) and ms[1].probs.shape == (2, 4) and ms[0].length == 3
    for m in ms:
        np.testing.assert_allclose(m.probs.sum(axis=1), 1.0, atol=1e-12)
    np.testing.assert_allclose(ms[0].probs[0], [0.2, 0.8, 0.0, 0.0])  # the log-odds block was skipped
    with pytest.raises(ValueError):
        ms[0].probs[0, 0] = 0.5  # read-only
    p = tmp_path / "toy.meme"
    p.write_text(MEME_TEXT)
    assert M.load_meme(p, "toy", "r1") == ms
    assert M.load_meme(str(p), "toy", "r1") == ms


@pytest.mark.parametrize("bad", [
    MEME_TEXT.replace(" 0.950000  0.000000  0.050000  0.000000", " 0.95 0.05 0.0"),          # 3 values
    MEME_TEXT.replace("w= 3 nsites= 20", "w= 4 nsites= 20"),                                  # truncated
    MEME_TEXT.replace("MOTIF TOY2_HUMAN.H11MO.0.B", "MOTIF MA9999.1"),                       # duplicate id
    MEME_TEXT.replace("ALPHABET= ACGT", "ALPHABET= ACDEFGHIKLMNPQRSTVWY"),                    # protein
    MEME_TEXT.replace("0.1\t0.2\t0.3\t0.4", "0.1\t0.2\t0.3\t0.9"),                            # row sum 1.5
    "MEME version 4\n\nMOTIF X\nURL nothing\n",                                               # no matrix
    "MEME version 4\n\nALPHABET= ACGT\n",                                                     # no motifs
])
def test_load_meme_rejects_malformed(bad):
    with pytest.raises(ValueError):
        M.load_meme(bad, "toy", "r1")


def test_motif_validation():
    with pytest.raises(ValueError):
        M.Motif("x", "x", "s", "r", np.ones((3, 3)) / 3)
    with pytest.raises(ValueError):
        M.Motif("x", "x", "s", "r", np.full((2, 4), 0.5))
    m = M.Motif("x", "x", "s", "r", np.full((2, 4), 0.25))
    assert hash(m) == hash(M.Motif("x", "x", "s", "r", np.full((2, 4), 0.25)))


# ----------------------------------------------------------------------------------------------- thresholds

def _brute_threshold(wq: np.ndarray, bg: np.ndarray, p: float):
    """Smallest attained integer score K with P(S >= K) <= p by enumerating all 4^L words (None if none)."""
    L = wq.shape[0]
    scores, probs = [], []
    for word in itertools.product(range(4), repeat=L):
        scores.append(sum(wq[i, b] for i, b in enumerate(word)))
        probs.append(float(np.prod([bg[b] for b in word])))
    scores, probs = np.asarray(scores), np.asarray(probs)
    best = None
    for s in sorted(set(scores.tolist()), reverse=True):
        if probs[scores >= s].sum() <= p * (1 + 1e-9):
            best = s
        else:
            break
    return best, scores


@pytest.mark.parametrize("bg", [M.UNIFORM, (0.3, 0.2, 0.2, 0.3)])
def test_threshold_matches_brute_force(bg):
    rng = np.random.default_rng(7)
    probs = rng.dirichlet(np.full(4, 0.6), size=5)
    pwm = M.log_odds(probs, background=bg)
    wq = _wq(pwm)
    bgv = np.asarray(bg, dtype=float)
    for p in [1.0, 0.5, 0.1, 0.05, 0.01, 7 / 1024, 3 / 1024, 2e-3, 1 / 1024, 1e-3, 5e-4, 1e-6]:
        k, _ = _brute_threshold(wq, bgv, p)
        got = M.score_distribution_threshold(pwm, p, background=bg)
        if k is None:  # unattainable: one grid step above the max
            assert got == (int(wq.max(axis=1).sum()) + 1) / 1000
        else:
            assert got == k / 1000, (p, got, k)
    # Against the UNROUNDED matrix the threshold differs by at most the rounding budget.
    exact = np.array([sum(pwm[i, b] for i, b in enumerate(w)) for w in itertools.product(range(4), repeat=5)])
    wprob = np.array([np.prod([bgv[b] for b in w]) for w in itertools.product(range(4), repeat=5)])
    for p in [0.5, 0.1, 0.01, 2e-3]:
        cand = sorted(set(exact.tolist()), reverse=True)
        s_e = None
        for s in cand:
            if wprob[exact >= s].sum() <= p * (1 + 1e-9):
                s_e = s
            else:
                break
        assert abs(M.score_distribution_threshold(pwm, p, background=bg) - s_e) <= 5 * 0.001 + 0.001


def test_threshold_edges():
    m = _consensus_motif("GATTACA")
    pwm = M.log_odds(m)
    wq = _wq(pwm)
    assert M.score_distribution_threshold(pwm, 1.0) == wq.min(axis=1).sum() / 1000
    top = M.score_distribution_threshold(pwm, 1e-9)  # 4^-7 > 1e-9: unattainable
    assert top == (wq.max(axis=1).sum() + 1) / 1000
    assert M.scan("CC" + "GATTACA" + "CC", pwm, top) == []
    for bad in (0.0, -1e-3, 1.5):
        with pytest.raises(ValueError):
            M.score_distribution_threshold(pwm, bad)
    assert M.score_distribution_threshold(m, 1e-3) == M.score_distribution_threshold(pwm, 1e-3)  # Motif accepted


def test_log_odds_convention():
    p = np.array([[0.997, 0.001, 0.001, 0.001], [0.25, 0.25, 0.25, 0.25]])
    w = M.log_odds(p)
    pp = (p + 0.001) / 1.004
    np.testing.assert_allclose(w, np.log2(pp / 0.25))
    np.testing.assert_allclose(w[1], 0.0, atol=1e-12)
    with pytest.raises(ValueError):
        M.log_odds(np.array([[1.0, 0, 0, 0]]), pseudo=0.0)


# ----------------------------------------------------------------------------------------------- scan semantics

def test_scan_planted_forward_and_reverse():
    m = _consensus_motif("GATTACA")
    pwm = M.log_odds(m)
    top = _wq(pwm).max(axis=1).sum() / 1000
    seq = "C" * 5 + "GATTACA" + "C" * 10 + _rc("GATTACA") + "C" * 5
    hits = M.scan(seq, pwm, top)
    assert hits == [M.Hit(5, 12, "+", top), M.Hit(22, 29, "-", top)]
    assert seq[5:12] == "GATTACA" and _rc(seq[22:29]) == "GATTACA"
    assert M.scan(seq, pwm, top, both_strands=False) == [M.Hit(5, 12, "+", top)]
    assert M.best_hit(seq, pwm) == M.Hit(5, 12, "+", top)
    assert M.scan(seq.lower(), m, top) == hits  # case-insensitive; Motif accepted (default log-odds)


def test_scan_matches_reference_scorer():
    rng = np.random.default_rng(3)
    seq = "".join(rng.choice(list("ACGT"), size=300))
    m = M.Motif("r", "r", "test", "t1", rng.dirichlet(np.full(4, 0.4), size=9))
    pwm = M.log_odds(m)
    wq = _wq(pwm)
    thr = M.score_distribution_threshold(pwm, 0.02)
    expect = []
    for t in range(len(seq) - 9 + 1):
        f, r = _ref_window(seq[t:t + 9], wq), _ref_window(_rc(seq[t:t + 9]), wq)
        if f / 1000 >= thr:
            expect.append(M.Hit(t, t + 9, "+", f / 1000))
        if r / 1000 >= thr:
            expect.append(M.Hit(t, t + 9, "-", r / 1000))
    hits = M.scan(seq, pwm, thr)
    assert hits == expect and len(hits) > 0
    assert [(h.start, h.strand) for h in hits] == sorted((h.start, h.strand) for h in hits)


def test_palindrome_and_tie_rules():
    m = _consensus_motif("GAATTC")  # palindromic consensus, symmetric PWM
    pwm = M.log_odds(m)
    top = _wq(pwm).max(axis=1).sum() / 1000
    seq = "CCCC" + "GAATTC" + "CCCC" + "GAATTC" + "CCCC"
    hits = M.scan(seq, pwm, top)
    assert [(h.start, h.strand) for h in hits] == [(4, "+"), (4, "-"), (14, "+"), (14, "-")]
    assert M.best_hit(seq, pwm) == M.Hit(4, 10, "+", top)  # leftmost start, then '+' before '-'
    # Equal scores: a '-' site left of a '+' site wins on start.
    g = M.log_odds(_consensus_motif("GATTACA"))
    s2 = "CC" + _rc("GATTACA") + "CCCC" + "GATTACA" + "CC"
    assert M.best_hit(s2, g).start == 2 and M.best_hit(s2, g).strand == "-"
    assert M.best_hit(s2, g, both_strands=False).start == 13
    # Two equal forward sites: leftmost.
    assert M.best_hit("GATTACA" + "CCC" + "GATTACA", g).start == 0
    assert M.best_hit("GATT", g) is None


def test_non_acgt_raises():
    pwm = M.log_odds(_consensus_motif("GATTACA"))
    for fn in (lambda s: M.scan(s, pwm, 0.0), lambda s: M.best_hit(s, pwm),
               lambda s: M.relative_best_score(s, pwm)):
        with pytest.raises(ValueError):
            fn("ACGTNACGTACGT")
    with pytest.raises(ValueError, match="s2"):
        M.scan_many({"s1": "ACGTACGTAC", "s2": "ACGRACGTAC"}, [_consensus_motif("GATTACA")], 0.01)


def test_relative_best_score():
    pwm = M.log_odds(_consensus_motif("GATTACA"))
    assert M.relative_best_score("TT" + "GATTACA" + "TT", pwm) == 1.0
    assert M.relative_best_score("TT" + _rc("GATTACA") + "TT", pwm) == 1.0  # both strands
    one_mm = M.relative_best_score("TT" + "GATCACA" + "TT", pwm)
    assert 0.5 < one_mm < 1.0
    assert M.relative_best_score("GATTAC", pwm) == 0.0  # shorter than the motif: no partial overlap


# ----------------------------------------------------------------------------------------------- scan_many

def test_scan_many_equals_scan():
    rng = np.random.default_rng(11)
    seqs = {f"s{i}": "".join(rng.choice(list("ACGT"), size=n)) for i, n in enumerate([60, 60, 45, 8, 60, 3])}
    motifs = [M.Motif(f"m{L}", f"N{L}", "test", "t1", rng.dirichlet(np.full(4, 0.5), size=L)) for L in (5, 9, 12)]
    df = M.scan_many(seqs, motifs, 0.01, n_jobs=1)
    assert list(df.columns) == ["seq_id", "motif_id", "name", "start", "end", "strand", "score", "threshold"]
    rows = []
    for m in motifs:
        pwm = M.log_odds(m)
        thr = M.score_distribution_threshold(pwm, 0.01)
        for sid, s in seqs.items():
            for h in M.scan(s, pwm, thr):
                rows.append((sid, m.motif_id, m.name, h.start, h.end, h.strand, h.score, thr))
    ref = pd.DataFrame(rows, columns=df.columns).sort_values(["seq_id", "motif_id", "start", "strand"])
    assert len(df) == len(ref) > 0
    assert list(df.itertuples(index=False, name=None)) == list(ref.itertuples(index=False, name=None))
    pd.testing.assert_frame_equal(df, M.scan_many(seqs, motifs, 0.01, n_jobs=4))
    empty = M.scan_many({"a": "ACGT"}, motifs[1:], 0.01)
    assert len(empty) == 0 and list(empty.columns) == list(df.columns)


# ----------------------------------------------------------------------------------------------- name matching

def test_match_source_names_quality_order():
    def mk(mid, name=None):
        return M.Motif(mid, name or mid, "hocomoco11", "v11", np.full((3, 4), 0.25))
    motifs = [mk("FOO_HUMAN.H11MO.0.C"), mk("FOO_HUMAN.H11MO.1.A"), mk("FOO_HUMAN.H11MO.0.A"),
              mk("P53_HUMAN.H11MO.0.A", "TP53"), mk("BAR_HUMAN.H11MO.0.B")]
    got = M.match_source_names(["FOO", "TP53", "NOPE", "BAR"], motifs)
    assert got == {"FOO": ["FOO_HUMAN.H11MO.0.A", "FOO_HUMAN.H11MO.1.A", "FOO_HUMAN.H11MO.0.C"],
                   "TP53": ["P53_HUMAN.H11MO.0.A"], "NOPE": [], "BAR": ["BAR_HUMAN.H11MO.0.B"]}
    assert M.match_source_names(["P53"], motifs) == {"P53": ["P53_HUMAN.H11MO.0.A"]}  # id-prefix rule


# ----------------------------------------------------------------------------------------------- verification

SITE_A, SITE_B = "CACGTGAC", "TGACTCAT"


def _put(s: str, pos: int, site: str) -> str:
    return s[:pos] + site + s[pos + len(site):]


def test_verify_source_motifs_synthetic():
    rng = np.random.default_rng(5)
    mA = _consensus_motif(SITE_A, "AAA_HUMAN.H11MO.0.A", "AAA")
    mA_c = _consensus_motif("GGGGCCCCGG", "AAA_HUMAN.H11MO.0.C", "AAA")  # second, lower-quality match
    mB = _consensus_motif(SITE_B, "BBB_HUMAN.H11MO.0.B", "BBB")
    motifs = [mA, mA_c, mB]
    pvalue = 1e-3
    thr = {m.motif_id: M.score_distribution_threshold(M.log_odds(m), pvalue) for m in motifs}
    while True:  # a background with no hit of any test motif (deterministic seed; precondition)
        filler = "".join(rng.choice(list("ACGT"), size=160))
        if not any(M.scan(filler, M.log_odds(m), thr[m.motif_id]) for m in motifs):
            break
    wt = _put(_put(filler, 20, SITE_A), 80, SITE_B)             # A window [19, 29), B window [79, 89)
    a_gone, b_gone = filler[20:28], filler[80:88]                # "scramble" = restore background bases
    s10, s01 = _put(wt, 20, a_gone), _put(wt, 80, b_gone)
    s11 = _put(s10, 80, b_gone)
    fams = pd.DataFrame([
        # f1: both sites present in WT and disrupted in single and double states
        dict(family_id="f1", motif_a="AAA", motif_b="BBB", insert_00=wt, insert_10=s10, insert_01=s01,
             insert_11=s11),
        # f2: A's single state left unchanged (identity-like); B's name has no motif
        dict(family_id="f2", motif_a="AAA", motif_b="NOPE", insert_00=wt, insert_10=wt, insert_01=s01,
             insert_11=s11),
        # f3: A disrupted in its window but a new A site created elsewhere in the single state
        dict(family_id="f3", motif_a="AAA", motif_b="BBB", insert_00=wt, insert_10=_put(s10, 120, SITE_A),
             insert_01=s01, insert_11=s11),
    ])
    for f in ("win_a_start", "win_a_end", "win_b_start", "win_b_end"):
        fams[f] = {"win_a_start": 19, "win_a_end": 29, "win_b_start": 79, "win_b_end": 89}[f]
    fams["identity_control"] = [False, True, False]
    df = M.verify_source_motifs(fams, motifs, pvalue)
    assert list(df.columns[:11]) == ["family_id", "role", "source_name", "motif_ids_tried", "best_motif_id",
                                     "hit_in_window", "wt_best_score_in_window", "disrupted", "double_disrupted",
                                     "created_elsewhere", "name_unmatched"]
    r = df.set_index(["family_id", "role"])
    top_a = _wq(M.log_odds(mA)).max(axis=1).sum() / 1000
    f1a = r.loc[("f1", "A")]
    assert f1a.hit_in_window and f1a.disrupted and f1a.double_disrupted and not f1a.created_elsewhere
    assert f1a.best_motif_id == "AAA_HUMAN.H11MO.0.A"
    assert f1a.motif_ids_tried == "AAA_HUMAN.H11MO.0.A;AAA_HUMAN.H11MO.0.C"
    assert f1a.wt_best_score_in_window == top_a and f1a.wt_best_start == 20 and f1a.match_rule == "id_prefix"
    f1b = r.loc[("f1", "B")]
    assert f1b.hit_in_window and f1b.disrupted and f1b.double_disrupted and f1b.single_state == "01"
    f2a = r.loc[("f2", "A")]
    assert f2a.hit_in_window and not f2a.disrupted and f2a.double_disrupted
    f2b = r.loc[("f2", "B")]
    assert f2b.name_unmatched and f2b.motif_ids_tried == "" and not f2b.hit_in_window and f2b.best_motif_id == ""
    f3a = r.loc[("f3", "A")]
    assert f3a.hit_in_window and f3a.disrupted and f3a.created_elsewhere

    s = M.summarize_verification(df)
    assert s["n_rows"] == 6 and s["n_families"] == 3
    assert s["unmatched_names"] == ["NOPE"] and s["n_unmatched_names"] == 1
    assert s["n_hit_in_window"] == 5 and s["n_disrupted_among_hits"] == 4
    assert s["frac_disrupted_among_hits"] == 0.8
    assert s["per_source_name"]["AAA"]["n_disrupted_among_hits"] == 2
    assert s["excluding_identity_control"]["n_rows"] == 4
    assert s["by_role"]["B"]["n_matched_rows"] == 2


# ----------------------------------------------------------------------------------------------- pinned DB plumbing

def test_scanner_definition_matches_config():
    sc = _CFG["scanner"]
    sd = M.SCANNER_DEFINITION
    assert sc["scanner_id"] == sd["scanner_id"] == M.SCANNER_ID
    assert sc["pseudo"] == sd["pseudo"] and sc["resolution"] == sd["resolution"]
    assert sc["background"] == sd["background"] and sc["log_base"] == sd["log_base"] == 2
    assert set(_CFG["databases"]) == set(M.DB_NAMES)


def test_load_db_sha_mismatch_and_missing(tmp_path):
    fn = _CFG["databases"]["jaspar2024"]["filename"]
    with pytest.raises(FileNotFoundError):
        M.load_db("jaspar2024", cache_dir=tmp_path, download=False)
    (tmp_path / fn).write_text(MEME_TEXT)
    with pytest.raises(M.MotifDBIntegrityError):
        M.load_db("jaspar2024", cache_dir=tmp_path, download=False)


def test_load_db_download_part_rename(tmp_path, monkeypatch):
    payload = MEME_TEXT.encode()
    sha = hashlib.sha256(payload).hexdigest()
    cfg = {"databases": {"jaspar2024": {"url": "https://example.invalid/toy.meme", "filename": "toy.meme",
                                        "sha256": sha, "revision": "toy-r1", "n_motifs": 2, "format": "meme"}}}
    calls = []

    def fake_urlopen(req, timeout=None):
        calls.append(req.full_url)
        return io.BytesIO(payload)

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    ms = M.load_db("jaspar2024", cache_dir=tmp_path, cfg=cfg)
    assert [m.motif_id for m in ms] == ["MA9999.1", "TOY2_HUMAN.H11MO.0.B"] and ms[0].revision == "toy-r1"
    assert (tmp_path / "toy.meme").exists() and not (tmp_path / "toy.meme.part").exists()
    M.load_db("jaspar2024", cache_dir=tmp_path, cfg=cfg)
    assert len(calls) == 1  # present -> no re-download, but sha re-verified
    bad = {"databases": {"jaspar2024": dict(cfg["databases"]["jaspar2024"], filename="x.meme", sha256="0" * 64)}}
    with pytest.raises(M.MotifDBIntegrityError):
        M.load_db("jaspar2024", cache_dir=tmp_path, cfg=bad)
    assert not (tmp_path / "x.meme").exists()  # unverified bytes never take the final name
    cfg["databases"]["jaspar2024"]["n_motifs"] = 3
    with pytest.raises(M.MotifDBIntegrityError):
        M.load_db("jaspar2024", cache_dir=tmp_path, cfg=cfg)


@needs_jaspar
def test_pinned_jaspar_loads():
    ms = M.load_db("jaspar2024", cache_dir=_REAL_MOTIF_DIR, download=False)
    assert len(ms) == _CFG["databases"]["jaspar2024"]["n_motifs"] == 879
    assert all(re.fullmatch(r"MA\d{4}\.\d+", m.motif_id) for m in ms)
    assert max(abs(m.probs.sum(axis=1) - 1).max() for m in ms) < 1e-12


@needs_hocomoco
def test_pinned_hocomoco_resolves_source_names():
    ms = M.load_db("hocomoco11", cache_dir=_REAL_MOTIF_DIR, download=False)
    assert len(ms) == 401
    names = ("AHR ASCL1 ATF1 ATF4 ATF6 CBFB CDX2 CEBPA CEBPD DLX3 ERG FOXA1 GATA3 GLI3 GRHL2 HOXA1 HSF1 KLF12 LEF1 "
             "MAFB MTF1 NFKB1 NR2C1 NR2F1 OVOL1 POU1F1 RELA RFX5 SMAD3 SOX17 TAF1 TBX21 TFAP2A TP53 VDR ZBTB6 "
             "ZFP42 ZFX").split()
    got = M.match_source_names(names, ms)
    assert all(got[n] for n in names)
    by_id = {m.motif_id: m for m in ms}
    assert all(by_id[i].name == n for n in names for i in got[n])  # every match is the same gene (annotation)
    prefix_only = {n for n in names if not any(i.startswith(n + "_HUMAN") for i in got[n])}
    assert prefix_only == {"ATF6", "CBFB", "HOXA1", "NR2F1", "POU1F1", "RELA", "TFAP2A", "TP53"}
    assert got["TP53"] == ["P53_HUMAN.H11MO.0.A"] and got["TBX21"] == ["TBX21_HUMAN.H11MO.0.A"]
