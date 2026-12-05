"""ESM2 features for family D's atom probe: can a protein language model read single-mutant ddG?

    PYTHONPATH=src DNAH_ROOT=$R $R/envs/bm-brp/bin/python -m dnaharness.bm.families.addcomp.esm_atoms

WHY THIS EXISTS
---------------
The probe-stage gate came back INCONCLUSIVE on its own pre-registered precondition: with hand
features only, `atom_probe` was 0.538 balanced accuracy (Spearman 0.140) against a registered bar of
0.70. That makes `harness_premium` uninterpretable rather than negative -- R's single ingredient was
at chance, so "decomposing does not help" was not a thing the measurement could say. The registered
rule is explicit that this is a method failure, never a finding about the models.

Hand features (position, residue chemistry, a local hydropathy window) are simply the wrong
instrument for ddG. The requirement being tested is whether the SEQUENCE carries the atoms, and the
literature answer is that it does: masked-marginal scores from the ESM family reach Spearman ~0.4-0.5
on MegaScale ddG zero-shot. So the atom probe needs a representation that can actually see it.

WHY IT IS CHEAP
---------------
The corpus is 189 domains and 10,673 residues, and the double-mutant library is focused: only **870
distinct mutated sites**, which cover all 15,229 distinct substitutions. A masked-marginal needs one
forward pass per SITE, not per residue and not per substitution, so the whole job is ~1,059 passes of
a 70-token sequence. That runs on CPU in minutes and never queues for a GPU. (870 sites over 189
domains is a median of 4.6 per domain, which is section 13's focused-library finding seen from
another angle.)

FEATURES, AND WHY EACH
----------------------
  esm_mask_marg   log p(mt | x with position i masked) - log p(wt | same). The ProteinGym-standard
                  zero-shot variant score; the primary signal.
  esm_wt_marg     the same ratio from a single UNMASKED pass. Cheaper, weaker, and kept because the
                  two disagreeing is itself diagnostic of how much the model leans on the WT residue.
  esm_wt_lp       log p(wt) at the masked position: how confident the model is in the wild type,
                  i.e. a conservation signal independent of which substitution is asked about.
  esm_entropy     entropy of the masked distribution over the 20 residues: site tolerance.

Only `esm_mask_marg` and `esm_wt_marg` depend on the substitution; the other two are site features
shared by every substitution at that site, which is why the item-level bootstrap clusters by domain.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from dnaharness.bm.families.addcomp import common as G

AA = "ACDEFGHIKLMNPQRSTVWY"
MODEL = os.environ.get("DNAH_ESM2", "facebook/esm2_t36_3B_UR50D")
OUT = G.FAM / "esm" / "esm2_sites.npz"
FEATS = ("esm_mask_marg", "esm_wt_marg", "esm_wt_lp", "esm_entropy")


def sites_needed(triples: Sequence[dict]) -> Tuple[Dict[str, str], List[Tuple[str, int]]]:
    """(domain -> sequence, sorted [(domain, 1-based position)]) for every position any double mutates."""
    seqs: Dict[str, str] = {}
    sites = set()
    for t in triples:
        seqs[t["domain"]] = t["seq"]
        for w in ("a", "b"):
            sites.add((t["domain"], int(t[f"pos_{w}"])))
    return seqs, sorted(sites)


def _logprobs(model, tok, seqs: Sequence[str], device, aa_ids) -> np.ndarray:
    """(len(seqs), 20) log-softmax over the 20 standard residues at each sequence's MASKED position.

    Every sequence in a batch must carry exactly one mask token; the row returned is that position's.
    """
    import torch
    enc = tok(list(seqs), return_tensors="pt", padding=True)
    enc = {k: v.to(device) for k, v in enc.items()}
    with torch.no_grad():
        logits = model(**enc).logits                       # (B, T, V)
    out = []
    for b in range(logits.shape[0]):
        pos = (enc["input_ids"][b] == tok.mask_token_id).nonzero()
        idx = int(pos[0, 0]) if len(pos) else 1
        lp = torch.log_softmax(logits[b, idx].float(), dim=-1)
        out.append(lp[aa_ids].cpu().numpy())
    return np.asarray(out, dtype=np.float32)


def compute(triples: Sequence[dict], batch: int = 8, device: Optional[str] = None,
            out: Optional[Path] = None) -> dict:
    import torch
    from transformers import AutoTokenizer, EsmForMaskedLM

    seqs, sites = sites_needed(triples)
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[esm] {len(seqs)} domains, {len(sites)} mutated sites, device={dev}, model={MODEL}",
          flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL)
    # No dtype kwarg: transformers renamed `torch_dtype` to `dtype` between versions and `bm-brp`
    # predates the rename, so passing either name is a TypeError on one of them. Load at the
    # checkpoint's own dtype and cast afterwards, which both versions accept.
    model = EsmForMaskedLM.from_pretrained(MODEL)
    model = model.to(device=dev, dtype=torch.float32 if dev == "cpu" else torch.bfloat16).eval()
    aa_ids = [tok.convert_tokens_to_ids(a) for a in AA]

    # One UNMASKED pass per domain gives the wt-marginal for every position at once.
    wt_lp: Dict[str, np.ndarray] = {}
    doms = sorted(seqs)
    for i in range(0, len(doms), batch):
        chunk = doms[i:i + batch]
        enc = tok([seqs[d] for d in chunk], return_tensors="pt", padding=True)
        enc = {k: v.to(dev) for k, v in enc.items()}
        with torch.no_grad():
            logits = model(**enc).logits
        for b, d in enumerate(chunk):
            lp = torch.log_softmax(logits[b].float(), dim=-1)[:, aa_ids].cpu().numpy()
            wt_lp[d] = lp[1:1 + len(seqs[d])]              # strip <cls>; rows are 0-based positions
        print(f"[esm] wt pass {min(i + batch, len(doms))}/{len(doms)}", flush=True)

    # One MASKED pass per mutated site.
    mask_rows = np.zeros((len(sites), 20), dtype=np.float32)
    for i in range(0, len(sites), batch):
        chunk = sites[i:i + batch]
        batch_seqs = []
        for dom, pos in chunk:
            s = seqs[dom]
            batch_seqs.append(s[:pos - 1] + tok.mask_token + s[pos:])
        mask_rows[i:i + len(chunk)] = _logprobs(model, tok, batch_seqs, dev, aa_ids)
        print(f"[esm] masked pass {min(i + batch, len(sites))}/{len(sites)}", flush=True)

    keys = np.asarray([f"{d}|{p}" for d, p in sites])
    wt_rows = np.asarray([wt_lp[d][p - 1] for d, p in sites], dtype=np.float32)
    path = out or OUT
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, sites=keys, mask_lp=mask_rows, wt_lp=wt_rows, model=np.asarray([MODEL]))
    print(f"[esm] -> {path}  ({len(keys)} sites)")
    return {"sites": keys, "mask_lp": mask_rows, "wt_lp": wt_rows}


def load(path: Optional[Path] = None) -> Optional[Dict[str, np.ndarray]]:
    p = path or OUT
    if not p.exists():
        return None
    z = np.load(p, allow_pickle=False)
    idx = {k: i for i, k in enumerate(z["sites"].tolist())}
    return {"index": idx, "mask_lp": z["mask_lp"], "wt_lp": z["wt_lp"]}


def features(store: Optional[dict], domain: str, pos: int, wt: str, mt: str) -> Dict[str, float]:
    """The four ESM features for one substitution; NaN when the site is absent.

    NaN rather than 0.0 on purpose: sklearn's histogram gradient boosting handles missing values
    natively, while a zero would be a specific and wrong claim (a neutral substitution at a
    maximally tolerant site).
    """
    nan = {k: float("nan") for k in FEATS}
    if store is None:
        return nan
    i = store["index"].get(f"{domain}|{pos}")
    if i is None or wt not in AA or mt not in AA:
        return nan
    m, w = store["mask_lp"][i], store["wt_lp"][i]
    wi, mi = AA.index(wt), AA.index(mt)
    p = np.exp(m - m.max())
    p = p / p.sum()
    return {"esm_mask_marg": float(m[mi] - m[wi]),
            "esm_wt_marg": float(w[mi] - w[wi]),
            "esm_wt_lp": float(m[wi]),
            "esm_entropy": float(-(p * np.log(p + 1e-12)).sum())}


def main(argv: Optional[Sequence[str]] = None) -> int:
    from dnaharness.bm.families.addcomp import step0 as S0
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default=None)
    ap.add_argument("--force", action="store_true",
                    help="recompute even if the store exists (default: skip, so two queued jobs "
                         "racing for the same output cannot duplicate ~1,059 forward passes)")
    a = ap.parse_args(argv)
    if OUT.exists() and not a.force:
        z = load()
        print(f"[esm] {OUT} already holds {len(z['index'])} sites; nothing to do (--force to redo)")
        return 0
    compute(S0.load_triples(), batch=a.batch, device=a.device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
