"""Pinned PubChem compound identity for D06 <-> D11 lineage (GX-b, DR-031 §7).

D11 (Tahoe) ships a PubChem CID per drug; D06 (sci-Plex3) ships names only. Identity is the PubChem **parent**
compound (salt forms and mixtures collapse to their parent):

1. D06 names are resolved with PUG REST ``compound/name/<name>/cids`` in the order of :func:`name_queries` (the
   full source name first, then alias-free forms, e.g. ``Givinostat (ITF2357)`` -> ``Givinostat``);
2. every CID (D06 resolved, D11 shipped) is mapped to its parent with ``compound/cid/<cid>/cids?cids_type=parent``.

Every raw response is written to ``$PE/raw/REF_PUBCHEM/`` with a receipt (sha256 of the response file, retrieval
time, endpoint), and the link rule reads only that pinned file. A name that does not resolve is linked only by exact
normalized-name equality (lower case, whitespace collapsed). Network access happens only in :func:`fetch`.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

BASE = "https://pubchem.ncbi.nlm.nih.gov/rest/pug"
USER_AGENT = "perturb-eval/0.1 (research pipeline)"
REGISTRY = "pubchem_identity.v1.json"


def norm_name(s: str) -> str:
    return " ".join(str(s).split()).lower()


def name_queries(name: str) -> list[str]:
    """Ordered PubChem name queries (the first that resolves wins; nothing fuzzier):
    the source name; '?' (an encoding artifact for a lost space, e.g. ``Glesatinib?(MGCD265)``) read as a space;
    every parenthetical alias removed (``Rucaparib (AG-014699,PF-01367338) phosphate`` -> ``Rucaparib phosphate``);
    the text before the first parenthesis."""
    norm = lambda x: " ".join(str(x).split())  # noqa: E731
    base = norm(name)
    cands = [base, norm(base.replace("?", " "))]
    nq = cands[-1]
    # only alias-style groups (preceded by a space): stereo/charge prefixes such as "(+)-JQ1" or "(R)-" are kept
    cands.append(norm(re.sub(r"\s\([^()]*\)(?=\s|$)", " ", nq)))
    m = re.search(r"\s\(", nq)
    if m:
        cands.append(norm(nq[:m.start()]))
    out: list[str] = []
    for c in cands:
        if c and c not in out:
            out.append(c)
    return out


def _get(url: str, opener: Callable[[str], bytes] | None = None, tries: int = 4) -> dict[str, Any] | None:
    """JSON or None for a 404. PubChem occasionally answers 404/503 under load, so every failure (a 404 included) is
    retried with back-off before it counts; a persistent 404 is "not found"."""
    if opener is not None:
        return opener(url)
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            if k + 1 < tries and e.code in (404, 429, 500, 503):
                time.sleep(1.5 * (k + 1))
                continue
            if e.code == 404:
                return None
            raise
        except urllib.error.URLError:
            if k + 1 < tries:
                time.sleep(2.0 * (k + 1))
                continue
            raise
    return None


def fetch(d06_names: list[str], d11_cids: dict[str, str], out_dir: Path, *, opener=None,
          pause: float = 0.25) -> dict[str, Any]:
    """Resolve D06 names and every CID's parent; write the pinned registry + receipt. Returns the receipt."""
    names: dict[str, Any] = {}
    for n in sorted(set(d06_names)):
        rec = {"queries": [], "cid": None}
        for q in name_queries(n):
            url = f"{BASE}/compound/name/{urllib.parse.quote(q, safe='')}/cids/JSON"
            resp = _get(url, opener)
            time.sleep(pause if opener is None else 0)
            cids = (resp or {}).get("IdentifierList", {}).get("CID", [])
            rec["queries"].append({"query": q, "cids": cids})
            if cids:
                rec["cid"] = str(cids[0])
                break
        names[n] = rec
    all_cids = sorted({c for c in d11_cids.values() if c} | {r["cid"] for r in names.values() if r["cid"]}, key=int)
    parents: dict[str, list[str]] = {}
    for c in all_cids:
        resp = _get(f"{BASE}/compound/cid/{c}/cids/JSON?cids_type=parent", opener)
        time.sleep(pause if opener is None else 0)
        parents[c] = [str(x) for x in (resp or {}).get("IdentifierList", {}).get("CID", [])]
    body = {"schema": "pubchem_identity/v1", "endpoint": BASE, "user_agent": USER_AGENT,
            "d06_names": names, "d11_cids": dict(sorted(d11_cids.items())), "parents": parents}
    out_dir.mkdir(parents=True, exist_ok=True)
    data = json.dumps(body, indent=1, sort_keys=True).encode()
    p = out_dir / REGISTRY
    p.write_bytes(data)
    receipt = {"file": REGISTRY, "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data),
               "retrieved_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
               "n_d06_names": len(names), "n_d06_resolved": sum(1 for r in names.values() if r["cid"]),
               "n_d11_drugs": len(d11_cids), "n_cids": len(all_cids),
               "n_cids_without_parent": sum(1 for v in parents.values() if not v)}
    (out_dir / (REGISTRY + ".receipt.json")).write_text(json.dumps(receipt, indent=1, sort_keys=True))
    return receipt


def load(out_dir: Path) -> dict[str, Any]:
    p = out_dir / REGISTRY
    rec = json.loads((out_dir / (REGISTRY + ".receipt.json")).read_text())
    if hashlib.sha256(p.read_bytes()).hexdigest() != rec["sha256"]:
        raise RuntimeError(f"{p}: sha256 differs from its receipt")
    return json.loads(p.read_text())


def identity_keys(reg: dict[str, Any]) -> tuple[dict[str, str], dict[str, str]]:
    """(D06 name -> identity key, D11 drug -> identity key). Key = ``cid:<parent>`` (own CID when PubChem lists no
    parent, i.e. the compound is its own parent), else ``name:<normalized name>``."""

    def key(cid: str | None, name: str) -> str:
        if cid:
            par = reg["parents"].get(cid) or [cid]
            return f"cid:{par[0]}"
        return f"name:{norm_name(name)}"

    d06 = {n: key(r["cid"], n) for n, r in reg["d06_names"].items()}
    d11 = {n: key(c or None, n) for n, c in reg["d11_cids"].items()}
    return d06, d11
