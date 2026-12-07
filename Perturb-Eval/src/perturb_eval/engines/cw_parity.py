"""CellWhisperer official-output parity (py3.10, env ``pe-cw``, one GPU): the locked snapshot loaded by the worker's
``Runtime`` must reproduce outputs RECORDED by the port source before any task run (G5).

Reference (read-only): bio_reasoning's cw_bench run of the same release (``$BR/cw``; protocol
``bio_reasoning/configs/experiments/cw_bench/protocol.yaml``; torch 2.7.1+cu126, transformers 4.48.3, bf16 chat):

(a) Z_CW, batched path: every sample of ``inputs/samples_<code>.h5ad`` tokenised by the released processor and embedded
    in batches of the protocol's size, in file order, vs ``embeddings/z_samples.npz``;
(a2) Z_CW, served path: ``Runtime.embed`` (one unpadded pseudobulk, as the worker serves it) for every pseudobulk
    sample vs the recorded Z;
(b) closed-choice scoring: ``scores/default__controls.jsonl`` (cell type and donor-condition options, intact Z) for the
    first N pseudobulk samples, re-scored with ``Runtime.encode_choice`` / ``score_items`` from the RECORDED Z (chat
    parity) and from the Z recomputed in (a2) (end to end);
(c) generation: ``scores/default__generate.jsonl`` arms CW (recorded Z) and CW-noZ, greedy, 128 new tokens, for the
    first N dev-diagnostic rows (partition dev, seed 42), via ``Runtime.encode_prompt`` / ``generate_batch`` (batch 1).

Tolerances are declared in ``configs/models/parity.yaml`` (block ``cellwhisperer_v1``) BEFORE this was run and are
copied into the receipt. Output: ``<out>/receipt.json`` plus per-item JSONL.

    python -m perturb_eval.engines.cw_parity --snapshot <locked snapshot> --out $PE/runs/g5-cw-parity --tol-json '{...}'
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from .cw_worker import Runtime

BR_CW = Path("/orcd/compute/bcs/001/mabdel03/bioreason/cw")
BR_PROTOCOL = Path("/orcd/data/manoli/001/mabdel03/bio_reasoning/configs/experiments/cw_bench/protocol.yaml")


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def _jsonl(p: Path) -> list[dict]:
    with open(p) as f:
        return [json.loads(x) for x in f if x.strip()]


def score_summary(rows):
    import numpy as np

    dm = np.array([abs(r["logp_mean"] - r["ref_logp_mean"]) for r in rows])
    ds = np.array([abs(r["logp_sum"] - r["ref_logp_sum"]) for r in rows])
    agree = {"sum": [], "mean": []}
    groups = {}
    for r in rows:
        groups.setdefault((r["input_id"], r["control"]), []).append(r)
    for g in groups.values():
        for k in ("sum", "mean"):
            ours = max(g, key=lambda r: r[f"logp_{k}"])["answer"]
            theirs = max(g, key=lambda r: r[f"ref_logp_{k}"])["answer"]
            agree[k].append(ours == theirs)
    return {"n_items": len(rows), "n_questions": len(groups),
            "n_tokens_equal_rate": float(np.mean([r["n_tokens"] == r["ref_n_tokens"] for r in rows])),
            "max_abs_diff_logp_mean": float(dm.max()), "median_abs_diff_logp_mean": float(np.median(dm)),
            "max_abs_diff_logp_sum": float(ds.max()), "median_abs_diff_logp_sum": float(np.median(ds)),
            "argmax_agreement_sum": float(np.mean(agree["sum"])),
            "argmax_agreement_mean": float(np.mean(agree["mean"]))}


def score_pass(s0: dict, t: dict) -> bool:
    return bool(s0["max_abs_diff_logp_mean"] <= t["max_abs_diff_logp_mean"]
                and s0["median_abs_diff_logp_mean"] <= t["median_abs_diff_logp_mean"]
                and s0["argmax_agreement_sum"] >= t["argmax_agreement_min"]
                and s0["argmax_agreement_mean"] >= t["argmax_agreement_min"]
                and s0["n_tokens_equal_rate"] == 1.0)


def pool(argv: list[str]) -> None:
    """Pooled closed-choice summary over several per-disease parity dirs (recorded Z), no model."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="+", required=True)
    ap.add_argument("--tol-json", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    tol = json.loads(a.tol_json)
    rows, per = [], {}
    for d in a.dirs:
        r = [json.loads(x) for x in open(Path(d) / "score.jsonl") if x.strip()]
        r = [x for x in r if x["z"] == "recorded"]
        rows += r
        rc = json.loads((Path(d) / "receipt.json").read_text())
        per[d] = {k: rc.get(k) for k in ("disease", "pass", "z_batched", "z_served")}
        per[d]["score_recorded_z"] = (rc.get("score") or {}).get("recorded_z")
    s0 = score_summary(rows)
    res = {"schema": "pe-cw-parity-pool-1", "tolerances_declared": tol, "per_disease": per, "pooled_recorded_z": s0,
           "score_pass": score_pass(s0, tol["score"]),
           "z_pass": all((v["z_batched"] or {}).get("pass") and (v["z_served"] or {}).get("pass")
                         for v in per.values())}
    res["pass"] = bool(res["score_pass"] and res["z_pass"])
    Path(a.out).write_text(json.dumps(res, indent=1, sort_keys=True))
    print(f"[parity-pool] {json.dumps({k: res[k] for k in ('pooled_recorded_z', 'score_pass', 'z_pass', 'pass')})}",
          flush=True)
    sys.exit(0 if res["pass"] else 6)


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "pool":
        return pool(argv[1:])
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--snapshot", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tol-json", required=True, help="the declared parity.yaml block, as JSON")
    ap.add_argument("--disease", default="fl")
    ap.add_argument("--n-score-samples", type=int, default=8)
    ap.add_argument("--n-generate-rows", type=int, default=6)
    ap.add_argument("--max-new-tokens", type=int, default=128)
    a = ap.parse_args(argv)
    tol = json.loads(a.tol_json)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rt = Runtime(Path(a.snapshot), max_new_tokens_cap=1024)
    import anndata
    import numpy as np
    import scipy.sparse as sp
    import yaml

    proto = yaml.safe_load(BR_PROTOCOL.read_text())
    p = proto["prompt"]
    if p["conv_mode"] != "mistral_instruct":
        raise SystemExit("reference conv_mode differs")
    code = a.disease
    ad = anndata.read_h5ad(BR_CW / "inputs" / f"samples_{code}.h5ad")
    zf = np.load(BR_CW / "embeddings" / "z_samples.npz")
    zrec = {str(i): v for i, v in zip(zf["ids"], zf["z"])}
    sids = [str(s) for s in ad.obs["sample_id"]]
    rec = {"schema": "pe-cw-parity-1", "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
           "snapshot": str(rt.snap), "ckpt_sha256": rt.files["cellwhisperer_clip_v1.ckpt"]["sha256"],
           "reference": {"root": str(BR_CW), "protocol": str(BR_PROTOCOL), "protocol_sha256": _sha(BR_PROTOCOL),
                         "files": {n: _sha(BR_CW / n) for n in (
                             f"inputs/samples_{code}.h5ad", "embeddings/z_samples.npz",
                             "scores/default__controls.jsonl", "scores/default__generate.jsonl",
                             "scores/default__generate.manifest.json", "scores/default__controls.manifest.json")},
                         "generate_manifest": json.loads((BR_CW / "scores" / "default__generate.manifest.json")
                                                         .read_text())},
           "tolerances_declared": tol, "disease": code}
    import torch
    import transformers

    rec["ours"] = {"torch": torch.__version__, "transformers": transformers.__version__,
                   "device": torch.cuda.get_device_name(0), "chat_dtype": str(rt.model.dtype)}

    st: dict = {}

    def stage(name: str, fn) -> dict:
        try:
            res = fn()
        except Exception as e:  # noqa: BLE001 - one failing stage must not hide the others
            import traceback

            res = {"pass": False, "error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc(limit=8)}
            print(f"[parity] {name} FAILED: {res['error']}\n{res['traceback']}", flush=True)
        rec[name] = res
        return res

    def stage_a():
        bs = int(proto["embedding"]["batch_size"])
        toks = rt.tokenize_adata(ad)
        toks2 = rt.tokenize_adata(ad)
        det = all(np.array_equal(x, y) for x, y in zip(toks, toks2))
        z = rt.embed_tokens(toks, bs)
        ref = np.stack([zrec[s] for s in sids])
        d = np.abs(z - ref).max(axis=1)
        cos = (z * ref).sum(1) / (np.linalg.norm(z, axis=1) * np.linalg.norm(ref, axis=1))
        za = {"n": len(sids), "batch_size": bs, "tokenization_deterministic": bool(det),
              "max_abs_diff": float(d.max()), "median_abs_diff": float(np.median(d)), "min_cosine": float(cos.min()),
              "mean_cosine": float(cos.mean())}
        za["pass"] = bool(za["max_abs_diff"] <= tol["z"]["batched_max_abs_diff"]
                          and za["min_cosine"] >= tol["z"]["batched_min_cosine"] and det)
        print(f"[parity] (a) Z batched: {za}", flush=True)
        st["toks"] = toks
        return za

    def stage_a2():
        pb = [s for s in sids if s.endswith("|pb")]
        pos = {s: i for i, s in enumerate(sids)}
        ens = ad.var["ensembl_id"].astype(str).tolist()
        z_served, rows_a2 = {}, []
        for s in pb:
            x = ad.X[pos[s]]
            x = np.asarray(x.toarray() if sp.issparse(x) else x, dtype=np.float64).ravel()
            keep = np.flatnonzero(x > 0)  # zeros never become Geneformer tokens; sending them changes nothing
            zz, qc = rt.embed([ens[i] for i in keep], [float(x[i]) for i in keep])
            z_served[s] = zz
            same_tokens = qc["tokens_sha256"] == hashlib.sha256(np.ascontiguousarray(st["toks"][pos[s]], dtype="<i8")
                                                               .tobytes()).hexdigest()
            c = float(np.dot(zz, zrec[s]) / (np.linalg.norm(zz) * np.linalg.norm(zrec[s])))
            rows_a2.append({"sample_id": s, "cosine": c, "max_abs_diff": float(np.abs(zz - zrec[s]).max()),
                            "tokens_equal_batched_path": bool(same_tokens), "n_tokens": qc["n_tokens"]})
        with open(out / "z_served.jsonl", "w") as f:
            for r in rows_a2:
                f.write(json.dumps(r) + "\n")
        za2 = {"n": len(rows_a2), "min_cosine": min(r["cosine"] for r in rows_a2),
               "max_abs_diff": max(r["max_abs_diff"] for r in rows_a2),
               "tokens_equal_rate": float(np.mean([r["tokens_equal_batched_path"] for r in rows_a2]))}
        za2["pass"] = bool(za2["min_cosine"] >= tol["z"]["served_min_cosine"])
        print(f"[parity] (a2) Z served path: {za2}", flush=True)

        st["z_served"] = z_served
        return za2

    def stage_b():
        ctl = [r for r in _jsonl(BR_CW / "scores" / "default__controls.jsonl")
               if r["condition"] == "intact" and r["input_id"].startswith(f"{code}|")]
        samples = sorted({r["input_id"] for r in ctl})
        samples = samples if a.n_score_samples < 0 else samples[: a.n_score_samples]
        qtext = {"celltype": (p["celltype_question"], p["celltype_answer_prefix"]),
                 "disease": (p["disease_question"], p["disease_answer_prefix"])}
        names = dict(p["disease_names"])
        names["normal"] = p["disease_option_normal"]
        rows_b = []
        z_served = st.get("z_served", {})
        for zsrc in (("recorded", "served") if z_served else ("recorded",)):
            for s in samples:
                items = [r for r in ctl if r["input_id"] == s]
                zz = zrec[s] if zsrc == "recorded" else z_served[s]
                for control in ("celltype", "disease"):
                    its = [r for r in items if r["control"] == control]
                    q, pre = qtext[control]
                    enc = [rt.encode_choice(q, pre, r["answer"] if control == "celltype" else names[r["answer"]], True)
                           for r in its]
                    res, t_m03 = rt.score_items(enc, np.asarray(zz, dtype=np.float32))
                    for r, e, o in zip(its, enc, res):
                        rows_b.append({"z": zsrc, "input_id": s, "control": control, "answer": r["answer"],
                                       "ref_logp_mean": r["logp_mean"], "ref_logp_sum": r["logp_sum"],
                                       "ref_n_tokens": r["n_tokens"], "logp_mean": o["logp_mean"],
                                       "logp_sum": o["logp_sum"], "n_tokens": o["n_tokens"],
                                       "prefix_ok": o["prefix_ok"], "ref_prefix_ok": r["prefix_ok"],
                                       "projector_calls": t_m03["projector_calls"]})
        with open(out / "score.jsonl", "w") as f:
            for r in rows_b:
                f.write(json.dumps(r) + "\n")

        sb = {"recorded_z": score_summary([r for r in rows_b if r["z"] == "recorded"]),
              "served_z": score_summary([r for r in rows_b if r["z"] == "served"]) if z_served else None,
              "samples": samples}
        sb["pass"] = score_pass(sb["recorded_z"], tol["score"])
        print(f"[parity] (b) scoring: {json.dumps(sb)}", flush=True)

        return sb

    def stage_c():
        if a.n_generate_rows == 0:
            return {"n": 0, "pass": None, "skipped": True}
        rows = [r for r in _jsonl(BR_CW / "inputs" / "rows.jsonl")
                if r["partition"] == "dev" and int(r["seed"]) == 42 and r["disease_id"] == code]
        gen = {(g["arm"], g["case_id"]): g for g in _jsonl(BR_CW / "scores" / "default__generate.jsonl")}
        rows = sorted([r for r in rows if ("CW", r["case_id"]) in gen and ("CW-noZ", r["case_id"]) in gen],
                      key=lambda r: r["case_id"])[: a.n_generate_rows]
        cell_type = {str(o["context_group_id"]): str(o["atlas_cell_type"]) for o in ad.obs.to_dict("records")}
        rows_c = []
        for r in rows:
            disease = p["disease_names"][r["disease_id"]]
            q = p["target_question"].format(cell_type=cell_type[r["context_group_id"]], disease=disease,
                                            candidates=", ".join(r["candidate_symbols"])) + " " + p["generation_suffix"]
            for arm in ("CW", "CW-noZ"):
                g = gen[(arm, r["case_id"])]
                zz = zrec[g["input_id"]] if arm == "CW" else None
                ids, spliced, _ = rt.encode_prompt(q, zz is not None)
                o = rt.generate_batch([{"ids": ids, "spliced": spliced, "z": None if zz is None else
                                        np.asarray(zz, dtype=np.float32), "cap": a.max_new_tokens}])[0]
                ours, theirs = o["text"].strip(), g["text"].strip()
                ti = rt.tokenizer(ours, add_special_tokens=False)["input_ids"]
                tr = rt.tokenizer(theirs, add_special_tokens=False)["input_ids"]
                k = next((i for i in range(min(len(ti), len(tr))) if ti[i] != tr[i]), min(len(ti), len(tr)))
                rows_c.append({"arm": arm, "case_id": r["case_id"], "exact": ours == theirs, "first_divergent_token": k,
                               "prefix16_equal": k >= 16 or (ours == theirs), "ours": ours, "reference": theirs,
                               "finish_reason": o["finish_reason"], "t_m03": o["t_m03"]})
                print(f"[parity] (c) {arm} {r['case_id']}: exact={ours == theirs} first_div_tok={k}", flush=True)
        with open(out / "generate.jsonl", "w") as f:
            for r in rows_c:
                f.write(json.dumps(r) + "\n")
        gc = {"n": len(rows_c), "exact_rate": float(np.mean([r["exact"] for r in rows_c])),
              "exact_or_prefix16_rate": float(np.mean([r["exact"] or r["prefix16_equal"] for r in rows_c])),
              "by_arm": {arm: float(np.mean([r["exact"] for r in rows_c if r["arm"] == arm])) for arm in ("CW", "CW-noZ")},
              "median_first_divergent_token": float(np.median([r["first_divergent_token"] for r in rows_c]))}
        gc["pass"] = bool(gc["exact_or_prefix16_rate"] >= tol["generate"]["exact_or_prefix16_rate_min"])
        print(f"[parity] (c) generation: {gc}", flush=True)

        return gc

    za = stage("z_batched", stage_a)
    za2 = stage("z_served", stage_a2 if "toks" in st else (lambda: {"pass": False, "error": "stage (a) failed"}))
    sb = stage("score", stage_b)
    gc = stage("generate", stage_c)
    rec["pass"] = all(x["pass"] for x in (za, za2, sb, gc) if x["pass"] is not None)
    rec["wall_s"] = round(time.time() - t0, 1)
    (out / "receipt.json").write_text(json.dumps(rec, indent=1, sort_keys=True))
    print(f"[parity] PASS={rec['pass']} -> {out / 'receipt.json'}", flush=True)
    sys.exit(0 if rec["pass"] else 6)



if __name__ == "__main__":
    main()
