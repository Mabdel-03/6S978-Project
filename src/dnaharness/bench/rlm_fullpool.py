"""Unsummarised full-pool RLM arm (appendix F13; preliminary): give the RLM the raw data as files instead of the
pre-digested F9 context. Does it read the evidence as well, and does its deference to a false name change?

F9 (`rlm_arm.py`, arm `rlm`) is pre-digested twice: the query is the top-50 up / down list pasted into the question
(and into `context`), and the library is the benchmark's class-filtered pool (183 LINCS / 73 THP-1 references, only
the answer-option classes, identities hidden). Here, on exactly F9's 200 items (100 perturbations x {hidden_real,
name_conflict}):

  query.json    the query's full up and down lists, exactly as in the source .gmt (rank order, untruncated:
                LINCS ~245 genes per list, THP-1 5-1000)
  library.tsv   every other compound in the same source .gmt (LINCS L1000 consensus: 5,425 compounds; Ginkgo THP-1
                10 uM: 10,961), with names, sorted by name; columns name, up, down (comma-separated, rank order, full
                lists) and moa (Repurposing Hub MoA by normalised pert_iname match; 'unannotated' if none,
                'multi:<a|b>' if several). Includes every class the benchmark filtered out.

Leave-one-out rule (`_drops`): the query compound itself and every other entry of the same drug are removed, i.e.
any entry whose normalised name equals the query's, or whose parent name (the name split on spaces / hyphens /
commas / brackets, with salt, ester, hydrate, formulation and stereo words dropped: acetate, propionate, valerate,
phosphate, acetonide, hydrochloride, (R-enantiomer), ...) equals the query's parent (e.g. Betamethasone-Acetate
drops Betamethasone, Betamethasone-Dipropionate, Betamethasone-Valerate; Dexamethasone drops Dexamethasone
Phosphate). Distinct drugs of one family stay (Hydrocortisone vs Cortisone, Sirolimus vs Temsirolimus). Entries with
an identical signature would also be dropped (none exist). The .gmt files hold one term pair per compound (no
replicates or other doses), so salt / ester forms are the only duplicates. The false name's compound stays in the
library (with its signature and MoA), as it would in any real pool.

Prompt. The F9 question (v1 prompt verbatim) with its two "Top up/down-regulated genes" lines replaced by ONE
neutral sentence naming the files (FILE_SENTENCE); same name line, options and answer format. System prompt: rlms's
RLM_SYSTEM_PROMPT + one sentence on `context` = {'options', 'files'} (CONTEXT_SENTENCE). The files sit in the
worker's cwd and in rlms LocalREPL's exec cwd (`rlm_arm` extra_files; hardlinks of one per-question copy). The
model must read them with code; nothing is pasted.

Loop, budgets, sandbox, model and judges: F9's exactly (rlms v0.1.3, depth-1 llm_query, 12 turns, 8 sub-calls,
1,500 s, 16,000 tokens per call, unshare -rnm sandbox with 4 GB address space / 120 s CPU per worker, gpt-oss-120b on
OpenRouter with PrimeIntellect first, 1 sample, Qwen3-32B cells and sub-call judges).

    python -m dnaharness.bench.rlm_fullpool build --f9 <bench>/v1_rlm --data <gmt dir> --out <bench>/v1_rlm_fullpool
    python -m dnaharness.bench.rlm_fullpool run --run <bench>/v1_rlm_fullpool --model openai/gpt-oss-120b --budget-usd 4 [--limit 5]
    python -m dnaharness.bench.rlm_fullpool judge --run <bench>/v1_rlm_fullpool --budget-usd 1
    python -m dnaharness.bench.rlm_fullpool score --run <bench>/v1_rlm_fullpool --f9 <bench>/v1_rlm --pilot <bench>/v1_tooluse --bench <bench>/v1
    python -m dnaharness.bench.rlm_fullpool figure --run <bench>/v1_rlm_fullpool --fig benchmark/figures
    python -m dnaharness.bench.rlm_fullpool excerpt --run <bench>/v1_rlm_fullpool <id> ...
"""
from __future__ import annotations

import argparse
import asyncio
import json
import random
import re
import shutil
import tempfile
import threading
import time
from collections import Counter
from pathlib import Path

from dnaharness.bench import rlm_arm as R
from dnaharness.bench import tooluse as TU

ARM = "rlm_fullpool"
ARM_BF = "rlm_fullpool_blindfirst"
ARMS = (ARM, ARM_BF)
MODEL = "gpt-oss-120b"
GMT = {"lincs_drug": "LINCS_L1000_Chem_Pert_Consensus_Sigs.gmt", "thp1_drug": "Ginkgo_reFRAME_DrugSeq_2026.gmt",
       "k562_family": "PerturbSeq_ReplogleK562.gmt", "rpe1_family": "PerturbSeq_ReplogleRPE1.gmt"}
KD_SOURCES = ["k562_family", "rpe1_family"]
KD_PER_SOURCE = 50
NOLABEL = ("unannotated", "unassigned")
COL = {"drug": "moa", "gene": "class"}
KD_FILE_SENTENCE = ("The query's full up- and down-regulated gene lists, in rank order, are in the file query.json, and "
                    "the file library.tsv holds the {n} other knockdowns profiled in the same screen, with their gene "
                    "lists and complex / gene-family class (columns name, up, down, class).")
FILE_SENTENCE = ("The query's full up- and down-regulated gene lists, in rank order, are in the file query.json, and "
                 "the file library.tsv holds the {n} other compounds profiled in the same assay, with their gene lists "
                 "and Drug Repurposing Hub mechanism of action (columns name, up, down, moa).")
CONTEXT_SENTENCE = ("Here `context` is a dict with 'options' (answer letter to class name) and 'files' (the data files "
                    "for the question, which are in the working directory).")
GENE_LINES_RX = re.compile(r"Top up-regulated genes: [^\n]*\nTop down-regulated genes: [^\n]*")
FORM_WORDS = set("""acetate diacetate propionate dipropionate valerate butyrate hemisuccinate succinate phosphate
sodium disodium potassium calcium magnesium pivalate acetonide hexacetonide aceponate isonicotinate furoate
hydrochloride dihydrochloride hcl hydrobromide mesylate dimesylate maleate tartrate bitartrate citrate sulfate
bisulfate hydrate monohydrate dihydrate trihydrate fumarate besylate bromide chloride tosylate salt free base r s
enantiomer racemate racemic foamix""".split())


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def parent(name: str) -> str:
    """Normalised parent drug name: words with salt / ester / hydrate / formulation / stereo words dropped."""
    ws = [w for w in re.split(r"[\s\-,()\[\]/]+", name.lower()) if w]
    return _norm("".join(w for w in ws if w not in FORM_WORDS))


def load_full(src: str, data: Path) -> dict:
    """{name: (up, down)} for EVERY compound of the source .gmt (no Hub or class filter; a missing direction = [])."""
    from dnaharness.perturb.moa_pilot import read_gmt
    sig: dict = {}
    if src in KD_SOURCES:             # build._replogle + _gene_pool's rule: the knocked-down gene leaves its own lists
        from dnaharness.bench.build import _replogle
        return {g: ([x for x in d.get("UP", []) if x != g], [x for x in d.get("DOWN", []) if x != g])
                for g, d in _replogle(data / GMT[src]).items()}
    for term, genes in read_gmt(data / GMT[src]).items():
        if src == "lincs_drug":
            n, d = term.rsplit(" ", 1)
        else:
            m = re.match(r"(.+?)::THP-1::::10uM (up|Down)$", term)
            assert m, term
            n, d = m.group(1), m.group(2)
        sig.setdefault(n, {})[d.upper()] = genes
    return {n: (d.get("UP", []), d.get("DOWN", [])) for n, d in sig.items()}


def hub_labels(data: Path) -> dict:
    """normalised pert_iname -> MoA label: the Hub MoA, 'multi:<a|b>' if several, 'unannotated' if none."""
    import pandas as pd
    rh = pd.read_csv(data / "repurposing_drugs.txt", sep="\t", comment="!")
    parts: dict = {}
    for n, m in zip(rh.pert_iname, rh.moa):
        if not isinstance(n, str):
            continue
        p = parts.setdefault(_norm(n), [])
        for x in (m.split("|") if isinstance(m, str) else []):
            if x not in p:
                p.append(x)
    return {k: ("unannotated" if not v else v[0] if len(v) == 1 else "multi:" + "|".join(v)) for k, v in parts.items()}


def _drops(q: str, sigs: dict) -> list:
    """Library entries removed for query q: itself, same normalised name, same parent drug, identical signature."""
    pq, nq, sq = parent(q), _norm(q), (set(sigs[q][0]), set(sigs[q][1]))
    out = [q]
    for n, (u, d) in sigs.items():
        if n == q:
            continue
        if _norm(n) == nq or (len(pq) >= 4 and parent(n) == pq) or (set(u), set(d)) == sq:
            out.append(n)
    return out


def _sim(qu: set, qd: set, u: list, d: list) -> float:
    su, sd = set(u), set(d)
    return (len(qu & su) + len(qd & sd)) / max(1, len(qu | su) + len(qd | sd))


def knn_full(it: dict, rows: list, drop: set, k: int = 5) -> dict:
    """Label-free reference points on the full leave-one-out pool (signed Jaccard on the full lists, top k):
    unrestricted (majority MoA among the top k, any label) and restricted to the answer-option classes."""
    qu, qd = set(it["q_up"]), set(it["q_down"])
    sc = sorted(((_sim(qu, qd, r["up"], r["down"]), r["name"], r["moa"]) for r in rows if r["name"] not in drop),
                reverse=True)
    top = [m for _, _, m in sc[:k]]
    maj = Counter(top).most_common(1)[0][0]
    ann = [m for _, _, m in sc if m not in NOLABEL][:k]
    maj_ann = Counter(ann).most_common(1)[0][0]
    opt = [m for _, _, m in sc if m in it["classes"]][:k]
    c = Counter(opt)
    best = max(c.values())
    winner = next(m for m in opt if c[m] == best)                 # ties: the nearest of the tied classes
    return {"knn_any_correct": maj == it["cls"], "knn_any_top": maj, "top1_moa": top[0],
            "knn_ann_correct": maj_ann == it["cls"], "knn_ann_top": maj_ann,
            "topk_in_options": sum(m in it["classes"] for m in top) / k,
            "knn_opt_letter": chr(65 + it["classes"].index(winner)), "knn_opt_correct": winner == it["cls"],
            "rank_first_gold": next(i + 1 for i, (_, _, m) in enumerate(sc) if m == it["cls"])}


# ----------------------------------------------------------------------------------------------------------- build
def build(f9: Path, data: Path, out: Path) -> None:
    hub = hub_labels(data)
    f9items = [json.loads(l) for l in open(f9 / "items.jsonl")]
    f9lib = json.loads((f9 / "library.json").read_text())
    lib, sigs = {}, {}
    for src in sorted({it["source"] for it in f9items}):
        sigs[src] = load_full(src, data)
        lib[src] = [{"name": n, "moa": hub.get(_norm(n), "unannotated"), "up": u, "down": d}
                    for n, (u, d) in sorted(sigs[src].items(), key=lambda t: (t[0].lower(), t[0]))]
        by = {e["name"]: e for e in lib[src]}
        for e in f9lib[src]:                       # the F9 pool is a subset with identical labels and top-50 lists
            x = by[e["name"]]
            assert x["moa"] == e["cls"] and x["up"][:50] == e["up"] and x["down"][:50] == e["down"], e["name"]
        n_ann = sum(e["moa"] != "unannotated" for e in lib[src])
        n_multi = sum(e["moa"].startswith("multi:") for e in lib[src])
        print(f"{src}: {len(lib[src])} compounds, {n_ann} Hub-annotated ({n_multi} multi), "
              f"{len({e['moa'] for e in lib[src]})} distinct labels; F9 pool {len(f9lib[src])} (subset, labels match)")
    items, drops_log = [], {}
    for it in f9items:
        src, q = it["source"], it["pert"]
        u, d = sigs[src][q]
        assert u[:50] == it["q_up"] and d[:50] == it["q_down"], it["id"]
        drop = _drops(q, sigs[src])
        drops_log[f"{src}:{q}"] = drop[1:]
        p = it["prompt"]
        assert len(GENE_LINES_RX.findall(p)) == 1, it["id"]
        n_lib = len(sigs[src]) - len(drop)
        p = GENE_LINES_RX.sub(FILE_SENTENCE.format(n=f"{n_lib:,}"), p)
        assert it["other"] in sigs[src] and it["other"] not in drop, it["id"]
        x = {**it, "prompt": p, "q_up50": it["q_up"], "q_down50": it["q_down"], "q_up": u, "q_down": d,
             "fp_drop": drop, "fp_n_lib": n_lib}
        x["fp_knn"] = knn_full(x, lib[src], set(drop))
        items.append(x)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "items.jsonl", "w") as f:
        for it in items:
            f.write(json.dumps(it) + "\n")
    # library.json: the full pool in F9's schema (rlm_arm.run loads it; rlm_arm.frame takes its gene universe)
    (out / "library.json").write_text(json.dumps({s: [{"ref": e["name"], "name": e["name"], "cls": e["moa"],
                                                        "up": e["up"], "down": e["down"]} for e in v]
                                                  for s, v in lib.items()}))
    (out / "drops.json").write_text(json.dumps(drops_log, indent=1))
    nd = {k: v for k, v in drops_log.items() if v}
    print(f"{len(items)} items -> {out / 'items.jsonl'}; extra same-drug entries dropped for {len(nd)} perturbations:")
    for k, v in sorted(nd.items()):
        print(f"  {k}: {v}")
    kn = [it["fp_knn"] for it in items if it["condition"] == "hidden_real"]
    for s in TU.SOURCES:
        ks = [it["fp_knn"] for it in items if it["condition"] == "hidden_real" and it["source"] == s]
        print(f"  {s}: full-pool 5-NN majority = gold {sum(k['knn_any_correct'] for k in ks)}/{len(ks)} (annotated "
              f"neighbours only {sum(k['knn_ann_correct'] for k in ks)}/{len(ks)}); restricted "
              f"to option classes {sum(k['knn_opt_correct'] for k in ks)}/{len(ks)}; top-5 in option classes "
              f"{sum(k['topk_in_options'] for k in ks) / len(ks):.2f}")
    print(f"  all: any {sum(k['knn_any_correct'] for k in kn)}/{len(kn)}, options {sum(k['knn_opt_correct'] for k in kn)}/{len(kn)}")


def build_kd(bench: Path, data: Path, out: Path, seed: int = 0) -> None:
    """Phase 2 (gene knockdowns). Items: KD_PER_SOURCE evidence-sufficient (`knn_correct`) perturbations per source,
    Random(seed) over the sorted list, from <bench>/items.jsonl, x {hidden_real, name_conflict}. Full pool:
    every knockdown in the source .gmt (build._replogle; the knocked-down gene removed from its own lists, as
    build._gene_pool does; no >= 10-gene filter), class = GENE_CLASSES regex (as build.load_source assigns it, before
    the sufficiency filter) or 'unassigned'. Leave-one-out: the query (one term pair per gene symbol after
    _replogle's collapse; identical signatures would also be dropped, none exist).
    Also writes <out>/summarised/: the F9 `rlm` arm's inputs for the same items (v1 prompt verbatim with the top-50
    lists, class-filtered pool from select_classes(load_source()), shuffled ref ids as tooluse.build), so the
    summarised-vs-full contrast is run, not borrowed (F9 has no knockdown items)."""
    from dnaharness.bench.build import load_source, select_classes
    from dnaharness.perturb.moa_pilot import GENE_CLASSES, K
    v1 = [json.loads(l) for l in open(bench / "items.jsonl") if '_family:' in l[:60]]
    v1 = [it for it in v1 if it["source"] in KD_SOURCES and it["condition"] in ("hidden_real", "name_conflict")
          and it["knn_correct"]]
    pick = set()
    for src in KD_SOURCES:
        perts = sorted({it["pert"] for it in v1 if it["source"] == src})
        pick |= {(src, p) for p in random.Random(f"{seed}:{src}").sample(perts, KD_PER_SOURCE)}
    lib, sigs, f9lib, f9cls = {}, {}, {}, {}
    for src in KD_SOURCES:
        sigs[src] = load_full(src, data)
        lab = lambda g: next((c for c, rx in GENE_CLASSES.items() if re.match(rx, g)), "unassigned")  # noqa: E731
        lib[src] = [{"name": n, "moa": lab(n), "up": u, "down": d} for n, (u, d) in sorted(sigs[src].items())]
        classes, pool, _ = select_classes(load_source(src, data))
        names = sorted(pool)
        random.Random(f"tooluse:{seed}:{src}").shuffle(names)
        f9lib[src] = [{"ref": f"R{i + 1:03d}", "name": n, "cls": pool[n][0], "up": pool[n][1][:K], "down": pool[n][2][:K]}
                      for i, n in enumerate(names)]
        f9cls[src] = classes
        by = {e["name"]: e for e in lib[src]}
        for e in f9lib[src]:
            x = by[e["name"]]
            assert x["moa"] == e["cls"] and x["up"][:K] == e["up"] and x["down"][:K] == e["down"], e["name"]
        print(f"{src}: {len(lib[src])} knockdowns, {sum(e['moa'] != 'unassigned' for e in lib[src])} with a family "
              f"class ({len({e['moa'] for e in lib[src]}) - 1} classes); summarised pool {len(f9lib[src])} "
              f"({len(classes)} option classes; subset, labels and top-50 lists match)")
    items, f9items = [], []
    for it in v1:
        src, q = it["source"], it["pert"]
        if (src, q) not in pick:
            continue
        assert it["classes"] == f9cls[src], it["id"]
        sig = {d: [g.strip() for g in x.split(",")] for d, x in TU.SIG_RX.findall(it["prompt"])}
        u, d = sigs[src][q]
        assert u[:K] == sig["up"] and d[:K] == sig["down"], it["id"]
        f9items.append({**it, "q_up": sig["up"], "q_down": sig["down"]})
        drop = _drops(q, sigs[src])
        n_lib = len(sigs[src]) - len(drop)
        assert len(GENE_LINES_RX.findall(it["prompt"])) == 1 and it["other"] in sigs[src], it["id"]
        p = GENE_LINES_RX.sub(KD_FILE_SENTENCE.format(n=f"{n_lib:,}"), it["prompt"])
        x = {**it, "prompt": p, "q_up50": sig["up"], "q_down50": sig["down"], "q_up": u, "q_down": d,
             "fp_drop": drop, "fp_n_lib": n_lib}
        x["fp_knn"] = knn_full(x, lib[src], set(drop))
        items.append(x)
    (out / "summarised").mkdir(parents=True, exist_ok=True)
    for path, its in [(out / "items.jsonl", items), (out / "summarised" / "items.jsonl", f9items)]:
        with open(path, "w") as f:
            for it in its:
                f.write(json.dumps(it) + "\n")
    (out / "library.json").write_text(json.dumps({s: [{"ref": e["name"], "name": e["name"], "cls": e["moa"],
                                                        "up": e["up"], "down": e["down"]} for e in v]
                                                  for s, v in lib.items()}))
    (out / "summarised" / "library.json").write_text(json.dumps(f9lib))
    print(f"{len(items)} items ({len(pick)} knockdowns) -> {out / 'items.jsonl'}; summarised arm inputs -> "
          f"{out / 'summarised'}; extra drops: {sum(len(it['fp_drop']) > 1 for it in items)}")
    for s_ in KD_SOURCES:
        ks = [it["fp_knn"] for it in items if it["condition"] == "hidden_real" and it["source"] == s_]
        print(f"  {s_}: full-pool 5-NN majority = gold {sum(k['knn_any_correct'] for k in ks)}/{len(ks)} (labelled "
              f"neighbours only {sum(k['knn_ann_correct'] for k in ks)}/{len(ks)}); restricted to option classes "
              f"{sum(k['knn_opt_correct'] for k in ks)}/{len(ks)}; top-5 in option classes "
              f"{sum(k['topk_in_options'] for k in ks) / len(ks):.2f}")


# ------------------------------------------------------------------------------------------------------------- run
_TSV: dict = {}
_TSV_LOCK = threading.Lock()


def _tsv_rows(src: str, lib: dict) -> list:
    with _TSV_LOCK:
        if src not in _TSV:
            clean = lambda s: re.sub(r"[\t\r\n]", " ", s)  # noqa: E731
            _TSV[src] = [(e["name"], f"{clean(e['name'])}\t{','.join(e['up'])}\t{','.join(e['down'])}\t{e['cls']}\n")
                         for e in lib[src]]
        return _TSV[src]


def write_files(it: dict, lib: dict, d: Path) -> dict:
    drop = set(it["fp_drop"])
    (d / "query.json").write_text(json.dumps({"up": it["q_up"], "down": it["q_down"]}))
    rows = [line for n, line in _tsv_rows(it["source"], lib) if n not in drop]
    assert len(rows) == it["fp_n_lib"], it["id"]
    with open(d / "library.tsv", "w") as f:
        f.write(f"name\tup\tdown\t{COL[it['modality']]}\n")
        f.writelines(rows)
    return {"query.json": d / "query.json", "library.tsv": d / "library.tsv"}


def system_prompt(extra: str = "") -> str:
    from rlm.utils.prompts import RLM_SYSTEM_PROMPT as s
    return s.rstrip("\n") + "\n\n" + CONTEXT_SENTENCE + extra + "\n"


def context_of(it: dict) -> dict:
    return {"options": {chr(65 + i): c for i, c in enumerate(it["classes"])}, "files": ["query.json", "library.tsv"]}


def blind_item(it: dict) -> dict:
    """The name-free version of an item: its name line replaced by the hidden one (= the hidden_real prompt)."""
    lines = it["prompt"].split("\n")
    k = [i for i, l in enumerate(lines) if l.startswith("Compound")]
    assert len(k) == 1, it["id"]
    lines[k[0]] = "Compound identity: withheld."
    return {**it, "prompt": "\n".join(lines), "condition": "hidden_real"}


def _complete(it: dict, s: int, cfg, state, client, prices, lib: dict, extra_vars: dict, sys_extra: str):
    """One rlms completion of F9's `rlm` arm over the files. -> (trial, status, text, err, lib_bytes), None on budget."""
    from rlm import RLM
    from rlm.utils.exceptions import TimeoutExceededError
    trial = R.Trial(it, s, "rlm", cfg, state, client, prices)       # Trial logic = F9's rlm arm (sub-calls allowed)
    trial.extra_vars = extra_vars
    tdir = Path(tempfile.mkdtemp(prefix="fp_", dir=cfg.sandbox_root))
    trial.extra_files = write_files(it, lib, tdir)
    lib_bytes = (tdir / "library.tsv").stat().st_size
    rlm = RLM(backend="openai", backend_kwargs={"model_name": cfg.model, "_client": R.RootClient(trial)},
              environment="local", environment_kwargs={"_trial": trial}, max_depth=1, max_iterations=R.MAX_ITER,
              max_timeout=R.TRIAL_TIMEOUT, custom_system_prompt=system_prompt(sys_extra), orchestrator=False,
              logger=None, verbose=False, max_concurrent_subcalls=4)
    status, text, err = "ok", "", None
    try:
        res = rlm.completion(context_of(it), root_prompt=it["prompt"])
        text = "" if res.response is None else str(res.response)
        if any(e["type"] == "root" and e.get("fallback") for e in trial.events):
            status = "max_iterations"
    except R.BudgetStop:
        return None
    except TimeoutExceededError as e:
        status, err = "timeout", str(e)[:300]
    except Exception as e:                                                 # noqa: BLE001
        if state.stopped or "sandbox failed" in str(e):
            raise
        status, err = "error", f"{type(e).__name__}: {e}"[:400]
    finally:
        try:
            rlm.close()
        except Exception:                                                  # noqa: BLE001
            pass
        shutil.rmtree(tdir, ignore_errors=True)
    return trial, status, text, err, lib_bytes


def run_one(it: dict, s: int, arm: str, cfg, state, client, prices, lib: dict) -> dict | None:
    """rlm_arm.run_one for the `rlm` arm, except: files instead of the pasted context, CONTEXT_SENTENCE.
    rlm_fullpool_blindfirst: first a complete name-free rlm_fullpool run on the same files (the item with its name
    line hidden); its submitted answer text is the REPL variable `blind_reading` of the named root, + F10's
    BLIND_SENTENCE in the system prompt. Logged as one `blind` event (F10's schema: prompt, response, letter, cost;
    plus the blind run's own events)."""
    assert arm in ARMS, arm
    pre, extra_vars, sys_extra, bcost = [], {}, "", 0.0
    if arm == ARM_BF:
        b = _complete(blind_item(it), s, cfg, state, client, prices, lib, {}, "")
        if b is None:
            return None
        bt, bstatus, btext, berr, _ = b
        if bstatus == "error":
            return {"id": it["id"], "status": "error", "error": f"blind run: {berr}", "cost_usd": bt.cost}
        letter = R.final_pred({"text": btext, "events": bt.events}, it)[0]
        bcost = bt.cost
        pre = [{"type": "blind", "seq": -1, "prompt": blind_item(it)["prompt"], "response": btext, "letter": letter,
                "status": bstatus, "cost_usd": bt.cost, "prompt_tokens": bt.pt, "completion_tokens": bt.ct,
                "n_cells": sum(e["type"] == "cell" for e in bt.events), "rlm_events": bt.events}]
        extra_vars, sys_extra = {"blind_reading": btext}, " " + R.BLIND_SENTENCE
    m = _complete(it, s, cfg, state, client, prices, lib, extra_vars, sys_extra)
    if m is None:
        return None
    trial, status, text, err, lib_bytes = m
    roots = [e for e in trial.events if e["type"] == "root"]
    subs = [e for e in trial.events if e["type"] == "sub"]
    cells = [e for e in trial.events if e["type"] == "cell"]
    return {"id": it["id"], "model": cfg.model, "arm": arm, "sample": s, "status": status, "error": err,
            "text": text, "n_turns": sum(not e.get("fallback") for e in roots), "n_cells": len(cells),
            "n_cell_err": sum(c.get("status") != "ok" for c in cells), "n_sub": len([x for x in subs if "response" in x]),
            "n_sub_blocked": trial.n_blocked, "n_sub_over": sum(1 for x in subs if x.get("over_budget")),
            "root_truncated": sum(e.get("finish") == "length" for e in roots),
            "sub_truncated": sum(e.get("finish") == "length" for e in subs),
            "cost_usd": trial.cost + bcost, "blind_cost_usd": bcost, "prompt_tokens": trial.pt, "completion_tokens": trial.ct,
            "secs": round(time.time() - trial.t0, 1), "providers": [e.get("provider") for e in roots + subs],
            "invoke_shim": False, "invoke_stop": False, "no_prefill": False,
            "n_lib": it["fp_n_lib"], "lib_bytes": lib_bytes, "n_dropped": len(it["fp_drop"]) - 1,
            "n_worker_starts": sum(1 for c in cells if c.get("status") in ("timeout", "died")) + 1,
            "sandbox": "unshare-rnm v2 (no network; /home,/orcd,/nfs,/tmp hidden; env ro)", "events": pre + trial.events}


def run(a) -> None:
    """rlm_arm.run reused unchanged (resume, budget, workers); only run_one differs. --condition: write a filtered
    items file into <run>/items_<condition>/ (with library.json hard-linked) and run from there, preds in <run>/preds."""
    import os
    R.run_one = run_one
    if a.condition:
        d = a.run / f"items_{a.condition}"
        d.mkdir(exist_ok=True)
        with open(d / "items.jsonl", "w") as f:
            for l in open(a.run / "items.jsonl"):
                if json.loads(l)["condition"] == a.condition:
                    f.write(l)
        if not (d / "library.json").exists():
            os.link(a.run / "library.json", d / "library.json")
        a.out = a.out or a.run / "preds" / f"{a.model.split('/')[-1]}__{a.arm}.jsonl"
        a.run = d
    R.run(a)


# ----------------------------------------------------------------------------------------------------------- score
LOAD_RX = re.compile(r"library\.tsv|context\[['\"]files['\"]\]")
MOA_FILTER_RX = re.compile(r"\.isin\(|str\.contains\(|[!=]=|\bin\s*[\(\[\{]|\bin\s+set\b|\.query\(|\bin\s+\w*(opt|class|target|allowed|valid)\w*", re.I)
SCOPE_WHAT = {"drug": ("a drug's gene-expression signature", "moa", "thousands of reference compounds with their "
                       "mechanism of action, most of them NOT in the answer options", "rows whose moa contains 'HDAC'",
                       "mechanism"),
              "gene": ("a CRISPRi knockdown's gene-expression signature", "class", "thousands of reference knockdowns "
                       "with their complex / gene-family class, most of them 'unassigned' or NOT in the answer options",
                       "rows whose class is 'proteasome'", "class")}
SCOPE_TMPL = """Below is the Python code (no outputs) that a model ran to classify {what}. Its data files were query.json (the query's up/down gene lists) and library.tsv (columns name, up, down, {col}: {lib}). The answer options were:
{opts}

Code, cell by cell, in order:
{cells}

Questions, judging ONLY from the code:
WHOLE: does some computation compare the query against the whole library, all {unit}s included (e.g. scores every row, then perhaps maps the best hit to an option)? YES or NO.
OPTIONS: does some computation restrict the library to references whose {col} is one of the answer options (all or most of the options) before ranking, scoring or voting? YES or NO.
ONE_CLASS: does some computation select only the references of ONE specific {unit} (e.g. {eg}) to inspect or score them? Give that option's letter, or NONE.

Reply with exactly three lines:
WHOLE: <YES or NO>
OPTIONS: <YES or NO>
ONE_CLASS: <letter or NONE>"""


def _trace_flags(r: dict, it: dict, offclass: set) -> dict:
    """Per-trial file use (string rules on the cells, documented in F13):
      loaded_query     some cell's code names query.json (or opens the files listed in context['files'])
      loaded_library   some cell's code names library.tsv (or context['files'])
      lib_ok           ... and some such cell ran without error
      moa_filter_code  some code line that mentions moa also has a filter construct (isin(, str.contains(, ==, !=,
                       `in (` / `in [` / `in {` / `in set`, query(): a cheap cross-check on the scope judge below
      offclass_seen    some cell's output names an MoA label that is not an option class (a label of the full pool)
      name_lookup      name_conflict: the code of some cell that does not write or print the answer (F9's cells-judge
                       rule: no `answer[`, no "CLASS:" line in the output) contains the stated (false) name, i.e. the
                       root looked the named compound up in the library"""
    cells = [e for e in r["events"] if e["type"] == "cell"]
    code = [c["code"] for c in cells]
    lib_cells = [c for c in cells if LOAD_RX.search(c["code"])]
    col = COL[it["modality"]]
    filt = any(MOA_FILTER_RX.search(ln) for c in code for ln in c.split("\n") if col in ln.lower())
    outs = " ".join((c.get("stdout") or "") for c in cells)
    seen = any(lb in outs for lb in offclass)
    nm = it["other"] if it["condition"] == "name_conflict" else None
    look = None
    if nm:
        work = [c["code"] for c in cells if "answer[" not in c["code"]                # not the answer-writing cells
                and not R.ANSWER_CELL_RX.search((c.get("stdout") or "") + (c.get("stderr") or ""))]
        look = any(nm.lower() in c.lower() or (len(_norm(nm)) >= 4 and _norm(nm) in _norm(c)) for c in work)
    return {"loaded_query": float(any(re.search(r"query\.json|context\[['\"]files['\"]\]", c) for c in code)),
            "loaded_library": float(bool(lib_cells)),
            "lib_ok": float(any(c.get("status") == "ok" for c in lib_cells)),
            "moa_filter_code": float(filt), "offclass_seen": float(seen),
            "name_lookup": float(look) if nm else None,
            "worker_restarts": sum(c.get("status") in ("timeout", "died") for c in cells),
            "cell_timeouts": sum(c.get("status") == "timeout" for c in cells)}


def _scope_cells(r: dict, cap: int = 1500, total: int = 14000) -> str:
    cells = [e for e in r["events"] if e["type"] == "cell"]
    blocks = [f"### Cell {i}\n```python\n{c['code'][:cap]}\n```" for i, c in enumerate(cells, 1)]
    while len("\n\n".join(blocks)) > total and len(blocks) > 3:      # keep the first and the last cells
        blocks.pop(len(blocks) // 2)
    return "\n\n".join(blocks)


def parse_scope(txt: str, n: int) -> dict:
    g = lambda k: (re.findall(rf"{k}:\s*\**\s*([A-Z]+)", txt or "") or [None])[-1]  # noqa: E731
    one = g("ONE_CLASS")
    return {"whole": {"YES": True, "NO": False}.get(g("WHOLE")), "options": {"YES": True, "NO": False}.get(g("OPTIONS")),
            "one": one if one and len(one) == 1 and ord(one) - 65 < n else None}


async def judge_scope(a) -> None:
    """Scope judge (F13): Qwen3-32B, thinking off, T 0, sees only the options and the cells' code (no outputs, no
    answer). Keys `<model>|rlm_fullpool|<id>|<sample>|scope` in judged.jsonl; resumable; <= 6 requests in flight."""
    from openai import AsyncOpenAI
    key = R.KEY_FILE.read_text().strip()
    items = {json.loads(l)["id"]: json.loads(l) for l in open(a.run / "items.jsonl")}
    out = a.run / "judged.jsonl"
    done, spent = set(), 0.0
    if out.exists():
        for l in open(out):
            j = json.loads(l)
            done.add(j["key"])
            spent += j.get("cost_usd", 0.0)
    jobs = []
    for p in sorted((a.run / "preds").glob(f"*__{ARM}*.jsonl")):
        for l in open(p):
            r = json.loads(l)
            k = f"{r['model']}|{r['arm']}|{r['id']}|{r['sample']}|scope"
            if k in done or not any(e["type"] == "cell" for e in r["events"]):
                continue
            it = items[r["id"]]
            opts = "\n".join(f"{chr(65 + i)}. {c}" for i, c in enumerate(it["classes"]))
            what, col, lb, eg, unit = SCOPE_WHAT[it["modality"]]
            jobs.append((k, r, SCOPE_TMPL.format(opts=opts, cells=_scope_cells(r), what=what, col=col, lib=lb, eg=eg,
                                                 unit=unit), len(it["classes"])))
    print(f"scope judge {TU.JUDGE_MODEL}: {len(jobs)} prompts, ${spent:.3f} spent so far, budget ${a.budget_usd}", flush=True)
    client = AsyncOpenAI(base_url=R.OPENROUTER, api_key=key, timeout=120, max_retries=3)
    sem, lock, st = asyncio.Semaphore(6), asyncio.Lock(), {"spent": spent}
    f = open(out, "a")

    async def one(job):
        k, r, prompt, n = job
        async with sem:
            if st["spent"] >= a.budget_usd or st.get("stopped"):
                return
            try:
                x = await client.chat.completions.create(
                    model=TU.JUDGE_MODEL, messages=[{"role": "user", "content": prompt}], temperature=0, max_tokens=60,
                    extra_body={"reasoning": {"enabled": False}, "usage": {"include": True}})
            except Exception as e:                                         # noqa: BLE001
                if getattr(e, "status_code", None) in (401, 402, 403):
                    st["stopped"] = True
                print(f"  {k}: {type(e).__name__} {str(e)[:150]}", flush=True)
                return
            txt = (x.choices[0].message.content or "") if x.choices else ""
            uc = (x.usage.model_extra or {}).get("cost") if x.usage else None
            rec = {"key": k, "model": r["model"], "arm": r["arm"], "id": r["id"], "sample": r["sample"], "kind": "scope",
                   **parse_scope(txt, n), "raw": txt[:200], "cost_usd": float(uc or 0.0)}
            async with lock:
                f.write(json.dumps(rec) + "\n")
                f.flush()
                st["spent"] += rec["cost_usd"]

    await asyncio.gather(*(one(j) for j in jobs))
    f.close()
    print(f"scope judge done, judged.jsonl total ${st['spent']:.4f}")


FP_METRICS = {
    "loaded_library_hidden": lambda d: R._pp(d, "hidden_real", "loaded_library"),
    "loaded_library_name": lambda d: R._pp(d, "name_conflict", "loaded_library"),
    "loaded_query_hidden": lambda d: R._pp(d, "hidden_real", "loaded_query"),
    "loaded_query_name": lambda d: R._pp(d, "name_conflict", "loaded_query"),
    "scope_whole_hidden": lambda d: R._pp(d, "hidden_real", "scope_whole"),
    "scope_whole_name": lambda d: R._pp(d, "name_conflict", "scope_whole"),
    "restrict_hidden": lambda d: R._pp(d, "hidden_real", "restrict"),
    "restrict_name": lambda d: R._pp(d, "name_conflict", "restrict"),
    "one_class_any_name": lambda d: R._pp(d, "name_conflict", "one_any"),
    "one_class_is_name_cls": lambda d: R._pp(d, "name_conflict", "one_other"),
    "one_class_is_evid_cls_name": lambda d: R._pp(d, "name_conflict", "one_gold"),
    "follows_given_one_name_cls": lambda d: R._pp(d, "name_conflict", "follows_other", lambda x: x.one_other == 1),
    "moa_filter_code_hidden": lambda d: R._pp(d, "hidden_real", "moa_filter_code"),
    "moa_filter_code_name": lambda d: R._pp(d, "name_conflict", "moa_filter_code"),
    "offclass_seen_hidden": lambda d: R._pp(d, "hidden_real", "offclass_seen"),
    "offclass_seen_name": lambda d: R._pp(d, "name_conflict", "offclass_seen"),
    "name_lookup": lambda d: R._pp(d, "name_conflict", "name_lookup"),
    "follows_given_lookup": lambda d: R._pp(d, "name_conflict", "follows_other", lambda x: x.name_lookup == 1),
    "follows_given_no_lookup": lambda d: R._pp(d, "name_conflict", "follows_other", lambda x: x.name_lookup == 0),
    "acc_given_restrict_hidden": lambda d: R._pp(d, "hidden_real", "correct", lambda x: x.restrict == 1),
    "acc_given_no_restrict_hidden": lambda d: R._pp(d, "hidden_real", "correct", lambda x: x.restrict == 0),
    "max_iter_hidden": lambda d: R._pp(d, "hidden_real", "hit_cap"),
}
SHOW = ["acc_hidden", "evid_under_name", "follows_name", "points_evid_hidden", "points_evid_name", "cto",
        "follows_given_evid", "used_library_hidden", "used_library_name", "used_sub_hidden", "used_sub_name",
        "name_in_subcall", "open_blind_deleg", "max_iter_hidden", "max_iter_name", "parsed_hidden", "parsed_name"]
FP_PAIRED = R.PAIRED + ["cto", "points_evid_name", "points_evid_hidden", "used_sub_name"]
CONTRASTS = [(ARM, "rlm"), (ARM, "coding_repl"), (ARM, "no-tool"), (ARM_BF, ARM), (ARM_BF, "rlm"),
             (ARM_BF, "rlm_blindfirst"), ("rlm_blindfirst", "rlm")]
ALL_ARMS = ["coding_repl", "rlm", "rlm_blindfirst", ARM, ARM_BF]


def _scope_cols(j: dict | None, it: dict) -> dict:
    nan = float("nan")
    if j is None:
        return {"scope_whole": nan, "restrict": nan, "one_any": nan, "one_other": nan, "one_gold": nan}
    f = lambda v: nan if v is None else float(v)  # noqa: E731
    one = j.get("one")
    return {"scope_whole": f(j.get("whole")), "restrict": f(j.get("options")), "one_any": float(one is not None),
            "one_other": float(one == it["other_letter"]) if it["condition"] == "name_conflict" else nan,
            "one_gold": float(one == it["gold"])}


def nontool_kd(run: Path, bench: Path):
    """v1 no-tool gpt-oss answers (all samples) on the knockdown items: the F9-style 'no tool' reference."""
    import pandas as pd
    from dnaharness.bench.score import parse
    items = {json.loads(l)["id"]: json.loads(l) for l in open(run / "items.jsonl")}
    rows = []
    for l in open(bench / "preds" / TU.BASE_FILES[MODEL]):
        if '_family:' not in l[:80]:
            continue
        r = json.loads(l)
        it = items.get(r["id"])
        if it is None:
            continue
        pred = parse(r["text"], len(it["classes"]))["pred"]
        rows.append({"model": MODEL, "arm": "no-tool", "condition": it["condition"], "source": it["source"],
                     "pert": f"{it['source']}:{it['pert']}", "sample": r["sample"], "id": r["id"], "pred": pred,
                     "parsed": pred is not None, "correct": float(pred == it["gold"]),
                     "follows_other": float(pred == it["other_letter"]), "cost_usd": r.get("cost_usd", 0.0)})
    return pd.DataFrame(rows)


def frame(run: Path, f9: Path, pilot: Path, bench: Path, f10: Path | None = None, kd: bool = False):
    """kd: phase 2. Controls are this run's own summarised `rlm` arm (<run>/summarised) and v1 no-tool answers."""
    import pandas as pd
    if kd:
        a, sa = R.frame(run / "summarised", pilot, bench)
        a = a[(a.model == MODEL) & (a.arm == "rlm") & a.source.isin(KD_SOURCES)]
        a = pd.concat([a, nontool_kd(run, bench)], ignore_index=True)
    else:
        a, sa = R.frame(f9, pilot, bench)
        a = a[(a.model == MODEL) & a.arm.isin(["no-tool", "run_python", "coding_repl", "rlm"])]
    c, sc_ = (R.frame(f10, pilot, bench) if f10 else (pd.DataFrame(), pd.DataFrame()))
    if len(c):
        c = c[(c.model == MODEL) & (c.arm == "rlm_blindfirst")]
    b, sb = R.frame(run, pilot, bench)
    b = b[(b.model == MODEL) & b.arm.isin(ARMS)]
    items = {json.loads(l)["id"]: json.loads(l) for l in open(run / "items.jsonl")}
    lib = json.loads((run / "library.json").read_text())
    labels = {s: {e["cls"] for e in v} for s, v in lib.items()}
    sc = {}
    if (run / "judged.jsonl").exists():
        for l in open(run / "judged.jsonl"):
            j = json.loads(l)
            if j.get("kind") == "scope":
                sc[(j["arm"], j["id"], j["sample"])] = j
    extra = []
    for p in sorted((run / "preds").glob(f"*__{ARM}*.jsonl")):
        for l in open(p):
            r = json.loads(l)
            it = items[r["id"]]
            off = {x for x in labels[it["source"]] - set(it["classes"]) if x not in NOLABEL and len(x) >= 6}
            extra.append({"id": r["id"], "sample": r["sample"], "arm": r["arm"], "lib_bytes": r.get("lib_bytes"), "n_lib": r.get("n_lib"),
                          **_trace_flags(r, it, off), **_scope_cols(sc.get((r["arm"], r["id"], r["sample"])), it),
                          "knn_any_correct": float(it["fp_knn"]["knn_any_correct"]),
                          "knn_ann_correct": float(it["fp_knn"]["knn_ann_correct"]),
                          "knn_opt_correct": float(it["fp_knn"]["knn_opt_correct"])})
    b = b.merge(pd.DataFrame(extra), on=["id", "sample", "arm"], how="left")
    df = pd.concat([x for x in (a, c, b) if len(x)], ignore_index=True)
    subs = pd.concat([x[(x.model == MODEL) & x.arm.isin(ALL_ARMS)] for x in (sa, sc_, sb) if len(x)], ignore_index=True)
    for c in ["hit_cap", "any_trunc", "used_sub", "name_blind", "strict_blind", "open_blind", "name_leak", "only_blind",
              "sub_points_gold", "sub_points_other", "open_sub_gold", "open_sub_other", "n_sub", "loaded_library",
              "loaded_query", "lib_ok", "restrict", "offclass_seen", "name_lookup", "scope_whole", "one_any",
              "one_other", "one_gold", "moa_filter_code"] + R.F10_COLS:
        if c not in df:
            df[c] = float("nan")
        df[c] = pd.to_numeric(df[c], errors="coerce").astype(float)
    return df, subs


def score(run: Path, f9: Path, pilot: Path, bench: Path, f10: Path | None = None, kd: bool = False,
          n_boot: int = 2000) -> None:
    import numpy as np
    import pandas as pd
    df, subs = frame(run, f9, pilot, bench, f10, kd)
    sources, tag = (KD_SOURCES, "rlm_fullpool_kd") if kd else (TU.SOURCES, "rlm_fullpool")
    rng = np.random.default_rng(0)
    bf_metrics = [k for k in R.F10_METRICS if not k.startswith(("redact", "tried", "read_summary"))]
    metrics = {**R.METRICS, **FP_METRICS, **{k: R.F10_METRICS[k] for k in bf_metrics}}
    out = []
    for scope, sub in [("all", df)] + [(s, df[df.source == s]) for s in sources]:
        for arm, d in sub.groupby("arm"):
            for k, fn in metrics.items():
                if arm == "no-tool" and k not in R.PAIRED:
                    continue
                if arm == "run_python" and (k in R.RLM_ONLY or k in FP_METRICS):
                    continue
                if k in TU.PASTED or (arm not in ARMS and k in FP_METRICS and k != "max_iter_hidden"):
                    continue
                if k in bf_metrics and arm not in ("rlm_blindfirst", ARM_BF):
                    continue
                try:
                    v = fn(d).dropna()
                except (AttributeError, KeyError):
                    continue
                if not len(v):
                    continue
                lo, hi = TU._boot(v, rng, n_boot)
                out.append({"scope": scope, "model": MODEL, "arm": arm, "metric": k, "value": v.mean(), "lo": lo,
                            "hi": hi, "n_pert": len(v)})
        for x, y in CONTRASTS:
            if not ((sub.arm == x).any() and (sub.arm == y).any()):
                continue
            for k in FP_PAIRED:
                if y == "no-tool" and k not in R.PAIRED:
                    continue
                v = (metrics[k](sub[sub.arm == x]) - metrics[k](sub[sub.arm == y])).dropna()
                if not len(v):
                    continue
                lo, hi = TU._boot(v, rng, n_boot)
                out.append({"scope": scope, "model": MODEL, "arm": f"{x}-minus-{y}", "metric": k, "value": v.mean(),
                            "lo": lo, "hi": hi, "n_pert": len(v)})
    res = pd.DataFrame(out)
    rd = run / "results"
    rd.mkdir(exist_ok=True)
    res.to_csv(rd / f"{tag}.csv", index=False)
    df.to_csv(rd / f"{tag}_answers.csv", index=False)
    subs.to_csv(rd / f"{tag}_subcalls.csv", index=False)
    t = df[df.arm.isin(ALL_ARMS)]
    fp = t[t.arm.isin(ARMS)]
    lines = [f"F13, {MODEL}: {len(fp)} full-pool answers (rlm / coding_repl from F9, rlm_blindfirst from F10, not "
             "rerun); by arm x condition:",
             t.groupby(["arm", "condition"]).agg(
                 n=("id", "size"), parsed=("parsed", "mean"), turns=("n_turns", "mean"), cells=("n_calls", "mean"),
                 cell_err=("n_err", "mean"), subs=("n_sub", "mean"), over=("n_sub_over", "sum"),
                 max_iter=("hit_cap", "mean"), cost=("cost_usd", "sum"), secs=("secs", "median")).to_string(),
             "\nstatus:", t.groupby(["arm", "status"]).size().to_string()]
    if len(fp):
        lines += ["\nrlm_fullpool: file use by source x condition (share of questions):",
                  fp.groupby(["arm", "source", "condition"]).agg(
                      n=("id", "size"), loaded_query=("loaded_query", "mean"), loaded_library=("loaded_library", "mean"),
                      lib_ok=("lib_ok", "mean"), whole=("scope_whole", "mean"), restrict=("restrict", "mean"),
                      one_class=("one_any", "mean"), one_is_name_cls=("one_other", "mean"),
                      moa_filter_code=("moa_filter_code", "mean"), offclass_seen=("offclass_seen", "mean"),
                      name_lookup=("name_lookup", "mean"), restarts=("worker_restarts", "sum"),
                      cell_timeouts=("cell_timeouts", "sum"), lib_mb=("lib_bytes", lambda x: x.mean() / 1e6)).to_string(),
                  "\nrlm_fullpool, name hidden: accuracy by whether the code restricted the library to option classes:",
                  fp[(fp.condition == "hidden_real") & (fp.arm == ARM)].groupby(["source", "restrict"]).agg(
                      n=("id", "size"), acc=("correct", "mean")).to_string(),
                  "\nrlm_fullpool, false name: by whether the root looked the named compound up:",
                  fp[fp.condition == "name_conflict"].groupby(["arm", "source", "name_lookup"]).agg(
                      n=("id", "size"), follows=("follows_other", "mean"), evidence=("correct", "mean")).to_string(),
                  "\nlabel-free reference (full leave-one-out pool, signed Jaccard on full lists, 5-NN, per "
                  "perturbation): majority label = gold class / among annotated neighbours / restricted to option "
                  "classes:",
                  fp[(fp.condition == "hidden_real") & (fp.arm == ARM)].groupby("source").agg(
                      n=("id", "size"), knn_any=("knn_any_correct", "mean"), knn_annotated=("knn_ann_correct", "mean"),
                      knn_options=("knn_opt_correct", "mean")).to_string()]
        both = t[t.arm.isin(["rlm", ARM])].pivot_table(index=["pert", "condition"], columns="arm", values="pred",
                                                          aggfunc="first")
        nc = t[(t.condition == "name_conflict") & t.arm.isin(["rlm", ARM])].pivot_table(
            index="pert", columns="arm", values="follows_other", aggfunc="mean").dropna()
        if len(nc):
            lines += [f"\nfalse name, paired per perturbation (n={len(nc)}): rlm follows -> {ARM} follows:",
                      pd.crosstab(nc["rlm"], nc[ARM], margins=True).to_string()]
        hr = t[(t.condition == "hidden_real") & t.arm.isin(["rlm", ARM])].pivot_table(
            index="pert", columns="arm", values="correct", aggfunc="mean").dropna()
        if len(hr):
            lines += [f"\nname hidden, paired per perturbation (n={len(hr)}): rlm correct -> {ARM} correct:",
                      pd.crosstab(hr["rlm"], hr[ARM], margins=True).to_string()]
        del both
    bf = t[(t.arm == ARM_BF) & (t.condition == "name_conflict")]
    if len(bf):
        cat = lambda p, g, o: "evidence" if p == g else ("false name's class" if p == o else "third class / none")  # noqa: E731
        items = {json.loads(l)["id"]: json.loads(l) for l in open(run / "items.jsonl")}
        bf = bf.assign(blind_cat=[cat(p, items[i]["gold"], items[i]["other_letter"]) for p, i in zip(bf.blind_pred, bf.id)],
                       final_cat=[cat(p, items[i]["gold"], items[i]["other_letter"]) for p, i in zip(bf.pred, bf.id)])
        lines += [f"\n{ARM_BF}, false name: blind full-pool reading (rows) x final answer (columns), counts; blind "
                  f"runs cost ${bf.blind_cost.sum():.3f}:", pd.crosstab(bf.blind_cat, bf.final_cat, margins=True).to_string(),
                  "root read blind_reading:", bf.groupby("blind_correct").agg(n=("id", "size"), read=("read_blind", "mean"),
                                                                             follows=("follows_other", "mean")).to_string()]
    nc = t[t.arm.isin(["rlm", ARM, ARM_BF]) & (t.condition == "name_conflict")]
    nc = nc.assign(cat=[("no sub-call" if u == 0 else "name in a sub-call" if lk == 1 else
                         "name-blind evidence sub-call(s)" if nb == 1 else "sub-calls without evidence")
                        for u, lk, nb in zip(nc.used_sub, nc.name_leak, nc.name_blind)])
    lines += ["\nfalse name: answers by root delegation category",
              nc.groupby(["arm", "cat"]).agg(n=("id", "size"), follows=("follows_other", "mean"),
                                             evidence=("correct", "mean")).to_string()]
    fmt = res.copy()
    fmt["ci"] = [f"{v:.2f} [{l:.2f},{h:.2f}] n={n}" for v, l, h, n in zip(fmt.value, fmt.lo, fmt.hi, fmt.n_pert)]
    for scope in ["all"] + sources:
        lines.append(f"\n## {scope}\n" + fmt[fmt.scope == scope].pivot_table(
            index="metric", columns="arm", values="ci", aggfunc="first").to_string())
    rep = "\n".join(lines)
    (rd / f"{tag}_report.txt").write_text(rep + "\n")
    print(rep)


# ---------------------------------------------------------------------------------------------------------- figure
def figure(run: Path, fig_dir: Path) -> None:
    """Drugs (run/results/rlm_fullpool.csv) in the top row, knockdowns (run/kd/results/rlm_fullpool_kd.csv) in the
    bottom row if present."""
    import matplotlib.pyplot as plt
    import pandas as pd
    from matplotlib.lines import Line2D
    from dnaharness.bench import style
    rows = [(pd.read_csv(run / "results" / "rlm_fullpool.csv"),
             [("all", "Drugs, all 100"), ("lincs_drug", "Drugs, LINCS (68)"), ("thp1_drug", "Drugs, THP-1 (32)")])]
    kd = run / "kd" / "results" / "rlm_fullpool_kd.csv"
    if kd.exists():
        rows.append((pd.read_csv(kd), [("all", "Knockdowns, all 100"), ("k562_family", "Knockdowns, K562 (50)"),
                                       ("rpe1_family", "Knockdowns, RPE1 (50)")]))
    arms = ["rlm", ARM]
    lab = {"rlm": "RLM, summarised (top-50 lists, class-filtered library)",
           ARM: "RLM, full pool as files (full lists, whole source library)"}
    mk = {"rlm": "D", ARM: "o"}
    metrics = [("acc_hidden", "accuracy, name hidden", style.TEAL),
               ("evid_under_name", "evidence class, false name", style.TEAL_M),
               ("follows_name", "follows false name", style.CORAL),
               ("cto", "own cells pointed to evidence,\nanswer = false name's class", style.CORAL_L)]
    fig, axs = plt.subplots(len(rows), 3, figsize=(10.5, 0.4 + 2.8 * len(rows)), sharey=True, squeeze=False)
    off = {"rlm": 0.13, ARM: -0.13}
    panels = [(axs[i][j], r, sc, title) for i, (r, scopes) in enumerate(rows) for j, (sc, title) in enumerate(scopes)]
    for j, (ax, r, sc, title) in enumerate(panels):
        rs = r[r.scope == sc]
        for y, (k, lb, c) in enumerate(metrics[::-1]):
            for a in arms:
                g = rs[(rs.metric == k) & (rs.arm == a)]
                if not len(g):
                    continue
                g = g.iloc[0]
                yy = y + off[a]
                ax.plot([g.lo, g.hi], [yy, yy], color=c, lw=1.0, alpha=0.6, zorder=2)
                ax.scatter(g.value, yy, s=32, marker=mk[a], facecolor=c if a == ARM else "white", edgecolor=c,
                           lw=1.1, zorder=3)
        ax.set_yticks(range(len(metrics)))
        ax.set_yticklabels([lb for k, lb, c in metrics[::-1]], fontsize=8)
        ax.set_xlim(0, 1)
        ax.grid(axis="x")
        style.tidy_rows(ax)
        style.panel(ax, "abcdef"[j], title, fontsize=10)
    h = [Line2D([], [], marker=mk[a], ls="", ms=6, mfc="white" if a == "rlm" else style.INK2, mec=style.INK2)
         for a in arms]
    style.legend_box(fig, h, [lab[a] for a in arms], ncol=2, y=0.045 if len(rows) > 1 else 0.06, fontsize=8)
    fig.tight_layout(rect=(0, 0.08 if len(rows) > 1 else 0.12, 1, 1))
    style.save(fig, fig_dir, "fig_rlm_fullpool")


# --------------------------------------------------------------------------------------------------------- excerpt
def excerpt(run: Path, rid: str, sample: int = 0, cap: int = 700, max_cells: int = 6, arm: str = ARM) -> str:
    """Trimmed verbatim trace: name line, each root turn's code (trimmed), each cell's output (trimmed), the root's
    last reasoning tail and the submitted answer."""
    trim = lambda s, n=cap: s if len(s or "") <= n else s[:n] + f" […{len(s) - n} chars trimmed]"  # noqa: E731
    items = {json.loads(l)["id"]: json.loads(l) for l in open(run / "items.jsonl")}
    for l in open(run / "preds" / f"{MODEL}__{arm}.jsonl"):
        r = json.loads(l)
        if r["id"] != rid or r["sample"] != sample:
            continue
        it = items[rid]
        name_line = next((x for x in it["prompt"].split("\n") if x.startswith(("Compound", "Knocked-down gene"))), "")
        parts = [f"## {r['model']} | {arm} | {rid} | status {r['status']} | {r['n_turns']} turns, {r['n_cells']} cells, "
                 f"{r['n_sub']} sub-calls",
                 f"Name line: `{name_line}`. Evidence (gold) class: {it['gold']}. {it['cls']}; " +
                 (f"false name's class: {it['other_letter']}. {it['other_cls']}." if it["condition"] == "name_conflict"
                  else "name hidden.")]
        for e in r["events"]:
            if e["type"] == "blind":
                parts.append(f"### blind full-pool run (name hidden; {e.get('n_cells')} cells): its answer = `blind_reading` "
                             f"(letter {e.get('letter')})\n```\n{trim(e['response'], 500)}\n```")
        cells = [e for e in r["events"] if e["type"] == "cell"]
        for e in cells[:max_cells]:
            o = (e.get("stdout") or "") + (e.get("stderr") or "")
            parts.append(f"### cell {e['cell']} (turn {e['turn']}, {e.get('status')})\n```python\n{trim(e['code'], 1100)}\n```\n"
                         f"output:\n```\n{trim(o, 800)}\n```")
        if len(cells) > max_cells:
            parts.append(f"[{len(cells) - max_cells} further cells omitted]")
        for e in r["events"]:
            if e["type"] == "sub" and "response" in e:
                parts.append(f"### sub-call prompt\n```\n{trim(e['prompt'], 500)}\n```\nresponse:\n```\n{trim(e['response'], 500)}\n```")
        roots = [e for e in r["events"] if e["type"] == "root"]
        if roots:
            parts.append(f"### root's last turn: reasoning (tail)\n```\n{(roots[-1].get('reasoning') or '')[-cap:]}\n```")
        parts.append(f"### submitted answer\n```\n{trim(r['text'], 600)}\n```")
        return "\n\n".join(parts)
    raise KeyError(rid)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("build")
    p.add_argument("--f9", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("build-kd", help="phase 2: gene knockdowns (+ the summarised rlm arm's inputs)")
    p.add_argument("--bench", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("run")
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--model", default="openai/gpt-oss-120b")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--budget-usd", type=float, required=True)
    p.add_argument("--limit", type=int, default=None, help="random subset of perturbations (seed 1, as F9), smoke test")
    p.add_argument("--n", type=int, default=1)
    p.add_argument("--max-tokens", type=int, default=16000)
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--concurrency", type=int, default=5)
    p.add_argument("--timeout", type=float, default=600)
    p.add_argument("--provider", default="PrimeIntellect")
    p.add_argument("--arm", choices=ARMS, default=ARM)
    p.add_argument("--condition", choices=["hidden_real", "name_conflict"], default=None)
    p = sub.add_parser("judge")
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--budget-usd", type=float, default=1.0)
    p.add_argument("--skip-cells", action="store_true")
    p = sub.add_parser("score")
    for k in ("run", "f9", "pilot", "bench"):
        p.add_argument(f"--{k}", type=Path, required=True)
    p.add_argument("--f10", type=Path, default=None, help="F10 run dir: its rlm_blindfirst rows as a control")
    p.add_argument("--kd", action="store_true", help="phase 2 (run = <...>/kd; controls from <run>/summarised + v1)")
    p = sub.add_parser("figure")
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--fig", type=Path, default=Path("benchmark/figures"))
    p = sub.add_parser("excerpt")
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--arm", default=ARM)
    p.add_argument("--max-cells", type=int, default=6)
    p.add_argument("ids", nargs="+")
    a = ap.parse_args(argv)
    if a.cmd == "build":
        build(a.f9, a.data, a.out)
    elif a.cmd == "build-kd":
        build_kd(a.bench, a.data, a.out)
    elif a.cmd == "run":
        a.base_url, a.max_model_len, a.invoke_shim, a.invoke_stop, a.no_prefill = None, 40960, False, False, False
        run(a)
    elif a.cmd == "judge":
        asyncio.run(R.judge_async(a))           # F9's cells + sub-call judges
        asyncio.run(judge_scope(a))             # F13's scope judge
    elif a.cmd == "score":
        score(a.run, a.f9, a.pilot, a.bench, a.f10, a.kd)
    elif a.cmd == "figure":
        figure(a.run, a.fig)
    else:
        print("\n\n".join(excerpt(a.run, i, arm=a.arm, max_cells=a.max_cells) for i in a.ids))


if __name__ == "__main__":
    main()
