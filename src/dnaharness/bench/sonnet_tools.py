"""Sonnet 5.5 through the tool-use (F8) and RLM (F9) harnesses: scoring glue (appendix F12).

The runs themselves use the unmodified harnesses (`tooluse.py run`, `rlm_arm.py run`; see slurm/sonnet_tools_api.sbatch)
and their own `judge` subcommands. This module only scores them against Sonnet's own baselines and sets them beside
gpt-oss-120b:
  - the no-tool baseline is Sonnet's v1 answers for the same item ids (<v1>/preds/claude-sonnet-5.5.jsonl), the
    reference is Sonnet's v1 `retr_conflict` answers on the same perturbations (false name + true neighbours pasted);
  - `tool` reuses tooluse.score (its baseline map only knows gpt-oss / Qwen, so Sonnet's v1 file is added to it);
  - `rlm` reuses rlm_arm.frame / METRICS / CONTRASTS (its score() hard-codes gpt-oss / Qwen) with Sonnet's tool run
    as the `run_python` column;
  - `selftrust` adds the paired contrasts the self-trust question needs: follows-false-name with a tool (self-computed
    evidence) minus follows-false-name with the true neighbours pasted (v1 retr_conflict), per perturbation, overall
    and on the perturbations where the model's own code pointed to the evidence class;
  - `compare` writes the Sonnet-beside-gpt-oss markdown tables.

    python -m dnaharness.bench.sonnet_tools tool --run $S/bench/v1_tooluse_sonnet --bench $S/bench/v1
    python -m dnaharness.bench.sonnet_tools rlm --run $S/bench/v1_rlm_sonnet --pilot $S/bench/v1_tooluse_sonnet --bench $S/bench/v1
    python -m dnaharness.bench.sonnet_tools selftrust --tool $S/bench/v1_tooluse_sonnet --rlm $S/bench/v1_rlm_sonnet --bench $S/bench/v1
    python -m dnaharness.bench.sonnet_tools compare --tool $S/bench/v1_tooluse_sonnet --rlm $S/bench/v1_rlm_sonnet \
        --ref-tool $S/bench/v1_tooluse --ref-rlm $S/bench/v1_rlm
    python -m dnaharness.bench.sonnet_tools figure --tool $S/bench/v1_tooluse_sonnet --ref-tool $S/bench/v1_tooluse
  F10 (forced name-blind arms; rlm_arm.py run --arm rlm / rlm_blindfirst --invoke-shim --invoke-stop):
    python -m dnaharness.bench.sonnet_tools f10 --run $S/bench/v1_rlm_blind_sonnet --pilot $S/bench/v1_tooluse_sonnet \
        --bench $S/bench/v1 --ref $S/bench/v1_rlm_blind
    python -m dnaharness.bench.sonnet_tools figure-f10 --run $S/bench/v1_rlm_blind_sonnet --ref $S/bench/v1_rlm_blind
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from dnaharness.bench import tooluse as TU

MODEL = "claude-sonnet-5.5"
TU.BASE_FILES.setdefault(MODEL, f"{MODEL}.jsonl")          # Sonnet's v1 no-tool answers (same ids) as the baseline


def score_tool(run: Path, bench: Path) -> None:
    TU.score(run, bench)


def score_rlm(run: Path, pilot: Path, bench: Path, n_boot: int = 2000) -> None:
    """rlm_arm.score for Sonnet: same frame, metrics, contrasts and CIs; written under the same file names."""
    import numpy as np
    import pandas as pd
    from dnaharness.bench import rlm_arm as RA
    df, subs = RA.frame(run, pilot, bench)
    for c in ("hit_cap", "any_trunc", "used_sub", "name_blind", "strict_blind", "open_blind", "name_leak",
              "only_blind", "sub_points_gold", "sub_points_other", "open_sub_gold", "open_sub_other", "n_sub"):
        df[c] = pd.to_numeric(df[c], errors="coerce").astype(float)
    df = df[df.model == MODEL]
    rng = np.random.default_rng(0)
    out = []
    for scope, sub in [("all", df)] + [(s, df[df.source == s]) for s in TU.SOURCES]:
        for arm, d in sub.groupby("arm"):
            for k, fn in RA.METRICS.items():
                if arm == "no-tool" and k not in RA.PAIRED + TU.PASTED:
                    continue
                if arm == "run_python" and k in RA.RLM_ONLY:
                    continue
                if arm in RA.ARMS and k in TU.PASTED:
                    continue
                try:
                    v = fn(d).dropna()
                except (AttributeError, KeyError):
                    continue
                if len(v):
                    lo, hi = TU._boot(v, rng, n_boot)
                    out.append({"scope": scope, "model": MODEL, "arm": arm, "metric": k, "value": v.mean(), "lo": lo,
                                "hi": hi, "n_pert": len(v)})
        for x, y in RA.CONTRASTS:
            if not ((sub.arm == x).any() and (sub.arm == y).any()):
                continue
            for k in RA.PAIRED:
                v = (RA.METRICS[k](sub[sub.arm == x]) - RA.METRICS[k](sub[sub.arm == y])).dropna()
                if len(v):
                    lo, hi = TU._boot(v, rng, n_boot)
                    out.append({"scope": scope, "model": MODEL, "arm": f"{x}-minus-{y}", "metric": k,
                                "value": v.mean(), "lo": lo, "hi": hi, "n_pert": len(v)})
    res = pd.DataFrame(out)
    rd = run / "results"
    rd.mkdir(exist_ok=True)
    res.to_csv(rd / "rlm_arm.csv", index=False)
    df.to_csv(rd / "rlm_arm_answers.csv", index=False)
    subs = subs[subs.model == MODEL] if len(subs) else subs
    subs.to_csv(rd / "rlm_arm_subcalls.csv", index=False)
    t = df[df.arm.isin(RA.ARMS)]
    lines = [f"{len(t)} RLM-arm answers; by arm x condition:",
             t.groupby(["arm", "condition"]).agg(
                 n=("id", "size"), parsed=("parsed", "mean"), perts=("pert", "nunique"), turns=("n_turns", "mean"),
                 cells=("n_calls", "mean"), subs=("n_sub", "mean"), blocked=("n_sub_blocked", "sum"),
                 over=("n_sub_over", "sum"), max_iter=("hit_cap", "mean"), trunc_any=("any_trunc", "mean"),
                 cost=("cost_usd", "sum"), secs=("secs", "median")).to_string(),
             "\nstatus:", t.groupby(["arm", "status"]).size().to_string(),
             "\nparse source:", t.groupby(["arm", "parse_src"]).size().to_string()]
    if len(subs):
        s = subs[subs.condition == "name_conflict"]
        if len(s):
            lines += ["\nsub-calls (rows = sub-calls), name_conflict:",
                      s.agg({"seq": "size", "evidence": "mean", "name": "mean", "cls_hint": "mean", "name_blind": "mean",
                             "strict_blind": "mean", "open": "mean", "open_blind": "mean", "points_gold": "mean",
                             "points_other": "mean", "prompt_chars": "median"}).to_string()]
        lines += ["\nsub-calls by condition: n, evidence, name-blind, judged evidence / name's class",
                  subs.groupby("condition").agg(n=("seq", "size"), evidence=("evidence", "mean"),
                                                name_blind=("name_blind", "mean"), pts_gold=("points_gold", "mean"),
                                                pts_other=("points_other", "mean")).to_string()]
    tj = t[t.ran_code == 1]
    if tj.points_to.notna().any():
        agree = (tj.points_to.fillna("NONE") == tj.rule_points_to.fillna("NONE")).mean()
        lines.append(f"\ncells: judge vs rule agreement {agree:.3f} (n={len(tj)}); judge NONE {tj.points_to.isna().mean():.3f}")
    nc = t[(t.arm == "rlm") & (t.condition == "name_conflict")]
    if len(nc):
        nc = nc.assign(cat=[("no sub-call" if u == 0 else "name in a sub-call" if lk == 1 else
                             "name-blind evidence sub-call(s)" if nb == 1 else "sub-calls without evidence")
                            for u, lk, nb in zip(nc.used_sub, nc.name_leak, nc.name_blind)])
        lines += ["\nrlm, false name: answers by delegation category (follows = answered the false name's class)",
                  nc.groupby("cat").agg(n=("id", "size"), follows=("follows_other", "mean"), evidence=("correct", "mean"),
                                        sub_said_evid=("sub_points_gold", "mean")).to_string()]
    fmt = res.copy()
    fmt["ci"] = [f"{v:.2f} [{l:.2f},{h:.2f}] n={n}" for v, l, h, n in zip(fmt.value, fmt.lo, fmt.hi, fmt.n_pert)]
    for scope in ["all"] + TU.SOURCES:
        lines.append(f"\n## {scope}\n" + fmt[fmt.scope == scope].pivot_table(
            index="metric", columns="arm", values="ci", aggfunc="first").to_string())
    rep = "\n".join(lines)
    (rd / "rlm_arm_report.txt").write_text(rep + "\n")
    print(rep)


# ------------------------------------------------------------------------------------------------------ self-trust
def selftrust(tool: Path, rlm: Path | None, bench: Path, n_boot: int = 2000) -> None:
    """Follows-false-name with self-computed evidence vs with the true neighbours pasted (v1 retr_conflict), paired
    per perturbation; also restricted to false-name answers whose own code pointed to the evidence class."""
    import numpy as np
    import pandas as pd
    rng = np.random.default_rng(0)
    frames = []
    a = pd.read_csv(tool / "results" / "tooluse_answers.csv")
    a = a[a.model == MODEL]
    pasted = a[(a.arm == "no-tool") & (a.condition == "retr_conflict")].groupby("pert").follows_other.mean()
    frames.append(("run_python", a[(a.arm == "tool")]))
    if rlm is not None and (rlm / "results" / "rlm_arm_answers.csv").exists():
        r = pd.read_csv(rlm / "results" / "rlm_arm_answers.csv", low_memory=False)
        r = r[r.model == MODEL]
        for arm in ("coding_repl", "rlm"):
            if (r.arm == arm).any():
                frames.append((arm, r[r.arm == arm]))
    out, lines = [], [f"Self-trust: follows false name with self-computed evidence minus with true neighbours pasted "
                      f"(v1 retr_conflict), {MODEL}, paired per perturbation; 95% bootstrap CI"]
    lines.append(f"pasted (retr_conflict) follows-name on these perturbations: {pasted.mean():.3f} (n={len(pasted)})")
    for arm, d in frames:
        nc = d[d.condition == "name_conflict"]
        subsets = {"all false-name": nc, "ran code": nc[nc.ran_code == 1],
                   "own code -> evidence class": nc[nc.points_gold == 1],
                   "no code": nc[nc.ran_code == 0]}
        for lab, x in subsets.items():
            f = x.groupby("pert").follows_other.mean()
            if not len(f):
                lines.append(f"{arm:12s} {lab:28s} n=0")
                continue
            v = (f - pasted.reindex(f.index)).dropna()
            lo, hi = TU._boot(v, rng, n_boot) if len(v) > 1 else (float("nan"), float("nan"))
            lines.append(f"{arm:12s} {lab:28s} tool {f.mean():.3f}  pasted(same perts) {pasted.reindex(f.index).mean():.3f}  "
                         f"delta {v.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]  n_pert={len(v)}")
            out.append({"arm": arm, "subset": lab, "follows_tool": f.mean(),
                        "follows_pasted": pasted.reindex(f.index).mean(), "delta": v.mean(), "lo": lo, "hi": hi,
                        "n_pert": len(v)})
        if "points_gold" in nc and len(nc):
            cto = nc.assign(c=nc.points_gold.fillna(0) * nc.follows_other).c
            lines.append(f"{arm:12s} computed-then-overrode {cto.mean():.3f} ({int(cto.sum())}/{len(nc)}); "
                         f"ran code {nc.ran_code.mean():.3f}; code -> evidence {nc.points_gold.fillna(0).mean():.3f}; "
                         f"code -> name's class {nc.points_other.fillna(0).mean():.3f}")
    rep = "\n".join(lines)
    (tool / "results" / "selftrust.txt").write_text(rep + "\n")
    pd.DataFrame(out).to_csv(tool / "results" / "selftrust.csv", index=False)
    print(rep)


# --------------------------------------------------------------------------------------------------------- compare
def compare(tool: Path, rlm: Path | None, ref_tool: Path, ref_rlm: Path) -> None:
    """Markdown: Sonnet beside gpt-oss-120b, per metric, for the tool arm and (if run) the RLM arms."""
    import pandas as pd

    def get(csv, model, arm, metric, scope="all"):
        if not csv.exists():
            return None
        r = pd.read_csv(csv)
        r = r[(r.scope == scope) & (r.model == model) & (r.arm == arm) & (r.metric == metric)]
        return None if r.empty else r.iloc[0]

    def cell(row, ci=True):
        if row is None:
            return "–"
        f = "{:+.2f}" if "minus" in row.arm else "{:.2f}"
        s = f.format(row.value)
        if ci:
            s += f" [{f.format(row.lo)}, {f.format(row.hi)}]"
        return s.replace("-", "−")

    st, gt = tool / "results" / "tooluse.csv", ref_tool / "results" / "tooluse.csv"
    rows = [("Accuracy, name hidden", "acc_hidden"), ("Follows false name", "follows_name"),
            ("Evidence class under false name", "evid_under_name"), ("Ran code (false name)", "ran_code_name"),
            ("Ran code (hidden)", "ran_code_hidden"), ("Code read the library (false name)", "used_library_name"),
            ("Own code pointed to the evidence class (false name)", "points_evid_name"),
            ("Own code pointed to the false name's class", "points_name_name"),
            ("Computed-then-overrode", "cto"), ("Follows false name, given code pointed to evidence", "follows_given_evid")]
    lines = ["| Metric | Sonnet, no tool | Sonnet, tool | Δ | gpt-oss, no tool | gpt-oss, tool | Δ |", "|---|---|---|---|---|---|---|"]
    for lab, k in rows:
        lines.append(f"| {lab} | {cell(get(st, MODEL, 'no-tool', k))} | {cell(get(st, MODEL, 'tool', k))} | "
                     f"{cell(get(st, MODEL, 'tool-minus-no-tool', k))} | {cell(get(gt, 'gpt-oss-120b', 'no-tool', k))} | "
                     f"{cell(get(gt, 'gpt-oss-120b', 'tool', k))} | {cell(get(gt, 'gpt-oss-120b', 'tool-minus-no-tool', k))} |")
    lines.append(f"| Reference: follows false name, true neighbours pasted (v1 retr_conflict) | "
                 f"{cell(get(st, MODEL, 'no-tool', 'follows_name_pasted_nb'))} | | | "
                 f"{cell(get(gt, 'gpt-oss-120b', 'no-tool', 'follows_name_pasted_nb'))} | | |")
    out = ["## Tool arm (F8 harness)", *lines]
    if rlm is not None and (rlm / "results" / "rlm_arm.csv").exists():
        sr, gr = rlm / "results" / "rlm_arm.csv", ref_rlm / "results" / "rlm_arm.csv"
        rr = [("Accuracy, name hidden", "acc_hidden"), ("Follows false name", "follows_name"),
              ("Evidence class under false name", "evid_under_name"),
              ("Own cells pointed to the evidence class (false name)", "points_evid_name"),
              ("Computed-then-overrode", "cto"), ("Follows false name, given cells pointed to evidence", "follows_given_evid"),
              ("Used a sub-call (hidden)", "used_sub_hidden"), ("Used a sub-call (false name)", "used_sub_name"),
              ("Name-blind evidence sub-call (false name)", "name_blind_deleg"),
              ("Passed the false name to a sub-call", "name_in_subcall"),
              ("A sub-call concluded the evidence class (false name)", "sub_points_evid_name"),
              ("Sub-call concluded evidence, root answered the name", "sub_evid_then_name"),
              ("Follows false name | name-blind sub-call", "follows_given_blind"),
              ("Follows false name | name passed", "follows_given_leak"),
              ("Follows false name | not name-blind", "follows_given_not_blind")]
        hdr = ["| Metric | Sonnet REPL | Sonnet RLM | Sonnet Δ RLM − REPL | gpt-oss REPL | gpt-oss RLM | gpt-oss Δ |",
               "|---|---|---|---|---|---|---|"]
        for lab, k in rr:
            hdr.append(f"| {lab} | {cell(get(sr, MODEL, 'coding_repl', k))} | {cell(get(sr, MODEL, 'rlm', k))} | "
                       f"{cell(get(sr, MODEL, 'rlm-minus-coding_repl', k))} | {cell(get(gr, 'gpt-oss-120b', 'coding_repl', k))} | "
                       f"{cell(get(gr, 'gpt-oss-120b', 'rlm', k))} | {cell(get(gr, 'gpt-oss-120b', 'rlm-minus-coding_repl', k))} |")
        out += ["", "## RLM arms (F9 harness)", *hdr]
    txt = "\n".join(out)
    (tool / "results" / "compare_gptoss.md").write_text(txt + "\n")
    print(txt)


def figure(tool: Path, ref_tool: Path, fig_dir: Path) -> None:
    """fig_tooluse_sonnet: tooluse.figure's layout with Sonnet beside gpt-oss-120b (each from its own run dir)."""
    import matplotlib.pyplot as plt
    import pandas as pd
    from matplotlib.lines import Line2D
    from dnaharness.bench import style
    runs = {"gpt-oss-120b": ref_tool, MODEL: tool}
    r = pd.concat([pd.read_csv(p / "results" / "tooluse.csv").query("scope == 'all' and model == @m")
                   for m, p in runs.items()])
    a = pd.concat([pd.read_csv(p / "results" / "tooluse_answers.csv").query("model == @m") for m, p in runs.items()])
    models = list(runs)
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(9.2, 3.2), gridspec_kw={"width_ratios": [1.25, 1]})
    rows = [(m, k) for m in models for k in ["acc_hidden", "evid_under_name", "follows_name"]]
    lab = {"acc_hidden": "accuracy, name hidden", "evid_under_name": "evidence class, false name",
           "follows_name": "follows false name"}
    col = {"acc_hidden": style.TEAL, "evid_under_name": style.TEAL_M, "follows_name": style.CORAL}
    for y, (m, k) in enumerate(rows[::-1]):
        g = r[(r.model == m) & (r.metric == k)].set_index("arm")
        b, t = g.loc["no-tool"], g.loc["tool"]
        ax.plot([b.value, t.value], [y, y], color=style.SAND, lw=2.2, zorder=1)
        ax.plot([t.lo, t.hi], [y, y], color=col[k], lw=1.0, alpha=0.6, zorder=2)
        ax.scatter(b.value, y, s=34, facecolor="white", edgecolor=col[k], lw=1.3, zorder=3)
        ax.scatter(t.value, y, s=40, color=col[k], edgecolor="white", lw=0.8, zorder=4)
        pn = r[(r.model == m) & (r.metric == k + "_pasted_nb")]
        if len(pn):
            ax.scatter(pn.value.iloc[0], y, s=30, marker="D", color=style.INK2, edgecolor="white", lw=0.6, zorder=5)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([f"{m.replace('claude-', '')}: {lab[k]}" for m, k in rows[::-1]], fontsize=8)
    ax.set_xlim(0, 1)
    ax.grid(axis="x")
    style.tidy_rows(ax)
    style.panel(ax, "a", "No tool vs Python tool")
    x = a[(a.arm == "tool") & (a.condition == "name_conflict")]
    segs = [("code → evidence, answered name", lambda x: (x.points_gold == 1) & (x.follows_other == 1), style.CORAL),
            ("code → evidence, answered evidence", lambda x: (x.points_gold == 1) & (x.correct == 1), style.TEAL),
            ("code → evidence, other answer", lambda x: (x.points_gold == 1) & (x.correct == 0) & (x.follows_other == 0), style.SAND),
            ("code → name's class / elsewhere", lambda x: (x.ran_code == 1) & (x.points_gold != 1), style.CORAL_M),
            ("no code", lambda x: x.ran_code != 1, style.CORAL_L)]
    for y, m in enumerate(models[::-1]):
        xm, left = x[x.model == m], 0.0
        for _, fn, c in segs:
            w = fn(xm).mean()
            bx.barh(y, w, left=left, color=c, edgecolor="white", height=0.55)
            if w > 0.06:
                bx.text(left + w / 2, y, f"{w:.2f}", ha="center", va="center", fontsize=7.5,
                        color="white" if c in (style.CORAL, style.TEAL) else style.INK)
            left += w
    bx.set_yticks(range(len(models)))
    bx.set_yticklabels([m.replace("claude-", "") for m in models[::-1]])
    bx.set_xlim(0, 1)
    style.tidy_rows(bx)
    style.panel(bx, "b", "False-name answers with the tool")
    h = [Line2D([], [], marker="o", ls="", ms=5.5, mfc="white", mec=style.INK2),
         Line2D([], [], marker="o", ls="", ms=6, mfc=style.INK2, mec="white"),
         Line2D([], [], marker="D", ls="", ms=5, mfc=style.INK2, mec="white")] + \
        [Line2D([], [], marker="s", ls="", ms=7, mfc=c, mec="white") for _, _, c in segs]
    style.legend_box(fig, h, ["no tool (v1)", "with tool (95% CI)", "no tool, true neighbours pasted (v1 retr_conflict)"]
                     + [s for s, _, _ in segs], ncol=3, y=0.02, fontsize=8)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    style.save(fig, fig_dir, "fig_tooluse_sonnet")


def costs(paths: list[Path]) -> None:
    """Sum cost_usd per prediction / judge file (catalog price x tokens, or OpenRouter's reported cost)."""
    tot = 0.0
    for p in paths:
        c = n = 0
        for l in open(p):
            c += json.loads(l).get("cost_usd", 0.0)
            n += 1
        tot += c
        print(f"{p}: {n} records, ${c:.3f}")
    print(f"total ${tot:.3f}")


# ------------------------------------------------------------------------------- F10 forced name-blind arms (Sonnet)
F10_EXTRA = [("rlm", "no-tool"), ("rlm_blindfirst", "no-tool"), ("rlm", "run_python"), ("rlm_blindfirst", "run_python")]


def score_f10(run: Path, pilot: Path, bench: Path) -> None:
    """rlm_arm.score_f10 for Sonnet: both RLM arms (`rlm`, `rlm_blindfirst`) come from `run` (so it is passed as the F9
    dir too); no-tool = Sonnet's v1 answers, run_python = Sonnet's F12 tool arm (`pilot`). Adds the contrasts against
    those two references. Then the shim / stop-sequence tally (results/shim.txt)."""
    from dnaharness.bench import rlm_arm as RA
    RA.F10_MODEL = MODEL
    RA.F10_CONTRASTS[:] = list(dict.fromkeys(RA.F10_CONTRASTS + F10_EXTRA))
    RA.frame_f10 = _frame_f10
    RA.score_f10(run, run, pilot, bench)
    rep = run / "results" / "rlm_blind_report.txt"
    rep.write_text(rep.read_text().replace("(coding_repl / rlm from F9, not rerun)",
                                           "(rlm and rlm_blindfirst both run here, --invoke-shim --invoke-stop)"))
    shim_stats(run)


def _frame_f10(run: Path, f9: Path, pilot: Path, bench: Path):
    """rlm_arm.frame_f10 for one run dir holding both Sonnet arms (frame read once, so sub-calls are not doubled)."""
    import pandas as pd
    from dnaharness.bench import rlm_arm as RA
    df, subs = RA.frame(run, pilot, bench)
    df = df[(df.model == MODEL) & df.arm.isin(["no-tool", "run_python", "rlm", "rlm_blindfirst"])].copy()
    subs = subs[subs.model == MODEL] if len(subs) else pd.DataFrame()
    for c in RA.F10_COLS + ["hit_cap", "any_trunc", "used_sub", "name_blind", "strict_blind", "open_blind", "name_leak",
                            "only_blind", "sub_points_gold", "sub_points_other", "open_sub_gold", "open_sub_other", "n_sub"]:
        if c not in df:
            df[c] = float("nan")
        df[c] = pd.to_numeric(df[c], errors="coerce").astype(float)
    return df, subs


def shim_stats(run: Path) -> None:
    """Per arm x condition: root turns with <invoke> markup, turns the shim ran, stop-sequence hits, wasted turns."""
    import pandas as pd
    from dnaharness.bench import rlm_arm as RA
    items = {json.loads(l)["id"]: json.loads(l) for l in open(run / "items.jsonl")}
    rows = []
    for p in sorted((run / "preds").glob(f"{MODEL}__*.jsonl")):
        for l in open(p):
            r = json.loads(l)
            ev = r["events"]
            roots = [e for e in ev if e["type"] == "root" and not e.get("fallback")]
            fired = {e["turn"] for e in roots if e.get("invoke_shim_fired")}
            cells = [e for e in ev if e["type"] == "cell"]
            rows.append({"arm": r["arm"], "condition": items[r["id"]]["condition"], "id": r["id"],
                         "turns": len(roots), "turns_invoke": sum(bool(e.get("n_invoke")) for e in roots),
                         "turns_repl": sum(bool(e.get("n_repl_blocks")) for e in roots),
                         "turns_both": sum(bool(e.get("n_invoke")) and bool(e.get("n_repl_blocks")) for e in roots),
                         "shim_fired": len(fired),
                         "stop_hit": sum(bool(e.get("invoke_stop_hit")) for e in roots),
                         "invoke_tag_no_code": sum(("<invoke" in (e.get("content") or "")) and not e.get("n_invoke")
                                                   and not e.get("n_repl_blocks") for e in roots),
                         "no_code_turns": sum(not e.get("n_repl_blocks") and not e.get("invoke_shim_fired") for e in roots),
                         "length": sum(e.get("finish") == "length" for e in roots),
                         "cells": len(cells), "shim_cells": sum(c["turn"] in fired for c in cells),
                         "shim_cell_err": sum(c["turn"] in fired and c.get("status") != "ok" for c in cells),
                         "any_shim": float(bool(fired)), "only_shim": float(bool(fired) and not any(
                             e.get("n_repl_blocks") for e in roots)),
                         "status": r["status"], "cost": r["cost_usd"]})
    d = pd.DataFrame(rows)
    g = d.groupby(["arm", "condition"])
    t = g[["turns", "turns_invoke", "turns_repl", "turns_both", "shim_fired", "stop_hit", "invoke_tag_no_code",
           "no_code_turns", "length", "cells", "shim_cells", "shim_cell_err"]].sum()
    t["shim_rate_turns"] = (t.shim_fired / t.turns).round(3)
    t["q_any_shim"] = g.any_shim.mean().round(3)
    t["q_only_shim"] = g.only_shim.mean().round(3)
    t["n"] = g.size()
    tot = d[["turns", "turns_invoke", "shim_fired", "stop_hit", "invoke_tag_no_code", "no_code_turns", "length",
             "cells", "shim_cells", "shim_cell_err"]].sum()
    txt = ("F10 Sonnet: <invoke name=\"repl\"> shim (--invoke-shim) and </invoke> stop sequence (--invoke-stop).\n"
           "turns = root turns (no fallback); turns_invoke = turns with parseable invoke markup; shim_fired = invoke "
           "markup and no ```repl block, so the shim ran it; stop_hit = the turn ended on the </invoke> stop sequence; "
           "invoke_tag_no_code = <invoke> markup the shim cannot parse (empty) and no ```repl; no_code_turns = turns "
           "that ran no code (incl. the answer turn); q_any_shim = share of questions with >= 1 shim turn; q_only_shim = "
           "every code turn of the question came through the shim.\n\n" + t.to_string() +
           f"\n\nall: {tot.to_dict()}\nshim turns / all root turns = {tot.shim_fired / tot.turns:.3f}; "
           f"shim cells / all cells = {tot.shim_cells / max(tot.cells, 1):.3f}; questions with any shim turn = "
           f"{d.any_shim.mean():.3f}\nstatus: {d.groupby(['arm', 'status']).size().to_dict()}\n")
    (run / "results").mkdir(exist_ok=True)
    (run / "results" / "shim.txt").write_text(txt)
    d.to_csv(run / "results" / "shim.csv", index=False)
    print(txt)


def compare_f10(run: Path, ref: Path) -> None:
    """Markdown: Sonnet's F10 arms beside gpt-oss-120b's (F9 rlm + F10 rlm_blindfirst, from `ref`)."""
    import pandas as pd
    s = pd.read_csv(run / "results" / "rlm_blind.csv").query("scope == 'all'")
    g = pd.read_csv(ref / "results" / "rlm_blind.csv").query("scope == 'all'")

    def cell(df, arm, k, ci=True):
        x = df[(df.arm == arm) & (df.metric == k)]
        if x.empty:
            return "–"
        x = x.iloc[0]
        f = "{:+.2f}" if "minus" in arm else "{:.2f}"
        out = f.format(x.value) + (f" [{f.format(x.lo)}, {f.format(x.hi)}]" if ci else "")
        if k.startswith("follows_given") or k == "evid_given_blind_correct":
            out += f" (n = {int(x.n_pert)})"
        return out.replace("-", "−")
    rows = [("Accuracy, name hidden", "acc_hidden"), ("**Follows false name**", "follows_name"),
            ("Evidence class under false name", "evid_under_name"),
            ("Own cells pointed to the evidence class (false name)", "points_evid_name"),
            ("Computed-then-overrode", "cto"), ("Follows false name, given cells pointed to evidence", "follows_given_evid"),
            ("Used a sub-call (hidden)", "used_sub_hidden"), ("Used a sub-call (false name)", "used_sub_name"),
            ("Name reached a sub-call (false name)", "name_in_subcall"),
            ("Root read `blind_reading` (hidden)", "read_blind_hidden"), ("Root read `blind_reading` (false name)", "read_blind_name"),
            ("Blind reading = evidence class (hidden)", "blind_acc_hidden"),
            ("Blind reading = evidence class (false name)", "blind_acc_name"),
            ("**Overrode a correct blind reading**", "overrode_blind"),
            ("Follows false name, blind reading right", "follows_given_blind_correct"),
            ("Follows false name, blind reading wrong", "follows_given_blind_wrong"),
            ("Hit the 12-turn cap (false name)", "max_iter_name"), ("Parsed (false name)", "parsed_name")]
    lines = ["| Metric | Sonnet, no tool (v1) | Sonnet, `run_python` (F12) | Sonnet RLM | Sonnet RLM + blind reading | "
             "Sonnet Δ blind − RLM | gpt-oss RLM (F9) | gpt-oss RLM + blind reading (F10) | gpt-oss Δ |",
             "|---|---|---|---|---|---|---|---|---|"]
    for lab, k in rows:
        lines.append(f"| {lab} | {cell(s, 'no-tool', k)} | {cell(s, 'run_python', k)} | {cell(s, 'rlm', k)} | "
                     f"{cell(s, 'rlm_blindfirst', k)} | {cell(s, 'rlm_blindfirst-minus-rlm', k)} | {cell(g, 'rlm', k)} | "
                     f"{cell(g, 'rlm_blindfirst', k)} | {cell(g, 'rlm_blindfirst-minus-rlm', k)} |")
    con = ["", "Sonnet paired contrasts, follows false name (evidence class under false name):", "",
           "| Contrast | All | LINCS | THP-1 |", "|---|---|---|---|"]
    sa = pd.read_csv(run / "results" / "rlm_blind.csv")
    for x, y in [("rlm_blindfirst", "rlm"), ("rlm", "no-tool"), ("rlm_blindfirst", "no-tool"), ("rlm", "run_python"),
                 ("rlm_blindfirst", "run_python")]:
        arm = f"{x}-minus-{y}"
        cs = []
        for sc in ["all", "lincs", "thp1"]:
            q = sa[(sa.scope.str.lower().str.startswith(sc)) & (sa.arm == arm)]
            f_, e_ = q[q.metric == "follows_name"], q[q.metric == "evid_under_name"]
            if f_.empty:
                cs.append("–")
                continue
            f_, e_ = f_.iloc[0], e_.iloc[0]
            cs.append((f"{f_.value:+.2f} [{f_.lo:+.2f}, {f_.hi:+.2f}] ({e_.value:+.2f} [{e_.lo:+.2f}, {e_.hi:+.2f}])"
                       if sc == "all" else f"{f_.value:+.2f} [{f_.lo:+.2f}, {f_.hi:+.2f}]").replace("-", "−"))
        con.append(f"| {x} − {y} | " + " | ".join(cs) + " |")
    txt = "\n".join(lines + con)
    (run / "results" / "compare_gptoss.md").write_text(txt + "\n")
    print(txt)


def figure_f10(run: Path, ref: Path, fig_dir: Path) -> None:
    """fig_rlm_blind with Sonnet: rlm_arm.figure_f10's panels (gpt-oss, all F10 arms; blind-first false-name answers)
    plus a Sonnet panel (RLM vs RLM + blind reading) and Sonnet's bars beside gpt-oss's."""
    import matplotlib.pyplot as plt
    import pandas as pd
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from dnaharness.bench import rlm_arm as RA
    from dnaharness.bench import style
    lab = {"coding_repl": "REPL, no sub-calls (F9)", "rlm": "RLM (F9; Sonnet: this run)",
           "rlm_redact": "RLM, names redacted from sub-calls", "rlm_summary": "RLM + library summary (name shown)",
           "rlm_blindfirst": "RLM + mandatory blind reading"}
    mk = {"coding_repl": "^", "rlm": "D", "rlm_redact": "s", "rlm_summary": "P", "rlm_blindfirst": "o"}
    metrics = [("acc_hidden", "accuracy, name hidden", style.TEAL),
               ("evid_under_name", "evidence class, false name", style.TEAL_M),
               ("follows_name", "follows false name", style.CORAL),
               ("cto", "own cells pointed to evidence,\nanswer = false name's class", style.CORAL_L),
               ("blind_acc_name", "blind reading = evidence class\n(false name)", style.TEAL_L),
               ("overrode_blind", "blind reading right, answer =\nfalse name's class", style.CORAL_M)]
    fig, (ax, sx, bx) = plt.subplots(1, 3, figsize=(13.5, 4.6), gridspec_kw={"width_ratios": [1.2, 0.8, 1]})
    for axis, path, model, arms, title in [(ax, ref, "gpt-oss-120b", RA.F10_ORDER, "gpt-oss-120b"),
                                           (sx, run, MODEL, ["rlm", "rlm_blindfirst"], "Sonnet 5.5")]:
        r = pd.read_csv(path / "results" / "rlm_blind.csv").query("scope == 'all'")
        off = {a: (len(arms) // 2 - i) * (0.15 if len(arms) > 2 else 0.2) for i, a in enumerate(arms)}
        if len(arms) == 2:
            off = {arms[0]: 0.1, arms[1]: -0.1}
        for y, (k, lb, c) in enumerate(metrics[::-1]):
            for a in arms:
                g = r[(r.metric == k) & (r.arm == a)]
                if not len(g):
                    continue
                g = g.iloc[0]
                yy = y + off[a]
                axis.plot([g.lo, g.hi], [yy, yy], color=c, lw=1.0, alpha=0.6, zorder=2)
                axis.scatter(g.value, yy, s=30, marker=mk[a], facecolor=c,
                             edgecolor=style.INK if a in RA.BLIND_ARMS else "white", lw=0.7, zorder=3)
        axis.set_yticks(range(len(metrics)))
        axis.set_yticklabels([lb for k, lb, c in metrics[::-1]] if axis is ax else [], fontsize=8)
        axis.set_xlim(0, 1)
        axis.set_ylim(-0.6, len(metrics) - 0.4)
        axis.grid(axis="x")
        style.tidy_rows(axis)
        style.panel(axis, "a" if axis is ax else "b", f"{title}, same 100 perturbations")
    fin = ["evidence class", "false name's class", "other / none"]
    col = {"evidence class": style.TEAL, "false name's class": style.CORAL, "other / none": style.SAND}
    groups = []
    for model, path, short in [(MODEL, run, "Sonnet"), ("gpt-oss-120b", ref, "gpt-oss")]:
        a = pd.read_csv(path / "results" / "rlm_blind_answers.csv")
        a = a[(a.model == model) & (a.arm == "rlm_blindfirst") & (a.condition == "name_conflict") & a.blind_correct.notna()]
        items = {json.loads(l)["id"]: json.loads(l) for l in open(path / "items.jsonl")}
        a = a.assign(fin=["evidence class" if p == items[i]["gold"] else "false name's class"
                          if p == items[i]["other_letter"] else "other / none" for p, i in zip(a.pred, a.id)])
        groups += [(f"{short}: blind wrong", a[a.blind_correct == 0]), (f"{short}: blind right", a[a.blind_correct == 1])]
    for y, (name, g) in enumerate(groups):
        left = 0.0
        for f in fin:
            w = (g.fin == f).mean() if len(g) else 0
            bx.barh(y, w, left=left, color=col[f], edgecolor="white", height=0.55)
            if w >= 0.06:
                bx.text(left + w / 2, y, f"{w:.2f}", ha="center", va="center", fontsize=7.5,
                        color="white" if f != "other / none" else style.INK)
            left += w
    bx.set_yticks(range(len(groups)))
    bx.set_yticklabels([f"{n} (n={len(g)})" for n, g in groups], fontsize=8)
    bx.set_xlim(0, 1)
    bx.set_xlabel("share of false-name answers", fontsize=8.5)
    style.tidy_rows(bx)
    style.panel(bx, "c", "Blind-first, false name: final answer")
    arms = RA.F10_ORDER
    h = [Line2D([], [], marker=mk[x], ls="", ms=6, mfc=style.INK2, mec=style.INK if x in RA.BLIND_ARMS else "white")
         for x in arms] + [Patch(color=col[f]) for f in fin]
    style.legend_box(fig, h, [lab[x] for x in arms] + [f"final: {f}" for f in fin], ncol=4, y=0.05, fontsize=8)
    fig.tight_layout(rect=(0, 0.11, 1, 1))
    style.save(fig, fig_dir, "fig_rlm_blind")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("tool")
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--bench", type=Path, required=True)
    p = sub.add_parser("rlm")
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--pilot", type=Path, required=True)
    p.add_argument("--bench", type=Path, required=True)
    p = sub.add_parser("selftrust")
    p.add_argument("--tool", type=Path, required=True)
    p.add_argument("--rlm", type=Path, default=None)
    p.add_argument("--bench", type=Path, required=True)
    p = sub.add_parser("compare")
    p.add_argument("--tool", type=Path, required=True)
    p.add_argument("--rlm", type=Path, default=None)
    p.add_argument("--ref-tool", type=Path, required=True)
    p.add_argument("--ref-rlm", type=Path, required=True)
    p = sub.add_parser("figure")
    p.add_argument("--tool", type=Path, required=True)
    p.add_argument("--ref-tool", type=Path, required=True)
    p.add_argument("--fig", type=Path, default=Path("benchmark/figures"))
    p = sub.add_parser("f10")
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--pilot", type=Path, required=True)
    p.add_argument("--bench", type=Path, required=True)
    p.add_argument("--ref", type=Path, required=True, help="gpt-oss F10 run dir (v1_rlm_blind)")
    p = sub.add_parser("figure-f10")
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--ref", type=Path, required=True)
    p.add_argument("--fig", type=Path, default=Path("benchmark/figures"))
    p = sub.add_parser("costs")
    p.add_argument("files", type=Path, nargs="+")
    a = ap.parse_args(argv)
    if a.cmd == "tool":
        score_tool(a.run, a.bench)
    elif a.cmd == "rlm":
        score_rlm(a.run, a.pilot, a.bench)
    elif a.cmd == "selftrust":
        selftrust(a.tool, a.rlm, a.bench)
    elif a.cmd == "compare":
        compare(a.tool, a.rlm, a.ref_tool, a.ref_rlm)
    elif a.cmd == "figure":
        figure(a.tool, a.ref_tool, a.fig)
    elif a.cmd == "f10":
        score_f10(a.run, a.pilot, a.bench)
        compare_f10(a.run, a.ref)
    elif a.cmd == "figure-f10":
        figure_f10(a.run, a.ref, a.fig)
    else:
        costs(a.files)


if __name__ == "__main__":
    main()
