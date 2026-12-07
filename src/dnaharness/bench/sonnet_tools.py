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
    else:
        costs(a.files)


if __name__ == "__main__":
    main()
