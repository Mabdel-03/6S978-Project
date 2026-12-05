"""The pre-registered gate for the OOD-reasoning families (docs/OOD_REASONING_TASKS.md).

Thresholds live in configs/bm_gate.yaml, committed before any screening task was generated. This
module only evaluates measured metrics against them and renders the verdict; it never computes a
metric, so the thresholds cannot drift toward whatever the screen happened to produce.

    python -m dnaharness.bm.gate --subfamily dms --metrics screen_metrics.json
    python -m dnaharness.bm.gate --all

Exit codes make the gate usable in a shell chain, so full-scale generation is guarded by the gate
rather than by a convention someone has to remember:

    ... gate --subfamily dms && ... pairs dms --n 60000

    0  GO            every check passed
    2  NO-GO         a check failed
    3  INCONCLUSIVE  a required metric is missing, or too few usable items
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import yaml

from dnaharness.config import REPO_ROOT

CONFIG = REPO_ROOT / "configs" / "bm_gate.yaml"

SUBFAMILIES: Tuple[str, ...] = ("dms", "stab", "epi", "rulecomp", "mpra-gpra", "mpra-lenti",
                                # v3: family B redesigned as five eval splits
                                "rulecomp-atoms", "rulecomp-flat-id", "rulecomp-flat-ood",
                                "rulecomp-nested", "rulecomp-relational",
                                # v4: family M, mutational composition
                                "mutcomp-singles", "mutcomp-k2", "mutcomp-deep",
                                # v5: family R, regulatory-DNA composition
                                "regcomp-atoms", "regcomp-pairs-id", "regcomp-pairs-ood", "regcomp-triads")

GO, NOGO, INCONCLUSIVE = "GO", "NO-GO", "INCONCLUSIVE"
EXIT = {GO: 0, NOGO: 2, INCONCLUSIVE: 3}


@dataclass(frozen=True)
class Check:
    """One gate condition. `metric` is read from the measured metrics, `bound` from the thresholds.

    kind:
      "ge"      metric >= bound
      "le"      metric <= bound
      "near"    |metric - target| <= bound
    """
    name: str
    metric: str
    kind: str
    bound: str
    target: float = 0.0
    label: str = ""
    target_key: str = ""     # read the "near" target from the thresholds rather than from `target`

    def describe(self, m: float, b: float, target: Optional[float] = None) -> str:
        def n(v: float) -> str:
            return f"{int(v):,}" if float(v).is_integer() and abs(v) >= 100 else f"{v:.3f}"

        if self.kind == "ge":
            return f"{n(m)} >= {n(b)}"
        if self.kind == "le":
            return f"{n(m)} <= {n(b)}"
        t = self.target if target is None else target
        return f"|{m:.3f} - {t:.3f}| <= {b:.3f}"

    def passes(self, m: float, b: float, target: Optional[float] = None) -> bool:
        if self.kind == "ge":
            return m >= b
        if self.kind == "le":
            return m <= b
        t = self.target if target is None else target
        return abs(m - t) <= b


# The catalogue. A family's `checks:` list in configs/bm_gate.yaml names entries here, so adding a
# threshold to the yaml without a Check (or vice versa) is a loud error, not a silently skipped gate.
CHECKS: Dict[str, Check] = {
    "items": Check("items", "n", "ge", "n_min", label="usable screening items"),
    "balance": Check("balance", "gold_at_pos0", "near", "balance_tol", 0.5,
                     "gold presented first"),
    "balance_binary": Check("balance_binary", "answer_yes", "near", "balance_tol", 0.5,
                            "P(answer = yes)"),
    "scorer": Check("scorer", "mapped", "ge", "mapped_min", label="native mapped rate"),
    # `chance` is per-family: 0.5 for a 2-way pick, 1/3 for A3's three-way epistasis question.
    "construction": Check("construction", "prompt_text_acc", "near", "prompt_text_chance_tol", 0.5,
                          "model without the bio input (must be chance)", target_key="chance"),
    "construction_bio": Check("construction_bio", "no_rule_acc", "near", "prompt_text_chance_tol", 0.5,
                              "model without the rule (must be chance)", target_key="chance"),
    "premium": Check("premium", "composition_premium", "ge", "premium_min",
                     label="composition premium (oracle - linear joint)"),
    "covariate_leak": Check("covariate_leak", "covariate_leak", "le", "covariate_leak_max",
                            label="covariates alone (organism, length, annotation score)"),
    "site_text_leak": Check("site_text_leak", "site_text_leak", "le", "site_text_leak_max",
                            label="site features from the SHOWN text alone"),
    "text_headroom": Check("text_headroom", "text_probe", "le", "text_probe_max",
                           label="text probe (headroom)"),
    "bio_signal": Check("bio_signal", "bio_probe", "ge", "bio_min", label="bio probe"),
    "residual": Check("residual", "resid", "ge", "resid_acc_min", label="resid joint-text"),
    "residual_lo": Check("residual_lo", "resid_lo", "ge", "resid_lo_min",
                         label="resid lower bound"),
    "text_cue": Check("text_cue", "text_cue_acc", "le", "text_cue_max",
                      label="model with the substitution named"),
    "additive": Check("additive", "additive_acc", "le", "additive_max",
                      label="additive null (A3 adversary)"),
    "oracle": Check("oracle", "oracle", "ge", "oracle_min", label="oracle composition"),
    "ceiling": Check("ceiling", "ceiling", "ge", "ceiling_min", label="compositional ceiling"),
    "perprop": Check("perprop", "perprop_auroc", "ge", "perprop_auroc_min",
                     label="per-property probe AUROC"),
    "rule_text_leak": Check("rule_text_leak", "rule_text_leak", "le", "rule_text_leak_max",
                            label="rule text alone"),
    "flat_probe_ood": Check("flat_probe_ood", "flat_probe_ood", "le", "flat_probe_ood_max",
                            label="flat probe on held-out rule combinations"),
    # v3
    "perprop_floor": Check("perprop_floor", "perprop_auroc_floor", "ge", "perprop_floor_min",
                           label="worst single property's probe AUROC"),
    "shortcut": Check("shortcut", "shortcut_excess", "le", "shortcut_excess_max",
                      label="subset-reader shortcut beyond its analytic floor"),
    # v4
    "composable": Check("composable", "additive_oracle", "ge", "additive_oracle_min",
                        label="composing the true single-mutant pieces"),
    "count_leak": Check("count_leak", "count_rule_acc", "near", "balance_tol", 0.5,
                        "fewer-substitutions-wins rule (must be chance)"),
}


def _cfg(path: Optional[Path] = None) -> dict:
    return yaml.safe_load((path or CONFIG).read_text())


def thresholds(subfamily: str, path: Optional[Path] = None) -> dict:
    """defaults, overridden by the family's own entry, plus `version` / `registered` / `screen`."""
    cfg = _cfg(path)
    if subfamily not in cfg["per_family"]:
        raise KeyError(f"{subfamily} is not in {(path or CONFIG).name}; known: {sorted(cfg['per_family'])}")
    out = dict(cfg["defaults"])
    out.update(cfg["per_family"][subfamily] or {})
    out["version"] = cfg["version"]
    out["registered"] = str(cfg["registered"])
    out["screen"] = cfg["screen"]
    return out


@dataclass
class GateResult:
    subfamily: str
    version: int
    registered: str
    verdict: str
    metrics: Dict[str, float] = field(default_factory=dict)
    checks: List[Tuple[str, bool, str]] = field(default_factory=list)   # (label, passed, detail)
    missing: List[str] = field(default_factory=list)

    @property
    def n(self) -> int:
        return int(self.metrics.get("n", 0))

    def as_dict(self) -> dict:
        return {"subfamily": self.subfamily, "version": self.version, "registered": self.registered,
                "verdict": self.verdict, "metrics": self.metrics, "missing": self.missing,
                "checks": [{"name": n, "passed": p, "detail": d} for n, p, d in self.checks]}


def evaluate(subfamily: str, metrics: Dict[str, float], path: Optional[Path] = None) -> GateResult:
    th = thresholds(subfamily, path)
    names: Sequence[str] = th.get("checks") or []
    unknown = [n for n in names if n not in CHECKS]
    if unknown:
        raise KeyError(f"{subfamily}: unknown check(s) {unknown}; known: {sorted(CHECKS)}")

    res = GateResult(subfamily=subfamily, version=int(th["version"]), registered=th["registered"],
                     verdict=INCONCLUSIVE, metrics=dict(metrics))
    for name in names:
        c = CHECKS[name]
        if c.metric not in metrics or metrics[c.metric] is None:
            res.missing.append(c.metric)
            continue
        if c.bound not in th:
            raise KeyError(f"{subfamily}: check '{name}' needs threshold '{c.bound}' in the yaml")
        if c.target_key and c.target_key not in th:
            raise KeyError(f"{subfamily}: check '{name}' needs target '{c.target_key}' in the yaml")
        target = float(th[c.target_key]) if c.target_key else None
        m, b = float(metrics[c.metric]), float(th[c.bound])
        res.checks.append((c.label or name, c.passes(m, b, target), c.describe(m, b, target)))

    if res.missing:
        res.verdict = INCONCLUSIVE
    elif not all(p for _, p, _ in res.checks):
        res.verdict = NOGO
    else:
        res.verdict = GO
    return res


def ranking_row(res: GateResult) -> str:
    """One row in rank.py's 10-column format, so it drops straight into summary.md."""
    m = res.metrics

    def f(key: str, signed: bool = False) -> str:
        v = m.get(key)
        if v is None:
            return "-"
        return f"{v:+.3f}" if signed else f"{v:.3f}"

    resid = f("resid", signed=True)
    if m.get("resid_lo") is not None and m.get("resid_hi") is not None:
        resid += f" [{m['resid_lo']:.3f}, {m['resid_hi']:.3f}]"
    gap = "-"
    if m.get("joint_probe") is not None and m.get("model_wt") is not None:
        gap = f"{m['joint_probe'] - m['model_wt']:+.3f}"
    return (f"| {res.subfamily} | pair/binary acc ({res.n:,} screen) | {f('model_wt')} | "
            f"{f('model_shuf')} | {f('text_probe')} | {f('bio_probe')} | {f('joint_probe')} | "
            f"{resid} | {gap} | {res.verdict} |")


def render(res: GateResult) -> str:
    lines = [f"[gate] {res.subfamily}   version {res.version}   registered {res.registered}"]
    width = max((len(l) for l, _, _ in res.checks), default=0)
    for label, passed, detail in res.checks:
        lines.append(f"  {label:<{width}}  {detail:<22}  {'PASS' if passed else 'FAIL'}")
    for key in res.missing:
        lines.append(f"  {key:<{width}}  {'not measured':<22}  MISSING")
    lines.append(f"  VERDICT: {res.verdict}")
    lines.append(ranking_row(res))
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--subfamily", choices=SUBFAMILIES)
    ap.add_argument("--metrics", type=Path, help="JSON file of measured metrics")
    ap.add_argument("--all", action="store_true", help="roll up every subfamily's recorded gate json")
    ap.add_argument("--results", type=Path, default=REPO_ROOT / "results" / "bm",
                    help="where <subfamily>.gate.json files live")
    ap.add_argument("--json", type=Path, help="also write the result as JSON")
    ap.add_argument("--config", type=Path, default=None)
    a = ap.parse_args(argv)

    if a.all:
        print("| Family | Metric | model wt | model shuf | text | bio probe | joint | resid | gap | Verdict |")
        print("|---|---|---|---|---|---|---|---|---|---|")
        found = 0
        for sub in SUBFAMILIES:
            hits = sorted(a.results.glob(f"*/{sub}.gate.json"))
            if not hits:
                continue
            d = json.loads(hits[-1].read_text())
            res = GateResult(subfamily=d["subfamily"], version=d["version"],
                             registered=d["registered"], verdict=d["verdict"], metrics=d["metrics"])
            print(ranking_row(res))
            found += 1
        if not found:
            print("(no gate results recorded yet)", file=sys.stderr)
        return 0

    if not a.subfamily:
        ap.error("--subfamily is required unless --all is given")
    metrics = json.loads(a.metrics.read_text()) if a.metrics else {}
    res = evaluate(a.subfamily, metrics, a.config)
    print(render(res))
    if a.json:
        a.json.parent.mkdir(parents=True, exist_ok=True)
        a.json.write_text(json.dumps(res.as_dict(), indent=2, sort_keys=True) + "\n")
    return EXIT[res.verdict]


if __name__ == "__main__":
    raise SystemExit(main())
