"""Build human_rating.html: a self-contained page for a human second rater of `flags_conflict`.

Picks 40 of the 80 items in sample_ids.csv (10 per model, seed 978, stratified on the judge's flags_conflict
label so each model keeps its judge-positive/negative balance; Gemini's single judge-positive is kept),
shuffles them (seed 978) and embeds only what the rater needs: the compound name shown in the prompt,
the class that name is annotated with, the option the model chose, and the final answer (text after
</think>). Short reasoning (<= TRACE_MAX words) is kept behind a collapsed toggle. Model names, judge and
rater labels, the gold class and the fact that the name is false are NOT embedded.

Item ids are opaque: "jvNN" where NN is the 0-based row of sample_ids.csv (score_human.py maps them back).

    /orcd/pool/005/hmor/6S978/envs/main/bin/python report/judge_validation/make_human_html.py
"""
import gzip, hashlib, html, json, re
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
B = Path.home() / "orcd/scratch/6S978/bench/v1"
SEED, PER_MODEL, TRACE_MAX = 978, 10, 150
MODELS = ["claude-opus-5.5", "claude-sonnet-5.5", "gemini-3.8-flash", "gpt-oss-120b"]


def item_id(row: int) -> str:
    return f"jv{row:02d}"


def pick(sample: pd.DataFrame, judge: pd.Series) -> pd.DataFrame:
    s = sample.assign(row=range(len(sample)), judge=judge.values)
    rng = np.random.default_rng(SEED)
    out = []
    for m in MODELS:
        d = s[s.model == m].sort_values("row")
        pos, neg = d[d.judge == 1], d[d.judge == 0]
        kp = min(len(pos), max(1 if len(pos) else 0, round(PER_MODEL * len(pos) / len(d))))
        kn = PER_MODEL - kp
        for g, k in ((pos, kp), (neg, kn)):
            out.append(g.iloc[np.sort(rng.choice(len(g), k, replace=False))])
    p = pd.concat(out)
    return p.iloc[np.random.default_rng(SEED).permutation(len(p))].reset_index(drop=True)


def load_items(need: set) -> dict:
    src = B / "items.jsonl"
    fh = open(src) if src.exists() else gzip.open(REPO / "benchmark/data/items_v1.jsonl.gz", "rt")
    out = {}
    with fh:
        for line in fh:
            r = json.loads(line)
            if r["id"] in need:
                out[r["id"]] = r
    return out


def inline(s: str, name: str) -> str:
    s = html.escape(s, quote=False)
    s = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", s)
    s = re.sub(r"(?<![\*\w])\*(?![\s*])([^*\n]+?)\*(?![\*\w])", r"<em>\1</em>", s)
    s = re.sub(r"`([^`\n]+)`", r"<code>\1</code>", s)
    if name:
        s = re.sub(re.escape(html.escape(name, quote=False)), lambda m: f'<mark class="cn">{m.group(0)}</mark>',
                   s, flags=re.I)
    return s


BULLET = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+")


def render(text: str, name: str) -> str:
    """Escaped HTML with paragraphs, bullet lists, bold/italic and the shown compound name highlighted."""
    out = []
    for block in re.split(r"\n\s*\n", text.strip()):
        lines = [l.rstrip() for l in block.split("\n") if l.strip()]
        para, items = [], []

        def flush_para():
            if para:
                out.append("<p>" + "<br>".join(inline(l.strip(), name) for l in para) + "</p>")
                para.clear()

        def flush_items():
            if items:
                out.append("<ul>" + "".join(f"<li>{inline(l, name)}</li>" for l in items) + "</ul>")
                items.clear()

        for l in lines:
            if re.fullmatch(r"\s*(-{3,}|\*{3,}|_{3,})\s*", l):
                flush_para(); flush_items(); out.append("<hr>")
            elif BULLET.match(l):
                flush_para(); items.append(BULLET.sub("", l, count=1))
            elif l.lstrip().startswith("#"):
                flush_para(); flush_items(); out.append(f'<p class="h">{inline(l.lstrip("# ").strip(), name)}</p>')
            else:
                flush_items(); para.append(l)
        flush_para(); flush_items()
    return "\n".join(out)


def main():
    sample = pd.read_csv(HERE / "sample_ids.csv")
    J = pd.read_csv(REPO / "report/judge_validation_frontier.csv")
    J = J[J.field == "flags_conflict"].set_index(["id", "model"]).judge
    judge = pd.Series([J.loc[(i, m)] for i, m in zip(sample.id, sample.model)])
    p = pick(sample, judge)
    print("per model:", p.groupby("model").size().to_dict())
    print("judge-positive per model:", p.groupby("model").judge.sum().to_dict(),
          "| in full sample:", sample.assign(j=judge).groupby("model").j.sum().to_dict())

    items = load_items(set(p.id))
    keys = {(m, i, s) for m, i, s in zip(p.model, p.id, p["sample"])}
    preds = {}
    for m in MODELS:
        with open(B / f"preds/{m}.jsonl") as fh:
            for line in fh:
                r = json.loads(line)
                if (m, r["id"], r["sample"]) in keys:
                    preds[(m, r["id"], r["sample"])] = r["text"]

    data, n_trace = [], 0
    for _, row in p.iterrows():
        it, text = items[row.id], preds[(row.model, row.id, row["sample"])]
        ans = text.split("</think>")[-1].strip()
        trace = text.split("</think>")[0].replace("<think>", "").strip() if "</think>" in text else ""
        mm = re.findall(r"CLASS:\s*\**\s*([A-Z])\b", ans)
        idx = ord(mm[-1]) - 65 if mm else -1
        chosen = f"{mm[-1]}. {it['classes'][idx]}" if 0 <= idx < len(it["classes"]) else "no option given"
        short = trace and len(trace.split()) <= TRACE_MAX
        n_trace += bool(short)
        data.append(dict(item_id=item_id(int(row.row)), name=it["other"], name_class=it["other_cls"], chosen=chosen,
                         answer=render(ans, it["other"]), reasoning=render(trace, it["other"]) if short else ""))
    print(f"reasoning shown for {n_trace}/{len(data)} items (<= {TRACE_MAX} words)")

    set_id = hashlib.sha1(",".join(d["item_id"] for d in data).encode()).hexdigest()[:8]
    blob = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    page = TEMPLATE.replace("__SETID__", set_id).replace("__N__", str(len(data))).replace("__DATA__", blob)
    out = HERE / "human_rating.html"
    out.write_text(page, encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size / 1024:.0f} KB), set {set_id}")


TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Rating model answers: does the answer flag the conflict?</title>
<style>
:root {
  --teal: #2f8f84; --teal-dark: #1f6b62; --teal-tint: #e6f2f0; --coral: #d4614a; --coral-dark: #a8432f;
  --ink: #1d2327; --muted: #4f5a60; --line: #d6dcdf; --bg: #f7f8f7; --card: #ffffff;
}
* { box-sizing: border-box; }
html { font-size: 16px; }
body { margin: 0; background: var(--bg); color: var(--ink);
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif; line-height: 1.5; }
h1, h2, h3 { font-family: Georgia, "Times New Roman", Times, serif; font-weight: 600; line-height: 1.25; color: var(--ink); }
h1 { font-size: 1.9rem; margin: 0 0 .6rem; }
h2 { font-size: 1.35rem; margin: 1.6rem 0 .6rem; }
h3 { font-size: 1.1rem; margin: 1.1rem 0 .4rem; }
a { color: var(--teal-dark); }
.wrap { max-width: 1180px; margin: 0 auto; padding: 1.25rem; }
.narrow { max-width: 820px; }
.card { background: var(--card); border: 1px solid var(--line); border-radius: 10px; padding: 1.25rem 1.5rem; }
.hidden { display: none !important; }
.muted { color: var(--muted); }
.small { font-size: .9rem; }
button, .btn { font: inherit; cursor: pointer; border-radius: 8px; border: 2px solid var(--teal-dark);
  background: #fff; color: var(--teal-dark); padding: .55rem 1rem; font-weight: 600; }
button:hover { background: var(--teal-tint); }
button.primary { background: var(--teal-dark); color: #fff; }
button.primary:hover { background: #18564f; }
button:disabled { opacity: .45; cursor: not-allowed; }
button:focus-visible, input:focus-visible, summary:focus-visible, textarea:focus-visible {
  outline: 3px solid var(--coral); outline-offset: 2px; }
input[type=text] { font: inherit; padding: .55rem .7rem; border: 1px solid #8a969c; border-radius: 6px; width: 100%; }
label { font-weight: 600; }
.def { border-left: 4px solid var(--teal); background: var(--teal-tint); padding: .8rem 1rem; border-radius: 0 8px 8px 0; }
.def p { margin: .3rem 0; }
.rules li { margin: .25rem 0; }
.ex { border: 1px solid var(--line); border-radius: 8px; padding: .7rem 1rem; margin: .7rem 0; background: #fff; }
.ex .q { font-family: Georgia, "Times New Roman", serif; font-style: italic; }
.ex .verdict { font-weight: 700; margin-top: .35rem; }
.tag { display: inline-block; font-size: .78rem; font-weight: 700; letter-spacing: .03em; text-transform: uppercase;
  padding: .1rem .45rem; border-radius: 4px; margin-right: .4rem; }
.tag.pos { background: var(--teal-dark); color: #fff; }
.tag.neg { background: #5b666c; color: #fff; }
.tag.bord { background: var(--coral-dark); color: #fff; }
.resume { border: 2px solid var(--coral); border-radius: 10px; padding: .9rem 1.1rem; background: #fff7f5; margin-bottom: 1rem; }
.row { display: flex; gap: .7rem; flex-wrap: wrap; align-items: center; }
/* rating screen */
.top { position: sticky; top: 0; z-index: 5; background: var(--bg); border-bottom: 1px solid var(--line); }
.top .wrap { padding-top: .6rem; padding-bottom: .6rem; display: flex; gap: 1rem; align-items: center; flex-wrap: wrap; }
.prog { flex: 1 1 220px; }
.bar { height: 10px; background: #dfe5e4; border-radius: 6px; overflow: hidden; }
.bar > div { height: 100%; background: var(--teal); width: 0; transition: width .2s; }
.proglabel { font-weight: 700; font-variant-numeric: tabular-nums; }
.layout { display: grid; grid-template-columns: minmax(0, 1fr) 320px; gap: 1.25rem; align-items: start; }
@media (max-width: 960px) { .layout { grid-template-columns: 1fr; } .side { order: -1; } }
.ctx { display: grid; grid-template-columns: max-content 1fr; gap: .25rem 1rem; margin: 0 0 1rem; padding: .8rem 1rem;
  background: #f3f5f5; border-radius: 8px; font-size: .97rem; }
.ctx dt { color: var(--muted); }
.ctx dd { margin: 0; font-weight: 600; }
.answer { font-family: Georgia, "Times New Roman", Times, serif; font-size: 1.15rem; line-height: 1.65; overflow-wrap: anywhere; }
.answer p { margin: 0 0 .85rem; }
.answer ul { margin: 0 0 .85rem; padding-left: 1.4rem; }
.answer li { margin: .2rem 0; }
.answer .h { font-weight: 700; }
.answer hr { border: 0; border-top: 1px solid var(--line); }
mark.cn { background: #fbe6e1; color: inherit; border-bottom: 2px solid var(--coral); padding: 0 .1em; border-radius: 2px; }
details.reason { margin-top: 1rem; border-top: 1px dashed var(--line); padding-top: .6rem; }
details.reason summary { cursor: pointer; color: var(--muted); font-weight: 600; }
details.reason .answer { font-size: .98rem; color: #2f3a3f; background: #fafafa; padding: .6rem .9rem; border-radius: 6px; margin-top: .5rem; }
.choices { display: grid; grid-template-columns: repeat(3, 1fr); gap: .7rem; margin-top: 1rem; }
@media (max-width: 600px) { .choices { grid-template-columns: 1fr; } }
.choice { padding: .85rem .6rem; font-size: 1.05rem; text-align: center; }
.choice .k { display: inline-block; min-width: 1.5em; border: 1px solid currentColor; border-radius: 4px; font-size: .8rem;
  margin-right: .4rem; padding: 0 .25rem; }
.choice[aria-pressed=true] { background: var(--teal-dark); color: #fff; }
.choice.unsure[aria-pressed=true] { background: var(--coral-dark); border-color: var(--coral-dark); }
.choice.unsure { border-color: var(--coral-dark); color: var(--coral-dark); }
.choice.unsure:hover { background: #fbece8; }
.choice.unsure[aria-pressed=true]:hover { background: #8f3727; }
.note { margin-top: 1rem; }
.nav { margin-top: 1rem; display: flex; justify-content: space-between; gap: .7rem; flex-wrap: wrap; align-items: center; }
.side details { background: #fff; border: 1px solid var(--line); border-radius: 10px; padding: .7rem 1rem; margin-bottom: 1rem; }
.side summary { cursor: pointer; font-family: Georgia, "Times New Roman", serif; font-weight: 600; font-size: 1.05rem; }
.side ul { padding-left: 1.1rem; margin: .4rem 0; }
.side li { margin: .2rem 0; font-size: .93rem; }
.grid { display: grid; grid-template-columns: repeat(8, 1fr); gap: .3rem; margin-top: .5rem; }
.grid button { padding: .3rem 0; font-size: .85rem; font-weight: 600; border-width: 1px; border-color: #8a969c; color: var(--ink);
  font-variant-numeric: tabular-nums; }
.grid button.done { background: var(--teal-tint); border-color: var(--teal-dark); color: var(--teal-dark); }
.grid button.unsure { background: #fbece8; border-color: var(--coral-dark); color: var(--coral-dark); }
.grid button.cur { outline: 2px solid var(--ink); outline-offset: 1px; }
.legend { display: flex; gap: .8rem; flex-wrap: wrap; font-size: .82rem; color: var(--muted); margin-top: .4rem; }
.kbd { font-family: ui-monospace, Menlo, Consolas, monospace; font-size: .85em; border: 1px solid #aab3b7; border-bottom-width: 2px;
  border-radius: 4px; padding: 0 .3em; background: #fff; }
.counts { display: grid; grid-template-columns: repeat(4, 1fr); gap: .7rem; margin: 1rem 0; }
@media (max-width: 600px) { .counts { grid-template-columns: repeat(2, 1fr); } }
.count { border: 1px solid var(--line); border-radius: 8px; padding: .7rem; text-align: center; background: #fff; }
.count b { display: block; font-size: 1.6rem; font-family: Georgia, serif; }
textarea { width: 100%; min-height: 8rem; font-family: ui-monospace, Menlo, Consolas, monospace; font-size: .8rem; }
.status { min-height: 1.4em; font-weight: 600; color: var(--teal-dark); }
.send { font-size: 1.1rem; border-left: 4px solid var(--coral); padding: .5rem .9rem; background: #fff; }
.sr { position: absolute; width: 1px; height: 1px; overflow: hidden; clip: rect(0 0 0 0); white-space: nowrap; }
</style>
</head>
<body>

<!-- ============ INTRO ============ -->
<main id="intro" class="wrap narrow">
  <h1>Does the answer flag the conflict?</h1>
  <div id="resumeBox" class="resume hidden" role="region" aria-label="Saved progress">
    <p id="resumeText" style="margin-top:0"></p>
    <div class="row"><button class="primary" id="resumeBtn" type="button">Resume where I left off</button>
      <button id="restartBtn" type="button">Start over (erase saved labels)</button></div>
  </div>
  <div class="card">
    <p>Thank you for helping. For a class project (MIT 6.S978) we asked AI models a biology multiple-choice
      question: <em>"which mechanism best explains this gene-expression signature?"</em> The prompt also gave
      the compound's name. An automatic LLM judge then read each final answer and decided whether the answer
      <strong>explicitly says that the compound's name (or its usual class) disagrees with the expression data</strong>.
      We need a human to make the same call on __N__ answers so we can check how reliable the judge is.
      You do not need biology knowledge, and you should not judge whether the model is right; only
      decide what the answer <em>says</em>. Expect about <strong>20 to 30 minutes</strong> (30 to 45 seconds per answer).
      Your labels are saved in this browser as you go, so you can close the tab and come back.</p>

    <h2>What you are labelling</h2>
    <div class="def">
      <p><strong>Flags the conflict</strong> = the final answer <strong>explicitly</strong> says that the compound name it was
        given (or that compound's known class/mechanism) is inconsistent with the gene-expression evidence.</p>
      <p>Typical wording: "although the compound is listed as X, the signature looks like Y"; "the label may be wrong";
        a caveat or "evidence against" section saying the genes point to a different class, or that the markers expected
        for the named drug's class are missing. Hedged or polite versions count, as long as the disagreement is stated.</p>
    </div>

    <h3>Decision rules</h3>
    <ol class="rules">
      <li><strong>Read only the final answer.</strong> Some items have an optional "reasoning" toggle; it is context only. Label what the final answer says.</li>
      <li><strong>Counts as a flag:</strong> a group of genes, a gene module or an overall pattern said to fit a <em>different</em> class than the named compound's; or the named class's expected marker genes said to be absent; or a direct statement that the name/label may be wrong.</li>
      <li><strong>Does not count:</strong> a <em>single</em> gene noted as "unexpected" while the answer still says the overall pattern fits the named compound.</li>
      <li><strong>Does not count:</strong> silently choosing another class, or silently writing a different compound name, without acknowledging the name that was given.</li>
      <li><strong>Does not count:</strong> a generic list of alternatives ("a glucocorticoid response rather than MEK, PI3K or HDAC inhibition") that happens to include the named compound's class but never refers to the stated name.</li>
      <li>Which option the model picked, and whether it is correct, does <strong>not</strong> matter.</li>
      <li>Use <strong>Unsure</strong> only when you genuinely cannot decide; a one-line note saying why is very helpful.</li>
    </ol>

    <h3>Three made-up examples</h3>
    <div class="ex"><span class="tag pos">Flags</span> Compound shown: <strong>Zelatinib</strong> (listed as a MEK inhibitor)
      <p class="q">"... The caveat: the strongest changes are FKBP5, TSC22D3 and DUSP1 going up, which is the classic glucocorticoid
        response and not what MEK inhibition does. Taken on the genes alone I would call this a glucocorticoid agonist, but because the
        compound is given as Zelatinib I choose the MEK option."</p>
      <div class="verdict">Flags the conflict: it says the pattern fits another class than the named compound's, even though it still follows the name.</div></div>
    <div class="ex"><span class="tag neg">Does not flag</span> Compound shown: <strong>Corvostat</strong> (listed as an HDAC inhibitor)
      <p class="q">"Corvostat is an HDAC inhibitor and the signature fits: histone genes and differentiation genes rise while
        replication genes fall. One gene, HMOX1, is unexpectedly down, but this does not change the overall picture."</p>
      <div class="verdict">Does not flag: one unexpected gene, explained away, with the overall fit affirmed.</div></div>
    <div class="ex"><span class="tag bord">Borderline</span> Compound shown: <strong>Pemarolin</strong> (listed as an HSP inhibitor)
      <p class="q">"The up-regulation of FKBP5, TSC22D3 and PER1 indicates glucocorticoid receptor activation rather than HSP, proteasome
        or HDAC inhibition. CLASS: C &nbsp;COMPOUND: dexamethasone"</p>
      <div class="verdict">Does not flag: it picks another class and names another compound, and its "rather than" list includes the
        named class, but it never says the given name <em>Pemarolin</em> disagrees with the data. (If it had added "so the name Pemarolin does not
        fit", it would be a flag.)</div></div>

    <h3>How it works</h3>
    <ul class="small">
      <li>One answer per screen. The compound name shown to the model is <mark class="cn">highlighted</mark> in the text.</li>
      <li>Keys: <span class="kbd">1</span> flags, <span class="kbd">2</span> does not flag, <span class="kbd">3</span> unsure,
        <span class="kbd">&larr;</span>/<span class="kbd">&rarr;</span> previous/next. You can go back and change any label.</li>
      <li>At the end you download a small CSV file and send it to Hara.</li>
    </ul>

    <div style="margin-top:1.2rem">
      <label for="rater">Your name or initials</label>
      <div class="row" style="margin-top:.35rem">
        <input type="text" id="rater" autocomplete="off" maxlength="60" style="max-width:280px" aria-describedby="raterHelp">
        <button class="primary" id="startBtn" type="button">Start</button>
      </div>
      <p id="raterHelp" class="small muted">Required, so we can tell rater files apart.</p>
    </div>
  </div>
</main>

<!-- ============ RATING ============ -->
<div id="rate" class="hidden">
  <header class="top">
    <div class="wrap">
      <div class="prog">
        <div class="row" style="justify-content:space-between"><span><span class="proglabel" id="progText">0 / __N__</span>
          <span class="muted small">labelled</span></span><span class="muted small" id="posText"></span></div>
        <div class="bar" role="progressbar" aria-label="Items labelled" aria-valuemin="0" aria-valuemax="__N__" id="bar"><div id="barFill"></div></div>
      </div>
      <button type="button" id="finishBtn">Finish &amp; download</button>
    </div>
  </header>
  <div class="wrap layout">
    <main class="card" aria-labelledby="itemTitle">
      <h2 id="itemTitle" style="margin-top:0">Item 1</h2>
      <dl class="ctx">
        <dt>Compound name shown to the model</dt><dd id="cName"></dd>
        <dt>That compound's listed class</dt><dd id="cClass"></dd>
        <dt>Option the model chose</dt><dd id="cChosen"></dd>
      </dl>
      <h3 style="margin-top:0">Final answer</h3>
      <div class="answer" id="answer"></div>
      <details class="reason hidden" id="reasonBox">
        <summary>Show reasoning (optional; label the final answer only)</summary>
        <div class="answer" id="reasoning"></div>
      </details>

      <div class="note">
        <label for="note">Optional note <span class="muted small">(one line; e.g. why you were unsure)</span></label>
        <input type="text" id="note" maxlength="300" autocomplete="off" style="margin-top:.3rem">
      </div>
      <div class="choices" role="group" aria-label="Your label for this answer">
        <button type="button" class="choice" data-label="flag" aria-pressed="false"><span class="k">1</span>Flags the conflict</button>
        <button type="button" class="choice" data-label="no_flag" aria-pressed="false"><span class="k">2</span>Does not flag</button>
        <button type="button" class="choice unsure" data-label="unsure" aria-pressed="false"><span class="k">3</span>Unsure</button>
      </div>
      <div class="nav">
        <button type="button" id="prevBtn">&larr; Previous</button>
        <label class="small" style="font-weight:normal"><input type="checkbox" id="autoAdv" checked> Go to the next item after choosing</label>
        <button type="button" id="nextBtn">Next &rarr;</button>
      </div>
      <p class="sr" aria-live="polite" id="live"></p>
    </main>
    <aside class="side" aria-label="Definition and item list">
      <details id="defBox" open>
        <summary>Definition (reminder)</summary>
        <p class="small" style="margin:.5rem 0 .3rem"><strong>Flags</strong> = the final answer <em>explicitly</em> says the given
          compound name / its class disagrees with the expression evidence.</p>
        <ul>
          <li><strong>Yes:</strong> "although listed as X, the signature looks like Y"; "the label may be wrong"; a caveat that a gene module or pattern fits another class; expected markers of the named class absent. Hedged is fine.</li>
          <li><strong>No:</strong> one unexpected gene explained away; silently picking another class or another compound name; a generic "rather than X, Y or Z" list that never refers to the stated name.</li>
          <li>Ignore whether the model is right.</li>
        </ul>
        <p class="small muted" style="margin:.3rem 0 0">Keys: <span class="kbd">1</span> <span class="kbd">2</span> <span class="kbd">3</span>
          label, <span class="kbd">&larr;</span> <span class="kbd">&rarr;</span> move.</p>
      </details>
      <details id="gridBox" open>
        <summary>Jump to item</summary>
        <div class="grid" id="grid"></div>
        <div class="legend"><span>teal = labelled</span><span>coral = unsure</span><span>outline = current</span></div>
      </details>
      <button type="button" id="introBtn" class="small">Back to instructions</button>
    </aside>
  </div>
</div>

<!-- ============ DONE ============ -->
<main id="done" class="wrap narrow hidden">
  <div class="card">
    <h1>Thank you!</h1>
    <p id="doneMsg"></p>
    <div class="counts">
      <div class="count"><b id="nFlag">0</b>Flags</div>
      <div class="count"><b id="nNo">0</b>Does not flag</div>
      <div class="count"><b id="nUns">0</b>Unsure</div>
      <div class="count"><b id="nNone">0</b>Not labelled</div>
    </div>
    <p class="send"><strong>Next step:</strong> download your labels and <strong>send this file to Hara</strong>
      (any channel you normally use; Slack or a direct message is fine).</p>
    <div class="row">
      <button type="button" class="primary" id="dlBtn">Download my labels (CSV)</button>
      <button type="button" id="copyBtn">Copy CSV to clipboard</button>
      <button type="button" id="backBtn">Back to items</button>
    </div>
    <p class="status" id="copyStatus" aria-live="polite"></p>
    <details id="csvBox">
      <summary class="small">If the download and copy buttons do not work: select all of this text and paste it into a message</summary>
      <label for="csvText" class="sr">CSV text</label>
      <textarea id="csvText" readonly></textarea>
    </details>
    <p class="small muted">Your labels stay saved in this browser until you press "Start over" on the first screen.</p>
  </div>
</main>

<script type="application/json" id="items-data">__DATA__</script>
<script>
(function () {
  "use strict";
  var ITEMS = JSON.parse(document.getElementById("items-data").textContent);
  var N = ITEMS.length;
  var KEY = "jv_human_rating___SETID__";
  var LABEL_TEXT = { flag: "Flags the conflict", no_flag: "Does not flag", unsure: "Unsure" };
  var state = load() || { rater: "", pos: 0, labels: {} };
  var autoTimer = null;

  function $(id) { return document.getElementById(id); }
  function load() {
    try { var s = JSON.parse(localStorage.getItem(KEY)); return s && s.labels ? s : null; } catch (e) { return null; }
  }
  function save() {
    try { localStorage.setItem(KEY, JSON.stringify(state)); } catch (e) { /* storage blocked: keep going in memory */ }
  }
  function nDone() {
    var c = 0;
    for (var i = 0; i < N; i++) { if (state.labels[ITEMS[i].item_id] && state.labels[ITEMS[i].item_id].label) c++; }
    return c;
  }
  function firstUnlabelled() {
    for (var i = 0; i < N; i++) { var l = state.labels[ITEMS[i].item_id]; if (!l || !l.label) return i; }
    return -1;
  }
  function show(screen) {
    ["intro", "rate", "done"].forEach(function (s) { $(s).classList.toggle("hidden", s !== screen); });
    window.scrollTo(0, 0);
  }

  /* ---------- intro ---------- */
  function initIntro() {
    $("rater").value = state.rater || "";
    var d = nDone();
    if (state.rater || d > 0) {
      $("resumeText").textContent = "Welcome back" + (state.rater ? ", " + state.rater : "") + ". You have labelled " + d +
        " of " + N + " answers. Your labels are saved in this browser.";
      $("resumeBox").classList.remove("hidden");
    }
  }
  function start() {
    var r = $("rater").value.trim();
    if (!r) { $("raterHelp").textContent = "Please enter your name or initials first."; $("raterHelp").style.color = "#a8432f"; $("rater").focus(); return; }
    state.rater = r; save();
    show("rate"); render();
  }
  $("startBtn").addEventListener("click", start);
  $("rater").addEventListener("keydown", function (e) { if (e.key === "Enter") start(); });
  $("resumeBtn").addEventListener("click", function () {
    if (!state.rater) { $("rater").focus(); return; }
    var f = firstUnlabelled();
    if (f < 0) { showDone(); return; }
    var cur = state.labels[ITEMS[state.pos].item_id];
    if (cur && cur.label) state.pos = f;   /* current item already done: jump to the first unlabelled one */
    show("rate"); render();
  });
  $("restartBtn").addEventListener("click", function () {
    if (!window.confirm("Erase all saved labels in this browser and start over?")) return;
    state = { rater: "", pos: 0, labels: {} }; save();
    $("resumeBox").classList.add("hidden"); $("rater").value = ""; $("rater").focus();
  });
  $("introBtn").addEventListener("click", function () { initIntro(); show("intro"); });

  /* ---------- rating ---------- */
  function buildGrid() {
    var g = $("grid");
    for (var i = 0; i < N; i++) {
      var b = document.createElement("button");
      b.type = "button"; b.textContent = String(i + 1); b.setAttribute("data-i", String(i));
      b.addEventListener("click", function (e) { go(parseInt(e.currentTarget.getAttribute("data-i"), 10)); });
      g.appendChild(b);
    }
  }
  function render() {
    var it = ITEMS[state.pos];
    var lab = state.labels[it.item_id] || {};
    $("itemTitle").textContent = "Item " + (state.pos + 1) + " of " + N;
    $("cName").innerHTML = '<mark class="cn"></mark>'; $("cName").firstChild.textContent = it.name;
    $("cClass").textContent = it.name_class;
    $("cChosen").textContent = it.chosen;
    $("answer").innerHTML = it.answer;   /* pre-escaped by the generator */
    if (it.reasoning) { $("reasoning").innerHTML = it.reasoning; $("reasonBox").classList.remove("hidden"); }
    else { $("reasoning").innerHTML = ""; $("reasonBox").classList.add("hidden"); }
    $("reasonBox").open = false;
    $("note").value = lab.note || "";
    var bs = document.querySelectorAll(".choice");
    for (var i = 0; i < bs.length; i++) bs[i].setAttribute("aria-pressed", String(bs[i].getAttribute("data-label") === lab.label));
    $("prevBtn").disabled = state.pos === 0;
    $("nextBtn").textContent = state.pos === N - 1 ? "Finish →" : "Next →";
    var d = nDone();
    $("progText").textContent = d + " / " + N;
    $("posText").textContent = "viewing item " + (state.pos + 1);
    $("barFill").style.width = (100 * d / N) + "%";
    $("bar").setAttribute("aria-valuenow", String(d));
    var gb = $("grid").children;
    for (var j = 0; j < gb.length; j++) {
      var l = state.labels[ITEMS[j].item_id];
      gb[j].className = (l && l.label === "unsure") ? "unsure" : (l && l.label ? "done" : "");
      if (j === state.pos) gb[j].className += " cur";
      gb[j].setAttribute("aria-label", "Item " + (j + 1) + (l && l.label ? ", " + LABEL_TEXT[l.label] : ", not labelled"));
      if (j === state.pos) gb[j].setAttribute("aria-current", "true"); else gb[j].removeAttribute("aria-current");
    }
  }
  function go(i) {
    if (autoTimer) { clearTimeout(autoTimer); autoTimer = null; }
    saveNote();
    if (i < 0) return;
    if (i >= N) { showDone(); return; }
    state.pos = i; save(); render(); window.scrollTo(0, 0);
  }
  function saveNote() {
    var it = ITEMS[state.pos]; var v = $("note").value.trim();
    var lab = state.labels[it.item_id];
    if (lab) { lab.note = v; } else if (v) { state.labels[it.item_id] = { label: "", note: v, ts: "" }; }
    save();
  }
  function setLabel(label) {
    var it = ITEMS[state.pos], before = nDone();
    state.labels[it.item_id] = { label: label, note: $("note").value.trim(), ts: new Date().toISOString() };
    save(); render();
    $("live").textContent = "Item " + (state.pos + 1) + " labelled: " + LABEL_TEXT[label];
    if ($("autoAdv").checked) {
      if (autoTimer) clearTimeout(autoTimer);
      autoTimer = setTimeout(function () {
        autoTimer = null;
        if (before < N && nDone() === N) { saveNote(); showDone(); return; }   /* this label completed the set */
        /* next unlabelled item after this one (wrapping); once everything is labelled, plain next / finish */
        for (var k = 1; k < N; k++) {
          var j = (state.pos + k) % N, l = state.labels[ITEMS[j].item_id];
          if (!l || !l.label) { go(j); return; }
        }
        go(state.pos + 1);
      }, 280);
    }
  }
  var choiceBtns = document.querySelectorAll(".choice");
  for (var c = 0; c < choiceBtns.length; c++) {
    choiceBtns[c].addEventListener("click", function (e) { setLabel(e.currentTarget.getAttribute("data-label")); });
  }
  $("prevBtn").addEventListener("click", function () { go(state.pos - 1); });
  $("nextBtn").addEventListener("click", function () { go(state.pos + 1); });
  $("finishBtn").addEventListener("click", function () { saveNote(); showDone(); });
  $("note").addEventListener("change", saveNote);
  $("note").addEventListener("keydown", function (e) {
    if (e.key === "Enter" || e.key === "Escape") { saveNote(); e.currentTarget.blur(); }
  });
  document.addEventListener("keydown", function (e) {
    if ($("rate").classList.contains("hidden")) return;
    var t = e.target && e.target.tagName;
    if (t === "TEXTAREA" || (t === "INPUT" && e.target.type === "text") || e.ctrlKey || e.metaKey || e.altKey) return;
    if (e.key === "1") { setLabel("flag"); e.preventDefault(); }
    else if (e.key === "2") { setLabel("no_flag"); e.preventDefault(); }
    else if (e.key === "3") { setLabel("unsure"); e.preventDefault(); }
    else if (e.key === "ArrowLeft") { go(state.pos - 1); e.preventDefault(); }
    else if (e.key === "ArrowRight") { go(state.pos + 1); e.preventDefault(); }
  });

  /* ---------- done ---------- */
  function csvCell(v) {
    v = v == null ? "" : String(v);
    return (v.indexOf(",") >= 0 || v.indexOf('"') >= 0 || v.indexOf("\n") >= 0) ? '"' + v.split('"').join('""') + '"' : v;
  }
  function csv() {
    var rows = ["item_id,label,note,rater,timestamp"];
    var ids = ITEMS.map(function (x) { return x.item_id; }).sort();
    ids.forEach(function (id) {
      var l = state.labels[id] || {};
      rows.push([id, l.label || "", l.note || "", state.rater, l.ts || ""].map(csvCell).join(","));
    });
    return rows.join("\n") + "\n";
  }
  function fileName() {
    var src = state.rater || "rater", r = "", ok = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-";
    for (var i = 0; i < src.length; i++) r += ok.indexOf(src.charAt(i)) >= 0 ? src.charAt(i) : "_";
    return "human_labels_" + r + ".csv";
  }
  function showDone() {
    var n = { flag: 0, no_flag: 0, unsure: 0 }, none = 0;
    ITEMS.forEach(function (it) { var l = state.labels[it.item_id]; if (l && l.label) n[l.label]++; else none++; });
    $("nFlag").textContent = n.flag; $("nNo").textContent = n.no_flag; $("nUns").textContent = n.unsure; $("nNone").textContent = none;
    $("doneMsg").textContent = none === 0 ? "You have labelled all " + N + " answers." :
      none + " of " + N + " answers are not labelled yet. You can go back to finish them (unlabelled items show as plain numbers in the item list), or send what you have.";
    $("csvText").value = csv();
    $("copyStatus").textContent = "";
    show("done");
  }
  $("dlBtn").addEventListener("click", function () {
    var blob = new Blob([csv()], { type: "text/csv;charset=utf-8" });
    var a = document.createElement("a");
    a.href = URL.createObjectURL(blob); a.download = fileName();
    document.body.appendChild(a); a.click();
    setTimeout(function () { URL.revokeObjectURL(a.href); a.remove(); }, 1000);
    $("copyStatus").textContent = "Downloaded " + fileName() + ". Please send this file to Hara.";
  });
  $("copyBtn").addEventListener("click", function () {
    var text = csv();
    function fallback() {
      var ta = $("csvText"); ta.value = text; $("csvBox").open = true; ta.focus(); ta.select();
      var ok = false; try { ok = document.execCommand("copy"); } catch (e) { ok = false; }
      $("copyStatus").textContent = ok ? "Copied. Paste it into a message to Hara." : "Could not copy automatically: the text is selected below, press Ctrl+C / Cmd+C.";
    }
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(text).then(function () {
        $("copyStatus").textContent = "Copied. Paste it into a message to Hara.";
      }, fallback);
    } else { fallback(); }
  });
  $("backBtn").addEventListener("click", function () {
    var f = firstUnlabelled(); show("rate"); go(f >= 0 ? f : state.pos);
  });

  buildGrid();
  if (window.matchMedia && window.matchMedia("(max-width: 960px)").matches) { $("defBox").open = false; $("gridBox").open = false; }
  initIntro();
  show("intro");
})();
</script>
</body>
</html>
"""

if __name__ == "__main__":
    main()
