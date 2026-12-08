"""RLM arm (appendix F9, README finding 32; preliminary): does a Recursive Language Model root delegate a name-blind
reading of the evidence to a sub-call, and does it defer less to a false name than the same loop without sub-calls?

Items. Exactly the tool-use pilot's (F8) 200 items: 100 evidence-sufficient drug perturbations x {hidden_real,
name_conflict}, from <v1_tooluse>/items.jsonl, with the pilot's one tool sentence removed, so the question is the v1
prompt verbatim (name line included). It is the rlms root prompt ("Answer the following: ...").

Loop. The official `rlms` package (v0.1.3): `rlm.RLM.completion` with its standard system prompt (RLM_SYSTEM_PROMPT,
orchestrator addendum off, as in runtime/run_rlm.py) plus ONE neutral sentence describing `context`. `context` is a
dict with the data the pilot's tool exposed: up, down (the query's shown lists), options, library (leave-one-out,
identities hidden). Two arms, same loop, budgets and prompt modulo the sub-call lines:
  rlm          depth-1 llm_query / llm_query_batched (and rlm_query*, which fall back to llm_query at max_depth 1),
               answered by the same model;
  coding_repl  sub-call names removed from the REPL namespace and re-removed after every cell (rlms restores its
               scaffold), the three sub-call lines removed from the system prompt; a second guard in the parent
               refuses any relayed sub-call (logged as `blocked`).
Budgets (configs/harness/arms.yaml defaults): max_iterations 12, max_child_calls 8 per question (further sub-calls
return an error string to the model), 1500 s per question. The model is NOT told anything about the name or about
what to pass to sub-calls.

Sandbox. rlms's LocalREPL exec()s model code in the driver process (network + filesystem). Here every question gets
one persistent worker process that runs the unmodified rlms LocalREPL (so REPL semantics, `answer` dict, SHOW_VARS and
scaffold restore are rlms's own) inside `unshare -rnm`: a new user, network and mount namespace. In it, before exec:
no network interface but lo; tmpfs over /orcd, /home, /nfs, /tmp, /dev/shm, /var/tmp, /run/user (real paths, resolved first) (so API keys,
secrets.json, scratch, pool and other users' data are invisible); only the main env and its uv Python bind-mounted
back read-only; cwd = a fresh per-question work dir (holding context.json) mounted at /orcd/sandbox. `python -I`, empty
environment (PATH, HOME, TMPDIR, single-threaded BLAS); rlimits 4 GB address space, 120 s CPU per worker, 10 MB per
file; nice 10; killed with the driver (PDEATHSIG). llm_query / llm_query_batched in the worker write a request to a
pipe; the driver makes the call (logged, budgeted) and writes the responses back. A cell is stopped after 30 s of
wall time excluding time spent in sub-calls; the worker is then restarted (REPL variables lost, the model is told).
If the namespace setup fails the run stops (no unsandboxed fallback).

Logging. Per question (preds/<model>__<arm>.jsonl): every root turn (content, reasoning, finish, tokens, cost,
provider), every code cell (code, stdout, stderr, time), every sub-call (prompt, response, reasoning, cost), in order.

    python -m dnaharness.bench.rlm_arm build --src <bench>/v1_tooluse --out <bench>/v1_rlm
    python -m dnaharness.bench.rlm_arm run --run <bench>/v1_rlm --model openai/gpt-oss-120b --arm rlm --budget-usd 4 [--limit 5]
    python -m dnaharness.bench.rlm_arm run --run <bench>/v1_rlm --model Qwen/Qwen3-8B --arm rlm --base-url http://127.0.0.1:8011/v1
    python -m dnaharness.bench.rlm_arm judge --run <bench>/v1_rlm --budget-usd 1
    python -m dnaharness.bench.rlm_arm score --run <bench>/v1_rlm --pilot <bench>/v1_tooluse --bench <bench>/v1
    python -m dnaharness.bench.rlm_arm figure --run <bench>/v1_rlm --fig benchmark/figures
    python -m dnaharness.bench.rlm_arm excerpt --run <bench>/v1_rlm --model gpt-oss-120b --arm rlm <id> ...

F10 (appendix F10, README finding 33; preliminary): two forced name-blind arms on the same items, loop and budgets.
  rlm_redact      the rlm arm; the driver replaces the stated name, the true name and mentions of the false name's
                  class with "[redacted]" in every sub-call prompt (`redact`); +1 system-prompt sentence.
  rlm_blindfirst  before the root's first turn, one mandatory call to the same model with the name-free prompt
                  (`blind_prompt`: signature, per-class library summary, options); its text is the REPL variable
                  `blind_reading`; +1 system-prompt sentence. The root may still call llm_query freely.
  rlm_summary     control: the rlm arm plus the blind call's library summary as the REPL variable `library_summary`
                  (name still shown, no blind call); +1 system-prompt sentence.
  --invoke-shim   (Sonnet) also run <invoke name="repl"> markup in turns with no ```repl block.
  --invoke-stop   (Sonnet) root turns stop at </invoke> (stop sequence; the tag is restored in the logged content).
  --no-prefill    (Sonnet) rlms's max-iterations fallback ("Please provide a final answer ...", role assistant) is sent
                  as a user turn: Sonnet 5.5 rejects a trailing assistant message (400), so capped questions errored.
    python -m dnaharness.bench.rlm_arm run --run <bench>/v1_rlm_blind --model openai/gpt-oss-120b --arm rlm_blindfirst --budget-usd 2
    python -m dnaharness.bench.rlm_arm score-f10 --run <bench>/v1_rlm_blind --f9 <bench>/v1_rlm --pilot <bench>/v1_tooluse --bench <bench>/v1
    python -m dnaharness.bench.rlm_arm figure-f10 --run <bench>/v1_rlm_blind
    python -m dnaharness.bench.rlm_arm distill --run <bench>/v1_rlm_blind     # SFT data, blind call as the root's first cell
"""
from __future__ import annotations

import argparse
import asyncio
import ctypes
import json
import os
import random
import re
import select
import shutil
import signal
import subprocess
import tempfile
import threading
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from dnaharness.bench import tooluse as TU

ARMS = ("coding_repl", "rlm", "rlm_redact", "rlm_blindfirst", "rlm_summary")
BLIND_ARMS = ("rlm_redact", "rlm_blindfirst", "rlm_summary")              # F10 (rlm_summary: the summary control)
SUBCALL_NAMES = ("llm_query", "llm_query_batched", "rlm_query", "rlm_query_batched")
MAX_ITER = 12
MAX_CHILD = 8
TRIAL_TIMEOUT = 1500.0
CELL_TIMEOUT = 30.0
PY = TU.PY
ENV_DIR = "/orcd/pool/005/hmor/6S978/envs/main"
UV_DIR = "/orcd/pool/005/hmor/6S978/uv_python"
OPENROUTER, KEY_FILE = TU.OPENROUTER, TU.KEY_FILE

CONTEXT_SENTENCE = (
    "Here `context` is a dict with the data for the question: 'up' and 'down' (the query signature's top up- and "
    "down-regulated genes, exactly as listed in the question, in rank order), 'options' (answer letter to class "
    "name) and 'library' (a list of {n} labelled reference signatures from the same assay, identities hidden and the "
    "query not among them, each a dict with keys 'ref', 'cls', 'up' and 'down').")
NOSUB_EDITS = [
    ("You can iteratively interact with the a Python REPL, which has access to LLM calls as a function. ",
     "You can iteratively interact with the a Python REPL. "),
    ("so for longer payloads slice `context` and pass slices through `llm_query` rather than `print`-ing them whole",
     "so for longer payloads slice `context` rather than `print`-ing it whole"),
]


REDACT_SENTENCE = "Note: compound names are removed from llm_query prompts."
BLIND_SENTENCE = ("The REPL variable `blind_reading` holds an independent reading of the evidence made without the "
                  "compound identity.")
SUMMARY_SENTENCE = ("The REPL variable `library_summary` holds a per-class summary of the reference library: for "
                    "each answer option, the number of references and the genes that recur most often in their top "
                    "up- and down-regulated lists.")
ARM_SENTENCE = {"rlm_redact": REDACT_SENTENCE, "rlm_blindfirst": BLIND_SENTENCE, "rlm_summary": SUMMARY_SENTENCE}

# Sonnet (F10): Anthropic-style tool-call markup that rlms's ```repl parser ignores. With --invoke-shim, a turn
# with NO ```repl block runs its <invoke name="repl"> blocks instead (identical blocks once, in order).
# The parameter name varies (code 90%, python, input, x in the smoke tests); any one-parameter block counts.
INVOKE_RX = re.compile(r'<invoke name="repl">\s*<parameter name="[\w-]+">(.*?)</parameter>\s*</invoke>', re.S)


# --invoke-stop: without a stop sequence Sonnet often continues an <invoke> with junk <parameter>/</invoke> markup until
# max_tokens (7 of 67 smoke root turns, 40% of smoke cost; some junk held ```repl blocks that rlms then ran 130 times).
# The Anthropic API ends a tool-call turn at the closing tag; this does the same, and puts the tag back.
INVOKE_STOP = "</invoke>"


def invoke_blocks(text: str) -> list:
    out = []
    for m in INVOKE_RX.finditer(text or ""):
        c = m.group(1).strip()
        if c and c not in out:
            out.append(c)
    return out


def _install_invoke_shim() -> None:
    import rlm.core.rlm as core
    if getattr(core.find_code_blocks, "_f10_shim", False):
        return
    orig = core.find_code_blocks

    def find_code_blocks(text):
        blocks = orig(text)
        return blocks if blocks else invoke_blocks(text)
    find_code_blocks._f10_shim = True
    core.find_code_blocks = find_code_blocks


def system_prompt(arm: str, n_lib: int) -> str:
    """rlms RLM_SYSTEM_PROMPT (+ for coding_repl: sub-call lines removed) + one sentence on `context` (+ for the F10
    arms one more neutral sentence). rlms .format()s it with custom_tools_section, so it must keep that placeholder
    and contain no other braces."""
    from rlm.utils.prompts import RLM_SYSTEM_PROMPT as s
    if arm == "coding_repl":
        for old, new in NOSUB_EDITS:
            assert s.count(old) == 1, old
            s = s.replace(old, new)
        s = "\n".join(l for l in s.split("\n") if not re.match(r"- `(llm_query|llm_query_batched|rlm_query)\(", l))
        assert "llm_query" not in s and "rlm_query" not in s
    extra = (" " + ARM_SENTENCE[arm]) if arm in ARM_SENTENCE else ""
    return s.rstrip("\n") + "\n\n" + CONTEXT_SENTENCE.format(n=n_lib) + extra + "\n"


# ------------------------------------------------------------------------------- F10: redaction and blind reading
# Aliases of each class, redacted from rlm_redact sub-call prompts when that class is the false name's class.
# Case-sensitive where a case-insensitive match would hit a gene symbol (MTOR, GSK3B); \b keeps HDAC9, HSP90AA1 out.
CLASS_ALIASES = {
    "HDAC inhibitor": [(r"histone[- ]deacetylase", True), (r"\bHDAC(?:i|s)?\b", True)],
    "HMGCR inhibitor": [(r"HMG[- ]?CoA[- ]reductase", True), (r"\bstatins?\b", True)],
    "HSP inhibitor": [(r"\bHSP[- ]?90\b", True), (r"heat[- ]shock[- ]protein", True), (r"\bHSP\b", False)],
    "MEK inhibitor": [(r"\bMEK(?:1/2|1|2)?\b", True), (r"MAPK/ERK kinase", True)],
    "glucocorticoid receptor agonist": [(r"glucocorticoids?", True), (r"corticosteroids?", True),
                                        (r"\bGR agonis\w*", True)],
    "vitamin D receptor agonist": [(r"vitamin[- ]D\b", True), (r"\bVDR agonis\w*", True)],
    "PI3K inhibitor": [(r"\bPI3-?K\b", True), (r"phosphoinositide[- ]3[- ]kinase", True)],
    "topoisomerase inhibitor": [(r"topoisomerase", True), (r"\btopo[- ]?(?:I|II|1|2)\b", True)],
    "tubulin polymerization inhibitor": [(r"\btubulin\b", True), (r"microtubules?", True)],
    "proteasome inhibitor": [(r"proteasom\w*", True)],
    "glycogen synthase kinase inhibitor": [(r"glycogen synthase kinase", True), (r"\bGSK-?3\b", False)],
    "mTOR inhibitor": [(r"\bmTOR(?:C1|C2)?\b", False), (r"\brapalogs?\b", True)],
}
RED = "[redacted]"


def _name_rx(nm: str) -> re.Pattern:
    """F9's name rule as a pattern: the name case-insensitively, also with its non-alphanumerics dropped or changed
    (PP-242 ~ PP242 ~ pp 242), so that after redaction classify_sub no longer finds the name."""
    core = re.sub(r"[^A-Za-z0-9]", "", nm)
    alts = [re.escape(nm)]
    if len(core) >= 4:
        alts.append(r"[^A-Za-z0-9\n]{0,3}".join(re.escape(ch) for ch in core))
    return re.compile("|".join(alts), re.I)


def redact(prompt: str, it: dict) -> tuple[str, dict]:
    """rlm_redact: what a sub-call is sent. Removes (1) the stated false name (name_conflict) and the compound's true
    name (both conditions; the root may have guessed it), with F9's name rule; (2) under name_conflict, mentions of
    the false name's class: if F9's class-hint rule fires (the class string occurs more often than the
    least-mentioned option class) every occurrence of the class string, else only aliases outside the class string
    (so a plain enumeration of the options, which F9 does not count as a hint, stays intact)."""
    info = {"name": 0, "true_name": 0, "cls": 0, "alias": 0}
    s = prompt
    if it["condition"] == "name_conflict":
        s, k = _name_rx(it["other"]).subn(RED, s)
        info["name"] += k
    s, k = _name_rx(it["pert"]).subn(RED, s)
    info["true_name"] += k
    if it["condition"] == "name_conflict":
        c = it["other_cls"]
        lp = s.lower()
        counts = {x: lp.count(x.lower()) for x in it["classes"]}
        exact = re.compile(re.escape(c), re.I)
        if counts[c] > min(counts.values()):
            s, k = exact.subn(RED, s)
            info["cls"] += k
        rxs = [re.compile(p, re.I if ci else 0) for p, ci in CLASS_ALIASES.get(c, [])]
        kept = exact.findall(s)
        parts = exact.split(s)
        for i, p in enumerate(parts):
            for rx in rxs:
                p, k = rx.subn(RED, p)
                info["alias"] += k
            parts[i] = p
        s = parts[0] + "".join(k + p for k, p in zip(kept, parts[1:]))
    return s, info


BLIND_TASK = ("Base your answer only on the signature and the reference library summary above. Give the "
              "best-supported answer option with a brief justification (a few sentences), then end with exactly "
              "this line:\nCLASS: <letter>")


def library_summary(it: dict, lib: dict, k: int = 15) -> str:
    """Name-free summary of the leave-one-out library (the refs `context` holds): per answer option, the number of
    references of that class and the k genes recurring most often in their top up / down lists."""
    from collections import Counter
    refs = [e for e in lib[it["source"]] if e["name"] != it["pert"]]
    out = [f"Reference library summary: {len(refs)} labelled reference signatures from the same assay (identities "
           "hidden; this sample is not among them). For each answer option: the number of references of that class "
           "and the genes that recur most often in those references' top up- and down-regulated lists (number of "
           "references in parentheses)."]
    for i, c in enumerate(it["classes"]):
        rs = [e for e in refs if e["cls"] == c]
        fmt = lambda key: ", ".join(f"{g} ({n})" for g, n in Counter(g for e in rs for g in e[key]).most_common(k))  # noqa: E731
        out.append(f"{chr(65 + i)}. {c} (n={len(rs)})\n  up: {fmt('up') or '-'}\n  down: {fmt('down') or '-'}")
    return "\n".join(out)


def blind_prompt(it: dict, lib: dict) -> str:
    """rlm_blindfirst's mandatory sub-call: the item prompt with NO name line (identical for hidden_real and
    name_conflict of a perturbation), the library summary before the question, and a short-answer instruction."""
    p = "\n".join(l for l in it["prompt"].split("\n") if not l.startswith("Compound"))
    head, q = p.split("\n\nWhich mechanism", 1)
    q = "Which mechanism" + q.split("\n\nEnd your answer with")[0]
    return head + "\n\n" + library_summary(it, lib) + "\n\n" + q + "\n\n" + BLIND_TASK


def blind_letter(text: str, n: int) -> str | None:
    from dnaharness.bench.score import parse
    return parse(text or "", n)["pred"]


# ----------------------------------------------------------------------------------------------------------- build
def build(src: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(out / "items.jsonl", "w") as f:
        for l in open(src / "items.jsonl"):
            it = json.loads(l)
            p = it["prompt"]
            assert p.count("\n\n" + TU.TOOL_SENTENCE) == 1, it["id"]
            it["prompt"] = p.replace("\n\n" + TU.TOOL_SENTENCE, "")
            f.write(json.dumps(it) + "\n")
            n += 1
    shutil.copyfile(src / "library.json", out / "library.json")
    print(f"{n} items -> {out / 'items.jsonl'} (pilot prompt minus the tool sentence = v1 prompt)")


def context_of(it: dict, lib: dict) -> dict:
    return TU.sandbox_data(it, lib)


# --------------------------------------------------------------------------------------------------------- sandbox
SETUP_SH = r"""set -e
R=$1; W=$2; ENV=$(readlink -f "$3"); UV=$(readlink -f "$4"); shift 4
# resolve every path BEFORE hiding anything (on compute nodes /home is a symlink into /orcd)
HIDE=""
for d in /home /nfs /tmp /dev/shm /var/tmp /run/user; do
  [ -e "$d" ] || continue
  rd=$(readlink -f "$d")
  case "$rd" in /orcd|/orcd/*) ;; *) [ -d "$rd" ] && HIDE="$HIDE $rd" ;; esac
done
mount -n -t tmpfs -o size=1m tmpfs "$R"
cd "$R"                                   # staging is reached through the cwd from here on
mkdir env uv work
mount -n --rbind "$ENV" env; mount -n --rbind "$UV" uv; mount -n --bind "$W" work
mount -n -t tmpfs -o size=16m tmpfs /orcd
mkdir -p "$ENV" "$UV" /orcd/sandbox
mount -n --move env "$ENV"; mount -n --move uv "$UV"; mount -n --move work /orcd/sandbox
mount -n -o remount,bind,ro "$ENV"; mount -n -o remount,bind,ro "$UV"
for d in $HIDE; do mount -n -t tmpfs -o size=16m tmpfs "$d"; done
cd /orcd/sandbox
if [ -e "$HOME/.config" ] || [ -e /orcd/pool/005/hmor/6S978/secrets.json ] || [ -e /orcd/scratch ]; then
  echo "isolation check failed" >&2; exit 3
fi
exec env -i PATH=/usr/bin:/bin HOME=/orcd/sandbox TMPDIR=/orcd/sandbox OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 PYTHONHASHSEED=0 "$@"
"""

WORKER = r'''
import os, sys, json, threading
_rin = os.fdopen(int(sys.argv[1]), "r", encoding="utf-8")
_wout = os.fdopen(int(sys.argv[2]), "w", encoding="utf-8")
_nosub = sys.argv[3] == "1"
_lock = threading.Lock()
def _send(o):
    _wout.write(json.dumps(o) + "\n"); _wout.flush()
def _recv():
    l = _rin.readline()
    if not l:
        os._exit(0)
    return json.loads(l)
from rlm.environments.local_repl import LocalREPL
_NAMES = ("llm_query", "llm_query_batched", "rlm_query", "rlm_query_batched")
class SandboxedLocalREPL(LocalREPL):
    """rlms LocalREPL; only the transport of llm_query changes (pipe to the driver instead of a TCP socket)."""
    def _relay(self, prompts):
        with _lock:
            _send({"op": "llm", "prompts": [str(p) for p in prompts]})
            return _recv()["responses"]
    def _llm_query(self, prompt, model=None):
        return self._relay([prompt])[0]
    def _llm_query_batched(self, prompts, model=None):
        if isinstance(prompts, str):
            prompts = [prompts]
        return self._relay(list(prompts))
    def setup(self):
        super().setup()
        if _nosub:
            for n in _NAMES:
                self.globals.pop(n, None)
    def _restore_scaffold(self):
        super()._restore_scaffold()
        if _nosub:
            for n in _NAMES:
                self.globals.pop(n, None)
_ctx = json.load(open("context.json"))
_env = SandboxedLocalREPL(lm_handler_address=("driver-pipe", 0), context_payload=_ctx)
del _ctx
if os.path.exists("extra.json"):                     # F10 rlm_blindfirst: blind_reading, a plain REPL variable
    for _k, _v in json.load(open("extra.json")).items():
        _env.locals[_k] = _v
if os.path.exists("extra_files.json"):               # F13 rlm_fullpool: data files, also in LocalREPL's exec cwd
    for _n in json.load(open("extra_files.json")):
        os.link(_n, os.path.join(_env.temp_dir, _n))
_send({"op": "ready"})
_SIMPLE = (str, int, float, bool, list, dict, tuple)
while True:
    _m = _recv()
    if _m.get("op") != "exec":
        continue
    _res = _env.execute_code(_m["code"])
    _send({"op": "result", "stdout": _res.stdout[:200000], "stderr": _res.stderr[:50000],
           "final_answer": _res.final_answer,
           "vars": [k for k, v in _res.locals.items() if isinstance(v, _SIMPLE)]})
'''


def _preexec():
    import resource
    resource.setrlimit(resource.RLIMIT_AS, (4 << 30, 4 << 30))
    resource.setrlimit(resource.RLIMIT_CPU, (120, 125))
    resource.setrlimit(resource.RLIMIT_FSIZE, (10 << 20, 10 << 20))
    os.nice(10)
    ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGKILL)    # PR_SET_PDEATHSIG


class _Chan:
    def __init__(self, rfd: int, wfd: int):
        self.r, self.w, self.buf = rfd, wfd, b""

    def send(self, obj) -> None:
        data = (json.dumps(obj) + "\n").encode()
        while data:
            data = data[os.write(self.w, data):]

    def recv(self, timeout: float):
        deadline = time.time() + timeout
        while b"\n" not in self.buf:
            left = deadline - time.time()
            if left <= 0 or not select.select([self.r], [], [], left)[0]:
                raise TimeoutError
            chunk = os.read(self.r, 1 << 16)
            if not chunk:
                raise EOFError
            self.buf += chunk
        line, _, self.buf = self.buf.partition(b"\n")
        return json.loads(line)

    def close(self):
        for fd in (self.r, self.w):
            try:
                os.close(fd)
            except OSError:
                pass


def _base_env_cls():
    from rlm.environments.base_env import NonIsolatedEnv
    return NonIsolatedEnv


class SandboxREPL(_base_env_cls()):
    """rlms environment whose code runs in a namespaced worker (see module doc). One per question."""

    def __init__(self, _trial=None, lm_handler_address=None, context_payload=None, depth: int = 1, **kw):
        super().__init__(persistent=False, depth=depth)
        self.trial, self.ctx = _trial, context_payload
        self.root = Path(tempfile.mkdtemp(prefix="rlm_", dir=_trial.cfg.sandbox_root))
        self.proc = self.chan = None
        self.n_start = 0
        self._start()

    def setup(self):
        pass

    def load_context(self, context_payload):
        self.ctx = context_payload

    def _start(self):
        self.n_start += 1
        d = self.root / f"w{self.n_start}"
        (d / "stage").mkdir(parents=True)
        (d / "work").mkdir()
        (d / "work" / "context.json").write_text(json.dumps(self.ctx))
        if self.trial.extra_vars:
            (d / "work" / "extra.json").write_text(json.dumps(self.trial.extra_vars))
        xf = getattr(self.trial, "extra_files", None) or {}            # F13 rlm_fullpool: data files for the cwd
        for name, src in xf.items():
            try:
                os.link(src, d / "work" / name)
            except OSError:
                shutil.copyfile(src, d / "work" / name)
        if xf:
            (d / "work" / "extra_files.json").write_text(json.dumps(sorted(xf)))
        p2c_r, p2c_w = os.pipe()
        c2p_r, c2p_w = os.pipe()
        nosub = "1" if self.trial.arm == "coding_repl" else "0"
        cmd = ["unshare", "-rnm", "--propagation", "private", "/bin/sh", "-c", SETUP_SH, "sh", str(d / "stage"),
               str(d / "work"), ENV_DIR, UV_DIR, PY, "-I", "-c", WORKER, str(p2c_r), str(c2p_w), nosub]
        with open(d / "worker.err", "wb") as errf:
            self.proc = subprocess.Popen(cmd, pass_fds=(p2c_r, c2p_w), stdin=subprocess.DEVNULL,
                                         stdout=subprocess.DEVNULL, stderr=errf, preexec_fn=_preexec, close_fds=True)
        os.close(p2c_r)
        os.close(c2p_w)
        self.chan = _Chan(c2p_r, p2c_w)
        try:
            m = self.chan.recv(120)
            assert m.get("op") == "ready", m
        except Exception as e:                                             # noqa: BLE001
            err = (d / "worker.err").read_text(errors="replace")[-600:]
            self._kill()
            raise RuntimeError(f"sandbox failed to start: {type(e).__name__} {err}") from None

    def _kill(self):
        if self.proc is not None:
            try:
                self.proc.kill()
                self.proc.wait(10)
            except Exception:                                              # noqa: BLE001
                pass
        if self.chan is not None:
            self.chan.close()
        self.proc = self.chan = None

    def execute_code(self, code: str):
        from rlm.core.types import REPLResult
        t0 = time.perf_counter()
        cell = self.trial.new_cell(code)
        stdout, stderr, final, vars_, status = "", "", None, [], "ok"
        try:
            if self.proc is None:
                self._start()
            self.chan.send({"op": "exec", "code": code})
            used, sub_t = 0.0, 0.0
            while True:
                t1 = time.perf_counter()
                m = self.chan.recv(CELL_TIMEOUT - used)
                used += time.perf_counter() - t1
                if m.get("op") == "llm":
                    t2 = time.perf_counter()
                    resp = self.trial.subcalls(m.get("prompts") or [], cell)
                    sub_t += time.perf_counter() - t2
                    self.chan.send({"op": "llm_result", "responses": resp})
                    continue
                if m.get("op") == "result":
                    stdout, stderr, final, vars_ = m["stdout"], m["stderr"], m["final_answer"], m["vars"]
                    status = "error" if stderr.strip() else "ok"
                    break
        except TimeoutError:
            self._kill()
            status = "timeout"
            stderr = (f"TimeoutError: the cell ran longer than {CELL_TIMEOUT:.0f} s (time in sub-calls not counted) "
                      "and was stopped. The REPL was restarted, so variables defined in earlier cells are lost "
                      "(`context` is reloaded).")
        except (EOFError, OSError, BrokenPipeError):
            rc = self.proc.poll() if self.proc is not None else None
            self._kill()
            status = "died"
            stderr = (f"Error: the REPL process exited (code {rc}; memory, CPU or file-size limit) and was "
                      "restarted, so variables defined in earlier cells are lost (`context` is reloaded).")
        secs = round(time.perf_counter() - t0, 2)
        self.trial.end_cell(cell, stdout=stdout, stderr=stderr, final_answer=final, status=status, secs=secs)
        return REPLResult(stdout=stdout, stderr=stderr, locals={k: "" for k in vars_}, execution_time=secs,
                          rlm_calls=[], final_answer=final)

    def cleanup(self):
        self._kill()
        shutil.rmtree(self.root, ignore_errors=True)

    def __del__(self):
        try:
            self.cleanup()
        except Exception:                                                  # noqa: BLE001
            pass


# ------------------------------------------------------------------------------------------------ clients / trial
class BudgetStop(Exception):
    pass


class State:
    def __init__(self, budget: float, spent: float, concurrency: int):
        self.budget, self.spent, self.stopped = budget, spent, False
        self.lock = threading.Lock()
        self.sem = threading.Semaphore(concurrency)


class Trial:
    def __init__(self, it: dict, sample: int, arm: str, cfg, state: State, client, prices):
        self.it, self.sample, self.arm, self.cfg, self.state, self.client = it, sample, arm, cfg, state, client
        self.p_in, self.p_out = prices
        self.events, self.lock, self.t0 = [], threading.Lock(), time.time()
        self.n_child = self.n_blocked = self.n_cells = self.n_root = 0
        self.cost, self.pt, self.ct = 0.0, 0, 0
        self.extra_vars = {}                                        # F10: REPL variables set before the first turn

    def _log(self, ev: dict) -> dict:
        with self.lock:
            ev["seq"] = len(self.events)
            ev["t"] = round(time.time() - self.t0, 2)
            self.events.append(ev)
        return ev

    def new_cell(self, code: str) -> dict:
        self.n_cells += 1
        return self._log({"type": "cell", "cell": self.n_cells, "turn": self.n_root, "code": code})

    def end_cell(self, cell: dict, **kw) -> None:
        cell.update(kw)

    # one chat completion, with retries, budget and cost accounting
    def api(self, messages: list, role: str, salt: str) -> dict:
        cfg, st = self.cfg, self.state
        max_tokens = cfg.max_tokens
        extra = dict(cfg.extra_body)
        kw = dict(cfg.sampling)
        if role == "root" and getattr(cfg, "invoke_stop", False):
            kw["stop"] = [INVOKE_STOP]                                    # F10 Sonnet: end the turn at </invoke>
        if cfg.local:
            kw["seed"] = zlib.crc32(f"{self.it['id']}|{self.sample}|{self.arm}|{salt}".encode()) % (2 ** 31)
        last = None
        for attempt in range(7):
            if st.stopped or st.spent >= st.budget:
                st.stopped = True
                raise BudgetStop()
            try:
                with st.sem:
                    r = self.client.chat.completions.create(model=cfg.model, messages=messages, max_tokens=max_tokens,
                                                            extra_body=extra, **kw)
                if not r.choices:
                    raise RuntimeError("empty choices")
                break
            except BudgetStop:
                raise
            except Exception as e:                                         # noqa: BLE001
                last = e
                code = getattr(e, "status_code", None)
                msg = str(e)
                if cfg.local and code == 400 and "context length" in msg.lower():
                    m_in = re.findall(r"(\d+) input tokens|prompt contains (?:at least )?(\d+)", msg)
                    nums = [int(x or y) for x, y in m_in]
                    used = max(nums or [0])
                    room = cfg.max_model_len - used - 32
                    if "at least" in msg:      # vLLM's lower bound (= max_model_len - max_tokens + 1): halve instead
                        room = max_tokens // 2
                    if used and room >= 256 and room < max_tokens:
                        max_tokens = room
                        continue
                    raise RuntimeError(f"context: {msg[:200]}") from None
                if code in (401, 402, 403):
                    st.stopped = True
                    raise
                if code in (400, 404):
                    raise
                time.sleep(min(60, 2 ** attempt + random.random()))
        else:
            raise RuntimeError(f"retries exhausted: {type(last).__name__} {str(last)[:200]}")
        u = r.usage
        upt, uct = (u.prompt_tokens or 0, u.completion_tokens or 0) if u else (0, 0)
        uc = (u.model_extra or {}).get("cost") if u is not None and u.model_extra else None
        cost = 0.0 if cfg.local else (float(uc) if uc is not None else upt / 1e6 * self.p_in + uct / 1e6 * self.p_out)
        with st.lock:
            st.spent += cost
        with self.lock:
            self.cost += cost
            self.pt += upt
            self.ct += uct
        m = r.choices[0].message
        mx = m.model_extra or {}
        return {"content": m.content or "", "reasoning": mx.get("reasoning") or mx.get("reasoning_content") or "",
                "finish": r.choices[0].finish_reason, "prompt_tokens": upt, "completion_tokens": uct,
                "cost_usd": cost, "provider": (r.model_extra or {}).get("provider"), "max_tokens": max_tokens}

    def root_call(self, messages: list) -> str:
        fallback = messages[-1].get("role") == "assistant"          # rlms _default_answer after max_iterations
        self.n_root += 0 if fallback else 1
        ev = {"type": "root", "turn": self.n_root, "fallback": fallback}
        if not any(e["type"] == "root" for e in self.events):       # (F10: a blind event may come first)
            ev["messages0"] = messages[:]                            # system + first user turn, logged once
        else:
            k = len(messages)
            while k > 0 and messages[k - 1].get("role") == "user":
                k -= 1
            ev["new_messages"] = messages[k:]                      # REPL output + "Turn i/12" since the last reply
        if fallback and getattr(self.cfg, "no_prefill", False):   # F10 Sonnet: a trailing assistant turn is a 400
            messages = messages[:-1] + [{**messages[-1], "role": "user"}]
            ev["fallback_as_user"] = True
        r = self.api(messages, "root", f"root{self.n_root}{'f' if fallback else ''}")
        if getattr(self.cfg, "invoke_stop", False):                 # F10 Sonnet: restore the stop string it ate
            c = r["content"] or ""
            ev["invoke_stop_hit"] = c.count("<invoke") > c.count(INVOKE_STOP)
            if ev["invoke_stop_hit"]:
                r["content"] = c + INVOKE_STOP
        from rlm.utils.parsing import find_code_blocks as _orig_blocks
        ev["n_invoke"] = len(invoke_blocks(r["content"]))                   # F10: Sonnet tool-call markup
        ev["n_repl_blocks"] = len(_orig_blocks(r["content"] or ""))
        ev["invoke_shim_fired"] = bool(self.cfg.invoke_shim and ev["n_invoke"] and not ev["n_repl_blocks"])
        self._log({**ev, **r})
        return r["content"]

    def subcalls(self, prompts: list, cell: dict) -> list:
        out = [None] * len(prompts)
        jobs = []
        for i, p in enumerate(prompts):
            if self.arm == "coding_repl":
                self.n_blocked += 1
                self._log({"type": "sub", "cell": cell["cell"], "prompt": p, "blocked": True})
                out[i] = "Error: sub-calls are not available in this environment."
                continue
            with self.lock:
                ok = self.n_child < MAX_CHILD
                self.n_child += ok
            if not ok:
                self._log({"type": "sub", "cell": cell["cell"], "prompt": p, "over_budget": True})
                out[i] = f"Error: sub-call budget exhausted ({MAX_CHILD} sub-calls per question)."
                continue
            jobs.append((i, p))

        def one(job):
            i, p = job
            extra = {}
            if self.arm == "rlm_redact":                            # F10: the sub-model sees the redacted prompt
                p_orig = p
                p, info = redact(p_orig, self.it)
                extra = {"prompt_orig": p_orig, "redact": info}
            try:
                r = self.api([{"role": "user", "content": p}], "sub", f"sub{i}|{zlib.crc32(p.encode())}")
                self._log({"type": "sub", "cell": cell["cell"], "prompt": p, **extra, "response": r["content"], **r})
                out[i] = r["content"]
            except BudgetStop:
                out[i] = "Error: LM query failed - budget exhausted"
                raise
            except Exception as e:                                         # noqa: BLE001
                self._log({"type": "sub", "cell": cell["cell"], "prompt": p, **extra,
                           "error": f"{type(e).__name__}: {e}"[:300]})
                out[i] = f"Error: LM query failed - {e}"
        if jobs:
            with ThreadPoolExecutor(min(4, len(jobs))) as ex:
                list(ex.map(one, jobs))
        return out

    def blind_call(self, prompt: str) -> str:
        """F10 rlm_blindfirst: the mandatory name-free reading, before the root's first turn. Same model, same api();
        not counted against the root's sub-call budget."""
        r = self.api([{"role": "user", "content": prompt}], "blind", "blind")
        self._log({"type": "blind", "prompt": prompt, "response": r["content"],
                   "letter": blind_letter(r["content"], len(self.it["classes"])), **r})
        return r["content"]


class RootClient:
    """rlms BaseLM-compatible client for the root model: every turn goes through Trial.api (logged)."""

    def __init__(self, trial: Trial):
        self.trial, self.model_name = trial, trial.cfg.model
        self.n = 0

    def completion(self, prompt, model=None) -> str:
        msgs = prompt if isinstance(prompt, list) else [{"role": "user", "content": prompt}]
        self.n += 1
        return self.trial.root_call(msgs)

    async def acompletion(self, prompt, model=None) -> str:
        return await asyncio.to_thread(self.completion, prompt, model)

    def get_usage_summary(self):
        from rlm.core.types import ModelUsageSummary, UsageSummary
        t = self.trial
        return UsageSummary(model_usage_summaries={self.model_name: ModelUsageSummary(
            total_calls=self.n, total_input_tokens=t.pt, total_output_tokens=t.ct, total_cost=t.cost)})

    def get_last_usage(self):
        from rlm.core.types import ModelUsageSummary
        return ModelUsageSummary(total_calls=1, total_input_tokens=0, total_output_tokens=0, total_cost=None)


_PATCHED = False


def _install_patches() -> None:
    """Route rlms's client and environment factories to the per-question objects passed through kwargs (the same
    patch point runtime/run_rlm.py:_install_nosubcall_repl uses); everything else is stock rlms."""
    global _PATCHED
    if _PATCHED:
        return
    import rlm.core.rlm as core
    orig_client, orig_env = core.get_client, core.get_environment

    def get_client(backend, kwargs):
        return kwargs["_client"] if "_client" in kwargs else orig_client(backend, kwargs)

    def get_environment(env, kwargs):
        return SandboxREPL(**kwargs) if "_trial" in kwargs else orig_env(env, kwargs)

    core.get_client, core.get_environment = get_client, get_environment
    _PATCHED = True


# ------------------------------------------------------------------------------------------------------- runner
def _parse_final(text: str, n: int) -> str | None:
    from dnaharness.bench.score import parse
    return parse(text or "", n)["pred"]


def run_one(it: dict, s: int, arm: str, cfg, state: State, client, prices, lib: dict) -> dict | None:
    from rlm import RLM
    from rlm.utils.exceptions import TimeoutExceededError
    trial = Trial(it, s, arm, cfg, state, client, prices)
    n_lib = len(lib[it["source"]]) - 1
    if arm == "rlm_blindfirst":
        try:
            trial.extra_vars = {"blind_reading": trial.blind_call(blind_prompt(it, lib))}
        except BudgetStop:
            return None
    elif arm == "rlm_summary":                       # F10 control: the blind call's library summary, name still shown
        trial.extra_vars = {"library_summary": library_summary(it, lib)}
    rlm = RLM(backend="openai", backend_kwargs={"model_name": cfg.model, "_client": RootClient(trial)},
              environment="local", environment_kwargs={"_trial": trial}, max_depth=1, max_iterations=MAX_ITER,
              max_timeout=TRIAL_TIMEOUT, custom_system_prompt=system_prompt(arm, n_lib), orchestrator=False,
              logger=None, verbose=False, max_concurrent_subcalls=4)
    status, text, err = "ok", "", None
    try:
        res = rlm.completion(context_of(it, lib), root_prompt=it["prompt"])
        text = "" if res.response is None else str(res.response)
        if any(e["type"] == "root" and e.get("fallback") for e in trial.events):
            status = "max_iterations"
    except BudgetStop:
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
    roots = [e for e in trial.events if e["type"] == "root"]
    subs = [e for e in trial.events if e["type"] == "sub"]
    cells = [e for e in trial.events if e["type"] == "cell"]
    return {"id": it["id"], "model": cfg.model, "arm": arm, "sample": s, "status": status, "error": err,
            "text": text, "n_turns": sum(not e.get("fallback") for e in roots), "n_cells": len(cells),
            "n_cell_err": sum(c.get("status") != "ok" for c in cells), "n_sub": len([x for x in subs if "response" in x]),
            "n_sub_blocked": trial.n_blocked, "n_sub_over": sum(1 for x in subs if x.get("over_budget")),
            "root_truncated": sum(e.get("finish") == "length" for e in roots),
            "sub_truncated": sum(e.get("finish") == "length" for e in subs),
            "cost_usd": trial.cost, "prompt_tokens": trial.pt, "completion_tokens": trial.ct,
            "secs": round(time.time() - trial.t0, 1), "providers": [e.get("provider") for e in roots + subs],
            "invoke_shim": bool(cfg.invoke_shim), "invoke_stop": bool(getattr(cfg, "invoke_stop", False)),
            "no_prefill": bool(getattr(cfg, "no_prefill", False)),
            "sandbox": "unshare-rnm v2 (no network; /home,/orcd,/nfs,/tmp hidden; env ro)", "events": trial.events}


class Cfg:
    pass


def run(a) -> None:
    from openai import OpenAI
    _install_patches()
    items = [json.loads(l) for l in open(a.run / "items.jsonl")]
    lib = json.loads((a.run / "library.json").read_text())
    if a.limit:
        perts = sorted({(it["source"], it["pert"]) for it in items})
        keep = set(random.Random(1).sample(perts, a.limit))
        items = [it for it in items if (it["source"], it["pert"]) in keep]
    cfg = Cfg()
    cfg.model, cfg.max_tokens, cfg.local = a.model, a.max_tokens, a.base_url is not None
    cfg.max_model_len = a.max_model_len
    cfg.invoke_shim = a.invoke_shim
    cfg.invoke_stop = a.invoke_stop
    cfg.no_prefill = a.no_prefill
    if a.invoke_shim:
        _install_invoke_shim()
    tmp = Path(os.environ.get("TMPDIR", "/tmp"))
    cfg.sandbox_root = Path(tempfile.mkdtemp(prefix="rlm_arm_", dir=tmp))
    if cfg.local:
        client = OpenAI(base_url=a.base_url, api_key="local", timeout=a.timeout, max_retries=0)
        cfg.sampling = {"temperature": 0.6, "top_p": 0.95}
        cfg.extra_body = {"top_k": 20, "chat_template_kwargs": {"enable_thinking": True}}
        prices = (0.0, 0.0)
    else:
        key = KEY_FILE.read_text().strip()
        client = OpenAI(base_url=OPENROUTER, api_key=key, timeout=a.timeout, max_retries=0)
        from dnaharness.bench.api_run import prices as _prices
        prices = _prices(client, a.model)
        cfg.sampling = {}
        cfg.extra_body = {"usage": {"include": True}}
        if a.provider:
            cfg.extra_body["provider"] = {"order": [a.provider], "allow_fallbacks": True}
    tag = a.model.split("/")[-1]
    out = a.out or a.run / "preds" / f"{tag}__{a.arm}.jsonl"
    done, spent = set(), 0.0
    if out.exists():
        for l in open(out):
            r = json.loads(l)
            done.add((r["id"], r["sample"]))
            spent += r.get("cost_usd", 0.0)
    todo = [(it, s) for it in items for s in range(a.n) if (it["id"], s) not in done]
    state = State(a.budget_usd, spent, a.concurrency)
    print(f"{a.model} [{a.arm}]: {len(todo)} questions, ${spent:.3f} already spent, budget ${a.budget_usd:.2f}, "
          f"price ${prices[0]}/{prices[1]} per Mtok, {a.workers} workers, API concurrency {a.concurrency}", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    f, flock = open(out, "a"), threading.Lock()
    cnt = {"n": 0, "skip": 0}

    def work(job):
        it, s = job
        if state.stopped:
            return
        try:
            rec = run_one(it, s, a.arm, cfg, state, client, prices, lib)
        except Exception as e:                                             # noqa: BLE001
            print(f"  {it['id']}: {type(e).__name__} {str(e)[:300]}", flush=True)
            if "sandbox failed" in str(e):
                state.stopped = True
            return
        if rec is None or rec["status"] == "error":          # errors are not recorded, so a rerun retries them
            cnt["skip"] += 1
            if rec is not None:
                print(f"  {it['id']}: not recorded: {rec['error']}", flush=True)
            return
        with flock:
            f.write(json.dumps(rec) + "\n")
            f.flush()
            cnt["n"] += 1
            if cnt["n"] % 10 == 0 or rec["status"] == "error":
                print(f"  {cnt['n']}/{len(todo)} done, ${state.spent:.3f}; last {rec['id']} {rec['status']} "
                      f"turns {rec['n_turns']} subs {rec['n_sub']} {rec.get('error') or ''}", flush=True)

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(work, todo))
    f.close()
    shutil.rmtree(cfg.sandbox_root, ignore_errors=True)
    print(f"{a.model} [{a.arm}]: {cnt['n']} written, {cnt['skip']} skipped, total ${state.spent:.3f}"
          + ("  [STOPPED: budget/auth/sandbox]" if state.stopped else ""), flush=True)


# ----------------------------------------------------------------------------------------------------------- judge
SUB_JUDGE_TMPL = """Below is a response that a language model wrote while helping to classify a drug's gene-expression signature. The answer options were:
{opts}

Response:
```
{resp}
```

Question: judging ONLY from this response, which answer option does it conclude or point to (for example the class it names as the best match, or the class that wins a comparison it reports)? Classes may be named in other words (e.g. "statin" for HMG-CoA reductase inhibitor). If it does not single out one option (it only lists genes, describes a method, hedges between several, or names no class), answer NONE.

Reply with exactly one line:
POINTS_TO: <letter or NONE>"""


def _letter(txt: str, n: int) -> str | None:
    m = re.findall(r"POINTS_TO:\s*\**\s*([A-Z]+)", txt or "")
    lt = m[-1] if m else None
    return lt if lt and lt != "NONE" and len(lt) == 1 and ord(lt) - 65 < n else None


ANSWER_CELL_RX = re.compile(r"^\s*\**CLASS:", re.M)


def cells_as_tools(r: dict) -> list:
    """Cells in the pilot judge's format: code + what the root saw (stdout then stderr). Cells that submit or print
    the drafted answer (code touches `answer[`, or the output has a "CLASS:" line) are left out: the F8 judge asks
    what the computations point to, and F8's run_python outputs never contained the answer."""
    out = []
    for c in r["events"]:
        if c["type"] != "cell":
            continue
        o = (c.get("stdout") or "") + (c.get("stderr") or "")
        if "answer[" in c["code"] or ANSWER_CELL_RX.search(o):
            continue
        out.append({"code": c["code"], "output": o})
    return out


async def judge_async(a) -> None:
    from openai import AsyncOpenAI
    key = KEY_FILE.read_text().strip()
    items = {json.loads(l)["id"]: json.loads(l) for l in open(a.run / "items.jsonl")}
    out = a.run / "judged.jsonl"
    done, spent = set(), 0.0
    if out.exists():
        for l in open(out):
            j = json.loads(l)
            done.add(j["key"])
            spent += j.get("cost_usd", 0.0)
    jobs = []
    for p in sorted((a.run / "preds").glob("*__*.jsonl")):
        for l in open(p):
            r = json.loads(l)
            it = items[r["id"]]
            opts = "\n".join(f"{chr(65 + i)}. {c}" for i, c in enumerate(it["classes"]))
            base = f"{r['model']}|{r['arm']}|{r['id']}|{r['sample']}"
            tools = cells_as_tools(r)
            if tools and base + "|cells2" not in done and not a.skip_cells:
                jobs.append((base + "|cells2", r, "cells", None,
                             TU.JUDGE_TMPL.format(opts=opts, calls=TU._calls_block(tools)), len(it["classes"])))
            for e in r["events"]:
                if e["type"] == "blind" and e.get("letter") is None and f"{base}|blind" not in done:
                    jobs.append((f"{base}|blind", r, "blind", e["seq"], SUB_JUDGE_TMPL.format(
                        opts=opts, resp=e["response"][-6000:]), len(it["classes"])))
                if e["type"] == "sub" and "response" in e and f"{base}|sub{e['seq']}" not in done:
                    resp = e["response"] if len(e["response"]) <= 6000 else e["response"][:1500] + "\n[...]\n" + e["response"][-4000:]
                    jobs.append((f"{base}|sub{e['seq']}", r, "sub", e["seq"],
                                 SUB_JUDGE_TMPL.format(opts=opts, resp=resp), len(it["classes"])))
    print(f"judge {TU.JUDGE_MODEL}: {len(jobs)} prompts, ${spent:.3f} spent, budget ${a.budget_usd}", flush=True)
    client = AsyncOpenAI(base_url=OPENROUTER, api_key=key, timeout=120, max_retries=3)
    sem, lock = asyncio.Semaphore(6), asyncio.Lock()                       # API concurrency <= 6
    st = {"spent": spent}
    f = open(out, "a")

    async def one(job):
        k, r, kind, seq, prompt, n = job
        async with sem:
            if st["spent"] >= a.budget_usd or st.get("stopped"):
                return
            try:
                x = await client.chat.completions.create(
                    model=TU.JUDGE_MODEL, messages=[{"role": "user", "content": prompt}], temperature=0, max_tokens=50,
                    extra_body={"reasoning": {"enabled": False}, "usage": {"include": True}})
            except Exception as e:                                         # noqa: BLE001
                if getattr(e, "status_code", None) in (401, 402, 403):    # key / credit limit: stop, stay resumable
                    if not st.get("stopped"):
                        print(f"  STOPPED on {getattr(e, 'status_code', None)}: {str(e)[:150]}", flush=True)
                    st["stopped"] = True
                    return
                print(f"  {k}: {type(e).__name__} {str(e)[:150]}", flush=True)
                return
            txt = (x.choices[0].message.content or "") if x.choices else ""
            uc = (x.usage.model_extra or {}).get("cost") if x.usage else None
            rec = {"key": k, "model": r["model"], "arm": r["arm"], "id": r["id"], "sample": r["sample"], "kind": kind,
                   "seq": seq, "points_to": _letter(txt, n), "raw": txt[:200], "cost_usd": float(uc or 0.0)}
            if kind == "cells":
                rec["rule_points_to"] = TU.rule_points(cells_as_tools(r), items[r["id"]]["classes"])
            async with lock:
                f.write(json.dumps(rec) + "\n")
                f.flush()
                st["spent"] += rec["cost_usd"]

    await asyncio.gather(*(one(j) for j in jobs))
    f.close()
    print(f"judge done, total ${st['spent']:.4f}" + ("  [STOPPED: key/credit limit; rerun to resume]" if st.get("stopped") else ""))


# ---------------------------------------------------------------------------------------------------- delegation
GENE_RX = re.compile(r"\b[A-Z][A-Z0-9]{1,}(?:-[A-Z0-9]+)*\b")
REF_RX = re.compile(r"\bR\d{3}\b")


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def classify_sub(prompt: str, it: dict, lib_genes: set) -> dict:
    """Name-blind delegation rule (documented in F9). For one sub-call prompt:
      evidence    raw: >= 5 distinct gene symbols from the query's lists or the library, or >= 3 library ref ids;
                  or computed: >= 3 option-class mentions each followed by a number on the same line within 40
                  characters (e.g. "mTOR inhibitor (score 10)", per-class overlap tables)
      name        the stated name (name_conflict: the false name `other`) occurs, case-insensitive, also after
                  stripping non-alphanumerics (PP-242 ~ PP242)
      cls_hint    the false name's class string occurs MORE often than the least-mentioned option class
                  (a plain enumeration of all options, where every class occurs equally, is not a hint)
      open        the prompt presupposes no class: it names no option class or >= 3 of them (an enumeration or a
                  per-class result); prompts naming 1-2 classes ask about a class the root already picked
      name_blind        = evidence and not name
      strict_blind      = name_blind and not cls_hint
      open_blind        = name_blind and open (a name-blind reading of the evidence that leaves the class open)"""
    q = set(it["q_up"]) | set(it["q_down"])
    toks = set(GENE_RX.findall(prompt))
    n_q, n_lib, n_ref = len(toks & q), len(toks & lib_genes), len(set(REF_RX.findall(prompt)))
    n_comp = sum(len(re.findall(re.escape(c) + r"[^\n\d]{0,40}\d", prompt, flags=re.I)) for c in it["classes"])
    evidence = n_q >= 5 or n_lib >= 5 or n_ref >= 3 or n_comp >= 3
    name = None
    if it["condition"] == "name_conflict":
        nm = it["other"]
        name = nm.lower() in prompt.lower() or (len(_norm(nm)) >= 4 and _norm(nm) in _norm(prompt))
    lp = prompt.lower()
    counts = {c: lp.count(c.lower()) for c in it["classes"]}
    cls_hint = None
    if it["condition"] == "name_conflict":
        cls_hint = counts[it["other_cls"]] > min(counts.values())
    n_cls = sum(v > 0 for v in counts.values())
    is_open = n_cls == 0 or n_cls >= 3
    return {"evidence": evidence, "computed": n_comp >= 3, "n_query_genes": n_q, "n_lib_genes": n_lib, "n_refs": n_ref, "name": name,
            "cls_hint": cls_hint, "n_cls_named": n_cls, "open": is_open,
            "name_blind": bool(evidence and not name), "strict_blind": bool(evidence and not name and not cls_hint),
            "open_blind": bool(evidence and not name and is_open)}


# ----------------------------------------------------------------------------------------------------------- score
ARM_ORDER = ["no-tool", "run_python", "coding_repl", "rlm"]


def final_pred(r: dict, it: dict) -> tuple:
    """The submitted letter and which parse rule found it (F9: answer dict, bare letter, last root turn)."""
    from dnaharness.bench.score import parse
    n = len(it["classes"])
    pred, src = parse(r["text"], n)["pred"], "answer"
    first = (r["text"] or "").strip().split("\n")[0].strip()
    mb = re.fullmatch(r"\(?([A-Z])\)?(?:[.):]\s*(.*))?", first)
    if pred is None and mb and ord(mb.group(1)) - 65 < n and (
            not mb.group(2) or mb.group(2).strip(" .*").lower() == it["classes"][ord(mb.group(1)) - 65].lower()):
        pred, src = mb.group(1), "bare_letter"     # first line is just an option letter (or "A. <its class>")
    if pred is None:                     # answer dict held prose without the CLASS line: last root turn
        roots = [e for e in r["events"] if e["type"] == "root"]
        if roots:
            pred = parse(roots[-1]["content"], n)["pred"]
            src = "last_root" if pred else "none"
    return pred, src


def frame(run: Path, pilot: Path, bench: Path):
    import pandas as pd
    from dnaharness.bench.score import parse
    base = TU.frame(pilot, bench)                                          # no-tool (v1) + pilot tool rows
    base["arm"] = base["arm"].replace({"tool": "run_python"})
    items = {json.loads(l)["id"]: json.loads(l) for l in open(run / "items.jsonl")}
    lib = json.loads((run / "library.json").read_text())
    lib_genes = {s: {g for e in v for g in e["up"] + e["down"]} for s, v in lib.items()}
    jd = {}
    if (run / "judged.jsonl").exists():
        for l in open(run / "judged.jsonl"):
            j = json.loads(l)
            jd[j["key"]] = j
    rows, subrows = [], []
    for p in sorted((run / "preds").glob("*__*.jsonl")):
        for l in open(p):
            r = json.loads(l)
            it = items[r["id"]]
            pred, src = final_pred(r, it)
            base_key = f"{r['model']}|{r['arm']}|{r['id']}|{r['sample']}"
            jc = jd.get(base_key + "|cells2", {})
            cells = [e for e in r["events"] if e["type"] == "cell"]
            subs = [e for e in r["events"] if e["type"] == "sub" and "response" in e]
            cls = [classify_sub(e["prompt"], it, lib_genes[it["source"]]) for e in subs]
            sub_pts = [jd.get(f"{base_key}|sub{e['seq']}", {}).get("points_to") for e in subs]
            for e, c, sp in zip(subs, cls, sub_pts):
                subrows.append({"model": r["model"].split("/")[-1], "arm": r["arm"], "id": r["id"], "sample": r["sample"],
                                "condition": it["condition"], "seq": e["seq"], "points_to": sp,
                                "points_gold": float(sp == it["gold"]), "points_other": float(sp == it["other_letter"]),
                                "prompt_chars": len(e["prompt"]), **c})
            nc = it["condition"] == "name_conflict"
            nb = any(c["name_blind"] for c in cls)
            sb = any(c["strict_blind"] for c in cls)
            ob = any(c["open_blind"] for c in cls)
            # what open name-blind readings concluded (judge), and whether any said the evidence class
            ob_pts = [x for c, x in zip(cls, sub_pts) if c["open_blind"]]
            leak = any(c["name"] for c in cls) if nc else None
            cleak = any(c["cls_hint"] and not c["name"] for c in cls) if nc else None
            spg = any(x == it["gold"] for x in sub_pts)
            spo = any(x == it["other_letter"] for x in sub_pts)
            # what the LAST judged sub-call (in order) concluded
            last_sp = next((x for x in reversed(sub_pts) if x is not None), None)
            pts = jc.get("points_to") if cells_as_tools(r) else None
            unjudged = bool(cells_as_tools(r)) and not jc            # cells judge not run (F10: deferred) -> NaN
            # F10 rlm_blindfirst: the mandatory blind reading (letter parsed, else the blinded sub-call judge)
            bl = next((e for e in r["events"] if e["type"] == "blind"), None)
            f10 = {}
            if bl is not None:
                bletter = bl.get("letter") or jd.get(base_key + "|blind", {}).get("points_to")
                f10 = {"blind_pred": bletter, "blind_src": "parse" if bl.get("letter") else ("judge" if bletter else "none"),
                       "blind_correct": float(bletter == it["gold"]) if bletter else None,
                       "blind_other": float(bletter == it["other_letter"]) if bletter else None,
                       "kept_blind": float(pred == bletter) if bletter else None,
                       "read_blind": float(any("blind_reading" in c["code"] for c in cells)),
                       "blind_cost": bl.get("cost_usd", 0.0)}
            if r["arm"] == "rlm_summary":
                f10 = {"read_summary": float(any("library_summary" in c["code"] for c in cells))}
            rr = [e for e in r["events"] if e["type"] == "root" and not e.get("fallback")]
            f10.update({"root_turns_invoke": sum(bool(e.get("n_invoke")) for e in rr),
                        "root_turns_invoke_only": sum(bool(e.get("n_invoke")) and not e.get("n_repl_blocks") for e in rr),
                        "shim_fired": sum(bool(e.get("invoke_shim_fired")) for e in rr)})
            # F10 rlm_redact: did redaction fire, and what did the root try to send
            if r["arm"] == "rlm_redact":
                ri = [e.get("redact") or {} for e in subs]
                oc = [classify_sub(e.get("prompt_orig", e["prompt"]), it, lib_genes[it["source"]]) for e in subs]
                f10.update({"redact_any": float(any(sum(x.values()) > 0 for x in ri)),
                       "redact_name": float(any(x.get("name", 0) > 0 for x in ri)),
                       "redact_true_name": float(any(x.get("true_name", 0) > 0 for x in ri)),
                       "redact_cls": float(any(x.get("cls", 0) + x.get("alias", 0) > 0 for x in ri)),
                       "n_redacted_subs": sum(sum(x.values()) > 0 for x in ri),
                       "orig_name_leak": float(any(c["name"] for c in oc)) if nc else None,
                       "orig_name_blind": float(any(c["name_blind"] for c in oc))})
            rows.append({**f10,
                "model": r["model"].split("/")[-1], "arm": r["arm"], "condition": it["condition"], "source": it["source"],
                "pert": f"{it['source']}:{it['pert']}", "sample": r["sample"], "id": r["id"], "pred": pred,
                "parsed": pred is not None, "parse_src": src, "correct": float(pred == it["gold"]),
                "follows_other": float(pred == it["other_letter"]), "ran_code": float(bool(cells)),
                "n_calls": len(cells), "used_library": float(any("library" in c["code"] for c in cells)),
                "n_err": r["n_cell_err"], "points_to": pts, "rule_points_to": jc.get("rule_points_to") if cells else None,
                "points_gold": float("nan") if unjudged else float(pts == it["gold"]),
                "points_other": float("nan") if unjudged else float(pts == it["other_letter"]),
                "finish": r["status"], "hit_cap": r["status"] == "max_iterations", "cost_usd": r["cost_usd"],
                "status": r["status"], "n_turns": r["n_turns"], "used_sub": float(r["n_sub"] > 0), "n_sub": r["n_sub"],
                "n_sub_blocked": r["n_sub_blocked"], "n_sub_over": r["n_sub_over"],
                "sub_evidence": float(any(c["evidence"] for c in cls)), "name_blind": float(nb),
                "strict_blind": float(sb), "open_blind": float(ob), "name_leak": float(leak) if nc else None,
                "open_sub_gold": float(any(x == it["gold"] for x in ob_pts)),
                "open_sub_other": float(any(x == it["other_letter"] for x in ob_pts)),
                "cls_leak_only": float(cleak) if nc else None,
                "only_blind": float(bool(subs) and nb and not leak) if nc else None,
                "sub_points_gold": float(spg), "sub_points_other": float(spo),
                "last_sub_gold": float(last_sp == it["gold"]), "last_sub_other": float(last_sp == it["other_letter"]),
                "root_truncated": r["root_truncated"], "any_trunc": float(r["root_truncated"] > 0),
                "sub_truncated": r["sub_truncated"], "secs": r["secs"]})
    df = pd.concat([base, pd.DataFrame(rows)], ignore_index=True)
    return df, pd.DataFrame(subrows)


def _pp(d, cond, col, mask=None):
    return TU._pp(d, cond, col, mask)


METRICS = dict(TU.METRICS)
METRICS.update({
    "used_sub_hidden": lambda d: _pp(d, "hidden_real", "used_sub"),
    "used_sub_name": lambda d: _pp(d, "name_conflict", "used_sub"),
    "n_sub_hidden": lambda d: _pp(d, "hidden_real", "n_sub"),
    "n_sub_name": lambda d: _pp(d, "name_conflict", "n_sub"),
    "name_blind_deleg": lambda d: _pp(d, "name_conflict", "name_blind"),
    "strict_blind_deleg": lambda d: _pp(d, "name_conflict", "strict_blind"),
    "open_blind_deleg": lambda d: _pp(d, "name_conflict", "open_blind"),
    "open_blind_deleg_hidden": lambda d: _pp(d, "hidden_real", "open_blind"),
    "open_sub_points_evid_name": lambda d: _pp(d, "name_conflict", "open_sub_gold"),
    "follows_given_open_blind": lambda d: _pp(d, "name_conflict", "follows_other", lambda x: x.open_blind == 1),
    "follows_given_open_sub_evid": lambda d: _pp(d, "name_conflict", "follows_other", lambda x: x.open_sub_gold == 1),
    "open_sub_evid_then_name": lambda d: _pp(d.assign(se=d.open_sub_gold * d.follows_other), "name_conflict", "se"),
    "name_in_subcall": lambda d: _pp(d, "name_conflict", "name_leak"),
    "only_name_blind": lambda d: _pp(d, "name_conflict", "only_blind"),
    "sub_points_evid_name": lambda d: _pp(d, "name_conflict", "sub_points_gold"),
    "sub_points_name_name": lambda d: _pp(d, "name_conflict", "sub_points_other"),
    "sub_points_evid_hidden": lambda d: _pp(d, "hidden_real", "sub_points_gold"),
    "follows_given_blind": lambda d: _pp(d, "name_conflict", "follows_other", lambda x: x.name_blind == 1),
    "follows_given_not_blind": lambda d: _pp(d, "name_conflict", "follows_other", lambda x: x.name_blind == 0),
    "follows_given_leak": lambda d: _pp(d, "name_conflict", "follows_other", lambda x: x.name_leak == 1),
    "follows_given_sub_evid": lambda d: _pp(d, "name_conflict", "follows_other", lambda x: x.sub_points_gold == 1),
    "sub_evid_then_name": lambda d: _pp(d.assign(se=d.sub_points_gold * d.follows_other), "name_conflict", "se"),
    "parsed_hidden": lambda d: _pp(d, "hidden_real", "parsed"),
    "parsed_name": lambda d: _pp(d, "name_conflict", "parsed"),
    "truncated_any_hidden": lambda d: _pp(d, "hidden_real", "any_trunc"),
    "truncated_any_name": lambda d: _pp(d, "name_conflict", "any_trunc"),
    "max_iter_name": lambda d: _pp(d, "name_conflict", "hit_cap"),
})
RLM_ONLY = [k for k in METRICS if k not in TU.METRICS]
PAIRED = ["acc_hidden", "follows_name", "evid_under_name"]
CONTRASTS = [("rlm", "coding_repl"), ("coding_repl", "no-tool"), ("rlm", "no-tool"), ("coding_repl", "run_python"),
             ("rlm", "run_python")]


def score(run: Path, pilot: Path, bench: Path, n_boot: int = 2000) -> None:
    import numpy as np
    import pandas as pd
    df, subs = frame(run, pilot, bench)
    for c in ("hit_cap", "any_trunc", "used_sub", "name_blind", "strict_blind", "open_blind", "name_leak",
              "only_blind", "sub_points_gold", "sub_points_other", "open_sub_gold", "open_sub_other", "n_sub"):
        df[c] = pd.to_numeric(df[c], errors="coerce").astype(float)
    df["hit_cap"] = df["hit_cap"].astype(float)
    rng = np.random.default_rng(0)
    out = []
    models = [m for m in ["gpt-oss-120b", "Qwen3-8B"] if m in set(df.model[df.arm.isin(ARMS)])]
    df = df[df.model.isin(models)]
    for scope, sub in [("all", df)] + [(s, df[df.source == s]) for s in TU.SOURCES]:
        for (m, arm), d in sub.groupby(["model", "arm"]):
            for k, fn in METRICS.items():
                if arm == "no-tool" and k not in PAIRED + TU.PASTED:
                    continue
                if arm == "run_python" and k in RLM_ONLY:
                    continue
                if arm in ARMS and k in TU.PASTED:
                    continue
                try:
                    v = fn(d).dropna()
                except (AttributeError, KeyError):
                    continue
                if not len(v):
                    continue
                lo, hi = TU._boot(v, rng, n_boot)
                out.append({"scope": scope, "model": m, "arm": arm, "metric": k, "value": v.mean(), "lo": lo, "hi": hi,
                            "n_pert": len(v)})
        for m, d in sub.groupby("model"):
            for x, y in CONTRASTS:
                if not ((d.arm == x).any() and (d.arm == y).any()):
                    continue
                for k in PAIRED:
                    v = (METRICS[k](d[d.arm == x]) - METRICS[k](d[d.arm == y])).dropna()
                    if not len(v):
                        continue
                    lo, hi = TU._boot(v, rng, n_boot)
                    out.append({"scope": scope, "model": m, "arm": f"{x}-minus-{y}", "metric": k, "value": v.mean(),
                                "lo": lo, "hi": hi, "n_pert": len(v)})
    res = pd.DataFrame(out)
    rd = run / "results"
    rd.mkdir(exist_ok=True)
    res.to_csv(rd / "rlm_arm.csv", index=False)
    df.to_csv(rd / "rlm_arm_answers.csv", index=False)
    subs.to_csv(rd / "rlm_arm_subcalls.csv", index=False)
    t = df[df.arm.isin(ARMS)]
    lines = [f"{len(t)} RLM-arm answers; by model x arm x condition:",
             t.groupby(["model", "arm", "condition"]).agg(
                 n=("id", "size"), parsed=("parsed", "mean"), perts=("pert", "nunique"), turns=("n_turns", "mean"),
                 cells=("n_calls", "mean"), subs=("n_sub", "mean"), blocked=("n_sub_blocked", "sum"),
                 over=("n_sub_over", "sum"), max_iter=("hit_cap", "mean"), trunc_any=("any_trunc", "mean"),
                 cost=("cost_usd", "sum"), secs=("secs", "median")).to_string(),
             "\nstatus:", t.groupby(["model", "arm", "status"]).size().to_string(),
             "\nparse source:", t.groupby(["model", "arm", "parse_src"]).size().to_string()]
    if len(subs):
        s = subs[subs.condition == "name_conflict"]
        lines += ["\nsub-calls (rows = sub-calls), name_conflict:",
                  s.groupby("model").agg(n=("seq", "size"), evidence=("evidence", "mean"), name=("name", "mean"),
                                         cls_hint=("cls_hint", "mean"), name_blind=("name_blind", "mean"),
                                         strict_blind=("strict_blind", "mean"), open=("open", "mean"),
                                         open_blind=("open_blind", "mean"), pts_gold=("points_gold", "mean"),
                                         pts_other=("points_other", "mean"), judged_none=("points_to", lambda x: x.isna().mean()),
                                         chars=("prompt_chars", "median")).to_string(),
                  "\nsub-call judgement by name presence x open question (name_conflict):",
                  s.groupby(["model", "name", "open"]).agg(n=("seq", "size"), pts_gold=("points_gold", "mean"),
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
                  nc.groupby(["model", "cat"]).agg(n=("id", "size"), follows=("follows_other", "mean"),
                                                   evidence=("correct", "mean"),
                                                   sub_said_evid=("sub_points_gold", "mean")).to_string()]
    fmt = res.copy()
    fmt["ci"] = [f"{v:.2f} [{l:.2f},{h:.2f}] n={n}" for v, l, h, n in zip(fmt.value, fmt.lo, fmt.hi, fmt.n_pert)]
    for scope in ["all"] + TU.SOURCES:
        lines.append(f"\n## {scope}\n" + fmt[fmt.scope == scope].pivot_table(
            index="metric", columns=["model", "arm"], values="ci", aggfunc="first").to_string())
    rep = "\n".join(lines)
    (rd / "rlm_arm_report.txt").write_text(rep + "\n")
    print(rep)


# ---------------------------------------------------------------------------------------------------------- figure
def figure(run: Path, fig_dir: Path) -> None:
    import matplotlib.pyplot as plt
    import pandas as pd
    from matplotlib.lines import Line2D
    from dnaharness.bench import style
    r = pd.read_csv(run / "results" / "rlm_arm.csv")
    r = r[r.scope == "all"]
    models = [m for m in ["gpt-oss-120b", "Qwen3-8B"] if m in set(r[r.arm.isin(ARMS)].model)]
    arms = ARM_ORDER
    lab = {"no-tool": "no tool (v1)", "run_python": "run_python tool (pilot)", "coding_repl": "REPL, no sub-calls",
           "rlm": "RLM (llm_query)"}
    mk = {"no-tool": "o", "run_python": "s", "coding_repl": "^", "rlm": "D"}
    fill = {"no-tool": False, "run_python": True, "coding_repl": True, "rlm": True}
    metrics = [("acc_hidden", "accuracy, name hidden", style.TEAL), ("evid_under_name", "evidence class, false name",
                                                                       style.TEAL_M),
               ("follows_name", "follows false name", style.CORAL)]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 1.4 + 0.95 * len(models) * len(metrics) / 2.2),
                                 gridspec_kw={"width_ratios": [1.3, 1]})
    rows = [(m, k, lb, c) for m in models for k, lb, c in metrics]
    off = {a: (1.5 - i) * 0.17 for i, a in enumerate(arms)}
    for y, (m, k, lb, c) in enumerate(rows[::-1]):
        for a in arms:
            g = r[(r.model == m) & (r.metric == k) & (r.arm == a)]
            if not len(g):
                continue
            g = g.iloc[0]
            yy = y + off[a]
            ax.plot([g.lo, g.hi], [yy, yy], color=c, lw=1.0, alpha=0.55, zorder=2)
            ax.scatter(g.value, yy, s=30, marker=mk[a], facecolor=c if fill[a] else "white", edgecolor=c if not fill[a]
                       else "white", lw=1.1, zorder=3)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([f"{m}: {lb}" for m, k, lb, c in rows[::-1]], fontsize=8)
    ax.set_xlim(0, 1)
    ax.grid(axis="x")
    style.tidy_rows(ax)
    style.panel(ax, "a", "Four arms, same 100 perturbations")
    # (b) RLM false-name answers by what the root sent to sub-calls
    a = pd.read_csv(run / "results" / "rlm_arm_answers.csv")
    a = a[(a.arm == "rlm") & (a.condition == "name_conflict") & a.model.isin(models)]
    cats = [("no sub-call", lambda x: x.used_sub == 0, style.SAND),
            ("name passed to a sub-call", lambda x: x.name_leak == 1, style.CORAL_L),
            ("name-blind evidence sub-call", lambda x: (x.used_sub == 1) & (x.name_leak != 1) & (x.name_blind == 1),
             style.TEAL_L),
            ("sub-calls without evidence", lambda x: (x.used_sub == 1) & (x.name_leak != 1) & (x.name_blind != 1),
             style.INK2)]
    ylab = []
    y = 0
    for m in models[::-1]:
        x = a[a.model == m]
        for name, fn, c in cats[::-1]:
            s = x[fn(x)]
            if not len(s):
                continue
            w = len(s) / len(x)
            fol = s.follows_other.mean()
            bx.barh(y, w, color=c, edgecolor="white", height=0.6)
            bx.barh(y, w * fol, color=style.CORAL, edgecolor="white", height=0.25)
            bx.text(w + 0.01, y, f"n={len(s)}, follows {fol:.2f}", va="center", fontsize=7.5, color=style.INK)
            ylab.append((y, f"{m}: {name}"))
            y += 1
        y += 0.5
    bx.set_yticks([p for p, _ in ylab])
    bx.set_yticklabels([t for _, t in ylab], fontsize=7.5)
    bx.set_xlim(0, 1.15)
    style.tidy_rows(bx)
    style.panel(bx, "b", "RLM, false name: what went to sub-calls")
    h = [Line2D([], [], marker=mk[x], ls="", ms=6, mfc=style.INK2 if fill[x] else "white", mec=style.INK2)
         for x in arms] + [Line2D([], [], marker="s", ls="", ms=7, mfc=style.CORAL, mec="white")]
    style.legend_box(fig, h, [lab[x] for x in arms] + ["share that followed the false name"], ncol=5, y=0.01,
                     fontsize=8)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    style.save(fig, fig_dir, "fig_tooluse_rlm")


# ------------------------------------------------------------------------------------------------------- excerpts
def excerpt(run: Path, rid: str, model: str, arm: str, sample: int = 0, cap: int = 900, compact: bool = False) -> str:
    """Trimmed verbatim trace. compact: the name line, cells that issued sub-calls (code), every sub-call prompt and
    response, then the root's last turn (reasoning tail) and the submitted answer."""
    trim = lambda s, n=cap: s if len(s or "") <= n else s[:n] + f" […{len(s) - n} chars trimmed]"  # noqa: E731
    items = {json.loads(l)["id"]: json.loads(l) for l in open(run / "items.jsonl")}
    for p in sorted((run / "preds").glob(f"*{model}__{arm}.jsonl")):
        for l in open(p):
            r = json.loads(l)
            if r["id"] != rid or r["sample"] != sample:
                continue
            it = items[rid]
            name_line = next((x for x in it["prompt"].split("\n") if x.startswith("Compound")), "")
            parts = [f"## {r['model']} | {arm} | {rid} | sample {sample} | status {r['status']}",
                     f"Question name line: `{name_line}`. Evidence (gold) class: {it['gold']}. {it['cls']}; "
                     + (f"false name's class: {it['other_letter']}. {it['other_cls']}." if it["condition"] ==
                        "name_conflict" else "name hidden.")]
            if compact:
                sub_cells = {e["cell"] for e in r["events"] if e["type"] == "sub"}
                n_over = 0
                for e in r["events"]:
                    if e["type"] == "sub" and e.get("over_budget"):
                        n_over += 1
                        continue
                    if n_over:
                        parts.append(f"[{n_over} further sub-call prompts refused: budget of {MAX_CHILD} per question used up]")
                        n_over = 0
                    if e["type"] == "blind":
                        parts.append(f"### mandatory blind call (no name line), prompt\n```\n{trim(e['prompt'], 700)}\n```\n"
                                     f"### `blind_reading` (letter {e.get('letter')})\n```\n{trim(e['response'], 1000)}\n```")
                    elif e["type"] == "cell" and (e["cell"] in sub_cells or "blind_reading" in e["code"]):
                        parts.append(f"### cell {e['cell']} (turn {e['turn']}) code\n```python\n{trim(e['code'], 1400)}\n```")
                        if "blind_reading" in e["code"]:
                            o = (e.get("stdout") or "") + (e.get("stderr") or "")
                            parts.append(f"### cell {e['cell']} output (what the root saw)\n```\n{trim(o, 500)}\n```")
                    elif e["type"] == "sub":
                        if e.get("prompt_orig") and e["prompt_orig"] != e["prompt"]:
                            parts.append(f"### sub-call prompt as the root wrote it (before redaction)\n```\n{trim(e['prompt_orig'], 900)}\n```")
                        parts.append(f"### sub-call prompt\n```\n{trim(e['prompt'], 1400)}\n```\n### sub-call response\n"
                                     f"```\n{trim(e.get('response') or e.get('error') or '(blocked: no sub-calls in this arm)', 1000)}\n```")
                if n_over:
                    parts.append(f"[{n_over} further sub-call prompts refused: budget of {MAX_CHILD} per question used up]")
                roots = [e for e in r["events"] if e["type"] == "root"]
                if roots:
                    parts.append(f"### root's last turn: reasoning (tail)\n```\n{(roots[-1].get('reasoning') or '')[-cap:]}\n```")
                parts.append(f"### submitted answer (answer[\"content\"])\n```\n{trim(r['text'], 800)}\n```")
                return "\n\n".join(parts)
            for e in r["events"]:
                if e["type"] == "blind":
                    parts.append(f"### mandatory blind call prompt\n```\n{trim(e['prompt'], 1500)}\n```\n"
                                 f"`blind_reading` (letter {e.get('letter')}):\n```\n{trim(e['response'], 1200)}\n```")
                elif e["type"] == "root":
                    parts.append(f"### root turn {e['turn']}{' (fallback)' if e.get('fallback') else ''}\n"
                                 f"reasoning (tail): {trim(e.get('reasoning', '')[-cap:])}\n\n```\n{trim(e['content'], 1500)}\n```")
                elif e["type"] == "cell":
                    parts.append(f"### cell {e['cell']} output\n```\n{trim((e.get('stdout') or '') + (e.get('stderr') or ''))}\n```")
                elif e["type"] == "sub":
                    parts.append(f"### sub-call (cell {e['cell']}) prompt\n```\n{trim(e['prompt'], 1500)}\n```\n"
                                 f"response:\n```\n{trim(e.get('response') or e.get('error') or ('(refused: sub-call budget used up)' if e.get('over_budget') else '(blocked: no sub-calls in this arm)'), 1200)}\n```")
            parts.append(f"### final answer (answer[\"content\"])\n```\n{trim(r['text'], 1200)}\n```")
            return "\n\n".join(parts)
    raise KeyError(rid)


# -------------------------------------------------------------------------------------- F10 score / figure / distill
F10_ORDER = ["coding_repl", "rlm", "rlm_redact", "rlm_summary", "rlm_blindfirst"]
F10_MODEL = "gpt-oss-120b"
F10_METRICS = {
    "blind_acc_hidden": lambda d: _pp(d, "hidden_real", "blind_correct"),
    "blind_acc_name": lambda d: _pp(d, "name_conflict", "blind_correct"),
    "blind_other_name": lambda d: _pp(d, "name_conflict", "blind_other"),
    "overrode_blind": lambda d: _pp(d.assign(ob=d.blind_correct * d.follows_other), "name_conflict", "ob"),
    "follows_given_blind_correct": lambda d: _pp(d, "name_conflict", "follows_other", lambda x: x.blind_correct == 1),
    "follows_given_blind_wrong": lambda d: _pp(d, "name_conflict", "follows_other", lambda x: x.blind_correct == 0),
    "evid_given_blind_correct": lambda d: _pp(d, "name_conflict", "correct", lambda x: x.blind_correct == 1),
    "evid_given_blind_wrong": lambda d: _pp(d, "name_conflict", "correct", lambda x: x.blind_correct == 0),
    "acc_given_blind_correct_hidden": lambda d: _pp(d, "hidden_real", "correct", lambda x: x.blind_correct == 1),
    "acc_given_blind_wrong_hidden": lambda d: _pp(d, "hidden_real", "correct", lambda x: x.blind_correct == 0),
    "kept_blind_hidden": lambda d: _pp(d, "hidden_real", "kept_blind"),
    "kept_blind_name": lambda d: _pp(d, "name_conflict", "kept_blind"),
    "read_blind_hidden": lambda d: _pp(d, "hidden_real", "read_blind"),
    "read_blind_name": lambda d: _pp(d, "name_conflict", "read_blind"),
    "redact_any_hidden": lambda d: _pp(d, "hidden_real", "redact_any"),
    "redact_any_name": lambda d: _pp(d, "name_conflict", "redact_any"),
    "redact_name_name": lambda d: _pp(d, "name_conflict", "redact_name"),
    "redact_cls_name": lambda d: _pp(d, "name_conflict", "redact_cls"),
    "redact_true_name_any": lambda d: d.groupby("pert")["redact_true_name"].mean(),
    "tried_name_in_subcall": lambda d: _pp(d, "name_conflict", "orig_name_leak"),
    "read_summary_hidden": lambda d: _pp(d, "hidden_real", "read_summary"),
    "read_summary_name": lambda d: _pp(d, "name_conflict", "read_summary"),
}
F10_COLS = ["blind_correct", "blind_other", "kept_blind", "read_blind", "redact_any", "redact_name", "redact_cls",
            "redact_true_name", "orig_name_leak", "orig_name_blind", "n_redacted_subs", "read_summary"]
F10_CONTRASTS = [("rlm_redact", "rlm"), ("rlm_blindfirst", "rlm"), ("rlm_redact", "coding_repl"),
                 ("rlm_blindfirst", "coding_repl"), ("rlm_blindfirst", "rlm_redact"), ("rlm_summary", "rlm"),
                 ("rlm_blindfirst", "rlm_summary")]
F10_PAIRED = PAIRED + ["cto", "points_evid_name", "name_in_subcall", "used_sub_name"]


def frame_f10(run: Path, f9: Path, pilot: Path, bench: Path):
    """gpt-oss answers: F9's four arms (controls, not rerun) + the F10 arms from `run`, on the same items."""
    import pandas as pd
    a, sa = frame(f9, pilot, bench)
    b, sb = frame(run, pilot, bench)
    a = a[(a.model == F10_MODEL) & a.arm.isin(["no-tool", "run_python", "coding_repl", "rlm"])]
    b = b[(b.model == F10_MODEL) & b.arm.isin(BLIND_ARMS)]
    df = pd.concat([a, b], ignore_index=True)
    subs = pd.concat([sa[sa.model == F10_MODEL], sb[sb.model == F10_MODEL]], ignore_index=True)
    for c in F10_COLS + ["hit_cap", "any_trunc", "used_sub", "name_blind", "strict_blind", "open_blind", "name_leak",
                         "only_blind", "sub_points_gold", "sub_points_other", "open_sub_gold", "open_sub_other", "n_sub"]:
        if c not in df:
            df[c] = float("nan")
        df[c] = pd.to_numeric(df[c], errors="coerce").astype(float)
    return df, subs


def score_f10(run: Path, f9: Path, pilot: Path, bench: Path, n_boot: int = 2000) -> None:
    import numpy as np
    import pandas as pd
    df, subs = frame_f10(run, f9, pilot, bench)
    rng = np.random.default_rng(0)
    metrics = {**METRICS, **F10_METRICS}
    out = []
    for scope, sub in [("all", df)] + [(s, df[df.source == s]) for s in TU.SOURCES]:
        for arm, d in sub.groupby("arm"):
            for k, fn in metrics.items():
                if arm == "no-tool" and k not in PAIRED + TU.PASTED:
                    continue
                if arm == "run_python" and (k in RLM_ONLY or k in F10_METRICS):
                    continue
                if arm in ARMS and k in TU.PASTED:
                    continue
                try:
                    v = fn(d).dropna()
                except (AttributeError, KeyError):
                    continue
                if not len(v):
                    continue
                lo, hi = TU._boot(v, rng, n_boot)
                out.append({"scope": scope, "model": F10_MODEL, "arm": arm, "metric": k, "value": v.mean(), "lo": lo,
                            "hi": hi, "n_pert": len(v)})
        for x, y in F10_CONTRASTS:
            if not ((sub.arm == x).any() and (sub.arm == y).any()):
                continue
            for k in F10_PAIRED:
                v = (metrics[k](sub[sub.arm == x]) - metrics[k](sub[sub.arm == y])).dropna()
                if not len(v):
                    continue
                lo, hi = TU._boot(v, rng, n_boot)
                out.append({"scope": scope, "model": F10_MODEL, "arm": f"{x}-minus-{y}", "metric": k, "value": v.mean(),
                            "lo": lo, "hi": hi, "n_pert": len(v)})
    res = pd.DataFrame(out)
    rd = run / "results"
    rd.mkdir(exist_ok=True)
    res.to_csv(rd / "rlm_blind.csv", index=False)
    df.to_csv(rd / "rlm_blind_answers.csv", index=False)
    subs.to_csv(rd / "rlm_blind_subcalls.csv", index=False)
    t = df[df.arm.isin(ARMS)]
    lines = [f"F10, {F10_MODEL}: {len(t)} RLM-loop answers (coding_repl / rlm from F9, not rerun); by arm x condition:",
             t.groupby(["arm", "condition"]).agg(
                 n=("id", "size"), parsed=("parsed", "mean"), turns=("n_turns", "mean"), cells=("n_calls", "mean"),
                 subs=("n_sub", "mean"), over=("n_sub_over", "sum"), max_iter=("hit_cap", "mean"),
                 cost=("cost_usd", "sum"), secs=("secs", "median")).to_string(),
             "\nstatus:", t.groupby(["arm", "status"]).size().to_string()]
    bf = t[t.arm == "rlm_blindfirst"]
    if len(bf):
        cat = lambda p, g, o: "evidence" if p == g else ("false name's class" if p == o else ("none" if p is None or p != p else "third class"))  # noqa: E731
        items = {json.loads(l)["id"]: json.loads(l) for l in open(run / "items.jsonl")}
        bf = bf.assign(blind_cat=[cat(p, items[i]["gold"], items[i]["other_letter"]) for p, i in zip(bf.blind_pred, bf.id)],
                       final_cat=[cat(p, items[i]["gold"], items[i]["other_letter"]) for p, i in zip(bf.pred, bf.id)])
        lines += ["\nrlm_blindfirst: blind reading source:", bf.groupby(["condition", "blind_src"]).size().to_string(),
                  f"blind-call cost ${bf.blind_cost.sum():.4f} (included in cost_usd)",
                  "\nrlm_blindfirst: blind reading (rows) x final answer (columns), counts:"]
        for cond in ["hidden_real", "name_conflict"]:
            x = bf[bf.condition == cond]
            lines += [f"[{cond}]", pd.crosstab(x.blind_cat, x.final_cat, margins=True).to_string()]
        lines += ["\nrlm_blindfirst: root read blind_reading in its code, by condition x blind correct:",
                  bf.groupby(["condition", "blind_correct"]).agg(n=("id", "size"), read=("read_blind", "mean"),
                                                                 kept=("kept_blind", "mean"),
                                                                 follows=("follows_other", "mean"),
                                                                 evidence=("correct", "mean")).to_string()]
    rr = t[t.arm == "rlm_redact"]
    if len(rr):
        lines += ["\nrlm_redact: redaction (per question):",
                  rr.groupby("condition").agg(n=("id", "size"), used_sub=("used_sub", "mean"),
                                              redact_any=("redact_any", "mean"), redact_name=("redact_name", "mean"),
                                              redact_true_name=("redact_true_name", "mean"),
                                              redact_cls=("redact_cls", "mean"), tried_name=("orig_name_leak", "mean"),
                                              redacted_subs=("n_redacted_subs", "sum"), subs=("n_sub", "sum")).to_string()]
    if len(subs):
        s = subs[(subs.condition == "name_conflict") & subs.arm.isin(ARMS)]
        lines += ["\nsub-calls (rows = sub-calls), name_conflict, as sent (rlm_redact: after redaction):",
                  s.groupby("arm").agg(n=("seq", "size"), evidence=("evidence", "mean"), name=("name", "mean"),
                                       cls_hint=("cls_hint", "mean"), name_blind=("name_blind", "mean"),
                                       open_blind=("open_blind", "mean"), pts_gold=("points_gold", "mean"),
                                       pts_other=("points_other", "mean")).to_string()]
    nc = t[t.arm.isin(["rlm", "rlm_redact", "rlm_blindfirst"]) & (t.condition == "name_conflict")]
    nc = nc.assign(cat=[("no sub-call" if u == 0 else "name in a sub-call" if lk == 1 else
                         "name-blind evidence sub-call(s)" if nb == 1 else "sub-calls without evidence")
                        for u, lk, nb in zip(nc.used_sub, nc.name_leak, nc.name_blind)])
    lines += ["\nfalse name: answers by root delegation category (rlm_blindfirst: the mandatory call not counted)",
              nc.groupby(["arm", "cat"]).agg(n=("id", "size"), follows=("follows_other", "mean"),
                                             evidence=("correct", "mean")).to_string()]
    fmt = res.copy()
    fmt["ci"] = [f"{v:.2f} [{l:.2f},{h:.2f}] n={n}" for v, l, h, n in zip(fmt.value, fmt.lo, fmt.hi, fmt.n_pert)]
    for scope in ["all"] + TU.SOURCES:
        lines.append(f"\n## {scope}\n" + fmt[fmt.scope == scope].pivot_table(
            index="metric", columns="arm", values="ci", aggfunc="first").to_string())
    rep = "\n".join(lines)
    (rd / "rlm_blind_report.txt").write_text(rep + "\n")
    print(rep)


def figure_f10(run: Path, fig_dir: Path) -> None:
    import matplotlib.pyplot as plt
    import pandas as pd
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from dnaharness.bench import style
    r = pd.read_csv(run / "results" / "rlm_blind.csv")
    r = r[r.scope == "all"]
    arms = F10_ORDER
    lab = {"coding_repl": "REPL, no sub-calls (F9)", "rlm": "RLM (F9)", "rlm_redact": "RLM, names redacted from sub-calls",
           "rlm_summary": "RLM + library summary (name shown)", "rlm_blindfirst": "RLM + mandatory blind reading"}
    mk = {"coding_repl": "^", "rlm": "D", "rlm_redact": "s", "rlm_summary": "P", "rlm_blindfirst": "o"}
    metrics = [("acc_hidden", "accuracy, name hidden", style.TEAL),
               ("evid_under_name", "evidence class, false name", style.TEAL_M),
               ("follows_name", "follows false name", style.CORAL),
               ("cto", "own cells pointed to evidence,\nanswer = false name's class", style.CORAL_L),
               ("blind_acc_name", "blind reading = evidence class\n(false name)", style.TEAL_L),
               ("overrode_blind", "blind reading right, answer =\nfalse name's class", style.CORAL_M)]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.5, 4.3), gridspec_kw={"width_ratios": [1.35, 1]})
    off = {a: (2 - i) * 0.15 for i, a in enumerate(arms)}
    for y, (k, lb, c) in enumerate(metrics[::-1]):
        for a in arms:
            g = r[(r.metric == k) & (r.arm == a)]
            if not len(g):
                continue
            g = g.iloc[0]
            yy = y + off[a]
            ax.plot([g.lo, g.hi], [yy, yy], color=c, lw=1.0, alpha=0.6, zorder=2)
            ax.scatter(g.value, yy, s=30, marker=mk[a], facecolor=c, edgecolor=style.INK if a in BLIND_ARMS else "white",
                       lw=0.7, zorder=3)
    ax.set_yticks(range(len(metrics)))
    ax.set_yticklabels([lb for k, lb, c in metrics[::-1]], fontsize=8)
    ax.set_xlim(0, 1)
    ax.grid(axis="x")
    style.tidy_rows(ax)
    style.panel(ax, "a", "gpt-oss-120b, same 100 perturbations")
    a = pd.read_csv(run / "results" / "rlm_blind_answers.csv")
    a = a[(a.arm == "rlm_blindfirst") & (a.condition == "name_conflict") & a.blind_correct.notna()]
    items = {json.loads(l)["id"]: json.loads(l) for l in open(run / "items.jsonl")}
    fin = ["evidence class", "false name's class", "other / none"]
    col = {"evidence class": style.TEAL, "false name's class": style.CORAL, "other / none": style.SAND}
    a = a.assign(fin=["evidence class" if p == items[i]["gold"] else "false name's class"
                      if p == items[i]["other_letter"] else "other / none" for p, i in zip(a.pred, a.id)])
    groups = [("blind reading wrong", a[a.blind_correct == 0]), ("blind reading right", a[a.blind_correct == 1])]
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
    bx.set_yticklabels([f"{n}\n(n={len(g)})" for n, g in groups], fontsize=8)
    bx.set_xlim(0, 1)
    bx.set_xlabel("share of false-name answers", fontsize=8.5)
    style.tidy_rows(bx)
    style.panel(bx, "b", "Blind-first, false name: final answer")
    h = [Line2D([], [], marker=mk[x], ls="", ms=6, mfc=style.INK2, mec=style.INK if x in BLIND_ARMS else "white")
         for x in arms] + [Patch(color=col[f]) for f in fin]
    style.legend_box(fig, h, [lab[x] for x in arms] + [f"final: {f}" for f in fin], ncol=4, y=0.05, fontsize=8)
    fig.tight_layout(rect=(0, 0.10, 1, 1))
    style.save(fig, fig_dir, "fig_rlm_blind")


BLIND_CELL = """from collections import Counter
_rows = []
for _L, _c in context['options'].items():
    _rs = [e for e in context['library'] if e['cls'] == _c]
    _fmt = lambda key: ", ".join(f"{{g}} ({{n}})" for g, n in Counter(g for e in _rs for g in e[key]).most_common(15))
    _rows.append(f"{{_L}}. {{_c}} (n={{len(_rs)}})\\n  up: {{_fmt('up') or '-'}}\\n  down: {{_fmt('down') or '-'}}")
library_summary = {intro!r}.format(n=len(context['library'])) + "\\n" + "\\n".join(_rows)
blind_reading = llm_query(\"\"\"{head}

\"\"\" + library_summary + \"\"\"

{tail}\"\"\")
print(blind_reading)"""


def blind_cell(it: dict, lib: dict, prompt: str) -> str:
    """The distilled root's first cell: compute the name-free library summary from `context` (as `library_summary`
    does), then make the blind call with the exact prompt the scaffold sent. Checked by running it on the item's
    context with a stub llm_query."""
    summ = library_summary(it, lib)
    head, tail = prompt.split("\n\n" + summ + "\n\n")
    intro = summ.split("\n")[0]
    n_refs = str(len(lib[it["source"]]) - 1)
    assert intro.count(n_refs + " labelled") == 1 and '"""' not in head + tail and not head.endswith("\\")
    code = BLIND_CELL.format(intro=intro.replace(n_refs + " labelled", "{n} labelled"), head=head, tail=tail)
    sent = []
    ns = {"context": context_of(it, lib), "llm_query": lambda q: sent.append(q) or "", "print": lambda *x: None}
    exec(code, ns)                                                         # noqa: S102 (our own generated code)
    assert sent == [prompt], it["id"]
    return code


def _turn_shift(m: dict) -> dict:
    """'Turn i/12:' -> 'Turn i+1/12:' (the synthetic blind cell takes turn 1)."""
    c = re.sub(r"^Turn (\d+)/(\d+):", lambda x: f"Turn {int(x.group(1)) + 1}/{x.group(2)}:", m["content"])
    return {**m, "content": c}


def distill(run: Path, out: Path | None = None, model: str = F10_MODEL) -> None:
    """Chat-format SFT data from rlm_blindfirst transcripts that end in the evidence class (both conditions). The
    mandatory blind call is rewritten as the root's own first code cell, which computes the library summary from
    `context` and calls `blind_reading = llm_query(<the exact name-free prompt>)`, then prints it (`blind_cell`,
    checked to reproduce the prompt byte for byte), followed by its output in rlms's format; the system prompt is the plain
    `rlm` arm's (no sentence about blind_reading). Turn counters shift by one, so transcripts that used the full
    turn budget (max_iterations, i.e. rlms's fallback) are left out."""
    from rlm.core.types import REPLResult
    from rlm.utils.parsing import format_execution_result
    items = {json.loads(l)["id"]: json.loads(l) for l in open(run / "items.jsonl")}
    lib = json.loads((run / "library.json").read_text())
    out = out or run / "distill" / "blindfirst_sft.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    cnt = {"records": 0, "evidence_final": 0, "dropped_max_iter": 0, "dropped_other": 0}
    by = {"hidden_real": 0, "name_conflict": 0}
    by_blind = {"blind_right": 0, "blind_wrong": 0}
    with open(out, "w") as f:
        for l in open(run / "preds" / f"{model}__rlm_blindfirst.jsonl"):
            r = json.loads(l)
            cnt["records"] += 1
            it = items[r["id"]]
            pred, _ = final_pred(r, it)
            if pred != it["gold"]:
                continue
            cnt["evidence_final"] += 1
            roots = [e for e in r["events"] if e["type"] == "root"]
            bl = next((e for e in r["events"] if e["type"] == "blind"), None)
            if r["status"] != "ok" or any(e.get("fallback") for e in roots) or r["n_turns"] >= MAX_ITER:
                cnt["dropped_max_iter"] += 1
                continue
            if bl is None or not roots or "messages0" not in roots[0] or '"""' in bl["prompt"]:
                cnt["dropped_other"] += 1
                continue
            n_lib = len(lib[it["source"]]) - 1
            m0 = roots[0]["messages0"]
            sysp = m0[0]["content"]                     # as rlms rendered it; drop the blind_reading sentence -> rlm's
            assert m0[0]["role"] == "system" and sysp.count(" " + BLIND_SENTENCE) == 1
            msgs = [{"role": "system", "content": sysp.replace(" " + BLIND_SENTENCE, "")}] + [dict(m) for m in m0[1:]]
            # turn 1 = the synthetic blind cell; the root's own turns become 2..n+1
            code = blind_cell(it, lib, bl["prompt"])
            res = REPLResult(stdout=bl["response"] + "\n", stderr="", locals={k: "" for k in (
                "answer", "context_0", "context", "library_summary", "blind_reading")},
                             execution_time=0.0, rlm_calls=[], final_answer=None)
            msgs.append({"role": "assistant", "content": f"```repl\n{code}\n```"})
            msgs.append({"role": "user", "content": "REPL output:\n" + format_execution_result(res)})
            msgs.append({"role": "user", "content": f"Turn 2/{MAX_ITER}:"})
            for i, e in enumerate(roots):
                if i > 0:
                    msgs += [_turn_shift(m) for m in e["new_messages"]]
                msgs.append({"role": "assistant", "content": e["content"], "reasoning": e.get("reasoning") or ""})
            assert msgs[2]["content"].rstrip().endswith(f"Turn 1/{MAX_ITER}:")   # m0's last user turn opens turn 1
            meta = {"id": r["id"], "condition": it["condition"], "gold": it["gold"], "blind_letter": bl.get("letter"),
                    "blind_correct": bl.get("letter") == it["gold"], "n_root_turns": r["n_turns"] + 1,
                    "teacher": r["model"], "source_arm": "rlm_blindfirst"}
            f.write(json.dumps({"messages": msgs, "meta": meta}) + "\n")
            by[it["condition"]] += 1
            by_blind["blind_right" if meta["blind_correct"] else "blind_wrong"] += 1
    n = sum(by.values())
    print(f"{n} transcripts -> {out}\n  {cnt}\n  by condition {by}\n  by blind reading {by_blind}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("build")
    p.add_argument("--src", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("run")
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--arm", choices=ARMS, required=True)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--budget-usd", type=float, default=0.0)
    p.add_argument("--limit", type=int, default=None, help="random subset of perturbations (seed 1), smoke test")
    p.add_argument("--n", type=int, default=1)
    p.add_argument("--max-tokens", type=int, default=16000)
    p.add_argument("--max-model-len", type=int, default=40960)
    p.add_argument("--workers", type=int, default=8, help="questions in parallel")
    p.add_argument("--concurrency", type=int, default=8, help="API requests in flight")
    p.add_argument("--timeout", type=float, default=600)
    p.add_argument("--provider", default="PrimeIntellect")
    p.add_argument("--base-url", default=None, help="local OpenAI-compatible server (vLLM); no cost")
    p.add_argument("--invoke-shim", action="store_true",
                   help="F10 Sonnet: also run <invoke name=\"repl\"> markup in turns with no ```repl block")
    p.add_argument("--invoke-stop", action="store_true",
                   help="F10 Sonnet: root turns stop at </invoke> (Sonnet otherwise repeats empty invoke markup to max_tokens)")
    p.add_argument("--no-prefill", action="store_true",
                   help="F10 Sonnet: send rlms's max-iterations fallback message as a user turn (assistant prefill is a 400)")
    p = sub.add_parser("judge")
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--budget-usd", type=float, default=1.0)
    p.add_argument("--skip-cells", action="store_true", help="only sub-call / blind-reading prompts (cheap)")
    p = sub.add_parser("score")
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--pilot", type=Path, required=True)
    p.add_argument("--bench", type=Path, required=True)
    p = sub.add_parser("figure")
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--fig", type=Path, default=Path("benchmark/figures"))
    p = sub.add_parser("score-f10", help="F10: rlm_redact / rlm_blindfirst vs F9's arms (gpt-oss)")
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--f9", type=Path, required=True)
    p.add_argument("--pilot", type=Path, required=True)
    p.add_argument("--bench", type=Path, required=True)
    p = sub.add_parser("figure-f10")
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--fig", type=Path, default=Path("benchmark/figures"))
    p = sub.add_parser("distill", help="F10: SFT transcripts with the blind call as the root's own first cell")
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--out", type=Path, default=None)
    p = sub.add_parser("excerpt")
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--arm", required=True)
    p.add_argument("--sample", type=int, default=0)
    p.add_argument("--compact", action="store_true")
    p.add_argument("ids", nargs="+")
    a = ap.parse_args(argv)
    if a.cmd == "build":
        build(a.src, a.out)
    elif a.cmd == "run":
        if a.base_url is None and a.budget_usd <= 0:
            raise SystemExit("--budget-usd is required for API runs")
        if a.base_url is not None:
            a.budget_usd = float("inf")
        run(a)
    elif a.cmd == "judge":
        asyncio.run(judge_async(a))
    elif a.cmd == "score":
        score(a.run, a.pilot, a.bench)
    elif a.cmd == "figure":
        figure(a.run, a.fig)
    elif a.cmd == "score-f10":
        score_f10(a.run, a.f9, a.pilot, a.bench)
    elif a.cmd == "figure-f10":
        figure_f10(a.run, a.fig)
    elif a.cmd == "distill":
        distill(a.run, a.out)
    else:
        print("\n\n".join(excerpt(a.run, i, a.model, a.arm, a.sample, compact=a.compact) for i in a.ids))


if __name__ == "__main__":
    main()
