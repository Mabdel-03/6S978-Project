"""RegMechReleaseWriter: immutable, content-addressed Harbor releases (spec 12, REQ-HARBOR-001..009).

    <datasets>/bm-<family>/<release>/
        release_manifest.json                     written LAST (merkle over every other file)
        _meta/index.jsonl                         task_name -> gold + private meta          (HOST ONLY)
        _meta/payload.jsonl                       handle -> {sha, construct_id, task_name}   (HOST ONLY)
        _meta/handles.json                        handle -> sha256(sequence)  (gateway)
        _meta/sequences.jsonl                     {"sha","seq"} for native-shown inserts (Evo2 cache input)
        _meta/task_manifest.jsonl                 per-task hashes (instruction, inputs, gold, scorer, render)
        _meta/visibility_manifest.jsonl           per-task visible / hidden measured cells
        _shared/                                  verifier files hard-linked into every task
        <condition>/bm-regmech-<hmac12>/{task.toml, instruction.md, environment/inputs.json,
                                         tests/{test.sh, score.py, regmech_scoring.py, gold.json},
                                         solution/solve.sh}

Building: staging dir + O_EXCL lock -> per-task validation (allowlist, render, slots, visibility/affine audit,
oracle reward 1.0 on the host) -> _meta -> manifest -> atomic rename. Rebuilding identical content is a no-op;
different content under an existing release name raises ReleaseConflictError (CLI exit 3).
Names: task_name equals TaskWriter's formula for family "regmech" (item ids carry the release);
episode_id = "ep_" + hmac16(release|item|condition). public_content_sha256 is secret-independent.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional

from dnaharness import config
from dnaharness.adapters.common import hmac_hex, make_handle, seq_sha, sif_path, write_task_toml

from .contracts import HANDLE_RE, ContractError, canonical_json, validate_public_input
from .episodes import STATE_ORDER, Episode, oracle_answer
from .render import PROMPT_VERSION, check_instruction, instruction_for, render_messages
from . import scoring
from .targets import affine_reconstructable

SCORING_SRC = Path(scoring.__file__)
SCORE_PY = '''"""RegMech verifier (stdlib only, run as python3 -I -B). The host collector recomputes the same record from the
same bytes; prediction.json must match it byte-for-byte."""
import hashlib
import importlib.util
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("regmech_scoring", os.path.join(HERE, "regmech_scoring.py"))
S = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(S)


def _sha(path):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


with open(os.path.join(HERE, "gold.json"), "rb") as fh:
    gold = json.loads(fh.read().decode("utf-8"))
p = "/logs/agent/answer.txt"
ans = None
if os.path.exists(p):
    with open(p, "rb") as fh:
        ans = fh.read()
rec = S.score_record(ans, gold)
rec["answer_sha256"] = hashlib.sha256(ans).hexdigest() if ans is not None else None
rec["gold_sha256"] = _sha(os.path.join(HERE, "gold.json"))
rec["scorer_sha256"] = _sha(os.path.join(HERE, "regmech_scoring.py"))
os.makedirs("/logs/verifier", exist_ok=True)
with open("/logs/verifier/reward.json", "w") as fh:
    json.dump(S.reward_fields(rec), fh, sort_keys=True, allow_nan=False)
with open("/logs/verifier/prediction.json", "w") as fh:
    fh.write(S.canonical(rec))
print(json.dumps(S.reward_fields(rec), sort_keys=True))
'''
TEST_SH = """#!/bin/bash
# RegMech verifier: deterministic, stdlib only. Host rescoring reproduces prediction.json from the same bytes.
exec /usr/bin/python3 -I -B /tests/score.py
"""
RESERVED_INDEX_KEYS = {"task_name", "episode_id", "task", "family", "release", "item_id", "query_id", "condition",
                       "dataset", "track", "gold", "meta", "split"}
MANIFEST = "release_manifest.json"


class ReleaseConflictError(RuntimeError):
    pass


def dataset_root(family: str) -> Path:
    return Path(config.path("datasets")) / f"bm-{family}"


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def merkle(root: Path, exclude=(MANIFEST,)) -> str:
    """sha256 over sorted (relative path, file sha256) of every regular file under root except `exclude`."""
    h = hashlib.sha256()
    files = sorted(p for p in _regular_files(root) if p.relative_to(root).as_posix() not in exclude)
    with ThreadPoolExecutor(max_workers=_io_workers()) as ex:      # file reads are NFS-latency bound; order kept
        shas = list(ex.map(sha256_file, files))
    for p, sha in zip(files, shas):
        h.update(p.relative_to(root).as_posix().encode() + b"\0" + sha.encode() + b"\n")
    return h.hexdigest()


def _io_workers() -> int:
    return max(1, int(os.environ.get("REGMECH_IO_WORKERS", "32")))


def _regular_files(root: Path) -> List[Path]:
    """The set `[p for p in root.rglob("*") if p.is_file()]`, listed with os.scandir (no per-file stat for regular
    files) and one thread per top-level directory: like rglob, symlinked directories are not descended, and like
    is_file(), a symlink counts iff its target is a regular file."""
    def walk(d: str) -> List[str]:
        out, stack = [], [d]
        while stack:
            with os.scandir(stack.pop()) as it:
                for e in it:
                    if e.is_dir(follow_symlinks=False):
                        stack.append(e.path)
                    elif e.is_file():
                        out.append(e.path)
        return out
    files, dirs = [], []
    with os.scandir(root) as it:
        for e in it:
            if e.is_dir(follow_symlinks=False):
                dirs.append(e.path)
            elif e.is_file():
                files.append(e.path)
    with ThreadPoolExecutor(max_workers=_io_workers()) as ex:
        for sub in ex.map(walk, dirs):
            files.extend(sub)
    return [Path(f) for f in files]


def git_head() -> Optional[str]:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10,
                              cwd=Path(__file__).resolve().parent).stdout.strip() or None
    except Exception:
        return None


def solve_sh(answer: str) -> str:
    b64 = base64.b64encode(answer.encode("utf-8")).decode()
    return ("#!/bin/bash\nmkdir -p /logs/agent\n/usr/bin/python3 -I -c 'import base64,sys; "
            "open(\"/logs/agent/answer.txt\",\"wb\").write(base64.b64decode(sys.argv[1]))' " + b64 + "\n")


class RegMechReleaseWriter:
    def __init__(self, family: str, release: str, access: str, purpose: str, conditions: Dict[str, dict],
                 out_root: Optional[Path] = None, sif: Optional[str] = None, agent_timeout_sec: float = 1800.0,
                 memory_mb: int = 2048, provenance: Optional[dict] = None, key: Optional[str] = None):
        if purpose not in ("plumbing", "dev", "eval", "train"):
            raise ContractError(f"unknown release purpose {purpose}")
        self.family, self.release, self.access, self.purpose = family, release, access, purpose
        self.conditions = conditions
        self.parent = Path(out_root) if out_root else dataset_root(family)
        self.final = self.parent / release
        self.parent.mkdir(parents=True, exist_ok=True)
        self.lock = self.parent / f".{release}.lock"
        self.staging = self.parent / f".{release}.staging-{os.getpid()}"
        self.key = key or config.load_secrets(create=True)["handle_hmac_key"]
        self.sif = sif or sif_path()
        self.agent_timeout_sec, self.memory_mb = agent_timeout_sec, memory_mb
        self.provenance = provenance or {}
        self.index: List[dict] = []
        self.payload: Dict[str, dict] = {}
        self.handles: Dict[str, str] = {}
        self.seqs: Dict[str, str] = {}
        self.task_manifest: List[dict] = []
        self.visibility: List[dict] = []
        self.public_items: List[tuple] = []
        self.instructions: Dict[str, str] = {}
        self.names: set = set()
        self.counts: Dict[str, int] = {}
        self._fd = None

    # -------------------------------------------------------------------------------- lifecycle
    def __enter__(self):
        self._fd = os.open(self.lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        os.write(self._fd, str(os.getpid()).encode())
        if self.staging.exists():
            shutil.rmtree(self.staging)
        self.staging.mkdir(parents=True)
        (self.staging / "_meta").mkdir()
        sh = self.staging / "_shared"
        sh.mkdir()
        (sh / "test.sh").write_text(TEST_SH)
        (sh / "test.sh").chmod(0o755)
        (sh / "score.py").write_text(SCORE_PY)
        shutil.copyfile(SCORING_SRC, sh / "regmech_scoring.py")
        self.scorer_sha = sha256_file(sh / "regmech_scoring.py")
        return self

    def __exit__(self, et, ev, tb):
        try:
            if self.staging.exists():
                shutil.rmtree(self.staging, ignore_errors=True)
        finally:
            if self._fd is not None:
                os.close(self._fd)
                self._fd = None
            if self.lock.exists():
                self.lock.unlink()
        return False

    # -------------------------------------------------------------------------------- naming
    def task_name(self, item_id: str, condition: str) -> str:
        # identical to bm.harbor.TaskWriter.task_name for family "regmech"
        return f"bm-regmech-{hmac_hex(self.key, f'bm|regmech|{item_id}|{condition}', 12)}"

    def episode_id(self, item_id: str, condition: str) -> str:
        return "ep_" + hmac_hex(self.key, f"regmech|episode|{item_id}|{condition}", 16)

    def instruction(self, cid: str) -> str:
        if cid not in self.instructions:
            self.instructions[cid] = instruction_for(self.conditions[cid])
        return self.instructions[cid]

    # -------------------------------------------------------------------------------- add
    def add(self, ep: Episode) -> str:
        cid = ep.condition
        cond = self.conditions[cid]
        item = f"{self.release}|{ep.item_id}"
        name = self.task_name(item, cid)
        if name in self.names:
            raise ContractError(f"duplicate task {cid} {ep.item_id}")
        self.names.add(name)
        eid = self.episode_id(item, cid)
        inputs = json.loads(json.dumps(ep.inputs))
        gold = json.loads(json.dumps(ep.gold))
        inputs["episode_id"] = gold["episode_id"] = eid
        if "scorer" not in gold or gold["scorer"] != scoring.SCORER_ID:
            raise ContractError("gold must name the regmech_v1 scorer")
        if gold["answer_protocol"] != cond["answer_protocol"] or inputs["answer_protocol"] != cond["answer_protocol"]:
            raise ContractError("answer protocol mismatch between condition, inputs and gold")
        bad = set(ep.meta) & RESERVED_INDEX_KEYS
        if bad:
            raise ContractError(f"meta shadows reserved index keys {sorted(bad)}")
        # native handles
        handles_in_order = []
        for c in inputs.get("constructs", []):
            if "dna_handle" in c:
                if not ep.native:
                    raise ContractError("dna_handle in a non-native episode")
                seq = ep.sequences[c["construct_id"]]
                sha = seq_sha(seq)
                h = make_handle(self.key, eid, c["construct_id"], sha)
                c["dna_handle"] = h
                handles_in_order.append(h)
                self.handles[h] = sha
                self.seqs[sha] = seq
                self.payload[h] = {"handle": h, "sha": sha, "construct_id": c["construct_id"], "task_name": name,
                                   "condition": cid}
            if "dna" in c and c["dna"] != ep.sequences.get(c["construct_id"]):
                raise ContractError("raw dna differs from the episode's shown sequence")
        validate_public_input(inputs)
        instr = self.instruction(cid)
        check_instruction(instr)
        rendered = render_messages(instr, inputs, cond["representation"])
        if rendered.slot_handles != handles_in_order:
            raise ContractError(f"native slot order {rendered.slot_handles} != construct order {handles_in_order}")
        # visibility / affine audit
        vis = self._visibility(ep, name)
        # oracle self-check on the host
        ans = oracle_answer(gold)
        rec = scoring.score_record(ans.encode("utf-8"), gold)
        if rec["reward"] != 1.0 or rec["parse_status"] != "valid":
            raise ContractError(f"oracle answer does not reproduce gold ({cid} {ep.item_id}): "
                                f"{rec['parse_status']} {rec['reward']} {rec['details']}")
        # write the task
        tdir = self.staging / cid / name
        (tdir / "environment").mkdir(parents=True)
        inputs_bytes = json.dumps(inputs, sort_keys=True, indent=1, ensure_ascii=True, allow_nan=False).encode()
        gold_bytes = json.dumps(gold, sort_keys=True, ensure_ascii=True, allow_nan=False).encode()
        (tdir / "environment" / "inputs.json").write_bytes(inputs_bytes)
        (tdir / "instruction.md").write_text(instr)
        write_task_toml(tdir, name=name, description="bm-regmech (opaque episode)",
                        metadata={"benchmark": f"bm-{self.family}", "access": self.access, "release": self.release},
                        sif=self.sif, agent_timeout_sec=self.agent_timeout_sec, verifier_timeout_sec=120.0,
                        memory_mb=self.memory_mb)
        tests = tdir / "tests"
        tests.mkdir()
        for f in ("test.sh", "score.py", "regmech_scoring.py"):
            os.link(self.staging / "_shared" / f, tests / f)
        (tests / "gold.json").write_bytes(gold_bytes)
        sol = tdir / "solution"
        sol.mkdir()
        (sol / "solve.sh").write_text(solve_sh(ans))
        (sol / "solve.sh").chmod(0o755)
        # records
        row = {"task_name": name, "episode_id": eid, "task": f"bm-{self.family}", "family": self.family,
               "release": self.release, "item_id": item, "query_id": ep.query_id, "condition": cid, "dataset": cid,
               "track": ep.track, "split": ep.meta.get("family_split"), "gold": gold, "meta": ep.meta}
        self.index.append(row)
        self.task_manifest.append({
            "task_name": name, "condition": cid, "track": ep.track, "representation": cond["representation"],
            "answer_protocol": cond["answer_protocol"], "instruction_sha256": sha256_bytes(instr.encode()),
            "inputs_sha256": sha256_bytes(inputs_bytes), "gold_sha256": sha256_bytes(gold_bytes),
            "scorer_sha256": self.scorer_sha, "render_sha256": rendered.render_sha256, "n_slots": len(handles_in_order),
            "n_chars": rendered.n_chars, "oracle_reward": rec["reward"]})
        self.visibility.append(vis)
        pub = json.loads(inputs_bytes)
        pub["episode_id"] = "EPISODE"
        for c in pub.get("constructs", []):
            if "dna_handle" in c:
                c["dna_handle"] = seq_sha(ep.sequences[c["construct_id"]])
        self.public_items.append((cid, ep.item_id, sha256_bytes(instr.encode()), sha256_bytes(canonical_json(pub).encode())))
        self.counts[cid] = self.counts.get(cid, 0) + 1
        return name

    def _visibility(self, ep: Episode, name: str) -> dict:
        v = ep.meta.get("visibility") or {"visible": [], "hidden": []}
        visible = {tuple(x) for x in v["visible"]}
        hidden = [tuple(x) for x in v["hidden"]]
        for h in hidden:
            if h in visible:
                raise ContractError(f"hidden target cell {h} is visible in {ep.condition} {ep.item_id}")
        if ep.track.startswith("B_") and hidden:
            cells = sorted(visible | set(hidden))
            pos = {c: i for i, c in enumerate(cells)}
            rows = [[1 if i == pos[c] else 0 for i in range(len(cells))] for c in visible]
            for h in hidden:
                tgt = [1 if i == pos[h] else 0 for i in range(len(cells))]
                if rows and affine_reconstructable(rows, tgt):
                    raise ContractError(f"hidden target {h} reconstructable in {ep.condition} {ep.item_id}")
        return {"task_name": name, "condition": ep.condition, "visible": sorted(map(list, visible)),
                "hidden": sorted(map(list, hidden))}

    # -------------------------------------------------------------------------------- close
    def _write_jsonl(self, path: Path, rows: List[dict], key: str):
        with open(path, "w") as fh:
            for r in sorted(rows, key=lambda r: r[key]):
                fh.write(json.dumps(r, sort_keys=True, ensure_ascii=True, allow_nan=False) + "\n")

    def close(self) -> dict:
        meta = self.staging / "_meta"
        self._write_jsonl(meta / "index.jsonl", self.index, "task_name")
        self._write_jsonl(meta / "payload.jsonl", list(self.payload.values()), "handle")
        self._write_jsonl(meta / "task_manifest.jsonl", self.task_manifest, "task_name")
        self._write_jsonl(meta / "visibility_manifest.jsonl", self.visibility, "task_name")
        (meta / "handles.json").write_text(json.dumps(self.handles, sort_keys=True, indent=0))
        with open(meta / "sequences.jsonl", "w") as fh:
            for sha in sorted(self.seqs):
                fh.write(json.dumps({"sha": sha, "seq": self.seqs[sha]}) + "\n")
        self._check_consistency()
        mk = merkle(self.staging)
        pub = hashlib.sha256("\n".join("|".join(x) for x in sorted(self.public_items)).encode()).hexdigest()
        manifest = {
            "schema_version": "regmech.release.v1", "family": f"bm-{self.family}", "release": self.release,
            "purpose": self.purpose, "access": self.access, "prompt_version": PROMPT_VERSION,
            "scorer": {"id": scoring.SCORER_ID, "version": scoring.SCORER_VERSION, "sha256": self.scorer_sha},
            "conditions": {cid: {"n_tasks": n, **{k: self.conditions[cid][k] for k in
                                                   ("track", "representation", "profile", "answer_protocol")}}
                           for cid, n in sorted(self.counts.items())},
            "n_tasks": len(self.index), "n_handles": len(self.handles), "n_sequences": len(self.seqs),
            "merkle_sha256": mk, "public_content_sha256": pub, "sif": self.sif,
            "sif_sha256": self.provenance.get("sif_sha256"), "provenance": self.provenance,
            "code_version": git_head(), "frozen": False,
        }
        if self.final.exists():
            old = json.loads((self.final / MANIFEST).read_text()) if (self.final / MANIFEST).exists() else {}
            if old.get("merkle_sha256") == mk:
                return {"status": "noop", "release": str(self.final), "merkle_sha256": mk, "n_tasks": len(self.index)}
            raise ReleaseConflictError(f"{self.final} exists with different content "
                                       f"(merkle {old.get('merkle_sha256')} != {mk})")
        from .provenance import now_utc
        manifest["created_at_utc"] = now_utc()
        (self.staging / MANIFEST).write_text(json.dumps(manifest, sort_keys=True, indent=1))
        os.rename(self.staging, self.final)
        return {"status": "written", "release": str(self.final), "merkle_sha256": mk,
                "public_content_sha256": pub, "n_tasks": len(self.index), "conditions": self.counts}

    def _check_consistency(self):
        for h, p in self.payload.items():
            if self.handles.get(h) != p["sha"]:
                raise ContractError(f"payload/handles disagree for {h}")
        if set(self.handles) != set(self.payload):
            raise ContractError("handles.json and payload.jsonl cover different handles")
        if set(self.handles.values()) != set(self.seqs):
            raise ContractError("handles.json and sequences.jsonl cover different sequences")
        for sha, s in self.seqs.items():
            if seq_sha(s) != sha:
                raise ContractError(f"sequence sha mismatch {sha}")


def load_release(family: str, release: str, out_root: Optional[Path] = None) -> dict:
    root = (Path(out_root) if out_root else dataset_root(family)) / release
    man = json.loads((root / MANIFEST).read_text())
    return {"root": root, "manifest": man}


def verify_release(root: Path) -> dict:
    """Recompute the merkle and re-check every oracle on the host (T-HARBOR-01/08)."""
    man = json.loads((root / MANIFEST).read_text())
    mk = merkle(root)
    if mk != man["merkle_sha256"]:
        raise ReleaseConflictError(f"merkle mismatch: {mk} != {man['merkle_sha256']}")
    rows = [json.loads(line) for line in (root / "_meta" / "index.jsonl").read_text().splitlines()]

    def _gold(row: dict):
        try:
            return json.loads((root / row["condition"] / row["task_name"] / "tests" / "gold.json").read_text())
        except Exception as e:                  # noqa: BLE001 -- re-raised below in index order
            return e

    with ThreadPoolExecutor(max_workers=_io_workers()) as ex:
        golds = list(ex.map(_gold, rows))
    for row, gold in zip(rows, golds):          # same order and first error as the sequential check
        if isinstance(gold, Exception):
            raise gold
        if gold != row["gold"]:
            raise ContractError(f"gold.json differs from index for {row['task_name']}")
    return {"merkle_ok": True, "n_tasks": len(rows)}
