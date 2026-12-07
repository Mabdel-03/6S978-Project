"""T-HARBOR-01/03/04/05/08/09 + T-LEAK-01/04/06 on a synthetic build: release layout, idempotency/conflict, oracle
and nop through the real verifier bundle, handle/payload/sequence consistency, native slot policy against the
gateway's apply_handle_policy, renderer leak guards, matched wrong DNA and format_permuted invariance."""
import base64
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

from dnaharness.bm.regmech import scoring as S
from dnaharness.bm.regmech.contracts import HANDLE_RE, ContractError, dna_runs
from dnaharness.bm.regmech.episodes import STATE_ORDER, build_b_missing, match_wrong_dna, stratified_panel
from dnaharness.bm.regmech.harbor_export import (TEST_SH, RegMechReleaseWriter, ReleaseConflictError, merkle,
                                                 verify_release)
from dnaharness.bm.regmech.release import episodes_for
from dnaharness.bm.regmech.render import check_instruction, instruction_for, render_messages

REL = {"name": "t_v1", "tier": "smoke", "seed": 5, "b_split": "dev", "n_b_families": 3, "n_default": 2,
       "days": [0, 3], "conditions": "all"}


def build(tmp, synth, conditions, rel=REL, name="t_v1"):
    with RegMechReleaseWriter("regmech-test", name, "plumbing", "plumbing", conditions, out_root=tmp,
                              sif="/nonexistent/test.sif", provenance={"test": True}) as w:
        for ep in episodes_for(rel, conditions, synth):
            w.add(ep)
        return w.close()


@pytest.fixture(scope="module")
def release(tmp_path_factory, synth, conditions):
    tmp = tmp_path_factory.mktemp("rel")
    res = build(tmp, synth, conditions)
    return tmp / "t_v1", res


def index_rows(root):
    return [json.loads(x) for x in (root / "_meta" / "index.jsonl").read_text().splitlines()]


def test_every_non_c_condition_built(release, conditions):
    root, res = release
    assert res["status"] == "written"
    want = {c for c, v in conditions.items() if v["track"] != "C_grounded"}
    assert set(res["conditions"]) == want
    man = json.loads((root / "release_manifest.json").read_text())
    assert man["merkle_sha256"] == merkle(root) and man["n_tasks"] == res["n_tasks"]
    assert verify_release(root)["merkle_ok"]


def test_idempotent_and_conflict(release, synth, conditions):
    root, res = release
    again = build(root.parent, synth, conditions)
    assert again["status"] == "noop" and again["merkle_sha256"] == res["merkle_sha256"]
    with pytest.raises(ReleaseConflictError):
        build(root.parent, synth, conditions, rel={**REL, "seed": 6})
    assert not list(root.parent.glob(".t_v1.*"))           # lock and staging cleaned up


def test_task_layout_and_public_surface(release, conditions):
    root, _ = release
    for row in index_rows(root):
        t = root / row["condition"] / row["task_name"]
        assert sorted(p.name for p in (t / "environment").iterdir()) == ["inputs.json"]
        assert (t / "tests" / "test.sh").read_text() == TEST_SH
        assert "-I -B /tests/score.py" in TEST_SH
        instr = (t / "instruction.md").read_text()
        check_instruction(instr)
        assert instr == instruction_for(conditions[row["condition"]])
        inp = json.loads((t / "environment" / "inputs.json").read_text())
        assert inp["episode_id"] == row["episode_id"] == row["gold"]["episode_id"]
        assert re.fullmatch(r"ep_[0-9a-f]{16}", inp["episode_id"])
        assert re.fullmatch(r"bm-regmech-[0-9a-f]{12}", row["task_name"])
        text = json.dumps(inp)
        private = [row["meta"].get(k) for k in ("family_id", "component_id", "donor_family_id")]
        for bad in ["gold", "family_id", "component_id", "eligible", *[p for p in private if p]]:
            assert bad not in text, bad
        toml = (t / "task.toml").read_text()
        assert row["condition"] not in toml and "family" not in toml


def _oracle_bytes(task_dir: Path) -> bytes:
    b64 = (task_dir / "solution" / "solve.sh").read_text().strip().split()[-1]
    return base64.b64decode(b64)


def _run_verifier(task_dir: Path, logs: Path, answer):
    score = (task_dir / "tests" / "score.py").read_text().replace("/logs/", str(logs) + "/")
    work = logs / "tests"
    work.mkdir(parents=True)
    (work / "score.py").write_text(score)
    for f in ("regmech_scoring.py", "gold.json"):
        (work / f).write_bytes((task_dir / "tests" / f).read_bytes())
    if answer is not None:
        (logs / "agent").mkdir()
        (logs / "agent" / "answer.txt").write_bytes(answer)
    r = subprocess.run([sys.executable, "-I", "-B", str(work / "score.py")], capture_output=True, text=True,
                       timeout=60)
    assert r.returncode == 0, r.stderr
    return json.loads((logs / "verifier" / "reward.json").read_text())


def test_oracle_one_and_nop_zero_through_verifier(release, tmp_path):
    root, _ = release
    seen = set()
    for i, row in enumerate(index_rows(root)):
        if row["condition"] in seen:
            continue
        seen.add(row["condition"])
        t = root / row["condition"] / row["task_name"]
        r1 = _run_verifier(t, tmp_path / f"o{i}", _oracle_bytes(t))
        assert r1["reward"] == 1.0 and r1["valid_output"] == 1.0, row["condition"]
        r0 = _run_verifier(t, tmp_path / f"n{i}", None)
        assert r0["reward"] == 0.0 and r0["completed"] == 0.0


def test_handles_payload_sequences_agree(release):
    root, _ = release
    meta = root / "_meta"
    handles = json.loads((meta / "handles.json").read_text())
    seqs = {json.loads(x)["sha"]: json.loads(x)["seq"] for x in (meta / "sequences.jsonl").read_text().splitlines()}
    payload = [json.loads(x) for x in (meta / "payload.jsonl").read_text().splitlines()]
    assert {p["handle"] for p in payload} == set(handles)
    assert set(handles.values()) == set(seqs)
    n_native = 0
    for row in index_rows(root):
        inp = json.loads((root / row["condition"] / row["task_name"] / "environment" / "inputs.json").read_text())
        hs = HANDLE_RE.findall(json.dumps(inp))
        if row["meta"]["representation"] == "native":
            n_native += 1
            assert 1 <= len(hs) <= 4 and len(set(hs)) == len(hs)
            for c in inp["constructs"]:
                shown = row["gold"]["evidence"]["sequences"][c["construct_id"]]
                assert handles[c["dna_handle"]] == hashlib.sha256(shown.encode()).hexdigest()
        else:
            assert not hs
    assert n_native > 0


def test_native_slots_with_gateway_policy(release, conditions):
    from dnaharness.serving.native import apply_handle_policy
    root, _ = release
    handles = json.loads((root / "_meta" / "handles.json").read_text())
    for row in index_rows(root):
        if row["meta"]["representation"] != "native":
            continue
        t = root / row["condition"] / row["task_name"]
        inp = json.loads((t / "environment" / "inputs.json").read_text())
        rr = render_messages((t / "instruction.md").read_text(), inp, "native")
        res = apply_handle_policy(rr.messages, "direct", True, handles)
        assert res.n_resolved == len(rr.slot_handles) and res.n_neutralized == 0
        assert res.dna_shas == [handles[h] for h in rr.slot_handles]
        txt = apply_handle_policy(rr.messages, "direct", False, handles)       # text model: neutralized
        assert txt.n_resolved == 0 and txt.n_neutralized == len(rr.slot_handles)


def test_render_guards(synth, conditions):
    cond = conditions["b_missing_no_dna"]
    fid = stratified_panel(synth, "dev", None, 1)[0]
    ep = build_b_missing(cond, synth, fid, 3, 1, "dev")
    inp = dict(ep.inputs, episode_id="ep_0000000000000000")
    instr = instruction_for(cond)
    rr = render_messages(instr, inp, "none")
    assert not dna_runs(rr.messages[0]["content"], 20)
    with pytest.raises(ContractError):
        render_messages(instr, {**inp, "question": "ACGT" * 6}, "none")              # covert DNA channel
    with pytest.raises(ContractError):
        render_messages(instr, {**inp, "question": "<DNA:0123456789abcdef>"}, "none")
    with pytest.raises(ContractError):
        render_messages(instr + "<DNA:0123456789abcdef>", inp, "none")
    with pytest.raises(ContractError):
        render_messages(instr, {**inp, "gold": {}}, "none")
    nat = conditions["b_missing_native"]
    ep = build_b_missing(nat, synth, fid, 3, 1, "dev")
    inp = json.loads(json.dumps(ep.inputs))
    inp["episode_id"] = "ep_0000000000000000"
    for i, c in enumerate(inp["constructs"]):
        c["dna_handle"] = f"<DNA:{i:016x}>"
    render_messages(instruction_for(nat), inp, "native")
    inp["constructs"].append(dict(inp["constructs"][0], construct_id="c5", dna_handle="<DNA:00000000000000ff>"))
    with pytest.raises(ContractError):
        render_messages(instruction_for(nat), inp, "native")                       # 5 > 4 native occurrences


def test_wrong_dna_matching(synth, conditions):
    for fid in stratified_panel(synth, "dev", None, 1):
        did, info = match_wrong_dna(fid, synth, "dev", 1)
        if did is None:
            continue
        rf = synth.fd[synth.fd.family_id == fid].iloc[0]
        dfm = synth.fd[synth.fd.family_id == did].iloc[0]
        assert dfm["split"] == "dev" and dfm["component_id"] != rf["component_id"]
        assert synth.families.loc[did, "label_ordered"] == synth.families.loc[fid, "label_ordered"]
        ep = build_b_missing(conditions["b_missing_wrongdna_raw"], synth, fid, 3, 1, "dev")
        true = build_b_missing(conditions["b_missing_raw"], synth, fid, 3, 1, "dev")
        assert [o["value"] for o in ep.inputs["observations"]] == [o["value"] for o in true.inputs["observations"]]
        assert ep.sequences["c1"] == synth.families.loc[did, "insert_00"] != true.sequences["c1"]
        assert ep.gold["targets"] == true.gold["targets"] and ep.meta["donor_family_id"] == did


def test_format_permuted_invariance(synth, conditions):
    fid = stratified_panel(synth, "dev", None, 1)[0]
    p = build_b_missing(conditions["b_missing_permuted_raw"], synth, fid, 3, 1, "dev")
    c = build_b_missing(conditions["b_missing_raw"], synth, fid, 3, 1, "dev")
    assert sorted(o["value"] for o in p.inputs["observations"]) == sorted(o["value"] for o in c.inputs["observations"])
    by_state_p = {x["design_state"]: x["dna"] for x in p.inputs["constructs"]}
    by_state_c = {x["design_state"]: x["dna"] for x in c.inputs["constructs"]}
    assert by_state_p["00"] == by_state_c["00"] and by_state_p["11"] == by_state_c["11"]
    assert by_state_p["10"] == by_state_c["01"] and by_state_p["01"] == by_state_c["10"]     # A/B swapped
    assert {x["construct_id"] for x in p.inputs["constructs"]}.isdisjoint({"c1", "c2", "c3", "c4"})
    assert p.gold["targets"][0]["value"] == c.gold["targets"][0]["value"]
    assert p.gold["epsilon_measured_displayed_singles"] == pytest.approx(c.gold["epsilon_measured_displayed_singles"])


def test_task_name_matches_taskwriter(tmp_path, conditions):
    from dnaharness.bm.harbor import TaskWriter
    tw = TaskWriter("regmech", access="plumbing", out_dir=tmp_path / "tw")
    w = RegMechReleaseWriter("regmech-test", "x_v1", "plumbing", "plumbing", conditions, out_root=tmp_path / "o",
                             sif="/nonexistent.sif", key=tw.key)
    assert w.task_name("x_v1|f_1|d3", "b_missing_raw") == tw.task_name("x_v1|f_1|d3", "b_missing_raw")


def test_visibility_manifest_hides_targets(release):
    root, _ = release
    for line in (root / "_meta" / "visibility_manifest.jsonl").read_text().splitlines():
        v = json.loads(line)
        assert not ({tuple(x) for x in v["hidden"]} & {tuple(x) for x in v["visible"]})
