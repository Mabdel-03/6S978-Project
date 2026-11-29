"""Generated tasks: whitelisted inputs, no label anywhere agent-visible, valid Harbor task configs."""
import json
import tomllib
from pathlib import Path

import pytest

from dnaharness.adapters.kegg_dx import adapter as A

AGENT_VISIBLE = ("instruction.md", "environment")


@pytest.fixture(scope="module")
def tasks(manifest, tmp_path_factory):
    out = tmp_path_factory.mktemp("kdx")
    conds = ("wt", "no_dna", "scramble", "swap_pair")
    base = [i for i in A.INTERFACES if i not in A.SKILL_REGIME]
    A.run(out, interfaces=base, conditions=conds, limit=6)
    # stub skills table (real values need Evo2 on a GPU). The cv readouts deliberately name the GOLD label
    # so the test proves the label exemption covers only probe/neighbours, never the free regime.
    gold = dict(zip(manifest.row_id, manifest.label))
    table = {}
    for line in (out / "_meta" / "index.jsonl").read_text().splitlines():
        d = json.loads(line)
        if d["has_dna"]:
            free = {"variant_effect": {"delta_ll": -1.0}, "embedding_delta": {"peak": 1.0}}
            g = gold[d["row_id"]]
            table[f"{d['row_id']}|{d['condition']}"] = {
                "free": {"regime": "free", **free},
                **{r: {"regime": r, **free, "probe": [{"label": g, "p": 0.5}], "neighbors": [{"label": g, "sim": 0.9}]}
                   for r in ("cv", "cv_group")}}
    (out / "_meta" / "skills_table.json").write_text(json.dumps(table))
    A.run(out, interfaces=list(A.SKILL_REGIME), conditions=conds, limit=6)
    return out


@pytest.mark.network
def test_inputs_whitelist_and_no_labels(tasks, manifest):
    from dnaharness.data.kegg import label_vocabulary
    labels = [l.lower() for l in label_vocabulary()]
    index = {json.loads(l)["task_name"]: json.loads(l) for l in (tasks / "_meta" / "index.jsonl").read_text().splitlines()}
    n = 0
    for tdir in tasks.glob("*-*/kdx-*"):
        meta = index[tdir.name]
        inputs = json.loads((tdir / "environment" / "inputs.json").read_text())
        assert set(inputs) <= A.ALLOWED_KEYS[meta["interface"]]
        if meta["condition"] == "no_dna":
            if meta["interface"] in A.SKILL_REGIME:      # same tools as with DNA; they report "no DNA"
                assert set(inputs) == {"question", "dna_skills"} and set(inputs["dna_skills"]) <= {"regime", "hide"}
            else:
                assert set(inputs) == {"question"}
        cv_labels = []
        if "dna_skills" in inputs:
            sk = inputs["dna_skills"]
            assert sk["regime"] == A.SKILL_REGIME[meta["interface"]]
            # cv readouts are label-trained by design (held-out pair); they may name any closed-list label
            cv_labels = [x["label"] for k in ("probe", "neighbors") for x in sk.pop(k, [])]
            assert all(l.lower() in labels for l in cv_labels)
            assert sk["regime"].startswith("cv") or not cv_labels
            for f in A.SKILL_HIDE.get(meta["interface"], ()):      # ablated readouts are absent, not just hidden
                assert f not in inputs["dna_skills"]
        assert sorted(p.name for p in (tdir / "environment").iterdir()) == ["inputs.json"]
        # nothing agent-visible names the gold label unless the original question text already does --
        # apart from the closed answer list, which is the SAME text in every task (checked here)
        from dnaharness.runtime.prompts import LABEL_LIST
        instr = (tdir / "instruction.md").read_text()
        assert instr.count(LABEL_LIST) == 1
        visible = instr.replace(LABEL_LIST, "").lower() + json.dumps(inputs).lower()
        q = inputs["question"].lower()
        gold = meta["label"].lower()
        if gold not in q:
            assert gold not in visible, tdir
        # opaque names: no row id / condition / label in task name or toml metadata
        toml = tomllib.loads((tdir / "task.toml").read_text())
        blob = json.dumps(toml["metadata"]) + tdir.name
        assert meta["row_id"] not in blob and meta["condition"] not in blob and gold not in blob.lower()
        n += 1
    assert n > 0


@pytest.mark.network
def test_task_toml_validates_with_harbor(tasks):
    harbor = pytest.importorskip("harbor")
    from harbor.models.task.config import TaskConfig
    for tdir in list(tasks.glob("*-*/kdx-*"))[:20]:
        cfg = TaskConfig.model_validate(tomllib.loads((tdir / "task.toml").read_text()))
        assert cfg.environment.workdir == "/task"
        assert cfg.verifier.environment_mode.value == "shared"
        assert cfg.environment.docker_image.endswith(".sif")
        assert cfg.environment.env["NO_PROXY"].startswith("127.0.0.1")


@pytest.mark.network
def test_native_handles_unguessable_and_mapped(tasks):
    handles = json.loads((tasks / "_meta" / "handles.json").read_text())
    seqs = {json.loads(l)["sha"] for l in (tasks / "_meta" / "sequences.jsonl").read_text().splitlines()}
    for tdir in tasks.glob("native-wt/kdx-*"):
        inputs = json.loads((tdir / "environment" / "inputs.json").read_text())
        hs = inputs["dna_handles"]
        assert "reference_sequence" not in inputs
        for h in hs.values():
            assert h in handles and handles[h] in seqs
    # same sequence in different episodes -> different handles (no cross-episode reuse)
    by_sha = {}
    for h, sha in handles.items():
        by_sha.setdefault(sha, []).append(h)
    assert any(len(v) > 1 for v in by_sha.values())
