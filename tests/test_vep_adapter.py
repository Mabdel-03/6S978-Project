"""VEP family: source parsing, geometry, manifest roles, Harbor task isolation (mirrors test_adapter_isolation)."""
import collections
import json
import re
import shutil
from pathlib import Path

import pytest

from dnaharness.adapters.vep import adapter as A
from dnaharness.data.vep import sources as S

_REPO = Path(__file__).resolve().parents[1]
_REAL_ROOT = re.search(r"^root:\s*(\S+)", (_REPO / "configs" / "paths.yaml").read_text(), re.M).group(1)


# ------------------------------------------------------------------------------------- unit tests

def _flank(n, seed=0):
    import random
    r = random.Random(seed)
    return "".join(r.choice("ACGT") for _ in range(n))


@pytest.mark.parametrize("edit,kind,dlen,fs", [
    (lambda L, R: (L + "ACG" + R, L + R + "TTT"), "del", -3, False),     # deletion of 3 (window refilled at 3' end)
    (lambda L, R: (L + "A" + R, L + R + "G"), "del", -1, True),
    (lambda L, R: (L + R + "GG", L + "TC" + R), "ins", 2, True),
    (lambda L, R: (L + "AC" + R, L + "GTT" + R[:-1]), "delins", 1, True),
])
def test_geometry_recovers_indels(edit, kind, dlen, fs):
    L, R = _flank(100, 1), "G" + _flank(300, 2)       # 3' flank starts with a base no edit begins with
    ref, var = edit(L, R)
    n = min(len(ref), len(var))
    g = S.geometry(ref[:n], var[:n])
    assert (g["kind"], g["dlen"], g["frameshift"], g["start"]) == (kind, dlen, fs, 100)


def test_geometry_snv_and_texts():
    L, R = _flank(50, 3), _flank(80, 4)
    b = "C" if R[0] != "C" else "G"
    g = S.geometry(L + R, L + b + R[1:])
    assert g["kind"] == "snv" and S.geom_class(g) == "snv"
    g = {"kind": "del", "del_len": 1, "ins_len": 0, "frameshift": True}
    assert S.geom_text(g) == "a 1-bp deletion causing a frameshift"


def test_parse_question():
    q = "A genetic variant on chromosome 1, position 1041678, affects the gene AGRN (agrin). Is it pathogenic?"
    assert S.parse_question(q) == {"chrom": "1", "pos": 1041678, "gene": "AGRN"}
    assert S.parse_question("Mutation on chromosome X at position 12 in FH is ...")["gene"] == "FH"


def test_templates_fixed_and_conditions_parsed():
    row = {"gene": "BRCA2", "chrom": "13", "geom_text": "a 1-bp deletion causing a frameshift"}
    assert A.question(row, "chr") == "A variant on chromosome 13. Is this variant benign or pathogenic?"
    assert "BRCA2" in A.question(row, "gene") and "BRCA2" not in A.question(row, "geom")
    assert A.parse_conditions(["wt:chr", "no_dna:geom"]) == [("wt", "chr"), ("no_dna", "geom")]
    with pytest.raises(ValueError):
        A.parse_conditions(["wt"])
    with pytest.raises(ValueError):
        A.parse_conditions(["mystery:chr"])


def test_scramble_preserves_composition_and_inputs_whitelist():
    s = _flank(2048, 5)
    sc = A._scramble(s, "row|ref")
    assert sorted(s) == sorted(sc) and s != sc and sc == A._scramble(s, "row|ref")
    handles, seqs = {}, {}
    for itf in A.INTERFACES:
        inp = A.build_inputs("Q?", [s, sc], itf, "e" * 12, "k" * 32, handles, seqs)
        assert inp["task_kind"] == "vep" and set(inp) <= A.ALLOWED_KEYS[itf]
        assert not {"geom_class", "geom_text", "label", "gene"} & set(inp)
    assert A.build_inputs("Q?", [], "native", "e" * 12, "k", {}, {}) == {"question": "Q?", "task_kind": "vep"}


# ------------------------------------------------------------------------- manifest + tasks (real data)

@pytest.fixture(scope="module")
def vep_built():
    src = Path(_REAL_ROOT) / "reference" / "vep"
    if not (src / "indel").exists():
        pytest.skip("pinned VEP reference files not downloaded (python -m dnaharness.data.vep.sources --fetch)")
    from dnaharness import config
    from dnaharness.data.vep import build as B
    dst = S.ref_dir()
    if not dst.exists():
        shutil.copytree(src, dst)
    summary = B.build()
    A.run("vep-smoke", A.INTERFACES, A.parse_conditions(["wt:chr", "no_dna:chr", "revert_ref:gene", "no_dna:geom"]))
    A.run("vep-indel", ("raw", "native"), A.parse_conditions(["wt:chr", "scramble:chr", "swap_geom:chr"]), limit=40)
    return summary, B.load_manifest(), config.path("datasets")


def test_manifest_roles_disjoint(vep_built):
    summary, man, _ = vep_built
    ind, br = man[man.source == "indel"], man[man.source == "brca1"]
    assert (ind.role == "eval").sum() == 873 and len(br) == 3893
    ev, tp, dv = (ind[ind.role == r] for r in ("eval", "train_pool", "dev"))
    assert not set(ev.gene) & set(tp.gene) and not set(ev.gene) & set(dv.gene) and not set(dv.gene) & set(tp.gene)
    for c, t in tp.groupby("chrom"):                  # no train variant within 4 kb of an eval variant
        e = ev[ev.chrom == c].pos.to_numpy()
        if len(e):
            assert min(abs(p - e).min() for p in t.pos.to_numpy()) > 4000
    exps = {r: set(br[br.role == r].experiment) for r in ("eval", "dev", "train_pool")}
    assert not exps["eval"] & exps["train_pool"] and not exps["eval"] & exps["dev"]
    assert set(man.label) == {"benign", "pathogenic"}
    assert summary["harness_subset"] == {"brca1": 300, "indel": 300}


def test_tasks_isolated_and_well_formed(vep_built):
    _, man, datasets = vep_built
    label = dict(zip(man.row_id, man.label))
    for fam in ("vep-smoke", "vep-indel"):
        meta = datasets / fam / "_meta"
        index = {json.loads(l)["task_name"]: json.loads(l) for l in (meta / "index.jsonl").read_text().splitlines()}
        handles = json.loads((meta / "handles.json").read_text())
        seqs = {json.loads(l)["sha"]: json.loads(l)["seq"] for l in (meta / "sequences.jsonl").read_text().splitlines()}
        n = 0
        for tdir in (datasets / fam).glob("*-*-*/vep-*"):
            m = index[tdir.name]
            assert m["task"] == "vep" and "label" not in m and m["gold"]["answer"] == label[m["row_id"]]
            inputs = json.loads((tdir / "environment" / "inputs.json").read_text())
            assert set(inputs) <= A.ALLOWED_KEYS[m["interface"]]
            assert sorted(p.name for p in (tdir / "environment").iterdir()) == ["inputs.json"]
            assert sorted(p.name for p in (tdir / "tests").iterdir()) == ["gold.json", "score.py", "scoring.py", "test.sh"]
            # agent-visible text = fixed template + declared fields; the row id never appears anywhere visible
            visible = (tdir / "instruction.md").read_text() + json.dumps(inputs) + (tdir / "task.toml").read_text() + tdir.name
            assert m["row_id"] not in visible and m["condition"] not in tdir.name
            if m["dna_condition"] == "no_dna":
                assert set(inputs) == {"question", "task_kind"}
            if "reference_sequence" in inputs and m["dna_condition"] == "wt":
                r, v = inputs["reference_sequence"], inputs["variant_sequence"]
                assert len(r) == len(v) == 2048 and r[:1024] == v[:1024] and r[1024] != v[1024]
            if m["dna_condition"] == "scramble" and "reference_sequence" in inputs:
                assert sorted(inputs["reference_sequence"]) == sorted(seqs.get(m["dna_shas"][0], inputs["reference_sequence"]))
            if m["dna_condition"] == "swap_geom":
                assert m["donor_label"] != m["gold"]["answer"]
            for h in (inputs.get("dna_handles") or {}).values():
                assert h in handles and handles[h] in seqs
            n += 1
        assert n > 0
    # same sequence in different episodes -> different handles
    by_sha = collections.defaultdict(list)
    for h, sha in json.loads((datasets / "vep-smoke" / "_meta" / "handles.json").read_text()).items():
        by_sha[sha].append(h)
    assert any(len(v) > 1 for v in by_sha.values())


def test_panels_cover_eval_once_and_are_isolated(vep_built):
    from dnaharness.adapters.vep import panel as P
    _, man, datasets = vep_built
    info = P.run("vep-panel-brca1", P.INTERFACES, ["wt", "revert_ref"])
    assert info["panels"] == 50 and info["variants"] == 1198 and info["sizes"][0] >= 23 and info["sizes"][1] <= 25
    meta = datasets / "vep-panel-brca1" / "_meta"
    index = {json.loads(l)["task_name"]: json.loads(l) for l in (meta / "index.jsonl").read_text().splitlines()}
    handles = json.loads((meta / "handles.json").read_text())
    ev = man[(man.source == "brca1") & (man.role == "eval")]
    label, exon = dict(zip(ev.row_id, ev.label)), dict(zip(ev.row_id, ev.experiment))
    wt = [m for m in index.values() if m["dataset"] == "raw-wt-chr"]
    rows = [v["row_id"] for m in wt for v in m["variants"].values()]
    assert len(rows) == len(set(rows)) == 1198 and set(rows) == set(ev.row_id)
    n = 0
    for tdir in (datasets / "vep-panel-brca1").glob("*-*-*/vpn-*"):
        m = index[tdir.name]
        vm = m["variants"]
        assert len({exon[v["row_id"]] for v in vm.values()}) == 1                     # one exon per panel
        assert m["gold"]["pathogenic"] == [k for k in m["gold"]["ids"] if label[vm[k]["row_id"]] == "pathogenic"]
        inputs = json.loads((tdir / "environment" / "inputs.json").read_text())
        assert set(inputs) <= P.INPUT_KEYS and inputs["task_kind"] == "vep_panel"
        assert [v["id"] for v in inputs["variants"]] == m["gold"]["ids"]
        visible = (tdir / "instruction.md").read_text() + json.dumps(inputs) + (tdir / "task.toml").read_text()
        assert not any(v["row_id"] in visible for v in vm.values())
        assert not {"pathogenic\"", "benign\"", "Missense", "Nonsense", "Synonymous"} & {w for w in visible.split()}
        for v in inputs["variants"]:
            assert set(v) <= P.VARIANT_KEYS[m["interface"]]
            if m["dna_condition"] == "revert_ref":
                assert v["variant_sequence"] == v["reference_sequence"]
            else:
                assert v["variant_sequence"] != v["reference_sequence"]
            for h in (v.get("dna_handles") or {}).values():
                assert h in handles
        assert sorted(p.name for p in (tdir / "tests").iterdir()) == ["gold.json", "score.py", "scoring.py", "test.sh"]
        n += 1
    assert n == 200


def test_indel_and_train_panels_cover_their_rows_once(vep_built):
    """Recursion study families: indel panels group one chromosome each and cover the eval rows exactly once;
    train panels / single-variant train tasks come only from train_pool rows (class-balanced where sampled)."""
    from dnaharness.adapters.vep import panel as P
    _, man, datasets = vep_built
    info = P.run("vep-panel-indel", ("raw", "native_raw"), ["wt"])
    ev = man[(man.source == "indel") & (man.role == "eval")]
    assert info["variants"] == 873 and info["sizes"][1] <= 36
    index = [json.loads(l) for l in (datasets / "vep-panel-indel" / "_meta" / "index.jsonl").read_text().splitlines()]
    raw = [m for m in index if m["interface"] == "raw"]
    rows = [v["row_id"] for m in raw for v in m["variants"].values()]
    assert len(rows) == len(set(rows)) == 873 and set(rows) == set(ev.row_id)
    chrom = dict(zip(ev.row_id, ev.chrom))
    for m in raw:
        assert len({chrom[v["row_id"]] for v in m["variants"].values()}) == 1
        assert m["panel_id"].startswith("indel-chr") and m["source"] == "indel"
    q = json.loads(next((datasets / "vep-panel-indel").glob("raw-wt-chr/vpn-*/environment/inputs.json")).read_text())
    assert "from chromosome" in q["question"] and "one region" not in q["question"]

    tr = P.run("vep-panel-indel-train", ("raw",), ["wt"])
    idx = [json.loads(l) for l in (datasets / "vep-panel-indel-train" / "_meta" / "index.jsonl").read_text().splitlines()]
    trows = [v for m in idx for v in m["variants"].values()]
    role = dict(zip(man.row_id, man.role))
    assert tr["variants"] == 2400 and {role[v["row_id"]] for v in trows} == {"train_pool"}
    assert collections.Counter(v["label"] for v in trows) == {"benign": 1200, "pathogenic": 1200}
    assert not {m["task_name"] for m in idx} & {m["task_name"] for m in index}           # no task-name collisions

    A.run("vep-brca1-train", ("raw", "native_raw"), A.parse_conditions(["wt:chr"]))
    sv = [json.loads(l) for l in (datasets / "vep-brca1-train" / "_meta" / "index.jsonl").read_text().splitlines()]
    assert len(sv) == 800 and {role[m["row_id"]] for m in sv} == {"train_pool"}
    assert collections.Counter(m["gold"]["answer"] for m in sv if m["interface"] == "raw") == {"benign": 200, "pathogenic": 200}
