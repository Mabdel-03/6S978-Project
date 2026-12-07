"""GX-b: the additive split extension never moves an existing assignment (DR-031 §5).

Core units are split with the core ``build_all``; new units are then added with ``extend_profile``. Checked: no core
node is ever (re)assigned; a new unit in a group that already holds core units inherits their partition; a new unit
bridging groups that sit in different partitions is excluded; a group of new units only gets exactly the partition
a full rebuild would give it; the union passes T-L01 and the target audits; and (the reason the extension exists) a
full rebuild over core ∪ new units can move core assignments.
"""

from __future__ import annotations

import copy

from perturb_eval.data.gx_extend import (EXCLUDED_BRIDGE, audit_union, d08_guide_id, d09_parent_guide_id,
                                         extend_profile)
from perturb_eval.data.lineage import LineageGraph
from perturb_eval.splits.assign import Unit, partition_for, salted_u
from perturb_eval.splits.build import build_all

CFG = {"fractions": {"train": 0.70, "dev": 0.15, "test": 0.15}, "harden_soft": ["near_replicate_screen"],
       "profiles": {
           "G01": {"name": "pair", "kind": "grouped_hash", "salt": "t/G01"},
           "G02": {"name": "target", "kind": "grouped_hash", "by_target": True, "use_target_identity": True,
                   "salt": "t/G02"},
           "G04": {"name": "context", "kind": "leave_group_out", "axis": "cell_line", "held_out": ["K562"],
                   "salt": "t/G04"},
           "G05": {"name": "target_context", "kind": "crossed", "target_profile": "G02", "context_profile": "G04"},
           "G06": {"name": "combination", "kind": "combination", "sources": ["DA"], "singles_salt": "t/G06/s",
                   "combos_salt": "t/G06/c"},
           "G08i": {"name": "dose", "kind": "dose_fold", "sources": ["DC"], "test_doses": ["100nM"],
                    "fold": "interpolation"}}}
EXT = {"profiles": {"G08i": {"test_doses": {"DN": ["500nM"]}}, "G06": {"extra_files": {"DN": ["combo"]}}}}


def u(src, stem, key, line, targets, modality="crispri", dose=None, compound=None):
    return Unit(node=f"cond:{src}:{stem}:ctx{line}:{key}", source_id=src, targets=tuple(targets), modality=modality,
                cell_line=line, dose=dose, compound=compound)


def _core():
    core = [u("DA", "s", f"crispri:HGNC:{i}", "K562" if i % 3 else "RPE1", [f"HGNC:{i}"]) for i in range(1, 60)]
    core += [u("DA", "s", f"crispri:HGNC:{i}+HGNC:{i + 1}", "K562", [f"HGNC:{i}", f"HGNC:{i + 1}"])
             for i in range(1, 20, 2)]
    core += [u("DC", "c", f"chemical:compound:X{i}@{d}", "A549", [f"compound:X{i}"], "chemical", d, f"compound:X{i}")
             for i in range(5) for d in ("10nM", "100nM", "1000nM")]
    return core


def _graphs(units):
    mat = LineageGraph()
    for x in units:
        mat.add(x.node, kind="condition", context_key=f"cell_line={x.cell_line}")
    tgt = LineageGraph()
    for t in sorted({t for x in units for t in x.targets}):
        tgt.add(f"tgt:{t}")
    return mat, tgt


def _core_split():
    core = _core()
    mat, tgt = _graphs(core)
    return core, mat, tgt, build_all(core, mat, tgt, None, CFG)


def test_guide_normalizers():
    assert d08_guide_id("DBR1_+_137893562.23-P1P2_posB") == "DBR1_+_137893562.23-P1P2"
    assert d08_guide_id("NegCtrl4_posA") is None
    assert d09_parent_guide_id("TUBB_TUBB_+_30688126.23-P1_00") == "TUBB_+_30688126.23-P1"
    assert d09_parent_guide_id("GNB2L1_GNB2L1_+_180670873.23-P1P2_13") is None
    assert d09_parent_guide_id("neg_ctrl_non-targeting_00028") is None


def _picks(core_out, prof, want):
    a = core_out[prof]["assignment"]
    return [n for n, p in sorted(a.items()) if p == want and "+" not in n and ":DA:" in n]


def _pick(core_out, prof, want):
    return _picks(core_out, prof, want)[0]


def test_extension_never_moves_core_and_follows_the_rules():
    core, mat, tgt, core_out = _core_split()
    frozen = copy.deepcopy(core_out)
    tr_nodes = _picks(core_out, "G02", "train")
    tr_node = tr_nodes[0]
    # the hard-linked core arm is K562 like the new arm: material components never span cell lines (T-L01)
    tr_other = next(n for n in reversed(tr_nodes) if "ctxK562" in n and n != tr_node)
    te_node = _pick(core_out, "G02", "test")
    tr_t = next(x for x in core if x.node == tr_node).targets[0]
    te_t = next(x for x in core if x.node == te_node).targets[0]
    tr2_t = next(x for x in core if x.node == tr_other).targets[0]
    assert len({tr_t, te_t, tr2_t}) == 3
    new = [
        u("DN", "s", f"crispri:{tr2_t}#g1", "K562", [tr2_t]),                     # shares a train target
        u("DN", "combo", f"crispri:{tr_t}+{te_t}", "K562", [tr_t, te_t]),        # bridges train and test targets
        u("DN", "s", "crispri:HGNC:900", "HEPG2", ["HGNC:900"]),                  # new target only
        u("DN", "s", "crispri:HGNC:901", "HEPG2", ["HGNC:901"]),
        u("DN", "t", "chemical:compound:X1@500nM", "MCF7", ["compound:X1"], "chemical", "500nM", "compound:X1"),
        u("DN", "t", "chemical:compound:X1@50nM", "MCF7", ["compound:X1"], "chemical", "50nM", "compound:X1"),
    ]
    allu = core + new
    mat2, tgt2 = _graphs(allu)
    # a hard material link from a new arm to a core arm (shared guide reagent): G01 must inherit
    mat2.link(new[0].node, tr_other, "hard", "shared_guide_reagent")
    done: dict = {}
    recs = {}
    for pid, prof in CFG["profiles"].items():
        rec = extend_profile(pid, prof, frozen[pid], core, new, mat2, tgt2, None, CFG, EXT, done)
        recs[pid] = rec
        new_nodes = {x.node for x in new}
        assert set(rec["assignment_new"]) <= new_nodes, pid  # never a core node
        done[pid] = {**frozen[pid]["assignment"], **rec["assignment_new"]}
        aud = audit_union(pid, prof, frozen[pid]["assignment"], rec["assignment_new"], allu, mat2, tgt2,
                          set(CFG["harden_soft"]))
        assert all(not v for v in aud.values()), (pid, aud)
    assert frozen == core_out  # core records untouched
    g02 = recs["G02"]["assignment_new"]
    assert g02[new[0].node] == "train"                       # inherited from the shared target's group
    assert g02[new[1].node] == EXCLUDED_BRIDGE               # bridges a train and a test target group
    # the bridge excludes only new units of its own (merged) group, never a core node
    for x in new[2:4]:                                        # new-only groups: the rule a rebuild would apply
        assert g02[x.node] == partition_for(salted_u("t/G02", x.targets[0]), CFG["fractions"])
    assert recs["G01"]["assignment_new"][new[0].node] == core_out["G01"]["assignment"][tr_other]
    g04 = recs["G04"]["assignment_new"]
    assert g04[new[0].node] == "test" and g04[new[2].node] in ("train", "dev")
    assert recs["G08i"]["assignment_new"] == {new[4].node: "test", new[5].node: "train"}
    assert new[1].node in recs["G06"]["assignment_new"]       # extra file joins the combination profile


def test_full_rebuild_can_move_core_assignments():
    """Why the extension is additive: re-running build_all over core ∪ new moves existing nodes when a new unit
    bridges groups (here a combination joining a train and a test target)."""
    core, mat, tgt, core_out = _core_split()
    tr_node, te_node = _pick(core_out, "G02", "train"), _pick(core_out, "G02", "test")
    tr_t = next(x for x in core if x.node == tr_node).targets[0]
    te_t = next(x for x in core if x.node == te_node).targets[0]
    new = [u("DN", "combo", f"crispri:{tr_t}+{te_t}", "K562", [tr_t, te_t])]
    allu = core + new
    mat2, tgt2 = _graphs(allu)
    rebuilt = build_all(allu, mat2, tgt2, None, CFG)
    moved = [n for n, p in core_out["G02"]["assignment"].items() if rebuilt["G02"]["assignment"][n] != p]
    assert moved  # a rebuild would move at least one existing assignment; extend_profile never does
    rec = extend_profile("G02", CFG["profiles"]["G02"], core_out["G02"], core, new, mat2, tgt2, None, CFG, EXT, {})
    assert rec["assignment_new"] == {new[0].node: EXCLUDED_BRIDGE}
