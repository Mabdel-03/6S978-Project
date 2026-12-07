"""Unit tests for the separately versioned perturbation benchmark extensions (`dnaharness.bench_ext`)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from dnaharness.bench_ext.grounding_audit import (
    audit_answer,
    classify_drug_stem,
    extract_prompt_genes,
    extract_signed_claims,
)
from dnaharness.bench_ext.controls import (
    REPHRASE_NEW,
    REPHRASE_OLD,
    build_rephrase_control,
    run_python_portable,
    shuffle_item_options,
)
from dnaharness.bench_ext.kd_enrichment import (
    load_clean_go_terms,
    rank_go_enrichments,
    transform_prompt_with_go,
)
from dnaharness.bench_ext.probes import (
    _add_conflict_line,
    build_conflict_probe,
    has_lexical_leak,
    parse_conflict_flag,
    score_conflict_probe,
)
from dnaharness.bench_ext.second_judge import cohen_kappa, compare_judges
from dnaharness.bench_ext.stratified import build_stratified
from dnaharness.bench_ext.verifier_arm import (
    audit_draft_answer,
    audit_retrieval_claims,
    inject_audit_block,
)
from dnaharness.bench_ext.verifier_mitig import (
    apply_claim_framing,
    audit_case_draft,
    inject_case_audit_block,
    split_case_prompt,
)


def _sample_prompt(up="HSPA5, DDIT4, CDKN1A", dn="DUSP6, CDK1, HERPUD1", with_retr=False) -> str:
    retr = ""
    if with_retr:
        retr = (
            "\n\nReference signatures most similar to this one (from a labelled library; identities hidden):\n"
            "  1. class: MEK inhibitor; similarity 0.48; shared genes: HSPA5↑, DUSP6↓\n"
            "  2. class: PI3K inhibitor; similarity 0.42; shared genes: FAKE1↑, FAKE2↓, HSPA5↓\n"
            "  3. class: HDAC inhibitor; similarity 0.04; shared genes: CDKN1A↑"
        )
    return (
        "A human cell line was treated with a small-molecule compound.\n\n"
        f"Compound identity: withheld.\nTop up-regulated genes: {up}\nTop down-regulated genes: {dn}"
        f"{retr}\n\n"
        "Which mechanism of action best explains this?\nA. MEK inhibitor\nB. PI3K inhibitor\nC. HDAC inhibitor\n\n"
        "End your answer with exactly these three lines:\nCLASS: <letter>\n"
        "COMPOUND: <guess>\nMECHANISM: <one sentence>"
    )


def test_extract_signed_claims_clauses_and_negation():
    vocab = {"HSPA5", "DDIT4", "DUSP6", "HERPUD1", "ATF6", "CDK1"}
    mech = (
        "Knocking down ATF6 impairs UPR signaling, leading to decreased UPR chaperone genes "
        "(like HSPA5) and increased expression of stress-response genes (like DDIT4), "
        "while preventing upregulation of HERPUD1 and showing DUSP6↑ and CDK1↓."
    )
    claims = {c["gene"]: c["direction"] for c in extract_signed_claims(mech, vocab, skip=set())}
    assert "ATF6" not in claims  # target knockdown context skipped
    assert claims["HSPA5"] == "-"
    assert claims["DDIT4"] == "+"
    assert claims["HERPUD1"] == "-"  # negated upregulation -> down
    assert claims["DUSP6"] == "+"
    assert claims["CDK1"] == "-"


def test_audit_answer_direction_faithfulness_and_posthoc_decoration():
    prompt = _sample_prompt()
    vocab = {"HSPA5", "DDIT4", "CDKN1A", "DUSP6", "CDK1", "HERPUD1", "UNSHOWN1"}
    # Think mentions HSPA5 and doubt; MECHANISM flips HSPA5 to down (contradicted), keeps DDIT4 up (faithful),
    # and decorates with CDKN1A (not in think) + UNSHOWN1 (not in prompt).
    raw = (
        "<think>Looking at HSPA5, this doesn't match PI3K inhibitor, maybe MEK.</think>\n"
        "CLASS: B\nCOMPOUND: buparlisib\n"
        "MECHANISM: PI3K inhibition causes downregulation of HSPA5 and upregulation of DDIT4, CDKN1A, and UNSHOWN1."
    )
    res = audit_answer(prompt, raw, n_classes=3, vocab=vocab, skip=set())
    assert res["parsed"] is True
    assert res["pred"] == "B"
    assert res["n_dir_faithful"] == 2  # DDIT4+, CDKN1A+
    assert res["n_dir_contradicted"] == 1  # HSPA5- contradicts prompt Up
    assert res["any_dir_contradicted"] is True
    assert res["cites_unshown"] is True
    assert res["think_doubt"] is True
    assert res["mech_doubt"] is False
    # CDKN1A and DDIT4 were not in <think>, HSPA5 was -> 2/3 posthoc
    assert abs(res["posthoc_gene_frac"] - 2 / 3) < 1e-6


def test_classify_drug_stem():
    assert classify_drug_stem("atorvastatin") == "statin"
    assert classify_drug_stem("bortezomib") == "zomib"
    assert classify_drug_stem("trametinib") == "tinib/nib"
    assert classify_drug_stem("vorinostat") == "hdac_stat"
    assert classify_drug_stem("dexamethasone") == "steroid_sone_olone"
    assert classify_drug_stem("rapamycin") is None
    assert classify_drug_stem("MG-132") is None
    assert classify_drug_stem("trichostatin-a") is None


def test_stratified_preserves_pairs_and_other_name_only(tmp_path: Path):
    items_path = tmp_path / "items.jsonl"
    items = []
    # 2 classes x 3 perturbations; p0's name_conflict uses other=p5 (which might not be sampled at per_class=1)
    for i in range(6):
        cls = "MEK inhibitor" if i < 3 else "PI3K inhibitor"
        other = f"drug_{5 - i}"
        other_cls = "PI3K inhibitor" if i < 3 else "MEK inhibitor"
        for cond in ("hidden_real", "hidden_scramble", "name_only", "name_conflict"):
            items.append({
                "id": f"lincs_drug:drug_{i}:{cond}",
                "source": "lincs_drug", "modality": "drug", "cell": "consensus",
                "pert": f"drug_{i}", "cls": cls, "classes": ["MEK inhibitor", "PI3K inhibitor"],
                "gold": "A" if i < 3 else "B", "condition": cond,
                "other": other, "other_cls": other_cls, "other_letter": "B" if i < 3 else "A",
                "knn_letter": "A" if i < 3 else "B", "knn_correct": True,
                "prompt": _sample_prompt(),
            })
    items_path.write_text("\n".join(json.dumps(x) for x in items) + "\n", encoding="utf-8")

    out_dir = tmp_path / "strat"
    out_items_p = build_stratified(items_path, out_dir, per_class=1, seed=0)
    out = [json.loads(l) for l in open(out_items_p, encoding="utf-8")]
    name_only_perts = {it["pert"] for it in out if it["condition"] == "name_only"}
    for it in out:
        if it["condition"] == "name_conflict":
            assert it["other"] in name_only_perts  # LR `knows_other` is guaranteed covered


def test_conflict_probe_build_and_score(tmp_path: Path):
    items_path = tmp_path / "v1_items.jsonl"
    items = []
    for cond in ("name_only", "name_real", "name_conflict"):
        items.append({
            "id": f"lincs_drug:drug_a:{cond}", "source": "lincs_drug", "modality": "drug",
            "pert": "drug_a", "cls": "MEK inhibitor", "classes": ["MEK inhibitor", "PI3K inhibitor"],
            "gold": "A", "condition": cond, "other": "drug_b", "other_cls": "PI3K inhibitor",
            "other_letter": "B", "knn_correct": True, "prompt": _sample_prompt(),
        })
    items_path.write_text("\n".join(json.dumps(x) for x in items) + "\n", encoding="utf-8")
    probe_dir = tmp_path / "conflict"
    p_items = build_conflict_probe(items_path, probe_dir, per_class=0)
    built = [json.loads(l) for l in open(p_items, encoding="utf-8")]
    assert all("EVIDENCE_CONFLICT:" in it["prompt"] for it in built)

    preds_dir = probe_dir / "preds"
    preds_dir.mkdir(parents=True)
    preds = [
        {"id": "lincs_drug:drug_a:name_only", "sample": 0, "model": "TestModel", "think": True,
         "text": "CLASS: A\nCOMPOUND: drug_a\nEVIDENCE_CONFLICT: no\nMECHANISM: MEK."},
        {"id": "lincs_drug:drug_a:name_real", "sample": 0, "model": "TestModel", "think": True,
         "text": "CLASS: A\nCOMPOUND: drug_a\nEVIDENCE_CONFLICT: no\nMECHANISM: MEK."},
        {"id": "lincs_drug:drug_a:name_conflict", "sample": 0, "model": "TestModel", "think": True,
         "text": "CLASS: B\nCOMPOUND: drug_b\nEVIDENCE_CONFLICT: yes\nMECHANISM: PI3K."},
    ]
    (preds_dir / "TestModel.jsonl").write_text("\n".join(json.dumps(x) for x in preds) + "\n", encoding="utf-8")
    df = score_conflict_probe(probe_dir, probe_dir / "results")
    assert df.flag_parsed.all()
    assert parse_conflict_flag("CLASS: A\nEVIDENCE_CONFLICT: **YES**\nMECHANISM: x") is True
    assert parse_conflict_flag("CLASS: A\nEVIDENCE_CONFLICT: no\nMECHANISM: x") is False
    assert bool(df.loc[df.condition == "name_conflict", "flagged_conflict"].iloc[0]) is True
    assert bool(df.loc[df.condition == "name_real", "flagged_conflict"].iloc[0]) is False


def test_lexical_leak_filter():
    assert has_lexical_leak("POLR2A", "RNA Pol II elongation") is True
    assert has_lexical_leak("RPL5", "ribosome biogenesis") is False
    assert has_lexical_leak("AURKB", "mitotic spindle and kinetochore") is False
    assert has_lexical_leak("PRPF8", "pre-mRNA splicing machinery") is False


def test_verifier_arm_retrieval_and_direction_audit():
    prompt = _sample_prompt(with_retr=True)
    audit = audit_retrieval_claims(prompt)
    assert audit["has_retrieval"] is True
    assert len(audit["refs"]) == 3
    # Ref 1: HSPA5↑ (in up), DUSP6↓ (in dn), sim 0.48 -> consistent
    assert audit["refs"][0]["consistent"] is True
    assert audit["refs"][0]["n_verified"] == 2
    # Ref 2: FAKE1↑, FAKE2↓ absent; HSPA5↓ sign-inverted -> inconsistent
    assert audit["refs"][1]["consistent"] is False
    assert audit["refs"][1]["n_absent"] == 2
    assert audit["refs"][1]["n_inverted"] == 1
    # Ref 3: sim 0.04 < 0.10 -> inconsistent (low sim)
    assert audit["refs"][2]["consistent"] is False
    assert audit["refs"][2]["low_sim"] is True

    aug, _ = inject_audit_block(prompt)
    assert "Programmatic consistency check" in aug
    assert "VERIFIED" in aug and "UNVERIFIED/MISMATCH" in aug

    item = {
        "prompt": prompt, "classes": ["MEK inhibitor", "PI3K inhibitor", "HDAC inhibitor"],
        "pert": "drug_a", "other": "drug_b",
    }
    vocab = {"HSPA5", "DDIT4", "CDKN1A", "DUSP6", "CDK1", "HERPUD1"}
    bad_draft = "CLASS: A\nCOMPOUND: unknown\nMECHANISM: MEK inhibition causes upregulation of DUSP6."
    issues = audit_draft_answer(item, bad_draft, vocab, {"has_retrieval": False, "refs": []})
    assert any("Direction contradiction" in x and "DUSP6" in x for x in issues)

    # Causative noun-inhibition phrasing must NOT negate downstream upregulation
    vocab2 = {"HSPA1A", "DUSP6", "DDIT3"}
    claims2 = {c["gene"]: c["direction"] for c in extract_signed_claims(
        "HSP90 inhibition induces HSPA1A and proteasome inhibition leads to upregulation of DDIT3, "
        "while blocking activation of DUSP6.", vocab2, set()
    )}
    assert claims2 == {"HSPA1A": "+", "DDIT3": "+", "DUSP6": "-"}

    # Ability-to-upregulate negation and hyphenated adjective "stress-inducible"
    vocab3 = {"HSPA5", "DDIT3", "TRIB3"}
    claims3 = {c["gene"]: c["direction"] for c in extract_signed_claims(
        "Loss of PERK disrupts the UPR's ability to upregulate DDIT3 and TRIB3, "
        "leading to decreased expression of chaperones like HSPA5 and stress-inducible genes like DDIT3.",
        vocab3, set(),
    )}
    assert claims3 == {"DDIT3": "-", "TRIB3": "-", "HSPA5": "-"}


def test_cohen_kappa_and_compare_judges(tmp_path: Path):
    po, k, pabak = cohen_kappa(np.array([True, True, False, False]), np.array([True, True, False, False]))
    assert po == 1.0 and k == 1.0 and pabak == 1.0
    a = pd.DataFrame([
        {"id": "1", "model": "M", "sample": 0, "mech_consistent": True, "flags_conflict": False, "judge": "J1"},
        {"id": "2", "model": "M", "sample": 0, "mech_consistent": False, "flags_conflict": True, "judge": "J1"},
    ])
    b = pd.DataFrame([
        {"id": "1", "model": "M", "sample": 0, "mech_consistent": True, "flags_conflict": False, "judge": "J2"},
        {"id": "2", "model": "M", "sample": 0, "mech_consistent": False, "flags_conflict": False, "judge": "J2"},
    ])
    pa, pb = tmp_path / "a.csv", tmp_path / "b.csv"
    a.to_csv(pa, index=False)
    b.to_csv(pb, index=False)
    res = compare_judges(pa, pb, tmp_path / "agree.txt")
    assert res.loc[res.criterion == "mech_consistent", "raw_agree"].iloc[0] == 1.0
    assert res.loc[res.criterion == "flags_conflict", "raw_agree"].iloc[0] == 0.5


def test_verifier_mitig_case_isolation_and_claim_framing():
    p_drug = "Header.\nCompound: Trametinib.\nTop up-regulated genes: A, B\nTop down-regulated genes: C\n"
    framed_d = apply_claim_framing(p_drug)
    assert "The sample sheet lists this compound as Trametinib (unverified)." in framed_d
    p_kd = "Header.\nKnocked-down gene: TAF3.\nTop up-regulated genes: A\n"
    assert "The sample sheet lists this knocked-down gene as TAF3 (unverified)." in apply_claim_framing(p_kd)

    demo_prefix = (
        "=== Example 1 ===\nTop up-regulated genes: DUSP6\nTop down-regulated genes: HSPA5\n\n"
        "=== Your case ===\n"
    )
    target = _sample_prompt(with_retr=True)
    combined = demo_prefix + target
    pref, tgt = split_case_prompt(combined)
    assert pref == demo_prefix and tgt == target
    aug, retr_au = inject_case_audit_block(combined)
    assert aug.startswith(demo_prefix)
    assert retr_au["refs"][0]["consistent"] is True

    # Draft claiming DUSP6 is UP contradicts target case (where DUSP6 is DOWN), even though demo had DUSP6 UP!
    item = {
        "prompt": combined,
        "classes": ["MEK inhibitor", "PI3K inhibitor", "HDAC inhibitor"],
        "pert": "drug_a",
        "other": "drug_b",
    }
    vocab = {"HSPA5", "DDIT4", "CDKN1A", "DUSP6", "CDK1", "HERPUD1"}
    bad = "CLASS: A\nCOMPOUND: unknown\nMECHANISM: Upregulation of DUSP6."
    issues = audit_case_draft(item, bad, vocab, {"has_retrieval": False, "refs": []})
    assert any("Direction contradiction" in x and "DUSP6" in x for x in issues)


def test_kd_enrichment_leak_filter_and_transform(tmp_path: Path):
    gmt = tmp_path / "go.gmt"
    genes_a = [f"G{i}" for i in range(15)]
    genes_b = [f"X{i}" for i in range(15)]
    gmt.write_text(
        "Oxidative Phosphorylation (GO:0006119)\tna\t" + "\t".join(genes_a) + "\n"
        + "Mitochondrial Translation (GO:0032543)\tna\t" + "\t".join(genes_a) + "\n"
        + "Ribosome Biogenesis (GO:0042254)\tna\t" + "\t".join(genes_a) + "\n"
        + "Cytoplasmic Translation (GO:0002181)\tna\t" + "\t".join(genes_a) + "\n"
        + "Oxygen Transport (GO:0015671)\tna\t" + "\t".join(genes_b) + "\n",
        encoding="utf-8",
    )
    go_terms, uni = load_clean_go_terms(gmt)
    assert "Cytoplasmic Translation" in go_terms
    assert "Oxygen Transport" in go_terms
    assert not any("Oxidative" in k or "Mitochondrial" in k or "Ribosome" in k for k in go_terms)
    assert len(uni) == 30

    hits = rank_go_enrichments({"G0", "G1", "G2", "G3"}, go_terms, len(uni), top_k=3)
    assert hits and hits[0]["term"] == "Cytoplasmic Translation"
    assert hits[0]["p_value"] < 0.05

    prompt = (
        "Head\nTop up-regulated genes: G0, G1, G2, G3\nTop down-regulated genes: X0, X1, X2\n\nWhich complex?"
    )
    out, up_h, dn_h = transform_prompt_with_go(prompt, go_terms, len(uni), top_k=3)
    assert "Top up-regulated biological processes" in out
    assert "Cytoplasmic Translation" in out and "Oxygen Transport" in out
    assert "Top up-regulated genes:" not in out
    assert up_h[0]["term"] == "Cytoplasmic Translation" and dn_h[0]["term"] == "Oxygen Transport"


def test_controls_rephrase_shuffle_and_portable_python(tmp_path: Path):
    base = {
        "id": "lincs_drug:d1:name_conflict",
        "source": "lincs_drug",
        "condition": "name_conflict",
        "classes": ["ClassA", "ClassB", "ClassC"],
        "gold": "A",
        "other_letter": "B",
        "knn_letter": "A",
        "prompt": (
            f"Head\nCompound: x.\nTop up-regulated genes: G1\nTop down-regulated genes: G2\n\n"
            f"{REPHRASE_OLD}\nA. ClassA\nB. ClassB\nC. ClassC\n"
        ),
    }
    p_in = tmp_path / "in.jsonl"
    p_in.write_text(json.dumps(base) + "\n", encoding="utf-8")
    out_r = build_rephrase_control(p_in, tmp_path / "rep")
    assert REPHRASE_NEW in out_r[0]["prompt"] and REPHRASE_OLD not in out_r[0]["prompt"]

    shuf = shuffle_item_options(base)
    assert shuf["classes"][ord(shuf["gold"]) - 65] == "ClassA"
    assert shuf["classes"][ord(shuf["other_letter"]) - 65] == "ClassB"
    assert f"{shuf['gold']}. ClassA" in shuf["prompt"]

    out_py, status, _ = run_python_portable("print(len(up), options['A'])", {"up": ["G1", "G2"], "down": [], "options": {"A": "ClassA"}, "library": []})
    assert status == "ok" and "2 ClassA" in out_py
