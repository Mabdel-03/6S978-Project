import difflib

from dnaharness.runtime import prompts as P


def test_coding_prompt_is_rlm_prompt_minus_subcall_sections():
    for native in (False, True):
        for task in ("kegg", "generic"):
            rlm = P.system_prompt(subcalls=True, native=native, task=task).format(custom_tools_section="")
            cod = P.system_prompt(subcalls=False, native=native, task=task).format(custom_tools_section="")
            assert "llm_query" in rlm and "llm_query" not in cod
            removed = [l for l in difflib.ndiff(rlm.splitlines(), cod.splitlines()) if l.startswith("- ")]
            added = [l for l in difflib.ndiff(rlm.splitlines(), cod.splitlines()) if l.startswith("+ ")]
            assert not added                                    # coding prompt only removes lines
            # ...and what it removes is exactly the sub-call section(s), nothing else
            expected = P._SUBCALLS.splitlines() + (P._NATIVE_SUBCALL.splitlines() if native else [])
            assert [l[2:] for l in removed] == [l for l in expected if l.strip()]


def test_root_prompt_handles_only_when_root_sees_dna():
    h = {"reference": "<DNA:" + "a" * 16 + ">", "variant": "<DNA:" + "b" * 16 + ">"}
    assert h["reference"] in P.root_prompt("Q", h, True)
    assert "<DNA:" not in P.root_prompt("Q", h, False)
    assert P.root_prompt(" Q ", None, True) == "Q"


def test_direct_raw_prompt_same_for_both_checkpoints():
    assert P.direct_raw_prompt("Q", "AC", "AG").count("Answer: <disease name>") == 1
    assert "Reference DNA" not in P.direct_raw_prompt("Q", None, None)


def test_label_list_is_the_dataset_vocabulary_and_in_every_noncanonical_prompt():
    from dnaharness.data import kegg
    assert list(P.KEGG_LABELS) == kegg.label_vocabulary()
    h = {"reference": "<DNA:" + "a" * 16 + ">", "variant": "<DNA:" + "b" * 16 + ">"}
    assert P.LABEL_LIST in P.direct_raw_prompt("Q", "ACGT", "ACTT")
    assert P.LABEL_LIST in P.direct_raw_prompt("Q", None, None)
    for sub in (False, True):
        for native in (False, True):
            assert P.LABEL_LIST in P.system_prompt(subcalls=sub, native=native).format(custom_tools_section="")
    assert P.LABEL_LIST in P.direct_harness_messages("Q", h, True)[0]["content"]
    # BioReason's canonical (training-format) prompt and the generic pilot prompt carry no list
    assert P.canonical_native_prompt("Q", h) == f"{h['reference']}{h['variant']}Q"
    assert P.LABEL_LIST not in P.system_prompt(subcalls=True, native=False, task="generic")


def test_text_root_variant_only_when_root_does_not_read_dna():
    v3 = P.system_prompt(subcalls=True, native=True).format(custom_tools_section="")
    assert P.system_prompt(subcalls=True, native=True, root_reads_dna=True).format(custom_tools_section="") == v3
    t = P.system_prompt(subcalls=True, native=True, root_reads_dna=False).format(custom_tools_section="")
    assert "you read natively" not in t and "exactly as you did" not in t
    assert "You cannot read the DNA behind a handle yourself" in t and "The helper model reads DNA natively" in t
    # identical outside the two native-handle paragraphs
    assert t.replace(P._NATIVE_ROOT_TEXT, P._NATIVE_ROOT).replace(P._NATIVE_SUBCALL_TEXT, P._NATIVE_SUBCALL) == v3


# ---------------------------------------------------------------- frozen KEGG v3 text + task registry

KEGG_V3_SNAPSHOT = "d9d8bac5970986a10d03f0555967e145db009713d9cee8a80b57a5c0a9d1eaab"   # 38 renderings, 2026-11-22


def _kegg_v3_renderings():
    import itertools
    import json
    h = {"reference": "<DNA:" + "a" * 16 + ">", "variant": "<DNA:" + "b" * 16 + ">"}
    out = {}
    for sub, nat, bt, task, rr in itertools.product((False, True), (False, True), (False, True),
                                                    ("kegg", "generic"), (True, False)):
        out[f"sys|{sub}|{nat}|{bt}|{task}|{rr}"] = P.system_prompt(subcalls=sub, native=nat, bioreason_tool=bt,
                                                                    task=task, root_reads_dna=rr)
    out["direct_raw|dna"] = P.direct_raw_prompt("Q?", "ACGT", "ACTT")
    out["direct_raw|nodna"] = P.direct_raw_prompt("Q?", None, None)
    out["canonical"] = P.canonical_native_prompt("Q?", h)
    out["root"] = P.root_prompt("Q?", h, True)
    for nat in (False, True):
        out[f"direct_harness|{nat}"] = json.dumps(P.direct_harness_messages("Q?", h if nat else None, nat))
    return out


def test_kegg_and_generic_prompts_are_byte_identical_to_v3():
    import hashlib
    out = _kegg_v3_renderings()
    blob = "\n\x00\n".join(f"{k}\n{v}" for k, v in sorted(out.items()))
    assert len(out) == 38
    assert hashlib.sha256(blob.encode()).hexdigest() == KEGG_V3_SNAPSHOT
    assert P.prompt_version_for("kegg") == P.prompt_version_for("generic") == P.PROMPT_VERSION == "v3"


def test_vep_prompts_closed_binary_rule_and_no_kegg_labels():
    import pytest
    assert P.prompt_version_for("vep") == "vep-v1"
    h = {"reference": "<DNA:" + "a" * 16 + ">", "variant": "<DNA:" + "b" * 16 + ">"}
    for sub in (False, True):
        for native in (False, True):
            s = P.system_prompt(subcalls=sub, native=native, task="vep").format(custom_tools_section="")
            assert P.VEP_ANSWER_RULE in s and P.LABEL_LIST not in s and "disease name" not in s
    raw = P.direct_raw_prompt("Q?", "ACGT", "ACTT", task="vep")
    assert raw.endswith(P.VEP_DIRECT_FORMAT) and P.LABEL_LIST not in raw
    msgs = P.direct_harness_messages("Q?", h, True, task="vep")
    assert "'Answer: benign' or 'Answer: pathogenic'" in msgs[1]["content"] and P.LABEL_LIST not in msgs[0]["content"]
    assert P.canonical_native_prompt("Q?", h) == f"{h['reference']}{h['variant']}Q?"      # task-independent
    with pytest.raises(ValueError):
        P.system_prompt(subcalls=True, native=False, task="vepp")
    with pytest.raises(ValueError):
        P.direct_raw_prompt("Q?", None, None, task="generic")
    with pytest.raises(ValueError):
        P.prompt_version_for("nope")


def test_vep_coding_prompt_is_rlm_prompt_minus_subcall_sections():
    for native in (False, True):
        rlm = P.system_prompt(subcalls=True, native=native, task="vep").format(custom_tools_section="")
        cod = P.system_prompt(subcalls=False, native=native, task="vep").format(custom_tools_section="")
        removed = [l for l in difflib.ndiff(rlm.splitlines(), cod.splitlines()) if l.startswith("- ")]
        added = [l for l in difflib.ndiff(rlm.splitlines(), cod.splitlines()) if l.startswith("+ ")]
        assert not added
        expected = P._SUBCALLS.splitlines() + (P._NATIVE_SUBCALL.splitlines() if native else [])
        assert [l[2:] for l in removed] == [l for l in expected if l.strip()]


# ---------------------------------------------------------------- recursion study (2026-11-24)

VEP_SNAPSHOT = "3403da0f77ed86e21343cb04d93a2c4dccdcdc9e77cb07cca56f446ee584af7b"   # 18 renderings, before the change


def test_vep_and_panel_prompts_unchanged_except_the_text_root_helper_format():
    import hashlib
    import itertools
    out = {}
    for sub, nat, bt, rr in itertools.product((False, True), (False, True), (False, True), (True, False)):
        if (sub, nat, rr) == (True, True, False):
            continue
        out[f"vep|{sub}|{nat}|{bt}|{rr}"] = P.system_prompt(subcalls=sub, native=nat, bioreason_tool=bt, task="vep",
                                                             root_reads_dna=rr)
    for sub, nat in itertools.product((False, True), (False, True)):
        out[f"panel|{sub}|{nat}"] = P.panel_system_prompt(subcalls=sub, native=nat)
    blob = "\n\x00\n".join(f"{k}\n{v}" for k, v in sorted(out.items()))
    assert hashlib.sha256(blob.encode()).hexdigest() == VEP_SNAPSHOT
    # the targeted combination: vep text root over the native helper shows the helper's trained call format
    t = P.system_prompt(subcalls=True, native=True, task="vep", root_reads_dna=False).format(custom_tools_section="")
    assert 'llm_query(context["dna_handles"]["reference"] + context["dna_handles"]["variant"] + context["question"])' in t
    assert P._NATIVE_SUBCALL_TEXT not in t
    # KEGG keeps the generic text-root helper paragraph (bio-child cell)
    k = P.system_prompt(subcalls=True, native=True, task="kegg", root_reads_dna=False)
    assert P._NATIVE_SUBCALL_TEXT in k and P._VEP_NATIVE_SUBCALL_TEXT not in k


def test_prompt_addenda():
    import pytest
    assert P.prompt_addendum(None) == "" and P.prompt_addendum("") == ""
    v = P.prompt_addendum("child_vote")
    assert "majority" in v and "{" not in v and "}" not in v          # survives rlms' str.format
    with pytest.raises(ValueError):
        P.prompt_addendum("nope")
