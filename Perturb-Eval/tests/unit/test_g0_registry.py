"""G0: registries complete; blocked families give reasons; unresolved sources/models stay visible."""

from perturb_eval import registry


def test_all_twenty_families_registered():
    reg = registry.load_tasks()
    assert len(reg["families"]) == 20
    assert reg["families"]["P11"]["status"] == "planned"
    assert reg["families"]["M03"]["status"] == "blocked_missing_arms"


def test_systems_registry_has_required_seven_plus_extras():
    reg = registry.load_systems()["systems"]
    required = {k for k, v in reg.items() if v["required"]}
    assert {"cellgemma_e4b", "cellwhisperer_v1", "c2s_original_410m", "c2s_scale_2b", "c2s_scale_27b"} <= required
    assert any(k.startswith("qwen3_1p7b") for k in required) and any(k.startswith("qwen3_8b") for k in required)
    assert reg["cellgemma_plus_qwen3_8b"]["regime"] == "composite_system"


def test_unresolved_is_visible():
    rep = registry.unresolved_report()
    assert "system:gemma2_27b" in rep and "revision" in rep["system:gemma2_27b"]
    assert any(k.startswith("source:D10") for k in rep)
