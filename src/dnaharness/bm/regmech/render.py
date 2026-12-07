"""Instructions and model messages (spec 9.6, 12.4, REQ-HARBOR-001..003). Shared by the Harbor agent and the native
batch runner, so both modes send byte-identical prompts.

    instruction_for(condition_cfg) -> str               per-condition instruction (instruction.md); ASCII; no handles
    render_messages(instruction, inputs, representation) -> RenderedRequest
                                                         ONE user message: the full instruction + the public inputs
                                                         as canonical (indented, key-sorted) JSON.
`render_messages` accepts only the public instruction and the public inputs: never gold, a source row, a private
family record or a target table (type-checked against regmech.input.v1 by validate_public_input).
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from importlib import resources
from typing import Dict, List, Optional

from .contracts import HANDLE_RE, ContractError, dna_runs, validate_public_input

PROMPT_VERSION = "regmech_prompts_v1"
MAX_NATIVE_OCCURRENCES = 4

TRACK_TEMPLATE = {
    "protocol_sanity": "sanity_v1", "atomic": "atomic_v1", "A_observed": "observed_v1", "A_premise": "premise_v1",
    "A_predicted": "observed_v1", "B_missing": "missing_v1", "B_panel": "panel_v1", "B_transport": "transport_v1",
}
EMPIRICAL_TRACKS = {"A_observed", "A_premise", "A_predicted", "B_missing", "B_panel", "B_transport", "atomic"}


def _tpl(name: str) -> str:
    return resources.files("dnaharness.bm.regmech.prompts").joinpath(f"{name}.md").read_text().strip()


def target_ids_for(cond: dict) -> List[str]:
    tr = cond["track"]
    if tr == "B_missing":
        return ["target_y11", "target_epsilon"]
    if tr == "B_transport":
        return ["target_y11", "target_delta_epsilon"]
    if tr == "B_panel":
        return ["target_y00", "target_y10", "target_y01", "target_y11", "target_epsilon"]
    if tr == "C_grounded":
        return ["target_output"]
    if tr == "A_observed" and cond.get("contexts") == 2:
        return ["target_epsilon_t", "target_epsilon_u", "target_delta_epsilon"]
    if tr in ("A_observed", "A_premise", "A_predicted"):
        return ["target_contrast_10_vs_00", "target_contrast_11_vs_01", "target_epsilon"]
    return ["target_answer"]


def primary_target_for(cond: dict) -> str:
    tr = cond["track"]
    if tr in ("B_missing", "B_transport"):
        return "target_y11"
    if tr in ("A_observed", "A_premise", "A_predicted", "B_panel"):
        return "target_delta_epsilon" if cond.get("contexts") == 2 else "target_epsilon"
    if tr == "C_grounded":
        return "target_output"
    return "target_answer"


def instruction_for(cond: dict) -> str:
    """Compose the per-condition instruction from the versioned templates."""
    tr = cond["track"]
    parts: List[str] = []
    if tr in EMPIRICAL_TRACKS:
        parts.append(_tpl("assay_v1"))
    if tr == "C_grounded":
        if cond.get("atoms_only"):
            parts.append(_tpl("controlled_atoms_v1"))
        elif cond["representation"] == "facts":
            parts.append(_tpl("controlled_facts_v1"))
        else:
            parts.append(_tpl("controlled_v1"))
    else:
        parts.append(_tpl(TRACK_TEMPLATE[tr]))
    rep = cond["representation"]
    if tr == "C_grounded":      # synthetic sequences: no assay orientation, no scanner facts
        parts.append({"native": _tpl("repr_native_synthetic_v1"), "raw": _tpl("repr_raw_synthetic_v1"),
                      "facts": "DNA. No raw sequence is shown; facts gives the exact predicate values."}[rep])
    else:
        parts.append(_tpl({"native": "repr_native_v1", "raw": "repr_raw_v1", "none": "repr_none_v1",
                           "facts": "repr_facts_v1"}[rep]))
    if cond["answer_protocol"] == "regmech.answer_min.v1":
        prim = primary_target_for(cond)
        parts.append(_tpl("answer_min_v1").replace("{{TARGET_IDS}}", prim))
    else:
        tids = target_ids_for(cond)
        ex = ", ".join('{"target_id": "%s", "point": <number>}' % t for t in tids)
        parts.append(_tpl("answer_json_v1").replace("{{PREDICTION_EXAMPLES}}", ex)
                     .replace("{{TARGET_IDS}}", ", ".join(tids)))
    text = "\n\n".join(parts) + "\n"
    check_instruction(text)
    return text


def check_instruction(text: str) -> None:
    """ASCII, canary-safe, no handles, no DNA runs, no outcome adjectives."""
    try:
        text.encode("ascii")
    except UnicodeEncodeError as e:
        raise ContractError(f"instruction must be ASCII: {e}")
    try:
        from harbor.models.task.task import strip_canary
        if strip_canary(text) != text:
            raise ContractError("instruction would be altered by Harbor strip_canary")
    except ImportError:  # sandbox/batch envs without Harbor: same rule, inline
        if text.startswith("\n") or text.lstrip().lower().startswith(("<!--", "#")):
            raise ContractError("instruction starts with a canary-like or blank line")
    if HANDLE_RE.search(text):
        raise ContractError("instruction contains a DNA handle")
    if dna_runs(text, 12):
        raise ContractError("instruction contains a DNA run")
    for w in ("synergis", "rescued", "disruptive", "antagonis", "cooperat"):
        if w in text.lower():
            raise ContractError(f"instruction cues an unmeasured conclusion ({w})")


@dataclass
class RenderedRequest:
    messages: List[dict]
    representation: str
    slot_handles: List[str] = field(default_factory=list)       # native slots in order of appearance
    render_sha256: str = ""
    n_chars: int = 0

    def to_dict(self) -> dict:
        return {"representation": self.representation, "slot_handles": self.slot_handles,
                "render_sha256": self.render_sha256, "n_chars": self.n_chars}


def _j(v) -> str:
    return json.dumps(v, sort_keys=True, ensure_ascii=True, allow_nan=False)


def inputs_block(inputs: dict) -> str:
    """Valid JSON, key-sorted, one top-level key per line and one record per line for lists of objects (compact
    for the model, still line-oriented for a human)."""
    keys = sorted(inputs)
    lines = ["{"]
    for i, k in enumerate(keys):
        v, comma = inputs[k], ("," if i < len(keys) - 1 else "")
        if isinstance(v, list) and v and all(isinstance(x, dict) for x in v):
            lines.append(f" {_j(k)}: [")
            lines += [f"  {_j(x)}" + ("," if j < len(v) - 1 else "") for j, x in enumerate(v)]
            lines.append(" ]" + comma)
        else:
            lines.append(f" {_j(k)}: {_j(v)}{comma}")
    lines.append("}")
    return "\n".join(lines)


def seed_base_for(episode_id: str, model: str, policy: Optional[str], attempt: int) -> str:
    """The per-trial seed base shared by the Harbor agent and the batch runner (harbor-free: the batch runs in the
    vLLM env). Effective seed of call k = serving.native.seed_from_base(seed_base, k)."""
    return f"regmech|{episode_id}|{model}|{policy or 'default'}|a{int(attempt)}"


def render_messages(instruction: str, inputs: dict, representation: str,
                    max_native: int = MAX_NATIVE_OCCURRENCES) -> RenderedRequest:
    if not isinstance(inputs, dict) or "gold" in inputs:
        raise ContractError("render_messages takes public inputs only")
    validate_public_input(inputs)
    check_instruction(instruction)
    text = instruction.rstrip("\n") + "\n\nInputs:\n```json\n" + inputs_block(inputs) + "\n```\n"
    handles = HANDLE_RE.findall(text)
    if representation == "native":
        if not handles:
            raise ContractError("native representation without DNA handles")
        if len(handles) > max_native:
            raise ContractError(f"{len(handles)} native DNA occurrences > {max_native}")
        if len(set(handles)) != len(handles):
            raise ContractError("a native handle occurs more than once")
    else:
        if handles:
            raise ContractError(f"{representation} representation must not carry DNA handles")
    if representation in ("none", "facts"):
        runs = dna_runs(text, 20)
        if runs:
            raise ContractError("evidence-only/facts rendering contains a raw DNA run (covert sequence channel)")
    msgs = [{"role": "user", "content": text}]
    sha = hashlib.sha256(json.dumps(msgs, sort_keys=True, ensure_ascii=True).encode()).hexdigest()
    return RenderedRequest(messages=msgs, representation=representation, slot_handles=handles,
                           render_sha256=sha, n_chars=len(text))
