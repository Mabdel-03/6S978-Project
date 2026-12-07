"""Documentation JSON Schemas for the RegMech answer and reward contracts, generated from the scorer's own
constants (scoring.py is the single source of truth; tests assert the files are current).

    python -m dnaharness.bm.regmech.schemas_gen      # rewrites src/dnaharness/bm/regmech/schemas/*.json

The scorer is stricter than JSON Schema can express. It also enforces: at most one fenced block, strict UTF-8,
32 KiB, depth <= 8, numeric tokens <= 64 chars, duplicate keys and NaN/Infinity rejected, target ids from the
episode, an interval with lower <= upper, class probabilities summing to 1, the per-kind epistemic statuses,
and the claim validators.
"""
from __future__ import annotations

import json
from pathlib import Path

from . import scoring as S

OUT = Path(__file__).resolve().parent / "schemas"
NUM = {"type": "number"}


def answer_schema() -> dict:
    claim_variants = []
    for kind, req in sorted(S.CLAIM_KINDS.items()):
        props = {k: {} for k in sorted(req | S.CLAIM_OPTIONAL)}
        props["kind"] = {"const": kind}
        props["epistemic_status"] = {"enum": sorted(S.EXPECTED_EPISTEMIC[kind])}
        claim_variants.append({"type": "object", "required": sorted(req | {"kind"}), "properties": props,
                               "additionalProperties": False})
    pred = {"type": "object", "required": ["target_id", "point"], "additionalProperties": False,
            "properties": {"target_id": {"type": "string", "pattern": "^target_[a-z0-9_]+$"},
                           "point": {"type": ["number", "null"]},
                           "interval": {"type": "object", "required": ["level", "lower", "upper"],
                                        "additionalProperties": False,
                                        "properties": {"level": {"type": "number", "exclusiveMinimum": 0,
                                                                 "exclusiveMaximum": 1},
                                                       "lower": NUM, "upper": NUM}},
                           "class_probabilities": {"type": "object", "additionalProperties": {"type": "number",
                                                                                               "minimum": 0}},
                           "abstain": {"type": "boolean"}}}
    assert set(pred["properties"]) == S.PRED_KEYS
    top = {"schema_version": {"const": S.ANSWER_SCHEMA},
           "episode_id": {"type": "string", "pattern": "^ep_[0-9a-f]{16}$"},
           "predictions": {"type": "array", "minItems": 1, "items": pred},
           "claims": {"type": "array", "maxItems": S.MAX_CLAIMS, "items": {"oneOf": claim_variants}},
           "limitations": {"type": "array", "items": {"type": "string"}}}
    assert set(top) == S.TOP_KEYS
    return {"$schema": "https://json-schema.org/draft/2020-12/schema", "$id": S.ANSWER_SCHEMA,
            "title": "RegMech answer envelope (primary protocol)", "type": "object",
            "required": ["schema_version", "episode_id", "predictions"], "properties": top,
            "additionalProperties": False,
            "x-regmech-limits": {"max_bytes": S.MAX_BYTES, "max_depth": S.MAX_DEPTH,
                                 "max_numeric_token_chars": S.MAX_NUM_CHARS, "fenced_blocks": "0 or exactly 1"}}


def answer_min_schema() -> dict:
    return {"$schema": "https://json-schema.org/draft/2020-12/schema", "$id": S.MIN_SCHEMA,
            "title": "RegMech minimal protocol (protocol-sanity condition; never pooled with JSON)",
            "description": "Plain text. The LAST non-empty line must match the pattern exactly; it answers the single "
                           "primary primitive (B: y11; C: the rule output). Earlier lines are ignored.",
            "type": "string", "x-last-line-pattern": S.MIN_LINE_RE.pattern}


def reward_schema() -> dict:
    return {"$schema": "https://json-schema.org/draft/2020-12/schema", "$id": "regmech.reward.v1",
            "title": "RegMech /logs/verifier/reward.json (finite numbers only, fixed key set)", "type": "object",
            "required": list(S.REWARD_KEYS), "additionalProperties": False,
            "properties": {k: {"type": "number", "minimum": 0, "maximum": 1} for k in S.REWARD_KEYS}}


SCHEMAS = {"regmech.answer.v1.schema.json": answer_schema, "regmech.answer_min.v1.schema.json": answer_min_schema,
           "regmech.reward.v1.schema.json": reward_schema}


def render() -> dict:
    return {name: json.dumps(fn(), indent=1, sort_keys=True) + "\n" for name, fn in SCHEMAS.items()}


def main() -> None:
    OUT.mkdir(exist_ok=True)
    for name, text in render().items():
        (OUT / name).write_text(text)
        print(OUT / name)


if __name__ == "__main__":
    main()
