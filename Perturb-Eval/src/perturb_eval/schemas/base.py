"""Strict base model for every Perturb-Eval record (spec §9).

Rules enforced here:
* ``extra="forbid"`` — unknown fields are rejected, never silently dropped.
* ``allow_inf_nan=False`` — NaN/Inf never enter a scientific record.
* frozen — records are immutable once validated.
* no scientific defaults: subclasses declare scientific fields without defaults; helpers
  below let validators demand that an optional field was *explicitly* supplied (even as null).
"""

from __future__ import annotations

from typing import Any, Iterable

from pydantic import BaseModel, ConfigDict

SCHEMA_VERSION = "1.0.0"


class StrictModel(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        allow_inf_nan=False,
        validate_default=True,
        str_strip_whitespace=False,
        populate_by_name=False,
        use_enum_values=False,
    )

    def require_explicit(self, names: Iterable[str], why: str) -> None:
        """Raise if any of ``names`` was not explicitly provided (explicit null is allowed)."""
        missing = [n for n in names if n not in self.model_fields_set]
        if missing:
            raise ValueError(f"fields {missing} must be given explicitly ({why}); no defaults are filled")


def dump_json_obj(model: BaseModel) -> dict[str, Any]:
    """JSON-mode dump that keeps explicit nulls (for hashing and transport)."""
    return model.model_dump(mode="json")
