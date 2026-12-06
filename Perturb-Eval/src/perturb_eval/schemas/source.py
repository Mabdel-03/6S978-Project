"""Source lock contract (spec §5.5). Planning entries may be unresolved; frozen releases may not."""

from __future__ import annotations

from typing import Literal

from pydantic import Field, model_validator

from .base import StrictModel
from .enums import ExposureStatus

SHA_RE = r"^[0-9a-f]{64}$"


class SourceFile(StrictModel):
    upstream_filename: str
    resolved_url: str | None
    byte_size: int | None
    sha256: str | None
    publisher_checksum: str | None
    publisher_checksum_kind: Literal["md5", "sha256", "etag", "none"] | None
    local_path: str | None
    origin_path: str | None
    role: str


class Rights(StrictModel):
    data_license: str | None
    code_license: str | None
    third_party_terms: list[str]
    redistribution: Literal["allowed", "not_allowed", "unresolved"]


class SourceLock(StrictModel):
    schema_version: str
    source_id: str = Field(pattern=r"^D\d{2}[a-z]?$")
    title: str
    doi_or_url: str
    accession: str | None
    release: str | None
    files: list[SourceFile]
    species: str
    gene_namespace: str | None
    modality: list[str]
    control_definition: str | None
    measurement_scale: str | None
    lineage_parents: list[str]
    experimental_metadata: dict[str, str | None]
    rights: Rights
    acquired_at: str | None
    tool_version: str | None
    inspection_sha256: str | None
    known_training_exposure: dict[str, ExposureStatus]
    unresolved: list[str]

    def is_frozen_ready(self) -> bool:
        if self.unresolved:
            return False
        return all(f.sha256 and f.byte_size is not None for f in self.files)

    @model_validator(mode="after")
    def _files(self) -> "SourceLock":
        names = [f.upstream_filename for f in self.files]
        if len(set(names)) != len(names):
            raise ValueError("duplicate upstream filename in source lock")
        return self
