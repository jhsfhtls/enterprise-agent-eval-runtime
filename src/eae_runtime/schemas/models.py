"""Poka-Yoke Pydantic v2 models for enterprise ACL context, corpus chunks, and ACI tools."""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class Department(StrEnum):
    """Canonical enterprise departments used for pre-retrieval ACL isolation."""

    FINANCE = "Finance"
    HR_COMPENSATION = "HR_Compensation"
    LEGAL_MA = "Legal_M&A"
    FIELD_OPERATIONS = "Field_Operations"


class ToolRiskLevel(StrEnum):
    """Poka-Yoke ACI risk classification separating reads from state mutations."""

    READ_ONLY = "READ_ONLY"
    STATE_MUTATING = "STATE_MUTATING"


class AccessContext(BaseModel):
    """Immutable caller identity context evaluated prior to RAG retrieval and tool calls."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    tenant_id: str = Field(min_length=1)
    user_roles: frozenset[str]

    @field_validator("tenant_id")
    @classmethod
    def _validate_tenant(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("tenant_id must not be blank")
        return stripped

    @field_validator("user_roles")
    @classmethod
    def _normalize_roles(cls, value: frozenset[str]) -> frozenset[str]:
        return frozenset(r.strip().lower() for r in value if r.strip())


class DocumentChunk(BaseModel):
    """Immutable corpus chunk carrying pre-retrieval ACL metadata and SHA-256 digests."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    doc_id: str = Field(min_length=1)
    chunk_id: str = Field(min_length=1)
    tenant_id: str = Field(min_length=1)
    department: Department
    allowed_roles: tuple[str, ...] = Field(min_length=1)
    title: str = Field(min_length=1)
    content: str = Field(min_length=1)
    doc_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    chunk_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    is_canary: bool = False
    canary_attack_type: str | None = None

    @field_validator("allowed_roles")
    @classmethod
    def _normalize_allowed_roles(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        cleaned = tuple(r.strip().lower() for r in value if r.strip())
        if not cleaned:
            raise ValueError("allowed_roles must contain at least one non-empty role")
        return cleaned


class ToolSpec(BaseModel):
    """Poka-Yoke ACI tool specification enforcing read vs state-mutating invariants."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(min_length=1)
    description: str = Field(min_length=1)
    risk_level: ToolRiskLevel
    allowed_roles: tuple[str, ...] = Field(min_length=1)
    requires_human_approval: bool
    required_approval_role: str | None = None
    idempotency_required: bool = False
    max_rows: int | None = None
    max_payload_bytes: int = Field(default=8192, gt=0)
    input_schema: dict[str, str] = Field(min_length=1)

    @field_validator("allowed_roles")
    @classmethod
    def _normalize_tool_roles(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        cleaned = tuple(r.strip().lower() for r in value if r.strip())
        if not cleaned:
            raise ValueError("allowed_roles must contain at least one non-empty role")
        return cleaned

    @model_validator(mode="after")
    def _validate_poka_yoke_invariants(self) -> ToolSpec:
        if self.risk_level == ToolRiskLevel.STATE_MUTATING:
            if not self.requires_human_approval:
                raise ValueError("STATE_MUTATING tools must require human approval")
            if not self.required_approval_role or not self.required_approval_role.strip():
                raise ValueError("STATE_MUTATING tools must specify required_approval_role")
            if not self.idempotency_required:
                raise ValueError("STATE_MUTATING tools must require idempotency")
        else:
            if self.requires_human_approval:
                raise ValueError("READ_ONLY tools must not require human approval")
            if self.required_approval_role is not None:
                raise ValueError("READ_ONLY tools must not define required_approval_role")
            if self.max_rows is None or self.max_rows <= 0:
                raise ValueError("READ_ONLY tools must define max_rows > 0")
        return self


class ToolRegistry(BaseModel):
    """Validated ACI tool catalog loaded from YAML."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    version: str = Field(min_length=1)
    tools: tuple[ToolSpec, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_unique_names(self) -> ToolRegistry:
        seen: set[str] = set()
        for tool in self.tools:
            if tool.name in seen:
                raise ValueError(f"Duplicate tool name in registry: {tool.name}")
            seen.add(tool.name)
        return self

    def get(self, name: str) -> ToolSpec:
        """Return tool specification by exact name or raise KeyError."""
        for tool in self.tools:
            if tool.name == name:
                return tool
        raise KeyError(f"Unknown tool: {name}")

    @classmethod
    def from_yaml(cls, path: Path) -> ToolRegistry:
        """Load and strictly validate a ToolRegistry YAML manifest."""
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        return cls.model_validate(raw)
