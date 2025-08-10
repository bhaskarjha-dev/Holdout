"""Embedded schemas for consumed contracts C1, C3, C4, and C5."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field

# --- Contract C1: Corpus Snapshot ---

C1Redistribution = Literal["allowed", "permission-required", "link-only", "unknown"]


class C1Clause(BaseModel):
    """Single regulatory clause within a C1 snapshot."""

    clause_id: str = Field(min_length=1)
    heading: str = ""
    text: str = ""
    text_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    first_snapshot: str
    last_snapshot: str


class C1Document(BaseModel):
    """Regulatory or synthetic tenant document metadata under Contract C1."""

    doc_id: str = Field(min_length=1)
    issuer: Literal["RBI", "SEBI", "SYNTHETIC"]
    version: str = Field(min_length=1)
    issued_on: str
    effective_from: str
    supersedes: list[str] = Field(default_factory=list)
    superseded_by: str | None = None
    amended_by: list[str] = Field(default_factory=list)
    applies_to: list[str] = Field(default_factory=list)
    source_url: str
    fetched_at: str
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    redistribution: C1Redistribution = "allowed"
    tenant_id: str | None = None
    acl: list[str] = Field(default_factory=list)
    synthetic: bool = False
    clauses: list[C1Clause] = Field(default_factory=list)


class C1CorpusManifest(BaseModel):
    """Corpus snapshot manifest matching Contract C1."""

    snapshot_tag: str = Field(min_length=1)
    created_at: datetime
    documents: list[C1Document] = Field(default_factory=list)


# --- Contract C3: Retrieval & Answer API ---


class C3Citation(BaseModel):
    """Single grounded citation inside a Contract C3 answer."""

    doc_id: str = Field(min_length=1)
    clause_id: str = Field(min_length=1)
    span: str
    quote: str
    link_url: str | None = None


class C3Usage(BaseModel):
    """Token and INR cost accounting block in Contract C3."""

    input_tokens: int = Field(ge=0)
    cached_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(ge=0)
    cost_inr: float = Field(ge=0.0)
    latency_ms: float = Field(ge=0.0)


class C3RagAnswerPayload(BaseModel):
    """Canonical Contract C3 /v1/answer response payload."""

    answer: str
    citations: list[C3Citation] = Field(default_factory=list)
    refused: bool = False
    refusal_code: str | None = None
    snapshot_tag: str
    as_of: str | None = None
    disclaimer: str = ""
    usage: C3Usage
    trace_id: str = Field(min_length=1)


# --- Contract C4: Agent Run Lifecycle & Event Stream ---

C4RunState = Literal[
    "created",
    "running",
    "awaiting_approval",
    "completed",
    "failed",
    "cancelled",
    "rejected",
]

C4EventType = Literal[
    "run.started",
    "run.resumed",
    "text.delta",
    "tool_call.started",
    "tool_call.finished",
    "approval.requested",
    "approval.decided",
    "citation",
    "usage",
    "error",
    "run.finished",
]


class ApprovalPreview(BaseModel):
    """Human-readable preview of a pending external write action."""

    system: str
    operation: str
    title: str
    fields: dict[str, Any] = Field(default_factory=dict)


class ApprovalRequestedPayload(BaseModel):
    """Payload for C4 approval.requested event."""

    approval_id: str = Field(min_length=1)
    action_hash: str = Field(min_length=1)
    tool_name: str = Field(min_length=1)
    preview: ApprovalPreview
    risk: Literal["low", "medium", "high", "critical"] = "high"
    expires_at: datetime | None = None


class ApprovalDecidedPayload(BaseModel):
    """Payload for C4 approval.decided event."""

    approval_id: str = Field(min_length=1)
    action_hash: str = Field(min_length=1)
    approver_sub: str = Field(min_length=1)
    decision: Literal["approved", "rejected"]
    reason: str = ""
    receipt_jti: str | None = None


class ToolCallFinishedPayload(BaseModel):
    """Payload for C4 tool_call.finished event."""

    name: str = Field(min_length=1)
    redacted_args: dict[str, Any] = Field(default_factory=dict)
    result_summary: str = ""
    duration_ms: float = Field(default=0.0, ge=0.0)
    is_write: bool = False
    idempotency_key: str | None = None
    approval_id: str | None = None
    action_hash: str | None = None
    tenant_id: str | None = None
    accessed_acl: list[str] = Field(default_factory=list)


class C4RunEvent(BaseModel):
    """Canonical Contract C4 event envelope."""

    run_id: str = Field(min_length=1)
    seq: int = Field(ge=0)
    timestamp: datetime
    trace_id: str = Field(min_length=1)
    type: C4EventType
    payload: dict[str, Any] = Field(default_factory=dict)


# --- Contract C5: Model Aliases & prices.yaml ---


class ModelPriceEntry(BaseModel):
    """Per-model token pricing in USD per 1M tokens."""

    provider: str
    input_per_1m_usd: float = Field(ge=0.0)
    cached_per_1m_usd: float = Field(ge=0.0)
    output_per_1m_usd: float = Field(ge=0.0)
    free_tier_available: bool = False
    notes: str = ""


class PricesTable(BaseModel):
    """Committed prices.yaml model rate table."""

    as_of_date: str = Field(min_length=1)
    usd_to_inr: float = Field(gt=0.0)
    source_urls: list[str] = Field(default_factory=list)
    models: dict[str, ModelPriceEntry]

    @classmethod
    def from_yaml_path(cls, path: str | Any) -> PricesTable:
        with open(path, encoding="utf-8") as fh:
            raw = yaml.safe_load(fh)
        return cls.model_validate(raw)

    def compute_cost(
        self,
        model_id: str,
        *,
        input_tokens: int,
        output_tokens: int,
        cached_tokens: int = 0,
    ) -> tuple[float, float]:
        """Return (cost_usd, cost_inr) deterministically from list rates."""
        entry = self.models.get(model_id)
        if entry is None:
            return 0.0, 0.0
        uncached_in = max(0, input_tokens - cached_tokens)
        cost_usd = (
            (uncached_in / 1_000_000.0) * entry.input_per_1m_usd
            + (cached_tokens / 1_000_000.0) * entry.cached_per_1m_usd
            + (output_tokens / 1_000_000.0) * entry.output_per_1m_usd
        )
        cost_inr = cost_usd * self.usd_to_inr
        return round(cost_usd, 8), round(cost_inr, 6)


class ModelAliasEntry(BaseModel):
    """Single alias entry in models.yaml."""

    provider: Literal["gemini", "anthropic", "openai", "openai_compat", "local"]
    model: str = Field(min_length=1)
    base_url: str | None = None
    api_key_env: str | None = None
    supports_sampling_params: bool = False
    temperature: float | None = None
    max_rpm: int = Field(default=15, ge=1)
    max_tpm: int = Field(default=250_000, ge=1)
    max_rpd: int = Field(default=1000, ge=1)
    fallback: str | None = None


class ModelsConfig(BaseModel):
    """Canonical models.yaml configuration."""

    schema_version: str = "1.0.0"
    default_provider: str = "gemini"
    aliases: dict[str, ModelAliasEntry]

    @classmethod
    def from_yaml_path(cls, path: str | Any) -> ModelsConfig:
        with open(path, encoding="utf-8") as fh:
            raw = yaml.safe_load(fh)
        return cls.model_validate(raw)
