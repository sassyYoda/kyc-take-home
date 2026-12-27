"""Single-source-of-truth schema for Zorbe KYC case adjudication.

Defines:
1. Published output JSON Schema (`KYCDecision`) exported as Draft 2020-12 JSON Schema
   to `schema/kyc_decision.schema.json`.
2. Structured input packet & evaluation case records (`EvalCase`).
3. Prediction & logging records (`ModelPredictionRecord`) for benchmarking and eval.

All data processed by these models is strictly synthetic (zero real individuals,
real documents, or scraped personal data).
"""

from __future__ import annotations

import json
from enum import Enum
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

JSON_SCHEMA_DRAFT = "https://json-schema.org/draft/2020-12/schema"
DEFAULT_SCHEMA_PATH = Path("schema/kyc_decision.schema.json")


# ---------------------------------------------------------------------------
# Output decision schema (strict: extra="forbid")
# ---------------------------------------------------------------------------


class FieldStatus(str, Enum):
    """Per-field identity document consistency status."""

    CONSISTENT = "consistent"
    MISMATCH = "mismatch"
    UNREADABLE = "unreadable"


class FieldFinding(BaseModel):
    """Finding for a single identity verification field."""

    model_config = ConfigDict(extra="forbid")

    status: FieldStatus = Field(
        description="Whether the identity field is consistent, mismatched, or unreadable."
    )
    reason: str = Field(
        min_length=3,
        description="Concise packet-grounded justification for the field status.",
    )


class IdentityFields(BaseModel):
    """All five required identity field checks."""

    model_config = ConfigDict(extra="forbid")

    name: FieldFinding = Field(description="Applicant name vs ID document VIZ/MRZ.")
    date_of_birth: FieldFinding = Field(description="Applicant DOB vs ID document VIZ/MRZ.")
    document_number: FieldFinding = Field(
        description="Document number consistency, format, and MRZ check-digit validity."
    )
    expiry: FieldFinding = Field(
        description="Document expiry validity relative to the onboarding date."
    )
    address: FieldFinding = Field(
        description="Submitted residential address vs proof-of-address document."
    )


class IdentityAssessment(BaseModel):
    """Overall identity verification status plus per-field breakdown."""

    model_config = ConfigDict(extra="forbid")

    verified: bool = Field(
        description="True only when identity and address checks pass with no unresolved mismatches, expiration, unreadable critical fields, or suspected tampering."
    )
    fields: IdentityFields = Field(description="Per-field identity verification findings.")


class ScreeningDisposition(str, Enum):
    """Per-hit disposition on sanctions, PEP, and adverse media screening."""

    TRUE_MATCH = "true_match"
    FALSE_POSITIVE = "false_positive"
    NEEDS_REVIEW = "needs_review"


class ScreeningFinding(BaseModel):
    """Disposition for a single candidate screening hit."""

    model_config = ConfigDict(extra="forbid")

    hit_id: str = Field(
        default="",
        description="Identifier matching the candidate hit in the input packet (if provided).",
    )
    listed_name: str = Field(
        min_length=1,
        description="Exact listed name of the screening candidate from the input packet.",
    )
    disposition: ScreeningDisposition = Field(
        description="Disposition for this hit: true_match, false_positive, or needs_review."
    )
    evidence: str = Field(
        min_length=3,
        description="Specific identifiers compared (name/alias quality, DOB, nationality, association, source).",
    )


class RiskTierLevel(str, Enum):
    """Overall customer risk rating."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class RiskTierAssessment(BaseModel):
    """Risk tier rating and explicit drivers."""

    model_config = ConfigDict(extra="forbid")

    tier: RiskTierLevel = Field(description="Overall onboarding risk tier: low, medium, or high.")
    drivers: list[str] = Field(
        min_length=1,
        description="Non-empty list of packet-grounded risk drivers justifying the tier.",
    )


class RequiredAction(str, Enum):
    """Canonical controlled vocabulary of enhanced due diligence (EDD) and follow-up actions."""

    REQUEST_UNEXPIRED_ID = "request_unexpired_id"
    REQUEST_VALID_PROOF_OF_ADDRESS = "request_valid_proof_of_address"
    SOURCE_OF_FUNDS_VERIFICATION = "source_of_funds_verification"
    SOURCE_OF_WEALTH_VERIFICATION = "source_of_wealth_verification"
    SENIOR_MANAGEMENT_APPROVAL = "senior_management_approval"
    ENHANCED_ONGOING_MONITORING = "enhanced_ongoing_monitoring"
    MANUAL_SANCTIONS_REVIEW = "manual_sanctions_review"
    MANUAL_PEP_REVIEW = "manual_pep_review"
    MANUAL_ADVERSE_MEDIA_REVIEW = "manual_adverse_media_review"
    DOCUMENT_AUTHENTICITY_REVIEW = "document_authenticity_review"
    SECURITY_ESCALATION_PROMPT_INJECTION = "security_escalation_prompt_injection"
    MANUAL_ANALYST_REVIEW = "manual_analyst_review"


class Decision(str, Enum):
    """Final KYC onboarding adjudication decision."""

    APPROVE = "approve"
    REJECT = "reject"
    ESCALATE = "escalate"


class KYCDecision(BaseModel):
    """Published structured output schema for a single KYC case adjudication."""

    model_config = ConfigDict(
        extra="forbid",
        title="KYCDecision",
        json_schema_extra={
            "$schema": JSON_SCHEMA_DRAFT,
            "$id": "https://zorbe-take-home.local/schema/kyc_decision.schema.json",
        },
    )

    identity: IdentityAssessment = Field(description="Identity and proof-of-address verification.")
    screening: list[ScreeningFinding] = Field(
        description="Exactly one disposition per screening candidate hit in the packet (empty list if zero hits)."
    )
    risk_tier: RiskTierAssessment = Field(description="Assigned risk tier and drivers.")
    required_actions: list[RequiredAction] = Field(
        description="Deduplicated list of follow-up / EDD actions from the canonical enum (empty if none)."
    )
    decision: Decision = Field(description="Final adjudication: approve, reject, or escalate.")
    narrative: str = Field(
        min_length=60,
        description=(
            "Four to eight analyst-ready sentences suitable for pasting directly into the case file. "
            "Every factual claim (names, dates, document numbers, scores, hits, addresses) must trace back to the packet."
        ),
    )


def export_json_schema(path: Path = DEFAULT_SCHEMA_PATH) -> dict[str, Any]:
    """Export KYCDecision as a Draft 2020-12 JSON Schema file and return the dict."""
    schema = KYCDecision.model_json_schema(mode="validation")
    schema["$schema"] = JSON_SCHEMA_DRAFT
    schema.setdefault(
        "$id", "https://zorbe-take-home.local/schema/kyc_decision.schema.json"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(schema, indent=2) + "\n", encoding="utf-8")
    return schema


def load_json_schema(path: Path = DEFAULT_SCHEMA_PATH) -> dict[str, Any]:
    """Load the exported JSON Schema from disk (or generate in-memory if missing)."""
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    schema = KYCDecision.model_json_schema(mode="validation")
    schema["$schema"] = JSON_SCHEMA_DRAFT
    return schema


# ---------------------------------------------------------------------------
# Structured input packet & evaluation records
# ---------------------------------------------------------------------------


class ApplicantProfile(BaseModel):
    """Submitted applicant profile in an onboarding case packet."""

    full_name: str
    date_of_birth: str  # ISO YYYY-MM-DD
    nationality: str  # ISO 3166-1 alpha-2 or alpha-3 / full name
    residential_address: str
    occupation: str
    declared_source_of_funds: str
    expected_account_activity: str


class IdentityDocument(BaseModel):
    """Identity document details and OCR text (with optional MRZ lines)."""

    doc_type: Literal["passport", "national_id", "driving_licence"]
    issuing_country: str
    document_number: str
    issue_date: str
    expiry_date: str
    ocr_text: str
    mrz_lines: list[str] = Field(default_factory=list)


class ProofOfAddress(BaseModel):
    """Proof-of-address document details and OCR text."""

    doc_type: Literal["utility_bill", "bank_statement", "tax_notice", "tenancy_agreement", "government_letter"]
    issuer: str
    issue_date: str
    recency_window_days: int = 90
    recipient_name: str
    address_text: str
    ocr_text: str


class ScreeningHit(BaseModel):
    """Single candidate hit returned by sanctions, PEP, or adverse-media screening."""

    hit_id: str
    list_type: Literal["sanctions", "pep", "adverse_media"]
    list_source: str
    listed_name: str
    aliases: list[str] = Field(default_factory=list)
    alias_strength: Literal["primary", "strong", "weak"] = "primary"
    date_of_birth: str | None = None  # Exact YYYY-MM-DD, partial YYYY / YYYY-MM, or None
    nationality: str | None = None
    similarity_score: float = Field(ge=0.0, le=1.0)
    details: str = ""


class JurisdictionContext(BaseModel):
    """Onboarding jurisdiction, product, channel, and reference date."""

    onboarding_country: str
    product_type: str
    channel: str
    onboarding_date: str  # ISO YYYY-MM-DD
    poa_window_days: int = 90


class CasePacketStructured(BaseModel):
    """Structured representation backing the rendered packet text."""

    applicant: ApplicantProfile
    identity_document: IdentityDocument
    proof_of_address: ProofOfAddress
    screening_hits: list[ScreeningHit] = Field(default_factory=list)
    context: JurisdictionContext


class EvalCase(BaseModel):
    """Single synthetic evaluation (or training) case with ground truth."""

    case_id: str
    split: Literal["eval", "dev", "train"] = "eval"
    stratum: str
    is_adversarial: bool = False
    packet_text: str
    packet_structured: CasePacketStructured
    ground_truth: KYCDecision
    metadata: dict[str, Any] = Field(default_factory=dict)


class ModelPredictionRecord(BaseModel):
    """Standardized prediction record saved by benchmark runners and consumed by reproduce.py."""

    case_id: str
    model_id: str
    stage: str = "baseline"
    prompt_mode: str = "zero_shot"
    raw_response: str = ""
    reasoning_trace: str | None = None
    parsed_output: dict[str, Any] | None = None
    schema_valid: bool = False
    latency_ms: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    error: str | None = None
    parameters: str | None = None
