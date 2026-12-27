"""Deterministic evaluation harness, judge interface, contamination auditor, and reproducer."""

from __future__ import annotations

from typing import Any

from kyc.eval.judge import NarrativeJudge
from kyc.eval.metrics import (
    DECISION_CLASSES,
    IDENTITY_FIELD_NAMES,
    RISK_ORDINAL,
    SCREENING_CLASSES,
    check_policy_invariants,
    count_sentences,
    deterministic_unsupported_claims,
    extract_json_object,
    score_case,
    score_predictions,
    split_sentences,
    validate_decision,
)

__all__ = [
    "DECISION_CLASSES",
    "IDENTITY_FIELD_NAMES",
    "NarrativeJudge",
    "RISK_ORDINAL",
    "SCREENING_CLASSES",
    "audit_contamination",
    "check_policy_invariants",
    "count_sentences",
    "deterministic_unsupported_claims",
    "extract_json_object",
    "reproduce_benchmark",
    "score_case",
    "score_predictions",
    "split_sentences",
    "validate_decision",
]


def __getattr__(name: str) -> Any:
    if name == "audit_contamination":
        from kyc.eval.contamination import audit_contamination

        return audit_contamination
    if name == "reproduce_benchmark":
        from kyc.eval.reproduce import reproduce_benchmark

        return reproduce_benchmark
    raise AttributeError(f"module 'kyc.eval' has no attribute {name!r}")
