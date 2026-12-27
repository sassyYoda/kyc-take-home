"""Stage 3 black-box distillation & Evidence-Anchored On-Policy Repair (EAOR)."""

from __future__ import annotations

from typing import Any

__all__ = [
    "EAOR_SYSTEM_PROMPT",
    "run_eaor_repair",
    "run_hard_case_mine",
    "run_rejection_arbitrate",
    "run_teacher_sft",
]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from kyc.distill import pipeline

        return getattr(pipeline, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
