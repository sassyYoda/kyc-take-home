"""Stage 2 public KYC/AML domain adaptation corpus builder."""

from __future__ import annotations

from typing import Any

__all__ = ["REQUIRED_TOPICS", "build_domain_corpus", "write_domain_corpus"]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from kyc.domain import corpus

        return getattr(corpus, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
