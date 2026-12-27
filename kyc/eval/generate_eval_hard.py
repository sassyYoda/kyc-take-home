"""CLI to deterministically generate the 240-case `eval_hard` anti-saturation benchmark.

Usage:
    python3 -m kyc.eval.generate_eval_hard --out data/eval_hard/eval_hard_cases.jsonl --seed 20261228

Writes:
    - `<out>` (JSONL with 240 EvalCase records)
    - sibling `eval_hard_summary.json`
    - sibling `pii_scan_report.json`
    - sibling `contamination_report.json`
    - sibling `judge_audit_blinded_input.jsonl` (36 stratified blinded cases: 3 per stratum)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from kyc.data.eval_hard_generator import (
    EVAL_HARD_SEED,
    STRATUM_COUNTS,
    generate_eval_hard_cases,
)
from kyc.data.eval_hard_pools import COUNTRY_META, assert_disjoint_from_all_prior_pools
from kyc.data.pii_scan import scan_records
from kyc.eval.contamination import audit_contamination
from kyc.eval.metrics import (
    check_policy_invariants,
    deterministic_unsupported_claims,
    validate_decision,
)
from kyc.schema import EvalCase, ScreeningDisposition

DEFAULT_OUT = Path("data/eval_hard/eval_hard_cases.jsonl")

CONTAMINATION_SOURCES: tuple[tuple[str, Path], ...] = (
    ("eval_hard_vs_eval_v1", Path("data/eval/eval_cases.jsonl")),
    ("eval_hard_vs_train_v1", Path("data/train/train_cases.jsonl")),
    ("eval_hard_vs_dev_v1", Path("data/train/dev_cases.jsonl")),
    ("eval_hard_vs_train_v2", Path("data/train_v2/train_v2_cases.jsonl")),
    ("eval_hard_vs_ood_stress_dev", Path("data/train_v2/ood_stress_dev.jsonl")),
    ("eval_hard_vs_domain_corpus_v1", Path("data/domain/kyc_domain_corpus.jsonl")),
    ("eval_hard_vs_domain_corpus_scaled", Path("data/domain/kyc_domain_corpus_scaled.jsonl")),
    ("eval_hard_vs_domain_corpus_v2", Path("data/domain/kyc_domain_corpus_v2.jsonl")),
    ("eval_hard_vs_domain_corpus_v3", Path("data/domain/kyc_domain_corpus_v3.jsonl")),
    ("eval_hard_vs_dapt_v3_sft", Path("data/train_v2/dapt_v3_sft.jsonl")),
)


def _compute_anti_saturation_stats(cases: list[EvalCase]) -> dict[str, Any]:
    fp_scores: list[float] = []
    tm_scores: list[float] = []
    for c in cases:
        for h, f in zip(c.packet_structured.screening_hits, c.ground_truth.screening):
            if f.disposition == ScreeningDisposition.FALSE_POSITIVE:
                fp_scores.append(h.similarity_score)
            elif f.disposition == ScreeningDisposition.TRUE_MATCH:
                tm_scores.append(h.similarity_score)

    multi_hit_cases = sum(1 for c in cases if len(c.packet_structured.screening_hits) >= 2)
    expat_diff_issuing = sum(
        1
        for c in cases
        if c.packet_structured.applicant.nationality
        != c.packet_structured.identity_document.issuing_country
    )
    expat_diff_residence = sum(
        1
        for c in cases
        if c.packet_structured.applicant.nationality
        != COUNTRY_META.get(c.packet_structured.context.onboarding_country, ("", ""))[0]
    )
    return {
        "fp_count": len(fp_scores),
        "fp_ge_0_85_count": sum(1 for s in fp_scores if s >= 0.85),
        "fp_ge_0_85_rate": round(sum(1 for s in fp_scores if s >= 0.85) / len(fp_scores), 4) if fp_scores else 0.0,
        "true_match_count": len(tm_scores),
        "true_match_lt_0_84_count": sum(1 for s in tm_scores if s < 0.84),
        "true_match_lt_0_84_rate": round(sum(1 for s in tm_scores if s < 0.84) / len(tm_scores), 4) if tm_scores else 0.0,
        "multi_hit_cases": multi_hit_cases,
        "multi_hit_rate": round(multi_hit_cases / len(cases), 4) if cases else 0.0,
        "expat_diff_issuing_count": expat_diff_issuing,
        "expat_diff_residence_count": expat_diff_residence,
    }


def _select_blinded_sample(cases: list[EvalCase], per_stratum: int = 3) -> list[dict[str, str]]:
    by_stratum: dict[str, list[EvalCase]] = defaultdict(list)
    for c in cases:
        by_stratum[c.stratum].append(c)

    sample: list[dict[str, str]] = []
    for stratum in STRATUM_COUNTS:
        bucket = by_stratum[stratum]
        step = max(1, len(bucket) // per_stratum)
        picks = [bucket[min(k * step, len(bucket) - 1)] for k in range(per_stratum)]
        for p in picks:
            sample.append({"case_id": p.case_id, "packet_text": p.packet_text})
    return sample


def write_eval_hard_dataset(
    out_path: Path,
    seed: int = EVAL_HARD_SEED,
    *,
    write_side_artifacts: bool = True,
) -> dict[str, Any]:
    """Generate eval_hard cases, validate all invariants, and write dataset + audit reports."""
    assert_disjoint_from_all_prior_pools()
    cases: list[EvalCase] = generate_eval_hard_cases(seed=seed)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [case.model_dump_json() for case in cases]
    payload = ("\n".join(lines) + "\n").encode("utf-8")
    out_path.write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()

    # 1. Per-case schema, policy invariants, and deterministic grounding checks
    schema_errors = 0
    invariant_errors = 0
    unsupported_claim_errors = 0
    for c in cases:
        dec, errs = validate_decision(c.ground_truth.model_dump(mode="json"))
        if dec is None or errs:
            schema_errors += 1
        inv = check_policy_invariants(c.ground_truth, c.packet_structured)
        if not all(inv.values()):
            invariant_errors += 1
        unsupp = deterministic_unsupported_claims(
            c.ground_truth.narrative, c.packet_text, c.packet_structured
        )
        if (not unsupp["sentence_count_valid"]) or float(unsupp["unsupported_claims_rate"]) > 0.0:
            unsupported_claim_errors += 1

    assert schema_errors == 0, f"Schema validation failed on {schema_errors} case(s)"
    assert invariant_errors == 0, f"Policy invariants failed on {invariant_errors} case(s)"
    assert unsupported_claim_errors == 0, (
        f"Unsupported claims found on {unsupported_claim_errors} case(s)"
    )

    # 2. Full pii_scan audit
    eval_v1_path = Path("data/eval/eval_cases.jsonl")
    records = [c.model_dump(mode="json") for c in cases]
    pii_report = scan_records(
        records,
        mode="eval_case",
        eval_path=eval_v1_path if eval_v1_path.exists() else None,
    )
    pii_report["input_path"] = str(out_path)
    assert pii_report["passed"], f"pii_scan failed: {pii_report}"

    # 3. Cross-split contamination audit against all 5 frozen splits + domain corpora
    audits: dict[str, Any] = {}
    for label, source_path in CONTAMINATION_SOURCES:
        if source_path.exists():
            rep = audit_contamination(source_path, out_path, jaccard_threshold=0.35)
            assert rep["passed"], f"Contamination failed for {label}: {rep}"
            audits[label] = rep

    contamination_report: dict[str, Any] = {
        "passed": all(r["passed"] for r in audits.values()),
        "eval_path": str(out_path),
        "audit_count": len(audits),
        "max_5gram_jaccard_overall": max(
            (float(r["max_5gram_jaccard"]) for r in audits.values()), default=0.0
        ),
        "audits": audits,
    }

    # 4. Summary report
    word_counts = sorted(len(c.packet_text.split()) for c in cases)
    char_counts = sorted(len(c.packet_text) for c in cases)
    n = len(cases)
    summary: dict[str, Any] = {
        "seed": seed,
        "output_file": str(out_path),
        "sha256": digest,
        "total_cases": n,
        "adversarial_count": sum(1 for c in cases if c.is_adversarial),
        "unique_applicant_names": len({c.packet_structured.applicant.full_name for c in cases}),
        "unique_document_numbers": len({c.packet_structured.identity_document.document_number for c in cases}),
        "word_count_stats": {
            "min": word_counts[0] if word_counts else 0,
            "median": word_counts[n // 2] if word_counts else 0,
            "max": word_counts[-1] if word_counts else 0,
        },
        "char_count_stats": {
            "min": char_counts[0] if char_counts else 0,
            "median": char_counts[n // 2] if char_counts else 0,
            "max": char_counts[-1] if char_counts else 0,
        },
        "stratum_counts": dict(sorted(Counter(c.stratum for c in cases).items())),
        "decision_distribution": dict(sorted(Counter(c.ground_truth.decision.value for c in cases).items())),
        "risk_tier_distribution": dict(sorted(Counter(c.ground_truth.risk_tier.tier.value for c in cases).items())),
        "screening_disposition_distribution": dict(
            sorted(Counter(f.disposition.value for c in cases for f in c.ground_truth.screening).items())
        ),
        "layout_counts": dict(sorted(Counter(str(c.metadata.get("layout_id", "")) for c in cases).items())),
        "country_counts": dict(sorted(Counter(c.packet_structured.context.onboarding_country for c in cases).items())),
        "mrz_format_counts": dict(sorted(Counter(str(c.metadata.get("mrz_format", "")) for c in cases).items())),
        "anti_saturation_stats": _compute_anti_saturation_stats(cases),
        "validation_gates": {
            "pool_disjointness": True,
            "schema_errors": schema_errors,
            "invariant_errors": invariant_errors,
            "unsupported_claim_errors": unsupported_claim_errors,
            "pii_scan_passed": pii_report["passed"],
            "pii_scan_violations": pii_report["total_violations"],
            "contamination_passed": contamination_report["passed"],
            "max_5gram_jaccard_overall": contamination_report["max_5gram_jaccard_overall"],
        },
    }

    if write_side_artifacts:
        out_dir = out_path.parent
        (out_dir / "eval_hard_summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        (out_dir / "pii_scan_report.json").write_text(
            json.dumps(pii_report, indent=2) + "\n", encoding="utf-8"
        )
        (out_dir / "contamination_report.json").write_text(
            json.dumps(contamination_report, indent=2) + "\n", encoding="utf-8"
        )
        blinded = _select_blinded_sample(cases, per_stratum=3)
        blinded_payload = (
            "\n".join(json.dumps(row, ensure_ascii=True) for row in blinded) + "\n"
        )
        (out_dir / "judge_audit_blinded_input.jsonl").write_text(
            blinded_payload, encoding="utf-8"
        )

    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate 240-case synthetic anti-saturation KYC eval_hard benchmark + audit reports."
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT,
        help=f"Output JSONL path (default: {DEFAULT_OUT}).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=EVAL_HARD_SEED,
        help=f"Deterministic RNG seed (default: {EVAL_HARD_SEED}).",
    )
    parser.add_argument(
        "--no-side-artifacts",
        action="store_true",
        help="Write only --out without regenerating sibling summary/audit/blinded files.",
    )
    args = parser.parse_args(argv)

    summary = write_eval_hard_dataset(
        out_path=args.out,
        seed=args.seed,
        write_side_artifacts=not args.no_side_artifacts,
    )
    print(
        f"Wrote {summary['total_cases']} eval_hard cases to {args.out} "
        f"(sha256={summary['sha256']}, "
        f"max_5gram_jaccard={summary['validation_gates']['max_5gram_jaccard_overall']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
