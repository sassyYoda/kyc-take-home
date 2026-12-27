"""One-command CLI to generate disjoint synthetic KYC train & dev datasets.

Usage:
    python3 -m kyc.data.generate_train \
        --train-out data/train/train_cases.jsonl \
        --dev-out data/train/dev_cases.jsonl \
        [--count 2000] [--seed 20260401]

Also writes `train_summary.json` next to `--train-out`, validates all cases
against Pydantic + Draft 2020-12 JSON Schema, and automatically audits train vs
`data/eval/eval_cases.jsonl` via `kyc.eval.contamination.audit_contamination`,
saving `contamination_report.json` and exiting non-zero on any leak.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

from kyc.data.train_generator import (
    DEV_SEED,
    TRAIN_SEED,
    generate_dev_cases,
    generate_train_cases,
)
from kyc.data.train_pools import assert_disjoint_from_eval_pools
from kyc.eval.contamination import audit_contamination
from kyc.schema import EvalCase, KYCDecision, load_json_schema


def _write_jsonl(path: Path, cases: list[EvalCase]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        json.dumps(case.model_dump(mode="json"), ensure_ascii=False)
        for case in cases
    ]
    payload = "\n".join(lines) + ("\n" if lines else "")
    path.write_text(payload, encoding="utf-8")
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _validate_cases(cases: list[EvalCase], validator: Draft202012Validator) -> None:
    for case in cases:
        gt_dict = case.ground_truth.model_dump(mode="json")
        KYCDecision.model_validate(gt_dict)
        validator.validate(gt_dict)


def _summarize_cases(cases: list[EvalCase]) -> dict[str, Any]:
    strata = Counter(c.stratum for c in cases)
    decisions = Counter(c.ground_truth.decision.value for c in cases)
    tiers = Counter(c.ground_truth.risk_tier.tier.value for c in cases)
    disps = Counter(
        f.disposition.value
        for c in cases
        for f in c.ground_truth.screening
    )
    layouts = Counter(str(c.metadata.get("layout_id", "")) for c in cases)
    mrz_fmts = Counter(str(c.metadata.get("mrz_format", "")) for c in cases)
    countries = Counter(str(c.metadata.get("country_code", "")) for c in cases)
    return {
        "total_cases": len(cases),
        "adversarial_count": sum(1 for c in cases if c.is_adversarial),
        "stratum_counts": dict(sorted(strata.items())),
        "decision_distribution": dict(sorted(decisions.items())),
        "risk_tier_distribution": dict(sorted(tiers.items())),
        "screening_disposition_distribution": dict(sorted(disps.items())),
        "layout_counts": dict(sorted(layouts.items())),
        "mrz_format_counts": dict(sorted(mrz_fmts.items())),
        "country_counts": dict(sorted(countries.items())),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate strictly disjoint synthetic KYC train and dev JSONL datasets."
    )
    parser.add_argument(
        "--train-out",
        type=Path,
        default=Path("data/train/train_cases.jsonl"),
        help="Output path for training JSONL.",
    )
    parser.add_argument(
        "--dev-out",
        type=Path,
        default=Path("data/train/dev_cases.jsonl"),
        help="Output path for dev JSONL.",
    )
    parser.add_argument(
        "--count",
        type=int,
        default=2000,
        help="Number of training cases to generate (default: 2000).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=TRAIN_SEED,
        help=f"RNG seed for training cases (default: {TRAIN_SEED}).",
    )
    parser.add_argument(
        "--dev-count",
        type=int,
        default=50,
        help="Number of dev cases to generate (default: 50).",
    )
    parser.add_argument(
        "--dev-seed",
        type=int,
        default=DEV_SEED,
        help=f"RNG seed for dev cases (default: {DEV_SEED}).",
    )
    parser.add_argument(
        "--eval-path",
        type=Path,
        default=Path("data/eval/eval_cases.jsonl"),
        help="Path to eval JSONL for automatic contamination audit.",
    )
    parser.add_argument(
        "--jaccard-threshold",
        type=float,
        default=0.35,
        help="5-gram Jaccard threshold for contamination check (default: 0.35).",
    )
    args = parser.parse_args(argv)

    assert_disjoint_from_eval_pools()

    schema = load_json_schema()
    Draft202012Validator.check_schema(schema)
    validator = Draft202012Validator(schema)

    train_cases = generate_train_cases(count=args.count, seed=args.seed)
    dev_cases = generate_dev_cases(count=args.dev_count, seed=args.dev_seed)

    _validate_cases(train_cases, validator)
    _validate_cases(dev_cases, validator)

    train_sha = _write_jsonl(args.train_out, train_cases)
    dev_sha = _write_jsonl(args.dev_out, dev_cases)

    summary: dict[str, Any] = {
        "train_seed": args.seed,
        "dev_seed": args.dev_seed,
        "train_file": str(args.train_out),
        "dev_file": str(args.dev_out),
        "train_sha256": train_sha,
        "dev_sha256": dev_sha,
        "train": _summarize_cases(train_cases),
        "dev": _summarize_cases(dev_cases),
    }

    contam_report: dict[str, Any] | None = None
    dev_contam_passed: bool | None = None
    if args.eval_path.exists():
        contam_report = audit_contamination(
            args.train_out,
            args.eval_path,
            jaccard_threshold=args.jaccard_threshold,
        )
        report_path = args.train_out.parent / "contamination_report.json"
        report_path.write_text(json.dumps(contam_report, indent=2) + "\n", encoding="utf-8")

        dev_report = audit_contamination(
            args.dev_out,
            args.eval_path,
            jaccard_threshold=args.jaccard_threshold,
        )
        dev_contam_passed = bool(dev_report["passed"])
        summary["contamination_audit"] = {
            "eval_path": str(args.eval_path),
            "train_passed": bool(contam_report["passed"]),
            "train_max_5gram_jaccard": contam_report["max_5gram_jaccard"],
            "dev_passed": dev_contam_passed,
            "dev_max_5gram_jaccard": dev_report["max_5gram_jaccard"],
            "report_file": str(report_path),
        }

    summary_path = args.train_out.parent / "train_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(summary, indent=2))
    if contam_report is not None and not contam_report["passed"]:
        print("ERROR: Train/eval contamination detected!", file=sys.stderr)
        return 1
    if dev_contam_passed is False:
        print("ERROR: Dev/eval contamination detected!", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
