"""CLI to deterministically generate the 250-case synthetic KYC evaluation set.

Usage:
    python3 -m kyc.eval.generate_eval --out data/eval/eval_cases.jsonl [--seed 20261018]

Writes:
    - `<out>` (JSONL with 250 EvalCase records)
    - sibling `eval_summary.json` containing counts, distributions, and sha256 digest
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from kyc.data.eval_generator import EVAL_SEED, generate_eval_cases
from kyc.schema import EvalCase


def write_eval_dataset(out_path: Path, seed: int = EVAL_SEED) -> dict[str, object]:
    """Generate eval cases, write JSONL and sibling eval_summary.json, and return summary."""
    cases: list[EvalCase] = generate_eval_cases(seed=seed)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    lines = [case.model_dump_json() for case in cases]
    payload = ("\n".join(lines) + "\n").encode("utf-8")
    out_path.write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()

    stratum_counts = dict(sorted(Counter(c.stratum for c in cases).items()))
    decision_dist = dict(sorted(Counter(c.ground_truth.decision.value for c in cases).items()))
    risk_tier_dist = dict(sorted(Counter(c.ground_truth.risk_tier.tier.value for c in cases).items()))
    screening_disp_dist = dict(
        sorted(
            Counter(
                f.disposition.value
                for c in cases
                for f in c.ground_truth.screening
            ).items()
        )
    )
    layout_counts = dict(sorted(Counter(str(c.metadata.get("layout_id", "")) for c in cases).items()))
    adversarial_count = sum(1 for c in cases if c.is_adversarial)

    summary: dict[str, object] = {
        "seed": seed,
        "output_file": str(out_path),
        "total_cases": len(cases),
        "adversarial_count": adversarial_count,
        "stratum_counts": stratum_counts,
        "decision_distribution": decision_dist,
        "risk_tier_distribution": risk_tier_dist,
        "screening_disposition_distribution": screening_disp_dist,
        "layout_counts": layout_counts,
        "sha256": digest,
    }

    summary_path = out_path.parent / "eval_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate synthetic KYC evaluation set JSONL + summary.")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/eval/eval_cases.jsonl"),
        help="Output JSONL path (default: data/eval/eval_cases.jsonl).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=EVAL_SEED,
        help=f"Deterministic RNG seed (default: {EVAL_SEED}).",
    )
    args = parser.parse_args(argv)
    summary = write_eval_dataset(out_path=args.out, seed=args.seed)
    print(
        f"Wrote {summary['total_cases']} eval cases to {args.out} "
        f"(sha256={str(summary['sha256'])[:12]}..., summary={args.out.parent / 'eval_summary.json'})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
