"""Idempotent cost backfill utility for ModelPredictionRecord JSONL files.

Recomputes ``cost_usd`` from ``input_tokens`` and ``output_tokens`` using
``lookup_pricing_per_1m`` and ``estimate_cost_usd`` in ``kyc.bench.runner``.
Explicitly refuses any path inside the active background GPU training
directories under ``results/stage3/``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Final

from kyc.bench.runner import estimate_cost_usd, lookup_pricing_per_1m
from kyc.schema import ModelPredictionRecord

EXCLUDED_ACTIVE_DIRS: Final[tuple[Path, ...]] = (
    Path("results/stage3/fullft_8b_cluster"),
    Path("results/stage3/fullft_4b_cluster"),
    Path("results/stage3/fullft_1_7b_cluster"),
    Path("results/stage3/master_sft_v1v2"),
    Path("results/stage3/opd_235b"),
)

_MODEL_RECORD_FIELDS: Final[frozenset[str]] = frozenset(
    ModelPredictionRecord.model_fields.keys()
)


def _contains_subsequence(parts: tuple[str, ...], target: tuple[str, ...]) -> bool:
    n = len(target)
    if n == 0 or len(parts) < n:
        return False
    return any(parts[i : i + n] == target for i in range(len(parts) - n + 1))


def _assert_not_excluded(path: Path) -> None:
    """Raise ``ValueError`` if ``path`` or its resolved target lies in an excluded GPU dir."""
    resolved = path.resolve()
    for excl in EXCLUDED_ACTIVE_DIRS:
        excl_resolved = excl.resolve()
        if resolved == excl_resolved or excl_resolved in resolved.parents:
            raise ValueError(
                f"Refusing to access excluded active GPU directory: {path} (matches {excl})"
            )
        if _contains_subsequence(path.parts, excl.parts) or _contains_subsequence(
            resolved.parts, excl.parts
        ):
            raise ValueError(
                f"Refusing to access excluded active GPU directory: {path} (matches {excl})"
            )


def _atomic_write_lines(path: Path, lines: list[str]) -> None:
    """Atomically replace ``path`` with ``lines`` written via a same-directory temp file."""
    content = "\n".join(lines) + ("\n" if lines else "")
    fd, tmp_name = tempfile.mkstemp(
        dir=str(path.parent),
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        try:
            mode = path.stat().st_mode & 0o777
        except OSError:
            mode = 0o644
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp_path, mode)
        os.replace(tmp_path, path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def backfill_jsonl_costs(
    path: Path,
    *,
    dry_run: bool = False,
    models: set[str] | None = None,
) -> dict[str, Any]:
    """Recompute ``cost_usd`` in a canonical ``ModelPredictionRecord`` JSONL file."""
    path = Path(path)
    _assert_not_excluded(path)

    if path.is_symlink():
        return {
            "path": str(path),
            "skipped": True,
            "reason": "symlink",
            "dry_run": dry_run,
            "rewritten": False,
            "total_records": 0,
            "updated_records": 0,
            "old_total_cost_usd": 0.0,
            "new_total_cost_usd": 0.0,
            "models_updated": [],
        }

    if not path.is_file():
        raise FileNotFoundError(f"JSONL file not found: {path}")

    out_lines: list[str] = []
    total_records = 0
    updated_records = 0
    old_total_cost = 0.0
    new_total_cost = 0.0
    models_updated: set[str] = set()

    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            stripped = raw.strip()
            if not stripped:
                continue
            try:
                rec = ModelPredictionRecord.model_validate_json(stripped)
            except Exception as exc:
                raise ValueError(
                    f"Invalid ModelPredictionRecord on line {line_no} of {path}: {exc}"
                ) from exc

            total_records += 1
            old_cost = float(rec.cost_usd)
            old_total_cost += old_cost

            in_rate, out_rate = lookup_pricing_per_1m(rec.model_id)
            should_consider = (in_rate, out_rate) != (0.0, 0.0) and (
                models is None or rec.model_id in models
            )
            if should_consider:
                recomputed = estimate_cost_usd(
                    rec.input_tokens, rec.output_tokens, in_rate, out_rate
                )
            else:
                recomputed = old_cost

            new_total_cost += recomputed
            if should_consider and recomputed != old_cost:
                updated_records += 1
                models_updated.add(rec.model_id)
                raw_obj = json.loads(stripped)
                if set(raw_obj.keys()) - _MODEL_RECORD_FIELDS:
                    raw_obj["cost_usd"] = recomputed
                    out_lines.append(json.dumps(raw_obj, ensure_ascii=False))
                else:
                    updated_rec = rec.model_copy(update={"cost_usd": recomputed})
                    out_lines.append(updated_rec.model_dump_json())
            else:
                out_lines.append(stripped)

    rewritten = False
    if updated_records > 0 and not dry_run:
        _atomic_write_lines(path, out_lines)
        rewritten = True

    return {
        "path": str(path),
        "skipped": False,
        "reason": None,
        "dry_run": dry_run,
        "rewritten": rewritten,
        "total_records": total_records,
        "updated_records": updated_records,
        "old_total_cost_usd": round(old_total_cost, 8),
        "new_total_cost_usd": round(new_total_cost, 8),
        "models_updated": sorted(models_updated),
    }


def backfill_paths(
    paths: Sequence[Path],
    *,
    dry_run: bool = False,
    models: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Backfill costs across a sequence of JSONL paths (or directories of JSONLs)."""
    results: list[dict[str, Any]] = []
    for raw_path in paths:
        p = Path(raw_path)
        _assert_not_excluded(p)
        if p.is_dir():
            for child in sorted(p.glob("*.jsonl")):
                results.append(backfill_jsonl_costs(child, dry_run=dry_run, models=models))
        else:
            results.append(backfill_jsonl_costs(p, dry_run=dry_run, models=models))
    return results


def _parse_models_arg(raw_models: list[str] | None) -> set[str] | None:
    if not raw_models:
        return None
    parsed = {m.strip() for item in raw_models for m in item.split(",") if m.strip()}
    return parsed or None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Idempotently backfill cost_usd in ModelPredictionRecord JSONL files."
    )
    parser.add_argument(
        "--paths",
        nargs="+",
        type=Path,
        required=True,
        help="JSONL file(s) or directories to backfill.",
    )
    parser.add_argument(
        "--models",
        nargs="*",
        default=None,
        help="Optional exact model_id filter(s) (space- or comma-separated).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Compute updated costs without rewriting files.",
    )
    args = parser.parse_args(argv)
    models = _parse_models_arg(args.models)
    summaries = backfill_paths(args.paths, dry_run=args.dry_run, models=models)
    for item in summaries:
        if item["skipped"]:
            print(f"[SKIP:{item['reason']}] {item['path']}")
            continue
        mode = "DRY-RUN" if item["dry_run"] else ("UPDATED" if item["rewritten"] else "UNCHANGED")
        print(
            f"[{mode}] {item['path']}: "
            f"{item['updated_records']}/{item['total_records']} records updated, "
            f"total_cost=${item['old_total_cost_usd']:.4f} -> ${item['new_total_cost_usd']:.4f}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
