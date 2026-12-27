"""Pure-Python tests for the Stage 2 scaled KYC/AML domain corpus generator."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

from kyc.data import eval_pools
from kyc.data.mrz import analyze_ocr_vs_tampering, verify_mrz
from kyc.domain.corpus import ALLOWED_KINDS, REQUIRED_TOPICS, build_domain_corpus
from kyc.domain.scale_corpus import (
    ADDRESS_COUNTRIES,
    DEFAULT_EVAL_PATH,
    DEFAULT_SEED,
    DEFAULT_TARGET_RECORDS,
    build_scaled_corpus,
    verify_no_eval_overlap,
)

_MRZ_LINE_RE = re.compile(r"^\s*Line [123]: ([A-Z0-9<]+)\s*$")
_VIZ_RE = re.compile(
    r"doc_number=([A-Z0-9]+),\s*dob=(\d{4}-\d{2}-\d{2}),\s*expiry=(\d{4}-\d{2}-\d{2}),\s*nationality=([A-Z]{3})"
)


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def _extract_mrz_block(text: str, section_header: str) -> list[str]:
    """Extract consecutive `Line N: ...` entries immediately after `section_header`."""
    lines = text.splitlines()
    for idx, ln in enumerate(lines):
        stripped = ln.strip()
        if stripped.startswith(section_header) or stripped.startswith(f"A: {section_header}"):
            extracted: list[str] = []
            for nxt in lines[idx + 1 :]:
                m = _MRZ_LINE_RE.match(nxt)
                if m:
                    extracted.append(m.group(1))
                elif extracted:
                    break
            return extracted
    return []


def test_seed_preservation_and_schema() -> None:
    seed = build_domain_corpus()
    scaled = build_scaled_corpus(target_records=DEFAULT_TARGET_RECORDS, seed=DEFAULT_SEED)
    assert len(scaled) == DEFAULT_TARGET_RECORDS
    assert scaled[: len(seed)] == seed

    doc_ids: set[str] = set()
    for rec in scaled:
        assert set(rec.keys()) == {"doc_id", "topic", "kind", "source_citation", "text"}
        assert rec["doc_id"] not in doc_ids
        doc_ids.add(rec["doc_id"])
        assert rec["topic"] in REQUIRED_TOPICS
        assert rec["kind"] in ALLOWED_KINDS
        assert rec["source_citation"].strip()
        assert rec["text"].strip()


def test_balanced_topics_and_token_budget() -> None:
    scaled = build_scaled_corpus(target_records=DEFAULT_TARGET_RECORDS, seed=DEFAULT_SEED)
    by_topic = Counter(r["topic"] for r in scaled)
    assert set(by_topic.keys()) == set(REQUIRED_TOPICS)
    assert all(count == 150 for count in by_topic.values()), dict(by_topic)

    approx_tokens = sum(len(r["text"]) for r in scaled) // 4
    assert 200_000 <= approx_tokens <= 300_000, f"Unexpected approx_tokens: {approx_tokens}"

    # Smaller / seed-only target_records edge cases
    seed_only = build_scaled_corpus(target_records=48, seed=DEFAULT_SEED)
    assert len(seed_only) == 48
    small = build_scaled_corpus(target_records=64, seed=DEFAULT_SEED)
    assert len(small) == 64
    small_topics = Counter(r["topic"] for r in small)
    assert all(count == 8 for count in small_topics.values())


def test_mrz_drills_live_verified() -> None:
    scaled = build_scaled_corpus(target_records=DEFAULT_TARGET_RECORDS, seed=DEFAULT_SEED)
    mrz_recs = [r for r in scaled if r["doc_id"].startswith("scaled-mrz-")]
    assert len(mrz_recs) == 144

    fmt_counts: Counter[str] = Counter()
    benign_ocr_count = 0
    tamper_count = 0

    for rec in mrz_recs:
        text = rec["text"]
        if (
            "Check-Digit Drill" in text
            or "Verify this fictional" in text
            or "Valid MRZ vs Altered VIZ" in text
        ):
            mrz_lines = _extract_mrz_block(text, "MRZ:")
            res = verify_mrz(mrz_lines)
            assert res.valid, f"{rec['doc_id']} invalid MRZ: {res.errors}"
            assert res.format in {"TD1", "TD2", "TD3"}
            fmt_counts[res.format] += 1
            assert any(
                res.fields["issuing_state"] == code for code in ("UTO", "XAA", "XBB")
            )
            assert res.fields["doc_number"].startswith("DOM")

            if "Valid MRZ vs Altered VIZ" in text:
                vm = _VIZ_RE.search(text)
                assert vm is not None, rec["doc_id"]
                viz = {
                    "doc_number": vm.group(1),
                    "dob": vm.group(2),
                    "expiry": vm.group(3),
                    "nationality": vm.group(4),
                }
                rep = analyze_ocr_vs_tampering(mrz_lines, viz_fields=viz)
                assert rep["classification"] == "suspected_tampering", (rec["doc_id"], rep)
                tamper_count += 1

        elif "OCR-B Confusion vs Tampering Analysis" in text:
            clean_lines = _extract_mrz_block(text, "Clean Reference MRZ:")
            scan_lines = _extract_mrz_block(text, "Scanned MRZ")
            assert verify_mrz(clean_lines).valid, rec["doc_id"]
            assert not verify_mrz(scan_lines).valid, rec["doc_id"]
            vm = _VIZ_RE.search(text)
            assert vm is not None, rec["doc_id"]
            viz = {
                "doc_number": vm.group(1),
                "dob": vm.group(2),
                "expiry": vm.group(3),
                "nationality": vm.group(4),
            }
            rep = analyze_ocr_vs_tampering(scan_lines, viz_fields=viz, max_ocr_edits=1)
            assert rep["classification"] == "benign_ocr_noise", (rec["doc_id"], rep)
            benign_ocr_count += 1

        elif "Non-OCR-B Check-Digit Failure" in text:
            scan_lines = _extract_mrz_block(text, "Scanned MRZ:")
            assert not verify_mrz(scan_lines).valid, rec["doc_id"]
            vm = _VIZ_RE.search(text)
            assert vm is not None, rec["doc_id"]
            viz = {
                "doc_number": vm.group(1),
                "dob": vm.group(2),
                "expiry": vm.group(3),
                "nationality": vm.group(4),
            }
            rep = analyze_ocr_vs_tampering(scan_lines, viz_fields=viz, max_ocr_edits=1)
            assert rep["classification"] == "suspected_tampering", (rec["doc_id"], rep)
            tamper_count += 1

        else:
            raise AssertionError(f"Unrecognized MRZ drill format: {rec['doc_id']}")

    assert fmt_counts["TD1"] > 0 and fmt_counts["TD2"] > 0 and fmt_counts["TD3"] > 0
    assert benign_ocr_count == 24
    assert tamper_count == 48


def test_country_and_schema_and_script_coverage() -> None:
    scaled = build_scaled_corpus(target_records=DEFAULT_TARGET_RECORDS, seed=DEFAULT_SEED)

    addr_recs = [r for r in scaled if r["doc_id"].startswith("scaled-addr-")]
    cited_countries = {
        re.search(r"\(([A-Z]{2})\)$", r["source_citation"]).group(1)  # type: ignore[union-attr]
        for r in addr_recs
    }
    assert cited_countries == set(ADDRESS_COUNTRIES)

    sanc_text = "\n".join(r["text"] for r in scaled if r["doc_id"].startswith("scaled-sanc-"))
    for marker in ("<DistinctParty", "<INDIVIDUAL>", "<sanctionEntity", '"weakAlias"'):
        assert marker in sanc_text

    tr_recs = [r for r in scaled if r["doc_id"].startswith("scaled-tr-")]
    tr_sources = "\n".join(r["source_citation"] for r in tr_recs)
    for script in ("arabic", "cyrillic", "chinese"):
        assert script in tr_sources


def test_determinism_and_seed_variation() -> None:
    a = build_scaled_corpus(target_records=120, seed=12345)
    b = build_scaled_corpus(target_records=120, seed=12345)
    c = build_scaled_corpus(target_records=120, seed=99999)
    assert a == b
    assert a[:48] == c[:48]
    assert a[48:] != c[48:]


def test_zero_overlap_against_eval_pools_and_eval_cases() -> None:
    # Ensure generator never imports eval_pools directly.
    src = Path("kyc/domain/scale_corpus.py").read_text(encoding="utf-8")
    assert "from kyc.data.eval_pools" not in src
    assert "import eval_pools" not in src

    scaled = build_scaled_corpus(target_records=DEFAULT_TARGET_RECORDS, seed=DEFAULT_SEED)

    # Disjointness vs eval_pools.py entities
    forbidden_names: set[str] = set()
    for p in eval_pools.ALL_EVAL_NAMES:
        forbidden_names.add(_norm(p.full_name))
        for v in p.variants:
            forbidden_names.add(_norm(v))
    for primary, alias, _, _ in eval_pools.ALIAS_SCENARIOS:
        forbidden_names.add(_norm(primary))
        forbidden_names.add(_norm(alias))

    forbidden_addrs: set[str] = set()
    for cc, specs in eval_pools.ADDRESS_POOL.items():
        for spec in specs:
            forbidden_addrs.add(_norm(spec.primary))
            forbidden_addrs.add(_norm(spec.alt_format))
            if cc != "AE":
                forbidden_addrs.add(_norm(spec.city))

    for rec in scaled:
        norm_text = f" {_norm(rec['text'])} "
        for name in forbidden_names:
            assert f" {name} " not in norm_text, f"eval_pools name leak {name!r} in {rec['doc_id']}"
        for addr in forbidden_addrs:
            assert f" {addr} " not in norm_text, f"eval_pools addr leak {addr!r} in {rec['doc_id']}"

    # Disjointness vs data/eval/eval_cases.jsonl (if present)
    if DEFAULT_EVAL_PATH.exists():
        overlap = verify_no_eval_overlap(scaled, eval_path=DEFAULT_EVAL_PATH)
        assert overlap["checked"] is True
        assert overlap["passed"] is True, overlap
        assert overlap["exact_hash_overlaps"] == 0
        assert overlap["doc_number_overlaps"] == 0
        assert overlap["full_name_overlaps"] == 0
        assert overlap["listed_name_overlaps"] == 0
        assert overlap["max_5gram_jaccard"] < 0.35


def test_missing_eval_path_handled_gracefully(tmp_path: Path) -> None:
    scaled = build_scaled_corpus(target_records=56, seed=7)
    overlap = verify_no_eval_overlap(scaled, eval_path=tmp_path / "does_not_exist.jsonl")
    assert overlap["checked"] is False
    assert overlap["passed"] is True


def test_cli_writes_corpus_and_summary_json(tmp_path: Path) -> None:
    out_file = tmp_path / "scaled.jsonl"
    summary_file = tmp_path / "kyc_domain_scaled_summary.json"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "kyc.domain.scale_corpus",
            "--out",
            str(out_file),
            "--target-records",
            "128",
            "--seed",
            "42",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Wrote 128 scaled domain records" in proc.stdout
    assert out_file.exists()
    assert summary_file.exists()

    lines = [json.loads(line) for line in out_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 128

    summary = json.loads(summary_file.read_text(encoding="utf-8"))
    expected_sha = hashlib.sha256(out_file.read_bytes()).hexdigest()
    assert summary["total_records"] == 128
    assert summary["seed_records"] == 48
    assert summary["generated_records"] == 80
    assert summary["seed"] == 42
    assert summary["sha256"] == expected_sha
    assert summary["approx_tokens"] > 0
    assert set(summary["counts_by_topic"].keys()) == set(REQUIRED_TOPICS)
    assert all(v == 16 for v in summary["counts_by_topic"].values())
    assert summary["eval_overlap_check"]["passed"] is True
