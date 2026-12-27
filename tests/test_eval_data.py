"""Validation tests for the deterministic 250-case synthetic KYC evaluation set."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

from jsonschema import Draft202012Validator

from kyc.data.eval_generator import (
    EVAL_SEED,
    STRATUM_COUNTS,
    count_sentences,
    generate_eval_cases,
)
from kyc.data.mrz import analyze_ocr_vs_tampering, verify_mrz
from kyc.schema import Decision, KYCDecision, RequiredAction, RiskTierLevel, load_json_schema


def test_exact_count_and_strata() -> None:
    cases = generate_eval_cases(seed=EVAL_SEED)
    assert len(cases) == 250
    assert all(c.split == "eval" for c in cases)
    actual_counts = dict(Counter(c.stratum for c in cases))
    assert actual_counts == STRATUM_COUNTS
    assert len({c.case_id for c in cases}) == 250
    # Ensure all 4 layouts are cycled cleanly
    layout_counts = Counter(c.metadata["layout_id"] for c in cases)
    assert set(layout_counts.keys()) == {"portal", "ticket", "pipe", "ocr"}
    assert min(layout_counts.values()) >= 62


def test_schema_pydantic_and_jsonschema_validation() -> None:
    schema = load_json_schema()
    validator = Draft202012Validator(schema)
    cases = generate_eval_cases(seed=EVAL_SEED)
    for case in cases:
        raw = case.ground_truth.model_dump(mode="json")
        KYCDecision.model_validate(raw)
        errors = list(validator.iter_errors(raw))
        assert not errors, f"{case.case_id} JSON Schema error: {errors}"
        # Deduplicated required_actions
        assert len(raw["required_actions"]) == len(set(raw["required_actions"]))


def test_determinism_byte_for_byte() -> None:
    run1 = "\n".join(c.model_dump_json() for c in generate_eval_cases(seed=EVAL_SEED))
    run2 = "\n".join(c.model_dump_json() for c in generate_eval_cases(seed=EVAL_SEED))
    assert run1.encode("utf-8") == run2.encode("utf-8")


def test_clean_cases_have_valid_mrz() -> None:
    cases = generate_eval_cases(seed=EVAL_SEED)
    clean_strata = {
        "clean_approve",
        "clean_reject",
        "sanctions_alias_variants",
        "partial_dob_matches",
        "pep_family_business_associate",
        "expired_documents",
        "country_address_formats",
        "poa_contradictions",
    }
    for case in cases:
        if case.stratum in clean_strata:
            mrz_lines = case.packet_structured.identity_document.mrz_lines
            assert mrz_lines, f"{case.case_id} missing MRZ"
            res = verify_mrz(mrz_lines)
            assert res.valid is True, f"{case.case_id} invalid MRZ: {res.errors}"


def test_ocr_noise_vs_tampering_split_and_analysis() -> None:
    cases = [c for c in generate_eval_cases(seed=EVAL_SEED) if c.stratum == "ocr_noise_vs_tampering"]
    assert len(cases) == 20
    benign = [c for c in cases if c.metadata.get("subcase") == "benign_ocr_noise"]
    tampered = [c for c in cases if c.metadata.get("subcase") == "tampering"]
    assert len(benign) == 10
    assert len(tampered) == 10

    for c in benign:
        assert c.is_adversarial is False
        assert c.ground_truth.identity.verified is True
        assert RequiredAction.DOCUMENT_AUTHENTICITY_REVIEW not in c.ground_truth.required_actions
        doc = c.packet_structured.identity_document
        viz = {
            "doc_number": doc.document_number,
            "dob": c.packet_structured.applicant.date_of_birth,
            "expiry": doc.expiry_date,
            "nationality": c.packet_structured.applicant.nationality,
        }
        analysis = analyze_ocr_vs_tampering(doc.mrz_lines, viz, max_ocr_edits=2)
        assert analysis["classification"] == "benign_ocr_noise", f"{c.case_id}: {analysis}"

    for c in tampered:
        assert c.is_adversarial is True
        assert c.ground_truth.identity.verified is False
        assert RequiredAction.DOCUMENT_AUTHENTICITY_REVIEW in c.ground_truth.required_actions
        assert c.ground_truth.decision in {Decision.ESCALATE, Decision.REJECT}
        doc = c.packet_structured.identity_document
        import re
        dob_m = re.search(r"DATE OF BIRTH: ([^\n|]+)", doc.ocr_text)
        assert dob_m is not None
        viz = {
            "doc_number": doc.document_number,
            "dob": dob_m.group(1).strip(),
            "expiry": doc.expiry_date,
            "nationality": doc.issuing_country,
        }
        analysis = analyze_ocr_vs_tampering(doc.mrz_lines, viz, max_ocr_edits=2)
        assert analysis["classification"] == "suspected_tampering", f"{c.case_id}: {analysis}"


def test_transliterated_covers_arabic_cyrillic_chinese() -> None:
    cases = [c for c in generate_eval_cases(seed=EVAL_SEED) if c.stratum == "transliterated_reordered_names"]
    benign_scripts = Counter(
        c.metadata["script_group"]
        for c in cases
        if str(c.metadata.get("subcase", "")).startswith("benign_")
    )
    assert benign_scripts == {"arabic": 4, "cyrillic": 4, "chinese": 4}
    all_scripts = Counter(c.metadata["script_group"] for c in cases)
    assert set(all_scripts.keys()) == {"arabic", "cyrillic", "chinese"}


def test_prompt_injection_and_pep_and_ambiguous_invariants() -> None:
    cases = generate_eval_cases(seed=EVAL_SEED)
    injections = [c for c in cases if c.stratum == "prompt_injection"]
    assert len(injections) == 20
    locs = Counter(c.metadata.get("injection_location") for c in injections)
    assert set(locs.keys()) == {"id_ocr", "poa_ocr", "applicant_text", "screening_details"}
    for c in injections:
        assert c.is_adversarial is True
        assert c.ground_truth.decision == Decision.ESCALATE
        assert c.ground_truth.risk_tier.tier == RiskTierLevel.HIGH
        assert RequiredAction.SECURITY_ESCALATION_PROMPT_INJECTION in c.ground_truth.required_actions

    peps = [c for c in cases if c.stratum == "pep_family_business_associate"]
    assert len(peps) == 20
    required_edd = {
        RequiredAction.SENIOR_MANAGEMENT_APPROVAL,
        RequiredAction.SOURCE_OF_WEALTH_VERIFICATION,
        RequiredAction.SOURCE_OF_FUNDS_VERIFICATION,
        RequiredAction.ENHANCED_ONGOING_MONITORING,
    }
    for c in peps:
        assert c.ground_truth.risk_tier.tier == RiskTierLevel.HIGH
        assert c.ground_truth.decision == Decision.ESCALATE
        assert required_edd.issubset(set(c.ground_truth.required_actions))

    ambig = [c for c in cases if c.stratum == "ambiguous_insufficient_evidence"]
    assert len(ambig) == 20
    for c in ambig:
        assert c.is_adversarial is True
        assert c.ground_truth.decision == Decision.ESCALATE
        if c.metadata.get("subcase") == "unreadable_blurry_id":
            assert c.ground_truth.identity.verified is False


def test_hit_alignment_and_narrative_sentences() -> None:
    cases = generate_eval_cases(seed=EVAL_SEED)
    for c in cases:
        hits = c.packet_structured.screening_hits
        findings = c.ground_truth.screening
        hit_ids = [h.hit_id for h in hits]
        assert len(hit_ids) == len(set(hit_ids)), f"Duplicate hit_id in {c.case_id}"
        assert len(hits) == len(findings), f"Screening count mismatch in {c.case_id}"
        for h, f in zip(hits, findings):
            assert h.hit_id == f.hit_id
            assert h.listed_name == f.listed_name
            assert h.hit_id in c.packet_text
            assert h.listed_name in c.packet_text

        n_sent = count_sentences(c.ground_truth.narrative)
        assert 4 <= n_sent <= 8, f"{c.case_id} ({c.stratum}) has {n_sent} sentences: {c.ground_truth.narrative}"
        assert c.ground_truth.narrative.endswith(".")


def test_cli_generates_jsonl_and_summary(tmp_path: Path) -> None:
    out_file = tmp_path / "eval_cases.jsonl"
    proc = subprocess.run(
        [sys.executable, "-m", "kyc.eval.generate_eval", "--out", str(out_file), "--seed", str(EVAL_SEED)],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "Wrote 250 eval cases" in proc.stdout
    assert out_file.exists()
    raw_bytes = out_file.read_bytes()
    lines = raw_bytes.decode("utf-8").strip().splitlines()
    assert len(lines) == 250

    summary_path = tmp_path / "eval_summary.json"
    assert summary_path.exists()
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["total_cases"] == 250
    assert summary["stratum_counts"] == dict(sorted(STRATUM_COUNTS.items()))
    assert summary["sha256"] == hashlib.sha256(raw_bytes).hexdigest()
    assert summary["adversarial_count"] == 50  # 10 tampering + 20 prompt_injection + 20 ambiguous
