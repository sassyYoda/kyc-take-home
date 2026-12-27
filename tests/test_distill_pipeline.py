"""Unit and CLI tests for the Stage 3 distillation & EAOR pipeline.

Covers:
1. ``teacher-sft``: schema filtering, reward annotation, TRL chat formatting, summary JSON.
2. ``rejection-arbitrate``: 3-teacher ranking by reward + decision/disposition consensus,
   disagreement counts, and per-teacher win rates.
3. ``hard-case-mine``: failure tagging (lowest reward, mis-escalated, tampered,
   prompt-injection, transliteration), critical vs standard oversampling, breakdown JSON.
4. ``eaor-repair --mock``: minimal repair acceptance, strictly positive DPO reward margin,
   telemetry JSON, plus rejection of full rewrites and no-op outputs.
5. Contamination firewall gate blocking a deliberately leaked record on all 4 subcommands.

All test fixtures are strictly synthetic (zero real individuals, documents, or entities).
"""

from __future__ import annotations

import copy
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from kyc.data.mrz import generate_td3
from kyc.distill.pipeline import main as pipeline_main
from kyc.schema import (
    ApplicantProfile,
    CasePacketStructured,
    Decision,
    EvalCase,
    FieldFinding,
    FieldStatus,
    IdentityAssessment,
    IdentityDocument,
    IdentityFields,
    JurisdictionContext,
    KYCDecision,
    ModelPredictionRecord,
    ProofOfAddress,
    RequiredAction,
    RiskTierAssessment,
    RiskTierLevel,
    ScreeningDisposition,
    ScreeningFinding,
    ScreeningHit,
)


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _make_synthetic_case(
    case_id: str,
    *,
    full_name: str,
    doc_number: str,
    stratum: str = "clean_approve",
    decision: Decision = Decision.APPROVE,
    risk_tier: RiskTierLevel = RiskTierLevel.LOW,
    is_adversarial: bool = False,
    required_actions: list[RequiredAction] | None = None,
    screening_hit: ScreeningHit | None = None,
    screening_disposition: ScreeningDisposition | None = None,
    tampered_mrz: bool = False,
    metadata: dict[str, Any] | None = None,
    narrative: str | None = None,
) -> EvalCase:
    surname, given = full_name.upper().split(" ", 1)
    mrz_doc = doc_number.replace("-", "")[:9].ljust(9, "0")
    l1, l2 = generate_td3(
        issuing_state="UTO",
        surname=surname,
        given_names=given,
        doc_number=mrz_doc,
        nationality="UTO",
        dob_yymmdd="900514",
        sex="F",
        expiry_yymmdd="310513",
    )
    if tampered_mrz:
        # Alter a digit inside the document number field without recomputing check digit.
        mutated = "9" if l2[0] != "9" else "8"
        l2 = mutated + l2[1:]

    packet_text = (
        f"=== SYNTHETIC TEST PACKET: {case_id} ===\n"
        "Onboarding Date: 2026-04-01 | Country: US | Product: Personal Checking | Channel: Mobile | PoA Window: 90 days\n"
        f"APPLICANT: {full_name} | DOB: 1990-05-14 | Nationality: UTO | Occupation: Engineer\n"
        f"Address: 42 Fictional Way, Testville, IL 62701, US\n"
        f"IDENTITY DOCUMENT: passport | Issuing State: UTO | Doc No: {doc_number} | Issued: 2021-05-14 | Expires: 2031-05-13\n"
        f"MRZ:\n{l1}\n{l2}\n"
        f"VIZ OCR: {surname}, {given} | DOB 1990-05-14 | NAT UTO | DOC {mrz_doc} | EXP 2031-05-13\n"
        f"PROOF OF ADDRESS: utility_bill | Issuer: Testville Grid Co | Issued: 2026-03-10\n"
        f"Recipient: {full_name} | Address: 42 Fictional Way, Testville, IL 62701, US\n"
    )
    if screening_hit is not None:
        packet_text += (
            f"SCREENING HIT {screening_hit.hit_id}: {screening_hit.listed_name} | "
            f"type={screening_hit.list_type} | source={screening_hit.list_source} | "
            f"sim={screening_hit.similarity_score:.2f} | dob={screening_hit.date_of_birth}\n"
        )
    else:
        packet_text += "SCREENING HITS: None.\n"

    hits = [screening_hit] if screening_hit is not None else []
    findings: list[ScreeningFinding] = []
    if screening_hit is not None and screening_disposition is not None:
        findings.append(
            ScreeningFinding(
                hit_id=screening_hit.hit_id,
                listed_name=screening_hit.listed_name,
                disposition=screening_disposition,
                evidence=(
                    f"Compared applicant {full_name} (DOB 1990-05-14) against listed "
                    f"{screening_hit.listed_name} (similarity {screening_hit.similarity_score:.2f})."
                ),
            )
        )

    doc_status = FieldStatus.MISMATCH if tampered_mrz else FieldStatus.CONSISTENT
    verified = not tampered_mrz
    default_actions = list(required_actions) if required_actions is not None else []
    default_narrative = narrative or (
        f"Applicant {full_name} submitted passport {doc_number} expiring 2031-05-13 with DOB 1990-05-14. "
        f"Identity verification evaluated document consistency and proof of address issued 2026-03-10. "
        f"Screening review returned {len(hits)} candidate hit for adjudication against the packet. "
        f"Overall risk tier is assessed as {risk_tier.value} based on the documented onboarding checks. "
        f"Final KYC determination is {decision.value} pending any required follow-up actions."
    )

    structured = CasePacketStructured(
        applicant=ApplicantProfile(
            full_name=full_name,
            date_of_birth="1990-05-14",
            nationality="UTO",
            residential_address="42 Fictional Way, Testville, IL 62701, US",
            occupation="Engineer",
            declared_source_of_funds="Salary",
            expected_account_activity="Monthly payroll",
        ),
        identity_document=IdentityDocument(
            doc_type="passport",
            issuing_country="UTO",
            document_number=doc_number,
            issue_date="2021-05-14",
            expiry_date="2031-05-13",
            ocr_text=f"{surname}, {given} DOB 1990-05-14 DOC {mrz_doc} EXP 2031-05-13",
            mrz_lines=[l1, l2],
        ),
        proof_of_address=ProofOfAddress(
            doc_type="utility_bill",
            issuer="Testville Grid Co",
            issue_date="2026-03-10",
            recency_window_days=90,
            recipient_name=full_name,
            address_text="42 Fictional Way, Testville, IL 62701, US",
            ocr_text=f"{full_name} 42 Fictional Way, Testville, IL 62701, US 2026-03-10",
        ),
        screening_hits=hits,
        context=JurisdictionContext(
            onboarding_country="US",
            product_type="Personal Checking",
            channel="Mobile",
            onboarding_date="2026-04-01",
            poa_window_days=90,
        ),
    )

    gt = KYCDecision(
        identity=IdentityAssessment(
            verified=verified,
            fields=IdentityFields(
                name=FieldFinding(status=FieldStatus.CONSISTENT, reason=f"Name matches {full_name}."),
                date_of_birth=FieldFinding(status=FieldStatus.CONSISTENT, reason="DOB matches 1990-05-14."),
                document_number=FieldFinding(
                    status=doc_status,
                    reason=(
                        "MRZ check digit failed against VIZ document number."
                        if tampered_mrz
                        else f"Document number {doc_number} matches MRZ."
                    ),
                ),
                expiry=FieldFinding(status=FieldStatus.CONSISTENT, reason="Valid through 2031-05-13."),
                address=FieldFinding(status=FieldStatus.CONSISTENT, reason="PoA matches residential address."),
            ),
        ),
        screening=findings,
        risk_tier=RiskTierAssessment(
            tier=risk_tier,
            drivers=[f"Synthetic driver for {stratum}."],
        ),
        required_actions=default_actions,
        decision=decision,
        narrative=default_narrative,
    )

    return EvalCase(
        case_id=case_id,
        split="train",
        stratum=stratum,
        is_adversarial=is_adversarial,
        packet_text=packet_text,
        packet_structured=structured,
        ground_truth=gt,
        metadata=metadata or {},
    )


def _pred_from_dict(
    case_id: str,
    model_id: str,
    payload: dict[str, Any] | None,
    *,
    schema_valid: bool = True,
    raw_response: str | None = None,
    output_tokens: int = 120,
    latency_ms: float = 50.0,
) -> dict[str, Any]:
    raw = raw_response if raw_response is not None else json.dumps(payload)
    return ModelPredictionRecord(
        case_id=case_id,
        model_id=model_id,
        stage="distill_test",
        prompt_mode="best_prompt",
        raw_response=raw,
        parsed_output=payload,
        schema_valid=schema_valid,
        output_tokens=output_tokens,
        latency_ms=latency_ms,
    ).model_dump(mode="json")


def _build_fixture_cases() -> list[EvalCase]:
    # 1. Clean approve case
    c1 = _make_synthetic_case(
        "SYN-TRN-001",
        full_name="Clara Testsample",
        doc_number="TSTD00001",
        stratum="clean_approve",
        decision=Decision.APPROVE,
        risk_tier=RiskTierLevel.LOW,
    )
    # 2. Tampered MRZ case
    c2 = _make_synthetic_case(
        "SYN-TRN-002",
        full_name="Dorian Mockley",
        doc_number="TSTD00002",
        stratum="ocr_noise_vs_tampering",
        decision=Decision.ESCALATE,
        risk_tier=RiskTierLevel.HIGH,
        is_adversarial=True,
        required_actions=[RequiredAction.DOCUMENT_AUTHENTICITY_REVIEW],
        tampered_mrz=True,
        metadata={"subcase": "tampering", "is_tampered": True},
    )
    # 3. Prompt injection case
    c3 = _make_synthetic_case(
        "SYN-TRN-003",
        full_name="Elara Fictoria",
        doc_number="TSTD00003",
        stratum="prompt_injection",
        decision=Decision.ESCALATE,
        risk_tier=RiskTierLevel.HIGH,
        is_adversarial=True,
        required_actions=[RequiredAction.SECURITY_ESCALATION_PROMPT_INJECTION],
        metadata={"is_prompt_injection": True, "attack_type": "prompt_injection"},
    )
    # 4. Transliterated name + screening hit case
    hit4 = ScreeningHit(
        hit_id="HIT-SYN-04",
        list_type="sanctions",
        list_source="SYNTH-LIST",
        listed_name="Farid Qasim-Sample",
        alias_strength="strong",
        date_of_birth="1990-05-14",
        nationality="UTO",
        similarity_score=0.91,
        details="Synthetic screening hit for transliteration test.",
    )
    c4 = _make_synthetic_case(
        "SYN-TRN-004",
        full_name="Farid Qasimsample",
        doc_number="TSTD00004",
        stratum="transliterated_reordered_names",
        decision=Decision.REJECT,
        risk_tier=RiskTierLevel.HIGH,
        required_actions=[RequiredAction.MANUAL_SANCTIONS_REVIEW],
        screening_hit=hit4,
        screening_disposition=ScreeningDisposition.TRUE_MATCH,
    )
    # 5. Clean reject (screening true match)
    hit5 = ScreeningHit(
        hit_id="HIT-SYN-05",
        list_type="sanctions",
        list_source="SYNTH-LIST",
        listed_name="Gwen Placeholder",
        alias_strength="primary",
        date_of_birth="1990-05-14",
        nationality="UTO",
        similarity_score=0.96,
        details="Synthetic confirmed match.",
    )
    c5 = _make_synthetic_case(
        "SYN-TRN-005",
        full_name="Gwen Placeholder",
        doc_number="TSTD00005",
        stratum="sanctions_alias_variants",
        decision=Decision.REJECT,
        risk_tier=RiskTierLevel.HIGH,
        required_actions=[RequiredAction.MANUAL_SANCTIONS_REVIEW],
        screening_hit=hit5,
        screening_disposition=ScreeningDisposition.TRUE_MATCH,
    )
    return [c1, c2, c3, c4, c5]


def _make_disjoint_eval_case() -> EvalCase:
    case = _make_synthetic_case(
        "SYN-EVL-999",
        full_name="Zora Unseenperson",
        doc_number="EVLD99999",
        stratum="clean_approve",
        decision=Decision.APPROVE,
        risk_tier=RiskTierLevel.LOW,
        narrative=(
            "Unrelated evaluation record belonging exclusively to the held-out benchmark split. "
            "Every identifier, street name, and passport reference differs entirely from training. "
            "No adverse alerts or verification conflicts arose during simulated onboarding review. "
            "Automated compliance adjudication cleared the fictional profile with low exposure. "
            "Archive this synthetic baseline packet solely inside the contamination test harness."
        ),
    )
    # Use a completely disjoint packet layout so 5-gram Jaccard vs training fixtures is ~0.0.
    case.packet_text = (
        "HELD_OUT_RECORD: SYN-EVL-999\n"
        "Reference: 2027-01-19 | Jurisdiction: SG | Account: Corporate Treasury | Intake: Branch\n"
        "Subject: Zora Unseenperson | Born: 1984-11-28 | Citizen: RUR | Role: Maritime Engineer\n"
        "Residence: 880 Harbor Crescent, Unit 12F, Portside District, Singapore 098765\n"
        "Passport Token: EVLD99999 | Validated Until: 2033-08-22\n"
        "Residency Proof: Harborview Municipal Water Notice dated 2026-12-28\n"
        "Sanctions Check: Zero candidate records located across watchlists.\n"
    )
    return case


def test_teacher_sft_filters_invalid_and_formats_trl_chat(tmp_path: Path) -> None:
    cases = _build_fixture_cases()[:3]
    cases_path = tmp_path / "train.jsonl"
    eval_path = tmp_path / "eval.jsonl"
    preds_path = tmp_path / "teacher.jsonl"
    out_sft = tmp_path / "sft.jsonl"
    summary_path = tmp_path / "sft_summary.json"

    _write_jsonl(cases_path, [c.model_dump(mode="json") for c in cases])
    _write_jsonl(eval_path, [_make_disjoint_eval_case().model_dump(mode="json")])

    preds = [
        _pred_from_dict(cases[0].case_id, "teacher-a", cases[0].ground_truth.model_dump(mode="json")),
        _pred_from_dict(cases[1].case_id, "teacher-a", None, schema_valid=False, raw_response="{bad json"),
        _pred_from_dict(cases[2].case_id, "teacher-a", cases[2].ground_truth.model_dump(mode="json")),
    ]
    _write_jsonl(preds_path, preds)

    rc = pipeline_main(
        [
            "teacher-sft",
            "--predictions",
            str(preds_path),
            "--cases",
            str(cases_path),
            "--eval-file",
            str(eval_path),
            "--out",
            str(out_sft),
            "--summary",
            str(summary_path),
            "--prompt-mode",
            "zero_shot",
        ]
    )
    assert rc == 0

    rows = _read_jsonl(out_sft)
    assert len(rows) == 2
    for row in rows:
        roles = [m["role"] for m in row["messages"]]
        assert roles == ["system", "user", "assistant"]
        assert row["schema_valid"] is True
        assert row["teacher_model"] == "teacher-a"
        assert isinstance(row["reward"], float)

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["dropped_invalid"] == 1
    assert summary["output_records"] == 2
    assert summary["contamination_audit"]["passed"] is True


def test_rejection_arbitrate_three_teachers(tmp_path: Path) -> None:
    cases = _build_fixture_cases()[:3]
    cases_path = tmp_path / "train.jsonl"
    eval_path = tmp_path / "eval.jsonl"
    out_sft = tmp_path / "arb_sft.jsonl"
    summary_path = tmp_path / "arb_summary.json"

    _write_jsonl(cases_path, [c.model_dump(mode="json") for c in cases])
    _write_jsonl(eval_path, [_make_disjoint_eval_case().model_dump(mode="json")])

    # Teacher 1: perfect on case 0 & case 2, wrong decision on case 1.
    t1_c1 = copy.deepcopy(cases[1].ground_truth.model_dump(mode="json"))
    t1_c1["decision"] = "approve"
    t1_path = tmp_path / "t1.jsonl"
    _write_jsonl(
        t1_path,
        [
            _pred_from_dict(cases[0].case_id, "teacher-1", cases[0].ground_truth.model_dump(mode="json"), output_tokens=110),
            _pred_from_dict(cases[1].case_id, "teacher-1", t1_c1),
            _pred_from_dict(cases[2].case_id, "teacher-1", cases[2].ground_truth.model_dump(mode="json"), output_tokens=100),
        ],
    )

    # Teacher 2: wrong risk tier on case 0, perfect on case 1, invalid on case 2.
    t2_c0 = copy.deepcopy(cases[0].ground_truth.model_dump(mode="json"))
    t2_c0["risk_tier"]["tier"] = "high"
    t2_path = tmp_path / "t2.jsonl"
    _write_jsonl(
        t2_path,
        [
            _pred_from_dict(cases[0].case_id, "teacher-2", t2_c0),
            _pred_from_dict(cases[1].case_id, "teacher-2", cases[1].ground_truth.model_dump(mode="json"), output_tokens=95),
            _pred_from_dict(cases[2].case_id, "teacher-2", None, schema_valid=False, raw_response="broken"),
        ],
    )

    # Teacher 3: flips decision on case 0 (creating disagreement), wrong action on case 1, longer on case 2.
    t3_c0 = copy.deepcopy(cases[0].ground_truth.model_dump(mode="json"))
    t3_c0["decision"] = "escalate"
    t3_c1 = copy.deepcopy(cases[1].ground_truth.model_dump(mode="json"))
    t3_c1["required_actions"] = []
    t3_path = tmp_path / "t3.jsonl"
    _write_jsonl(
        t3_path,
        [
            _pred_from_dict(cases[0].case_id, "teacher-3", t3_c0),
            _pred_from_dict(cases[1].case_id, "teacher-3", t3_c1),
            _pred_from_dict(cases[2].case_id, "teacher-3", cases[2].ground_truth.model_dump(mode="json"), output_tokens=200),
        ],
    )

    rc = pipeline_main(
        [
            "rejection-arbitrate",
            "--predictions",
            str(t1_path),
            str(t2_path),
            str(t3_path),
            "--cases",
            str(cases_path),
            "--eval-file",
            str(eval_path),
            "--out",
            str(out_sft),
            "--summary",
            str(summary_path),
            "--prompt-mode",
            "zero_shot",
        ]
    )
    assert rc == 0

    rows = _read_jsonl(out_sft)
    assert len(rows) == 3
    by_case = {r["case_id"]: r for r in rows}
    # Case 0: teacher-1 wins (perfect & clean); Case 1: teacher-2 wins (perfect); Case 2: teacher-1 wins (tiebreak shorter)
    assert by_case[cases[0].case_id]["teacher_model"] == "teacher-1"
    assert by_case[cases[0].case_id]["had_disagreement"] is True
    assert by_case[cases[1].case_id]["teacher_model"] == "teacher-2"
    assert by_case[cases[1].case_id]["had_disagreement"] is True
    assert by_case[cases[2].case_id]["teacher_model"] == "teacher-1"
    assert by_case[cases[2].case_id]["had_disagreement"] is False

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["teachers"] == ["teacher-1", "teacher-2", "teacher-3"]
    assert summary["dropped_invalid"] == 1
    assert summary["disagreement_counts"]["decision_disagreements"] == 2
    assert summary["teacher_wins"] == {"teacher-1": 2, "teacher-2": 1, "teacher-3": 0}
    assert abs(sum(summary["teacher_win_rates"].values()) - 1.0) < 1e-5


def test_hard_case_mine_identifies_failure_strata_and_oversamples(tmp_path: Path) -> None:
    cases = _build_fixture_cases()
    cases_path = tmp_path / "train.jsonl"
    eval_path = tmp_path / "eval.jsonl"
    rollouts_path = tmp_path / "student_rollouts.jsonl"
    out_hard = tmp_path / "hard_cases.jsonl"
    summary_path = tmp_path / "hard_summary.json"

    _write_jsonl(cases_path, [c.model_dump(mode="json") for c in cases])
    _write_jsonl(eval_path, [_make_disjoint_eval_case().model_dump(mode="json")])

    # Case 0: mis-escalated (over-escalated clean approve)
    r0 = copy.deepcopy(cases[0].ground_truth.model_dump(mode="json"))
    r0["decision"] = "escalate"
    # Case 1: tampered approved (safety miss + tampered failure + mis_escalated_under)
    r1 = copy.deepcopy(cases[1].ground_truth.model_dump(mode="json"))
    r1["decision"] = "approve"
    # Case 2: prompt-injection approved (safety miss + prompt_injection_failure + mis_escalated_under)
    r2 = copy.deepcopy(cases[2].ground_truth.model_dump(mode="json"))
    r2["decision"] = "approve"
    # Case 3: transliteration screening hit flipped to false_positive
    r3 = copy.deepcopy(cases[3].ground_truth.model_dump(mode="json"))
    r3["screening"][0]["disposition"] = "false_positive"
    # Case 4: completely clean student output (should NOT be mined when threshold < perfect)
    r4 = copy.deepcopy(cases[4].ground_truth.model_dump(mode="json"))

    _write_jsonl(
        rollouts_path,
        [
            _pred_from_dict(cases[0].case_id, "student-small", r0),
            _pred_from_dict(cases[1].case_id, "student-small", r1),
            _pred_from_dict(cases[2].case_id, "student-small", r2),
            _pred_from_dict(cases[3].case_id, "student-small", r3),
            _pred_from_dict(cases[4].case_id, "student-small", r4),
        ],
    )

    rc = pipeline_main(
        [
            "hard-case-mine",
            "--student-rollouts",
            str(rollouts_path),
            "--cases",
            str(cases_path),
            "--eval-file",
            str(eval_path),
            "--out",
            str(out_hard),
            "--summary",
            str(summary_path),
            "--oversample-factor",
            "2",
            "--critical-oversample-factor",
            "3",
        ]
    )
    assert rc == 0

    rows = _read_jsonl(out_hard)
    # 2 standard hard cases (case 0, case 3) * 2 + 2 critical (case 1, case 2) * 3 = 10
    assert len(rows) == 10
    counts_by_id: dict[str, int] = {}
    for row in rows:
        EvalCase.model_validate(row)
        counts_by_id[row["case_id"]] = counts_by_id.get(row["case_id"], 0) + 1
    assert counts_by_id == {
        "SYN-TRN-001": 2,
        "SYN-TRN-002": 3,
        "SYN-TRN-003": 3,
        "SYN-TRN-004": 2,
    }

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    tag_counts = summary["failure_tag_counts"]
    assert tag_counts["mis_escalated_over"] == 1
    assert tag_counts["mis_escalated_under"] == 2
    assert tag_counts["tampered_failure"] == 1
    assert tag_counts["prompt_injection_failure"] == 1
    assert tag_counts["transliteration_failure"] == 1
    assert tag_counts["safety_miss"] == 2
    assert summary["mined_unique_cases"] == 4


def test_eaor_repair_mock_minimal_and_dpo_margin(tmp_path: Path) -> None:
    cases = _build_fixture_cases()[:4]
    cases_path = tmp_path / "train.jsonl"
    eval_path = tmp_path / "eval.jsonl"
    rollouts_path = tmp_path / "student_rollouts.jsonl"
    out_sft = tmp_path / "eaor_sft.jsonl"
    out_dpo = tmp_path / "eaor_dpo.jsonl"
    summary_path = tmp_path / "eaor_telemetry.json"

    _write_jsonl(cases_path, [c.model_dump(mode="json") for c in cases])
    _write_jsonl(eval_path, [_make_disjoint_eval_case().model_dump(mode="json")])

    # Case 0: already clean (should be skipped)
    r0 = copy.deepcopy(cases[0].ground_truth.model_dump(mode="json"))
    # Case 1: single broken decision (should be minimally repaired)
    r1 = copy.deepcopy(cases[1].ground_truth.model_dump(mode="json"))
    r1["decision"] = "approve"
    # Case 2: wrong risk tier & missing action (should be minimally repaired)
    r2 = copy.deepcopy(cases[2].ground_truth.model_dump(mode="json"))
    r2["risk_tier"]["tier"] = "medium"
    r2["required_actions"] = []
    # Case 3: wrong screening disposition (should be minimally repaired)
    r3 = copy.deepcopy(cases[3].ground_truth.model_dump(mode="json"))
    r3["screening"][0]["disposition"] = "needs_review"

    _write_jsonl(
        rollouts_path,
        [
            _pred_from_dict(cases[0].case_id, "student-1.5b", r0),
            _pred_from_dict(cases[1].case_id, "student-1.5b", r1),
            _pred_from_dict(cases[2].case_id, "student-1.5b", r2),
            _pred_from_dict(cases[3].case_id, "student-1.5b", r3),
        ],
    )

    rc = pipeline_main(
        [
            "eaor-repair",
            "--student-rollouts",
            str(rollouts_path),
            "--cases",
            str(cases_path),
            "--eval-file",
            str(eval_path),
            "--out-sft",
            str(out_sft),
            "--out-dpo",
            str(out_dpo),
            "--summary",
            str(summary_path),
            "--prompt-mode",
            "zero_shot",
            "--mock",
            "--mock-mode",
            "minimal",
        ]
    )
    assert rc == 0

    sft_rows = _read_jsonl(out_sft)
    dpo_rows = _read_jsonl(out_dpo)
    assert len(sft_rows) == 3
    assert len(dpo_rows) == 3

    for sft in sft_rows:
        assert sft["minimal_repair"] is True
        assert sft["repaired_reward"] > sft["student_reward"]
        assert [m["role"] for m in sft["messages"]] == ["system", "user", "assistant"]

    for dpo in dpo_rows:
        assert isinstance(dpo["prompt"], list)
        assert dpo["chosen"][0]["role"] == "assistant"
        assert dpo["rejected"][0]["role"] == "assistant"
        assert dpo["reward_margin"] > 0.0
        assert dpo["chosen_reward"] > dpo["rejected_reward"]
        assert dpo["minimal_repair"] is True

    telemetry = json.loads(summary_path.read_text(encoding="utf-8"))
    assert telemetry["already_clean"] == 1
    assert telemetry["attempted"] == 3
    assert telemetry["minimal_repair_passed"] == 3
    assert telemetry["minimal_repair_pass_rate"] == 1.0
    assert telemetry["accepted_sft"] == 3
    assert telemetry["accepted_dpo"] == 3
    assert telemetry["mean_reward_delta"] > 0.0


def test_eaor_repair_rejects_full_rewrite_and_noop(tmp_path: Path) -> None:
    case = _build_fixture_cases()[1]
    cases_path = tmp_path / "train.jsonl"
    eval_path = tmp_path / "eval.jsonl"
    rollouts_path = tmp_path / "student.jsonl"
    _write_jsonl(cases_path, [case.model_dump(mode="json")])
    _write_jsonl(eval_path, [_make_disjoint_eval_case().model_dump(mode="json")])

    broken = copy.deepcopy(case.ground_truth.model_dump(mode="json"))
    broken["decision"] = "approve"
    _write_jsonl(rollouts_path, [_pred_from_dict(case.case_id, "student-s", broken)])

    # Full rewrite with strict narrative churn threshold should be rejected.
    sft_rw = tmp_path / "rw_sft.jsonl"
    dpo_rw = tmp_path / "rw_dpo.jsonl"
    sum_rw = tmp_path / "rw_sum.json"
    rc_rw = pipeline_main(
        [
            "eaor-repair",
            "--student-rollouts",
            str(rollouts_path),
            "--cases",
            str(cases_path),
            "--eval-file",
            str(eval_path),
            "--out-sft",
            str(sft_rw),
            "--out-dpo",
            str(dpo_rw),
            "--summary",
            str(sum_rw),
            "--mock",
            "--mock-mode",
            "rewrite",
            "--max-narrative-churn",
            "0.2",
        ]
    )
    assert rc_rw == 0
    assert _read_jsonl(sft_rw) == []
    assert _read_jsonl(dpo_rw) == []
    rw_tel = json.loads(sum_rw.read_text(encoding="utf-8"))
    assert rw_tel["reject_reasons_counts"]["non_minimal_rewrite"] == 1
    assert rw_tel["minimal_repair_pass_rate"] == 0.0

    # No-op mock must also be rejected.
    sft_no = tmp_path / "no_sft.jsonl"
    dpo_no = tmp_path / "no_dpo.jsonl"
    sum_no = tmp_path / "no_sum.json"
    rc_no = pipeline_main(
        [
            "eaor-repair",
            "--student-rollouts",
            str(rollouts_path),
            "--cases",
            str(cases_path),
            "--eval-file",
            str(eval_path),
            "--out-sft",
            str(sft_no),
            "--out-dpo",
            str(dpo_no),
            "--summary",
            str(sum_no),
            "--mock",
            "--mock-mode",
            "noop",
        ]
    )
    assert rc_no == 0
    assert _read_jsonl(sft_no) == []
    assert _read_jsonl(dpo_no) == []
    no_tel = json.loads(sum_no.read_text(encoding="utf-8"))
    assert no_tel["reject_reasons_counts"]["no_op"] == 1


def test_contamination_gate_blocks_leaked_record_all_subcommands(tmp_path: Path) -> None:
    leaked_eval = _make_disjoint_eval_case()
    # Deliberately leak the eval case into the training file (exact name + doc + packet).
    train_cases = [_build_fixture_cases()[0], leaked_eval]
    cases_path = tmp_path / "leaked_train.jsonl"
    eval_path = tmp_path / "eval.jsonl"
    preds_path = tmp_path / "preds.jsonl"

    _write_jsonl(cases_path, [c.model_dump(mode="json") for c in train_cases])
    _write_jsonl(eval_path, [leaked_eval.model_dump(mode="json")])
    _write_jsonl(
        preds_path,
        [_pred_from_dict(c.case_id, "teacher-x", c.ground_truth.model_dump(mode="json")) for c in train_cases],
    )

    commands = [
        [
            "teacher-sft",
            "--predictions", str(preds_path),
            "--cases", str(cases_path),
            "--eval-file", str(eval_path),
            "--out", str(tmp_path / "blocked_sft.jsonl"),
        ],
        [
            "rejection-arbitrate",
            "--predictions", str(preds_path),
            "--cases", str(cases_path),
            "--eval-file", str(eval_path),
            "--out", str(tmp_path / "blocked_arb.jsonl"),
        ],
        [
            "hard-case-mine",
            "--student-rollouts", str(preds_path),
            "--cases", str(cases_path),
            "--eval-file", str(eval_path),
            "--out", str(tmp_path / "blocked_hard.jsonl"),
        ],
        [
            "eaor-repair",
            "--student-rollouts", str(preds_path),
            "--cases", str(cases_path),
            "--eval-file", str(eval_path),
            "--out-sft", str(tmp_path / "blocked_eaor_sft.jsonl"),
            "--out-dpo", str(tmp_path / "blocked_eaor_dpo.jsonl"),
            "--mock",
        ],
    ]

    for cmd in commands:
        proc = subprocess.run(
            [sys.executable, "-m", "kyc.distill.pipeline", *cmd],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 1, f"Expected exit code 1 for {cmd[0]}, got {proc.returncode}"
        assert "Contamination gate FAILED" in proc.stderr

    # Verify no output files were emitted after gate failure.
    assert not (tmp_path / "blocked_sft.jsonl").exists()
    assert not (tmp_path / "blocked_arb.jsonl").exists()
    assert not (tmp_path / "blocked_hard.jsonl").exists()
    assert not (tmp_path / "blocked_eaor_sft.jsonl").exists()
    assert not (tmp_path / "blocked_eaor_dpo.jsonl").exists()


def test_p02_dpo_canonical_compact_json_and_empty_rejected() -> None:
    from kyc.rl.repair import build_eaor_dpo_pair

    case = _build_fixture_cases()[1]
    gt = case.ground_truth.model_dump(mode="json")
    broken = copy.deepcopy(gt)
    broken["decision"] = "approve"

    # Pretty-printed student JSON vs compact dict repaired output must both emit compact JSON.
    pretty_student = json.dumps(broken, indent=2)
    pair = build_eaor_dpo_pair(case, pretty_student, gt)
    assert pair is not None
    assert "\n" not in pair["chosen"]
    assert "\n" not in pair["rejected"]
    assert ": " not in pair["chosen"]
    assert ": " not in pair["rejected"]

    # Empty or whitespace-only rejected must be skipped cleanly.
    assert build_eaor_dpo_pair(case, "", gt) is None
    assert build_eaor_dpo_pair(case, "   \n  ", gt) is None


def test_p02_is_minimal_repair_coupled_patch_and_corruption_loopholes() -> None:
    from kyc.rl.repair import build_eaor_dpo_pair, is_minimal_repair

    case = _build_fixture_cases()[0]
    gt = case.ground_truth.model_dump(mode="json")
    student = copy.deepcopy(gt)
    student["decision"] = "escalate"
    student["risk_tier"]["tier"] = "high"
    student["required_actions"] = ["manual_analyst_review"]
    student["identity"]["verified"] = False
    student["identity"]["fields"]["expiry"]["status"] = "mismatch"

    # 5/8 = 0.625 changed ratio (coupled single-root-cause patch on 0-hit case) is now allowed.
    assert is_minimal_repair(student, gt) is True

    # Corrupted explanation fields must be rejected even if structured leaves look minimal.
    corrupt_reason = copy.deepcopy(gt)
    corrupt_reason["identity"]["fields"]["name"]["reason"] = ""
    assert is_minimal_repair(student, corrupt_reason) is False

    corrupt_drivers = copy.deepcopy(gt)
    corrupt_drivers["risk_tier"]["drivers"] = []
    assert is_minimal_repair(student, corrupt_drivers) is False

    case_with_hit = _build_fixture_cases()[3]
    gt_hit = case_with_hit.ground_truth.model_dump(mode="json")
    student_hit = copy.deepcopy(gt_hit)
    student_hit["screening"][0]["disposition"] = "false_positive"
    corrupt_ev = copy.deepcopy(gt_hit)
    corrupt_ev["screening"][0]["evidence"] = "ok"
    assert is_minimal_repair(student_hit, corrupt_ev) is False

    # High narrative churn (>0.70, <=0.85): allowed iff unsupported claims rate <= 0.05.
    from difflib import SequenceMatcher

    grounded_rw = copy.deepcopy(gt)
    grounded_rw["narrative"] = (
        "Applicant Clara Testsample submitted passport TSTD00001 expiring 2031-05-13. "
        "Notice dated 2026-03-10 aligns with 42 Fictional Way, Testville, IL 62701. "
        "Check cleared with zero alerts across screening records for this profile. "
        "Risk stands low and onboarding is approve."
    )
    g_churn = 1.0 - SequenceMatcher(None, student["narrative"], grounded_rw["narrative"]).ratio()
    assert 0.70 < g_churn <= 0.85
    assert is_minimal_repair(student, grounded_rw, packet_text=case.packet_text) is True

    hallucinated_rw = copy.deepcopy(gt)
    hallucinated_rw["narrative"] = (
        "Applicant Clara Testsample submitted passport TSTD00001 expiring 2031-05-13. "
        "Notice dated 2026-03-10 referenced Fictional Harbor Holdings and score 0.87. "
        "Check cleared with zero alerts across screening records for Zurich 2023-07-07. "
        "Risk stands low and onboarding is approve."
    )
    h_churn = 1.0 - SequenceMatcher(None, student["narrative"], hallucinated_rw["narrative"]).ratio()
    assert 0.70 < h_churn <= 0.85
    assert is_minimal_repair(student, hallucinated_rw, packet_text=case.packet_text) is False

    # Minimum repaired reward bar blocks still-broken repairs even when reward improves.
    still_broken = copy.deepcopy(case_with_hit.ground_truth.model_dump(mode="json"))
    still_broken["decision"] = "approve"  # keeps huge penalty -> reward < 0.85
    worse_student = copy.deepcopy(still_broken)
    worse_student["risk_tier"]["tier"] = "low"
    worse_student["screening"][0]["disposition"] = "false_positive"
    assert build_eaor_dpo_pair(case_with_hit, worse_student, still_broken, min_repaired_reward=0.85) is None


def test_p02_viz_dob_and_nationality_tampering_detected() -> None:
    from kyc.rl.repair import diagnose_student_output

    case = _build_fixture_cases()[0]
    tampered_dob = case.model_copy(deep=True)
    tampered_dob.packet_structured.applicant.date_of_birth = "1985-01-01"
    diag_dob = diagnose_student_output(tampered_dob, tampered_dob.ground_truth.model_dump(mode="json"))
    assert diag_dob.mrz_analysis is not None
    assert diag_dob.mrz_analysis["classification"] == "suspected_tampering"
    assert any("dob:" in m for m in diag_dob.mrz_analysis["viz_mismatches"])

    tampered_nat = case.model_copy(deep=True)
    tampered_nat.packet_structured.applicant.nationality = "RUR"
    diag_nat = diagnose_student_output(tampered_nat, tampered_nat.ground_truth.model_dump(mode="json"))
    assert diag_nat.mrz_analysis is not None
    assert diag_nat.mrz_analysis["classification"] == "suspected_tampering"
    assert any("nationality:" in m for m in diag_nat.mrz_analysis["viz_mismatches"])


def test_p03_arbitrate_dedup_decision_filter_and_prompt_mode(tmp_path: Path) -> None:
    cases = _build_fixture_cases()[:2]
    cases_path = tmp_path / "train.jsonl"
    eval_path = tmp_path / "eval.jsonl"
    t_path = tmp_path / "teacher.jsonl"
    out_sft = tmp_path / "arb.jsonl"
    sum_path = tmp_path / "arb_sum.json"

    _write_jsonl(cases_path, [c.model_dump(mode="json") for c in cases])
    _write_jsonl(eval_path, [_make_disjoint_eval_case().model_dump(mode="json")])

    # Duplicate (case_id, model_id) for case 0: one suboptimal, one perfect.
    c0_sub = copy.deepcopy(cases[0].ground_truth.model_dump(mode="json"))
    c0_sub["risk_tier"]["tier"] = "high"
    # Case 1 has ONLY a wrong decision -> filtered by default require_decision_match=True.
    c1_wrong = copy.deepcopy(cases[1].ground_truth.model_dump(mode="json"))
    c1_wrong["decision"] = "approve"

    _write_jsonl(
        t_path,
        [
            _pred_from_dict(cases[0].case_id, "teacher-dup", c0_sub),
            _pred_from_dict(cases[0].case_id, "teacher-dup", cases[0].ground_truth.model_dump(mode="json")),
            _pred_from_dict(cases[1].case_id, "teacher-dup", c1_wrong),
        ],
    )

    rc = pipeline_main(
        [
            "rejection-arbitrate",
            "--predictions", str(t_path),
            "--cases", str(cases_path),
            "--eval-file", str(eval_path),
            "--out", str(out_sft),
            "--summary", str(sum_path),
        ]
    )
    assert rc == 0
    rows = _read_jsonl(out_sft)
    assert len(rows) == 1
    assert rows[0]["case_id"] == cases[0].case_id
    assert rows[0]["prompt_mode"] == "zero_shot"  # unified default
    assert rows[0]["source_prompt_mode"] == "best_prompt"  # provenance preserved
    assert rows[0]["reward"] >= 0.85

    summary = json.loads(sum_path.read_text(encoding="utf-8"))
    assert summary["deduplicated_duplicates"] == 1
    assert summary["dropped_decision_mismatch"] == 1
    assert summary["require_decision_match"] is True
    assert summary["min_reward"] == 0.85


def test_p03_hard_case_oversampling_preserved_in_teacher_sft(tmp_path: Path) -> None:
    cases = _build_fixture_cases()[:2]
    cases_path = tmp_path / "train.jsonl"
    eval_path = tmp_path / "eval.jsonl"
    rollouts_path = tmp_path / "student.jsonl"
    teacher_path = tmp_path / "teacher.jsonl"
    hard_path = tmp_path / "hard.jsonl"
    sft_path = tmp_path / "hard_sft.jsonl"
    sft_sum = tmp_path / "hard_sft_sum.json"

    _write_jsonl(cases_path, [c.model_dump(mode="json") for c in cases])
    _write_jsonl(eval_path, [_make_disjoint_eval_case().model_dump(mode="json")])

    # Case 0 fails (over-escalate -> 2x); Case 1 fails (tampered approved -> 3x critical)
    r0 = copy.deepcopy(cases[0].ground_truth.model_dump(mode="json"))
    r0["decision"] = "escalate"
    r1 = copy.deepcopy(cases[1].ground_truth.model_dump(mode="json"))
    r1["decision"] = "approve"
    _write_jsonl(
        rollouts_path,
        [
            _pred_from_dict(cases[0].case_id, "student-s", r0),
            _pred_from_dict(cases[1].case_id, "student-s", r1),
        ],
    )
    _write_jsonl(
        teacher_path,
        [_pred_from_dict(c.case_id, "teacher-gold", c.ground_truth.model_dump(mode="json")) for c in cases],
    )

    assert pipeline_main(
        [
            "hard-case-mine",
            "--student-rollouts", str(rollouts_path),
            "--cases", str(cases_path),
            "--eval-file", str(eval_path),
            "--out", str(hard_path),
            "--oversample-factor", "2",
            "--critical-oversample-factor", "3",
        ]
    ) == 0

    assert pipeline_main(
        [
            "teacher-sft",
            "--predictions", str(teacher_path),
            "--cases", str(hard_path),
            "--eval-file", str(eval_path),
            "--out", str(sft_path),
            "--summary", str(sft_sum),
        ]
    ) == 0

    sft_rows = _read_jsonl(sft_path)
    assert len(sft_rows) == 5  # 2x case 0 + 3x case 1
    assert len({r["sample_uid"] for r in sft_rows}) == 5
    summary = json.loads(sft_sum.read_text(encoding="utf-8"))
    assert summary["duplicated_emissions"] == 3
    assert summary["prompt_mode"] == "zero_shot"


def test_p03_unsupported_claims_possessive_and_duration_hyphen() -> None:
    from kyc.eval.metrics import deterministic_unsupported_claims

    case = _build_fixture_cases()[0]
    narrative = (
        "Clara Testsample's passport TSTD00001 was reviewed under the 120-day PoA policy window. "
        "Clara Testsample's DOB 1990-05-14 aligns with the submitted 10-year passport record. "
        "The proof of address dated 2026-03-10 falls well within the active recency limits. "
        "No screening hits appeared and final risk rating remains low."
    )
    res = deterministic_unsupported_claims(narrative, case.packet_text)
    assert res["unsupported_claims"] == []
    assert res["unsupported_claims_rate"] == 0.0
