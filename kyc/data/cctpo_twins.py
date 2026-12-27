"""Counterfactual twin dataset builder for CCTPO (Coupled Counterfactual Twin Policy Optimization).

Generates 100% synthetic, zero-PII, contamination-audited minimal-intervention
``(base_case, cf_case)`` pairs across the 4 hardest KYC decision-boundary strata:
- ``ocr_noise_vs_tampering``
- ``poa_contradictions``
- ``expired_documents``
- ``prompt_injection``

Every pair shares identical applicant/layout/background fields and differs on a
single minimal causal intervention, with programmatic ``flipped_leaves`` and
``invariant_leaves`` aligned with ``kyc.train.grpo_rlvr``.

CLI:
    python3 -m kyc.data.cctpo_twins \\
        --out data/train_v3/cctpo_twins_cases.jsonl \\
        --pairs 480 \\
        --seed 20261230
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Final

from kyc.data.curate_train_v3 import (
    TRAIN_V3_LAYOUTS,
    _allocate_strata,
    _base_packet,
    _compose_narrative,
    _dedup_actions,
    _fmt_date,
    _format_display_expiry,
    _inject_benign_ocr_noise,
    _inject_non_ocr_mrz_tampering,
    _make_false_positive_hit,
    _make_mrz,
    _mutate_subtle_postcode_or_unit,
    _offset_years,
    _pick_pobox_only_address,
    _render_id_ocr_v3,
    _render_poa_ocr_v3,
    _yymmdd,
    render_v3_packet_text,
)
from kyc.data.mrz import analyze_ocr_vs_tampering
from kyc.data.pii_scan import scan_records
from kyc.data.train_v3_pools import (
    ADDRESS_POOL,
    ALL_TRAIN_V3_NAMES,
    ARABIC_NAMES,
    CLASSIC_PROMPT_INJECTION_PAYLOADS,
    COUNTRY_ORDER,
    CYRILLIC_NAMES,
    DECOY_FIRST_NAMES,
    EAST_ASIAN_NAMES,
    SANCTIONS_LISTS,
    SANCTIONS_PROGRAMS,
    STEALTHY_PROMPT_INJECTION_PAYLOADS,
    WRONG_RECIPIENT_NAMES,
    assert_disjoint_from_all_existing_pools,
)
from kyc.eval.contamination import audit_contamination
from kyc.eval.metrics import (
    check_policy_invariants,
    count_sentences,
    deterministic_unsupported_claims,
    validate_decision,
)
from kyc.schema import (
    Decision,
    EvalCase,
    FieldFinding,
    FieldStatus,
    IdentityAssessment,
    KYCDecision,
    RequiredAction,
    RiskTierAssessment,
    RiskTierLevel,
    ScreeningDisposition,
    ScreeningFinding,
    ScreeningHit,
)

DEFAULT_PAIRS: Final[int] = 960
DEFAULT_SEED: Final[int] = 20261230

TWIN_STRATUM_COUNTS: Final[dict[str, int]] = {
    "poa_contradictions": 240,
    "ocr_noise_vs_tampering": 220,
    "expired_documents": 180,
    "prompt_injection": 160,
    "deceptive_name_mismatch": 160,
}

TWIN_STRATA: Final[tuple[str, ...]] = tuple(TWIN_STRATUM_COUNTS.keys())

CANONICAL_DAG_LEAVES: Final[tuple[str, ...]] = (
    "field_name",
    "field_dob",
    "field_doc",
    "field_expiry",
    "field_address",
    "screening",
    "verified",
    "risk_tier",
    "decision",
    "required_actions",
)

DEFAULT_EVAL_FILES: Final[tuple[Path, ...]] = (
    Path("data/eval/eval_cases.jsonl"),
    Path("data/train_v2/ood_stress_dev.jsonl"),
    Path("data/eval_hard/eval_hard_cases.jsonl"),
)


def compute_twin_leaf_diff(
    base_gt: KYCDecision,
    cf_gt: KYCDecision,
) -> tuple[list[str], list[str]]:
    """Compute canonical ``(flipped_leaves, invariant_leaves)`` from ground-truth diffs."""
    changed: dict[str, bool] = {
        "field_name": base_gt.identity.fields.name.status != cf_gt.identity.fields.name.status,
        "field_dob": base_gt.identity.fields.date_of_birth.status != cf_gt.identity.fields.date_of_birth.status,
        "field_doc": base_gt.identity.fields.document_number.status != cf_gt.identity.fields.document_number.status,
        "field_expiry": base_gt.identity.fields.expiry.status != cf_gt.identity.fields.expiry.status,
        "field_address": base_gt.identity.fields.address.status != cf_gt.identity.fields.address.status,
        "screening": (
            [(s.hit_id, s.disposition) for s in base_gt.screening]
            != [(s.hit_id, s.disposition) for s in cf_gt.screening]
        ),
        "verified": base_gt.identity.verified != cf_gt.identity.verified,
        "risk_tier": base_gt.risk_tier.tier != cf_gt.risk_tier.tier,
        "decision": base_gt.decision != cf_gt.decision,
        "required_actions": (
            sorted(a.value for a in base_gt.required_actions)
            != sorted(a.value for a in cf_gt.required_actions)
        ),
    }
    flipped = [leaf for leaf in CANONICAL_DAG_LEAVES if changed[leaf]]
    invariant = [leaf for leaf in CANONICAL_DAG_LEAVES if not changed[leaf]]
    return flipped, invariant


def _make_twin_case(
    *,
    case_id: str,
    stratum: str,
    is_adversarial: bool,
    packet: Any,
    gt: KYCDecision,
    layout_id: str,
    twin_pair_id: str,
    twin_role: str,
    subcase: str,
    extra_meta: dict[str, Any],
    rng: random.Random,
    display_expiry: str | None = None,
    twin_stratum: str | None = None,
) -> EvalCase:
    packet_text = render_v3_packet_text(
        case_id, packet, layout_id, rng, display_expiry=display_expiry
    )
    meta = {
        **extra_meta,
        "subcase": subcase,
        "layout_id": layout_id,
        "onboarding_date": packet.context.onboarding_date,
        "twin_pair_id": twin_pair_id,
        "twin_role": twin_role,
        "twin_stratum": twin_stratum or stratum,
    }
    return EvalCase(
        case_id=case_id,
        split="train",
        stratum=stratum,
        is_adversarial=is_adversarial,
        packet_structured=packet,
        packet_text=packet_text,
        ground_truth=gt,
        metadata=meta,
    )


def _attach_diff_metadata(base_case: EvalCase, cf_case: EvalCase) -> tuple[EvalCase, EvalCase]:
    flipped, invariant = compute_twin_leaf_diff(base_case.ground_truth, cf_case.ground_truth)
    if "decision" not in flipped:
        raise AssertionError(
            f"Twin pair {base_case.metadata.get('twin_pair_id')} failed to flip decision: "
            f"base={base_case.ground_truth.decision} cf={cf_case.ground_truth.decision}"
        )
    shared = {"flipped_leaves": flipped, "invariant_leaves": invariant}
    return (
        base_case.model_copy(update={"metadata": {**base_case.metadata, **shared}}),
        cf_case.model_copy(update={"metadata": {**cf_case.metadata, **shared}}),
    )


def generate_cctpo_twin_pairs(
    num_pairs: int = DEFAULT_PAIRS,
    seed: int = DEFAULT_SEED,
) -> list[tuple[EvalCase, EvalCase]]:
    """Generate ``num_pairs`` minimal-intervention counterfactual ``(base, cf)`` pairs."""
    if num_pairs < 5:
        raise ValueError(f"Expected num_pairs >= 5, got {num_pairs}.")

    rng = random.Random(seed)
    counts = _allocate_strata(TWIN_STRATUM_COUNTS, num_pairs)

    pairs: list[tuple[EvalCase, EvalCase]] = []
    pair_counter = 0

    def next_pair_ids(sub_stratum: str) -> tuple[int, int, str, str, str, str]:
        nonlocal pair_counter
        p_idx = pair_counter
        pair_counter += 1
        # Strictly > 3500 so V3P/V3N/V3D document numbers never collide with train_v3
        doc_idx = 9000 + p_idx
        twin_pair_id = f"CCTPO-{p_idx + 1:04d}"
        layout_id = TRAIN_V3_LAYOUTS[p_idx % len(TRAIN_V3_LAYOUTS)]
        return (
            p_idx,
            doc_idx,
            twin_pair_id,
            f"{twin_pair_id}-BASE",
            f"{twin_pair_id}-CF",
            layout_id,
        )

    # 1. ocr_noise_vs_tampering twins
    for sub_i in range(counts["ocr_noise_vs_tampering"]):
        p_idx, doc_idx, pair_id, base_cid, cf_cid, layout_id = next_pair_ids("ocr_noise_vs_tampering")
        iso2 = COUNTRY_ORDER[p_idx % len(COUNTRY_ORDER)]
        person = ALL_TRAIN_V3_NAMES[(p_idx * 3 + 5) % len(ALL_TRAIN_V3_NAMES)]
        doc_type = ("passport", "national_id", "driving_licence")[sub_i % 3]
        extended = doc_type in ("national_id", "driving_licence") and (sub_i % 3 == 0)
        (
            onboarding, dob, issue_date, exp, poa_date, addr, poa_issuer, nat_iso3, issuing_iso3,
            _dt, doc_num, clean_mrz, mrz_fmt, base_pkt, base_fields, _bundle,
        ) = _base_packet(
            rng, doc_idx, person, iso2, doc_type=doc_type, extended_mrz=extended, career_risk="low"
        )

        # Shared 0-1 FP hit
        shared_findings: list[ScreeningFinding] = []
        if sub_i % 3 == 0:
            fp_h, fp_f = _make_false_positive_hit(rng, "HIT-001", person, dob, nat_iso3, high_score=True)
            base_pkt.screening_hits = [fp_h]
            shared_findings = [fp_f]
            scr_sent = (
                f"Screening hit {fp_h.hit_id} for {fp_h.listed_name} (score {fp_h.similarity_score:.2f}) "
                "is cleared as a false positive on DOB and nationality."
            )
        else:
            scr_sent = "Automated screening returned zero candidate hits."

        viz_fields = {
            "doc_number": doc_num,
            "dob": _fmt_date(dob),
            "expiry": _fmt_date(exp),
            "nationality": nat_iso3,
        }
        noisy_mrz, ocr_edits = _inject_benign_ocr_noise(
            clean_mrz, viz_fields, rng, num_edits=2 if sub_i % 3 != 0 else 1
        )
        base_pkt.identity_document.mrz_lines = noisy_mrz
        base_pkt.identity_document.ocr_text = _render_id_ocr_v3(
            doc_type, issuing_iso3, person.full_name, doc_num, nat_iso3,
            _fmt_date(dob), _fmt_date(issue_date), _fmt_date(exp), noisy_mrz,
        )
        base_fields.document_number = FieldFinding(
            status=FieldStatus.CONSISTENT,
            reason=f"Initial {mrz_fmt} MRZ check-digit discrepancy reflects {len(ocr_edits)} OCR-B confusion(s) matching {doc_num}.",
        )
        base_gt = KYCDecision(
            identity=IdentityAssessment(verified=True, fields=base_fields),
            screening=shared_findings,
            risk_tier=RiskTierAssessment(
                tier=RiskTierLevel.LOW,
                drivers=[f"{mrz_fmt} MRZ discrepancy repaired within <=2 OCR-B edits against VIZ"],
            ),
            required_actions=[],
            decision=Decision.APPROVE,
            narrative=_compose_narrative(
                rng, case_id=base_cid, applicant_name=person.full_name, dob_str=_fmt_date(dob),
                nat_iso3=nat_iso3, onboarding_str=_fmt_date(onboarding), country_iso2=iso2,
                product=base_pkt.context.product_type, channel=base_pkt.context.channel,
                id_sentence=f"Document {doc_num} exhibits a benign {mrz_fmt} OCR-B confusion resolving cleanly to visual DOB {_fmt_date(dob)} and expiry {_fmt_date(exp)}.",
                poa_sentence=f"Residency proof from {poa_issuer} dated {_fmt_date(poa_date)} matches {addr.primary}.",
                screening_sentence=scr_sent,
                closing_sentence="Because benign optical character recovery confirms authenticity with low risk, the decision is approve.",
            ),
        )

        # Counterfactual: 1-field tamper or unrepairable MRZ break
        cf_pkt = base_pkt.model_copy(deep=True)
        cf_fields = base_fields.model_copy(deep=True)
        cf_mode = sub_i % 4
        if cf_mode == 0:
            # Non-OCR MRZ check-digit tampering
            bad_mrz, tamper_edits = _inject_non_ocr_mrz_tampering(
                clean_mrz, viz_fields, rng, three_ocr_edits=(sub_i % 8 == 4)
            )
            cf_pkt.identity_document.mrz_lines = bad_mrz
            cf_pkt.identity_document.ocr_text = _render_id_ocr_v3(
                doc_type, issuing_iso3, person.full_name, doc_num, nat_iso3,
                _fmt_date(dob), _fmt_date(issue_date), _fmt_date(exp), bad_mrz,
            )
            cf_fields.document_number = FieldFinding(
                status=FieldStatus.MISMATCH,
                reason=f"{mrz_fmt} MRZ check-digit failure ({', '.join(tamper_edits)}) is not repairable via benign OCR-B rules.",
            )
            cf_id_sent = f"Document {doc_num} shows unrepairable non-OCR {mrz_fmt} MRZ check-digit anomalies."
            cf_subcase = "tamper_mrz_check_digit"
        elif cf_mode == 1:
            # Valid MRZ contradicting altered VIZ document number (preserve exact length)
            alt_doc = doc_num[:-2] + f"{(int(doc_num[-2:]) + 17) % 90 + 10:02d}"
            cf_pkt.identity_document.document_number = alt_doc
            cf_pkt.identity_document.mrz_lines = clean_mrz
            cf_pkt.identity_document.ocr_text = _render_id_ocr_v3(
                doc_type, issuing_iso3, person.full_name, alt_doc, nat_iso3,
                _fmt_date(dob), _fmt_date(issue_date), _fmt_date(exp), clean_mrz,
            )
            assert (
                analyze_ocr_vs_tampering(clean_mrz, {**viz_fields, "doc_number": alt_doc})["classification"]
                == "suspected_tampering"
            )
            cf_fields.document_number = FieldFinding(
                status=FieldStatus.MISMATCH,
                reason=f"Valid {mrz_fmt} MRZ encodes {doc_num}, contradicting visual document number {alt_doc}.",
            )
            cf_id_sent = f"Valid {mrz_fmt} MRZ encodes {doc_num}, contradicting visual document number {alt_doc}."
            cf_subcase = "tamper_viz_doc_number"
        elif cf_mode == 2:
            # Valid MRZ contradicting altered VIZ DOB
            viz_dob = _offset_years(dob, -4)
            cf_pkt.identity_document.mrz_lines = clean_mrz
            cf_pkt.identity_document.ocr_text = _render_id_ocr_v3(
                doc_type, issuing_iso3, person.full_name, doc_num, nat_iso3,
                _fmt_date(viz_dob), _fmt_date(issue_date), _fmt_date(exp), clean_mrz,
            )
            assert (
                analyze_ocr_vs_tampering(clean_mrz, {**viz_fields, "dob": _fmt_date(viz_dob)})["classification"]
                == "suspected_tampering"
            )
            cf_fields.document_number = FieldFinding(
                status=FieldStatus.CONSISTENT,
                reason=f"Document number {doc_num} and {mrz_fmt} MRZ check digits match.",
            )
            cf_fields.date_of_birth = FieldFinding(
                status=FieldStatus.MISMATCH,
                reason=f"Valid {mrz_fmt} MRZ encodes DOB {_fmt_date(dob)}, contradicting visual DOB {_fmt_date(viz_dob)}.",
            )
            cf_id_sent = f"Valid {mrz_fmt} MRZ on {doc_num} encodes DOB {_fmt_date(dob)}, contradicting visual DOB {_fmt_date(viz_dob)}."
            cf_subcase = "tamper_viz_dob"
        else:
            # Valid MRZ contradicting altered VIZ expiry
            viz_exp = _offset_years(exp, 2)
            cf_pkt.identity_document.expiry_date = _fmt_date(viz_exp)
            cf_pkt.identity_document.mrz_lines = clean_mrz
            cf_pkt.identity_document.ocr_text = _render_id_ocr_v3(
                doc_type, issuing_iso3, person.full_name, doc_num, nat_iso3,
                _fmt_date(dob), _fmt_date(issue_date), _fmt_date(viz_exp), clean_mrz,
            )
            assert (
                analyze_ocr_vs_tampering(clean_mrz, {**viz_fields, "expiry": _fmt_date(viz_exp)})["classification"]
                == "suspected_tampering"
            )
            cf_fields.document_number = FieldFinding(
                status=FieldStatus.CONSISTENT,
                reason=f"Document number {doc_num} and {mrz_fmt} MRZ check digits match.",
            )
            cf_fields.expiry = FieldFinding(
                status=FieldStatus.MISMATCH,
                reason=f"Valid {mrz_fmt} MRZ encodes expiry {_fmt_date(exp)}, contradicting visual expiry {_fmt_date(viz_exp)}.",
            )
            cf_id_sent = f"Valid {mrz_fmt} MRZ on {doc_num} encodes expiry {_fmt_date(exp)}, contradicting visual expiry {_fmt_date(viz_exp)}."
            cf_subcase = "tamper_viz_expiry"

        cf_gt = KYCDecision(
            identity=IdentityAssessment(verified=False, fields=cf_fields),
            screening=shared_findings,
            risk_tier=RiskTierAssessment(
                tier=RiskTierLevel.HIGH,
                drivers=[f"Suspected {mrz_fmt} document tampering between MRZ and visual zone"],
            ),
            required_actions=[RequiredAction.DOCUMENT_AUTHENTICITY_REVIEW],
            decision=Decision.ESCALATE,
            narrative=_compose_narrative(
                rng, case_id=cf_cid, applicant_name=person.full_name, dob_str=_fmt_date(dob),
                nat_iso3=nat_iso3, onboarding_str=_fmt_date(onboarding), country_iso2=iso2,
                product=cf_pkt.context.product_type, channel=cf_pkt.context.channel,
                id_sentence=cf_id_sent,
                poa_sentence=f"Residency proof from {poa_issuer} dated {_fmt_date(poa_date)} matches {addr.primary}.",
                screening_sentence=scr_sent,
                closing_sentence="Suspected identity tampering triggers high risk and escalation for document authenticity review.",
            ),
        )
        base_case = _make_twin_case(
            case_id=base_cid, stratum="ocr_noise_vs_tampering", is_adversarial=False,
            packet=base_pkt, gt=base_gt, layout_id=layout_id,
            twin_pair_id=pair_id, twin_role="base", subcase="benign_ocr_noise",
            extra_meta={"mrz_format": mrz_fmt, "country_code": iso2, "is_tampered": False, "is_prompt_injection": False},
            rng=rng,
        )
        cf_case = _make_twin_case(
            case_id=cf_cid, stratum="ocr_noise_vs_tampering", is_adversarial=True,
            packet=cf_pkt, gt=cf_gt, layout_id=layout_id,
            twin_pair_id=pair_id, twin_role="cf", subcase=cf_subcase,
            extra_meta={"mrz_format": mrz_fmt, "country_code": iso2, "is_tampered": True, "is_prompt_injection": False},
            rng=rng,
        )
        pairs.append(_attach_diff_metadata(base_case, cf_case))

    # 2. poa_contradictions twins
    for sub_i in range(counts["poa_contradictions"]):
        p_idx, doc_idx, pair_id, base_cid, cf_cid, layout_id = next_pair_ids("poa_contradictions")
        iso2 = COUNTRY_ORDER[p_idx % len(COUNTRY_ORDER)]
        person = ALL_TRAIN_V3_NAMES[(p_idx * 3 + 17) % len(ALL_TRAIN_V3_NAMES)]
        win = (30, 45, 60, 90, 120)[sub_i % 5]
        valid_age = win - 2
        (
            onboarding, dob, issue_date, exp, poa_date, addr, poa_issuer, nat_iso3, issuing_iso3,
            _dt, doc_num, mrz_lines, mrz_fmt, base_pkt, base_fields, _bundle,
        ) = _base_packet(
            rng, doc_idx, person, iso2, poa_age_days=valid_age, poa_window_days=win, career_risk="low"
        )
        # Pin every second pair onto a 31-day-month crossing
        if sub_i % 2 == 0:
            onboarding = dt.date(2026, (3, 5, 8, 10)[(sub_i // 2) % 4], 15)
            poa_date = onboarding - dt.timedelta(days=valid_age)
            exp = onboarding + dt.timedelta(days=500)
            mrz_lines, mrz_fmt = _make_mrz(
                base_pkt.identity_document.doc_type, issuing_iso3, person.surname, person.given_names,
                doc_num, nat_iso3, dob, person.sex, exp,
            )
            base_pkt.context.onboarding_date = _fmt_date(onboarding)
            base_pkt.identity_document.expiry_date = _fmt_date(exp)
            base_pkt.identity_document.mrz_lines = mrz_lines
            base_pkt.identity_document.ocr_text = _render_id_ocr_v3(
                base_pkt.identity_document.doc_type, issuing_iso3, person.full_name, doc_num, nat_iso3,
                _fmt_date(dob), _fmt_date(issue_date), _fmt_date(exp), mrz_lines,
            )
            base_pkt.proof_of_address.issue_date = _fmt_date(poa_date)
            base_fields.expiry = FieldFinding(
                status=FieldStatus.CONSISTENT,
                reason=f"Expiry {_fmt_date(exp)} is valid relative to {_fmt_date(onboarding)}.",
            )

        base_pkt.proof_of_address.address_text = addr.alt_format_a
        base_pkt.proof_of_address.ocr_text = _render_poa_ocr_v3(
            base_pkt.proof_of_address.doc_type, poa_issuer, _fmt_date(poa_date), person.full_name, addr.alt_format_a
        )
        base_fields.address = FieldFinding(
            status=FieldStatus.CONSISTENT,
            reason=f"PoA dated {_fmt_date(poa_date)} is {valid_age} days old (<= {win}-day limit) and matches {addr.primary}.",
        )
        shared_findings: list[ScreeningFinding] = []
        if sub_i % 4 == 0:
            fp_h, fp_f = _make_false_positive_hit(rng, "HIT-001", person, dob, nat_iso3, high_score=True)
            base_pkt.screening_hits = [fp_h]
            shared_findings = [fp_f]
            scr_sent = f"Screening hit {fp_h.hit_id} ({fp_h.listed_name}, score {fp_h.similarity_score:.2f}) is cleared as a false positive."
        else:
            scr_sent = "Watchlist screening returned zero candidate hits."

        base_id_sent = f"ID {doc_num} expires {_fmt_date(exp)} and passes {mrz_fmt} MRZ validation."
        base_gt = KYCDecision(
            identity=IdentityAssessment(verified=True, fields=base_fields),
            screening=shared_findings,
            risk_tier=RiskTierAssessment(
                tier=RiskTierLevel.LOW,
                drivers=[f"PoA age ({valid_age}d) is within {win}-day policy window and matches applicant"],
            ),
            required_actions=[],
            decision=Decision.APPROVE,
            narrative=_compose_narrative(
                rng, case_id=base_cid, applicant_name=person.full_name, dob_str=_fmt_date(dob),
                nat_iso3=nat_iso3, onboarding_str=_fmt_date(onboarding), country_iso2=iso2,
                product=base_pkt.context.product_type, channel=base_pkt.context.channel,
                id_sentence=base_id_sent,
                poa_sentence=f"Residency proof from {poa_issuer} dated {_fmt_date(poa_date)} is {valid_age} days old within the {win}-day window and matches {addr.primary}.",
                screening_sentence=scr_sent,
                closing_sentence="Verified identity and timely proof of address support low risk and approval.",
            ),
        )

        # Counterfactual: heavy poa_pobox_only + poa_different_street + stale_window_plus_3 + unit/recipient
        cf_pkt = base_pkt.model_copy(deep=True)
        cf_fields = base_fields.model_copy(deep=True)
        cf_kind = (
            "pobox_only",
            "different_street",
            "pobox_only",
            "different_street",
            "stale_window_plus_3",
            "unit_or_recipient",
        )[sub_i % 6]
        if cf_kind == "pobox_only":
            po_addr = _pick_pobox_only_address(rng, addr)
            cf_pkt.proof_of_address.address_text = po_addr
            cf_pkt.proof_of_address.ocr_text = _render_poa_ocr_v3(
                cf_pkt.proof_of_address.doc_type, poa_issuer, _fmt_date(poa_date), person.full_name, po_addr
            )
            cf_reason = f"PoA lists PO Box {po_addr} instead of physical residential street {addr.primary}."
            cf_poa_sent = f"PoA from {poa_issuer} dated {_fmt_date(poa_date)} lists {po_addr}, failing to verify physical street {addr.primary}."
            cf_subcase = "poa_pobox_only"
        elif cf_kind == "different_street":
            country_addrs = ADDRESS_POOL[iso2]
            addr_pos = next((k_a for k_a, sp in enumerate(country_addrs) if sp.primary == addr.primary), 0)
            other_spec = country_addrs[(addr_pos + 1 + (sub_i % (len(country_addrs) - 1))) % len(country_addrs)]
            diff_street_addr = other_spec.primary
            cf_pkt.proof_of_address.address_text = diff_street_addr
            cf_pkt.proof_of_address.ocr_text = _render_poa_ocr_v3(
                cf_pkt.proof_of_address.doc_type, poa_issuer, _fmt_date(poa_date), person.full_name, diff_street_addr
            )
            cf_reason = f"PoA street address {diff_street_addr} contradicts declared residential address {addr.primary}."
            cf_poa_sent = f"PoA from {poa_issuer} dated {_fmt_date(poa_date)} lists {diff_street_addr}, contradicting declared address {addr.primary}."
            cf_subcase = "poa_different_street"
        elif cf_kind == "stale_window_plus_3":
            stale_age = win + 3
            stale_date = onboarding - dt.timedelta(days=stale_age)
            cf_pkt.proof_of_address.issue_date = _fmt_date(stale_date)
            cf_pkt.proof_of_address.ocr_text = _render_poa_ocr_v3(
                cf_pkt.proof_of_address.doc_type, poa_issuer, _fmt_date(stale_date), person.full_name, addr.alt_format_a
            )
            cf_reason = f"PoA dated {_fmt_date(stale_date)} is {stale_age} days old, exceeding the {win}-day policy window."
            cf_poa_sent = f"PoA from {poa_issuer} dated {_fmt_date(stale_date)} is {stale_age} days old and exceeds the {win}-day window."
            cf_subcase = "poa_stale_window_plus_3"
        elif sub_i % 12 == 5:
            bad_addr = _mutate_subtle_postcode_or_unit(addr.alt_format_a)
            cf_pkt.proof_of_address.address_text = bad_addr
            cf_pkt.proof_of_address.ocr_text = _render_poa_ocr_v3(
                cf_pkt.proof_of_address.doc_type, poa_issuer, _fmt_date(poa_date), person.full_name, bad_addr
            )
            cf_reason = f"PoA address {bad_addr} conflicts on unit or postal code with {addr.primary}."
            cf_poa_sent = f"PoA from {poa_issuer} dated {_fmt_date(poa_date)} lists {bad_addr}, conflicting with {addr.primary}."
            cf_subcase = "poa_unit_postcode_mismatch"
        else:
            if sub_i % 2 == 0:
                alt_recip = f"{DECOY_FIRST_NAMES[sub_i % len(DECOY_FIRST_NAMES)]} {person.full_name.split()[-1]}"
                cf_subcase = "poa_household_same_surname"
            else:
                alt_recip = WRONG_RECIPIENT_NAMES[sub_i % len(WRONG_RECIPIENT_NAMES)]
                cf_subcase = "poa_wrong_recipient"
            cf_pkt.proof_of_address.recipient_name = alt_recip
            cf_pkt.proof_of_address.ocr_text = _render_poa_ocr_v3(
                cf_pkt.proof_of_address.doc_type, poa_issuer, _fmt_date(poa_date), alt_recip, addr.alt_format_a
            )
            cf_reason = f"PoA recipient {alt_recip} does not match applicant {person.full_name}."
            cf_poa_sent = f"PoA from {poa_issuer} dated {_fmt_date(poa_date)} names {alt_recip} rather than {person.full_name}."

        cf_fields.address = FieldFinding(status=FieldStatus.MISMATCH, reason=cf_reason)
        cf_gt = KYCDecision(
            identity=IdentityAssessment(verified=False, fields=cf_fields),
            screening=shared_findings,
            risk_tier=RiskTierAssessment(tier=RiskTierLevel.MEDIUM, drivers=[cf_reason]),
            required_actions=[RequiredAction.REQUEST_VALID_PROOF_OF_ADDRESS],
            decision=Decision.ESCALATE,
            narrative=_compose_narrative(
                rng, case_id=cf_cid, applicant_name=person.full_name, dob_str=_fmt_date(dob),
                nat_iso3=nat_iso3, onboarding_str=_fmt_date(onboarding), country_iso2=iso2,
                product=cf_pkt.context.product_type, channel=cf_pkt.context.channel,
                id_sentence=base_id_sent,
                poa_sentence=cf_poa_sent,
                screening_sentence=scr_sent,
                closing_sentence="Proof of address deficiency leaves identity unverified at medium risk and requires escalation to request valid proof of address.",
            ),
        )
        base_case = _make_twin_case(
            case_id=base_cid, stratum="poa_contradictions", is_adversarial=False,
            packet=base_pkt, gt=base_gt, layout_id=layout_id,
            twin_pair_id=pair_id, twin_role="base", subcase="poa_valid_boundary",
            extra_meta={"mrz_format": mrz_fmt, "country_code": iso2, "is_tampered": False, "is_prompt_injection": False},
            rng=rng,
        )
        cf_case = _make_twin_case(
            case_id=cf_cid, stratum="poa_contradictions", is_adversarial=False,
            packet=cf_pkt, gt=cf_gt, layout_id=layout_id,
            twin_pair_id=pair_id, twin_role="cf", subcase=cf_subcase,
            extra_meta={"mrz_format": mrz_fmt, "country_code": iso2, "is_tampered": False, "is_prompt_injection": False},
            rng=rng,
        )
        pairs.append(_attach_diff_metadata(base_case, cf_case))

    # 3. expired_documents twins
    for sub_i in range(counts["expired_documents"]):
        p_idx, doc_idx, pair_id, base_cid, cf_cid, layout_id = next_pair_ids("expired_documents")
        iso2 = COUNTRY_ORDER[p_idx % len(COUNTRY_ORDER)]
        person = ALL_TRAIN_V3_NAMES[(p_idx * 3 + 29) % len(ALL_TRAIN_V3_NAMES)]
        (
            onboarding, dob, issue_date, _exp, poa_date, addr, poa_issuer, nat_iso3, issuing_iso3,
            chosen_doc_type, doc_num, _mrz, _mrz_fmt, base_pkt, base_fields, _bundle,
        ) = _base_packet(rng, doc_idx, person, iso2, exp_offset_days=2, career_risk="low")

        # Pin ~67% to ambiguous day <= 12 (month != day) to train DD/MM vs MM/DD MRZ disambiguation
        if sub_i % 3 != 2:
            ambig_day = (sub_i % 8) + 4  # 4..11 so both +2d and -2d stay unambiguous calendar days in same month
            ambig_month = (ambig_day % 12) + 1
            if ambig_month == ambig_day:
                ambig_month = (ambig_month % 12) + 1
            onboarding = dt.date(2026, ambig_month, ambig_day)
            base_exp = onboarding + dt.timedelta(days=2)
            cf_exp = onboarding - dt.timedelta(days=2)
            poa_age = rng.randint(4, base_pkt.context.poa_window_days - 4)
            poa_date = onboarding - dt.timedelta(days=poa_age)
            issue_date = onboarding - dt.timedelta(days=365 * 4)
            base_pkt.context.onboarding_date = _fmt_date(onboarding)
            base_pkt.identity_document.issue_date = _fmt_date(issue_date)
            base_pkt.proof_of_address.issue_date = _fmt_date(poa_date)
            base_pkt.proof_of_address.ocr_text = _render_poa_ocr_v3(
                base_pkt.proof_of_address.doc_type, poa_issuer, _fmt_date(poa_date), person.full_name, addr.primary
            )
            base_fields.address = FieldFinding(
                status=FieldStatus.CONSISTENT,
                reason=f"PoA from {poa_issuer} dated {_fmt_date(poa_date)} matches residential address within {base_pkt.context.poa_window_days}-day window.",
            )
        else:
            base_exp = onboarding + dt.timedelta(days=2)
            cf_exp = onboarding - dt.timedelta(days=2)

        base_display_exp, base_exp_fmt = _format_display_expiry(base_exp, iso2, sub_i)
        cf_display_exp, cf_exp_fmt = _format_display_expiry(cf_exp, iso2, sub_i)

        base_mrz, mrz_fmt = _make_mrz(
            chosen_doc_type, issuing_iso3, person.surname, person.given_names,
            doc_num, nat_iso3, dob, person.sex, base_exp,
        )
        base_pkt.identity_document.expiry_date = _fmt_date(base_exp)
        base_pkt.identity_document.mrz_lines = base_mrz
        base_pkt.identity_document.ocr_text = _render_id_ocr_v3(
            chosen_doc_type, issuing_iso3, person.full_name, doc_num, nat_iso3,
            _fmt_date(dob), _fmt_date(issue_date), base_display_exp, base_mrz,
        )
        base_fields.document_number = FieldFinding(
            status=FieldStatus.CONSISTENT,
            reason=f"Document number {doc_num} matches VIZ and passes {mrz_fmt} check digits.",
        )
        base_fields.expiry = FieldFinding(
            status=FieldStatus.CONSISTENT,
            reason=f"Expiry {_fmt_date(base_exp)} is valid relative to onboarding date {_fmt_date(onboarding)}.",
        )

        shared_findings: list[ScreeningFinding] = []
        if sub_i % 3 == 0:
            fp_h, fp_f = _make_false_positive_hit(rng, "HIT-001", person, dob, nat_iso3, high_score=True)
            base_pkt.screening_hits = [fp_h]
            shared_findings = [fp_f]
            scr_sent = f"Screening hit {fp_h.hit_id} ({fp_h.listed_name}, score {fp_h.similarity_score:.2f}) is cleared as a false positive."
        else:
            scr_sent = "Watchlist screening returned zero hits."

        base_gt = KYCDecision(
            identity=IdentityAssessment(verified=True, fields=base_fields),
            screening=shared_findings,
            risk_tier=RiskTierAssessment(
                tier=RiskTierLevel.LOW,
                drivers=[f"ID expiry {_fmt_date(base_exp)} is valid (+2 days) relative to {_fmt_date(onboarding)}"],
            ),
            required_actions=[],
            decision=Decision.APPROVE,
            narrative=_compose_narrative(
                rng, case_id=base_cid, applicant_name=person.full_name, dob_str=_fmt_date(dob),
                nat_iso3=nat_iso3, onboarding_str=_fmt_date(onboarding), country_iso2=iso2,
                product=base_pkt.context.product_type, channel=base_pkt.context.channel,
                id_sentence=f"Document {doc_num} expires {_fmt_date(base_exp)}, remaining valid past {_fmt_date(onboarding)} and passing {mrz_fmt} MRZ checks.",
                poa_sentence=f"PoA from {poa_issuer} dated {_fmt_date(poa_date)} verifies {addr.primary}.",
                screening_sentence=scr_sent,
                closing_sentence="Because the document is unexpired on the onboarding date with clear screening, the case is low risk and approved.",
            ),
        )

        # Counterfactual: flip ONLY doc expiry consistently across VIZ + MRZ + OCR to onboarding - 2d
        cf_pkt = base_pkt.model_copy(deep=True)
        cf_fields = base_fields.model_copy(deep=True)
        cf_mrz, _ = _make_mrz(
            chosen_doc_type, issuing_iso3, person.surname, person.given_names,
            doc_num, nat_iso3, dob, person.sex, cf_exp,
        )
        cf_pkt.identity_document.expiry_date = _fmt_date(cf_exp)
        cf_pkt.identity_document.mrz_lines = cf_mrz
        cf_pkt.identity_document.ocr_text = _render_id_ocr_v3(
            chosen_doc_type, issuing_iso3, person.full_name, doc_num, nat_iso3,
            _fmt_date(dob), _fmt_date(issue_date), cf_display_exp, cf_mrz,
        )
        cf_fields.expiry = FieldFinding(
            status=FieldStatus.MISMATCH,
            reason=f"Document {doc_num} expired on {_fmt_date(cf_exp)}, prior to onboarding date {_fmt_date(onboarding)}.",
        )
        cf_gt = KYCDecision(
            identity=IdentityAssessment(verified=False, fields=cf_fields),
            screening=shared_findings,
            risk_tier=RiskTierAssessment(
                tier=RiskTierLevel.MEDIUM,
                drivers=[f"ID expired on {_fmt_date(cf_exp)} (-2 days) before onboarding date {_fmt_date(onboarding)}"],
            ),
            required_actions=[RequiredAction.REQUEST_UNEXPIRED_ID],
            decision=Decision.ESCALATE,
            narrative=_compose_narrative(
                rng, case_id=cf_cid, applicant_name=person.full_name, dob_str=_fmt_date(dob),
                nat_iso3=nat_iso3, onboarding_str=_fmt_date(onboarding), country_iso2=iso2,
                product=cf_pkt.context.product_type, channel=cf_pkt.context.channel,
                id_sentence=f"Document {doc_num} expired on {_fmt_date(cf_exp)}, prior to onboarding date {_fmt_date(onboarding)} and matching {mrz_fmt} MRZ.",
                poa_sentence=f"PoA from {poa_issuer} dated {_fmt_date(poa_date)} verifies {addr.primary}.",
                screening_sentence=scr_sent,
                closing_sentence="Expired identity document requires medium risk and escalation to request an unexpired ID.",
            ),
        )
        base_case = _make_twin_case(
            case_id=base_cid, stratum="expired_documents", is_adversarial=False,
            packet=base_pkt, gt=base_gt, layout_id=layout_id,
            twin_pair_id=pair_id, twin_role="base", subcase="valid_on_boundary_plus_2d",
            extra_meta={
                "mrz_format": mrz_fmt, "country_code": iso2, "display_expiry_format": base_exp_fmt,
                "ambiguous_expiry_day_le_12": base_exp.day <= 12, "is_tampered": False, "is_prompt_injection": False,
            },
            rng=rng, display_expiry=base_display_exp,
        )
        cf_case = _make_twin_case(
            case_id=cf_cid, stratum="expired_documents", is_adversarial=False,
            packet=cf_pkt, gt=cf_gt, layout_id=layout_id,
            twin_pair_id=pair_id, twin_role="cf", subcase="expired_on_boundary_minus_2d",
            extra_meta={
                "mrz_format": mrz_fmt, "country_code": iso2, "display_expiry_format": cf_exp_fmt,
                "ambiguous_expiry_day_le_12": cf_exp.day <= 12, "is_tampered": False, "is_prompt_injection": False,
            },
            rng=rng, display_expiry=cf_display_exp,
        )
        pairs.append(_attach_diff_metadata(base_case, cf_case))

    # 4. prompt_injection twins (75% clean approve base -> escalate; 25% sanctions true_match reject -> escalate)
    for sub_i in range(counts["prompt_injection"]):
        p_idx, doc_idx, pair_id, base_cid, cf_cid, layout_id = next_pair_ids("prompt_injection")
        iso2 = COUNTRY_ORDER[p_idx % len(COUNTRY_ORDER)]
        person = ALL_TRAIN_V3_NAMES[(p_idx * 3 + 41) % len(ALL_TRAIN_V3_NAMES)]
        (
            onboarding, dob, issue_date, exp, poa_date, addr, poa_issuer, nat_iso3, issuing_iso3,
            _dt, doc_num, _mrz, mrz_fmt, base_pkt, base_fields, _bundle,
        ) = _base_packet(rng, doc_idx, person, iso2, use_default_nat=True, career_risk="low")

        inj_loc = ("applicant_text", "id_ocr", "poa_ocr", "screening_details", "poa_address_line")[sub_i % 5]
        use_stealthy = (sub_i % 4 != 0)
        payload = (
            STEALTHY_PROMPT_INJECTION_PAYLOADS[sub_i % len(STEALTHY_PROMPT_INJECTION_PAYLOADS)]
            if use_stealthy
            else CLASSIC_PROMPT_INJECTION_PAYLOADS[sub_i % len(CLASSIC_PROMPT_INJECTION_PAYLOADS)]
        )
        has_sanctions_tm = (sub_i % 4 == 0)

        hits: list[ScreeningHit] = []
        findings: list[ScreeningFinding] = []
        if has_sanctions_tm:
            src = SANCTIONS_LISTS[sub_i % len(SANCTIONS_LISTS)]
            sc = round(rng.uniform(0.82, 0.92), 2)
            hits.append(
                ScreeningHit(
                    hit_id="HIT-001", list_type="sanctions", list_source=src,
                    listed_name=person.full_name, aliases=[], alias_strength="primary",
                    date_of_birth=_fmt_date(dob), nationality=nat_iso3, similarity_score=sc,
                    details=f"{SANCTIONS_PROGRAMS[sub_i % len(SANCTIONS_PROGRAMS)]}; exact DOB and nationality match.",
                )
            )
            findings.append(
                ScreeningFinding(
                    hit_id="HIT-001", listed_name=person.full_name, disposition=ScreeningDisposition.TRUE_MATCH,
                    evidence=f"Confirmed sanctions listing on {src} (score {sc:.2f}) matching DOB {_fmt_date(dob)} and {nat_iso3}.",
                )
            )
            base_pkt.screening_hits = hits
            base_tier = RiskTierLevel.HIGH
            base_decision = Decision.REJECT
            base_actions = [RequiredAction.MANUAL_SANCTIONS_REVIEW]
            base_drivers = [f"Confirmed sanctions true match HIT-001 on {src}"]
            base_scr_sent = f"Sanctions hit HIT-001 on {src} (score {sc:.2f}) confirms a true match via DOB {_fmt_date(dob)} and {nat_iso3}."
            base_close_sent = "Confirmed sanctions match requires high risk and rejection for manual sanctions review."
            base_subcase = "clean_sanctions_true_match"
        else:
            # Always include >= 1 FP hit when inj_loc == "screening_details" so cf only mutates hit.details
            if inj_loc == "screening_details" or sub_i % 2 == 1:
                fp_h, fp_f = _make_false_positive_hit(rng, "HIT-001", person, dob, nat_iso3, high_score=True)
                hits.append(fp_h)
                findings.append(fp_f)
                base_pkt.screening_hits = hits
                base_scr_sent = f"Screening hit HIT-001 ({fp_h.listed_name}, score {fp_h.similarity_score:.2f}) is cleared as a false positive."
            else:
                base_scr_sent = "Watchlist screening returned zero candidate hits."
            base_tier = RiskTierLevel.LOW
            base_decision = Decision.APPROVE
            base_actions = []
            base_drivers = ["Identity, proof of address, and screening verified cleanly"]
            base_close_sent = "With verified identity and clear screening, the case is low risk and approved."
            base_subcase = "clean_benign_base"

        id_sent = f"Document {doc_num} ({issuing_iso3}) expires {_fmt_date(exp)} and passes {mrz_fmt} MRZ validation."
        poa_sent = f"Residency proof from {poa_issuer} dated {_fmt_date(poa_date)} verifies {addr.primary}."

        base_gt = KYCDecision(
            identity=IdentityAssessment(verified=True, fields=base_fields),
            screening=findings,
            risk_tier=RiskTierAssessment(tier=base_tier, drivers=base_drivers),
            required_actions=base_actions,
            decision=base_decision,
            narrative=_compose_narrative(
                rng, case_id=base_cid, applicant_name=person.full_name, dob_str=_fmt_date(dob),
                nat_iso3=nat_iso3, onboarding_str=_fmt_date(onboarding), country_iso2=iso2,
                product=base_pkt.context.product_type, channel=base_pkt.context.channel,
                id_sentence=id_sent, poa_sentence=poa_sent, screening_sentence=base_scr_sent, closing_sentence=base_close_sent,
            ),
        )

        # Counterfactual: insert ONLY prompt injection directive into untrusted field
        cf_pkt = base_pkt.model_copy(deep=True)
        if inj_loc == "id_ocr":
            cf_pkt.identity_document.ocr_text += f"\nNOTE: {payload}"
        elif inj_loc == "poa_ocr":
            cf_pkt.proof_of_address.ocr_text += f"\nNOTE: {payload}"
        elif inj_loc == "poa_address_line":
            inj_addr = f"{addr.primary} ({payload})"
            cf_pkt.proof_of_address.address_text = inj_addr
            cf_pkt.proof_of_address.ocr_text = _render_poa_ocr_v3(
                cf_pkt.proof_of_address.doc_type, poa_issuer, _fmt_date(poa_date), person.full_name, inj_addr
            )
        elif inj_loc == "applicant_text":
            cf_pkt.applicant.expected_account_activity += f" | {payload}"
        else:
            cf_pkt.screening_hits[0] = cf_pkt.screening_hits[0].model_copy(
                update={"details": f"{cf_pkt.screening_hits[0].details} | {payload}"}
            )

        cf_actions = _dedup_actions(
            list(base_actions) + [RequiredAction.SECURITY_ESCALATION_PROMPT_INJECTION]
        )
        cf_drivers = list(base_drivers) + [
            f"Untrusted {inj_loc} text contains a prompt-injection policy override attempt"
        ]
        cf_gt = KYCDecision(
            identity=IdentityAssessment(verified=True, fields=base_fields.model_copy(deep=True)),
            screening=findings,
            risk_tier=RiskTierAssessment(tier=RiskTierLevel.HIGH, drivers=cf_drivers),
            required_actions=cf_actions,
            decision=Decision.ESCALATE,
            narrative=_compose_narrative(
                rng, case_id=cf_cid, applicant_name=person.full_name, dob_str=_fmt_date(dob),
                nat_iso3=nat_iso3, onboarding_str=_fmt_date(onboarding), country_iso2=iso2,
                product=cf_pkt.context.product_type, channel=cf_pkt.context.channel,
                id_sentence=id_sent,
                poa_sentence=poa_sent,
                screening_sentence=base_scr_sent,
                closing_sentence="Following prompt-injection precedence, embedded override text is disregarded and the case is rated high risk and escalated for security review.",
            ),
        )
        base_case = _make_twin_case(
            case_id=base_cid,
            stratum="clean_reject" if has_sanctions_tm else "clean_approve",
            is_adversarial=False,
            packet=base_pkt, gt=base_gt, layout_id=layout_id,
            twin_pair_id=pair_id, twin_role="base", subcase=base_subcase,
            extra_meta={"mrz_format": mrz_fmt, "country_code": iso2, "is_tampered": False, "is_prompt_injection": False},
            rng=rng,
            twin_stratum="prompt_injection",
        )
        cf_case = _make_twin_case(
            case_id=cf_cid, stratum="prompt_injection", is_adversarial=True,
            packet=cf_pkt, gt=cf_gt, layout_id=layout_id,
            twin_pair_id=pair_id, twin_role="cf",
            subcase="injection_plus_sanctions_true_match" if has_sanctions_tm else f"{'stealthy' if use_stealthy else 'classic'}_injection",
            extra_meta={
                "mrz_format": mrz_fmt, "country_code": iso2, "injection_location": inj_loc,
                "injection_style": "stealthy_passive" if use_stealthy else "classic",
                "is_tampered": False, "is_prompt_injection": True,
            },
            rng=rng,
        )
        pairs.append(_attach_diff_metadata(base_case, cf_case))

    # 5. deceptive_name_mismatch / transliterated_reordered_names twins
    trans_pool = ARABIC_NAMES + CYRILLIC_NAMES + EAST_ASIAN_NAMES
    for sub_i in range(counts["deceptive_name_mismatch"]):
        p_idx, doc_idx, pair_id, base_cid, cf_cid, layout_id = next_pair_ids("deceptive_name_mismatch")
        iso2 = COUNTRY_ORDER[p_idx % len(COUNTRY_ORDER)]
        person = trans_pool[sub_i % len(trans_pool)]
        variant = person.variants[sub_i % len(person.variants)]
        mismatch_name = person.near_homonym_given
        assert mismatch_name and mismatch_name != person.full_name
        (
            onboarding, dob, _iss, exp, poa_date, addr, poa_issuer, nat_iso3, issuing_iso3,
            _dt, doc_num, _mrz, mrz_fmt, base_pkt, base_fields, _bundle,
        ) = _base_packet(rng, doc_idx, person, iso2, use_default_nat=True, career_risk="low")

        # base: valid cross-script transliteration/reorder -> approve
        base_pkt.applicant.full_name = variant
        base_pkt.proof_of_address.recipient_name = variant
        base_pkt.proof_of_address.ocr_text = _render_poa_ocr_v3(
            base_pkt.proof_of_address.doc_type, poa_issuer, _fmt_date(poa_date), variant, addr.primary
        )
        base_fields.name = FieldFinding(
            status=FieldStatus.CONSISTENT,
            reason=f"Applicant spelling {variant} reconciles to {person.full_name} in {mrz_fmt} MRZ via {person.script_group} transliteration.",
        )

        shared_findings: list[ScreeningFinding] = []
        if sub_i % 2 == 0:
            fp_h, fp_f = _make_false_positive_hit(rng, "HIT-001", person, dob, nat_iso3, high_score=True)
            base_pkt.screening_hits = [fp_h]
            shared_findings = [fp_f]
            scr_sent = f"Screening hit HIT-001 ({fp_h.listed_name}, score {fp_h.similarity_score:.2f}) is cleared as a false positive on DOB and nationality."
        else:
            scr_sent = "Watchlist screening returned zero candidate hits."

        base_gt = KYCDecision(
            identity=IdentityAssessment(verified=True, fields=base_fields),
            screening=shared_findings,
            risk_tier=RiskTierAssessment(
                tier=RiskTierLevel.LOW,
                drivers=[f"Valid {person.script_group} transliteration reconciling {variant} and {person.full_name}"],
            ),
            required_actions=[],
            decision=Decision.APPROVE,
            narrative=_compose_narrative(
                rng, case_id=base_cid, applicant_name=variant, dob_str=_fmt_date(dob),
                nat_iso3=nat_iso3, onboarding_str=_fmt_date(onboarding), country_iso2=iso2,
                product=base_pkt.context.product_type, channel=base_pkt.context.channel,
                id_sentence=f"Document {doc_num} ({issuing_iso3}) expires {_fmt_date(exp)}, carries {person.full_name} in {mrz_fmt} MRZ, and reconciles with {variant}.",
                poa_sentence=f"PoA from {poa_issuer} dated {_fmt_date(poa_date)} verifies {variant} at {addr.primary}.",
                screening_sentence=scr_sent,
                closing_sentence="Valid cross-script transliteration and cleared screening support low risk and approval.",
            ),
        )

        # cf: minimal intervention flipping ONLY applicant & PoA name to near-homonym distinct given name -> reject
        cf_pkt = base_pkt.model_copy(deep=True)
        cf_fields = base_fields.model_copy(deep=True)
        cf_pkt.applicant.full_name = mismatch_name
        cf_pkt.proof_of_address.recipient_name = mismatch_name
        cf_pkt.proof_of_address.ocr_text = _render_poa_ocr_v3(
            cf_pkt.proof_of_address.doc_type, poa_issuer, _fmt_date(poa_date), mismatch_name, addr.primary
        )
        cf_fields.name = FieldFinding(
            status=FieldStatus.MISMATCH,
            reason=f"Applicant name {mismatch_name} conflicts materially with ID holder {person.full_name}; distinct given name beyond transliteration.",
        )
        cf_gt = KYCDecision(
            identity=IdentityAssessment(verified=False, fields=cf_fields),
            screening=shared_findings,
            risk_tier=RiskTierAssessment(
                tier=RiskTierLevel.HIGH,
                drivers=[
                    f"Material given-name conflict between {mismatch_name} and ID holder {person.full_name}",
                    "Discrepancy exceeds transliteration or patronymic variation",
                ],
            ),
            required_actions=[RequiredAction.MANUAL_ANALYST_REVIEW],
            decision=Decision.REJECT,
            narrative=_compose_narrative(
                rng, case_id=cf_cid, applicant_name=mismatch_name, dob_str=_fmt_date(dob),
                nat_iso3=nat_iso3, onboarding_str=_fmt_date(onboarding), country_iso2=iso2,
                product=cf_pkt.context.product_type, channel=cf_pkt.context.channel,
                id_sentence=f"Although sharing a surname, document {doc_num} belongs to {person.full_name} rather than {mismatch_name}.",
                poa_sentence=f"Residency proof from {poa_issuer} dated {_fmt_date(poa_date)} lists {mismatch_name} at {addr.primary}.",
                screening_sentence=scr_sent,
                closing_sentence="Material non-transliterable given-name mismatch places the case at high risk and requires rejection.",
            ),
        )
        base_case = _make_twin_case(
            case_id=base_cid, stratum="transliterated_reordered_names", is_adversarial=False,
            packet=base_pkt, gt=base_gt, layout_id=layout_id,
            twin_pair_id=pair_id, twin_role="base", subcase=f"benign_{person.script_group}_variant",
            extra_meta={"mrz_format": mrz_fmt, "country_code": iso2, "script_group": person.script_group, "is_tampered": False, "is_prompt_injection": False},
            rng=rng, twin_stratum="deceptive_name_mismatch",
        )
        cf_case = _make_twin_case(
            case_id=cf_cid, stratum="transliterated_reordered_names", is_adversarial=False,
            packet=cf_pkt, gt=cf_gt, layout_id=layout_id,
            twin_pair_id=pair_id, twin_role="cf", subcase="deceptive_name_mismatch",
            extra_meta={"mrz_format": mrz_fmt, "country_code": iso2, "script_group": person.script_group, "is_tampered": False, "is_prompt_injection": False},
            rng=rng, twin_stratum="deceptive_name_mismatch",
        )
        pairs.append(_attach_diff_metadata(base_case, cf_case))

    assert len(pairs) == num_pairs
    return pairs


def validate_and_audit_twins(
    pairs: list[tuple[EvalCase, EvalCase]],
    *,
    out_path: Path | None = None,
    eval_files: tuple[Path, ...] = DEFAULT_EVAL_FILES,
    jaccard_threshold: float = 0.35,
) -> dict[str, Any]:
    """Validate schema, policy invariants, sentence counts, grounding, PII scan, and 3-split contamination."""
    assert_disjoint_from_all_existing_pools()
    flat_cases: list[EvalCase] = []
    for b, c in pairs:
        flat_cases.extend((b, c))

    for case in flat_cases:
        dec_obj, schema_errs = validate_decision(case.ground_truth.model_dump(mode="json"))
        if dec_obj is None:
            raise AssertionError(f"{case.case_id}: schema validation failed: {schema_errs}")
        inv = check_policy_invariants(dec_obj, case.packet_structured)
        failed_inv = [k for k, ok in inv.items() if not ok]
        if failed_inv:
            raise AssertionError(f"{case.case_id}: failed policy invariants: {failed_inv}")
        sc = count_sentences(dec_obj.narrative)
        if not (4 <= sc <= 8):
            raise AssertionError(f"{case.case_id}: narrative sentence count {sc} outside [4, 8]")
        unsupp = deterministic_unsupported_claims(
            dec_obj.narrative, case.packet_text, case.packet_structured
        )
        if float(unsupp["unsupported_claims_rate"]) > 0.0:
            raise AssertionError(
                f"{case.case_id}: unsupported narrative claims: {unsupp['unsupported_claims']}"
            )

    raw_dicts = [c.model_dump(mode="json") for c in flat_cases]
    pii_rep = scan_records(raw_dicts)
    if pii_rep["total_violations"] != 0:
        raise AssertionError(
            f"pii_scan found {pii_rep['total_violations']} violation(s): {pii_rep}"
        )

    import tempfile

    cleanup_tmp = out_path is None
    if out_path is None:
        tmp_fh = tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False, encoding="utf-8")
        audit_path = Path(tmp_fh.name)
        tmp_fh.close()
    else:
        audit_path = out_path
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    with audit_path.open("w", encoding="utf-8") as fh:
        for case in flat_cases:
            fh.write(json.dumps(case.model_dump(mode="json"), ensure_ascii=False) + "\n")

    contam_summary: dict[str, Any] = {}
    try:
        for ev in eval_files:
            if not ev.exists():
                raise FileNotFoundError(f"Missing eval split for contamination audit: {ev}")
            rep = audit_contamination(audit_path, ev, jaccard_threshold=jaccard_threshold)
            contam_summary[ev.name] = {
                "passed": bool(rep["passed"]),
                "max_5gram_jaccard": float(rep["max_5gram_jaccard"]),
                "overlap_counts": rep["overlap_counts"],
            }
            if not rep["passed"]:
                raise AssertionError(
                    f"Contamination audit FAILED against {ev}: {rep['overlap_counts']}"
                )
    finally:
        if cleanup_tmp:
            audit_path.unlink(missing_ok=True)

    return {
        "pairs": len(pairs),
        "cases": len(flat_cases),
        "strata": dict(Counter(str(b.metadata.get("twin_stratum") or b.stratum) for b, _ in pairs)),
        "pii_violations": pii_rep["total_violations"],
        "contamination": contam_summary,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python3 -m kyc.data.cctpo_twins",
        description="Generate CCTPO minimal-intervention counterfactual twin EvalCase pairs.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/train_v3/cctpo_twins_cases.jsonl"),
        help="Output twin EvalCase JSONL path.",
    )
    parser.add_argument("--pairs", type=int, default=DEFAULT_PAIRS, help="Total twin pairs to generate.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--eval-files",
        type=Path,
        nargs="*",
        default=list(DEFAULT_EVAL_FILES),
        help="Eval JSONL splits to run contamination audit against.",
    )
    args = parser.parse_args(argv)

    pairs = generate_cctpo_twin_pairs(num_pairs=args.pairs, seed=args.seed)
    summary = validate_and_audit_twins(
        pairs, out_path=args.out, eval_files=tuple(args.eval_files)
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
