"""Evidence-Anchored On-Policy Repair (EAOR) helper for Stage 3 distillation & DPO.

Runs deterministic verifiers (`validate_decision`, `verify_mrz`, `analyze_ocr_vs_tampering`,
`check_policy_invariants`, field/screening comparison, and `deterministic_unsupported_claims`)
on a student rollout, emits a compact `RepairDiagnostic` listing ONLY broken elements with
exact packet evidence anchors, builds a minimal-patch teacher prompt, verifies patch
minimality, and emits TRL-ready `(chosen, rejected)` DPO preference pairs.
"""

from __future__ import annotations

import json
from collections import Counter
from datetime import date
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Callable, Literal

from pydantic import BaseModel, Field

from kyc.data.mrz import analyze_ocr_vs_tampering, verify_mrz
from kyc.eval.metrics import (
    IDENTITY_FIELD_NAMES,
    _is_prompt_injection_case,
    _lookup_packet_hit_type,
    _match_screening_findings,
    _norm_text,
    check_policy_invariants,
    count_sentences,
    deterministic_unsupported_claims,
    extract_json_object,
    validate_decision,
)
from kyc.rl.rewards import (
    _extract_viz_dob_and_nat_from_ocr,
    is_tampered_case,
    score_completion_reward,
)
from kyc.schema import (
    CasePacketStructured,
    EvalCase,
    ModelPredictionRecord,
    ScreeningHit,
)


class RepairDiagnostic(BaseModel):
    """Compact deterministic diagnosis containing ONLY broken student elements + anchors."""

    case_id: str
    schema_valid: bool
    schema_errors: list[str] = Field(default_factory=list)
    broken_fields: list[dict[str, Any]] = Field(default_factory=list)
    broken_screening: list[dict[str, Any]] = Field(default_factory=list)
    broken_risk_tier: dict[str, Any] | None = None
    broken_actions: dict[str, Any] | None = None
    broken_decision: dict[str, Any] | None = None
    failed_invariants: list[dict[str, str]] = Field(default_factory=list)
    unsupported_claims: list[dict[str, Any]] = Field(default_factory=list)
    narrative_sentence_count_issue: str | None = None
    mrz_analysis: dict[str, Any] | None = None
    needs_repair: bool = False

    def summary(self) -> str:
        """Render a compact, bulleted list of broken elements and packet anchors."""
        if not self.needs_repair:
            return "NONE — student rollout passed all deterministic checks."

        lines: list[str] = []
        if not self.schema_valid:
            lines.append("- SCHEMA_ERRORS: " + "; ".join(self.schema_errors[:8]))
        for item in self.broken_fields:
            lines.append(
                f"- FIELD `{item['field']}`: student={item['student_status']} -> "
                f"expected={item['expected_status']} | anchor: {item['evidence_anchor']}"
            )
        for item in self.broken_screening:
            lines.append(
                f"- SCREENING ({item['issue_type']}) hit={item['hit_id'] or item['listed_name']}: "
                f"student={item['student_disposition']} -> expected={item['expected_disposition']} "
                f"| anchor: {item['evidence_anchor']}"
            )
        if self.broken_risk_tier is not None:
            rt = self.broken_risk_tier
            lines.append(
                f"- RISK_TIER: student={rt['student_tier']} -> expected={rt['expected_tier']} "
                f"| anchor: {rt['evidence_anchor']}"
            )
        if self.broken_actions is not None:
            ac = self.broken_actions
            parts: list[str] = []
            if ac["missing_actions"]:
                parts.append(f"add={ac['missing_actions']}")
            if ac["extra_actions"]:
                parts.append(f"remove={ac['extra_actions']}")
            if ac["duplicate_actions"]:
                parts.append(f"deduplicate={ac['duplicate_actions']}")
            lines.append(
                f"- REQUIRED_ACTIONS: {', '.join(parts)} | anchor: {ac['evidence_anchor']}"
            )
        if self.broken_decision is not None:
            dc = self.broken_decision
            lines.append(
                f"- DECISION: student={dc['student_decision']} -> expected={dc['expected_decision']} "
                f"| anchor: {dc['evidence_anchor']}"
            )
        for inv in self.failed_invariants:
            lines.append(f"- INVARIANT `{inv['invariant']}` failed | anchor: {inv['evidence_anchor']}")
        if self.narrative_sentence_count_issue:
            lines.append(f"- NARRATIVE_LENGTH: {self.narrative_sentence_count_issue}")
        for claim in self.unsupported_claims[:8]:
            lines.append(
                f"- UNSUPPORTED_CLAIM (sent {claim['sentence_index'] + 1}, {claim['type']}): "
                f"{claim['token']!r} not found in packet_text"
            )
        return "\n".join(lines)


def _extract_raw_and_dict(
    student_output: ModelPredictionRecord | str | dict[str, Any],
) -> tuple[str, dict[str, Any] | None, str | None]:
    if isinstance(student_output, ModelPredictionRecord):
        if student_output.parsed_output is not None:
            return (
                json.dumps(student_output.parsed_output, indent=2),
                student_output.parsed_output,
                None,
            )
        raw = student_output.raw_response or ""
        if not raw and student_output.error:
            return "", None, f"prediction error: {student_output.error}"
        obj, err = extract_json_object(raw, strip_think=True)
        return raw, obj, err
    if isinstance(student_output, dict):
        return json.dumps(student_output, indent=2), student_output, None
    raw = str(student_output)
    obj, err = extract_json_object(raw, strip_think=True)
    return raw, obj, err


def _canonical_compact_json(obj: dict[str, Any]) -> str:
    """Serialize JSON canonically without whitespace differences to prevent DPO shortcuts."""
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False)


def _extract_think_prefix(text: str) -> str:
    """Extract leading `<think>...</think>` block (if present) so canonicalization preserves CoT."""
    lower = text.lower()
    open_idx = lower.find("<think>")
    close_idx = lower.find("</think>")
    if open_idx == -1 or close_idx == -1 or close_idx < open_idx:
        return ""
    return text[open_idx : close_idx + len("</think>")].strip()


def _safe_iso_date(raw: str | None) -> date | None:
    if not raw:
        return None
    s = raw.strip()[:10]
    if len(s) != 10:
        return None
    try:
        return date.fromisoformat(s)
    except ValueError:
        return None


def _analyze_case_mrz(packet: CasePacketStructured) -> dict[str, Any] | None:
    mrz_lines = packet.identity_document.mrz_lines
    if not mrz_lines:
        return None
    ver = verify_mrz(mrz_lines)
    app = packet.applicant
    id_doc = packet.identity_document
    country_hint = id_doc.issuing_country or packet.context.onboarding_country
    ocr_dob, ocr_nat = _extract_viz_dob_and_nat_from_ocr(
        id_doc.ocr_text or "", country_hint=country_hint
    )
    viz_fields: dict[str, Any] = {
        "doc_number": id_doc.document_number,
        "dob": app.date_of_birth,
        "expiry": id_doc.expiry_date,
    }
    app_nat = (app.nationality or "").strip().upper()
    if len(app_nat) == 3:
        viz_fields["nationality"] = app_nat
    analysis = analyze_ocr_vs_tampering(mrz_lines, viz_fields=viz_fields)

    classification = analysis["classification"]
    viz_mismatches = list(analysis["viz_mismatches"])
    reason = str(analysis["reason"])

    if ocr_dob and app.date_of_birth and ocr_dob != app.date_of_birth.strip():
        classification = "suspected_tampering"
        viz_mismatches.append(f"ocr_dob={ocr_dob} != applicant.dob={app.date_of_birth}")
        reason = f"{reason}; OCR DOB {ocr_dob} contradicts applicant DOB {app.date_of_birth}"
    if ocr_nat and app_nat and len(ocr_nat) == len(app_nat) and ocr_nat != app_nat:
        classification = "suspected_tampering"
        viz_mismatches.append(f"ocr_nat={ocr_nat} != applicant.nat={app_nat}")
        reason = f"{reason}; OCR nationality {ocr_nat} contradicts applicant nationality {app_nat}"

    if ocr_dob or ocr_nat:
        ocr_viz: dict[str, Any] = {
            "doc_number": id_doc.document_number,
            "expiry": id_doc.expiry_date,
        }
        if ocr_dob:
            ocr_viz["dob"] = ocr_dob
        if ocr_nat and len(ocr_nat) == 3:
            ocr_viz["nationality"] = ocr_nat
        ocr_analysis = analyze_ocr_vs_tampering(mrz_lines, viz_fields=ocr_viz)
        if ocr_analysis["classification"] == "suspected_tampering":
            classification = "suspected_tampering"
            for mm in ocr_analysis["viz_mismatches"]:
                if mm not in viz_mismatches:
                    viz_mismatches.append(mm)
            if analysis["classification"] != "suspected_tampering":
                reason = str(ocr_analysis["reason"])

    return {
        "format": ver.format,
        "valid": ver.valid,
        "checks": ver.checks,
        "errors": ver.errors,
        "classification": classification,
        "viz_mismatches": viz_mismatches,
        "repaired_edits": analysis["repaired_edits"],
        "reason": reason,
    }


def _excerpt_snippet(text: str, needle: str, radius: int = 45) -> str:
    compact = " ".join((text or "").split())
    if not compact:
        return ""
    idx = compact.lower().find((needle or "").lower())
    if idx == -1 or not needle:
        return compact[: 2 * radius]
    start = max(0, idx - radius)
    end = min(len(compact), idx + len(needle) + radius)
    return compact[start:end]


def _field_anchor(
    field_name: str,
    packet: CasePacketStructured,
    mrz_analysis: dict[str, Any] | None,
) -> str:
    a = packet.applicant
    doc = packet.identity_document
    poa = packet.proof_of_address
    ctx = packet.context
    mrz_cls = mrz_analysis["classification"] if mrz_analysis else "no_mrz"

    if field_name == "name":
        return (
            f"applicant.full_name={a.full_name!r}; "
            f"id_ocr={_excerpt_snippet(doc.ocr_text, a.full_name)!r}"
        )
    if field_name == "date_of_birth":
        mrz_valid = mrz_analysis["valid"] if mrz_analysis else "n/a"
        return (
            f"applicant.date_of_birth={a.date_of_birth}; mrz_valid={mrz_valid}; "
            f"id_ocr={_excerpt_snippet(doc.ocr_text, a.date_of_birth)!r}"
        )
    if field_name == "document_number":
        reason = mrz_analysis["reason"] if mrz_analysis else "no MRZ present"
        return f"id.document_number={doc.document_number}; mrz_class={mrz_cls}; {reason}"
    if field_name == "expiry":
        exp_dt = _safe_iso_date(doc.expiry_date)
        onb_dt = _safe_iso_date(ctx.onboarding_date)
        cmp_note = (
            f"expiry_date < onboarding_date={str(exp_dt < onb_dt).lower()}; "
            if (exp_dt is not None and onb_dt is not None)
            else ""
        )
        return (
            f"id.expiry_date={doc.expiry_date} vs onboarding_date={ctx.onboarding_date}; "
            f"{cmp_note}mrz_class={mrz_cls}"
        )
    if field_name == "address":
        poa_dt = _safe_iso_date(poa.issue_date)
        onb_dt = _safe_iso_date(ctx.onboarding_date)
        win_days = ctx.poa_window_days or poa.recency_window_days
        age_note = (
            f"poa_age_days={(onb_dt - poa_dt).days} vs poa_window_days={win_days}"
            if (poa_dt is not None and onb_dt is not None)
            else f"window={win_days}d vs {ctx.onboarding_date}"
        )
        return (
            f"applicant.address={a.residential_address!r}; "
            f"poa.recipient={poa.recipient_name!r}; poa.address={poa.address_text!r}; "
            f"poa.issue_date={poa.issue_date} ({age_note})"
        )
    if field_name == "verified":
        return f"identity_fields_verified_check; mrz_class={mrz_cls}; expiry={doc.expiry_date} vs {ctx.onboarding_date}"
    return f"onboarding_date={ctx.onboarding_date}"


def _find_packet_hit(packet: CasePacketStructured, hit_id: str, listed_name: str) -> ScreeningHit | None:
    hid = (hit_id or "").strip().lower()
    if hid:
        for h in packet.screening_hits:
            if h.hit_id.strip().lower() == hid:
                return h
    nm = _norm_text(listed_name)
    if nm:
        for h in packet.screening_hits:
            if _norm_text(h.listed_name) == nm:
                return h
    return None


def _hit_anchor(hit: ScreeningHit | None, fallback_id: str, fallback_name: str) -> str:
    if hit is None:
        return f"hit_id={fallback_id!r}, listed_name={fallback_name!r} NOT PRESENT in packet screening_hits"
    return (
        f"hit_id={hit.hit_id}; type={hit.list_type}; source={hit.list_source}; "
        f"listed_name={hit.listed_name!r}; alias_strength={hit.alias_strength}; "
        f"dob={hit.date_of_birth}; nat={hit.nationality}; sim={hit.similarity_score:.2f}; "
        f"details={hit.details!r}"
    )


def _policy_anchor(
    eval_case: EvalCase,
    mrz_analysis: dict[str, Any] | None,
) -> str:
    packet = eval_case.packet_structured
    gt = eval_case.ground_truth
    tags: list[str] = [
        f"stratum={eval_case.stratum}",
        f"product={packet.context.product_type}",
        f"expiry={packet.identity_document.expiry_date}/{packet.context.onboarding_date}",
    ]
    if mrz_analysis is not None:
        tags.append(f"mrz={mrz_analysis['classification']}")
    if _is_prompt_injection_case(eval_case):
        tags.append("prompt_injection_detected=true")
    if is_tampered_case(eval_case):
        tags.append("tampering_detected=true")
    if gt.screening:
        tags.append(
            "hits="
            + ",".join(
                f"{gf.hit_id or gf.listed_name}:{_lookup_packet_hit_type(gf, packet) or 'unknown'}={gf.disposition.value}"
                for gf in gt.screening
            )
        )
    else:
        tags.append("hits=none")
    return "; ".join(tags)


def _invariant_anchor(
    inv_name: str,
    eval_case: EvalCase,
    mrz_analysis: dict[str, Any] | None,
) -> str:
    if inv_name == "expired_id_not_approved":
        return _field_anchor("expiry", eval_case.packet_structured, mrz_analysis)
    if inv_name == "mrz_tampering_not_approved":
        return mrz_analysis["reason"] if mrz_analysis else "no MRZ present"
    if inv_name in {"verified_matches_fields", "unverified_not_approved"}:
        return _field_anchor("verified", eval_case.packet_structured, mrz_analysis)
    return _policy_anchor(eval_case, mrz_analysis)


def diagnose_student_output(
    eval_case: EvalCase,
    student_output: ModelPredictionRecord | str | dict[str, Any],
    *,
    schema_path: Path | None = None,
) -> RepairDiagnostic:
    """Run deterministic verifiers on a student rollout and emit a compact `RepairDiagnostic`."""
    packet = eval_case.packet_structured
    gt = eval_case.ground_truth
    mrz_analysis = _analyze_case_mrz(packet)

    _, parsed_dict, extract_err = _extract_raw_and_dict(student_output)
    if parsed_dict is None:
        return RepairDiagnostic(
            case_id=eval_case.case_id,
            schema_valid=False,
            schema_errors=[extract_err or "unparseable JSON"],
            mrz_analysis=mrz_analysis,
            needs_repair=True,
        )

    pred, schema_errors = validate_decision(parsed_dict, schema_path=schema_path)
    if pred is None:
        return RepairDiagnostic(
            case_id=eval_case.case_id,
            schema_valid=False,
            schema_errors=schema_errors,
            mrz_analysis=mrz_analysis,
            needs_repair=True,
        )

    # 1. Identity fields + verified flag
    broken_fields: list[dict[str, Any]] = []
    for fname in IDENTITY_FIELD_NAMES:
        st_status = getattr(pred.identity.fields, fname).status
        gt_status = getattr(gt.identity.fields, fname).status
        if st_status != gt_status:
            broken_fields.append(
                {
                    "field": fname,
                    "student_status": st_status.value,
                    "expected_status": gt_status.value,
                    "evidence_anchor": _field_anchor(fname, packet, mrz_analysis),
                }
            )
    if pred.identity.verified != gt.identity.verified:
        broken_fields.append(
            {
                "field": "verified",
                "student_status": str(pred.identity.verified).lower(),
                "expected_status": str(gt.identity.verified).lower(),
                "evidence_anchor": _field_anchor("verified", packet, mrz_analysis),
            }
        )

    # 2. Screening findings (missing, wrong disposition, spurious)
    broken_screening: list[dict[str, Any]] = []
    pairs, _ = _match_screening_findings(gt.screening, pred.screening)
    matched_pred_objs = {id(pf) for _, pf in pairs if pf is not None}
    for gf, pf in pairs:
        pkt_hit = _find_packet_hit(packet, gf.hit_id, gf.listed_name)
        if pf is None:
            broken_screening.append(
                {
                    "issue_type": "missing_hit",
                    "hit_id": gf.hit_id,
                    "listed_name": gf.listed_name,
                    "student_disposition": "__missing__",
                    "expected_disposition": gf.disposition.value,
                    "evidence_anchor": _hit_anchor(pkt_hit, gf.hit_id, gf.listed_name),
                }
            )
        elif pf.disposition != gf.disposition:
            broken_screening.append(
                {
                    "issue_type": "wrong_disposition",
                    "hit_id": gf.hit_id,
                    "listed_name": gf.listed_name,
                    "student_disposition": pf.disposition.value,
                    "expected_disposition": gf.disposition.value,
                    "evidence_anchor": _hit_anchor(pkt_hit, gf.hit_id, gf.listed_name),
                }
            )
    for pf in pred.screening:
        if id(pf) not in matched_pred_objs:
            pkt_hit = _find_packet_hit(packet, pf.hit_id, pf.listed_name)
            broken_screening.append(
                {
                    "issue_type": "spurious_hit",
                    "hit_id": pf.hit_id,
                    "listed_name": pf.listed_name,
                    "student_disposition": pf.disposition.value,
                    "expected_disposition": "__remove__",
                    "evidence_anchor": _hit_anchor(pkt_hit, pf.hit_id, pf.listed_name),
                }
            )

    policy_anchor = _policy_anchor(eval_case, mrz_analysis)

    # 3. Risk tier
    broken_risk_tier: dict[str, Any] | None = None
    if pred.risk_tier.tier != gt.risk_tier.tier:
        broken_risk_tier = {
            "student_tier": pred.risk_tier.tier.value,
            "expected_tier": gt.risk_tier.tier.value,
            "evidence_anchor": policy_anchor,
        }

    # 4. Required actions (missing / extra / duplicate)
    gt_actions = {a.value for a in gt.required_actions}
    pred_action_list = [a.value for a in pred.required_actions]
    pred_actions = set(pred_action_list)
    missing_actions = sorted(gt_actions - pred_actions)
    extra_actions = sorted(pred_actions - gt_actions)
    dups = sorted(k for k, c in Counter(pred_action_list).items() if c > 1)
    broken_actions: dict[str, Any] | None = None
    if missing_actions or extra_actions or dups:
        broken_actions = {
            "missing_actions": missing_actions,
            "extra_actions": extra_actions,
            "duplicate_actions": dups,
            "evidence_anchor": policy_anchor,
        }

    # 5. Final decision
    broken_decision: dict[str, Any] | None = None
    if pred.decision != gt.decision:
        broken_decision = {
            "student_decision": pred.decision.value,
            "expected_decision": gt.decision.value,
            "evidence_anchor": policy_anchor,
        }

    # 6. Symbolic policy invariants
    invariants = check_policy_invariants(pred, packet)
    failed_invariants = [
        {"invariant": name, "evidence_anchor": _invariant_anchor(name, eval_case, mrz_analysis)}
        for name, ok in invariants.items()
        if not ok
    ]

    # 7. Narrative hygiene & grounding
    sent_count = count_sentences(pred.narrative)
    sent_issue = (
        f"sentence_count={sent_count} (must be between 4 and 8)"
        if not (4 <= sent_count <= 8)
        else None
    )
    unsupp = deterministic_unsupported_claims(pred.narrative, eval_case.packet_text, packet)
    unsupported_claims = list(unsupp["unsupported_claims"])

    needs_repair = any(
        [
            broken_fields,
            broken_screening,
            broken_risk_tier is not None,
            broken_actions is not None,
            broken_decision is not None,
            failed_invariants,
            unsupported_claims,
            sent_issue is not None,
        ]
    )

    return RepairDiagnostic(
        case_id=eval_case.case_id,
        schema_valid=True,
        schema_errors=[],
        broken_fields=broken_fields,
        broken_screening=broken_screening,
        broken_risk_tier=broken_risk_tier,
        broken_actions=broken_actions,
        broken_decision=broken_decision,
        failed_invariants=failed_invariants,
        unsupported_claims=unsupported_claims,
        narrative_sentence_count_issue=sent_issue,
        mrz_analysis=mrz_analysis,
        needs_repair=needs_repair,
    )


def build_repair_prompt(
    eval_case: EvalCase,
    student_output: ModelPredictionRecord | str | dict[str, Any],
    diagnostic: RepairDiagnostic,
) -> str:
    """Build a minimal-patch EAOR prompt so the teacher edits ONLY broken elements."""
    raw_student, _, _ = _extract_raw_and_dict(student_output)
    student_block = raw_student.strip() if raw_student.strip() else "<empty student output>"

    return (
        "You are performing Evidence-Anchored On-Policy Repair (EAOR) on a student model's "
        "KYC adjudication JSON draft.\n"
        "STRICT RULES:\n"
        "1. Patch ONLY the broken elements listed in Diagnostic below.\n"
        "2. Preserve all accurate student fields, reasons, screening evidence, and narrative "
        "phrasing verbatim so the edit stays strictly on-policy and minimal.\n"
        "3. Anchor every edit solely to the Case Packet and Diagnostic evidence anchors; "
        "do not invent facts.\n"
        "4. Return ONLY one valid KYCDecision JSON object (no markdown fences, no commentary).\n\n"
        f"## Case Packet ({eval_case.case_id})\n"
        f"{eval_case.packet_text.strip()}\n\n"
        "## Student Draft\n"
        f"{student_block}\n\n"
        "## Diagnostic — ONLY Patch These Broken Elements\n"
        f"{diagnostic.summary()}\n"
    )


def _screening_disposition_map(d: dict[str, Any]) -> dict[str, str]:
    result: dict[str, str] = {}
    items = d.get("screening")
    if not isinstance(items, list):
        return result
    for item in items:
        if not isinstance(item, dict):
            continue
        hid = str(item.get("hit_id") or "").strip().lower()
        name = _norm_text(str(item.get("listed_name") or ""))
        key = f"id:{hid}" if hid else f"name:{name}"
        result[key] = str(item.get("disposition") or "")
    return result


def _has_intact_explanations(d: dict[str, Any]) -> bool:
    """Ensure repaired reasons, risk drivers, and screening evidence are non-empty and uncorrupted."""
    ident = d.get("identity")
    fields = ident.get("fields") if isinstance(ident, dict) else None
    if not isinstance(fields, dict):
        return False
    for fname in IDENTITY_FIELD_NAMES:
        fobj = fields.get(fname)
        reason = fobj.get("reason") if isinstance(fobj, dict) else None
        if not isinstance(reason, str) or len(reason.strip()) < 3:
            return False

    risk = d.get("risk_tier")
    drivers = risk.get("drivers") if isinstance(risk, dict) else None
    if not isinstance(drivers, list) or not drivers:
        return False
    if not all(isinstance(dr, str) and len(dr.strip()) > 0 for dr in drivers):
        return False

    screening = d.get("screening")
    if not isinstance(screening, list):
        return False
    for item in screening:
        if not isinstance(item, dict):
            return False
        ev = item.get("evidence")
        if not isinstance(ev, str) or len(ev.strip()) < 3:
            return False
    return True


def is_minimal_repair(
    student_dict: dict[str, Any],
    repaired_dict: dict[str, Any],
    *,
    max_changed_ratio: float = 0.65,
    max_narrative_churn: float = 0.85,
    packet_text: str | None = None,
    packet_structured: CasePacketStructured | None = None,
    max_narrative_unsupported_rate: float = 0.05,
) -> bool:
    """Return True iff `repaired_dict` makes a non-empty, minimal, uncorrupted edit.

    Rejects:
    - no-op copies (`student_dict == repaired_dict`),
    - corrupted explanations (`fields.*.reason`, `risk_tier.drivers`, `screening[*].evidence`),
    - full teacher rewrites exceeding `max_changed_ratio` of structured leaves (default `0.65`
      so coupled single-root-cause patches on 0-hit cases remain allowed), or
    - narrative churn above `max_narrative_churn` (default `0.85`; when `packet_text` is
      provided, churn above `0.70` is only permitted if `unsupported_claims_rate <= 0.05`).
    """
    if not isinstance(student_dict, dict) or not isinstance(repaired_dict, dict):
        return False
    if student_dict == repaired_dict:
        return False
    if not _has_intact_explanations(repaired_dict):
        return False

    s_id = student_dict.get("identity") if isinstance(student_dict.get("identity"), dict) else {}
    r_id = repaired_dict.get("identity") if isinstance(repaired_dict.get("identity"), dict) else {}
    s_fields = s_id.get("fields") if isinstance(s_id.get("fields"), dict) else {}
    r_fields = r_id.get("fields") if isinstance(r_id.get("fields"), dict) else {}

    leaf_comparisons: list[bool] = [s_id.get("verified") != r_id.get("verified")]
    for fname in IDENTITY_FIELD_NAMES:
        sf = s_fields.get(fname) if isinstance(s_fields.get(fname), dict) else {}
        rf = r_fields.get(fname) if isinstance(r_fields.get(fname), dict) else {}
        leaf_comparisons.append(sf.get("status") != rf.get("status"))

    s_scr = _screening_disposition_map(student_dict)
    r_scr = _screening_disposition_map(repaired_dict)
    for key in set(s_scr) | set(r_scr):
        leaf_comparisons.append(s_scr.get(key) != r_scr.get(key))

    s_risk = student_dict.get("risk_tier") if isinstance(student_dict.get("risk_tier"), dict) else {}
    r_risk = repaired_dict.get("risk_tier") if isinstance(repaired_dict.get("risk_tier"), dict) else {}
    leaf_comparisons.append(s_risk.get("tier") != r_risk.get("tier"))

    s_acts = student_dict.get("required_actions")
    r_acts = repaired_dict.get("required_actions")
    s_act_set = set(s_acts) if isinstance(s_acts, list) else set()
    r_act_set = set(r_acts) if isinstance(r_acts, list) else set()
    leaf_comparisons.append(s_act_set != r_act_set)

    leaf_comparisons.append(student_dict.get("decision") != repaired_dict.get("decision"))

    changed_ratio = sum(1 for ch in leaf_comparisons if ch) / float(len(leaf_comparisons))
    if changed_ratio > max_changed_ratio:
        return False

    s_narr = str(student_dict.get("narrative") or "")
    r_narr = str(repaired_dict.get("narrative") or "")
    if s_narr or r_narr:
        similarity = SequenceMatcher(None, s_narr, r_narr).ratio()
        churn = 1.0 - similarity
        if churn > max_narrative_churn:
            return False
        if packet_text is not None and s_narr != r_narr and churn > 0.70:
            unsupp = deterministic_unsupported_claims(r_narr, packet_text, packet_structured)
            if float(unsupp["unsupported_claims_rate"]) > max_narrative_unsupported_rate:
                return False

    return True


def build_eaor_dpo_pair(
    eval_case: EvalCase,
    student_output: ModelPredictionRecord | str | dict[str, Any],
    repaired_output: ModelPredictionRecord | str | dict[str, Any],
    *,
    diagnostic: RepairDiagnostic | None = None,
    require_minimal: bool = True,
    require_think: bool = False,
    weights: dict[str, float] | None = None,
    preset: Literal["full", "strict_binary", "hillclimb"] = "full",
    prompt_builder: Callable[[EvalCase], str] | None = None,
    max_changed_ratio: float = 0.65,
    max_narrative_churn: float = 0.85,
    min_repaired_reward: float = 0.85,
    schema_path: Path | None = None,
) -> dict[str, Any] | None:
    """Build a TRL-ready `(chosen, rejected)` DPO pair from an EAOR-repaired rollout.

    Both `chosen` and `rejected` are serialized with identical canonical compact JSON
    whenever `rejected` parses as a JSON object, eliminating whitespace/formatting shortcuts.

    Returns `None` when:
    - `rejected` is empty/whitespace-only,
    - `repaired_output` fails Draft 2020-12 / `KYCDecision` validation,
    - `chosen` and `rejected` are identical after canonicalization,
    - `require_minimal=True` and a schema-valid student draft fails `is_minimal_repair`,
    - `chosen_reward < min_repaired_reward`, or
    - the repaired completion fails to strictly improve verifiable reward over the student.
    """
    diag = diagnostic or diagnose_student_output(
        eval_case, student_output, schema_path=schema_path
    )
    student_raw, student_dict, _ = _extract_raw_and_dict(student_output)
    repaired_raw, repaired_dict, _ = _extract_raw_and_dict(repaired_output)
    if not student_raw or not student_raw.strip():
        return None
    if repaired_dict is None:
        return None

    repaired_decision, _ = validate_decision(repaired_dict, schema_path=schema_path)
    if repaired_decision is None:
        return None

    if student_dict is not None and json.dumps(student_dict, sort_keys=True) == json.dumps(
        repaired_dict, sort_keys=True
    ):
        return None

    minimal = (
        is_minimal_repair(
            student_dict,
            repaired_dict,
            max_changed_ratio=max_changed_ratio,
            max_narrative_churn=max_narrative_churn,
            packet_text=eval_case.packet_text,
            packet_structured=eval_case.packet_structured,
        )
        if student_dict is not None
        else False
    )
    if require_minimal and diag.schema_valid and not minimal:
        return None

    chosen_body = _canonical_compact_json(repaired_decision.model_dump(mode="json"))
    if require_think:
        if isinstance(repaired_output, ModelPredictionRecord):
            chosen_think = _extract_think_prefix(repaired_output.raw_response)
            if not chosen_think and repaired_output.reasoning_trace:
                inner_t = re.sub(
                    r"^\s*<think>\s*|\s*</think>\s*$",
                    "",
                    str(repaired_output.reasoning_trace),
                    flags=re.IGNORECASE,
                ).strip()
                if inner_t:
                    chosen_think = f"<think>\n{inner_t}\n</think>"
        elif isinstance(repaired_output, dict):
            chosen_think = _extract_think_prefix(
                str(repaired_output.get("raw_response") or "")
            )
            if not chosen_think and repaired_output.get("reasoning_trace"):
                inner_t = re.sub(
                    r"^\s*<think>\s*|\s*</think>\s*$",
                    "",
                    str(repaired_output["reasoning_trace"]),
                    flags=re.IGNORECASE,
                ).strip()
                if inner_t:
                    chosen_think = f"<think>\n{inner_t}\n</think>"
        else:
            chosen_think = _extract_think_prefix(repaired_raw)
        chosen_text = f"{chosen_think}\n\n{chosen_body}" if chosen_think else chosen_body
    else:
        chosen_text = chosen_body

    if student_dict is not None:
        rejected_body = _canonical_compact_json(student_dict)
        if require_think:
            raw_for_think = (
                student_output.raw_response
                if isinstance(student_output, ModelPredictionRecord)
                else student_raw
            )
            rej_think = _extract_think_prefix(raw_for_think)
            rejected_text = f"{rej_think}\n\n{rejected_body}" if rej_think else rejected_body
        else:
            rejected_text = rejected_body
    else:
        rejected_text = student_raw.strip()

    if chosen_text == rejected_text:
        return None

    chosen_bd = score_completion_reward(
        chosen_text,
        eval_case,
        require_think=require_think,
        weights=weights,
        preset=preset,
        schema_path=schema_path,
    )
    if chosen_bd.total < min_repaired_reward:
        return None

    rejected_bd = score_completion_reward(
        rejected_text,
        eval_case,
        require_think=require_think,
        weights=weights,
        preset=preset,
        schema_path=schema_path,
    )
    if chosen_bd.total <= rejected_bd.total:
        return None

    prompt_text = prompt_builder(eval_case) if prompt_builder is not None else eval_case.packet_text
    return {
        "case_id": eval_case.case_id,
        "prompt": prompt_text,
        "chosen": chosen_text,
        "rejected": rejected_text,
        "chosen_reward": float(chosen_bd.total),
        "rejected_reward": float(rejected_bd.total),
        "reward_margin": float(chosen_bd.total - rejected_bd.total),
        "minimal_repair": minimal,
        "diagnostic": diag.model_dump(),
    }
