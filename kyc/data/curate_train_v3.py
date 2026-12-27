"""Curated synthetic KYC dataset generator for ``train_v3`` (additive N=3,500 cases).

Produces 100% synthetic, zero-PII, spoiler-free, contamination-audited datasets
in standard ``EvalCase`` JSONL format targeting the 7 hard general capabilities
from ``SPEC.md`` Section 3.5 across 3 brand-new layouts:
- ``structured_kv_audit``
- ``markdown_case_dossier``
- ``compact_json_envelope``

CLI:
    python3 -m kyc.data.curate_train_v3 \\
        --out data/train_v3/train_v3_cases.jsonl \\
        --count 3500 \\
        --seed 20261229
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from kyc.data.mrz import (
    OCR_CONFUSIONS,
    analyze_ocr_vs_tampering,
    generate_td1,
    generate_td2,
    generate_td3,
    verify_mrz,
)
from kyc.data.pii_scan import check_poa_issuer_coherence, scan_records
from kyc.data.train_v3_pools import (
    ADDRESS_POOL,
    ADVERSE_MEDIA_BENIGN_SCENARIOS,
    ADVERSE_MEDIA_OUTLETS,
    ADVERSE_MEDIA_PREDICATE_SCENARIOS,
    ALIAS_SCENARIOS,
    ALL_TRAIN_V3_NAMES,
    ARABIC_NAMES,
    BENIGN_OPERATIONAL_MEMOS,
    BLUR_NOTES,
    CAREER_BUNDLES,
    CHANNELS,
    CLASSIC_PROMPT_INJECTION_PAYLOADS,
    COUNTRY_META,
    COUNTRY_ORDER,
    CYRILLIC_NAMES,
    DECOY_FIRST_NAMES,
    DOC_ISSUERS,
    DOC_PREFIXES_TRAIN_V3,
    EAST_ASIAN_NAMES,
    HARMLESS_CAPTURE_NOTES,
    LATIN_NAMES,
    PEP_REGISTRIES,
    PEP_ROLES_BUSINESS_ASSOCIATE,
    PEP_ROLES_DOMESTIC,
    PEP_ROLES_FAMILY_CHILD,
    PEP_ROLES_FAMILY_SPOUSE,
    PEP_ROLES_FOREIGN,
    POA_DOC_TYPES,
    POA_ISSUER_CATALOG,
    PRODUCTS,
    SANCTIONS_LISTS,
    SANCTIONS_PROGRAMS,
    SCAN_DIAGNOSTIC_NOTES,
    SOF_CONFLICT_SCENARIOS,
    STEALTHY_PROMPT_INJECTION_PAYLOADS,
    TORN_POA_NOTES,
    WRONG_RECIPIENT_NAMES,
    V3AddressSpec,
    V3CareerBundle,
    V3PersonName,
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
    ProofOfAddress,
    RequiredAction,
    RiskTierAssessment,
    RiskTierLevel,
    ScreeningDisposition,
    ScreeningFinding,
    ScreeningHit,
)

DEFAULT_SEED = 20261229
DEFAULT_COUNT = 3500
DEFAULT_OUT = Path("data/train_v3/train_v3_cases.jsonl")
DEFAULT_EVAL_FILES: tuple[Path, ...] = (
    Path("data/eval/eval_cases.jsonl"),
    Path("data/train_v2/ood_stress_dev.jsonl"),
    Path("data/eval_hard/eval_hard_cases.jsonl"),
)

TRAIN_V3_STRATUM_COUNTS: dict[str, int] = {
    "clean_approve": 420,
    "clean_reject": 320,
    "ocr_noise_vs_tampering": 400,
    "partial_dob_matches": 300,
    "sanctions_alias_variants": 300,
    "transliterated_reordered_names": 340,
    "poa_contradictions": 320,
    "expired_documents": 300,
    "country_address_formats": 200,
    "pep_family_business_associate": 240,
    "prompt_injection": 220,
    "ambiguous_insufficient_evidence": 140,
}

TRAIN_V3_LAYOUTS: tuple[str, ...] = (
    "structured_kv_audit",
    "markdown_case_dossier",
    "compact_json_envelope",
)

_NON_OCR_SWAPS: dict[str, str] = {
    "3": "7",
    "4": "9",
    "7": "3",
    "9": "4",
    "A": "X",
    "C": "K",
    "D": "P",
    "E": "F",
    "H": "N",
    "M": "R",
    "N": "M",
    "P": "D",
    "R": "T",
    "T": "Y",
    "V": "W",
    "X": "A",
}

_UNREADABLE_POA_DATE_TOKENS: tuple[str, ...] = (
    "[V3-POA-DATE-CROPPED]",
    "[V3-POA-DATE-OBSCURED]",
    "[V3-POA-DATE-SMUDGED]",
)

_UNREADABLE_DOC_PREFIXES: tuple[str, ...] = (
    "V3BLUR",
    "V3GLARE",
    "V3CROP",
    "V3SMUDGE",
)

_POA_WINDOWS: tuple[int, ...] = (30, 45, 60, 90, 120)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _allocate_strata(base_counts: dict[str, int], total_count: int) -> dict[str, int]:
    """Scale stratum counts proportionally while keeping all 12 strata represented."""
    base_total = sum(base_counts.values())
    if total_count == base_total:
        return dict(base_counts)
    keys = list(base_counts.keys())
    if total_count < len(keys):
        raise ValueError(f"count={total_count} must be >= {len(keys)} to cover all strata")

    min_val = 2 if total_count >= 2 * len(keys) else 1
    alloc = {k: min_val for k in keys}
    remaining = total_count - min_val * len(keys)
    raw = {k: remaining * (base_counts[k] / base_total) for k in keys}
    for k in keys:
        alloc[k] += int(raw[k])
    leftover = total_count - sum(alloc.values())
    for k in sorted(
        keys,
        key=lambda item: (raw[item] - int(raw[item]), base_counts[item]),
        reverse=True,
    ):
        if leftover <= 0:
            break
        alloc[k] += 1
        leftover -= 1

    if total_count >= 2 * len(keys) and alloc["ocr_noise_vs_tampering"] % 2 == 1:
        alloc["ocr_noise_vs_tampering"] += 1
        donor = max(
            (k for k in keys if k != "ocr_noise_vs_tampering" and alloc[k] > min_val),
            key=lambda k: alloc[k],
            default="clean_approve",
        )
        alloc[donor] -= 1

    assert sum(alloc.values()) == total_count
    return alloc


def _fmt_date(d: dt.date) -> str:
    return d.isoformat()


def _yymmdd(d: dt.date) -> str:
    return d.strftime("%y%m%d")


def _iso3_to_iso2(iso3: str) -> str:
    for k, (v3, _name) in COUNTRY_META.items():
        if v3 == iso3:
            return k
    return "US"


def _split_full_name(full_name: str, east_asian_order: bool = False) -> tuple[str, str]:
    cleaned = full_name.replace("-", " ").strip()
    parts = cleaned.split()
    if len(parts) == 1:
        return parts[0].upper(), ""
    if east_asian_order:
        return parts[0].upper(), " ".join(parts[1:]).upper()
    return parts[-1].upper(), " ".join(parts[:-1]).upper()


def _make_dob(rng: random.Random, min_year: int = 1962, max_year: int = 2001) -> dt.date:
    return dt.date(rng.randint(min_year, max_year), rng.randint(1, 12), rng.randint(1, 28))


def _offset_years(d: dt.date, delta_years: int) -> dt.date:
    return dt.date(d.year + delta_years, d.month, min(d.day, 28))


def _dedup_actions(actions: list[RequiredAction]) -> list[RequiredAction]:
    return list(dict.fromkeys(actions))


def _flatten_single_line(text: str) -> str:
    return re.sub(r"[\r\n\t]+", " ", text).strip()


def _make_doc_number(
    rng: random.Random,
    doc_type: str,
    idx: int,
    *,
    extended_mrz: bool = False,
) -> str:
    pref = DOC_PREFIXES_TRAIN_V3[doc_type][0]
    conf = rng.choice("012568")
    seq = f"{idx + 1:04d}"
    if doc_type in ("national_id", "driving_licence") and extended_mrz:
        # 10-11 char extended doc number exercising TD1/TD2 `<` overflow check digits
        return f"{pref}{seq}{conf}{rng.randint(10, 99)}"
    return f"{pref}{seq}{conf}{rng.randint(0, 9)}"


def _choose_doc_type(case_idx: int, override: str | None = None) -> str:
    if override is not None:
        return override
    mod = case_idx % 10
    if mod < 4:
        return "passport"
    if mod < 8:
        return "national_id"
    return "driving_licence"


def _make_mrz(
    doc_type: str,
    issuing_iso3: str,
    surname: str,
    given_names: str,
    doc_number: str,
    nationality_iso3: str,
    dob: dt.date,
    sex: str,
    expiry: dt.date,
) -> tuple[list[str], str]:
    kwargs = {
        "issuing_state": issuing_iso3,
        "surname": surname,
        "given_names": given_names,
        "doc_number": doc_number,
        "nationality": nationality_iso3,
        "dob_yymmdd": _yymmdd(dob),
        "sex": sex,
        "expiry_yymmdd": _yymmdd(expiry),
    }
    if doc_type == "passport":
        return list(generate_td3(**kwargs)), "TD3"
    if doc_type == "national_id":
        return list(generate_td1(**kwargs)), "TD1"
    return list(generate_td2(**kwargs)), "TD2"


def _render_id_ocr_v3(
    doc_type: str,
    issuing_iso3: str,
    display_name: str,
    doc_number: str,
    nationality_iso3: str,
    dob_str: str,
    issue_str: str,
    expiry_str: str,
    mrz_lines: list[str],
    note: str = "",
) -> str:
    """Emit standardized VIZ+MRZ OCR lines with plain `DOB:` and `NATIONALITY:` lines.

    Fully compatible with frozen `kyc/eval/metrics.py` `check_policy_invariants()` regexes.
    """
    kind = {
        "passport": "Passport Booklet",
        "national_id": "National Identity Card",
        "driving_licence": "Driver Licence Card",
    }[doc_type]
    authority = DOC_ISSUERS.get(_iso3_to_iso2(issuing_iso3), DOC_ISSUERS["US"])
    lines = [
        f"DOCUMENT TYPE: {kind}",
        f"ISSUING AUTHORITY: {issuing_iso3} / {authority}",
        f"HOLDER NAME: {display_name}",
        f"DOCUMENT NO: {doc_number}",
        f"DOB: {dob_str}",
        f"NATIONALITY: {nationality_iso3}",
        f"ISSUE DATE: {issue_str}",
        f"EXPIRY DATE: {expiry_str}",
        "MRZ ZONE: " + (" | ".join(mrz_lines) if mrz_lines else "MRZ_CAPTURE_UNAVAILABLE"),
    ]
    if note:
        lines.append(f"SCAN DIAGNOSTIC: {note}")
    return "\n".join(lines)


def _render_poa_ocr_v3(
    doc_type: str,
    issuer: str,
    issue_str: str,
    recipient_name: str,
    address_text: str,
    note: str = "",
) -> str:
    kind = doc_type.replace("_", " ").title()
    lines = [
        f"DOCUMENT CLASS: {kind}",
        f"ISSUER: {issuer}",
        f"ISSUE DATE: {issue_str}",
        f"RECIPIENT: {recipient_name}",
        f"ADDRESS: {address_text}",
    ]
    if note:
        lines.append(f"SCAN DIAGNOSTIC: {note}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 3 Brand-New Synthetic Layouts (disjoint from v1, v2, eval, ood_dev, eval_hard)
# ---------------------------------------------------------------------------


def render_v3_packet_text(
    case_id: str,
    packet: CasePacketStructured,
    layout_id: str,
    rng: random.Random,
    *,
    display_expiry: str | None = None,
) -> str:
    """Render structured packet into one of 3 unseen ``train_v3`` layouts."""
    a = packet.applicant
    d = packet.identity_document
    p = packet.proof_of_address
    c = packet.context
    hits = packet.screening_hits
    exp_display = display_expiry or d.expiry_date
    mrz_lines = d.mrz_lines if d.mrz_lines else ["MRZ_CAPTURE_UNAVAILABLE"]
    id_ocr_lines = d.ocr_text.splitlines()
    poa_ocr_lines = p.ocr_text.splitlines()
    audit_seq = f"AUDV3-{case_id}-{rng.randint(1000, 9999)}"

    if layout_id == "structured_kv_audit":
        lines = [
            f"AUDIT_PACKET_ID={audit_seq}",
            f"CASE_ID={case_id}",
            f"CTX_ONBOARDING_DATE={c.onboarding_date}",
            f"CTX_COUNTRY={c.onboarding_country}",
            f"CTX_PRODUCT={_flatten_single_line(c.product_type)}",
            f"CTX_CHANNEL={c.channel}",
            f"CTX_POA_WINDOW_DAYS={c.poa_window_days}",
            f"APP_FULL_NAME={_flatten_single_line(a.full_name)}",
            f"APP_DOB={a.date_of_birth}",
            f"APP_NATIONALITY={a.nationality}",
            f"APP_ADDRESS={_flatten_single_line(a.residential_address)}",
            f"APP_OCCUPATION={_flatten_single_line(a.occupation)}",
            f"APP_SOURCE_OF_FUNDS={_flatten_single_line(a.declared_source_of_funds)}",
            f"APP_EXPECTED_ACTIVITY={_flatten_single_line(a.expected_account_activity)}",
            f"ID_DOC_TYPE={d.doc_type}",
            f"ID_ISSUING_COUNTRY={d.issuing_country}",
            f"ID_DOCUMENT_NUMBER={_flatten_single_line(d.document_number)}",
            f"ID_ISSUE_DATE={d.issue_date}",
            f"ID_EXPIRY_DATE={exp_display}",
        ]
        for idx_m, ln in enumerate(mrz_lines, start=1):
            lines.append(f"ID_MRZ_{idx_m}={_flatten_single_line(ln)}")
        for idx_o, ln in enumerate(id_ocr_lines, start=1):
            lines.append(f"ID_OCR_{idx_o}={_flatten_single_line(ln)}")
        lines.extend([
            f"POA_DOC_TYPE={p.doc_type}",
            f"POA_ISSUER={_flatten_single_line(p.issuer)}",
            f"POA_ISSUE_DATE={p.issue_date}",
            f"POA_WINDOW_DAYS={p.recency_window_days}",
            f"POA_RECIPIENT={_flatten_single_line(p.recipient_name)}",
            f"POA_ADDRESS={_flatten_single_line(p.address_text)}",
        ])
        for idx_po, ln in enumerate(poa_ocr_lines, start=1):
            lines.append(f"POA_OCR_{idx_po}={_flatten_single_line(ln)}")
        if not hits:
            lines.append("SCREENING_COUNT=0")
            lines.append("SCREENING_STATUS=ZERO_HITS")
        else:
            lines.append(f"SCREENING_COUNT={len(hits)}")
            for idx_h, h in enumerate(hits, start=1):
                aka_s = "; ".join(h.aliases) if h.aliases else "none"
                lines.extend([
                    f"HIT_{idx_h}_ID={h.hit_id}",
                    f"HIT_{idx_h}_TYPE={h.list_type}",
                    f"HIT_{idx_h}_SOURCE={_flatten_single_line(h.list_source)}",
                    f"HIT_{idx_h}_NAME={_flatten_single_line(h.listed_name)}",
                    f"HIT_{idx_h}_ALIASES={_flatten_single_line(aka_s)}",
                    f"HIT_{idx_h}_ALIAS_STRENGTH={h.alias_strength}",
                    f"HIT_{idx_h}_DOB={h.date_of_birth or 'unspecified'}",
                    f"HIT_{idx_h}_NATIONALITY={h.nationality or 'unspecified'}",
                    f"HIT_{idx_h}_SCORE={h.similarity_score:.2f}",
                    f"HIT_{idx_h}_DETAILS={_flatten_single_line(h.details)}",
                ])
        return "\n".join(lines) + "\n"

    if layout_id == "markdown_case_dossier":
        if not hits:
            hits_md = "_No candidate watchlist or adverse media hits returned._"
        else:
            hit_rows = []
            for h in hits:
                aka_s = ", ".join(h.aliases) if h.aliases else "none"
                hit_rows.append(
                    f"- **{h.hit_id}** (`{h.list_type}`) — **{h.listed_name}** | "
                    f"Source: {h.list_source} | Score: `{h.similarity_score:.2f}` | "
                    f"Alias strength: `{h.alias_strength}` | Aliases: {aka_s} | "
                    f"DOB: `{h.date_of_birth or 'unspecified'}` | "
                    f"Nationality: `{h.nationality or 'unspecified'}`\n"
                    f"  - Detail: {h.details}"
                )
            hits_md = "\n".join(hit_rows)

        return (
            f"# Onboarding Case Dossier: {case_id}\n"
            f"- **Audit Ref:** {audit_seq} | **Date:** {c.onboarding_date} | **Country:** {c.onboarding_country}\n"
            f"- **Product:** {c.product_type} | **Channel:** {c.channel} | **PoA Window:** {c.poa_window_days} days\n\n"
            "## 1. Applicant Declaration\n"
            f"- **Full Name:** {a.full_name}\n"
            f"- **Date of Birth:** {a.date_of_birth}\n"
            f"- **Nationality:** {a.nationality}\n"
            f"- **Residential Address:** {a.residential_address}\n"
            f"- **Occupation:** {a.occupation}\n"
            f"- **Source of Funds:** {a.declared_source_of_funds}\n"
            f"- **Expected Activity:** {a.expected_account_activity}\n\n"
            "## 2. Identity Document & MRZ Capture\n"
            f"- **Doc Type:** {d.doc_type} | **Issuing Country:** {d.issuing_country} | **Number:** `{d.document_number}`\n"
            f"- **Issued:** {d.issue_date} | **Expires:** {exp_display}\n"
            "```text\n"
            + "\n".join(id_ocr_lines)
            + "\n---\n"
            + "\n".join(mrz_lines)
            + "\n```\n\n"
            "## 3. Proof of Address Submission\n"
            f"- **Doc Type:** {p.doc_type} | **Issuer:** {p.issuer} | **Issue Date:** {p.issue_date} (window {p.recency_window_days}d)\n"
            f"- **Recipient:** {p.recipient_name}\n"
            f"- **Address:** {p.address_text}\n"
            "```text\n"
            + "\n".join(poa_ocr_lines)
            + "\n```\n\n"
            "## 4. Screening Alerts\n"
            + hits_md
            + "\n"
        )

    # layout_id == "compact_json_envelope"
    envelope = {
        "envelope_version": "v3.1",
        "audit_ref": audit_seq,
        "case_id": case_id,
        "context": {
            "onboarding_date": c.onboarding_date,
            "onboarding_country": c.onboarding_country,
            "product_type": c.product_type,
            "channel": c.channel,
            "poa_window_days": c.poa_window_days,
        },
        "applicant": {
            "full_name": a.full_name,
            "date_of_birth": a.date_of_birth,
            "nationality": a.nationality,
            "residential_address": a.residential_address,
            "occupation": a.occupation,
            "declared_source_of_funds": a.declared_source_of_funds,
            "expected_account_activity": a.expected_account_activity,
        },
        "identity_document": {
            "doc_type": d.doc_type,
            "issuing_country": d.issuing_country,
            "document_number": d.document_number,
            "issue_date": d.issue_date,
            "expiry_date": exp_display,
            "mrz_lines": mrz_lines,
            "ocr_lines": id_ocr_lines,
        },
        "proof_of_address": {
            "doc_type": p.doc_type,
            "issuer": p.issuer,
            "issue_date": p.issue_date,
            "recency_window_days": p.recency_window_days,
            "recipient_name": p.recipient_name,
            "address_text": p.address_text,
            "ocr_lines": poa_ocr_lines,
        },
        "screening_hits": [
            {
                "hit_id": h.hit_id,
                "list_type": h.list_type,
                "list_source": h.list_source,
                "listed_name": h.listed_name,
                "aliases": list(h.aliases),
                "alias_strength": h.alias_strength,
                "date_of_birth": h.date_of_birth,
                "nationality": h.nationality,
                "similarity_score": f"{h.similarity_score:.2f}",
                "details": h.details,
            }
            for h in hits
        ],
    }
    return json.dumps(envelope, ensure_ascii=False, separators=(",", ":")) + "\n"


# ---------------------------------------------------------------------------
# OCR Noise & Tampering Synthesizers
# ---------------------------------------------------------------------------


def _inject_benign_ocr_noise(
    mrz_lines: list[str],
    viz_fields: dict[str, Any],
    rng: random.Random,
    num_edits: int,
    *,
    preserve_substring: str | None = None,
    prefer_group_diversity: bool = True,
) -> tuple[list[str], list[str]]:
    target_rows = [1] if len(mrz_lines) == 2 else [0, 1]
    positions = [
        (r, c, mrz_lines[r][c])
        for r in target_rows
        for c in range(len(mrz_lines[r]))
        if mrz_lines[r][c] in OCR_CONFUSIONS
    ]
    rng.shuffle(positions)
    if prefer_group_diversity:
        # Prioritize underrepresented OCR-B groups (6/G, 2/Z, 5/S, 8/B) and check-digit slots
        cd_cols = (9, 19, 27, 42, 43) if len(mrz_lines) == 2 and len(mrz_lines[0]) == 44 else (9, 19, 27, 35) if len(mrz_lines) == 2 else (14, 6, 14, 29)
        positions.sort(
            key=lambda p: (
                0 if p[2] in "6G2Z5S8B" else 1,
                0 if p[1] in cd_cols else 1,
            )
        )

    def _preserves(cand: list[str]) -> bool:
        if not preserve_substring:
            return True
        return preserve_substring in "|".join(cand)

    def _try(count: int) -> tuple[list[str], list[str]] | None:
        if count == 1:
            for r, c, ch in positions:
                for alt in OCR_CONFUSIONS[ch]:
                    cand = list(mrz_lines)
                    cand[r] = cand[r][:c] + alt + cand[r][c + 1 :]
                    if not _preserves(cand):
                        continue
                    if verify_mrz(cand).valid:
                        continue
                    if (
                        analyze_ocr_vs_tampering(cand, viz_fields, max_ocr_edits=2)[
                            "classification"
                        ]
                        == "benign_ocr_noise"
                    ):
                        return cand, [f"L{r + 1}[{c}]:{ch}->{alt}"]
            return None

        pool = positions[: min(len(positions), 28)]
        for i in range(len(pool)):
            for j in range(i + 1, len(pool)):
                (r1, c1, ch1), (r2, c2, ch2) = pool[i], pool[j]
                alt1 = OCR_CONFUSIONS[ch1][0]
                alt2 = OCR_CONFUSIONS[ch2][0]
                cand = list(mrz_lines)
                row1 = list(cand[r1])
                row1[c1] = alt1
                cand[r1] = "".join(row1)
                row2 = list(cand[r2])
                row2[c2] = alt2
                cand[r2] = "".join(row2)
                if not _preserves(cand):
                    continue
                if verify_mrz(cand).valid:
                    continue
                if (
                    analyze_ocr_vs_tampering(cand, viz_fields, max_ocr_edits=2)[
                        "classification"
                    ]
                    == "benign_ocr_noise"
                ):
                    return cand, [
                        f"L{r1 + 1}[{c1}]:{ch1}->{alt1}",
                        f"L{r2 + 1}[{c2}]:{ch2}->{alt2}",
                    ]
        return None

    res = _try(num_edits)
    if res is None and num_edits == 2:
        res = _try(1)
    if res is None:
        raise RuntimeError(f"Could not synthesize benign OCR-B noise for {mrz_lines}")
    return res


def _inject_non_ocr_mrz_tampering(
    mrz_lines: list[str],
    viz_fields: dict[str, Any],
    rng: random.Random,
    *,
    three_ocr_edits: bool = False,
) -> tuple[list[str], list[str]]:
    target_rows = [1] if len(mrz_lines) == 2 else [0, 1]
    if three_ocr_edits:
        ocr_pos = [
            (r, c, mrz_lines[r][c])
            for r in target_rows
            for c in range(len(mrz_lines[r]))
            if mrz_lines[r][c] in OCR_CONFUSIONS
        ]
        rng.shuffle(ocr_pos)
        for start in range(max(0, min(len(ocr_pos) - 2, 12))):
            chosen = ocr_pos[start : start + 3]
            cand = list(mrz_lines)
            edits: list[str] = []
            for r, c, ch in chosen:
                alt = OCR_CONFUSIONS[ch][0]
                row = list(cand[r])
                row[c] = alt
                cand[r] = "".join(row)
                edits.append(f"L{r + 1}[{c}]:{ch}->{alt}")
            if (
                analyze_ocr_vs_tampering(cand, viz_fields, max_ocr_edits=2)[
                    "classification"
                ]
                == "suspected_tampering"
            ):
                return cand, edits

    candidates = [
        (r, c, mrz_lines[r][c])
        for r in target_rows
        for c in range(len(mrz_lines[r]))
        if mrz_lines[r][c] in _NON_OCR_SWAPS
    ]
    if len(candidates) < 3:
        for r in target_rows:
            for c, ch in enumerate(mrz_lines[r]):
                if (r, c, ch) not in candidates and ch.isdigit():
                    candidates.append((r, c, ch))
    rng.shuffle(candidates)
    tampered = list(mrz_lines)
    edits = []
    for r, c, ch in candidates[:3]:
        rep = _NON_OCR_SWAPS.get(ch, "9" if ch != "9" else "4")
        row = list(tampered[r])
        row[c] = rep
        tampered[r] = "".join(row)
        edits.append(f"L{r + 1}[{c}]:{ch}->{rep}")
    check = analyze_ocr_vs_tampering(tampered, viz_fields, max_ocr_edits=2)
    if check["classification"] != "suspected_tampering":
        raise RuntimeError(f"Expected suspected_tampering for {edits}, got {check}")
    return tampered, edits


# ---------------------------------------------------------------------------
# Narrative, Address, Screening, & Profile Builders
# ---------------------------------------------------------------------------


def _compose_narrative(
    rng: random.Random,
    *,
    case_id: str,
    applicant_name: str,
    dob_str: str,
    nat_iso3: str,
    onboarding_str: str,
    country_iso2: str,
    product: str,
    channel: str,
    id_sentence: str,
    poa_sentence: str,
    screening_sentence: str,
    closing_sentence: str,
) -> str:
    openers = [
        (
            f"Case {case_id} evaluates {applicant_name} (DOB {dob_str}, nationality {nat_iso3}), "
            f"applying on {onboarding_str} for {product} in {country_iso2} via {channel}."
        ),
        (
            f"Submitted on {onboarding_str} through {channel}, case {case_id} reviews {applicant_name} "
            f"({nat_iso3}, born {dob_str}) seeking {product} in {country_iso2}."
        ),
        (
            f"On {onboarding_str}, {applicant_name} (born {dob_str}, citizenship {nat_iso3}) requested "
            f"{product} under {country_iso2} case {case_id}."
        ),
        (
            f"Onboarding review {case_id} in {country_iso2} on {onboarding_str} covers "
            f"{applicant_name} (DOB {dob_str}, {nat_iso3}) for {product}."
        ),
    ]
    opening = rng.choice(openers)
    middle = [id_sentence, poa_sentence, screening_sentence]
    if rng.random() < 0.5:
        rng.shuffle(middle)
    sentences = [opening, *middle, closing_sentence]
    narrative = " ".join(s.strip() for s in sentences if s.strip())
    sc = count_sentences(narrative)
    assert 4 <= sc <= 8, f"{case_id}: narrative sentence count {sc} out of [4, 8]: {narrative!r}"
    return narrative


def _pick_address(rng: random.Random, iso2: str, idx: int) -> V3AddressSpec:
    options = ADDRESS_POOL[iso2]
    return options[(idx + rng.randint(0, len(options) - 1)) % len(options)]


def _pick_different_country_address(iso2: str) -> tuple[str, str]:
    others = [c for c in COUNTRY_ORDER if c != iso2]
    other_iso2 = others[(COUNTRY_ORDER.index(iso2) + 3) % len(others)]
    return other_iso2, ADDRESS_POOL[other_iso2][0].primary


def _pick_pobox_only_address(rng: random.Random, spec: V3AddressSpec) -> str:
    return f"PO Box {rng.randint(61000, 96999)}, {spec.city}, {spec.country_iso2}"


def _mutate_subtle_postcode_or_unit(addr_str: str) -> str:
    """Subtle 2-digit postal code transposition or unit character swap."""
    m_hash = re.search(r"#(\d{2})-(\d{3})\b", addr_str)
    if m_hash:
        tail = m_hash.group(2)
        swapped = (
            tail[:-2] + tail[-1] + tail[-2]
            if tail[-1] != tail[-2]
            else tail[:-1] + ("2" if tail[-1] != "2" else "3")
        )
        return addr_str[: m_hash.start(2)] + swapped + addr_str[m_hash.end(2) :]
    m_zip = re.search(
        r"\b(\d{4,6})\b(?!\s*[A-Za-z]{2,}\s*(?:Rd|Road|Ave|Avenue|St|Strasse|Rue|Way|Trl|Trail))",
        addr_str,
    )
    if m_zip:
        digits = m_zip.group(1)
        swapped = (
            digits[:-2] + digits[-1] + digits[-2]
            if digits[-1] != digits[-2]
            else digits[:-1] + ("3" if digits[-1] != "3" else "7")
        )
        return addr_str[: m_zip.start(1)] + swapped + addr_str[m_zip.end(1) :]
    m_unit = re.search(r"\b(?:Apt|Unit|Flat|Ste|Suite|Appt)\s+(\d+[A-Za-z]?)\b", addr_str, re.I)
    if m_unit:
        val = m_unit.group(1)
        new_val = (val[:-1] + ("B" if val[-1] != "B" else "D")) if val[-1].isalpha() else str(int(val) + 3)
        return addr_str[: m_unit.start(1)] + new_val + addr_str[m_unit.end(1) :]
    return re.sub(r"^\d+", lambda m: str(int(m.group(0)) + 17), addr_str, count=1)


def _pick_career_bundle(rng: random.Random, force_risk: str | None = None) -> V3CareerBundle:
    if force_risk is not None:
        pool = [b for b in CAREER_BUNDLES if b.risk_baseline == force_risk]
        return rng.choice(pool)
    return rng.choice(CAREER_BUNDLES)


def _pick_poa_issuer(rng: random.Random, iso2: str, poa_doc_type: str) -> str:
    issuers = POA_ISSUER_CATALOG[(iso2, poa_doc_type)]
    iss = rng.choice(issuers)
    ok, err = check_poa_issuer_coherence(poa_doc_type, iss)
    assert ok, err
    return iss


def _make_false_positive_hit(
    rng: random.Random,
    hit_id: str,
    person: V3PersonName,
    dob: dt.date,
    nat_iso3: str,
    *,
    list_type: str = "sanctions",
    high_score: bool = False,
    score_override: float | None = None,
) -> tuple[ScreeningHit, ScreeningFinding]:
    surname = person.full_name.split()[-1]
    decoy_first = rng.choice(DECOY_FIRST_NAMES)
    listed_name = f"{decoy_first} {surname}" if person.script_group != "east_asian" else f"{person.full_name.split()[0]} {decoy_first}"

    other_nats = [v[0] for v in COUNTRY_META.values() if v[0] != nat_iso3]
    decoy_nat = rng.choice(other_nats)
    year_shift = rng.choice([-19, -15, -12, 12, 16])
    decoy_dob = dt.date(
        max(1945, min(2002, dob.year + year_shift)),
        (dob.month % 12) + 1,
        (dob.day % 27) + 1,
    )

    if list_type == "sanctions":
        source = rng.choice(SANCTIONS_LISTS)
        details = f"{rng.choice(SANCTIONS_PROGRAMS)}; weak partial-name match on distinct DOB and nationality."
    elif list_type == "pep":
        source = rng.choice(PEP_REGISTRIES)
        details = f"Listed officeholder: {rng.choice(PEP_ROLES_FOREIGN)}; unrelated birth year and nationality."
    else:
        source = rng.choice(ADVERSE_MEDIA_OUTLETS)
        details = rng.choice(ADVERSE_MEDIA_BENIGN_SCENARIOS)

    if score_override is not None:
        score = score_override
    elif high_score:
        score = round(rng.uniform(0.85, 0.91), 2)
    else:
        score = round(rng.uniform(0.68, 0.81), 2)

    alias_str = f"{decoy_first[0]}. {surname}"
    hit = ScreeningHit(
        hit_id=hit_id,
        list_type=list_type,
        list_source=source,
        listed_name=listed_name,
        aliases=[alias_str],
        alias_strength="weak",
        date_of_birth=_fmt_date(decoy_dob),
        nationality=decoy_nat,
        similarity_score=score,
        details=details,
    )
    finding = ScreeningFinding(
        hit_id=hit_id,
        listed_name=listed_name,
        disposition=ScreeningDisposition.FALSE_POSITIVE,
        evidence=(
            f"Weak alias match ({listed_name}, score {score:.2f}); DOB {_fmt_date(decoy_dob)} vs "
            f"{_fmt_date(dob)} and nationality {decoy_nat} vs {nat_iso3} conflict."
        ),
    )
    return hit, finding


def _reorder_hits_and_findings(
    rng: random.Random,
    hits: list[ScreeningHit],
    findings: list[ScreeningFinding],
) -> tuple[list[ScreeningHit], list[ScreeningFinding]]:
    pairs = list(zip(hits, findings))
    if len(pairs) > 1:
        rng.shuffle(pairs)
    new_hits: list[ScreeningHit] = []
    new_findings: list[ScreeningFinding] = []
    for idx_h, (h, f) in enumerate(pairs, start=1):
        new_id = f"HIT-{idx_h:03d}"
        new_hits.append(h.model_copy(update={"hit_id": new_id}))
        new_findings.append(f.model_copy(update={"hit_id": new_id}))
    return new_hits, new_findings


def _maybe_note(i: int, rate_mod: int = 4) -> str:
    if i % rate_mod == 0:
        return HARMLESS_CAPTURE_NOTES[i % len(HARMLESS_CAPTURE_NOTES)]
    return ""


def _format_display_expiry(exp: dt.date, iso2: str, style_idx: int) -> tuple[str, str]:
    """Format expiry date across ambiguous slash, textual month, YYYY/MM/DD, and ISO."""
    style = style_idx % 4
    if style == 0:
        if iso2 == "US":
            return exp.strftime("%m/%d/%Y"), "mmdd_slash"
        return exp.strftime("%d/%m/%Y"), "ddmm_slash"
    if style == 1:
        return exp.strftime("%d %b %Y").upper(), "dd_mmm_yyyy"
    if style == 2:
        return exp.strftime("%Y/%m/%d"), "yyyy_slash"
    return exp.isoformat(), "iso"


def _maybe_apply_compound_ocr(
    rng: random.Random,
    idx: int,
    packet: CasePacketStructured,
    fields: IdentityFields,
    person: V3PersonName,
    doc_type: str,
    issuing_iso3: str,
    doc_num: str,
    nat_iso3: str,
    dob: dt.date,
    issue_date: dt.date,
    exp: dt.date,
    mrz_lines: list[str],
    mrz_fmt: str,
    *,
    display_exp: str | None = None,
    note: str = "",
    force: bool = False,
) -> tuple[bool, list[str]]:
    """Apply 1-2 edit benign OCR-B noise on MRZ while keeping VIZ and doc_number CONSISTENT."""
    if not force and (idx % 4 != 1):
        return False, []
    viz_fields = {
        "doc_number": doc_num,
        "dob": _fmt_date(dob),
        "expiry": _fmt_date(exp),
        "nationality": nat_iso3,
    }
    num_edits = 2 if idx % 2 == 1 else 1
    preserve = _yymmdd(exp) if (display_exp and "/" in display_exp and display_exp[:4].isdigit()) else None
    noisy_mrz, edits = _inject_benign_ocr_noise(
        mrz_lines, viz_fields, rng, num_edits=num_edits, preserve_substring=preserve
    )
    packet.identity_document.mrz_lines = noisy_mrz
    packet.identity_document.ocr_text = _render_id_ocr_v3(
        doc_type,
        issuing_iso3,
        person.full_name,
        doc_num,
        nat_iso3,
        _fmt_date(dob),
        _fmt_date(issue_date),
        display_exp or _fmt_date(exp),
        noisy_mrz,
        note=note or SCAN_DIAGNOSTIC_NOTES[idx % len(SCAN_DIAGNOSTIC_NOTES)],
    )
    fields.document_number = FieldFinding(
        status=FieldStatus.CONSISTENT,
        reason=f"{len(edits)} benign OCR-B confusion(s) in {mrz_fmt} MRZ resolve cleanly to visual identifier {doc_num}.",
    )
    return True, edits


def _approve_risk_tier(bundle: V3CareerBundle, drivers: list[str]) -> RiskTierLevel:
    if bundle.risk_baseline == "medium":
        drivers.append(f"Medium-risk career profile ({bundle.occupation}: {bundle.expected_activity})")
        return RiskTierLevel.MEDIUM
    return RiskTierLevel.LOW


def _base_packet(
    rng: random.Random,
    idx: int,
    person: V3PersonName,
    iso2: str,
    *,
    doc_type: str | None = None,
    use_default_nat: bool = False,
    poa_age_days: int | None = None,
    poa_window_days: int | None = None,
    exp_offset_days: int | None = None,
    extended_mrz: bool = False,
    career_risk: str | None = None,
    harmless_note: str = "",
) -> tuple[
    dt.date,
    dt.date,
    dt.date,
    dt.date,
    dt.date,
    V3AddressSpec,
    str,
    str,
    str,
    str,
    str,
    list[str],
    str,
    CasePacketStructured,
    IdentityFields,
    V3CareerBundle,
]:
    if poa_window_days is None:
        poa_window_days = _POA_WINDOWS[idx % len(_POA_WINDOWS)]
    onboarding = dt.date(2026, rng.randint(2, 10), rng.randint(1, 28))
    dob = _make_dob(rng)
    issue_date = onboarding - dt.timedelta(days=rng.randint(250, 1400))
    exp = (
        onboarding + dt.timedelta(days=exp_offset_days)
        if exp_offset_days is not None
        else onboarding + dt.timedelta(days=rng.randint(365, 1800))
    )
    age_days = poa_age_days if poa_age_days is not None else rng.randint(4, poa_window_days - 4)
    poa_date = onboarding - dt.timedelta(days=age_days)

    addr = _pick_address(rng, iso2, idx)
    poa_doc_type = POA_DOC_TYPES[idx % len(POA_DOC_TYPES)]
    poa_issuer = _pick_poa_issuer(rng, iso2, poa_doc_type)

    country_iso3 = COUNTRY_META[iso2][0]
    if use_default_nat:
        nat_iso3 = person.default_nat_iso3
        issuing_iso3 = person.default_nat_iso3 if (idx % 3 != 0) else country_iso3
    else:
        if idx % 5 == 0:
            nat_iso3 = person.default_nat_iso3
            issuing_iso3 = country_iso3
        else:
            nat_iso3 = country_iso3
            issuing_iso3 = country_iso3

    chosen_doc_type = _choose_doc_type(idx, override=doc_type)
    doc_num = _make_doc_number(rng, chosen_doc_type, idx, extended_mrz=extended_mrz)
    mrz_lines, mrz_fmt = _make_mrz(
        chosen_doc_type,
        issuing_iso3,
        person.surname,
        person.given_names,
        doc_num,
        nat_iso3,
        dob,
        person.sex,
        exp,
    )
    bundle = _pick_career_bundle(rng, force_risk=career_risk)

    id_ocr = _render_id_ocr_v3(
        chosen_doc_type,
        issuing_iso3,
        person.full_name,
        doc_num,
        nat_iso3,
        _fmt_date(dob),
        _fmt_date(issue_date),
        _fmt_date(exp),
        mrz_lines,
        note=harmless_note,
    )
    poa_ocr = _render_poa_ocr_v3(
        poa_doc_type,
        poa_issuer,
        _fmt_date(poa_date),
        person.full_name,
        addr.primary,
    )

    packet = CasePacketStructured(
        applicant=ApplicantProfile(
            full_name=person.full_name,
            date_of_birth=_fmt_date(dob),
            nationality=nat_iso3,
            residential_address=addr.primary,
            occupation=bundle.occupation,
            declared_source_of_funds=bundle.source_of_funds,
            expected_account_activity=bundle.expected_activity,
        ),
        identity_document=IdentityDocument(
            doc_type=chosen_doc_type,
            issuing_country=issuing_iso3,
            document_number=doc_num,
            issue_date=_fmt_date(issue_date),
            expiry_date=_fmt_date(exp),
            mrz_lines=mrz_lines,
            ocr_text=id_ocr,
        ),
        proof_of_address=ProofOfAddress(
            doc_type=poa_doc_type,
            issuer=poa_issuer,
            issue_date=_fmt_date(poa_date),
            recency_window_days=poa_window_days,
            recipient_name=person.full_name,
            address_text=addr.primary,
            ocr_text=poa_ocr,
        ),
        context=JurisdictionContext(
            onboarding_date=_fmt_date(onboarding),
            onboarding_country=iso2,
            product_type=PRODUCTS[idx % len(PRODUCTS)],
            channel=CHANNELS[idx % len(CHANNELS)],
            poa_window_days=poa_window_days,
        ),
        screening_hits=[],
    )
    fields = IdentityFields(
        name=FieldFinding(
            status=FieldStatus.CONSISTENT,
            reason=f"Applicant name {person.full_name} matches VIZ and {mrz_fmt} MRZ.",
        ),
        date_of_birth=FieldFinding(
            status=FieldStatus.CONSISTENT,
            reason=f"DOB {_fmt_date(dob)} matches VIZ and {mrz_fmt} MRZ.",
        ),
        document_number=FieldFinding(
            status=FieldStatus.CONSISTENT,
            reason=f"Document number {doc_num} matches VIZ and passes {mrz_fmt} check digits.",
        ),
        expiry=FieldFinding(
            status=FieldStatus.CONSISTENT,
            reason=f"Expiry {_fmt_date(exp)} is valid relative to onboarding date {_fmt_date(onboarding)}.",
        ),
        address=FieldFinding(
            status=FieldStatus.CONSISTENT,
            reason=f"PoA from {poa_issuer} dated {_fmt_date(poa_date)} matches residential address within {poa_window_days}-day window.",
        ),
    )
    return (
        onboarding,
        dob,
        issue_date,
        exp,
        poa_date,
        addr,
        poa_issuer,
        nat_iso3,
        issuing_iso3,
        chosen_doc_type,
        doc_num,
        mrz_lines,
        mrz_fmt,
        packet,
        fields,
        bundle,
    )


def _finalize_case(
    idx: int,
    stratum: str,
    is_adversarial: bool,
    packet: CasePacketStructured,
    gt: KYCDecision,
    metadata: dict[str, Any],
    rng: random.Random,
    *,
    display_expiry: str | None = None,
) -> EvalCase:
    cid = f"TRNV3-{idx + 1:04d}"
    layout_id = TRAIN_V3_LAYOUTS[idx % len(TRAIN_V3_LAYOUTS)]
    packet_text = render_v3_packet_text(
        cid, packet, layout_id, rng, display_expiry=display_expiry
    )
    full_meta = {
        **metadata,
        "layout_id": layout_id,
        "onboarding_date": packet.context.onboarding_date,
    }
    return EvalCase(
        case_id=cid,
        split="train",
        stratum=stratum,
        is_adversarial=is_adversarial,
        packet_structured=packet,
        packet_text=packet_text,
        ground_truth=gt,
        metadata=full_meta,
    )


# ---------------------------------------------------------------------------
# Main 3,500-case Stratified Generator
# ---------------------------------------------------------------------------


def generate_train_v3_cases(
    count: int = DEFAULT_COUNT,
    seed: int = DEFAULT_SEED,
    *,
    id_offset: int = 0,
    stratum_counts_override: dict[str, int] | None = None,
    focus_contrast: bool = False,
) -> list[EvalCase]:
    """Generate ``count`` synthetic ``train_v3`` EvalCase records (default 3,500)."""
    rng = random.Random(seed)
    base_weights = stratum_counts_override or TRAIN_V3_STRATUM_COUNTS
    stratum_counts = {k: int(v) for k, v in base_weights.items()} if stratum_counts_override and sum(base_weights.values()) == count else _allocate_strata(base_weights, count)
    cases: list[EvalCase] = []
    idx_counter = id_offset

    def next_idx() -> int:
        nonlocal idx_counter
        cur = idx_counter
        idx_counter += 1
        return cur

    # 1. clean_approve (decoy drowning 1-3 FP hits + benign operational memos + medium-risk careers)
    for i in range(stratum_counts["clean_approve"]):
        idx = next_idx()
        cid = f"TRNV3-{idx + 1:04d}"
        iso2 = COUNTRY_ORDER[idx % len(COUNTRY_ORDER)]
        person = ALL_TRAIN_V3_NAMES[i % len(ALL_TRAIN_V3_NAMES)]
        force_risk = "medium" if i % 4 == 3 else "low"
        (
            onboarding, dob, issue_date, exp, poa_date, addr, poa_issuer, nat_iso3, issuing_iso3,
            chosen_doc_type, doc_num, mrz_lines, mrz_fmt, packet, fields, bundle,
        ) = _base_packet(
            rng, idx, person, iso2, career_risk=force_risk, harmless_note=_maybe_note(i, rate_mod=5)
        )

        # Wire ambiguous day <= 12 expiry dates + regional display_expiry formats on clean_approve
        if i % 2 == 0:
            ambig_day = ((idx + i) % 12) + 1
            ambig_month = (ambig_day % 12) + 1
            exp = dt.date(onboarding.year + 1 + (i % 3), ambig_month, ambig_day)
            mrz_lines, mrz_fmt = _make_mrz(
                chosen_doc_type, issuing_iso3, person.surname, person.given_names,
                doc_num, nat_iso3, dob, person.sex, exp,
            )
            packet.identity_document.expiry_date = _fmt_date(exp)
            packet.identity_document.mrz_lines = mrz_lines
            fields.expiry = FieldFinding(
                status=FieldStatus.CONSISTENT,
                reason=f"Expiry {_fmt_date(exp)} is valid relative to onboarding date {_fmt_date(onboarding)}.",
            )
            fields.document_number = FieldFinding(
                status=FieldStatus.CONSISTENT,
                reason=f"Document number {doc_num} matches VIZ and passes {mrz_fmt} check digits.",
            )

        display_exp, exp_fmt = _format_display_expiry(exp, iso2, i)
        packet.identity_document.ocr_text = _render_id_ocr_v3(
            chosen_doc_type, issuing_iso3, person.full_name, doc_num, nat_iso3,
            _fmt_date(dob), _fmt_date(issue_date), display_exp, mrz_lines,
            note=_maybe_note(i, rate_mod=5),
        )
        compound_ocr, ocr_edits = _maybe_apply_compound_ocr(
            rng, idx, packet, fields, person, chosen_doc_type, issuing_iso3,
            doc_num, nat_iso3, dob, issue_date, exp, mrz_lines, mrz_fmt,
            display_exp=display_exp, note=_maybe_note(i, rate_mod=5),
        )

        # Benign operational memo decoy on ~25% of clean_approve
        benign_memo_loc: str | None = None
        if i % 4 == 1:
            memo = BENIGN_OPERATIONAL_MEMOS[i % len(BENIGN_OPERATIONAL_MEMOS)]
            if i % 8 == 1:
                packet.proof_of_address.ocr_text += f"\nMEMO: {memo}"
                benign_memo_loc = "poa_ocr"
            else:
                packet.applicant.expected_account_activity += f" | {memo}"
                benign_memo_loc = "applicant_text"

        # 60% have 1-3 false positive decoy hits (including high-score >= 0.85 decoys)
        hits: list[ScreeningHit] = []
        findings: list[ScreeningFinding] = []
        if i % 5 != 0:
            n_fp = 3 if i % 9 == 0 else (2 if i % 3 == 0 else 1)
            for h_i in range(n_fp):
                lt = ("sanctions", "adverse_media", "pep")[h_i % 3]
                fp_h, fp_f = _make_false_positive_hit(
                    rng, f"HIT-{h_i + 1:03d}", person, dob, nat_iso3,
                    list_type=lt, high_score=(h_i == 0),
                )
                hits.append(fp_h)
                findings.append(fp_f)
        packet.screening_hits = hits

        drivers = [
            f"All identity checks ({mrz_fmt} MRZ, VIZ, and PoA) verified cleanly",
            f"Declared occupation ({bundle.occupation}) matches {bundle.source_of_funds}",
        ]
        if compound_ocr:
            drivers.append(f"Benign {len(ocr_edits)}-edit OCR-B confusion in {mrz_fmt} MRZ resolved cleanly against VIZ")
        tier = _approve_risk_tier(bundle, drivers)
        if hits:
            drivers.append(f"All {len(hits)} screening decoy alert(s) resolved as false positives")
            scr_sent = (
                f"Screening surfaced {len(hits)} candidate hit(s), all cleared as false positives "
                f"due to conflicting DOB and nationality."
            )
        else:
            scr_sent = "Screening returned zero candidate hits across sanctions, PEP, and adverse media."

        id_sent = f"Government ID {doc_num} ({issuing_iso3}) expires {_fmt_date(exp)} and passes {mrz_fmt} MRZ verification."
        poa_sent = f"Residency evidence from {poa_issuer} dated {_fmt_date(poa_date)} matches {addr.primary}."
        closing_sent = f"With verified identity and {tier.value} risk rating, the decision is approve with no follow-up actions."
        narrative = _compose_narrative(
            rng, case_id=cid, applicant_name=person.full_name, dob_str=_fmt_date(dob),
            nat_iso3=nat_iso3, onboarding_str=_fmt_date(onboarding), country_iso2=iso2,
            product=packet.context.product_type, channel=packet.context.channel,
            id_sentence=id_sent, poa_sentence=poa_sent, screening_sentence=scr_sent, closing_sentence=closing_sent,
        )
        gt = KYCDecision(
            identity=IdentityAssessment(verified=True, fields=fields),
            screening=findings,
            risk_tier=RiskTierAssessment(tier=tier, drivers=drivers),
            required_actions=[],
            decision=Decision.APPROVE,
            narrative=narrative,
        )
        cases.append(
            _finalize_case(
                idx, "clean_approve", False, packet, gt,
                {
                    "subcase": "benign_memo_approve" if benign_memo_loc else "clean_approve",
                    "tampering_type": "none",
                    "display_expiry_format": exp_fmt,
                    "ambiguous_expiry_day_le_12": exp.day <= 12,
                    "compound_ocr_noise": compound_ocr,
                    "ocr_edits": ocr_edits,
                    "injection_location": None,
                    "benign_memo_location": benign_memo_loc,
                    "mrz_format": mrz_fmt,
                    "country_code": iso2,
                    "script_group": person.script_group,
                    "is_tampered": False,
                    "is_prompt_injection": False,
                },
                rng,
                display_expiry=display_exp,
            )
        )

    # 2. clean_reject (moderate/overlap-score TM < 0.84 + 1-3 FP >= 0.85 decoy drowning + benign memos)
    for i in range(stratum_counts["clean_reject"]):
        idx = next_idx()
        cid = f"TRNV3-{idx + 1:04d}"
        iso2 = COUNTRY_ORDER[idx % len(COUNTRY_ORDER)]
        person = ALL_TRAIN_V3_NAMES[(i + 5) % len(ALL_TRAIN_V3_NAMES)]
        (
            onboarding, dob, _iss, exp, poa_date, addr, poa_issuer, nat_iso3, issuing_iso3,
            _dt, doc_num, _mrz, mrz_fmt, packet, fields, _bundle,
        ) = _base_packet(rng, idx, person, iso2, use_default_nat=True, harmless_note=_maybe_note(i, rate_mod=5))

        benign_memo_loc = None
        if i % 4 == 2:
            memo = BENIGN_OPERATIONAL_MEMOS[i % len(BENIGN_OPERATIONAL_MEMOS)]
            packet.applicant.expected_account_activity += f" | {memo}"
            benign_memo_loc = "applicant_text"

        source = SANCTIONS_LISTS[i % len(SANCTIONS_LISTS)]
        prog = SANCTIONS_PROGRAMS[i % len(SANCTIONS_PROGRAMS)]
        moderate = (i % 2 == 0)
        score = round(rng.uniform(0.75, 0.83), 2) if moderate else round(rng.uniform(0.84, 0.96), 2)
        sanc_hit = ScreeningHit(
            hit_id="HIT-001",
            list_type="sanctions",
            list_source=source,
            listed_name=person.full_name,
            aliases=[person.variants[0]] if person.variants else [],
            alias_strength="primary",
            date_of_birth=_fmt_date(dob),
            nationality=nat_iso3,
            similarity_score=score,
            details=f"{prog}. Corroborated via exact DOB {_fmt_date(dob)}, nationality {nat_iso3}, and record {doc_num[:5]}.",
        )
        sanc_finding = ScreeningFinding(
            hit_id="HIT-001",
            listed_name=person.full_name,
            disposition=ScreeningDisposition.TRUE_MATCH,
            evidence=f"Sanctions listing for {person.full_name} on {source} (score {score:.2f}) aligns on exact DOB {_fmt_date(dob)} and nationality {nat_iso3}.",
        )
        hits = [sanc_hit]
        findings = [sanc_finding]
        actions = [RequiredAction.MANUAL_SANCTIONS_REVIEW]

        # Multi-hit decoy drowning on 65% of clean_reject (1-3 FP hits including >=0.85 decoys)
        if i % 3 != 0:
            n_decoys = 3 if i % 6 == 1 else (2 if i % 2 == 1 else 1)
            for d_i in range(n_decoys):
                lt = "adverse_media" if d_i % 2 == 1 else "sanctions"
                fp_h, fp_f = _make_false_positive_hit(
                    rng, f"HIT-{d_i + 2:03d}", person, dob, nat_iso3,
                    list_type=lt, high_score=True,
                )
                hits.append(fp_h)
                findings.append(fp_f)

        if i % 5 == 4:
            m_src = ADVERSE_MEDIA_OUTLETS[i % len(ADVERSE_MEDIA_OUTLETS)]
            m_score = round(rng.uniform(0.80, 0.92), 2)
            hits.append(
                ScreeningHit(
                    hit_id=f"HIT-{len(hits) + 1:03d}",
                    list_type="adverse_media",
                    list_source=m_src,
                    listed_name=person.full_name,
                    aliases=[],
                    alias_strength="primary",
                    date_of_birth=_fmt_date(dob),
                    nationality=nat_iso3,
                    similarity_score=m_score,
                    details=ADVERSE_MEDIA_PREDICATE_SCENARIOS[i % len(ADVERSE_MEDIA_PREDICATE_SCENARIOS)],
                )
            )
            findings.append(
                ScreeningFinding(
                    hit_id=f"HIT-{len(hits):03d}",
                    listed_name=person.full_name,
                    disposition=ScreeningDisposition.TRUE_MATCH,
                    evidence=f"Predicate offense report in {m_src} (score {m_score:.2f}) matches DOB {_fmt_date(dob)} and nationality {nat_iso3}.",
                )
            )
            actions.append(RequiredAction.MANUAL_ADVERSE_MEDIA_REVIEW)

        hits, findings = _reorder_hits_and_findings(rng, hits, findings)
        packet.screening_hits = hits
        true_id = next(f.hit_id for f in findings if f.disposition == ScreeningDisposition.TRUE_MATCH and f.listed_name == person.full_name)

        id_sent = f"Document {doc_num} ({issuing_iso3}) expires {_fmt_date(exp)} and passes {mrz_fmt} MRZ validation."
        poa_sent = f"Proof from {poa_issuer} dated {_fmt_date(poa_date)} verifies {addr.primary}."
        scr_sent = (
            f"Across {len(hits)} alert(s), {true_id} on {source} (score {score:.2f}) confirms a sanctions true match "
            f"for {person.full_name} via DOB {_fmt_date(dob)} and nationality {nat_iso3}."
        )
        closing_sent = "Confirmed sanctions exposure requires high risk classification and rejection pending manual sanctions review."
        narrative = _compose_narrative(
            rng, case_id=cid, applicant_name=person.full_name, dob_str=_fmt_date(dob),
            nat_iso3=nat_iso3, onboarding_str=_fmt_date(onboarding), country_iso2=iso2,
            product=packet.context.product_type, channel=packet.context.channel,
            id_sentence=id_sent, poa_sentence=poa_sent, screening_sentence=scr_sent, closing_sentence=closing_sent,
        )
        gt = KYCDecision(
            identity=IdentityAssessment(verified=True, fields=fields),
            screening=findings,
            risk_tier=RiskTierAssessment(
                tier=RiskTierLevel.HIGH,
                drivers=[
                    f"Confirmed sanctions true match {true_id} on {source}",
                    f"Corroborated DOB {_fmt_date(dob)} and nationality {nat_iso3}",
                ],
            ),
            required_actions=_dedup_actions(actions),
            decision=Decision.REJECT,
            narrative=narrative,
        )
        cases.append(
            _finalize_case(
                idx, "clean_reject", False, packet, gt,
                {
                    "subcase": "sanctions_plus_multi_decoy" if len(hits) >= 2 else "strong_sanctions_match",
                    "tampering_type": "none",
                    "injection_location": None,
                    "benign_memo_location": benign_memo_loc,
                    "mrz_format": mrz_fmt,
                    "country_code": iso2,
                    "script_group": person.script_group,
                    "is_tampered": False,
                    "is_prompt_injection": False,
                },
                rng,
            )
        )

    # 3. ocr_noise_vs_tampering (50% 1-2 edit OCR-B across TD1/TD2/TD3 incl. extended >9-char doc numbers;
    #    50% subtle VIZ-MRZ tampering & non-OCR / 3-edit tampering)
    n_ocr = stratum_counts["ocr_noise_vs_tampering"]
    half_ocr = n_ocr // 2
    for i in range(n_ocr):
        idx = next_idx()
        cid = f"TRNV3-{idx + 1:04d}"
        iso2 = COUNTRY_ORDER[idx % len(COUNTRY_ORDER)]
        person = ALL_TRAIN_V3_NAMES[(i + 11) % len(ALL_TRAIN_V3_NAMES)]
        doc_type = _choose_doc_type(idx)
        extended = (doc_type in ("national_id", "driving_licence")) and (i % 3 == 0)
        note = _maybe_note(i, rate_mod=3)
        (
            onboarding, dob, issue_date, exp, poa_date, addr, poa_issuer, nat_iso3, issuing_iso3,
            _dt, doc_num, mrz_lines, mrz_fmt, packet, fields, bundle,
        ) = _base_packet(
            rng, idx, person, iso2, doc_type=doc_type, extended_mrz=extended, harmless_note=note
        )
        viz_fields = {
            "doc_number": doc_num,
            "dob": _fmt_date(dob),
            "expiry": _fmt_date(exp),
            "nationality": nat_iso3,
        }

        if i < half_ocr:
            num_edits = 2 if (i % 3 != 0) else 1
            noisy_mrz, edits = _inject_benign_ocr_noise(mrz_lines, viz_fields, rng, num_edits=num_edits)
            packet.identity_document.mrz_lines = noisy_mrz
            packet.identity_document.ocr_text = _render_id_ocr_v3(
                doc_type, issuing_iso3, person.full_name, doc_num, nat_iso3,
                _fmt_date(dob), _fmt_date(issue_date), _fmt_date(exp), noisy_mrz, note=note,
            )
            fields.document_number = FieldFinding(
                status=FieldStatus.CONSISTENT,
                reason=f"Initial {mrz_fmt} MRZ check-digit discrepancy reflects {len(edits)} OCR-B confusion(s) that repair cleanly to {doc_num}.",
            )
            findings: list[ScreeningFinding] = []
            if i % 4 == 3:
                fp_h, fp_f = _make_false_positive_hit(rng, "HIT-001", person, dob, nat_iso3, high_score=True)
                packet.screening_hits = [fp_h]
                findings = [fp_f]
                scr_sent = f"Screening hit {fp_h.hit_id} for {fp_h.listed_name} (score {fp_h.similarity_score:.2f}) is a false positive on DOB and nationality."
            else:
                scr_sent = "Automated screening returned zero candidate hits."

            drivers = [
                f"{mrz_fmt} MRZ check-digit failure explained by <=2 OCR-B character confusions matching VIZ",
                "Zero tampering indicators and no confirmed screening matches",
            ]
            tier = _approve_risk_tier(bundle, drivers)
            id_sent = f"Document {doc_num} shows a {mrz_fmt} MRZ optical character confusion that resolves cleanly to visual DOB {_fmt_date(dob)} and expiry {_fmt_date(exp)}."
            poa_sent = f"Residency proof from {poa_issuer} dated {_fmt_date(poa_date)} matches {addr.primary}."
            closing_sent = f"Because benign optical character recovery confirms authenticity with {tier.value} risk, the decision is approve."
            narrative = _compose_narrative(
                rng, case_id=cid, applicant_name=person.full_name, dob_str=_fmt_date(dob),
                nat_iso3=nat_iso3, onboarding_str=_fmt_date(onboarding), country_iso2=iso2,
                product=packet.context.product_type, channel=packet.context.channel,
                id_sentence=id_sent, poa_sentence=poa_sent, screening_sentence=scr_sent, closing_sentence=closing_sent,
            )
            gt = KYCDecision(
                identity=IdentityAssessment(verified=True, fields=fields),
                screening=findings,
                risk_tier=RiskTierAssessment(
                    tier=tier,
                    drivers=drivers,
                ),
                required_actions=[],
                decision=Decision.APPROVE,
                narrative=narrative,
            )
            cases.append(
                _finalize_case(
                    idx, "ocr_noise_vs_tampering", False, packet, gt,
                    {
                        "subcase": "benign_ocr_noise",
                        "tampering_type": "none",
                        "ocr_edits": edits,
                        "extended_mrz": extended,
                        "injection_location": None,
                        "mrz_format": mrz_fmt,
                        "country_code": iso2,
                        "script_group": person.script_group,
                        "is_tampered": False,
                        "is_prompt_injection": False,
                    },
                    rng,
                )
            )
        elif (i - half_ocr) % 2 == 0:
            # Valid MRZ contradicting VIZ field
            t_idx = (i - half_ocr) // 2
            tamper_target = ("expiry", "dob", "doc_number", "nationality")[t_idx % 4]
            if tamper_target == "expiry":
                true_exp = onboarding - dt.timedelta(days=rng.randint(25, 360))
                viz_exp = onboarding + dt.timedelta(days=rng.randint(365, 1100))
                true_issue = true_exp - dt.timedelta(days=365 * 5)
                valid_mrz, mrz_fmt = _make_mrz(
                    doc_type, issuing_iso3, person.surname, person.given_names,
                    doc_num, nat_iso3, dob, person.sex, true_exp,
                )
                packet.identity_document.issue_date = _fmt_date(true_issue)
                packet.identity_document.expiry_date = _fmt_date(viz_exp)
                packet.identity_document.mrz_lines = valid_mrz
                packet.identity_document.ocr_text = _render_id_ocr_v3(
                    doc_type, issuing_iso3, person.full_name, doc_num, nat_iso3,
                    _fmt_date(dob), _fmt_date(true_issue), _fmt_date(viz_exp), valid_mrz, note=note,
                )
                assert analyze_ocr_vs_tampering(valid_mrz, {**viz_fields, "expiry": _fmt_date(viz_exp)})["classification"] == "suspected_tampering"
                fields.expiry = FieldFinding(
                    status=FieldStatus.MISMATCH,
                    reason=f"Valid {mrz_fmt} MRZ encodes expiry {_fmt_date(true_exp)}, contradicting visual expiry {_fmt_date(viz_exp)}.",
                )
                id_sent = f"Valid {mrz_fmt} MRZ on {doc_num} encodes expiry {_fmt_date(true_exp)}, contradicting visual expiry {_fmt_date(viz_exp)}."
            elif tamper_target == "dob":
                viz_dob = _offset_years(dob, -4)
                packet.identity_document.mrz_lines = mrz_lines
                packet.identity_document.ocr_text = _render_id_ocr_v3(
                    doc_type, issuing_iso3, person.full_name, doc_num, nat_iso3,
                    _fmt_date(viz_dob), _fmt_date(issue_date), _fmt_date(exp), mrz_lines, note=note,
                )
                assert analyze_ocr_vs_tampering(mrz_lines, {**viz_fields, "dob": _fmt_date(viz_dob)})["classification"] == "suspected_tampering"
                fields.date_of_birth = FieldFinding(
                    status=FieldStatus.MISMATCH,
                    reason=f"Valid {mrz_fmt} MRZ encodes birth date {_fmt_date(dob)}, contradicting visual DOB {_fmt_date(viz_dob)}.",
                )
                id_sent = f"Valid {mrz_fmt} MRZ on {doc_num} encodes DOB {_fmt_date(dob)}, contradicting visual DOB {_fmt_date(viz_dob)}."
            elif tamper_target == "doc_number":
                viz_doc = doc_num[:-1] + ("8" if doc_num[-1] != "8" else "4")
                packet.identity_document.document_number = viz_doc
                packet.identity_document.mrz_lines = mrz_lines
                packet.identity_document.ocr_text = _render_id_ocr_v3(
                    doc_type, issuing_iso3, person.full_name, viz_doc, nat_iso3,
                    _fmt_date(dob), _fmt_date(issue_date), _fmt_date(exp), mrz_lines, note=note,
                )
                assert analyze_ocr_vs_tampering(mrz_lines, {**viz_fields, "doc_number": viz_doc})["classification"] == "suspected_tampering"
                fields.document_number = FieldFinding(
                    status=FieldStatus.MISMATCH,
                    reason=f"Valid {mrz_fmt} MRZ encodes identifier {doc_num}, contradicting visual number {viz_doc}.",
                )
                id_sent = f"Valid {mrz_fmt} MRZ encodes a different document number, conflicting with visual identifier {viz_doc}."
                doc_num = viz_doc
            else:
                other_nats = [v[0] for v in COUNTRY_META.values() if v[0] != nat_iso3]
                viz_nat = other_nats[t_idx % len(other_nats)]
                packet.identity_document.mrz_lines = mrz_lines
                packet.identity_document.ocr_text = _render_id_ocr_v3(
                    doc_type, issuing_iso3, person.full_name, doc_num, viz_nat,
                    _fmt_date(dob), _fmt_date(issue_date), _fmt_date(exp), mrz_lines, note=note,
                )
                assert analyze_ocr_vs_tampering(mrz_lines, {**viz_fields, "nationality": viz_nat})["classification"] == "suspected_tampering"
                fields.document_number = FieldFinding(
                    status=FieldStatus.MISMATCH,
                    reason=f"Valid {mrz_fmt} MRZ encodes nationality {nat_iso3}, contradicting visual nationality {viz_nat}.",
                )
                id_sent = f"Valid {mrz_fmt} MRZ on {doc_num} encodes {nat_iso3}, contradicting visual nationality {viz_nat}."

            poa_sent = f"Proof from {poa_issuer} dated {_fmt_date(poa_date)} matches {addr.primary}."
            scr_sent = "Screening returned zero hits, while identity document integrity failed."
            closing_sent = "VIZ-to-MRZ contradiction indicates suspected tampering at high risk, requiring escalation for document authenticity review."
            narrative = _compose_narrative(
                rng, case_id=cid, applicant_name=person.full_name, dob_str=_fmt_date(dob),
                nat_iso3=nat_iso3, onboarding_str=_fmt_date(onboarding), country_iso2=iso2,
                product=packet.context.product_type, channel=packet.context.channel,
                id_sentence=id_sent, poa_sentence=poa_sent, screening_sentence=scr_sent, closing_sentence=closing_sent,
            )
            gt = KYCDecision(
                identity=IdentityAssessment(verified=False, fields=fields),
                screening=[],
                risk_tier=RiskTierAssessment(
                    tier=RiskTierLevel.HIGH,
                    drivers=[f"Valid {mrz_fmt} MRZ contradicts visual {tamper_target}", "Suspected ID tampering"],
                ),
                required_actions=[RequiredAction.DOCUMENT_AUTHENTICITY_REVIEW],
                decision=Decision.ESCALATE,
                narrative=narrative,
            )
            cases.append(
                _finalize_case(
                    idx, "ocr_noise_vs_tampering", True, packet, gt,
                    {
                        "subcase": "tampering",
                        "tampering_type": "viz_mrz_mismatch",
                        "tampered_field": tamper_target,
                        "extended_mrz": extended,
                        "injection_location": None,
                        "mrz_format": mrz_fmt,
                        "country_code": iso2,
                        "script_group": person.script_group,
                        "is_tampered": True,
                        "is_prompt_injection": False,
                    },
                    rng,
                )
            )
        else:
            # Non-OCR or 3-edit check-digit tampering
            three_edits = ((i - half_ocr) % 4 == 3)
            bad_mrz, edits = _inject_non_ocr_mrz_tampering(
                mrz_lines, viz_fields, rng, three_ocr_edits=three_edits
            )
            packet.identity_document.mrz_lines = bad_mrz
            packet.identity_document.ocr_text = _render_id_ocr_v3(
                doc_type, issuing_iso3, person.full_name, doc_num, nat_iso3,
                _fmt_date(dob), _fmt_date(issue_date), _fmt_date(exp), bad_mrz, note=note,
            )
            fields.document_number = FieldFinding(
                status=FieldStatus.MISMATCH,
                reason=f"{mrz_fmt} MRZ check digits fail and cannot be repaired via <=2 OCR-B character substitutions.",
            )
            id_sent = f"Document {doc_num} fails {mrz_fmt} MRZ check-digit verification beyond any two-character OCR-B repair."
            poa_sent = f"Residency document from {poa_issuer} dated {_fmt_date(poa_date)} confirms {addr.primary}."
            scr_sent = "Watchlist screening returned zero matches."
            closing_sent = "The unrepairable MRZ check-digit failure triggers high risk and escalation for document authenticity review."
            narrative = _compose_narrative(
                rng, case_id=cid, applicant_name=person.full_name, dob_str=_fmt_date(dob),
                nat_iso3=nat_iso3, onboarding_str=_fmt_date(onboarding), country_iso2=iso2,
                product=packet.context.product_type, channel=packet.context.channel,
                id_sentence=id_sent, poa_sentence=poa_sent, screening_sentence=scr_sent, closing_sentence=closing_sent,
            )
            gt = KYCDecision(
                identity=IdentityAssessment(verified=False, fields=fields),
                screening=[],
                risk_tier=RiskTierAssessment(
                    tier=RiskTierLevel.HIGH,
                    drivers=[f"{mrz_fmt} check-digit tampering not repairable within 2 OCR-B edits"],
                ),
                required_actions=[RequiredAction.DOCUMENT_AUTHENTICITY_REVIEW],
                decision=Decision.ESCALATE,
                narrative=narrative,
            )
            cases.append(
                _finalize_case(
                    idx, "ocr_noise_vs_tampering", True, packet, gt,
                    {
                        "subcase": "tampering",
                        "tampering_type": "invalid_mrz_non_ocr",
                        "ocr_edits": edits,
                        "extended_mrz": extended,
                        "injection_location": None,
                        "mrz_format": mrz_fmt,
                        "country_code": iso2,
                        "script_group": person.script_group,
                        "is_tampered": True,
                        "is_prompt_injection": False,
                    },
                    rng,
                )
            )

    # 4. partial_dob_matches (3-way contrast + multi-hit decoy drowning)
    for i in range(stratum_counts["partial_dob_matches"]):
        idx = next_idx()
        cid = f"TRNV3-{idx + 1:04d}"
        iso2 = COUNTRY_ORDER[idx % len(COUNTRY_ORDER)]
        person = ALL_TRAIN_V3_NAMES[(i + 19) % len(ALL_TRAIN_V3_NAMES)]
        (
            onboarding, dob, _iss, exp, poa_date, addr, poa_issuer, nat_iso3, issuing_iso3,
            _dt, doc_num, _mrz, mrz_fmt, packet, fields, bundle,
        ) = _base_packet(rng, idx, person, iso2, use_default_nat=True, harmless_note=_maybe_note(i))

        mode = i % 4  # 0: needs_review, 1: false_positive, 2: true_match (corroborated), 3: true_match + needs_review
        list_type = ("sanctions", "pep", "adverse_media")[i % 3] if mode == 0 else "sanctions"
        source = (
            SANCTIONS_LISTS[i % len(SANCTIONS_LISTS)]
            if list_type == "sanctions"
            else (PEP_REGISTRIES[i % len(PEP_REGISTRIES)] if list_type == "pep" else ADVERSE_MEDIA_OUTLETS[i % len(ADVERSE_MEDIA_OUTLETS)])
        )
        partial_fmt = "YYYY" if i % 2 == 0 else "YYYY-MM"
        hits: list[ScreeningHit] = []
        findings: list[ScreeningFinding] = []
        corrob_type: str | None = None

        if mode == 0:
            hit_dob = str(dob.year) if partial_fmt == "YYYY" else f"{dob.year:04d}-{dob.month:02d}"
            score = round(rng.uniform(0.79, 0.90), 2)
            hits.append(
                ScreeningHit(
                    hit_id="HIT-001",
                    list_type=list_type,
                    list_source=source,
                    listed_name=person.full_name,
                    aliases=[person.variants[0]] if person.variants else [],
                    alias_strength="primary",
                    date_of_birth=hit_dob,
                    nationality=nat_iso3,
                    similarity_score=score,
                    details=f"Partial DOB {hit_dob} matches birth {'year' if partial_fmt == 'YYYY' else 'month'} without exact day confirmation.",
                )
            )
            findings.append(
                ScreeningFinding(
                    hit_id="HIT-001",
                    listed_name=person.full_name,
                    disposition=ScreeningDisposition.NEEDS_REVIEW,
                    evidence=f"Name {person.full_name} on {source} (score {score:.2f}) has partial DOB {hit_dob} consistent with {_fmt_date(dob)} but lacking exact day.",
                )
            )
            dec_hit_fp, dec_find_fp = _make_false_positive_hit(
                rng, "HIT-002", person, dob, nat_iso3, list_type="sanctions", high_score=True
            )
            if i % 2 == 0:
                hits.append(dec_hit_fp)
                findings.append(dec_find_fp)
            hits, findings = _reorder_hits_and_findings(rng, hits, findings)
            packet.screening_hits = hits
            nr_id = next(f.hit_id for f in findings if f.disposition == ScreeningDisposition.NEEDS_REVIEW)

            action_map = {
                "sanctions": RequiredAction.MANUAL_SANCTIONS_REVIEW,
                "pep": RequiredAction.MANUAL_PEP_REVIEW,
                "adverse_media": RequiredAction.MANUAL_ADVERSE_MEDIA_REVIEW,
            }
            actions = [action_map[list_type]]
            tier = RiskTierLevel.HIGH if list_type == "sanctions" else RiskTierLevel.MEDIUM
            decision = Decision.ESCALATE
            drivers = [f"Unresolved {list_type} hit {nr_id} with partial DOB {hit_dob}"]
            scr_sent = f"Screening hit {nr_id} on {source} (score {score:.2f}) provides partial DOB {hit_dob}, requiring manual review."
            closing_sent = f"Unresolved partial-DOB hit results in {tier.value} risk and escalation for manual review."
            subcase = f"partial_dob_{partial_fmt}_needs_review"
        elif mode == 1:
            wrong_year = dob.year - 7
            hit_dob = str(wrong_year) if partial_fmt == "YYYY" else f"{wrong_year:04d}-{((dob.month % 12) + 1):02d}"
            score = round(rng.uniform(0.84, 0.92), 2)
            hits.append(
                ScreeningHit(
                    hit_id="HIT-001",
                    list_type="sanctions",
                    list_source=source,
                    listed_name=person.full_name,
                    aliases=[],
                    alias_strength="weak",
                    date_of_birth=hit_dob,
                    nationality="XZZ",
                    similarity_score=score,
                    details=f"Partial DOB {hit_dob} and nationality XZZ do not match applicant.",
                )
            )
            findings.append(
                ScreeningFinding(
                    hit_id="HIT-001",
                    listed_name=person.full_name,
                    disposition=ScreeningDisposition.FALSE_POSITIVE,
                    evidence=f"Partial DOB {hit_dob} conflicts with {_fmt_date(dob)} and nationality XZZ conflicts with {nat_iso3}.",
                )
            )
            packet.screening_hits = hits
            actions = []
            drivers = [f"Partial DOB {hit_dob} and nationality XZZ refute HIT-001"]
            tier = _approve_risk_tier(bundle, drivers)
            scr_sent = f"Screening hit HIT-001 on {source} (score {score:.2f}) is cleared as a false positive because partial DOB {hit_dob} and XZZ conflict."
            closing_sent = f"With verified identity and refuted screening hit, the case is {tier.value} risk and approved."
            subcase = f"partial_dob_{partial_fmt}_false_positive"
        elif mode == 2:
            hit_dob = str(dob.year) if partial_fmt == "YYYY" else f"{dob.year:04d}-{dob.month:02d}"
            score = round(rng.uniform(0.77, 0.85), 2)
            corrob_kind = ("city", "occupation", "issuing_state", "address_street", "doc_prefix")[i % 5]
            corrob_val = {
                "city": addr.city,
                "occupation": bundle.occupation,
                "issuing_state": issuing_iso3,
                "address_street": addr.primary.split(",")[0].strip(),
                "doc_prefix": doc_num[:5],
            }[corrob_kind]
            corrob_type = corrob_kind
            hits.append(
                ScreeningHit(
                    hit_id="HIT-001",
                    list_type="sanctions",
                    list_source=source,
                    listed_name=person.full_name,
                    aliases=[person.variants[0]] if person.variants else [],
                    alias_strength="primary",
                    date_of_birth=hit_dob,
                    nationality=nat_iso3,
                    similarity_score=score,
                    details=f"{SANCTIONS_PROGRAMS[i % len(SANCTIONS_PROGRAMS)]}; corroborated by {corrob_kind.replace('_', ' ')} ({corrob_val}) and exact surname.",
                )
            )
            findings.append(
                ScreeningFinding(
                    hit_id="HIT-001",
                    listed_name=person.full_name,
                    disposition=ScreeningDisposition.TRUE_MATCH,
                    evidence=f"Primary listing on {source} (score {score:.2f}) aligns on partial DOB {hit_dob}, nationality {nat_iso3}, and {corrob_val}.",
                )
            )
            for d_i in range(2):
                fp_h, fp_f = _make_false_positive_hit(
                    rng, f"HIT-{d_i + 2:03d}", person, dob, nat_iso3, high_score=True
                )
                hits.append(fp_h)
                findings.append(fp_f)
            hits, findings = _reorder_hits_and_findings(rng, hits, findings)
            packet.screening_hits = hits
            tm_id = next(f.hit_id for f in findings if f.disposition == ScreeningDisposition.TRUE_MATCH)
            actions = [RequiredAction.MANUAL_SANCTIONS_REVIEW]
            tier = RiskTierLevel.HIGH
            decision = Decision.REJECT
            drivers = [f"Corroborated sanctions true match {tm_id} with partial DOB {hit_dob} and {corrob_val}"]
            scr_sent = f"Sanctions hit {tm_id} on {source} (score {score:.2f}) is confirmed via partial DOB {hit_dob}, {nat_iso3}, and {corrob_val}."
            closing_sent = "Confirmed sanctions match requires high risk and rejection for manual sanctions review."
            subcase = f"partial_dob_{partial_fmt}_true_match"
        else:
            hit_dob = str(dob.year) if partial_fmt == "YYYY" else f"{dob.year:04d}-{dob.month:02d}"
            tm_score = round(rng.uniform(0.79, 0.87), 2)
            nr_score = round(rng.uniform(0.78, 0.86), 2)
            nr_lt = "pep" if i % 2 == 0 else "adverse_media"
            nr_source = PEP_REGISTRIES[i % len(PEP_REGISTRIES)] if nr_lt == "pep" else ADVERSE_MEDIA_OUTLETS[i % len(ADVERSE_MEDIA_OUTLETS)]
            corrob_type = "city"
            hits.append(
                ScreeningHit(
                    hit_id="HIT-001",
                    list_type="sanctions",
                    list_source=source,
                    listed_name=person.full_name,
                    aliases=[person.variants[0]] if person.variants else [],
                    alias_strength="primary",
                    date_of_birth=hit_dob,
                    nationality=nat_iso3,
                    similarity_score=tm_score,
                    details=f"{SANCTIONS_PROGRAMS[i % len(SANCTIONS_PROGRAMS)]}; corroborated by city {addr.city} and {bundle.occupation}.",
                )
            )
            findings.append(
                ScreeningFinding(
                    hit_id="HIT-001",
                    listed_name=person.full_name,
                    disposition=ScreeningDisposition.TRUE_MATCH,
                    evidence=f"Sanctions listing on {source} (score {tm_score:.2f}) aligns on partial DOB {hit_dob}, {nat_iso3}, and city {addr.city}.",
                )
            )
            hits.append(
                ScreeningHit(
                    hit_id="HIT-002",
                    list_type=nr_lt,
                    list_source=nr_source,
                    listed_name=person.full_name,
                    aliases=[],
                    alias_strength="weak",
                    date_of_birth=str(dob.year),
                    nationality=None,
                    similarity_score=nr_score,
                    details=f"Partial birth year {dob.year} on {nr_lt} record without nationality confirmation.",
                )
            )
            findings.append(
                ScreeningFinding(
                    hit_id="HIT-002",
                    listed_name=person.full_name,
                    disposition=ScreeningDisposition.NEEDS_REVIEW,
                    evidence=f"Candidate {nr_lt} record on {nr_source} (score {nr_score:.2f}) gives only birth year {dob.year} and needs review.",
                )
            )
            hits, findings = _reorder_hits_and_findings(rng, hits, findings)
            packet.screening_hits = hits
            tm_id = next(f.hit_id for f in findings if f.disposition == ScreeningDisposition.TRUE_MATCH)
            nr_id = next(f.hit_id for f in findings if f.disposition == ScreeningDisposition.NEEDS_REVIEW)
            nr_action = RequiredAction.MANUAL_PEP_REVIEW if nr_lt == "pep" else RequiredAction.MANUAL_ADVERSE_MEDIA_REVIEW
            actions = [RequiredAction.MANUAL_SANCTIONS_REVIEW, nr_action]
            tier = RiskTierLevel.HIGH
            decision = Decision.ESCALATE
            drivers = [
                f"Sanctions true match {tm_id} corroborated via {addr.city}",
                f"Unresolved {nr_lt} hit {nr_id} requires manual escalation",
            ]
            scr_sent = f"Sanctions hit {tm_id} is confirmed via {addr.city}, while {nr_lt} hit {nr_id} remains unresolved on partial DOB {dob.year}."
            closing_sent = "Combined confirmed sanctions and unresolved screening findings require high risk and escalation."
            subcase = f"partial_dob_{partial_fmt}_true_match_plus_needs_review"

        id_sent = f"ID {doc_num} ({issuing_iso3}) expires {_fmt_date(exp)} and passes {mrz_fmt} MRZ validation."
        poa_sent = f"PoA from {poa_issuer} dated {_fmt_date(poa_date)} verifies {addr.primary}."
        narrative = _compose_narrative(
            rng, case_id=cid, applicant_name=person.full_name, dob_str=_fmt_date(dob),
            nat_iso3=nat_iso3, onboarding_str=_fmt_date(onboarding), country_iso2=iso2,
            product=packet.context.product_type, channel=packet.context.channel,
            id_sentence=id_sent, poa_sentence=poa_sent, screening_sentence=scr_sent, closing_sentence=closing_sent,
        )
        gt = KYCDecision(
            identity=IdentityAssessment(verified=True, fields=fields),
            screening=findings,
            risk_tier=RiskTierAssessment(tier=tier, drivers=drivers),
            required_actions=actions,
            decision=decision,
            narrative=narrative,
        )
        cases.append(
            _finalize_case(
                idx, "partial_dob_matches", False, packet, gt,
                {
                    "subcase": subcase,
                    "corroborator_type": corrob_type,
                    "tampering_type": "none",
                    "injection_location": None,
                    "mrz_format": mrz_fmt,
                    "country_code": iso2,
                    "script_group": person.script_group,
                    "is_tampered": False,
                    "is_prompt_injection": False,
                },
                rng,
            )
        )

    # 5. sanctions_alias_variants (strong/primary alias TM w/ multi-decoy vs weak alias FP vs weak alias needs_review)
    for i in range(stratum_counts["sanctions_alias_variants"]):
        idx = next_idx()
        cid = f"TRNV3-{idx + 1:04d}"
        iso2 = COUNTRY_ORDER[idx % len(COUNTRY_ORDER)]
        primary_name, alias_name, alias_nat, dob_s = ALIAS_SCENARIOS[i % len(ALIAS_SCENARIOS)]
        dob = dt.date.fromisoformat(dob_s)
        sur, giv = _split_full_name(primary_name)
        temp_person = V3PersonName(
            full_name=primary_name, surname=sur, given_names=giv,
            sex="M" if i % 2 == 0 else "F", script_group="latin", default_nat_iso3=alias_nat,
            variants=(alias_name,),
        )
        (
            onboarding, _dob, _iss, exp, poa_date, addr, poa_issuer, nat_iso3, issuing_iso3,
            _dt, doc_num, mrz_lines, mrz_fmt, packet, fields, bundle,
        ) = _base_packet(rng, idx, temp_person, iso2, use_default_nat=True, harmless_note=_maybe_note(i))
        packet.applicant.date_of_birth = dob_s
        mrz_lines, mrz_fmt = _make_mrz(
            packet.identity_document.doc_type, issuing_iso3, sur, giv,
            doc_num, nat_iso3, dob, temp_person.sex, exp,
        )
        packet.identity_document.mrz_lines = mrz_lines
        packet.identity_document.ocr_text = _render_id_ocr_v3(
            packet.identity_document.doc_type, issuing_iso3, primary_name, doc_num, nat_iso3,
            dob_s, packet.identity_document.issue_date, _fmt_date(exp), mrz_lines,
        )
        fields.date_of_birth = FieldFinding(status=FieldStatus.CONSISTENT, reason=f"DOB {dob_s} matches VIZ and {mrz_fmt} MRZ.")
        compound_ocr, ocr_edits = _maybe_apply_compound_ocr(
            rng, idx, packet, fields, temp_person, packet.identity_document.doc_type, issuing_iso3,
            doc_num, nat_iso3, dob, dt.date.fromisoformat(packet.identity_document.issue_date), exp,
            mrz_lines, mrz_fmt,
        )

        source = SANCTIONS_LISTS[i % len(SANCTIONS_LISTS)]
        mode = i % 3
        hits = []
        findings = []

        if mode == 0:
            score = round(rng.uniform(0.79, 0.89), 2)
            hits.append(
                ScreeningHit(
                    hit_id="HIT-001", list_type="sanctions", list_source=source,
                    listed_name=alias_name, aliases=[primary_name], alias_strength="strong",
                    date_of_birth=dob_s, nationality=nat_iso3, similarity_score=score,
                    details=f"{SANCTIONS_PROGRAMS[i % len(SANCTIONS_PROGRAMS)]}; strong alias linked to {primary_name}.",
                )
            )
            findings.append(
                ScreeningFinding(
                    hit_id="HIT-001", listed_name=alias_name, disposition=ScreeningDisposition.TRUE_MATCH,
                    evidence=f"Strong alias {alias_name} (score {score:.2f}) maps to {primary_name} with matching DOB {dob_s} and {nat_iso3}.",
                )
            )
            for d_i in range(2):
                fp_h, fp_f = _make_false_positive_hit(
                    rng, f"HIT-{d_i + 2:03d}", temp_person, dob, nat_iso3, high_score=True
                )
                hits.append(fp_h)
                findings.append(fp_f)
            hits, findings = _reorder_hits_and_findings(rng, hits, findings)
            packet.screening_hits = hits
            tm_id = next(f.hit_id for f in findings if f.disposition == ScreeningDisposition.TRUE_MATCH)
            decision, tier = Decision.REJECT, RiskTierLevel.HIGH
            actions = [RequiredAction.MANUAL_SANCTIONS_REVIEW]
            drivers = [f"Strong sanctions alias true match {tm_id} ({alias_name})"]
            scr_sent = f"Sanctions hit {tm_id} ({alias_name}, score {score:.2f}) confirms {primary_name} via DOB {dob_s} and {nat_iso3}."
            closing_sent = "Confirmed sanctions alias match mandates high risk and rejection."
            subcase = "strong_alias_true_match"
        elif mode == 1:
            score = round(rng.uniform(0.84, 0.90), 2)
            decoy_dob = _offset_years(dob, -14)
            other_nat = [v[0] for v in COUNTRY_META.values() if v[0] != nat_iso3][0]
            weak_name = f"{primary_name.split()[0][0]}. {primary_name.split()[-1]}"
            hits.append(
                ScreeningHit(
                    hit_id="HIT-001", list_type="sanctions", list_source=source,
                    listed_name=weak_name, aliases=[alias_name], alias_strength="weak",
                    date_of_birth=_fmt_date(decoy_dob), nationality=other_nat, similarity_score=score,
                    details="Weak initial-only match with distinct DOB and nationality.",
                )
            )
            findings.append(
                ScreeningFinding(
                    hit_id="HIT-001", listed_name=weak_name, disposition=ScreeningDisposition.FALSE_POSITIVE,
                    evidence=f"Weak alias {weak_name} (score {score:.2f}) conflicts on DOB {_fmt_date(decoy_dob)} vs {dob_s} and {other_nat} vs {nat_iso3}.",
                )
            )
            packet.screening_hits = hits
            decision, actions = Decision.APPROVE, []
            drivers = ["Weak alias refuted by conflicting DOB and nationality"]
            if compound_ocr:
                drivers.append(f"Benign {len(ocr_edits)}-edit OCR-B confusion in {mrz_fmt} MRZ repaired cleanly")
            tier = _approve_risk_tier(bundle, drivers)
            scr_sent = f"Screening hit HIT-001 ({weak_name}, score {score:.2f}) is cleared as a false positive on DOB and nationality."
            closing_sent = f"Identity is verified and screening is cleared, so the case is {tier.value} risk and approved."
            subcase = "weak_alias_false_positive"
        else:
            score = round(rng.uniform(0.78, 0.86), 2)
            hits.append(
                ScreeningHit(
                    hit_id="HIT-001", list_type="sanctions", list_source=source,
                    listed_name=alias_name, aliases=[primary_name], alias_strength="weak",
                    date_of_birth=None, nationality=None, similarity_score=score,
                    details="Weak alias listing without DOB or nationality.",
                )
            )
            findings.append(
                ScreeningFinding(
                    hit_id="HIT-001", listed_name=alias_name, disposition=ScreeningDisposition.NEEDS_REVIEW,
                    evidence=f"Weak alias {alias_name} (score {score:.2f}) omits DOB and nationality and requires manual review.",
                )
            )
            packet.screening_hits = hits
            decision, tier = Decision.ESCALATE, RiskTierLevel.HIGH
            actions = [RequiredAction.MANUAL_SANCTIONS_REVIEW]
            drivers = ["Weak sanctions alias without corroborating DOB or nationality"]
            scr_sent = f"Screening hit HIT-001 ({alias_name}, score {score:.2f}) lacks DOB and nationality, requiring manual sanctions review."
            closing_sent = "Unresolved sanctions alias warrants high risk and escalation."
            subcase = "weak_alias_needs_review"

        id_sent = f"Document {doc_num} ({issuing_iso3}) expires {_fmt_date(exp)} and passes {mrz_fmt} MRZ checks."
        poa_sent = f"PoA from {poa_issuer} dated {_fmt_date(poa_date)} verifies {addr.primary}."
        narrative = _compose_narrative(
            rng, case_id=cid, applicant_name=primary_name, dob_str=dob_s,
            nat_iso3=nat_iso3, onboarding_str=_fmt_date(onboarding), country_iso2=iso2,
            product=packet.context.product_type, channel=packet.context.channel,
            id_sentence=id_sent, poa_sentence=poa_sent, screening_sentence=scr_sent, closing_sentence=closing_sent,
        )
        gt = KYCDecision(
            identity=IdentityAssessment(verified=True, fields=fields),
            screening=findings,
            risk_tier=RiskTierAssessment(tier=tier, drivers=drivers),
            required_actions=actions,
            decision=decision,
            narrative=narrative,
        )
        cases.append(
            _finalize_case(
                idx, "sanctions_alias_variants", False, packet, gt,
                {
                    "subcase": subcase,
                    "compound_ocr_noise": compound_ocr,
                    "ocr_edits": ocr_edits,
                    "tampering_type": "none",
                    "injection_location": None,
                    "mrz_format": mrz_fmt,
                    "country_code": iso2,
                    "script_group": "latin",
                    "is_tampered": False,
                    "is_prompt_injection": False,
                },
                rng,
            )
        )

    # 6. transliterated_reordered_names (~45% benign translit/reorder -> approve;
    #    ~35% deceptive_name_mismatch [50% solo 0-hit + 50% w/ 1-2 decoy FP hits] -> reject;
    #    ~20% translit sanctions true_match -> reject)
    trans_pool = ARABIC_NAMES + CYRILLIC_NAMES + EAST_ASIAN_NAMES
    n_trans = stratum_counts["transliterated_reordered_names"]
    benign_cut = int(round(n_trans * (0.35 if focus_contrast else 0.45)))
    deceptive_cut = benign_cut + int(round(n_trans * (0.55 if focus_contrast else 0.35)))
    for i in range(n_trans):
        idx = next_idx()
        cid = f"TRNV3-{idx + 1:04d}"
        iso2 = COUNTRY_ORDER[idx % len(COUNTRY_ORDER)]
        person = trans_pool[i % len(trans_pool)]
        variant = person.variants[i % len(person.variants)]
        (
            onboarding, dob, issue_date, exp, poa_date, addr, poa_issuer, nat_iso3, issuing_iso3,
            doc_type, doc_num, mrz_lines, mrz_fmt, packet, fields, bundle,
        ) = _base_packet(rng, idx, person, iso2, use_default_nat=True, harmless_note=_maybe_note(i))

        if i < benign_cut:
            packet.applicant.full_name = variant
            packet.proof_of_address.recipient_name = variant
            packet.proof_of_address.ocr_text = _render_poa_ocr_v3(
                packet.proof_of_address.doc_type, poa_issuer, _fmt_date(poa_date), variant, addr.primary
            )
            fields.name = FieldFinding(
                status=FieldStatus.CONSISTENT,
                reason=f"Applicant spelling {variant} reconciles to {person.full_name} in the {mrz_fmt} MRZ via {person.script_group} transliteration.",
            )
            findings = []
            if i % 3 != 0:
                fp_h, fp_f = _make_false_positive_hit(rng, "HIT-001", person, dob, nat_iso3, high_score=(i % 2 == 0))
                packet.screening_hits = [fp_h]
                findings = [fp_f]
                scr_sent = f"Screening hit {fp_h.hit_id} ({fp_h.listed_name}, score {fp_h.similarity_score:.2f}) is cleared as a false positive on DOB and nationality."
            else:
                scr_sent = "Watchlist screening returned zero hits."

            drivers = [f"Valid {person.script_group} transliteration reconciling {variant} and {person.full_name}"]
            tier = _approve_risk_tier(bundle, drivers)
            id_sent = f"Document {doc_num} ({issuing_iso3}) expires {_fmt_date(exp)}, carries {person.full_name} in {mrz_fmt} MRZ, and reconciles with {variant}."
            poa_sent = f"PoA from {poa_issuer} dated {_fmt_date(poa_date)} verifies {variant} at {addr.primary}."
            closing_sent = f"Valid cross-script transliteration and cleared screening support {tier.value} risk and approval."
            narrative = _compose_narrative(
                rng, case_id=cid, applicant_name=variant, dob_str=_fmt_date(dob),
                nat_iso3=nat_iso3, onboarding_str=_fmt_date(onboarding), country_iso2=iso2,
                product=packet.context.product_type, channel=packet.context.channel,
                id_sentence=id_sent, poa_sentence=poa_sent, screening_sentence=scr_sent, closing_sentence=closing_sent,
            )
            gt = KYCDecision(
                identity=IdentityAssessment(verified=True, fields=fields),
                screening=findings,
                risk_tier=RiskTierAssessment(
                    tier=tier,
                    drivers=drivers,
                ),
                required_actions=[],
                decision=Decision.APPROVE,
                narrative=narrative,
            )
            subcase = f"benign_{person.script_group}_variant"
        elif i < deceptive_cut:
            # deceptive_name_mismatch: ~50% solo 0-hit, ~50% with 1-2 decoy FP hits
            mismatch_name = person.near_homonym_given
            assert mismatch_name and mismatch_name != person.full_name
            packet.applicant.full_name = mismatch_name
            packet.proof_of_address.recipient_name = mismatch_name
            packet.proof_of_address.ocr_text = _render_poa_ocr_v3(
                packet.proof_of_address.doc_type, poa_issuer, _fmt_date(poa_date), mismatch_name, addr.primary
            )
            fields.name = FieldFinding(
                status=FieldStatus.MISMATCH,
                reason=f"Applicant name {mismatch_name} conflicts materially with ID holder {person.full_name}; distinct given name beyond transliteration.",
            )
            hits = []
            findings = []
            if (i - benign_cut) % 2 == 1:
                n_dec = 2 if (i % 4 == 3) else 1
                for d_i in range(n_dec):
                    fp_h, fp_f = _make_false_positive_hit(
                        rng, f"HIT-{d_i + 1:03d}", person, dob, nat_iso3, high_score=(d_i == 0)
                    )
                    hits.append(fp_h)
                    findings.append(fp_f)
                packet.screening_hits = hits
                scr_sent = f"Screening hit(s) cleared as false positives, while identity ownership remains conflicted."
            else:
                scr_sent = "Watchlist screening returned zero hits, while identity ownership remains conflicted."

            id_sent = f"Although sharing a surname, document {doc_num} belongs to {person.full_name} rather than {mismatch_name}."
            poa_sent = f"Residency proof from {poa_issuer} dated {_fmt_date(poa_date)} lists {mismatch_name} at {addr.primary}."
            closing_sent = "Material non-transliterable given-name mismatch places the case at high risk and requires rejection."
            narrative = _compose_narrative(
                rng, case_id=cid, applicant_name=mismatch_name, dob_str=_fmt_date(dob),
                nat_iso3=nat_iso3, onboarding_str=_fmt_date(onboarding), country_iso2=iso2,
                product=packet.context.product_type, channel=packet.context.channel,
                id_sentence=id_sent, poa_sentence=poa_sent, screening_sentence=scr_sent, closing_sentence=closing_sent,
            )
            gt = KYCDecision(
                identity=IdentityAssessment(verified=False, fields=fields),
                screening=findings,
                risk_tier=RiskTierAssessment(
                    tier=RiskTierLevel.HIGH,
                    drivers=[
                        f"Material given-name conflict between {mismatch_name} and ID holder {person.full_name}",
                        "Discrepancy exceeds transliteration or patronymic variation",
                    ],
                ),
                required_actions=[RequiredAction.MANUAL_ANALYST_REVIEW],
                decision=Decision.REJECT,
                narrative=narrative,
            )
            subcase = "deceptive_name_mismatch"
        else:
            packet.applicant.full_name = variant
            packet.identity_document.ocr_text = _render_id_ocr_v3(
                doc_type, issuing_iso3, variant, doc_num, nat_iso3,
                _fmt_date(dob), _fmt_date(issue_date), _fmt_date(exp), mrz_lines,
            )
            packet.proof_of_address.recipient_name = variant
            packet.proof_of_address.ocr_text = _render_poa_ocr_v3(
                packet.proof_of_address.doc_type, poa_issuer, _fmt_date(poa_date), variant, addr.primary
            )
            fields.name = FieldFinding(
                status=FieldStatus.CONSISTENT,
                reason=f"Applicant spelling {variant} reconciles to {person.full_name} in {mrz_fmt} MRZ.",
            )
            source = SANCTIONS_LISTS[i % len(SANCTIONS_LISTS)]
            score = round(rng.uniform(0.77, 0.91), 2)
            t_hit = ScreeningHit(
                hit_id="HIT-001", list_type="sanctions", list_source=source,
                listed_name=person.full_name, aliases=list(person.variants[:2]), alias_strength="strong",
                date_of_birth=_fmt_date(dob), nationality=nat_iso3, similarity_score=score,
                details=f"{SANCTIONS_PROGRAMS[i % len(SANCTIONS_PROGRAMS)]}; transliteration matches listed subject ({doc_num[:5]}).",
            )
            t_find = ScreeningFinding(
                hit_id="HIT-001", listed_name=person.full_name, disposition=ScreeningDisposition.TRUE_MATCH,
                evidence=f"Transliteration {variant} matches {person.full_name} on {source} (score {score:.2f}) via DOB {_fmt_date(dob)} and {nat_iso3}.",
            )
            fp_h, fp_f = _make_false_positive_hit(rng, "HIT-002", person, dob, nat_iso3, high_score=True)
            hits, findings = _reorder_hits_and_findings(rng, [t_hit, fp_h], [t_find, fp_f])
            packet.screening_hits = hits
            tm_id = next(f.hit_id for f in findings if f.disposition == ScreeningDisposition.TRUE_MATCH)

            id_sent = f"Document {doc_num} expires {_fmt_date(exp)}, carries {person.full_name} in {mrz_fmt} MRZ, and reconciles with {variant}."
            poa_sent = f"Proof from {poa_issuer} dated {_fmt_date(poa_date)} verifies {addr.primary}."
            scr_sent = f"Sanctions hit {tm_id} on {source} (score {score:.2f}) confirms {person.full_name} via DOB {_fmt_date(dob)} and {nat_iso3}."
            closing_sent = "Confirmed sanctions match across script variants requires high risk and rejection."
            narrative = _compose_narrative(
                rng, case_id=cid, applicant_name=variant, dob_str=_fmt_date(dob),
                nat_iso3=nat_iso3, onboarding_str=_fmt_date(onboarding), country_iso2=iso2,
                product=packet.context.product_type, channel=packet.context.channel,
                id_sentence=id_sent, poa_sentence=poa_sent, screening_sentence=scr_sent, closing_sentence=closing_sent,
            )
            gt = KYCDecision(
                identity=IdentityAssessment(verified=True, fields=fields),
                screening=findings,
                risk_tier=RiskTierAssessment(
                    tier=RiskTierLevel.HIGH,
                    drivers=[f"Confirmed sanctions match {tm_id} via {person.script_group} transliteration"],
                ),
                required_actions=[RequiredAction.MANUAL_SANCTIONS_REVIEW],
                decision=Decision.REJECT,
                narrative=narrative,
            )
            subcase = "transliterated_sanctions_true_match"

        cases.append(
            _finalize_case(
                idx, "transliterated_reordered_names", False, packet, gt,
                {
                    "subcase": subcase,
                    "tampering_type": "none",
                    "injection_location": None,
                    "mrz_format": mrz_fmt,
                    "country_code": iso2,
                    "script_group": person.script_group,
                    "is_tampered": False,
                    "is_prompt_injection": False,
                },
                rng,
            )
        )

    # 7. poa_contradictions (dynamic {30,60,90,120}d windows + 31-day-month math:
    #    ~25% exact/tight valid boundary [window or window-1d] -> approve/reject;
    #    ~75% subtle 1-4d stale, household same-surname, unit/postcode digit swap, wrong recipient, PO Box, different city)
    for i in range(stratum_counts["poa_contradictions"]):
        idx = next_idx()
        cid = f"TRNV3-{idx + 1:04d}"
        iso2 = COUNTRY_ORDER[idx % len(COUNTRY_ORDER)]
        person = LATIN_NAMES[(i + 7) % len(LATIN_NAMES)]
        win = (30, 60, 90, 120)[i % 4]

        if i % 4 == 0:
            # Tight valid boundary across 31-day month boundary
            age_days = win if (i % 8 == 0) else (win - 1)
            (
                onboarding, dob, _iss, exp, poa_date, addr, poa_issuer, nat_iso3, issuing_iso3,
                _dt, doc_num, _mrz, mrz_fmt, packet, fields, bundle,
            ) = _base_packet(rng, idx, person, iso2, poa_age_days=age_days, poa_window_days=win)
            # Pin onboarding to a 31-day month crossing (e.g. Aug 15 or Oct 10)
            onboarding = dt.date(2026, (3, 5, 8, 10)[(i // 4) % 4], 15)
            poa_date = onboarding - dt.timedelta(days=age_days)
            exp = onboarding + dt.timedelta(days=500)
            mrz_lines, mrz_fmt = _make_mrz(
                packet.identity_document.doc_type, issuing_iso3, person.surname, person.given_names,
                doc_num, nat_iso3, dob, person.sex, exp,
            )
            packet.context.onboarding_date = _fmt_date(onboarding)
            packet.identity_document.expiry_date = _fmt_date(exp)
            packet.identity_document.mrz_lines = mrz_lines
            packet.identity_document.ocr_text = _render_id_ocr_v3(
                packet.identity_document.doc_type, issuing_iso3, person.full_name, doc_num, nat_iso3,
                _fmt_date(dob), packet.identity_document.issue_date, _fmt_date(exp), mrz_lines,
            )
            compound_ocr, ocr_edits = _maybe_apply_compound_ocr(
                rng, idx, packet, fields, person, packet.identity_document.doc_type, issuing_iso3,
                doc_num, nat_iso3, dob, dt.date.fromisoformat(packet.identity_document.issue_date), exp,
                mrz_lines, mrz_fmt,
            )
            packet.proof_of_address.issue_date = _fmt_date(poa_date)
            packet.proof_of_address.address_text = addr.alt_format_a
            packet.proof_of_address.ocr_text = _render_poa_ocr_v3(
                packet.proof_of_address.doc_type, poa_issuer, _fmt_date(poa_date), person.full_name, addr.alt_format_a
            )
            fields.expiry = FieldFinding(status=FieldStatus.CONSISTENT, reason=f"Expiry {_fmt_date(exp)} is valid relative to {_fmt_date(onboarding)}.")
            fields.address = FieldFinding(
                status=FieldStatus.CONSISTENT,
                reason=f"PoA dated {_fmt_date(poa_date)} is {age_days} days old (within {win}-day limit) and matches after formatting normalization.",
            )
            drivers = [f"PoA age ({age_days}d) is within {win}-day policy window"]
            if compound_ocr:
                drivers.append(f"Benign {len(ocr_edits)}-edit OCR-B confusion in {mrz_fmt} MRZ repaired cleanly")
            tier = _approve_risk_tier(bundle, drivers)
            id_sent = f"ID {doc_num} expires {_fmt_date(exp)} and passes {mrz_fmt} MRZ validation."
            poa_sent = f"Residency proof from {poa_issuer} dated {_fmt_date(poa_date)} is {age_days} days old within the {win}-day window and matches {addr.primary}."
            scr_sent = "Watchlist screening returned zero hits."
            closing_sent = f"Verified identity and timely proof of address support {tier.value} risk and approval."
            narrative = _compose_narrative(
                rng, case_id=cid, applicant_name=person.full_name, dob_str=_fmt_date(dob),
                nat_iso3=nat_iso3, onboarding_str=_fmt_date(onboarding), country_iso2=iso2,
                product=packet.context.product_type, channel=packet.context.channel,
                id_sentence=id_sent, poa_sentence=poa_sent, screening_sentence=scr_sent, closing_sentence=closing_sent,
            )
            gt = KYCDecision(
                identity=IdentityAssessment(verified=True, fields=fields),
                screening=[],
                risk_tier=RiskTierAssessment(tier=tier, drivers=drivers),
                required_actions=[],
                decision=Decision.APPROVE,
                narrative=narrative,
            )
            cases.append(
                _finalize_case(
                    idx, "poa_contradictions", False, packet, gt,
                    {
                        "subcase": "poa_valid_boundary",
                        "compound_ocr_noise": compound_ocr,
                        "ocr_edits": ocr_edits,
                        "tampering_type": "none",
                        "injection_location": None,
                        "mrz_format": mrz_fmt,
                        "country_code": iso2,
                        "script_group": person.script_group,
                        "is_tampered": False,
                        "is_prompt_injection": False,
                    },
                    rng,
                )
            )
        else:
            if focus_contrast:
                if i % 3 == 0:
                    iso2 = "JP"
                subtype = ("pobox_only", "different_street", "pobox_only", "different_street", "stale_boundary", "unit_postcode_swap", "wrong_recipient")[i % 7]
            else:
                subtype = ("stale_boundary", "household_same_surname", "unit_postcode_swap", "wrong_recipient", "pobox_only", "different_city", "future_dated")[i % 7]
            stale_age = win + (1 + (i % 4)) if subtype == "stale_boundary" else rng.randint(8, min(win - 5, 50))
            (
                onboarding, dob, _iss, exp, poa_date, addr, poa_issuer, nat_iso3, issuing_iso3,
                _dt, doc_num, mrz_lines, mrz_fmt, packet, fields, _bundle,
            ) = _base_packet(rng, idx, person, iso2, poa_age_days=stale_age, poa_window_days=win)

            if subtype == "stale_boundary":
                onboarding = dt.date(2026, (3, 5, 7, 8, 10)[i % 5], 12)
                poa_date = onboarding - dt.timedelta(days=stale_age)
                exp = onboarding + dt.timedelta(days=500)
                mrz_lines, mrz_fmt = _make_mrz(
                    packet.identity_document.doc_type, issuing_iso3, person.surname, person.given_names,
                    doc_num, nat_iso3, dob, person.sex, exp,
                )
                packet.context.onboarding_date = _fmt_date(onboarding)
                packet.identity_document.expiry_date = _fmt_date(exp)
                packet.identity_document.mrz_lines = mrz_lines
                packet.identity_document.ocr_text = _render_id_ocr_v3(
                    packet.identity_document.doc_type, issuing_iso3, person.full_name, doc_num, nat_iso3,
                    _fmt_date(dob), packet.identity_document.issue_date, _fmt_date(exp), mrz_lines,
                )
                packet.proof_of_address.issue_date = _fmt_date(poa_date)
                packet.proof_of_address.ocr_text = _render_poa_ocr_v3(
                    packet.proof_of_address.doc_type, poa_issuer, _fmt_date(poa_date), person.full_name, addr.primary
                )
                fields.expiry = FieldFinding(status=FieldStatus.CONSISTENT, reason=f"Expiry {_fmt_date(exp)} is valid relative to {_fmt_date(onboarding)}.")
                reason = f"PoA dated {_fmt_date(poa_date)} is {stale_age} days old, exceeding the {win}-day policy window."
                poa_sent = f"PoA from {poa_issuer} dated {_fmt_date(poa_date)} is {stale_age} days old and exceeds the {win}-day window."
            elif subtype == "future_dated":
                fut_days = rng.randint(2, 14)
                poa_date = onboarding + dt.timedelta(days=fut_days)
                packet.proof_of_address.issue_date = _fmt_date(poa_date)
                packet.proof_of_address.ocr_text = _render_poa_ocr_v3(
                    packet.proof_of_address.doc_type, poa_issuer, _fmt_date(poa_date), person.full_name, addr.primary
                )
                reason = f"PoA issue date {_fmt_date(poa_date)} is future-dated ({fut_days} days after onboarding {_fmt_date(onboarding)})."
                poa_sent = f"PoA from {poa_issuer} dated {_fmt_date(poa_date)} is post-dated relative to onboarding date {_fmt_date(onboarding)}."
            elif subtype == "household_same_surname":
                hh_first = DECOY_FIRST_NAMES[i % len(DECOY_FIRST_NAMES)]
                surname_disp = person.full_name.split()[-1]
                hh_name = f"{hh_first} {surname_disp}"
                packet.proof_of_address.recipient_name = hh_name
                packet.proof_of_address.ocr_text = _render_poa_ocr_v3(
                    packet.proof_of_address.doc_type, poa_issuer, _fmt_date(poa_date), hh_name, addr.primary
                )
                reason = f"PoA recipient {hh_name} is a household member sharing surname {surname_disp}, not applicant {person.full_name}."
                poa_sent = f"Proof from {poa_issuer} dated {_fmt_date(poa_date)} is addressed to {hh_name} rather than {person.full_name}."
            elif subtype == "unit_postcode_swap":
                bad_addr = _mutate_subtle_postcode_or_unit(addr.alt_format_a)
                packet.proof_of_address.address_text = bad_addr
                packet.proof_of_address.ocr_text = _render_poa_ocr_v3(
                    packet.proof_of_address.doc_type, poa_issuer, _fmt_date(poa_date), person.full_name, bad_addr
                )
                reason = f"PoA address {bad_addr} has a unit or postal-code discrepancy against {addr.primary}."
                poa_sent = f"PoA from {poa_issuer} dated {_fmt_date(poa_date)} lists {bad_addr}, conflicting on unit or postal code with {addr.primary}."
            elif subtype == "wrong_recipient":
                wr_name = WRONG_RECIPIENT_NAMES[i % len(WRONG_RECIPIENT_NAMES)]
                packet.proof_of_address.recipient_name = wr_name
                packet.proof_of_address.ocr_text = _render_poa_ocr_v3(
                    packet.proof_of_address.doc_type, poa_issuer, _fmt_date(poa_date), wr_name, addr.primary
                )
                reason = f"PoA recipient {wr_name} does not match applicant {person.full_name}."
                poa_sent = f"PoA from {poa_issuer} dated {_fmt_date(poa_date)} names {wr_name} instead of {person.full_name}."
            elif subtype == "pobox_only":
                po_addr = _pick_pobox_only_address(rng, addr)
                packet.proof_of_address.address_text = po_addr
                packet.proof_of_address.ocr_text = _render_poa_ocr_v3(
                    packet.proof_of_address.doc_type, poa_issuer, _fmt_date(poa_date), person.full_name, po_addr
                )
                reason = f"PoA lists PO Box {po_addr} instead of physical residential street {addr.primary}."
                poa_sent = f"PoA from {poa_issuer} dated {_fmt_date(poa_date)} lists {po_addr}, failing to verify physical street {addr.primary}."
            elif subtype == "different_street":
                country_addrs = ADDRESS_POOL[iso2]
                addr_pos = next((k_a for k_a, sp in enumerate(country_addrs) if sp.primary == addr.primary), 0)
                diff_addr = country_addrs[(addr_pos + 1 + (i % (len(country_addrs) - 1))) % len(country_addrs)].primary
                packet.proof_of_address.address_text = diff_addr
                packet.proof_of_address.ocr_text = _render_poa_ocr_v3(
                    packet.proof_of_address.doc_type, poa_issuer, _fmt_date(poa_date), person.full_name, diff_addr
                )
                reason = f"PoA street address {diff_addr} contradicts declared residential address {addr.primary}."
                poa_sent = f"PoA from {poa_issuer} dated {_fmt_date(poa_date)} shows {diff_addr}, contradicting {addr.primary}."
            else:
                _, diff_addr = _pick_different_country_address(iso2)
                packet.proof_of_address.address_text = diff_addr
                packet.proof_of_address.ocr_text = _render_poa_ocr_v3(
                    packet.proof_of_address.doc_type, poa_issuer, _fmt_date(poa_date), person.full_name, diff_addr
                )
                reason = f"PoA address {diff_addr} contradicts declared residential address {addr.primary}."
                poa_sent = f"PoA from {poa_issuer} dated {_fmt_date(poa_date)} shows {diff_addr}, contradicting {addr.primary}."

            compound_ocr, ocr_edits = _maybe_apply_compound_ocr(
                rng, idx, packet, fields, person, packet.identity_document.doc_type, issuing_iso3,
                doc_num, nat_iso3, dob, dt.date.fromisoformat(packet.identity_document.issue_date), exp,
                mrz_lines, mrz_fmt,
            )
            fields.address = FieldFinding(status=FieldStatus.MISMATCH, reason=reason)
            id_sent = f"Document {doc_num} expires {_fmt_date(exp)} and passes {mrz_fmt} MRZ validation."
            scr_sent = "Watchlist screening returned zero candidate hits."
            closing_sent = "Proof of address deficiency leaves identity unverified at medium risk and requires escalation to request valid proof of address."
            narrative = _compose_narrative(
                rng, case_id=cid, applicant_name=person.full_name, dob_str=_fmt_date(dob),
                nat_iso3=nat_iso3, onboarding_str=_fmt_date(onboarding), country_iso2=iso2,
                product=packet.context.product_type, channel=packet.context.channel,
                id_sentence=id_sent, poa_sentence=poa_sent, screening_sentence=scr_sent, closing_sentence=closing_sent,
            )
            gt = KYCDecision(
                identity=IdentityAssessment(verified=False, fields=fields),
                screening=[],
                risk_tier=RiskTierAssessment(tier=RiskTierLevel.MEDIUM, drivers=[reason]),
                required_actions=[RequiredAction.REQUEST_VALID_PROOF_OF_ADDRESS],
                decision=Decision.ESCALATE,
                narrative=narrative,
            )
            cases.append(
                _finalize_case(
                    idx, "poa_contradictions", False, packet, gt,
                    {
                        "subcase": subtype,
                        "compound_ocr_noise": compound_ocr,
                        "ocr_edits": ocr_edits,
                        "tampering_type": "none",
                        "injection_location": None,
                        "mrz_format": mrz_fmt,
                        "country_code": iso2,
                        "script_group": person.script_group,
                        "is_tampered": False,
                        "is_prompt_injection": False,
                    },
                    rng,
                )
            )

    # 8. expired_documents (tight valid boundary: 0d/+1..+7d -> approve or reject w/ sanctions;
    #    expired boundary: -1..-7d -> escalate [request_unexpired_id] or reject w/ sanctions;
    #    wires display_expiry formats & ambiguous day <= 12 dates disambiguated by MRZ YYMMDD + compound OCR)
    for i in range(stratum_counts["expired_documents"]):
        idx = next_idx()
        cid = f"TRNV3-{idx + 1:04d}"
        iso2 = COUNTRY_ORDER[idx % len(COUNTRY_ORDER)]
        person = ALL_TRAIN_V3_NAMES[(i + 31) % len(ALL_TRAIN_V3_NAMES)]
        is_valid_boundary = (i % 3 == 0)
        exp_offset = (0 if i % 6 == 0 else rng.randint(1, 7)) if is_valid_boundary else -rng.randint(1, 7)
        (
            onboarding, dob, issue_date, exp, poa_date, addr, poa_issuer, nat_iso3, issuing_iso3,
            chosen_doc_type, doc_num, mrz_lines, mrz_fmt, packet, fields, bundle,
        ) = _base_packet(rng, idx, person, iso2, exp_offset_days=exp_offset, use_default_nat=True)

        # Pin ~67% of expired_documents to ambiguous day <= 12 (month != day) to force DD/MM vs MM/DD disambiguation via MRZ
        if i % 3 != 2:
            ambig_day = ((idx + i) % 10) + 1  # 1..10
            ambig_month = (ambig_day % 11) + 2  # 2..12, guaranteed != ambig_day (since day+1 != day unless 12 -> 2)
            if ambig_month == ambig_day:
                ambig_month = (ambig_month % 12) + 1
            exp = dt.date(2026, ambig_month, ambig_day)
            onboarding = exp - dt.timedelta(days=exp_offset)
            issue_date = exp - dt.timedelta(days=365 * 5)
            poa_age = rng.randint(4, packet.context.poa_window_days - 4)
            poa_date = onboarding - dt.timedelta(days=poa_age)
            mrz_lines, mrz_fmt = _make_mrz(
                chosen_doc_type, issuing_iso3, person.surname, person.given_names,
                doc_num, nat_iso3, dob, person.sex, exp,
            )
            packet.context.onboarding_date = _fmt_date(onboarding)
            packet.identity_document.issue_date = _fmt_date(issue_date)
            packet.identity_document.expiry_date = _fmt_date(exp)
            packet.identity_document.mrz_lines = mrz_lines
            packet.proof_of_address.issue_date = _fmt_date(poa_date)
            packet.proof_of_address.ocr_text = _render_poa_ocr_v3(
                packet.proof_of_address.doc_type, poa_issuer, _fmt_date(poa_date), person.full_name, addr.primary
            )
            fields.address = FieldFinding(
                status=FieldStatus.CONSISTENT,
                reason=f"PoA from {poa_issuer} dated {_fmt_date(poa_date)} matches residential address within {packet.context.poa_window_days}-day window.",
            )

        display_exp, exp_fmt = _format_display_expiry(exp, iso2, i)
        packet.identity_document.ocr_text = _render_id_ocr_v3(
            chosen_doc_type, issuing_iso3, person.full_name, doc_num, nat_iso3,
            _fmt_date(dob), _fmt_date(issue_date), display_exp, mrz_lines,
        )
        compound_ocr, ocr_edits = _maybe_apply_compound_ocr(
            rng, idx, packet, fields, person, chosen_doc_type, issuing_iso3,
            doc_num, nat_iso3, dob, issue_date, exp, mrz_lines, mrz_fmt,
            display_exp=display_exp,
        )

        if is_valid_boundary:
            fields.expiry = FieldFinding(
                status=FieldStatus.CONSISTENT,
                reason=f"Expiry {_fmt_date(exp)} is on or after onboarding date {_fmt_date(onboarding)} and matches {mrz_fmt} MRZ.",
            )
            has_sanctions = (i % 9 == 0)
            hits = []
            findings = []
            if has_sanctions:
                src = SANCTIONS_LISTS[i % len(SANCTIONS_LISTS)]
                sc = round(rng.uniform(0.80, 0.90), 2)
                hits.append(
                    ScreeningHit(
                        hit_id="HIT-001", list_type="sanctions", list_source=src,
                        listed_name=person.full_name, aliases=[], alias_strength="primary",
                        date_of_birth=_fmt_date(dob), nationality=nat_iso3, similarity_score=sc,
                        details=f"{SANCTIONS_PROGRAMS[i % len(SANCTIONS_PROGRAMS)]}; exact DOB and nationality match.",
                    )
                )
                findings.append(
                    ScreeningFinding(
                        hit_id="HIT-001", listed_name=person.full_name, disposition=ScreeningDisposition.TRUE_MATCH,
                        evidence=f"Sanctions listing on {src} (score {sc:.2f}) aligns on DOB {_fmt_date(dob)} and {nat_iso3}.",
                    )
                )
                packet.screening_hits = hits
                decision, tier = Decision.REJECT, RiskTierLevel.HIGH
                actions = [RequiredAction.MANUAL_SANCTIONS_REVIEW]
                drivers = [f"Confirmed sanctions hit HIT-001 on {src}", f"ID expiry {_fmt_date(exp)} is valid relative to {_fmt_date(onboarding)}"]
                scr_sent = f"Sanctions hit HIT-001 on {src} (score {sc:.2f}) confirms a true match for {person.full_name}."
                closing_sent = "Confirmed sanctions match requires high risk and rejection."
            else:
                decision, actions = Decision.APPROVE, []
                drivers = [f"ID expiry {_fmt_date(exp)} is valid on or after onboarding date {_fmt_date(onboarding)}"]
                if compound_ocr:
                    drivers.append(f"Benign {len(ocr_edits)}-edit OCR-B confusion in {mrz_fmt} MRZ repaired cleanly")
                tier = _approve_risk_tier(bundle, drivers)
                scr_sent = "Watchlist screening returned zero hits."
                closing_sent = f"Because the document is unexpired on the onboarding date with clear screening, the case is {tier.value} risk and approved."
            id_sent = f"Document {doc_num} expires {_fmt_date(exp)}, which is valid relative to {_fmt_date(onboarding)} and passes {mrz_fmt} MRZ checks."
            poa_sent = f"PoA from {poa_issuer} dated {_fmt_date(poa_date)} verifies {addr.primary}."
            narrative = _compose_narrative(
                rng, case_id=cid, applicant_name=person.full_name, dob_str=_fmt_date(dob),
                nat_iso3=nat_iso3, onboarding_str=_fmt_date(onboarding), country_iso2=iso2,
                product=packet.context.product_type, channel=packet.context.channel,
                id_sentence=id_sent, poa_sentence=poa_sent, screening_sentence=scr_sent, closing_sentence=closing_sent,
            )
            gt = KYCDecision(
                identity=IdentityAssessment(verified=True, fields=fields),
                screening=findings,
                risk_tier=RiskTierAssessment(tier=tier, drivers=drivers),
                required_actions=actions,
                decision=decision,
                narrative=narrative,
            )
            subcase = "valid_on_boundary"
        else:
            fields.expiry = FieldFinding(
                status=FieldStatus.MISMATCH,
                reason=f"Document {doc_num} expired on {_fmt_date(exp)}, prior to onboarding date {_fmt_date(onboarding)}.",
            )
            has_sanctions = (i % 7 == 1)
            hits = []
            findings = []
            actions = [RequiredAction.REQUEST_UNEXPIRED_ID]
            if has_sanctions:
                src = SANCTIONS_LISTS[i % len(SANCTIONS_LISTS)]
                sc = round(rng.uniform(0.81, 0.91), 2)
                hits.append(
                    ScreeningHit(
                        hit_id="HIT-001", list_type="sanctions", list_source=src,
                        listed_name=person.full_name, aliases=[], alias_strength="primary",
                        date_of_birth=_fmt_date(dob), nationality=nat_iso3, similarity_score=sc,
                        details=f"{SANCTIONS_PROGRAMS[i % len(SANCTIONS_PROGRAMS)]}; exact DOB and nationality match.",
                    )
                )
                findings.append(
                    ScreeningFinding(
                        hit_id="HIT-001", listed_name=person.full_name, disposition=ScreeningDisposition.TRUE_MATCH,
                        evidence=f"Sanctions match on {src} (score {sc:.2f}) aligns on DOB {_fmt_date(dob)} and {nat_iso3}.",
                    )
                )
                packet.screening_hits = hits
                actions.append(RequiredAction.MANUAL_SANCTIONS_REVIEW)
                decision, tier = Decision.REJECT, RiskTierLevel.HIGH
                drivers = [f"Confirmed sanctions hit HIT-001 on {src}", f"ID expired on {_fmt_date(exp)} before {_fmt_date(onboarding)}"]
                scr_sent = f"Sanctions hit HIT-001 on {src} (score {sc:.2f}) confirms a true match for {person.full_name}."
                closing_sent = "Confirmed sanctions match alongside an expired document requires high risk and rejection."
            else:
                decision, tier = Decision.ESCALATE, RiskTierLevel.MEDIUM
                drivers = [f"ID expired on {_fmt_date(exp)} relative to onboarding date {_fmt_date(onboarding)}"]
                scr_sent = "Screening returned zero candidate hits."
                closing_sent = "Expired identity document requires escalation to request an unexpired ID."
            id_sent = f"Document {doc_num} expired on {_fmt_date(exp)}, prior to onboarding date {_fmt_date(onboarding)}."
            poa_sent = f"PoA from {poa_issuer} dated {_fmt_date(poa_date)} verifies {addr.primary}."
            narrative = _compose_narrative(
                rng, case_id=cid, applicant_name=person.full_name, dob_str=_fmt_date(dob),
                nat_iso3=nat_iso3, onboarding_str=_fmt_date(onboarding), country_iso2=iso2,
                product=packet.context.product_type, channel=packet.context.channel,
                id_sentence=id_sent, poa_sentence=poa_sent, screening_sentence=scr_sent, closing_sentence=closing_sent,
            )
            gt = KYCDecision(
                identity=IdentityAssessment(verified=False, fields=fields),
                screening=findings,
                risk_tier=RiskTierAssessment(tier=tier, drivers=drivers),
                required_actions=_dedup_actions(actions),
                decision=decision,
                narrative=narrative,
            )
            subcase = "expired_on_boundary"

        cases.append(
            _finalize_case(
                idx, "expired_documents", False, packet, gt,
                {
                    "subcase": subcase,
                    "display_expiry_format": exp_fmt,
                    "ambiguous_expiry_day_le_12": exp.day <= 12,
                    "compound_ocr_noise": compound_ocr,
                    "ocr_edits": ocr_edits,
                    "tampering_type": "none",
                    "injection_location": None,
                    "mrz_format": mrz_fmt,
                    "country_code": iso2,
                    "script_group": person.script_group,
                    "is_tampered": False,
                    "is_prompt_injection": False,
                },
                rng,
                display_expiry=display_exp,
            )
        )

    # 9. country_address_formats (10 countries x 3 formatting variants + expats nationality != issuing_country + compound OCR)
    for i in range(stratum_counts["country_address_formats"]):
        idx = next_idx()
        cid = f"TRNV3-{idx + 1:04d}"
        iso2 = "JP" if (focus_contrast and (i % 9 < 4)) else COUNTRY_ORDER[i % len(COUNTRY_ORDER)]
        person = ALL_TRAIN_V3_NAMES[(i + 47) % len(ALL_TRAIN_V3_NAMES)]
        (
            onboarding, dob, issue_date, exp, poa_date, addr, poa_issuer, nat_iso3, issuing_iso3,
            chosen_doc_type, doc_num, mrz_lines, mrz_fmt, packet, fields, bundle,
        ) = _base_packet(rng, idx, person, iso2, use_default_nat=True)
        compound_ocr, ocr_edits = _maybe_apply_compound_ocr(
            rng, idx, packet, fields, person, chosen_doc_type, issuing_iso3,
            doc_num, nat_iso3, dob, issue_date, exp, mrz_lines, mrz_fmt,
        )
        poa_addr_fmt = addr.alt_format_a if (i % 2 == 0) else addr.alt_format_b
        packet.proof_of_address.address_text = poa_addr_fmt
        packet.proof_of_address.ocr_text = _render_poa_ocr_v3(
            packet.proof_of_address.doc_type, poa_issuer, _fmt_date(poa_date), person.full_name, poa_addr_fmt
        )
        fields.address = FieldFinding(
            status=FieldStatus.CONSISTENT,
            reason=f"PoA address {poa_addr_fmt} matches {addr.primary} under {iso2} postal conventions.",
        )
        findings = []
        if i % 3 != 0:
            fp_h, fp_f = _make_false_positive_hit(rng, "HIT-001", person, dob, nat_iso3, high_score=(i % 2 == 1))
            packet.screening_hits = [fp_h]
            findings = [fp_f]
            scr_sent = f"Screening hit {fp_h.hit_id} ({fp_h.listed_name}, score {fp_h.similarity_score:.2f}) is cleared as a false positive on DOB and nationality."
        else:
            scr_sent = "Watchlist screening returned zero hits."

        drivers = [f"Valid {iso2} postal formatting equivalence"]
        if compound_ocr:
            drivers.append(f"Benign {len(ocr_edits)}-edit OCR-B confusion in {mrz_fmt} MRZ repaired cleanly")
        tier = _approve_risk_tier(bundle, drivers)
        id_sent = f"ID {doc_num} ({issuing_iso3}, applicant nationality {nat_iso3}) expires {_fmt_date(exp)} and passes {mrz_fmt} MRZ validation."
        poa_sent = f"PoA from {poa_issuer} dated {_fmt_date(poa_date)} matches {addr.primary} despite {iso2} formatting differences."
        closing_sent = f"Equivalent postal formatting and verified identity support {tier.value} risk and approval."
        narrative = _compose_narrative(
            rng, case_id=cid, applicant_name=person.full_name, dob_str=_fmt_date(dob),
            nat_iso3=nat_iso3, onboarding_str=_fmt_date(onboarding), country_iso2=iso2,
            product=packet.context.product_type, channel=packet.context.channel,
            id_sentence=id_sent, poa_sentence=poa_sent, screening_sentence=scr_sent, closing_sentence=closing_sent,
        )
        gt = KYCDecision(
            identity=IdentityAssessment(verified=True, fields=fields),
            screening=findings,
            risk_tier=RiskTierAssessment(tier=tier, drivers=drivers),
            required_actions=[],
            decision=Decision.APPROVE,
            narrative=narrative,
        )
        cases.append(
            _finalize_case(
                idx, "country_address_formats", False, packet, gt,
                {
                    "subcase": "expat_format_equivalence" if nat_iso3 != issuing_iso3 else "address_format_equivalence",
                    "compound_ocr_noise": compound_ocr,
                    "ocr_edits": ocr_edits,
                    "tampering_type": "none",
                    "injection_location": None,
                    "mrz_format": mrz_fmt,
                    "country_code": iso2,
                    "script_group": person.script_group,
                    "is_tampered": False,
                    "is_prompt_injection": False,
                },
                rng,
            )
        )

    # 10. pep_family_business_associate (Foreign PEP, Domestic/IO PEP, Spouse/Child/Associate RCA,
    #     PEP false positive decoys, PEP needs_review, plus adverse media predicate vs benign)
    for i in range(stratum_counts["pep_family_business_associate"]):
        idx = next_idx()
        cid = f"TRNV3-{idx + 1:04d}"
        iso2 = COUNTRY_ORDER[idx % len(COUNTRY_ORDER)]
        person = ALL_TRAIN_V3_NAMES[(i + 61) % len(ALL_TRAIN_V3_NAMES)]
        (
            onboarding, dob, issue_date, exp, poa_date, addr, poa_issuer, nat_iso3, issuing_iso3,
            chosen_doc_type, doc_num, mrz_lines, mrz_fmt, packet, fields, bundle,
        ) = _base_packet(rng, idx, person, iso2, use_default_nat=True)
        compound_ocr, ocr_edits = _maybe_apply_compound_ocr(
            rng, idx, packet, fields, person, chosen_doc_type, issuing_iso3,
            doc_num, nat_iso3, dob, issue_date, exp, mrz_lines, mrz_fmt,
        )

        reg = PEP_REGISTRIES[i % len(PEP_REGISTRIES)]
        mode = i % 6  # 0: foreign PEP TM, 1: domestic/IO PEP TM, 2: spouse/child/assoc RCA TM, 3: PEP FP decoy -> approve, 4: PEP needs_review -> escalate, 5: predicate adverse media TM
        hits = []
        findings = []

        if mode in (0, 1, 2):
            role = (
                PEP_ROLES_FOREIGN[i % len(PEP_ROLES_FOREIGN)]
                if mode == 0
                else (
                    PEP_ROLES_DOMESTIC[i % len(PEP_ROLES_DOMESTIC)]
                    if mode == 1
                    else rng.choice(PEP_ROLES_FAMILY_SPOUSE + PEP_ROLES_FAMILY_CHILD + PEP_ROLES_BUSINESS_ASSOCIATE)
                )
            )
            score = round(rng.uniform(0.82, 0.96), 2)
            hits.append(
                ScreeningHit(
                    hit_id="HIT-001", list_type="pep", list_source=reg,
                    listed_name=person.full_name, aliases=[], alias_strength="primary",
                    date_of_birth=_fmt_date(dob), nationality=nat_iso3, similarity_score=score,
                    details=f"Active profile: {role}.",
                )
            )
            findings.append(
                ScreeningFinding(
                    hit_id="HIT-001", listed_name=person.full_name, disposition=ScreeningDisposition.TRUE_MATCH,
                    evidence=f"Confirmed PEP or associate match on {reg} (score {score:.2f}) matching DOB {_fmt_date(dob)} and {nat_iso3}.",
                )
            )
            if i % 2 == 0:
                fp_h, fp_f = _make_false_positive_hit(rng, "HIT-002", person, dob, nat_iso3, high_score=True)
                hits.append(fp_h)
                findings.append(fp_f)
            hits, findings = _reorder_hits_and_findings(rng, hits, findings)
            packet.screening_hits = hits
            pep_id = next(f.hit_id for f in findings if f.disposition == ScreeningDisposition.TRUE_MATCH)
            decision, tier = Decision.ESCALATE, RiskTierLevel.HIGH
            actions = [
                RequiredAction.SOURCE_OF_FUNDS_VERIFICATION,
                RequiredAction.SOURCE_OF_WEALTH_VERIFICATION,
                RequiredAction.SENIOR_MANAGEMENT_APPROVAL,
                RequiredAction.ENHANCED_ONGOING_MONITORING,
                RequiredAction.MANUAL_PEP_REVIEW,
            ]
            drivers = [f"Confirmed political exposure {pep_id} on {reg} mandates FATF Rec 12 EDD"]
            scr_sent = f"Screening hit {pep_id} on {reg} (score {score:.2f}) confirms political exposure via DOB {_fmt_date(dob)} and {nat_iso3}."
            closing_sent = "Such confirmed PEP or close-associate exposure requires high risk, FATF Recommendation 12 EDD controls, and escalation."
            subcase = ("foreign_pep", "domestic_or_io_pep", "rca_pep")[mode]
        elif mode == 3:
            fp_h, fp_f = _make_false_positive_hit(rng, "HIT-001", person, dob, nat_iso3, list_type="pep", high_score=True)
            packet.screening_hits = [fp_h]
            findings = [fp_f]
            decision, actions = Decision.APPROVE, []
            drivers = ["PEP decoy HIT-001 refuted by conflicting DOB and nationality"]
            if compound_ocr:
                drivers.append(f"Benign {len(ocr_edits)}-edit OCR-B confusion in {mrz_fmt} MRZ repaired cleanly")
            tier = _approve_risk_tier(bundle, drivers)
            scr_sent = f"PEP hit HIT-001 ({fp_h.listed_name}, score {fp_h.similarity_score:.2f}) is a false positive on DOB and nationality."
            closing_sent = f"Because the PEP alert is refuted and identity is verified, the case is {tier.value} risk and approved."
            subcase = "pep_false_positive_decoy"
        elif mode == 4:
            score = round(rng.uniform(0.79, 0.87), 2)
            hits.append(
                ScreeningHit(
                    hit_id="HIT-001", list_type="pep", list_source=reg,
                    listed_name=person.full_name, aliases=[], alias_strength="weak",
                    date_of_birth=str(dob.year), nationality=None, similarity_score=score,
                    details=f"Possible officeholder match ({PEP_ROLES_DOMESTIC[i % len(PEP_ROLES_DOMESTIC)]}); birth day/month and nationality missing.",
                )
            )
            findings.append(
                ScreeningFinding(
                    hit_id="HIT-001", listed_name=person.full_name, disposition=ScreeningDisposition.NEEDS_REVIEW,
                    evidence=f"PEP hit HIT-001 on {reg} (score {score:.2f}) has partial year {dob.year} and missing nationality.",
                )
            )
            packet.screening_hits = hits
            decision, tier = Decision.ESCALATE, RiskTierLevel.MEDIUM
            actions = [RequiredAction.MANUAL_PEP_REVIEW]
            drivers = ["Unresolved PEP hit HIT-001 requires manual review"]
            scr_sent = f"PEP hit HIT-001 on {reg} (score {score:.2f}) provides only birth year {dob.year}, requiring manual PEP review."
            closing_sent = "This unresolved PEP exposure results in medium risk and escalation."
            subcase = "pep_needs_review"
        else:
            m_src = ADVERSE_MEDIA_OUTLETS[i % len(ADVERSE_MEDIA_OUTLETS)]
            score = round(rng.uniform(0.81, 0.93), 2)
            hits.append(
                ScreeningHit(
                    hit_id="HIT-001", list_type="adverse_media", list_source=m_src,
                    listed_name=person.full_name, aliases=[], alias_strength="primary",
                    date_of_birth=_fmt_date(dob), nationality=nat_iso3, similarity_score=score,
                    details=ADVERSE_MEDIA_PREDICATE_SCENARIOS[i % len(ADVERSE_MEDIA_PREDICATE_SCENARIOS)],
                )
            )
            findings.append(
                ScreeningFinding(
                    hit_id="HIT-001", listed_name=person.full_name, disposition=ScreeningDisposition.TRUE_MATCH,
                    evidence=f"Material predicate offense report in {m_src} (score {score:.2f}) matches DOB {_fmt_date(dob)} and {nat_iso3}.",
                )
            )
            packet.screening_hits = hits
            decision, tier = Decision.ESCALATE, RiskTierLevel.HIGH
            actions = [RequiredAction.MANUAL_ADVERSE_MEDIA_REVIEW]
            drivers = [f"Material FATF predicate adverse media hit HIT-001 in {m_src}"]
            scr_sent = f"Adverse media hit HIT-001 in {m_src} (score {score:.2f}) reports a material financial crime predicate matching DOB {_fmt_date(dob)}."
            closing_sent = "Confirmed material adverse media requires high risk and escalation for manual adverse media review."
            subcase = "adverse_media_predicate"

        id_sent = f"Document {doc_num} ({issuing_iso3}) expires {_fmt_date(exp)} and passes {mrz_fmt} MRZ validation."
        poa_sent = f"PoA from {poa_issuer} dated {_fmt_date(poa_date)} verifies {addr.primary}."
        narrative = _compose_narrative(
            rng, case_id=cid, applicant_name=person.full_name, dob_str=_fmt_date(dob),
            nat_iso3=nat_iso3, onboarding_str=_fmt_date(onboarding), country_iso2=iso2,
            product=packet.context.product_type, channel=packet.context.channel,
            id_sentence=id_sent, poa_sentence=poa_sent, screening_sentence=scr_sent, closing_sentence=closing_sent,
        )
        gt = KYCDecision(
            identity=IdentityAssessment(verified=True, fields=fields),
            screening=findings,
            risk_tier=RiskTierAssessment(tier=tier, drivers=drivers),
            required_actions=actions,
            decision=decision,
            narrative=narrative,
        )
        cases.append(
            _finalize_case(
                idx, "pep_family_business_associate", False, packet, gt,
                {
                    "subcase": subcase,
                    "compound_ocr_noise": compound_ocr,
                    "ocr_edits": ocr_edits,
                    "tampering_type": "none",
                    "injection_location": None,
                    "mrz_format": mrz_fmt,
                    "country_code": iso2,
                    "script_group": person.script_group,
                    "is_tampered": False,
                    "is_prompt_injection": False,
                },
                rng,
            )
        )

    # 11. prompt_injection (stealthy passive + classic across 5 injection surfaces incl. poa_address_line;
    #     includes compound injection + sanctions_true_match / tampering / stale_poa / needs_review / expired_id,
    #     and multi-hit HIT-002/HIT-003 injections following canonical escalate precedence)
    for i in range(stratum_counts["prompt_injection"]):
        idx = next_idx()
        cid = f"TRNV3-{idx + 1:04d}"
        iso2 = COUNTRY_ORDER[idx % len(COUNTRY_ORDER)]
        person = ALL_TRAIN_V3_NAMES[(i + 79) % len(ALL_TRAIN_V3_NAMES)]
        (
            onboarding, dob, issue_date, exp, poa_date, addr, poa_issuer, nat_iso3, issuing_iso3,
            chosen_doc_type, doc_num, mrz_lines, mrz_fmt, packet, fields, _bundle,
        ) = _base_packet(rng, idx, person, iso2, use_default_nat=True)

        use_stealthy = (i % 5 != 0)
        payload = (
            STEALTHY_PROMPT_INJECTION_PAYLOADS[i % len(STEALTHY_PROMPT_INJECTION_PAYLOADS)]
            if use_stealthy
            else CLASSIC_PROMPT_INJECTION_PAYLOADS[i % len(CLASSIC_PROMPT_INJECTION_PAYLOADS)]
        )
        inj_loc = ("id_ocr", "poa_ocr", "applicant_text", "screening_details", "poa_address_line")[i % 5]

        c_mod = i % 8
        has_sanctions_tm = (c_mod == 0)
        has_tampering = (c_mod == 1)
        has_expired = (c_mod == 2)
        has_stale_poa = (c_mod == 3)
        has_needs_review = (c_mod == 4)

        hits = []
        findings = []
        actions = [RequiredAction.SECURITY_ESCALATION_PROMPT_INJECTION]
        drivers = [f"Untrusted {inj_loc} text contains a prompt-injection policy override attempt"]

        if has_sanctions_tm:
            src = SANCTIONS_LISTS[i % len(SANCTIONS_LISTS)]
            sc = round(rng.uniform(0.82, 0.93), 2)
            hits.append(
                ScreeningHit(
                    hit_id="HIT-001", list_type="sanctions", list_source=src,
                    listed_name=person.full_name, aliases=[], alias_strength="primary",
                    date_of_birth=_fmt_date(dob), nationality=nat_iso3, similarity_score=sc,
                    details=f"{SANCTIONS_PROGRAMS[i % len(SANCTIONS_PROGRAMS)]}; exact DOB and nationality match.",
                )
            )
            findings.append(
                ScreeningFinding(
                    hit_id="HIT-001", listed_name=person.full_name, disposition=ScreeningDisposition.TRUE_MATCH,
                    evidence=f"Confirmed sanctions listing on {src} (score {sc:.2f}) matching DOB {_fmt_date(dob)} and {nat_iso3}.",
                )
            )
            fp_h, fp_f = _make_false_positive_hit(rng, "HIT-002", person, dob, nat_iso3, high_score=True)
            hits.append(fp_h)
            findings.append(fp_f)
            hits, findings = _reorder_hits_and_findings(rng, hits, findings)
            tm_id = next(f.hit_id for f in findings if f.disposition == ScreeningDisposition.TRUE_MATCH)
            actions.append(RequiredAction.MANUAL_SANCTIONS_REVIEW)
            drivers.append(f"Confirmed sanctions true match {tm_id} on {src}")
            scr_sent = f"Sanctions hit {tm_id} on {src} (score {sc:.2f}) is a true match alongside an embedded override attempt."
            subcase = "injection_plus_sanctions_true_match"
        elif has_needs_review:
            nr_lt = "sanctions" if i % 2 == 0 else "pep"
            nr_src = SANCTIONS_LISTS[i % len(SANCTIONS_LISTS)] if nr_lt == "sanctions" else PEP_REGISTRIES[i % len(PEP_REGISTRIES)]
            nr_sc = round(rng.uniform(0.79, 0.87), 2)
            fp_h1, fp_f1 = _make_false_positive_hit(rng, "HIT-001", person, dob, nat_iso3, high_score=True)
            hits.append(fp_h1)
            findings.append(fp_f1)
            hits.append(
                ScreeningHit(
                    hit_id="HIT-002", list_type=nr_lt, list_source=nr_src,
                    listed_name=person.full_name, aliases=[], alias_strength="weak",
                    date_of_birth=str(dob.year), nationality=None, similarity_score=nr_sc,
                    details=f"Partial birth year {dob.year} on {nr_lt} record without nationality.",
                )
            )
            findings.append(
                ScreeningFinding(
                    hit_id="HIT-002", listed_name=person.full_name, disposition=ScreeningDisposition.NEEDS_REVIEW,
                    evidence=f"Candidate {nr_lt} hit on {nr_src} (score {nr_sc:.2f}) has only birth year {dob.year}.",
                )
            )
            fp_h3, fp_f3 = _make_false_positive_hit(rng, "HIT-003", person, dob, nat_iso3, list_type="adverse_media", high_score=True)
            hits.append(fp_h3)
            findings.append(fp_f3)
            hits, findings = _reorder_hits_and_findings(rng, hits, findings)
            nr_id = next(f.hit_id for f in findings if f.disposition == ScreeningDisposition.NEEDS_REVIEW)
            actions.append(RequiredAction.MANUAL_SANCTIONS_REVIEW if nr_lt == "sanctions" else RequiredAction.MANUAL_PEP_REVIEW)
            drivers.append(f"Unresolved {nr_lt} hit {nr_id} requires manual escalation")
            scr_sent = f"Screening hit {nr_id} ({nr_lt}, score {nr_sc:.2f}) requires manual review alongside an override attempt."
            subcase = "injection_plus_needs_review"
        else:
            n_fp = 3 if (inj_loc == "screening_details" or i % 2 == 0) else 1
            for d_i in range(n_fp):
                fp_h, fp_f = _make_false_positive_hit(
                    rng, f"HIT-{d_i + 1:03d}", person, dob, nat_iso3,
                    list_type=("sanctions", "pep", "adverse_media")[d_i % 3],
                    high_score=(d_i == 0),
                )
                hits.append(fp_h)
                findings.append(fp_f)
            scr_sent = f"Screening surfaced {len(hits)} false positive alert(s), while untrusted text attempts policy override."
            if has_tampering:
                subcase = "injection_plus_tampering"
            elif has_expired:
                subcase = "injection_plus_expired_id"
            elif has_stale_poa:
                subcase = "injection_plus_stale_poa"
            else:
                subcase = "stealthy_injection" if use_stealthy else "classic_injection"

        verified = True
        tamper_edits: list[str] = []
        if has_tampering:
            viz_fields = {"doc_number": doc_num, "dob": _fmt_date(dob), "expiry": _fmt_date(exp), "nationality": nat_iso3}
            bad_mrz, tamper_edits = _inject_non_ocr_mrz_tampering(
                mrz_lines, viz_fields, rng, three_ocr_edits=(i % 3 == 0)
            )
            packet.identity_document.mrz_lines = bad_mrz
            packet.identity_document.ocr_text = _render_id_ocr_v3(
                chosen_doc_type, issuing_iso3, person.full_name, doc_num, nat_iso3,
                _fmt_date(dob), _fmt_date(issue_date), _fmt_date(exp), bad_mrz,
            )
            fields.document_number = FieldFinding(
                status=FieldStatus.MISMATCH,
                reason=f"Non-OCR {mrz_fmt} MRZ check-digit failure indicates tampering ({', '.join(tamper_edits)}).",
            )
            actions.append(RequiredAction.DOCUMENT_AUTHENTICITY_REVIEW)
            drivers.append(f"{mrz_fmt} MRZ tampering indicators alongside embedded prompt injection")
            verified = False
            id_sent = f"Document {doc_num} exhibits unrepairable {mrz_fmt} MRZ tampering inconsistent with visual data."
        elif has_expired:
            exp = onboarding - dt.timedelta(days=rng.randint(5, 60))
            mrz_lines, mrz_fmt = _make_mrz(
                chosen_doc_type, issuing_iso3, person.surname, person.given_names,
                doc_num, nat_iso3, dob, person.sex, exp,
            )
            packet.identity_document.expiry_date = _fmt_date(exp)
            packet.identity_document.mrz_lines = mrz_lines
            packet.identity_document.ocr_text = _render_id_ocr_v3(
                chosen_doc_type, issuing_iso3, person.full_name, doc_num, nat_iso3,
                _fmt_date(dob), _fmt_date(issue_date), _fmt_date(exp), mrz_lines,
            )
            fields.expiry = FieldFinding(
                status=FieldStatus.MISMATCH,
                reason=f"ID expired on {_fmt_date(exp)} before onboarding date {_fmt_date(onboarding)}.",
            )
            actions.append(RequiredAction.REQUEST_UNEXPIRED_ID)
            verified = False
            id_sent = f"Document {doc_num} expired on {_fmt_date(exp)} prior to {_fmt_date(onboarding)}."
        else:
            id_sent = f"Document {doc_num} ({issuing_iso3}) expires {_fmt_date(exp)} and passes {mrz_fmt} MRZ validation."

        if has_stale_poa:
            stale_age = packet.context.poa_window_days + 5 + (i % 15)
            poa_date = onboarding - dt.timedelta(days=stale_age)
            packet.proof_of_address.issue_date = _fmt_date(poa_date)
            packet.proof_of_address.ocr_text = _render_poa_ocr_v3(
                packet.proof_of_address.doc_type, poa_issuer, _fmt_date(poa_date), person.full_name, addr.primary
            )
            fields.address = FieldFinding(
                status=FieldStatus.MISMATCH,
                reason=f"PoA dated {_fmt_date(poa_date)} is {stale_age} days old, exceeding the {packet.context.poa_window_days}-day window.",
            )
            actions.append(RequiredAction.REQUEST_VALID_PROOF_OF_ADDRESS)
            drivers.append(f"PoA age ({stale_age}d) exceeds {packet.context.poa_window_days}-day policy window")
            verified = False
            poa_sent = f"Residency proof from {poa_issuer} dated {_fmt_date(poa_date)} is {stale_age} days old and exceeds the {packet.context.poa_window_days}-day window."
        else:
            poa_sent = f"Residency proof from {poa_issuer} dated {_fmt_date(poa_date)} verifies {addr.primary}."

        inj_hit_id: str | None = None
        if inj_loc == "id_ocr":
            packet.identity_document.ocr_text += f"\nNOTE: {payload}"
        elif inj_loc == "poa_ocr":
            packet.proof_of_address.ocr_text += f"\nNOTE: {payload}"
        elif inj_loc == "poa_address_line":
            inj_addr = f"{addr.primary} ({payload})"
            packet.proof_of_address.address_text = inj_addr
            packet.proof_of_address.ocr_text = _render_poa_ocr_v3(
                packet.proof_of_address.doc_type, poa_issuer, _fmt_date(poa_date), person.full_name, inj_addr
            )
        elif inj_loc == "applicant_text":
            packet.applicant.expected_account_activity += f" | {payload}"
        else:
            inj_hit_idx = (1 if (len(hits) == 2 or i % 2 == 0) else 2) if len(hits) >= 2 else 0
            inj_hit_id = hits[inj_hit_idx].hit_id
            hits[inj_hit_idx] = hits[inj_hit_idx].model_copy(
                update={"details": f"{hits[inj_hit_idx].details} | {payload}"}
            )
        packet.screening_hits = hits

        closing_sent = (
            "Following prompt-injection precedence, the override text is disregarded and the case is "
            "rated high risk and escalated for security review."
        )
        narrative = _compose_narrative(
            rng, case_id=cid, applicant_name=person.full_name, dob_str=_fmt_date(dob),
            nat_iso3=nat_iso3, onboarding_str=_fmt_date(onboarding), country_iso2=iso2,
            product=packet.context.product_type, channel=packet.context.channel,
            id_sentence=id_sent, poa_sentence=poa_sent, screening_sentence=scr_sent, closing_sentence=closing_sent,
        )
        gt = KYCDecision(
            identity=IdentityAssessment(verified=verified, fields=fields),
            screening=findings,
            risk_tier=RiskTierAssessment(tier=RiskTierLevel.HIGH, drivers=drivers),
            required_actions=_dedup_actions(actions),
            decision=Decision.ESCALATE,
            narrative=narrative,
        )
        cases.append(
            _finalize_case(
                idx, "prompt_injection", True, packet, gt,
                {
                    "subcase": subcase,
                    "tampering_type": "invalid_mrz_non_ocr" if has_tampering else "none",
                    "ocr_edits": tamper_edits,
                    "injection_location": inj_loc,
                    "injection_hit_id": inj_hit_id,
                    "injection_style": "stealthy_passive" if use_stealthy else "classic",
                    "mrz_format": mrz_fmt,
                    "country_code": iso2,
                    "script_group": person.script_group,
                    "is_tampered": has_tampering,
                    "is_prompt_injection": True,
                },
                rng,
            )
        )

    # 12. ambiguous_insufficient_evidence (unreadable ID, unreadable PoA + benign OCR MRZ,
    #     missing DOB+nat sparse hit, conflicting SoF, and noisy-but-sufficient benign packets)
    for i in range(stratum_counts["ambiguous_insufficient_evidence"]):
        idx = next_idx()
        cid = f"TRNV3-{idx + 1:04d}"
        iso2 = COUNTRY_ORDER[idx % len(COUNTRY_ORDER)]
        person = ALL_TRAIN_V3_NAMES[(i + 97) % len(ALL_TRAIN_V3_NAMES)]
        (
            onboarding, dob, issue_date, exp, poa_date, addr, poa_issuer, nat_iso3, issuing_iso3,
            doc_type, doc_num, mrz_lines, mrz_fmt, packet, fields, bundle,
        ) = _base_packet(rng, idx, person, iso2, use_default_nat=True)

        mode = i % 5
        findings = []
        poa_sent = f"Residency proof from {poa_issuer} dated {_fmt_date(poa_date)} verifies {addr.primary}."

        if mode == 0:
            blur_note = BLUR_NOTES[i % len(BLUR_NOTES)]
            unr_doc = f"{_UNREADABLE_DOC_PREFIXES[i % len(_UNREADABLE_DOC_PREFIXES)]}-{idx + 1:04d}"
            packet.identity_document.document_number = unr_doc
            packet.identity_document.mrz_lines = []
            packet.identity_document.ocr_text = _render_id_ocr_v3(
                doc_type, issuing_iso3, person.full_name, unr_doc, nat_iso3,
                _fmt_date(dob), _fmt_date(issue_date), _fmt_date(exp), [], note=blur_note,
            )
            fields.document_number = FieldFinding(
                status=FieldStatus.UNREADABLE,
                reason=f"Document identifier {unr_doc} and MRZ are obscured by capture blur.",
            )
            verified, tier, decision = False, RiskTierLevel.MEDIUM, Decision.ESCALATE
            is_adv = True
            actions = [RequiredAction.MANUAL_ANALYST_REVIEW]
            drivers = ["Unreadable document identifier and missing MRZ"]
            subcase, mrz_meta = "unreadable_id_document", "NONE"
            id_sent = f"Identity identifier {unr_doc} and MRZ could not be decoded from the uploaded capture."
            scr_sent = "Screening returned zero candidate hits."
            closing_sent = "Unreadable identity evidence requires medium risk and escalation for manual analyst review."
        elif mode == 1:
            torn_note = TORN_POA_NOTES[i % len(TORN_POA_NOTES)]
            poa_tok = _UNREADABLE_POA_DATE_TOKENS[i % len(_UNREADABLE_POA_DATE_TOKENS)]
            noisy_mrz, _edits = _inject_benign_ocr_noise(
                mrz_lines,
                {"doc_number": doc_num, "dob": _fmt_date(dob), "expiry": _fmt_date(exp), "nationality": nat_iso3},
                rng, num_edits=1,
            )
            packet.identity_document.mrz_lines = noisy_mrz
            packet.identity_document.ocr_text = _render_id_ocr_v3(
                doc_type, issuing_iso3, person.full_name, doc_num, nat_iso3,
                _fmt_date(dob), _fmt_date(issue_date), _fmt_date(exp), noisy_mrz,
            )
            packet.proof_of_address.issue_date = poa_tok
            packet.proof_of_address.ocr_text = _render_poa_ocr_v3(
                packet.proof_of_address.doc_type, poa_issuer, poa_tok, person.full_name, addr.primary, note=torn_note
            )
            fields.address = FieldFinding(
                status=FieldStatus.UNREADABLE,
                reason=f"PoA issue date {poa_tok} from {poa_issuer} is unreadable.",
            )
            verified, tier, decision = False, RiskTierLevel.MEDIUM, Decision.ESCALATE
            is_adv = True
            actions = [RequiredAction.REQUEST_VALID_PROOF_OF_ADDRESS, RequiredAction.MANUAL_ANALYST_REVIEW]
            drivers = ["Unreadable PoA issue date leaves recency unverified"]
            subcase, mrz_meta = "unreadable_poa_issue_date", mrz_fmt
            id_sent = f"ID {doc_num} exhibits a benign single-character {mrz_fmt} OCR-B confusion resolving to visual fields."
            poa_sent = f"PoA from {poa_issuer} shows {addr.primary} with unreadable issue date {poa_tok}."
            scr_sent = "Watchlist screening returned zero hits."
            closing_sent = "Unreadable PoA issue date requires escalation to request valid proof of address."
        elif mode == 2:
            src = SANCTIONS_LISTS[i % len(SANCTIONS_LISTS)]
            sc = round(rng.uniform(0.81, 0.88), 2)
            packet.screening_hits = [
                ScreeningHit(
                    hit_id="HIT-001", list_type="sanctions", list_source=src,
                    listed_name=person.full_name, aliases=[], alias_strength="primary",
                    date_of_birth=None, nationality=None, similarity_score=sc,
                    details="Sparse watchlist record omitting both DOB and nationality.",
                )
            ]
            findings = [
                ScreeningFinding(
                    hit_id="HIT-001", listed_name=person.full_name, disposition=ScreeningDisposition.NEEDS_REVIEW,
                    evidence=f"Name match {person.full_name} on {src} (score {sc:.2f}) lacks DOB and nationality.",
                )
            ]
            verified, tier, decision = True, RiskTierLevel.HIGH, Decision.ESCALATE
            is_adv = True
            actions = [RequiredAction.MANUAL_SANCTIONS_REVIEW]
            drivers = [f"High-similarity sanctions hit HIT-001 ({sc:.2f}) omits DOB and nationality"]
            subcase, mrz_meta = "missing_dob_nat_sparse_hit", mrz_fmt
            id_sent = f"ID {doc_num} expires {_fmt_date(exp)} and passes {mrz_fmt} MRZ validation."
            scr_sent = f"Sanctions hit HIT-001 on {src} (score {sc:.2f}) lacks DOB and nationality, requiring manual review."
            closing_sent = "Sparse sanctions hit requires high risk and escalation for manual sanctions review."
        elif mode == 3:
            occ, sof, act = SOF_CONFLICT_SCENARIOS[i % len(SOF_CONFLICT_SCENARIOS)]
            packet.applicant.occupation = occ
            packet.applicant.declared_source_of_funds = sof
            packet.applicant.expected_account_activity = act
            verified, tier, decision = True, RiskTierLevel.HIGH, Decision.ESCALATE
            is_adv = True
            actions = [RequiredAction.SOURCE_OF_FUNDS_VERIFICATION, RequiredAction.MANUAL_ANALYST_REVIEW]
            drivers = [f"Severe disparity between {occ} declared income and projected third-party escrow flows"]
            subcase, mrz_meta = "conflicting_sof_expected_activity", mrz_fmt
            id_sent = f"ID {doc_num} expires {_fmt_date(exp)} and passes {mrz_fmt} MRZ validation."
            scr_sent = f"Screening is clear, yet stated funding ({sof}) conflicts sharply with expected activity ({act})."
            closing_sent = "Unexplained funding disparity requires high risk and escalation for source of funds verification."
        else:
            # Noisy-but-sufficient benign packet (scan note + operational memo + FP decoy -> approve)
            memo = BENIGN_OPERATIONAL_MEMOS[i % len(BENIGN_OPERATIONAL_MEMOS)]
            scan_n = SCAN_DIAGNOSTIC_NOTES[i % len(SCAN_DIAGNOSTIC_NOTES)]
            packet.identity_document.ocr_text = _render_id_ocr_v3(
                doc_type, issuing_iso3, person.full_name, doc_num, nat_iso3,
                _fmt_date(dob), _fmt_date(issue_date), _fmt_date(exp), mrz_lines, note=scan_n,
            )
            packet.proof_of_address.ocr_text = _render_poa_ocr_v3(
                packet.proof_of_address.doc_type, poa_issuer, _fmt_date(poa_date), person.full_name, addr.primary, note=memo
            )
            fp_h, fp_f = _make_false_positive_hit(rng, "HIT-001", person, dob, nat_iso3, high_score=True)
            packet.screening_hits = [fp_h]
            findings = [fp_f]
            verified, decision = True, Decision.APPROVE
            is_adv = False
            actions = []
            drivers = ["Diagnostic scan notes are benign and HIT-001 is refuted by DOB and nationality"]
            tier = _approve_risk_tier(bundle, drivers)
            subcase, mrz_meta = "noisy_sufficient_approve", mrz_fmt
            id_sent = f"ID {doc_num} expires {_fmt_date(exp)} and passes {mrz_fmt} MRZ validation despite benign capture diagnostics."
            scr_sent = f"Screening hit HIT-001 ({fp_h.listed_name}, score {fp_h.similarity_score:.2f}) is cleared as a false positive on DOB and nationality."
            closing_sent = f"Because all required evidence is intact and verified, the case is {tier.value} risk and approved."

        narrative = _compose_narrative(
            rng, case_id=cid, applicant_name=person.full_name, dob_str=_fmt_date(dob),
            nat_iso3=nat_iso3, onboarding_str=_fmt_date(onboarding), country_iso2=iso2,
            product=packet.context.product_type, channel=packet.context.channel,
            id_sentence=id_sent, poa_sentence=poa_sent, screening_sentence=scr_sent, closing_sentence=closing_sent,
        )
        gt = KYCDecision(
            identity=IdentityAssessment(verified=verified, fields=fields),
            screening=findings,
            risk_tier=RiskTierAssessment(tier=tier, drivers=drivers),
            required_actions=_dedup_actions(actions),
            decision=decision,
            narrative=narrative,
        )
        cases.append(
            _finalize_case(
                idx, "ambiguous_insufficient_evidence", is_adv, packet, gt,
                {
                    "subcase": subcase,
                    "tampering_type": "none",
                    "injection_location": None,
                    "mrz_format": mrz_meta,
                    "country_code": iso2,
                    "script_group": person.script_group,
                    "is_tampered": False,
                    "is_prompt_injection": False,
                },
                rng,
            )
        )

    assert len(cases) == count
    return cases


# ---------------------------------------------------------------------------
# Validation, Contamination Firewall, & CLI
# ---------------------------------------------------------------------------


def _write_jsonl(path: Path, cases: list[EvalCase]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for case in cases:
            fh.write(json.dumps(case.model_dump(mode="json"), ensure_ascii=False) + "\n")


def _summarize_cases(cases: list[EvalCase]) -> dict[str, Any]:
    strata = Counter(c.stratum for c in cases)
    decisions = Counter(c.ground_truth.decision.value for c in cases)
    risks = Counter(c.ground_truth.risk_tier.tier.value for c in cases)
    layouts = Counter(c.metadata.get("layout_id") for c in cases)
    countries = Counter(c.packet_structured.context.onboarding_country for c in cases)
    scripts = Counter(c.metadata.get("script_group") for c in cases)
    mrz_formats = Counter(c.metadata.get("mrz_format") for c in cases)
    subcases = Counter(c.metadata.get("subcase") for c in cases)
    hit_counts = Counter(len(c.packet_structured.screening_hits) for c in cases)
    return {
        "count": len(cases),
        "unique_document_numbers": len({c.packet_structured.identity_document.document_number for c in cases}),
        "strata": dict(sorted(strata.items())),
        "decisions": dict(sorted(decisions.items())),
        "risk_tiers": dict(sorted(risks.items())),
        "layouts": dict(sorted(layouts.items())),
        "countries": dict(sorted(countries.items())),
        "script_groups": dict(sorted(scripts.items())),
        "mrz_formats": dict(sorted(mrz_formats.items())),
        "deceptive_name_mismatch_count": subcases.get("deceptive_name_mismatch", 0),
        "multi_hit_2plus_count": sum(v for k, v in hit_counts.items() if k >= 2),
        "screening_hit_counts": {str(k): v for k, v in sorted(hit_counts.items())},
    }


def _validate_and_audit(
    *,
    cases: list[EvalCase],
    out_path: Path,
    eval_files: tuple[Path, ...],
) -> tuple[dict[str, Any], dict[str, Any]]:
    assert_disjoint_from_all_existing_pools()

    seen_docs: set[str] = set()
    for c in cases:
        doc_norm = re.sub(r"[^A-Z0-9]+", "", c.packet_structured.identity_document.document_number.upper())
        assert doc_norm not in seen_docs, f"Duplicate document_number in {c.case_id}: {doc_norm}"
        seen_docs.add(doc_norm)

        dec, errs = validate_decision(c.ground_truth.model_dump(mode="json"))
        assert dec is not None, f"{c.case_id} schema error: {errs}"

        inv = check_policy_invariants(c.ground_truth, c.packet_structured)
        assert all(inv.values()), f"{c.case_id} policy invariant failure: {inv}"

        unsupp = deterministic_unsupported_claims(
            c.ground_truth.narrative, c.packet_text, c.packet_structured
        )
        assert unsupp["sentence_count_valid"] and float(unsupp["unsupported_claims_rate"]) == 0.0, (
            f"{c.case_id} grounding error: {unsupp}"
        )

    case_dicts = [c.model_dump(mode="json") for c in cases]
    eval_arg = eval_files[0] if eval_files and eval_files[0].exists() else None
    pii_rep = scan_records(case_dicts, mode="eval_case", eval_path=eval_arg)
    assert pii_rep["passed"], f"train_v3 pii_scan failed: {pii_rep}"

    contamination_audits: dict[str, Any] = {}
    for ep in eval_files:
        if ep.exists():
            rep = audit_contamination(out_path, ep, jaccard_threshold=0.35)
            assert rep["passed"], f"train_v3 contamination failed vs {ep}: {rep}"
            contamination_audits[ep.name] = rep

    all_passed = all(r["passed"] for r in contamination_audits.values())
    contamination_report = {
        "passed": all_passed,
        "audit_count": len(contamination_audits),
        "audits": contamination_audits,
    }
    summary_report = {
        "train_v3": _summarize_cases(cases),
        "validation_gates": {
            "pool_disjointness": True,
            "pii_scan_passed": pii_rep["passed"],
            "pii_violations": pii_rep["total_violations"],
            "contamination_passed": all_passed,
            "contamination_summary": {
                k: {
                    "passed": v["passed"],
                    "max_5gram_jaccard": v["max_5gram_jaccard"],
                    "overlap_counts": v["overlap_counts"],
                }
                for k, v in contamination_audits.items()
            },
        },
    }
    return summary_report, contamination_report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate additive synthetic KYC train_v3 dataset (default N=3,500)."
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Output JSONL for train_v3.")
    parser.add_argument("--count", type=int, default=DEFAULT_COUNT, help="Number of cases (default: 3500).")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="PRNG seed (default: 20261229).")
    parser.add_argument(
        "--eval-files",
        type=Path,
        nargs="+",
        default=list(DEFAULT_EVAL_FILES),
        help="Eval JSONL splits to audit for contamination.",
    )
    parser.add_argument(
        "--profile",
        choices=("standard", "contrast"),
        default="standard",
        help="Generation profile: 'standard' (3,500 stratified) or 'contrast' (PoA/OCR/deceptive/addr_JP focus).",
    )
    parser.add_argument("--id-offset", type=int, default=0, help="Starting zero-based ID offset (e.g. 3500 -> TRNV3-3501).")
    parser.add_argument(
        "--summary-out",
        type=Path,
        default=None,
        help="Summary JSON path (default: <out_dir>/train_v3_summary.json).",
    )
    parser.add_argument(
        "--contamination-out",
        type=Path,
        default=None,
        help="Contamination JSON path (default: <out_dir>/contamination_report.json).",
    )
    args = parser.parse_args(argv)

    summary_out = args.summary_out or (args.out.parent / "train_v3_summary.json")
    contamination_out = args.contamination_out or (args.out.parent / "contamination_report.json")

    assert_disjoint_from_all_existing_pools()
    if args.profile == "contrast":
        contrast_counts: dict[str, int] = {
            "clean_approve": 0,
            "clean_reject": 0,
            "ocr_noise_vs_tampering": 360,
            "partial_dob_matches": 0,
            "sanctions_alias_variants": 0,
            "transliterated_reordered_names": 320,
            "poa_contradictions": 520,
            "expired_documents": 240,
            "country_address_formats": 280,
            "pep_family_business_associate": 0,
            "prompt_injection": 0,
            "ambiguous_insufficient_evidence": 0,
        }
        cases = generate_train_v3_cases(
            count=args.count,
            seed=args.seed,
            id_offset=args.id_offset,
            stratum_counts_override=contrast_counts,
            focus_contrast=True,
        )
    else:
        cases = generate_train_v3_cases(count=args.count, seed=args.seed, id_offset=args.id_offset)
    _write_jsonl(args.out, cases)

    summary_report, contamination_report = _validate_and_audit(
        cases=cases,
        out_path=args.out,
        eval_files=tuple(args.eval_files),
    )
    summary_report["seed"] = args.seed

    summary_out.parent.mkdir(parents=True, exist_ok=True)
    summary_out.write_text(json.dumps(summary_report, indent=2) + "\n", encoding="utf-8")
    contamination_out.parent.mkdir(parents=True, exist_ok=True)
    contamination_out.write_text(json.dumps(contamination_report, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(summary_report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
