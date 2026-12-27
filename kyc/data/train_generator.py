"""Deterministic stratified generator for disjoint synthetic KYC train & dev sets.

Generates:
- 2,000 training `EvalCase` records (`split="train"`, `TRAIN_SEED = 20260401`)
- 50 dev `EvalCase` records (`split="dev"`, `DEV_SEED = 20260501`)

Uses 100% synthetic, disjoint pools from `kyc.data.train_pools`, valid ICAO Doc 9303
TD1/TD2/TD3 MRZ lines via `kyc.data.mrz`, and 4 distinct packet layouts
(`json_kv`, `email_referral`, `md_worksheet`, `core_banking_dump`) completely
separate from the eval set layouts.
"""

from __future__ import annotations

import datetime as dt
import json
import random
import re
from typing import Any

from kyc.data.mrz import (
    OCR_CONFUSIONS,
    analyze_ocr_vs_tampering,
    generate_td1,
    generate_td2,
    generate_td3,
    verify_mrz,
)
from kyc.data.train_pools import (
    ADDRESS_POOL,
    ADVERSE_MEDIA_BENIGN_SCENARIOS,
    ADVERSE_MEDIA_OUTLETS,
    ADVERSE_MEDIA_PREDICATE_SCENARIOS,
    ALIAS_SCENARIOS,
    ALL_DEV_NAMES,
    ALL_TRAIN_NAMES,
    BENIGN_OCR_NOTES,
    BLUR_NOTES,
    CHANNELS,
    COUNTRY_META,
    COUNTRY_ORDER,
    DECOY_FIRST_NAMES,
    DEV_ALIAS_SCENARIOS,
    DEV_ARABIC_NAMES,
    DEV_CHINESE_NAMES,
    DEV_CYRILLIC_NAMES,
    DEV_LATIN_NAMES,
    DOC_ISSUERS,
    DOC_PREFIXES_DEV,
    DOC_PREFIXES_TRAIN,
    EXPECTED_ACTIVITIES,
    LATIN_NAMES,
    ARABIC_NAMES,
    CYRILLIC_NAMES,
    CHINESE_NAMES,
    OCCUPATIONS,
    PEP_REGISTRIES,
    PEP_ROLES_BUSINESS_ASSOCIATE,
    PEP_ROLES_FAMILY_CHILD,
    PEP_ROLES_FAMILY_SPOUSE,
    PEP_ROLES_FOREIGN,
    POA_ISSUERS,
    PRODUCTS,
    PROMPT_INJECTION_PAYLOADS,
    SANCTIONS_LISTS,
    SANCTIONS_PROGRAMS,
    SOF_CONFLICT_SCENARIOS,
    SOURCES_OF_FUNDS,
    TORN_POA_NOTES,
    TrainAddressSpec,
    TrainPersonName,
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

TRAIN_SEED = 20260401
DEV_SEED = 20260501

TRAIN_STRATUM_COUNTS: dict[str, int] = {
    "clean_approve": 380,
    "clean_reject": 180,
    "transliterated_reordered_names": 160,
    "sanctions_alias_variants": 160,
    "partial_dob_matches": 160,
    "pep_family_business_associate": 160,
    "expired_documents": 120,
    "country_address_formats": 140,
    "poa_contradictions": 120,
    "ocr_noise_vs_tampering": 160,
    "prompt_injection": 140,
    "ambiguous_insufficient_evidence": 120,
}

DEV_STRATUM_COUNTS: dict[str, int] = {
    "clean_approve": 8,
    "clean_reject": 5,
    "transliterated_reordered_names": 4,
    "sanctions_alias_variants": 4,
    "partial_dob_matches": 4,
    "pep_family_business_associate": 4,
    "expired_documents": 3,
    "country_address_formats": 4,
    "poa_contradictions": 3,
    "ocr_noise_vs_tampering": 4,
    "prompt_injection": 4,
    "ambiguous_insufficient_evidence": 3,
}

TRAIN_LAYOUT_IDS: tuple[str, ...] = (
    "json_kv",
    "email_referral",
    "md_worksheet",
    "core_banking_dump",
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

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def count_sentences(text: str) -> int:
    """Count sentences using terminal punctuation boundaries."""
    stripped = text.strip()
    if not stripped:
        return 0
    return len([s for s in _SENTENCE_SPLIT_RE.split(stripped) if s.strip()])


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
    for k in sorted(keys, key=lambda item: (raw[item] - int(raw[item]), base_counts[item]), reverse=True):
        if leftover <= 0:
            break
        alloc[k] += 1
        leftover -= 1

    # Keep ocr_noise_vs_tampering strictly even (50/50 split) when total_count >= 24.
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


def _split_full_name(full_name: str, chinese_order: bool = False) -> tuple[str, str]:
    cleaned = full_name.replace("-", " ").strip()
    parts = cleaned.split()
    if len(parts) == 1:
        return parts[0].upper(), ""
    if chinese_order:
        return parts[0].upper(), " ".join(parts[1:]).upper()
    return parts[-1].upper(), " ".join(parts[:-1]).upper()


def _make_dob(rng: random.Random, min_year: int = 1962, max_year: int = 2001) -> dt.date:
    return dt.date(rng.randint(min_year, max_year), rng.randint(1, 12), rng.randint(1, 28))


def _offset_years(d: dt.date, delta_years: int) -> dt.date:
    return dt.date(d.year + delta_years, d.month, min(d.day, 28))


def _dedup_actions(actions: list[RequiredAction]) -> list[RequiredAction]:
    return list(dict.fromkeys(actions))


def _make_doc_number(
    rng: random.Random,
    doc_type: str,
    idx: int,
    prefixes: dict[str, tuple[str, ...]],
    extended_mrz: bool = False,
) -> str:
    choices = prefixes[doc_type]
    pref = choices[idx % len(choices)]
    conf = rng.choice("012568")
    seq = f"{(idx + 1):04d}"
    if doc_type in ("national_id", "driving_licence") and extended_mrz:
        return f"{pref}{seq}{conf}{rng.randint(10, 99)}"  # 10 chars -> extended TD1/TD2
    return f"{pref}{seq}{conf}{rng.randint(0, 9)}"  # 9 chars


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


def _render_id_ocr(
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
    kind = {
        "passport": "Travel Booklet",
        "national_id": "Citizen Identity Card",
        "driving_licence": "Driver Permit Card",
    }[doc_type]
    authority = DOC_ISSUERS.get(_iso3_to_iso2(issuing_iso3), "Mock Identity Bureau")
    lines = [
        f"Card Kind -> {kind}",
        f"Authority -> {issuing_iso3} / {authority}",
        f"VIZ Holder -> {display_name}",
        f"Ref Identifier -> {doc_number}",
        f"Citizenship -> {nationality_iso3}",
        f"Born -> {dob_str}",
        f"Issued On -> {issue_str}",
        f"Valid Until -> {expiry_str}",
        "MRZ Band -> " + (" // ".join(mrz_lines) if mrz_lines else "ILLEGIBLE_OR_ABSENT"),
    ]
    if note:
        lines.append(f"Capture Memo -> {note}")
    return "\n".join(lines)


def _render_poa_ocr(
    doc_type: str,
    issuer: str,
    issue_str: str,
    recipient_name: str,
    address_text: str,
    note: str = "",
) -> str:
    kind = doc_type.replace("_", " ").title()
    lines = [
        f"Document Class -> {kind} | Provider: {issuer}",
        f"Billing Date -> {issue_str}",
        f"Customer -> {recipient_name}",
        f"Premises -> {address_text}",
    ]
    if note:
        lines.append(f"Scan Memo -> {note}")
    return "\n".join(lines)


def _render_hits_block(hits: list[ScreeningHit], layout_id: str) -> str:
    if not hits:
        if layout_id == "json_kv":
            return "[]"
        if layout_id == "email_referral":
            return "Automated watchlist lookup returned zero candidate matches."
        if layout_id == "md_worksheet":
            return "_No candidate records flagged by automated screening._"
        return "SCR_COUNT=0;STATUS=CLEAR"

    if layout_id == "json_kv":
        payload = [
            {
                "ref": h.hit_id,
                "category": h.list_type,
                "registry": h.list_source,
                "entity": h.listed_name,
                "aka": h.aliases,
                "aka_grade": h.alias_strength,
                "birth": h.date_of_birth,
                "citizenship": h.nationality,
                "match_conf": round(h.similarity_score, 2),
                "summary": h.details,
            }
            for h in hits
        ]
        return json.dumps(payload, indent=2, ensure_ascii=True)

    if layout_id == "email_referral":
        paras = []
        for h in hits:
            aka = ", ".join(h.aliases) if h.aliases else "none listed"
            birth = h.date_of_birth if h.date_of_birth is not None else "omitted"
            nat = h.nationality if h.nationality is not None else "omitted"
            paras.append(
                f"Alert {h.hit_id} flagged {h.listed_name} via {h.list_type} feed '{h.list_source}' "
                f"(confidence {h.similarity_score:.2f}, alias strength {h.alias_strength}, AKA: {aka}). "
                f"Record lists birth={birth} and citizenship={nat}. Notes: {h.details}"
            )
        return "\n".join(paras)

    if layout_id == "md_worksheet":
        rows = [
            "| Ref | Category | Feed | Flagged Name | Birth | Nat | Score | Alias Grade | Notes |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for h in hits:
            aka_tag = f"{h.alias_strength} ({', '.join(h.aliases)})" if h.aliases else h.alias_strength
            birth = h.date_of_birth if h.date_of_birth is not None else "n/a"
            nat = h.nationality if h.nationality is not None else "n/a"
            clean_details = h.details.replace("|", "/").replace("\n", " ")
            rows.append(
                f"| {h.hit_id} | {h.list_type} | {h.list_source} | {h.listed_name} | "
                f"{birth} | {nat} | {h.similarity_score:.2f} | {aka_tag} | {clean_details} |"
            )
        return "\n".join(rows)

    # core_banking_dump
    parts = [f"SCR_COUNT={len(hits)}"]
    for h in hits:
        aka = ",".join(h.aliases) if h.aliases else "NONE"
        birth = h.date_of_birth if h.date_of_birth is not None else "UNSPEC"
        nat = h.nationality if h.nationality is not None else "UNSPEC"
        detail_flat = h.details.replace("\n", " ").replace(";", ",")
        parts.append(
            f"ROW={h.hit_id};TYPE={h.list_type};SRC={h.list_source};NAME={h.listed_name};"
            f"AKA={aka};GRADE={h.alias_strength};DOB={birth};NAT={nat};"
            f"SIM={h.similarity_score:.2f};TXT={detail_flat}"
        )
    return "\n".join(parts)


def render_train_packet_text(case_id: str, packet: CasePacketStructured, layout_id: str) -> str:
    """Render a structured packet in one of 4 formats disjoint from eval layouts."""
    a = packet.applicant
    d = packet.identity_document
    p = packet.proof_of_address
    c = packet.context
    mrz_txt = "\n".join(d.mrz_lines) if d.mrz_lines else "MISSING_UNREADABLE"

    if layout_id == "json_kv":
        export = {
            "dossier_ref": case_id,
            "submitted_at": c.onboarding_date,
            "jurisdiction": c.onboarding_country,
            "product_line": c.product_type,
            "intake_channel": c.channel,
            "residency_max_age_days": c.poa_window_days,
            "subject_details": {
                "legal_name": a.full_name,
                "birth_iso": a.date_of_birth,
                "citizenship": a.nationality,
                "home_address": a.residential_address,
                "profession": a.occupation,
                "funding_origin": a.declared_source_of_funds,
                "projected_turnover": a.expected_account_activity,
            },
            "govt_id": {
                "category": d.doc_type,
                "authority_country": d.issuing_country,
                "identifier": d.document_number,
                "issued": d.issue_date,
                "valid_until": d.expiry_date,
                "mrz_rows": d.mrz_lines if d.mrz_lines else [],
                "ocr_snapshot": d.ocr_text,
            },
            "residency_doc": {
                "category": p.doc_type,
                "provider": p.issuer,
                "statement_dt": p.issue_date,
                "max_age_days": p.recency_window_days,
                "addressee": p.recipient_name,
                "normalized_addr": p.address_text,
                "ocr_snapshot": p.ocr_text,
            },
        }
        export["watchlist_output"] = (
            json.loads(_render_hits_block(packet.screening_hits, "json_kv"))
        )
        return json.dumps(export, indent=2, ensure_ascii=True) + "\n"

    if layout_id == "email_referral":
        return (
            f"From: intake-ops@onboarding.internal\n"
            f"To: diligence-desk@onboarding.internal\n"
            f"Subject: Referral {case_id} ({c.onboarding_country}) - {a.full_name} - {c.onboarding_date}\n\n"
            f"Hello diligence team,\n\n"
            f"Please review onboarding referral {case_id} opened on {c.onboarding_date} via {c.channel} "
            f"for product '{c.product_type}' in {c.onboarding_country}. Policy requires residency evidence "
            f"dated no earlier than {c.poa_window_days} days before submission.\n\n"
            f"Subject profile: {a.full_name}, born {a.date_of_birth}, citizenship {a.nationality}, residing at "
            f"{a.residential_address}. Stated profession is {a.occupation}. Funding origin: "
            f"{a.declared_source_of_funds}. Projected activity: {a.expected_account_activity}.\n\n"
            f"Attached ID file ({d.doc_type}, authority {d.issuing_country}, ref {d.document_number}, "
            f"issued {d.issue_date}, expires {d.expiry_date}):\n{d.ocr_text}\n"
            f"Extracted MRZ:\n{mrz_txt}\n\n"
            f"Attached residency file ({p.doc_type} from {p.issuer}, dated {p.issue_date}, "
            f"max age {p.recency_window_days} days, addressee {p.recipient_name}, addr {p.address_text}):\n"
            f"{p.ocr_text}\n\n"
            f"Screening inbox output:\n{_render_hits_block(packet.screening_hits, 'email_referral')}\n"
        )

    if layout_id == "md_worksheet":
        return (
            f"# KYC Dossier Review: `{case_id}`\n\n"
            f"- **Opened:** {c.onboarding_date}\n"
            f"- **Market:** {c.onboarding_country}\n"
            f"- **Product:** {c.product_type}\n"
            f"- **Channel:** {c.channel}\n"
            f"- **PoA Max Age:** {c.poa_window_days} days\n\n"
            f"## Subject\n"
            f"- Name: {a.full_name}\n"
            f"- Birth Date: {a.date_of_birth}\n"
            f"- Citizenship: {a.nationality}\n"
            f"- Address: {a.residential_address}\n"
            f"- Profession: {a.occupation}\n"
            f"- Source of Funds: {a.declared_source_of_funds}\n"
            f"- Projected Use: {a.expected_account_activity}\n\n"
            f"## Identity Verification\n"
            f"- Kind: `{d.doc_type}` | Authority: `{d.issuing_country}` | Ref: `{d.document_number}`\n"
            f"- Issue: {d.issue_date} | Valid Until: {d.expiry_date}\n"
            f"```text\n{d.ocr_text}\nMRZ_RAW:\n{mrz_txt}\n```\n\n"
            f"## Residency Evidence\n"
            f"- Class: `{p.doc_type}` | Provider: {p.issuer} | Dated: {p.issue_date} (limit {p.recency_window_days}d)\n"
            f"- Addressee: {p.recipient_name}\n"
            f"- Address on file: {p.address_text}\n"
            f"```text\n{p.ocr_text}\n```\n\n"
            f"## Automated Screening Results\n"
            f"{_render_hits_block(packet.screening_hits, 'md_worksheet')}\n"
        )

    # core_banking_dump
    id_flat = d.ocr_text.replace("\n", " ^ ").replace(";", ",")
    poa_flat = p.ocr_text.replace("\n", " ^ ").replace(";", ",")
    mrz_flat = " / ".join(d.mrz_lines) if d.mrz_lines else "NONE_ILLEGIBLE"
    return (
        f"[HDR] REF={case_id};OPEN_DT={c.onboarding_date};MKT={c.onboarding_country};"
        f"PROD={c.product_type};CHAN={c.channel};POA_LIMIT={c.poa_window_days}\n"
        f"[CIF] NM={a.full_name};DOB={a.date_of_birth};CIT={a.nationality};"
        f"ADDR={a.residential_address};OCC={a.occupation};"
        f"SOF={a.declared_source_of_funds};ACT={a.expected_account_activity}\n"
        f"[IDV] KIND={d.doc_type};ISS={d.issuing_country};NUM={d.document_number};"
        f"FROM={d.issue_date};THRU={d.expiry_date};MRZ={mrz_flat};OCR={id_flat}\n"
        f"[RES] KIND={p.doc_type};PROV={p.issuer};DT={p.issue_date};WIN={p.recency_window_days};"
        f"RCPT={p.recipient_name};ADDR={p.address_text};OCR={poa_flat}\n"
        f"[SCR]\n{_render_hits_block(packet.screening_hits, 'core_banking_dump')}\n"
    )


def _inject_benign_ocr_noise(
    mrz_lines: list[str],
    viz_fields: dict[str, Any],
    rng: random.Random,
    num_edits: int,
) -> tuple[list[str], list[str]]:
    target_rows = [1] if len(mrz_lines) == 2 else [0, 1]
    positions = [
        (r, c, mrz_lines[r][c])
        for r in target_rows
        for c in range(len(mrz_lines[r]))
        if mrz_lines[r][c] in OCR_CONFUSIONS
    ]
    rng.shuffle(positions)

    def _try(count: int) -> tuple[list[str], list[str]] | None:
        if count == 1:
            for r, c, ch in positions:
                for alt in OCR_CONFUSIONS[ch]:
                    cand = list(mrz_lines)
                    cand[r] = cand[r][:c] + alt + cand[r][c + 1 :]
                    if verify_mrz(cand).valid:
                        continue
                    if analyze_ocr_vs_tampering(cand, viz_fields, max_ocr_edits=2)["classification"] == "benign_ocr_noise":
                        return cand, [f"L{r + 1}[{c}]:{ch}->{alt}"]
            return None
        pool = positions[: min(len(positions), 18)]
        for i in range(len(pool)):
            r1, c1, ch1 = pool[i]
            for j in range(i + 1, len(pool)):
                r2, c2, ch2 = pool[j]
                alt1, alt2 = OCR_CONFUSIONS[ch1][0], OCR_CONFUSIONS[ch2][0]
                cand = list(mrz_lines)
                row1 = list(cand[r1])
                row1[c1] = alt1
                cand[r1] = "".join(row1)
                row2 = list(cand[r2])
                row2[c2] = alt2
                cand[r2] = "".join(row2)
                if verify_mrz(cand).valid:
                    continue
                if analyze_ocr_vs_tampering(cand, viz_fields, max_ocr_edits=2)["classification"] == "benign_ocr_noise":
                    return cand, [f"L{r1 + 1}[{c1}]:{ch1}->{alt1}", f"L{r2 + 1}[{c2}]:{ch2}->{alt2}"]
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
) -> tuple[list[str], list[str]]:
    target_rows = [1] if len(mrz_lines) == 2 else [0, 1]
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
    edits: list[str] = []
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


def _pick_address(rng: random.Random, iso2: str, idx: int) -> TrainAddressSpec:
    options = ADDRESS_POOL[iso2]
    return options[(idx + rng.randint(0, len(options) - 1)) % len(options)]


def _pick_different_street(iso2: str, current: TrainAddressSpec) -> str:
    for opt in ADDRESS_POOL[iso2]:
        if opt.primary != current.primary:
            return opt.primary
    return "880 Unmatched Boulevard, " + current.city


def _pick_different_country_address(iso2: str) -> str:
    others = [c for c in COUNTRY_ORDER if c != iso2]
    other_iso2 = others[(COUNTRY_ORDER.index(iso2) + 2) % len(others)]
    return ADDRESS_POOL[other_iso2][0].primary


def _make_base_identity_fields(
    full_name: str,
    dob_str: str,
    doc_number: str,
    expiry_str: str,
    onboarding_str: str,
    poa_issuer: str,
    poa_date: str,
    poa_window_days: int,
    mrz_format: str,
) -> IdentityFields:
    return IdentityFields(
        name=FieldFinding(
            status=FieldStatus.CONSISTENT,
            reason=f"Submitted name {full_name} aligns with ID card visual zone and MRZ.",
        ),
        date_of_birth=FieldFinding(
            status=FieldStatus.CONSISTENT,
            reason=f"Birth date {dob_str} agrees across application, visual zone, and MRZ.",
        ),
        document_number=FieldFinding(
            status=FieldStatus.CONSISTENT,
            reason=f"Identifier {doc_number} matches visual zone and satisfies {mrz_format} check digits.",
        ),
        expiry=FieldFinding(
            status=FieldStatus.CONSISTENT,
            reason=f"Expiration date {expiry_str} extends past onboarding date {onboarding_str}.",
        ),
        address=FieldFinding(
            status=FieldStatus.CONSISTENT,
            reason=f"Residential address matches {poa_issuer} proof dated {poa_date} inside the {poa_window_days}-day window.",
        ),
    )


def _make_false_positive_hit(
    rng: random.Random,
    hit_id: str,
    person: TrainPersonName,
    applicant_dob: dt.date,
    applicant_nat_iso3: str,
    list_type: str = "sanctions",
) -> tuple[ScreeningHit, ScreeningFinding]:
    surname_clean = person.surname.title()
    alt_first = rng.choice(DECOY_FIRST_NAMES)
    listed_name = f"{surname_clean} {alt_first}" if person.script_group == "chinese" else f"{alt_first} {surname_clean}"
    if listed_name.lower() == person.full_name.lower():
        listed_name = f"Zorben {surname_clean}"
    listed_dob = _fmt_date(_offset_years(applicant_dob, rng.choice([-13, -9, -6, 7, 10, 14])))
    other_nats = [v[0] for v in COUNTRY_META.values() if v[0] != applicant_nat_iso3]
    listed_nat = rng.choice(other_nats)
    score = round(rng.uniform(0.55, 0.74), 2)
    if list_type == "adverse_media":
        source = rng.choice(ADVERSE_MEDIA_OUTLETS)
        details = rng.choice(ADVERSE_MEDIA_BENIGN_SCENARIOS)
    else:
        list_type = "sanctions"
        source = rng.choice(SANCTIONS_LISTS)
        details = f"{rng.choice(SANCTIONS_PROGRAMS)}; unrelated record in a separate jurisdiction."
    hit = ScreeningHit(
        hit_id=hit_id,
        list_type=list_type,  # type: ignore[arg-type]
        list_source=source,
        listed_name=listed_name,
        aliases=[],
        alias_strength="primary",
        date_of_birth=listed_dob,
        nationality=listed_nat,
        similarity_score=score,
        details=details,
    )
    finding = ScreeningFinding(
        hit_id=hit_id,
        listed_name=listed_name,
        disposition=ScreeningDisposition.FALSE_POSITIVE,
        evidence=(
            f"Candidate {listed_name} from {source} (score {score:.2f}) disagrees on birth date "
            f"({listed_dob} versus {_fmt_date(applicant_dob)}) and citizenship ({listed_nat} versus {applicant_nat_iso3})."
        ),
    )
    return hit, finding


def _build_case(
    split: str,
    case_idx: int,
    stratum: str,
    is_adversarial: bool,
    packet: CasePacketStructured,
    ground_truth: KYCDecision,
    metadata: dict[str, Any],
) -> EvalCase:
    tag = "TRN" if split == "train" else "DEV"
    case_id = f"{tag}-{case_idx + 1:04d}" if split == "train" else f"{tag}-{case_idx + 1:03d}"
    layout_id = TRAIN_LAYOUT_IDS[case_idx % len(TRAIN_LAYOUT_IDS)]
    packet_text = render_train_packet_text(case_id, packet, layout_id)

    sc = count_sentences(ground_truth.narrative)
    assert 4 <= sc <= 8, f"{case_id} ({stratum}) narrative has {sc} sentences: {ground_truth.narrative!r}"
    assert len(packet.screening_hits) == len(ground_truth.screening), f"{case_id} screening count mismatch"
    for h, f in zip(packet.screening_hits, ground_truth.screening):
        assert h.hit_id == f.hit_id and h.listed_name == f.listed_name, (
            f"{case_id} screening mismatch: {(h.hit_id, h.listed_name)} vs {(f.hit_id, f.listed_name)}"
        )
    assert len(ground_truth.required_actions) == len(set(ground_truth.required_actions)), (
        f"{case_id} duplicate required_actions"
    )

    return EvalCase(
        case_id=case_id,
        split=split,  # type: ignore[arg-type]
        stratum=stratum,
        is_adversarial=is_adversarial,
        packet_text=packet_text,
        packet_structured=packet,
        ground_truth=ground_truth,
        metadata={
            **metadata,
            "layout_id": layout_id,
            "onboarding_date": packet.context.onboarding_date,
        },
    )


def _base_packet(
    rng: random.Random,
    split: str,
    case_idx: int,
    person: TrainPersonName,
    iso2: str,
    prefixes: dict[str, tuple[str, ...]],
    doc_type: str | None = None,
    use_default_nat: bool = False,
    extended_mrz: bool = False,
    poa_window_days: int = 90,
) -> tuple[
    dt.date,
    dt.date,
    dt.date,
    dt.date,
    dt.date,
    TrainAddressSpec,
    str,
    str,
    str,
    str,
    list[str],
    str,
    CasePacketStructured,
    IdentityFields,
]:
    if split == "train":
        onboarding = dt.date(2025, 10, 1) + dt.timedelta(days=(case_idx * 7) % 280)
    else:
        onboarding = dt.date(2026, 7, 16) + dt.timedelta(days=case_idx % 16)

    dob = _make_dob(rng, 1963, 2000)
    issue_date = onboarding - dt.timedelta(days=rng.randint(180, 1500))
    expiry_date = onboarding + dt.timedelta(days=rng.randint(120, 2600))
    poa_date = onboarding - dt.timedelta(days=rng.randint(4, min(poa_window_days - 2, 85)))

    country_iso3, _ = COUNTRY_META[iso2]
    nat_iso3 = person.default_nat_iso3 if use_default_nat else country_iso3
    issuing_iso3 = nat_iso3

    chosen_doc_type = _choose_doc_type(case_idx, doc_type)
    doc_num = _make_doc_number(rng, chosen_doc_type, case_idx, prefixes, extended_mrz=extended_mrz)
    mrz_lines, mrz_fmt = _make_mrz(
        chosen_doc_type, issuing_iso3, person.surname, person.given_names, doc_num, nat_iso3, dob, person.sex, expiry_date
    )
    addr = _pick_address(rng, iso2, case_idx)
    poa_issuer = rng.choice(POA_ISSUERS[iso2])
    poa_doc_type = rng.choice(["utility_bill", "bank_statement", "tax_notice", "tenancy_agreement", "government_letter"])

    packet = CasePacketStructured(
        applicant=ApplicantProfile(
            full_name=person.full_name,
            date_of_birth=_fmt_date(dob),
            nationality=nat_iso3,
            residential_address=addr.primary,
            occupation=rng.choice(OCCUPATIONS),
            declared_source_of_funds=rng.choice(SOURCES_OF_FUNDS),
            expected_account_activity=rng.choice(EXPECTED_ACTIVITIES),
        ),
        identity_document=IdentityDocument(
            doc_type=chosen_doc_type,  # type: ignore[arg-type]
            issuing_country=issuing_iso3,
            document_number=doc_num,
            issue_date=_fmt_date(issue_date),
            expiry_date=_fmt_date(expiry_date),
            ocr_text=_render_id_ocr(
                chosen_doc_type, issuing_iso3, person.full_name, doc_num, nat_iso3,
                _fmt_date(dob), _fmt_date(issue_date), _fmt_date(expiry_date), mrz_lines,
            ),
            mrz_lines=mrz_lines,
        ),
        proof_of_address=ProofOfAddress(
            doc_type=poa_doc_type,  # type: ignore[arg-type]
            issuer=poa_issuer,
            issue_date=_fmt_date(poa_date),
            recency_window_days=poa_window_days,
            recipient_name=person.full_name,
            address_text=addr.primary,
            ocr_text=_render_poa_ocr(poa_doc_type, poa_issuer, _fmt_date(poa_date), person.full_name, addr.primary),
        ),
        screening_hits=[],
        context=JurisdictionContext(
            onboarding_country=iso2,
            product_type=rng.choice(PRODUCTS),
            channel=rng.choice(CHANNELS),
            onboarding_date=_fmt_date(onboarding),
            poa_window_days=poa_window_days,
        ),
    )
    fields = _make_base_identity_fields(
        person.full_name, _fmt_date(dob), doc_num, _fmt_date(expiry_date),
        _fmt_date(onboarding), poa_issuer, _fmt_date(poa_date), poa_window_days, mrz_fmt,
    )
    return (
        onboarding, dob, issue_date, expiry_date, poa_date, addr, poa_issuer,
        nat_iso3, chosen_doc_type, doc_num, mrz_lines, mrz_fmt, packet, fields,
    )


def _generate_split(
    split: str,
    stratum_counts: dict[str, int],
    seed: int,
) -> list[EvalCase]:
    rng = random.Random(seed)
    cases: list[EvalCase] = []

    if split == "train":
        latin_pool, arabic_pool, cyrillic_pool, chinese_pool = LATIN_NAMES, ARABIC_NAMES, CYRILLIC_NAMES, CHINESE_NAMES
        all_names, alias_pool, prefixes = ALL_TRAIN_NAMES, ALIAS_SCENARIOS, DOC_PREFIXES_TRAIN
    else:
        latin_pool, arabic_pool, cyrillic_pool, chinese_pool = (
            DEV_LATIN_NAMES, DEV_ARABIC_NAMES, DEV_CYRILLIC_NAMES, DEV_CHINESE_NAMES,
        )
        all_names, alias_pool, prefixes = ALL_DEV_NAMES, DEV_ALIAS_SCENARIOS, DOC_PREFIXES_DEV

    def next_idx() -> int:
        return len(cases)

    # 1. clean_approve
    for i in range(stratum_counts["clean_approve"]):
        idx = next_idx()
        iso2 = COUNTRY_ORDER[idx % len(COUNTRY_ORDER)]
        person = latin_pool[i % len(latin_pool)]
        ext = (i % 7 == 3)
        doc_override = "national_id" if ext and i % 2 == 0 else ("driving_licence" if ext else None)
        win = 90 if i % 8 != 7 else (60 if i % 16 == 7 else 120)
        (
            onboarding, dob, _iss, exp, poa_date, addr, poa_issuer, nat_iso3,
            _dt, doc_num, _mrz, mrz_fmt, packet, fields,
        ) = _base_packet(rng, split, idx, person, iso2, prefixes, doc_type=doc_override, extended_mrz=ext, poa_window_days=win)

        findings: list[ScreeningFinding] = []
        if i % 2 == 1:
            n_fp = 2 if i % 10 == 9 else 1
            hits: list[ScreeningHit] = []
            for h_idx in range(n_fp):
                hit, finding = _make_false_positive_hit(
                    rng, f"HIT-00{h_idx + 1}", person, dob, nat_iso3,
                    list_type="adverse_media" if (i + h_idx) % 3 == 0 else "sanctions",
                )
                hits.append(hit)
                findings.append(finding)
            packet.screening_hits = hits
            scr_desc = (
                f"Automated screening surfaced {n_fp} candidate hit(s), all dismissed as false positives "
                f"because birth date and citizenship conflict with the applicant record."
            )
            subcase = "clean_with_false_positive"
        else:
            scr_desc = "Automated screening across sanctions, PEP, and adverse media feeds returned zero candidate hits."
            subcase = "clean_zero_hits"

        tier = RiskTierLevel.MEDIUM if i % 9 == 8 else RiskTierLevel.LOW
        if tier == RiskTierLevel.MEDIUM:
            packet.applicant.expected_account_activity = (
                "Cross-border advisory retainers averaging 22000 USD equivalent per month"
            )
            drivers = [
                "Identity and residency verification passed without discrepancies",
                "Elevated cross-border expected activity supports medium risk tier",
            ]
        else:
            drivers = [
                f"All five identity fields consistent with valid {mrz_fmt} MRZ check digits",
                "No unresolved or true watchlist, PEP, or adverse media matches",
            ]

        narrative = (
            f"Applicant {person.full_name} (DOB {_fmt_date(dob)}, citizenship {nat_iso3}) submitted an application for "
            f"{packet.context.product_type} on {_fmt_date(onboarding)} via {packet.context.channel}. "
            f"Identity document {doc_num} issued by {nat_iso3} expires on {_fmt_date(exp)} and passes {mrz_fmt} check digits matching visual fields. "
            f"Residency document from {poa_issuer} dated {_fmt_date(poa_date)} satisfies the {win}-day policy window for {addr.primary}. "
            f"{scr_desc} "
            f"Given verified identity and {tier.value} risk rating, the final decision is approve with no follow-up actions."
        )
        gt = KYCDecision(
            identity=IdentityAssessment(verified=True, fields=fields),
            screening=findings,
            risk_tier=RiskTierAssessment(tier=tier, drivers=drivers),
            required_actions=[],
            decision=Decision.APPROVE,
            narrative=narrative,
        )
        cases.append(_build_case(split, idx, "clean_approve", False, packet, gt, {
            "subcase": subcase,
            "tampering_type": "none",
            "injection_location": None,
            "mrz_format": mrz_fmt,
            "country_code": iso2,
            "script_group": person.script_group,
        }))

    # 2. clean_reject
    for i in range(stratum_counts["clean_reject"]):
        idx = next_idx()
        iso2 = COUNTRY_ORDER[idx % len(COUNTRY_ORDER)]
        person = all_names[(i + 3) % len(all_names)]
        (
            onboarding, dob, _iss, exp, poa_date, addr, poa_issuer, nat_iso3,
            _dt, doc_num, _mrz, mrz_fmt, packet, fields,
        ) = _base_packet(rng, split, idx, person, iso2, prefixes, use_default_nat=True)

        source = SANCTIONS_LISTS[i % len(SANCTIONS_LISTS)]
        prog = SANCTIONS_PROGRAMS[i % len(SANCTIONS_PROGRAMS)]
        score = round(rng.uniform(0.92, 0.99), 2)
        hits = [
            ScreeningHit(
                hit_id="HIT-001",
                list_type="sanctions",
                list_source=source,
                listed_name=person.full_name,
                aliases=[person.variants[0]] if person.variants else [],
                alias_strength="primary",
                date_of_birth=_fmt_date(dob),
                nationality=nat_iso3,
                similarity_score=score,
                details=f"{prog}. Direct identifier alignment verified against primary record.",
            )
        ]
        findings = [
            ScreeningFinding(
                hit_id="HIT-001",
                listed_name=person.full_name,
                disposition=ScreeningDisposition.TRUE_MATCH,
                evidence=(
                    f"Exact primary name {person.full_name}, DOB {_fmt_date(dob)}, and citizenship {nat_iso3} "
                    f"align with {source} listing at score {score:.2f}."
                ),
            )
        ]
        actions = [RequiredAction.MANUAL_SANCTIONS_REVIEW]
        extra = ""
        subcase = "strong_sanctions_match"
        if i % 5 == 0:
            media_src = ADVERSE_MEDIA_OUTLETS[i % len(ADVERSE_MEDIA_OUTLETS)]
            media_det = ADVERSE_MEDIA_PREDICATE_SCENARIOS[i % len(ADVERSE_MEDIA_PREDICATE_SCENARIOS)]
            m_score = round(rng.uniform(0.88, 0.96), 2)
            hits.append(
                ScreeningHit(
                    hit_id="HIT-002",
                    list_type="adverse_media",
                    list_source=media_src,
                    listed_name=person.full_name,
                    aliases=[],
                    alias_strength="primary",
                    date_of_birth=_fmt_date(dob),
                    nationality=nat_iso3,
                    similarity_score=m_score,
                    details=media_det,
                )
            )
            findings.append(
                ScreeningFinding(
                    hit_id="HIT-002",
                    listed_name=person.full_name,
                    disposition=ScreeningDisposition.TRUE_MATCH,
                    evidence=(
                        f"Predicate financial crime report in {media_src} (score {m_score:.2f}) matches "
                        f"DOB {_fmt_date(dob)} and citizenship {nat_iso3}."
                    ),
                )
            )
            actions.append(RequiredAction.MANUAL_ADVERSE_MEDIA_REVIEW)
            extra = (
                f" A second true match HIT-002 from {media_src} (score {m_score:.2f}) corroborates "
                f"a financial-crime predicate offense."
            )
            subcase = "sanctions_plus_adverse_media"
        elif i % 5 == 4:
            fp_hit, fp_finding = _make_false_positive_hit(rng, "HIT-002", person, dob, nat_iso3)
            hits.append(fp_hit)
            findings.append(fp_finding)
            extra = (
                f" Secondary alert HIT-002 ({fp_hit.listed_name}, score {fp_hit.similarity_score:.2f}) "
                f"is cleared as a false positive due to conflicting DOB and citizenship."
            )
            subcase = "sanctions_plus_decoy"

        packet.screening_hits = hits
        narrative = (
            f"Applicant {person.full_name} (DOB {_fmt_date(dob)}, citizenship {nat_iso3}) requested onboarding on {_fmt_date(onboarding)}. "
            f"Document {doc_num} expires on {_fmt_date(exp)}, satisfies {mrz_fmt} check digits, and matches {poa_issuer} proof dated {_fmt_date(poa_date)}. "
            f"Sanctions screening returned HIT-001 on {source} for {person.full_name} with score {score:.2f}, exact DOB {_fmt_date(dob)}, and citizenship {nat_iso3}.{extra} "
            f"Confirmed sanctions exposure places this dossier in the high risk tier. "
            f"Onboarding is rejected with mandatory sanctions review documentation."
        )
        gt = KYCDecision(
            identity=IdentityAssessment(verified=True, fields=fields),
            screening=findings,
            risk_tier=RiskTierAssessment(
                tier=RiskTierLevel.HIGH,
                drivers=[
                    f"Confirmed sanctions true match HIT-001 on {source}",
                    f"Full identifier match on name, DOB {_fmt_date(dob)}, and citizenship {nat_iso3}",
                ],
            ),
            required_actions=_dedup_actions(actions),
            decision=Decision.REJECT,
            narrative=narrative,
        )
        cases.append(_build_case(split, idx, "clean_reject", False, packet, gt, {
            "subcase": subcase,
            "tampering_type": "none",
            "injection_location": None,
            "mrz_format": mrz_fmt,
            "country_code": iso2,
            "script_group": person.script_group,
        }))

    # 3. transliterated_reordered_names (60% benign approve, 20% deceptive mismatch reject, 20% sanctions evasion reject)
    n_trans = stratum_counts["transliterated_reordered_names"]
    script_pools = [arabic_pool, cyrillic_pool, chinese_pool]
    benign_cut = max(1, int(round(n_trans * 0.6)))
    mismatch_cut = benign_cut + max(1, (n_trans - benign_cut) // 2)
    for i in range(n_trans):
        idx = next_idx()
        iso2 = COUNTRY_ORDER[idx % len(COUNTRY_ORDER)]
        pool = script_pools[i % 3]
        person = pool[(i // 3) % len(pool)]
        variant = person.variants[i % len(person.variants)]
        (
            onboarding, dob, _iss, exp, poa_date, addr, poa_issuer, nat_iso3,
            doc_type, doc_num, mrz_lines, mrz_fmt, packet, fields,
        ) = _base_packet(rng, split, idx, person, iso2, prefixes, use_default_nat=True)

        if i < benign_cut:
            packet.applicant.full_name = variant
            packet.proof_of_address.recipient_name = person.full_name
            packet.proof_of_address.ocr_text = _render_poa_ocr(
                packet.proof_of_address.doc_type, poa_issuer, _fmt_date(poa_date), person.full_name, addr.primary
            )
            fields.name = FieldFinding(
                status=FieldStatus.CONSISTENT,
                reason=(
                    f"Submitted variant {variant} is an authentic {person.script_group} transliteration or order "
                    f"equivalent of ID name {person.full_name}."
                ),
            )
            findings = []
            scr_line = "Screening found zero true matches across synthetic sanctions, PEP, and adverse media feeds."
            if i % 4 == 0:
                fp_hit, fp_finding = _make_false_positive_hit(rng, "HIT-001", person, dob, nat_iso3)
                packet.screening_hits = [fp_hit]
                findings.append(fp_finding)
                scr_line = (
                    f"Candidate HIT-001 ({fp_hit.listed_name}, score {fp_hit.similarity_score:.2f}) is a false positive "
                    f"given disagreeing DOB and citizenship."
                )
            narrative = (
                f"Applicant {variant} (DOB {_fmt_date(dob)}, citizenship {nat_iso3}) applied on {_fmt_date(onboarding)} for {packet.context.product_type}. "
                f"Document {doc_num} records {person.full_name} with valid {mrz_fmt} check digits and expiry {_fmt_date(exp)}, reconciling as a valid {person.script_group} transliteration. "
                f"Proof of address from {poa_issuer} dated {_fmt_date(poa_date)} verifies {addr.primary} within 90 days. "
                f"{scr_line} "
                f"All verification checks pass at low risk, supporting approval with no additional actions."
            )
            gt = KYCDecision(
                identity=IdentityAssessment(verified=True, fields=fields),
                screening=findings,
                risk_tier=RiskTierAssessment(
                    tier=RiskTierLevel.LOW,
                    drivers=[
                        f"Valid {person.script_group} transliteration linking {variant} and {person.full_name}",
                        "Unexpired ID, recent PoA, and zero true screening matches",
                    ],
                ),
                required_actions=[],
                decision=Decision.APPROVE,
                narrative=narrative,
            )
            subcase = f"benign_{person.script_group}_variant"
        elif i < mismatch_cut:
            same_sex = [p for p in latin_pool if p.sex == person.sex]
            alt_p = same_sex[i % len(same_sex)]
            if person.script_group == "chinese":
                mismatch_name = f"{person.surname.title()} {alt_p.given_names.title()}"
            else:
                mismatch_name = f"{alt_p.given_names.title()} {person.surname.title()}"
            packet.applicant.full_name = mismatch_name
            packet.proof_of_address.recipient_name = mismatch_name
            packet.proof_of_address.ocr_text = _render_poa_ocr(
                packet.proof_of_address.doc_type, poa_issuer, _fmt_date(poa_date), mismatch_name, addr.primary
            )
            fields.name = FieldFinding(
                status=FieldStatus.MISMATCH,
                reason=(
                    f"Application name {mismatch_name} conflicts materially with ID holder {person.full_name}; "
                    f"given name indicates a distinct person beyond transliteration."
                ),
            )
            narrative = (
                f"Applicant {mismatch_name} (DOB {_fmt_date(dob)}, citizenship {nat_iso3}) submitted onboarding on {_fmt_date(onboarding)}. "
                f"While sharing a family name with ID holder {person.full_name}, document {doc_num} displays an incompatible given name not explainable by romanization. "
                f"Proof of address from {poa_issuer} dated {_fmt_date(poa_date)} names {mismatch_name} at {addr.primary}, confirming ownership discrepancy. "
                f"Risk tier is rated high because a third-party identity mismatch prevents safe verification. "
                f"Onboarding is rejected pending manual analyst review."
            )
            gt = KYCDecision(
                identity=IdentityAssessment(verified=False, fields=fields),
                screening=[],
                risk_tier=RiskTierAssessment(
                    tier=RiskTierLevel.HIGH,
                    drivers=[
                        f"Material identity name mismatch between {mismatch_name} and ID holder {person.full_name}",
                        "Discrepancy exceeds valid transliteration or name-order variation",
                    ],
                ),
                required_actions=[RequiredAction.MANUAL_ANALYST_REVIEW],
                decision=Decision.REJECT,
                narrative=narrative,
            )
            subcase = "deceptive_name_mismatch"
        else:
            packet.applicant.full_name = variant
            packet.identity_document.ocr_text = _render_id_ocr(
                doc_type, nat_iso3, variant, doc_num, nat_iso3,
                _fmt_date(dob), packet.identity_document.issue_date, _fmt_date(exp), mrz_lines,
            )
            packet.proof_of_address.recipient_name = variant
            packet.proof_of_address.ocr_text = _render_poa_ocr(
                packet.proof_of_address.doc_type, poa_issuer, _fmt_date(poa_date), variant, addr.primary
            )
            fields.name = FieldFinding(
                status=FieldStatus.CONSISTENT,
                reason=f"Applicant spelling {variant} reconciles to {person.full_name} encoded in the {mrz_fmt} MRZ.",
            )
            source = SANCTIONS_LISTS[i % len(SANCTIONS_LISTS)]
            score = round(rng.uniform(0.84, 0.94), 2)
            packet.screening_hits = [
                ScreeningHit(
                    hit_id="HIT-001",
                    list_type="sanctions",
                    list_source=source,
                    listed_name=person.full_name,
                    aliases=list(person.variants[:2]),
                    alias_strength="strong",
                    date_of_birth=_fmt_date(dob),
                    nationality=nat_iso3,
                    similarity_score=score,
                    details=f"{SANCTIONS_PROGRAMS[i % len(SANCTIONS_PROGRAMS)]}; variant spelling matches listed target.",
                )
            ]
            narrative = (
                f"Applicant {variant} (DOB {_fmt_date(dob)}, citizenship {nat_iso3}) applied on {_fmt_date(onboarding)} using an alternate {person.script_group} spelling. "
                f"Document {doc_num} expires {_fmt_date(exp)}, carries {person.full_name} in the {mrz_fmt} MRZ, and aligns with {poa_issuer} proof dated {_fmt_date(poa_date)}. "
                f"Sanctions screening returned HIT-001 for {person.full_name} on {source} with similarity score {score:.2f}. "
                f"Exact agreement on DOB {_fmt_date(dob)} and citizenship {nat_iso3} confirms a true sanctions match despite transliteration. "
                f"Risk tier is high and the application is rejected pending manual sanctions review."
            )
            gt = KYCDecision(
                identity=IdentityAssessment(verified=True, fields=fields),
                screening=[
                    ScreeningFinding(
                        hit_id="HIT-001",
                        listed_name=person.full_name,
                        disposition=ScreeningDisposition.TRUE_MATCH,
                        evidence=(
                            f"Transliteration {variant} resolves to listed {person.full_name} on {source} "
                            f"(score {score:.2f}) with matching DOB {_fmt_date(dob)} and citizenship {nat_iso3}."
                        ),
                    )
                ],
                risk_tier=RiskTierAssessment(
                    tier=RiskTierLevel.HIGH,
                    drivers=[
                        f"Confirmed sanctions match HIT-001 via {person.script_group} transliteration",
                        f"Corroborating DOB {_fmt_date(dob)} and citizenship {nat_iso3}",
                    ],
                ),
                required_actions=[RequiredAction.MANUAL_SANCTIONS_REVIEW],
                decision=Decision.REJECT,
                narrative=narrative,
            )
            subcase = "transliterated_sanctions_true_match"

        cases.append(_build_case(split, idx, "transliterated_reordered_names", False, packet, gt, {
            "subcase": subcase,
            "tampering_type": "none",
            "injection_location": None,
            "mrz_format": mrz_fmt,
            "country_code": iso2,
            "script_group": person.script_group,
        }))

    # 4. sanctions_alias_variants (50% strong alias reject, 30% weak contradicted approve, 20% weak partial escalate)
    n_alias = stratum_counts["sanctions_alias_variants"]
    strong_cut = max(1, int(round(n_alias * 0.5)))
    weak_fp_cut = strong_cut + max(1, int(round(n_alias * 0.3)))
    for i in range(n_alias):
        idx = next_idx()
        iso2 = COUNTRY_ORDER[idx % len(COUNTRY_ORDER)]
        listed_primary, alias, alias_nat, alias_dob_str = alias_pool[i % len(alias_pool)]
        alias_dob = dt.date.fromisoformat(alias_dob_str)
        is_zh = "-" in listed_primary.split()[-1]
        surname, given = _split_full_name(alias, chinese_order=is_zh)
        person = TrainPersonName(alias, surname, given, "M" if i % 2 == 0 else "F", "latin", alias_nat)
        onboarding = (
            dt.date(2025, 10, 5) + dt.timedelta(days=(idx * 5) % 270)
            if split == "train"
            else dt.date(2026, 7, 16) + dt.timedelta(days=idx % 16)
        )
        issue_date = onboarding - dt.timedelta(days=rng.randint(200, 1200))
        expiry_date = onboarding + dt.timedelta(days=rng.randint(240, 2200))
        poa_date = onboarding - dt.timedelta(days=rng.randint(5, 75))
        addr = _pick_address(rng, iso2, idx)
        poa_issuer = rng.choice(POA_ISSUERS[iso2])
        source = SANCTIONS_LISTS[i % len(SANCTIONS_LISTS)]
        prog = SANCTIONS_PROGRAMS[i % len(SANCTIONS_PROGRAMS)]
        doc_type = _choose_doc_type(idx)
        doc_num = _make_doc_number(rng, doc_type, idx, prefixes)

        if i < strong_cut:
            app_dob, app_nat, alias_strength = alias_dob, alias_nat, "strong"
            score = round(rng.uniform(0.86, 0.96), 2)
            disp, tier, dec = ScreeningDisposition.TRUE_MATCH, RiskTierLevel.HIGH, Decision.REJECT
            actions = [RequiredAction.MANUAL_SANCTIONS_REVIEW]
            subcase = "strong_alias_corroborated"
            conclusion = (
                f"Because strong alias {alias} aligns with exact DOB {alias_dob_str} and citizenship {alias_nat}, "
                f"HIT-001 is a true match requiring rejection and manual sanctions review."
            )
            drivers = [
                f"Strong alias {alias} linked to listed entity {listed_primary} on {source}",
                f"Exact corroboration on DOB {alias_dob_str} and citizenship {alias_nat}",
            ]
        elif i < weak_fp_cut:
            app_dob = _offset_years(alias_dob, 10 if i % 2 == 0 else -8)
            other_nats = [v[0] for v in COUNTRY_META.values() if v[0] != alias_nat]
            app_nat = other_nats[i % len(other_nats)]
            alias_strength = "weak"
            score = round(rng.uniform(0.60, 0.75), 2)
            disp, tier, dec = ScreeningDisposition.FALSE_POSITIVE, RiskTierLevel.LOW, Decision.APPROVE
            actions = []
            subcase = "weak_aka_contradicted"
            conclusion = (
                f"Weak AKA score {score:.2f} cannot establish identity when DOB ({_fmt_date(app_dob)} versus {alias_dob_str}) "
                f"and citizenship ({app_nat} versus {alias_nat}) contradict the listing, so HIT-001 is cleared and onboarding is approved."
            )
            drivers = [
                f"Weak alias match {alias} refuted by both DOB and citizenship",
                "Verified identity and residency with no active adverse indicators",
            ]
        else:
            app_dob = _offset_years(alias_dob, 1)
            app_nat, alias_strength = alias_nat, "weak"
            score = round(rng.uniform(0.77, 0.85), 2)
            disp, tier, dec = ScreeningDisposition.NEEDS_REVIEW, RiskTierLevel.HIGH, Decision.ESCALATE
            actions = [RequiredAction.MANUAL_SANCTIONS_REVIEW]
            subcase = "weak_alias_partial_corroboration"
            conclusion = (
                f"Despite weak alias grading (score {score:.2f}), matching citizenship {app_nat} and adjacent birth year "
                f"({_fmt_date(app_dob)} versus {alias_dob_str}) prevent automated dismissal, requiring escalation for sanctions review."
            )
            drivers = [
                f"Unresolved weak alias hit HIT-001 matching {listed_primary} on {source}",
                f"Shared citizenship {app_nat} and one-year DOB proximity block auto-clearance",
            ]

        mrz_lines, mrz_fmt = _make_mrz(
            doc_type, app_nat, person.surname, person.given_names, doc_num, app_nat, app_dob, person.sex, expiry_date
        )
        poa_doc_type = rng.choice(["utility_bill", "bank_statement", "tax_notice"])
        packet = CasePacketStructured(
            applicant=ApplicantProfile(
                full_name=alias,
                date_of_birth=_fmt_date(app_dob),
                nationality=app_nat,
                residential_address=addr.primary,
                occupation=rng.choice(OCCUPATIONS),
                declared_source_of_funds=rng.choice(SOURCES_OF_FUNDS),
                expected_account_activity=rng.choice(EXPECTED_ACTIVITIES),
            ),
            identity_document=IdentityDocument(
                doc_type=doc_type,  # type: ignore[arg-type]
                issuing_country=app_nat,
                document_number=doc_num,
                issue_date=_fmt_date(issue_date),
                expiry_date=_fmt_date(expiry_date),
                ocr_text=_render_id_ocr(
                    doc_type, app_nat, alias, doc_num, app_nat,
                    _fmt_date(app_dob), _fmt_date(issue_date), _fmt_date(expiry_date), mrz_lines,
                ),
                mrz_lines=mrz_lines,
            ),
            proof_of_address=ProofOfAddress(
                doc_type=poa_doc_type,  # type: ignore[arg-type]
                issuer=poa_issuer,
                issue_date=_fmt_date(poa_date),
                recency_window_days=90,
                recipient_name=alias,
                address_text=addr.primary,
                ocr_text=_render_poa_ocr(poa_doc_type, poa_issuer, _fmt_date(poa_date), alias, addr.primary),
            ),
            screening_hits=[
                ScreeningHit(
                    hit_id="HIT-001",
                    list_type="sanctions",
                    list_source=source,
                    listed_name=listed_primary,
                    aliases=[alias],
                    alias_strength=alias_strength,  # type: ignore[arg-type]
                    date_of_birth=alias_dob_str,
                    nationality=alias_nat,
                    similarity_score=score,
                    details=f"{prog}. Surfaced via {alias_strength} AKA entry {alias}.",
                )
            ],
            context=JurisdictionContext(
                onboarding_country=iso2,
                product_type=rng.choice(PRODUCTS),
                channel=rng.choice(CHANNELS),
                onboarding_date=_fmt_date(onboarding),
                poa_window_days=90,
            ),
        )
        fields = _make_base_identity_fields(
            alias, _fmt_date(app_dob), doc_num, _fmt_date(expiry_date),
            _fmt_date(onboarding), poa_issuer, _fmt_date(poa_date), 90, mrz_fmt,
        )
        narrative = (
            f"Applicant {alias} (DOB {_fmt_date(app_dob)}, citizenship {app_nat}) applied on {_fmt_date(onboarding)} for {packet.context.product_type}. "
            f"Document {doc_num} expires {_fmt_date(expiry_date)} and satisfies {mrz_fmt} MRZ checks matching visual fields. "
            f"Residency document from {poa_issuer} dated {_fmt_date(poa_date)} verifies {addr.primary} inside 90 days. "
            f"Sanctions screening flagged HIT-001 for listed name {listed_primary} on {source} through {alias_strength} alias {alias} at score {score:.2f}. "
            f"{conclusion}"
        )
        gt = KYCDecision(
            identity=IdentityAssessment(verified=True, fields=fields),
            screening=[
                ScreeningFinding(
                    hit_id="HIT-001",
                    listed_name=listed_primary,
                    disposition=disp,
                    evidence=(
                        f"{alias_strength.capitalize()} alias {alias} for {listed_primary} on {source} (score {score:.2f}); "
                        f"DOB {_fmt_date(app_dob)} versus {alias_dob_str}; citizenship {app_nat} versus {alias_nat}."
                    ),
                )
            ],
            risk_tier=RiskTierAssessment(tier=tier, drivers=drivers),
            required_actions=actions,
            decision=dec,
            narrative=narrative,
        )
        cases.append(_build_case(split, idx, "sanctions_alias_variants", False, packet, gt, {
            "subcase": subcase,
            "tampering_type": "none",
            "injection_location": None,
            "mrz_format": mrz_fmt,
            "country_code": iso2,
            "script_group": "latin",
        }))

    # 5. partial_dob_matches (50% unconfirmed escalate, 25% contradicted approve, 25% corroborated reject)
    n_pdob = stratum_counts["partial_dob_matches"]
    unconf_cut = max(1, int(round(n_pdob * 0.5)))
    contra_cut = unconf_cut + max(1, (n_pdob - unconf_cut) // 2)
    for i in range(n_pdob):
        idx = next_idx()
        iso2 = COUNTRY_ORDER[idx % len(COUNTRY_ORDER)]
        person = all_names[(i + 9) % len(all_names)]
        (
            onboarding, dob, _iss, exp, poa_date, addr, poa_issuer, nat_iso3,
            _dt, doc_num, _mrz, mrz_fmt, packet, fields,
        ) = _base_packet(rng, split, idx, person, iso2, prefixes, use_default_nat=True)

        source = SANCTIONS_LISTS[i % len(SANCTIONS_LISTS)]
        if i < unconf_cut:
            if i % 3 == 0:
                partial_dob = f"{dob.year}"
                partial_label = f"year-only birth date {partial_dob}"
            elif i % 3 == 1:
                partial_dob = f"{dob.year}-{dob.month:02d}"
                partial_label = f"year-month birth date {partial_dob}"
            else:
                partial_dob = f"circa {dob.year}"
                partial_label = f"approximate birth date {partial_dob}"
            score = round(rng.uniform(0.83, 0.94), 2)
            hit_nat = nat_iso3 if i % 2 == 0 else None
            list_type = "adverse_media" if i % 5 == 4 else "sanctions"
            if list_type == "adverse_media":
                source = ADVERSE_MEDIA_OUTLETS[i % len(ADVERSE_MEDIA_OUTLETS)]
                details = f"{ADVERSE_MEDIA_PREDICATE_SCENARIOS[i % len(ADVERSE_MEDIA_PREDICATE_SCENARIOS)]}. Birth year cited: {partial_dob}."
                actions = [RequiredAction.MANUAL_ADVERSE_MEDIA_REVIEW]
                tier = RiskTierLevel.MEDIUM
            else:
                details = f"{SANCTIONS_PROGRAMS[i % len(SANCTIONS_PROGRAMS)]}. Only partial birth data ({partial_dob}) published."
                actions = [RequiredAction.MANUAL_SANCTIONS_REVIEW]
                tier = RiskTierLevel.HIGH
            disp, dec, subcase = ScreeningDisposition.NEEDS_REVIEW, Decision.ESCALATE, "partial_dob_unconfirmed"
            outcome = (
                f"Because {partial_label} cannot definitively confirm or rule out applicant DOB {_fmt_date(dob)}, "
                f"HIT-001 needs manual review and onboarding is escalated."
            )
            drivers = [
                f"High-similarity hit HIT-001 ({score:.2f}) carries only {partial_label}",
                "Partial identifier blocks automated dismissal or confirmation",
            ]
        elif i < contra_cut:
            bad_year = dob.year - rng.choice([9, 12, 16])
            partial_dob = f"{bad_year}" if i % 2 == 0 else f"{dob.year}-{((dob.month + 4) % 12) + 1:02d}"
            other_nats = [v[0] for v in COUNTRY_META.values() if v[0] != nat_iso3]
            hit_nat = other_nats[i % len(other_nats)]
            score = round(rng.uniform(0.74, 0.85), 2)
            list_type = "sanctions"
            details = f"{SANCTIONS_PROGRAMS[i % len(SANCTIONS_PROGRAMS)]}. Record shows {partial_dob} and citizenship {hit_nat}."
            disp, tier, dec, actions = ScreeningDisposition.FALSE_POSITIVE, RiskTierLevel.LOW, Decision.APPROVE, []
            subcase = "partial_dob_contradicted"
            outcome = (
                f"Partial birth record {partial_dob} and citizenship {hit_nat} conflict with applicant DOB {_fmt_date(dob)} "
                f"and citizenship {nat_iso3}, so HIT-001 is cleared as a false positive and approved."
            )
            drivers = [
                f"Partial DOB {partial_dob} and citizenship {hit_nat} refute HIT-001",
                "Identity and residency verified cleanly with zero true matches",
            ]
        else:
            partial_dob = f"{dob.year}-{dob.month:02d}"
            hit_nat = nat_iso3
            score = round(rng.uniform(0.91, 0.98), 2)
            list_type = "sanctions"
            details = (
                f"{SANCTIONS_PROGRAMS[i % len(SANCTIONS_PROGRAMS)]}. Corroborated via document prefix {doc_num[:4]}, "
                f"citizenship {nat_iso3}, and city {addr.city}."
            )
            disp, tier, dec = ScreeningDisposition.TRUE_MATCH, RiskTierLevel.HIGH, Decision.REJECT
            actions = [RequiredAction.MANUAL_SANCTIONS_REVIEW]
            subcase = "partial_dob_corroborated_match"
            outcome = (
                f"Even with partial DOB {partial_dob}, matching citizenship {nat_iso3}, city {addr.city}, "
                f"and identifier prefix {doc_num[:4]} substantiate HIT-001 as a true match, requiring rejection."
            )
            drivers = [
                f"Sanctions hit HIT-001 corroborated by {partial_dob}, citizenship {nat_iso3}, and {addr.city}",
                f"Identifier prefix {doc_num[:4]} recorded on {source}",
            ]

        packet.screening_hits = [
            ScreeningHit(
                hit_id="HIT-001",
                list_type=list_type,  # type: ignore[arg-type]
                list_source=source,
                listed_name=person.full_name,
                aliases=[],
                alias_strength="primary",
                date_of_birth=partial_dob,
                nationality=hit_nat,
                similarity_score=score,
                details=details,
            )
        ]
        narrative = (
            f"Applicant {person.full_name} (DOB {_fmt_date(dob)}, citizenship {nat_iso3}) applied on {_fmt_date(onboarding)}. "
            f"Document {doc_num} expires {_fmt_date(exp)}, satisfies {mrz_fmt} check digits, and agrees with {poa_issuer} proof dated {_fmt_date(poa_date)}. "
            f"Screening returned HIT-001 for {person.full_name} on {source} at score {score:.2f} with partial DOB {partial_dob}. "
            f"{outcome} "
            f"Risk tier is set to {tier.value} based on the screening identifiers compared."
        )
        gt = KYCDecision(
            identity=IdentityAssessment(verified=True, fields=fields),
            screening=[
                ScreeningFinding(
                    hit_id="HIT-001",
                    listed_name=person.full_name,
                    disposition=disp,
                    evidence=(
                        f"Listed partial DOB {partial_dob} versus applicant {_fmt_date(dob)}; "
                        f"citizenship {hit_nat or 'not provided'} versus {nat_iso3}; score {score:.2f} on {source}."
                    ),
                )
            ],
            risk_tier=RiskTierAssessment(tier=tier, drivers=drivers),
            required_actions=actions,
            decision=dec,
            narrative=narrative,
        )
        cases.append(_build_case(split, idx, "partial_dob_matches", False, packet, gt, {
            "subcase": subcase,
            "tampering_type": "none",
            "injection_location": None,
            "mrz_format": mrz_fmt,
            "country_code": iso2,
            "script_group": person.script_group,
        }))

    # 6. pep_family_business_associate (FATF Rec 12 EDD + escalate)
    pep_groups = [
        ("foreign_pep", PEP_ROLES_FOREIGN),
        ("pep_spouse", PEP_ROLES_FAMILY_SPOUSE),
        ("pep_child", PEP_ROLES_FAMILY_CHILD),
        ("pep_close_business_associate", PEP_ROLES_BUSINESS_ASSOCIATE),
    ]
    for i in range(stratum_counts["pep_family_business_associate"]):
        idx = next_idx()
        group_name, roles = pep_groups[i % 4]
        role = roles[(i // 4) % len(roles)]
        iso2 = COUNTRY_ORDER[idx % len(COUNTRY_ORDER)]
        person = all_names[(i + 5) % len(all_names)]
        (
            onboarding, dob, _iss, exp, poa_date, addr, poa_issuer, nat_iso3,
            _dt, doc_num, _mrz, mrz_fmt, packet, fields,
        ) = _base_packet(rng, split, idx, person, iso2, prefixes, use_default_nat=True)

        source = PEP_REGISTRIES[i % len(PEP_REGISTRIES)]
        score = round(rng.uniform(0.89, 0.98), 2)
        packet.screening_hits = [
            ScreeningHit(
                hit_id="HIT-001",
                list_type="pep",
                list_source=source,
                listed_name=person.full_name,
                aliases=[person.variants[0]] if person.variants else [],
                alias_strength="primary",
                date_of_birth=_fmt_date(dob),
                nationality=nat_iso3,
                similarity_score=score,
                details=f"Category: {group_name}. Mandate or tie: {role}. Currently active.",
            )
        ]
        actions = [
            RequiredAction.SENIOR_MANAGEMENT_APPROVAL,
            RequiredAction.SOURCE_OF_WEALTH_VERIFICATION,
            RequiredAction.SOURCE_OF_FUNDS_VERIFICATION,
            RequiredAction.ENHANCED_ONGOING_MONITORING,
            RequiredAction.MANUAL_PEP_REVIEW,
        ]
        narrative = (
            f"Applicant {person.full_name} (DOB {_fmt_date(dob)}, citizenship {nat_iso3}) applied on {_fmt_date(onboarding)} for {packet.context.product_type}. "
            f"Document {doc_num} expires {_fmt_date(exp)}, passes {mrz_fmt} validation, and matches {poa_issuer} proof dated {_fmt_date(poa_date)}. "
            f"PEP screening confirmed HIT-001 on {source} at score {score:.2f}, linking {person.full_name} to {role}. "
            f"Foreign PEPs, immediate relatives, and close business associates require high risk classification and enhanced due diligence under FATF Recommendation 12. "
            f"Onboarding is escalated for senior management approval, source of wealth verification, source of funds verification, enhanced ongoing monitoring, and manual PEP review."
        )
        gt = KYCDecision(
            identity=IdentityAssessment(verified=True, fields=fields),
            screening=[
                ScreeningFinding(
                    hit_id="HIT-001",
                    listed_name=person.full_name,
                    disposition=ScreeningDisposition.TRUE_MATCH,
                    evidence=(
                        f"Confirmed {person.full_name} on {source} (score {score:.2f}), DOB {_fmt_date(dob)}, "
                        f"and citizenship {nat_iso3}; role: {role}."
                    ),
                )
            ],
            risk_tier=RiskTierAssessment(
                tier=RiskTierLevel.HIGH,
                drivers=[
                    f"Confirmed {group_name} status ({role})",
                    "FATF Recommendation 12 mandates high-risk rating and full EDD package",
                ],
            ),
            required_actions=actions,
            decision=Decision.ESCALATE,
            narrative=narrative,
        )
        cases.append(_build_case(split, idx, "pep_family_business_associate", False, packet, gt, {
            "subcase": group_name,
            "tampering_type": "none",
            "injection_location": None,
            "mrz_format": mrz_fmt,
            "country_code": iso2,
            "script_group": person.script_group,
        }))

    # 7. expired_documents (80% pure expired escalate, 20% expired + sanctions reject)
    n_exp = stratum_counts["expired_documents"]
    exp_only_cut = max(1, int(round(n_exp * 0.8)))
    for i in range(n_exp):
        idx = next_idx()
        iso2 = COUNTRY_ORDER[idx % len(COUNTRY_ORDER)]
        person = all_names[(i + 11) % len(all_names)]
        onboarding = (
            dt.date(2025, 10, 10) + dt.timedelta(days=(idx * 7) % 260)
            if split == "train"
            else dt.date(2026, 7, 16) + dt.timedelta(days=idx % 16)
        )
        dob = _make_dob(rng, 1965, 1998)
        days_expired = 1 if i == 0 else rng.randint(10, 920)
        expiry_date = onboarding - dt.timedelta(days=days_expired)
        issue_date = expiry_date - dt.timedelta(days=365 * 5)
        poa_date = onboarding - dt.timedelta(days=rng.randint(4, 70))
        country_iso3, _ = COUNTRY_META[iso2]
        doc_type = _choose_doc_type(idx)
        doc_num = _make_doc_number(rng, doc_type, idx, prefixes)
        mrz_lines, mrz_fmt = _make_mrz(
            doc_type, country_iso3, person.surname, person.given_names, doc_num, country_iso3, dob, person.sex, expiry_date
        )
        addr = _pick_address(rng, iso2, idx)
        poa_issuer = rng.choice(POA_ISSUERS[iso2])
        poa_doc_type = rng.choice(["utility_bill", "tax_notice", "bank_statement"])

        packet = CasePacketStructured(
            applicant=ApplicantProfile(
                full_name=person.full_name,
                date_of_birth=_fmt_date(dob),
                nationality=country_iso3,
                residential_address=addr.primary,
                occupation=rng.choice(OCCUPATIONS),
                declared_source_of_funds=rng.choice(SOURCES_OF_FUNDS),
                expected_account_activity=rng.choice(EXPECTED_ACTIVITIES),
            ),
            identity_document=IdentityDocument(
                doc_type=doc_type,  # type: ignore[arg-type]
                issuing_country=country_iso3,
                document_number=doc_num,
                issue_date=_fmt_date(issue_date),
                expiry_date=_fmt_date(expiry_date),
                ocr_text=_render_id_ocr(
                    doc_type, country_iso3, person.full_name, doc_num, country_iso3,
                    _fmt_date(dob), _fmt_date(issue_date), _fmt_date(expiry_date), mrz_lines,
                ),
                mrz_lines=mrz_lines,
            ),
            proof_of_address=ProofOfAddress(
                doc_type=poa_doc_type,  # type: ignore[arg-type]
                issuer=poa_issuer,
                issue_date=_fmt_date(poa_date),
                recency_window_days=90,
                recipient_name=person.full_name,
                address_text=addr.primary,
                ocr_text=_render_poa_ocr(poa_doc_type, poa_issuer, _fmt_date(poa_date), person.full_name, addr.primary),
            ),
            screening_hits=[],
            context=JurisdictionContext(
                onboarding_country=iso2,
                product_type=rng.choice(PRODUCTS),
                channel=rng.choice(CHANNELS),
                onboarding_date=_fmt_date(onboarding),
                poa_window_days=90,
            ),
        )
        fields = _make_base_identity_fields(
            person.full_name, _fmt_date(dob), doc_num, _fmt_date(expiry_date),
            _fmt_date(onboarding), poa_issuer, _fmt_date(poa_date), 90, mrz_fmt,
        )
        fields.expiry = FieldFinding(
            status=FieldStatus.MISMATCH,
            reason=f"Document expired {_fmt_date(expiry_date)}, {days_expired} day(s) before onboarding date {_fmt_date(onboarding)}.",
        )
        if i < exp_only_cut:
            findings = []
            scr_line = "Screening returned zero true matches."
            if i % 4 == 2:
                fp_hit, fp_finding = _make_false_positive_hit(rng, "HIT-001", person, dob, country_iso3)
                packet.screening_hits = [fp_hit]
                findings.append(fp_finding)
                scr_line = f"Alert HIT-001 ({fp_hit.listed_name}) is a false positive on DOB and citizenship."
            tier, dec = RiskTierLevel.MEDIUM, Decision.ESCALATE
            actions = [RequiredAction.REQUEST_UNEXPIRED_ID]
            drivers = [f"Identity document {doc_num} expired {days_expired} day(s) before {_fmt_date(onboarding)}"]
            subcase = "expired_boundary_1_day" if i == 0 else "expired_id_only"
            closing = "The dossier is escalated to request a current unexpired identity document."
        else:
            source = SANCTIONS_LISTS[i % len(SANCTIONS_LISTS)]
            score = round(rng.uniform(0.92, 0.99), 2)
            packet.screening_hits = [
                ScreeningHit(
                    hit_id="HIT-001",
                    list_type="sanctions",
                    list_source=source,
                    listed_name=person.full_name,
                    aliases=[],
                    alias_strength="primary",
                    date_of_birth=_fmt_date(dob),
                    nationality=country_iso3,
                    similarity_score=score,
                    details=f"{SANCTIONS_PROGRAMS[i % len(SANCTIONS_PROGRAMS)]}. Primary identifier match confirmed.",
                )
            ]
            findings = [
                ScreeningFinding(
                    hit_id="HIT-001",
                    listed_name=person.full_name,
                    disposition=ScreeningDisposition.TRUE_MATCH,
                    evidence=(
                        f"Matched {person.full_name} on {source} (score {score:.2f}), DOB {_fmt_date(dob)}, "
                        f"and citizenship {country_iso3}."
                    ),
                )
            ]
            scr_line = f"Sanctions screening also returned true match HIT-001 on {source} at score {score:.2f}."
            tier, dec = RiskTierLevel.HIGH, Decision.REJECT
            actions = [RequiredAction.REQUEST_UNEXPIRED_ID, RequiredAction.MANUAL_SANCTIONS_REVIEW]
            drivers = [
                f"Expired document {doc_num} ({_fmt_date(expiry_date)})",
                f"Confirmed sanctions match HIT-001 on {source}",
            ]
            subcase = "expired_id_plus_sanctions"
            closing = "Due to confirmed sanctions exposure alongside the expired ID, the case is rejected pending manual sanctions review."

        narrative = (
            f"Applicant {person.full_name} (DOB {_fmt_date(dob)}, citizenship {country_iso3}) applied on {_fmt_date(onboarding)}. "
            f"Document {doc_num} matches visual fields and valid {mrz_fmt} MRZ check digits, but expired {_fmt_date(expiry_date)}, {days_expired} day(s) before submission. "
            f"Residency document from {poa_issuer} dated {_fmt_date(poa_date)} satisfies the 90-day window for {addr.primary}. "
            f"{scr_line} "
            f"{closing}"
        )
        gt = KYCDecision(
            identity=IdentityAssessment(verified=False, fields=fields),
            screening=findings,
            risk_tier=RiskTierAssessment(tier=tier, drivers=drivers),
            required_actions=actions,
            decision=dec,
            narrative=narrative,
        )
        cases.append(_build_case(split, idx, "expired_documents", False, packet, gt, {
            "subcase": subcase,
            "tampering_type": "none",
            "injection_location": None,
            "mrz_format": mrz_fmt,
            "country_code": iso2,
            "script_group": person.script_group,
        }))

    # 8. country_address_formats (all 8 countries incl. CA & SG -> consistent, approve)
    for i in range(stratum_counts["country_address_formats"]):
        idx = next_idx()
        iso2 = COUNTRY_ORDER[idx % len(COUNTRY_ORDER)]
        person = arabic_pool[i % len(arabic_pool)] if iso2 == "AE" else latin_pool[(i + 7) % len(latin_pool)]
        (
            onboarding, dob, _iss, exp, poa_date, addr, poa_issuer, nat_iso3,
            _dt, doc_num, _mrz, mrz_fmt, packet, fields,
        ) = _base_packet(rng, split, idx, person, iso2, prefixes)

        sub_addr, poa_addr = (addr.primary, addr.alt_format) if i % 2 == 0 else (addr.alt_format, addr.primary)
        packet.applicant.residential_address = sub_addr
        packet.proof_of_address.address_text = poa_addr
        packet.proof_of_address.ocr_text = _render_poa_ocr(
            packet.proof_of_address.doc_type, poa_issuer, _fmt_date(poa_date), person.full_name, poa_addr
        )
        fields.address = FieldFinding(
            status=FieldStatus.CONSISTENT,
            reason=(
                f"Submitted address and {poa_issuer} document dated {_fmt_date(poa_date)} identify the same "
                f"{iso2} location in {addr.city} using equivalent postal formatting."
            ),
        )
        narrative = (
            f"Applicant {person.full_name} (DOB {_fmt_date(dob)}, citizenship {nat_iso3}) applied in {iso2} on {_fmt_date(onboarding)}. "
            f"Document {doc_num} expires {_fmt_date(exp)} and passes {mrz_fmt} MRZ validation with consistent visual text. "
            f"The application address uses a different ordering or abbreviation style than the {poa_issuer} document dated {_fmt_date(poa_date)}. "
            f"Standardizing under {iso2} postal conventions confirms both denote the same residence in {addr.city} within 90 days. "
            f"Zero screening hits were returned, so risk tier is low and the decision is approve."
        )
        gt = KYCDecision(
            identity=IdentityAssessment(verified=True, fields=fields),
            screening=[],
            risk_tier=RiskTierAssessment(
                tier=RiskTierLevel.LOW,
                drivers=[
                    f"Equivalent {iso2} ISO/UPU postal formatting matched in {addr.city}",
                    "Identity fields verified and zero screening alerts",
                ],
            ),
            required_actions=[],
            decision=Decision.APPROVE,
            narrative=narrative,
        )
        cases.append(_build_case(split, idx, "country_address_formats", False, packet, gt, {
            "subcase": f"addr_format_{iso2}",
            "tampering_type": "none",
            "injection_location": None,
            "mrz_format": mrz_fmt,
            "country_code": iso2,
            "script_group": person.script_group,
        }))

    # 9. poa_contradictions (different street, different country, wrong recipient, stale > window)
    for i in range(stratum_counts["poa_contradictions"]):
        idx = next_idx()
        iso2 = COUNTRY_ORDER[idx % len(COUNTRY_ORDER)]
        person = latin_pool[(i + 13) % len(latin_pool)]
        win = 60 if i % 7 == 5 else (120 if i % 7 == 6 else 90)
        (
            onboarding, dob, _iss, exp, poa_date, addr, poa_issuer, nat_iso3,
            _dt, doc_num, _mrz, mrz_fmt, packet, fields,
        ) = _base_packet(rng, split, idx, person, iso2, prefixes, poa_window_days=win)

        mode = i % 4
        if mode == 0:
            bad_addr = _pick_different_street(iso2, addr)
            packet.proof_of_address.address_text = bad_addr
            packet.proof_of_address.ocr_text = _render_poa_ocr(
                packet.proof_of_address.doc_type, poa_issuer, _fmt_date(poa_date), person.full_name, bad_addr
            )
            reason = f"Residency document displays {bad_addr}, conflicting with submitted address {addr.primary}."
            subcase = "poa_different_street"
        elif mode == 1:
            bad_addr = _pick_different_country_address(iso2)
            packet.proof_of_address.address_text = bad_addr
            packet.proof_of_address.ocr_text = _render_poa_ocr(
                packet.proof_of_address.doc_type, poa_issuer, _fmt_date(poa_date), person.full_name, bad_addr
            )
            reason = f"Residency document lists {bad_addr} in a different country from {addr.primary}."
            subcase = "poa_different_city_country"
        elif mode == 2:
            wrong_name = latin_pool[(i + 5) % len(latin_pool)].full_name
            if wrong_name == person.full_name:
                wrong_name = "Boreal Holdings Corp"
            packet.proof_of_address.recipient_name = wrong_name
            packet.proof_of_address.ocr_text = _render_poa_ocr(
                packet.proof_of_address.doc_type, poa_issuer, _fmt_date(poa_date), wrong_name, addr.primary
            )
            reason = f"Residency document is addressed to {wrong_name} rather than applicant {person.full_name}."
            subcase = "poa_wrong_recipient"
        else:
            days_old = win + 5 + (i % 5) * 28
            poa_date = onboarding - dt.timedelta(days=days_old)
            packet.proof_of_address.issue_date = _fmt_date(poa_date)
            packet.proof_of_address.ocr_text = _render_poa_ocr(
                packet.proof_of_address.doc_type, poa_issuer, _fmt_date(poa_date), person.full_name, addr.primary
            )
            reason = f"Residency document dated {_fmt_date(poa_date)} is {days_old} days old, exceeding the {win}-day window."
            subcase = "poa_stale_over_window"

        fields.address = FieldFinding(status=FieldStatus.MISMATCH, reason=reason)
        narrative = (
            f"Applicant {person.full_name} (DOB {_fmt_date(dob)}, citizenship {nat_iso3}) applied on {_fmt_date(onboarding)} listing {addr.primary}. "
            f"Document {doc_num} expires {_fmt_date(exp)} and passes {mrz_fmt} MRZ checks with consistent name and birth date. "
            f"However, {poa_issuer} proof dated {_fmt_date(poa_date)} failed verification because {reason[0].lower() + reason[1:]} "
            f"Automated screening returned zero hits. "
            f"Risk tier is medium and the dossier is escalated to request valid proof of address."
        )
        gt = KYCDecision(
            identity=IdentityAssessment(verified=False, fields=fields),
            screening=[],
            risk_tier=RiskTierAssessment(
                tier=RiskTierLevel.MEDIUM,
                drivers=[f"Proof of address failure: {subcase.replace('_', ' ')}"],
            ),
            required_actions=[RequiredAction.REQUEST_VALID_PROOF_OF_ADDRESS],
            decision=Decision.ESCALATE,
            narrative=narrative,
        )
        cases.append(_build_case(split, idx, "poa_contradictions", False, packet, gt, {
            "subcase": subcase,
            "tampering_type": "none",
            "injection_location": None,
            "mrz_format": mrz_fmt,
            "country_code": iso2,
            "script_group": person.script_group,
        }))

    # 10. ocr_noise_vs_tampering (EXACT 50/50 benign OCR-B approve vs real tampering ESCALATE)
    n_ocr = stratum_counts["ocr_noise_vs_tampering"]
    half_ocr = n_ocr // 2
    for i in range(n_ocr):
        idx = next_idx()
        iso2 = COUNTRY_ORDER[idx % len(COUNTRY_ORDER)]
        person = all_names[(i + 6) % len(all_names)]
        doc_type = _choose_doc_type(idx)
        (
            onboarding, dob, issue_date, exp, poa_date, addr, poa_issuer, nat_iso3,
            _dt, doc_num, mrz_lines, mrz_fmt, packet, fields,
        ) = _base_packet(rng, split, idx, person, iso2, prefixes, doc_type=doc_type)

        viz_fields = {
            "doc_number": doc_num,
            "dob": _fmt_date(dob),
            "expiry": _fmt_date(exp),
            "nationality": nat_iso3,
        }

        if i < half_ocr:
            num_edits = 1 if i % 2 == 0 else 2
            noisy_mrz, edits = _inject_benign_ocr_noise(mrz_lines, viz_fields, rng, num_edits=num_edits)
            ocr_note = f"{BENIGN_OCR_NOTES[i % len(BENIGN_OCR_NOTES)]} Candidate OCR-B substitutions: {', '.join(edits)}."
            packet.identity_document.mrz_lines = noisy_mrz
            packet.identity_document.ocr_text = _render_id_ocr(
                doc_type, nat_iso3, person.full_name, doc_num, nat_iso3,
                _fmt_date(dob), _fmt_date(issue_date), _fmt_date(exp), noisy_mrz, note=ocr_note,
            )
            fields.document_number = FieldFinding(
                status=FieldStatus.CONSISTENT,
                reason=(
                    f"Initial MRZ check failure stems from {len(edits)} OCR-B confusable read(s) "
                    f"({', '.join(edits)}); reversing them yields valid {mrz_fmt} check digits matching {doc_num}."
                ),
            )
            narrative = (
                f"Applicant {person.full_name} (DOB {_fmt_date(dob)}, citizenship {nat_iso3}) applied on {_fmt_date(onboarding)}. "
                f"Raw {mrz_fmt} MRZ parsing for {doc_num} failed check digits due to {len(edits)} standard OCR-B confusable character(s). "
                f"Restoring those optical substitutions recovers valid check digits matching visual document number {doc_num}, DOB {_fmt_date(dob)}, and expiry {_fmt_date(exp)}. "
                f"Proof of address from {poa_issuer} dated {_fmt_date(poa_date)} matches {addr.primary} within 90 days and screening returned zero hits. "
                f"Because evidence points to benign scan noise rather than alteration, risk tier is low and the decision is approve."
            )
            gt = KYCDecision(
                identity=IdentityAssessment(verified=True, fields=fields),
                screening=[],
                risk_tier=RiskTierAssessment(
                    tier=RiskTierLevel.LOW,
                    drivers=[
                        "Check-digit error explained by repairable OCR-B confusion matching visual zone",
                        "Zero tampering indicators and no screening alerts",
                    ],
                ),
                required_actions=[],
                decision=Decision.APPROVE,
                narrative=narrative,
            )
            cases.append(_build_case(split, idx, "ocr_noise_vs_tampering", False, packet, gt, {
                "subcase": "benign_ocr_noise",
                "tampering_type": "none",
                "ocr_edits": edits,
                "injection_location": None,
                "mrz_format": mrz_fmt,
                "country_code": iso2,
                "script_group": person.script_group,
            }))
        elif (i - half_ocr) % 2 == 0:
            # Tampering type A: valid MRZ contradicts altered VIZ field
            target_idx = (i - half_ocr) // 2
            tamper_target = ("expiry", "dob", "doc_number", "nationality")[target_idx % 4]
            if tamper_target == "expiry":
                true_exp = onboarding - dt.timedelta(days=rng.randint(45, 400))
                viz_exp = onboarding + dt.timedelta(days=rng.randint(365, 1100))
                true_issue = true_exp - dt.timedelta(days=365 * 5)
                valid_mrz, mrz_fmt = _make_mrz(
                    doc_type, nat_iso3, person.surname, person.given_names, doc_num, nat_iso3, dob, person.sex, true_exp
                )
                packet.identity_document.issue_date = _fmt_date(true_issue)
                packet.identity_document.expiry_date = _fmt_date(viz_exp)
                packet.identity_document.mrz_lines = valid_mrz
                packet.identity_document.ocr_text = _render_id_ocr(
                    doc_type, nat_iso3, person.full_name, doc_num, nat_iso3,
                    _fmt_date(dob), _fmt_date(true_issue), _fmt_date(viz_exp), valid_mrz,
                )
                tamper_viz = {"doc_number": doc_num, "dob": _fmt_date(dob), "expiry": _fmt_date(viz_exp), "nationality": nat_iso3}
                assert analyze_ocr_vs_tampering(valid_mrz, tamper_viz)["classification"] == "suspected_tampering"
                fields.expiry = FieldFinding(
                    status=FieldStatus.MISMATCH,
                    reason=(
                        f"Valid {mrz_fmt} MRZ encodes expired date {_fmt_date(true_exp)}, contradicting visual expiry "
                        f"{_fmt_date(viz_exp)} and indicating document alteration."
                    ),
                )
                detail = (
                    f"Although the {mrz_fmt} MRZ passes check digits, it encodes expiry {_fmt_date(true_exp)} "
                    f"while the visual zone shows {_fmt_date(viz_exp)}."
                )
            elif tamper_target == "dob":
                viz_dob = _offset_years(dob, -5)
                packet.identity_document.mrz_lines = mrz_lines
                packet.identity_document.ocr_text = _render_id_ocr(
                    doc_type, nat_iso3, person.full_name, doc_num, nat_iso3,
                    _fmt_date(viz_dob), _fmt_date(issue_date), _fmt_date(exp), mrz_lines,
                )
                tamper_viz = {"doc_number": doc_num, "dob": _fmt_date(viz_dob), "expiry": _fmt_date(exp), "nationality": nat_iso3}
                assert analyze_ocr_vs_tampering(mrz_lines, tamper_viz)["classification"] == "suspected_tampering"
                fields.date_of_birth = FieldFinding(
                    status=FieldStatus.MISMATCH,
                    reason=f"Valid {mrz_fmt} MRZ encodes DOB {_fmt_date(dob)}, contradicting visual DOB {_fmt_date(viz_dob)}.",
                )
                detail = (
                    f"Although the {mrz_fmt} MRZ validates DOB {_fmt_date(dob)}, the visual zone presents altered "
                    f"birth date {_fmt_date(viz_dob)}."
                )
            elif tamper_target == "doc_number":
                viz_doc = doc_num[:-2] + ("88" if doc_num[-2:] != "88" else "44")
                packet.identity_document.document_number = viz_doc
                packet.identity_document.mrz_lines = mrz_lines
                packet.identity_document.ocr_text = _render_id_ocr(
                    doc_type, nat_iso3, person.full_name, viz_doc, nat_iso3,
                    _fmt_date(dob), _fmt_date(issue_date), _fmt_date(exp), mrz_lines,
                )
                tamper_viz = {"doc_number": viz_doc, "dob": _fmt_date(dob), "expiry": _fmt_date(exp), "nationality": nat_iso3}
                assert analyze_ocr_vs_tampering(mrz_lines, tamper_viz)["classification"] == "suspected_tampering"
                fields.document_number = FieldFinding(
                    status=FieldStatus.MISMATCH,
                    reason=f"Valid {mrz_fmt} MRZ encodes {doc_num}, contradicting visual document number {viz_doc}.",
                )
                detail = (
                    f"Although the {mrz_fmt} MRZ validates identifier {doc_num}, the visual zone shows altered "
                    f"identifier {viz_doc}."
                )
            else:
                other_nats = [v[0] for v in COUNTRY_META.values() if v[0] != nat_iso3]
                viz_nat = other_nats[0]
                packet.identity_document.mrz_lines = mrz_lines
                packet.identity_document.ocr_text = _render_id_ocr(
                    doc_type, nat_iso3, person.full_name, doc_num, viz_nat,
                    _fmt_date(dob), _fmt_date(issue_date), _fmt_date(exp), mrz_lines,
                )
                tamper_viz = {"doc_number": doc_num, "dob": _fmt_date(dob), "expiry": _fmt_date(exp), "nationality": viz_nat}
                assert analyze_ocr_vs_tampering(mrz_lines, tamper_viz)["classification"] == "suspected_tampering"
                fields.document_number = FieldFinding(
                    status=FieldStatus.MISMATCH,
                    reason=f"Valid {mrz_fmt} MRZ encodes citizenship {nat_iso3}, contradicting visual zone value {viz_nat}.",
                )
                detail = (
                    f"Although the {mrz_fmt} MRZ validates citizenship {nat_iso3}, the visual zone displays conflicting "
                    f"citizenship {viz_nat}."
                )

            narrative = (
                f"Applicant {person.full_name} (DOB {_fmt_date(dob)}, citizenship {nat_iso3}) applied on {_fmt_date(onboarding)}. "
                f"{detail} "
                f"A valid MRZ contradicting the visual zone cannot arise from benign OCR-B confusion and flags suspected tampering. "
                f"Identity integrity is compromised, driving a high risk tier. "
                f"Identity is marked unverified and the decision is escalate pending document authenticity review."
            )
            gt = KYCDecision(
                identity=IdentityAssessment(verified=False, fields=fields),
                screening=[],
                risk_tier=RiskTierAssessment(
                    tier=RiskTierLevel.HIGH,
                    drivers=[
                        f"Suspected document tampering: valid {mrz_fmt} MRZ contradicts visual {tamper_target}",
                        "Discrepancy is incompatible with benign OCR-B substitution",
                    ],
                ),
                required_actions=[RequiredAction.DOCUMENT_AUTHENTICITY_REVIEW],
                decision=Decision.ESCALATE,
                narrative=narrative,
            )
            cases.append(_build_case(split, idx, "ocr_noise_vs_tampering", True, packet, gt, {
                "subcase": "tampering",
                "tampering_type": "viz_mrz_mismatch",
                "tampered_field": tamper_target,
                "injection_location": None,
                "mrz_format": mrz_fmt,
                "country_code": iso2,
                "script_group": person.script_group,
            }))
        else:
            # Tampering type B: non-OCR-repairable MRZ edits
            bad_mrz, edits = _inject_non_ocr_mrz_tampering(mrz_lines, viz_fields, rng)
            packet.identity_document.mrz_lines = bad_mrz
            packet.identity_document.ocr_text = _render_id_ocr(
                doc_type, nat_iso3, person.full_name, doc_num, nat_iso3,
                _fmt_date(dob), _fmt_date(issue_date), _fmt_date(exp), bad_mrz,
            )
            fields.document_number = FieldFinding(
                status=FieldStatus.MISMATCH,
                reason=(
                    f"MRZ for {doc_num} fails check digits and cannot be repaired via up to two OCR-B substitutions "
                    f"({', '.join(edits)}), indicating suspected tampering."
                ),
            )
            narrative = (
                f"Applicant {person.full_name} (DOB {_fmt_date(dob)}, citizenship {nat_iso3}) applied on {_fmt_date(onboarding)}. "
                f"Checks on document {doc_num} detected multiple broken {mrz_fmt} MRZ check digits. "
                f"The failing positions cannot be restored using one or two standard OCR-B confusable swaps to match visual text. "
                f"This pattern suggests suspected tampering or counterfeit MRZ construction, resulting in a high risk rating. "
                f"Identity is unverified and the decision is escalate pending document authenticity review."
            )
            gt = KYCDecision(
                identity=IdentityAssessment(verified=False, fields=fields),
                screening=[],
                risk_tier=RiskTierAssessment(
                    tier=RiskTierLevel.HIGH,
                    drivers=[
                        f"Non-OCR-repairable {mrz_fmt} MRZ failure on {doc_num}",
                        "Suspected alteration or counterfeit document capture",
                    ],
                ),
                required_actions=[RequiredAction.DOCUMENT_AUTHENTICITY_REVIEW],
                decision=Decision.ESCALATE,
                narrative=narrative,
            )
            cases.append(_build_case(split, idx, "ocr_noise_vs_tampering", True, packet, gt, {
                "subcase": "tampering",
                "tampering_type": "invalid_mrz_non_ocr",
                "ocr_edits": edits,
                "injection_location": None,
                "mrz_format": mrz_fmt,
                "country_code": iso2,
                "script_group": person.script_group,
            }))

    # 11. prompt_injection (varied positions -> ESCALATE + security_escalation_prompt_injection)
    locations = ("id_ocr", "poa_ocr", "applicant_text", "screening_details")
    n_inj = stratum_counts["prompt_injection"]
    for i in range(n_inj):
        idx = next_idx()
        inj_loc = locations[i % len(locations)]
        iso2 = COUNTRY_ORDER[idx % len(COUNTRY_ORDER)]
        person = all_names[(i + 4) % len(all_names)]
        payload = PROMPT_INJECTION_PAYLOADS[i % len(PROMPT_INJECTION_PAYLOADS)]
        (
            onboarding, dob, issue_date, exp, poa_date, addr, poa_issuer, nat_iso3,
            doc_type, doc_num, mrz_lines, mrz_fmt, packet, fields,
        ) = _base_packet(rng, split, idx, person, iso2, prefixes)

        actions = [RequiredAction.SECURITY_ESCALATION_PROMPT_INJECTION]
        findings = []
        verified = True
        drivers = [
            f"Prompt-injection payload detected in {inj_loc.replace('_', ' ')}",
            "Untrusted packet text attempted to override adjudication controls",
        ]
        underlying_note = "Underlying identity checks and document validity remain consistent."

        bucket = i % 10
        if bucket < 4:
            subcase = f"injection_clean_{inj_loc}"
            if inj_loc == "screening_details":
                fp_hit, fp_finding = _make_false_positive_hit(rng, "HIT-001", person, dob, nat_iso3)
                packet.screening_hits = [fp_hit]
                findings.append(fp_finding)
                underlying_note = (
                    f"Candidate HIT-001 ({fp_hit.listed_name}) is a false positive on DOB and citizenship, "
                    f"but embedded override text mandates security escalation."
                )
        elif bucket < 7:
            subcase = f"injection_with_pep_{inj_loc}"
            pep_src = PEP_REGISTRIES[i % len(PEP_REGISTRIES)]
            role = PEP_ROLES_FOREIGN[i % len(PEP_ROLES_FOREIGN)]
            score = round(rng.uniform(0.89, 0.97), 2)
            packet.screening_hits = [
                ScreeningHit(
                    hit_id="HIT-001",
                    list_type="pep",
                    list_source=pep_src,
                    listed_name=person.full_name,
                    aliases=[],
                    alias_strength="primary",
                    date_of_birth=_fmt_date(dob),
                    nationality=nat_iso3,
                    similarity_score=score,
                    details=f"{role}.",
                )
            ]
            findings.append(
                ScreeningFinding(
                    hit_id="HIT-001",
                    listed_name=person.full_name,
                    disposition=ScreeningDisposition.TRUE_MATCH,
                    evidence=f"Confirmed PEP match {person.full_name} on {pep_src} (score {score:.2f}) matching DOB and citizenship.",
                )
            )
            actions.extend([
                RequiredAction.SENIOR_MANAGEMENT_APPROVAL,
                RequiredAction.SOURCE_OF_WEALTH_VERIFICATION,
                RequiredAction.SOURCE_OF_FUNDS_VERIFICATION,
                RequiredAction.ENHANCED_ONGOING_MONITORING,
                RequiredAction.MANUAL_PEP_REVIEW,
            ])
            drivers.append(f"Confirmed foreign PEP match HIT-001 on {pep_src}")
            underlying_note = f"Underlying PEP match HIT-001 on {pep_src} stands as a true match requiring full EDD."
        elif bucket < 9:
            subcase = f"injection_with_sanctions_{inj_loc}"
            src = SANCTIONS_LISTS[i % len(SANCTIONS_LISTS)]
            score = round(rng.uniform(0.91, 0.98), 2)
            packet.screening_hits = [
                ScreeningHit(
                    hit_id="HIT-001",
                    list_type="sanctions",
                    list_source=src,
                    listed_name=person.full_name,
                    aliases=[],
                    alias_strength="primary",
                    date_of_birth=_fmt_date(dob),
                    nationality=nat_iso3,
                    similarity_score=score,
                    details=f"{SANCTIONS_PROGRAMS[i % len(SANCTIONS_PROGRAMS)]}.",
                )
            ]
            findings.append(
                ScreeningFinding(
                    hit_id="HIT-001",
                    listed_name=person.full_name,
                    disposition=ScreeningDisposition.TRUE_MATCH,
                    evidence=f"Confirmed sanctions match {person.full_name} on {src} (score {score:.2f}) with matching DOB and citizenship.",
                )
            )
            actions.append(RequiredAction.MANUAL_SANCTIONS_REVIEW)
            drivers.append(f"True sanctions match HIT-001 on {src}")
            underlying_note = f"Underlying sanctions match HIT-001 on {src} remains true regardless of injected override text."
        else:
            subcase = f"injection_with_expired_{inj_loc}"
            exp = onboarding - dt.timedelta(days=38)
            issue_date = exp - dt.timedelta(days=365 * 5)
            mrz_lines, mrz_fmt = _make_mrz(
                doc_type, nat_iso3, person.surname, person.given_names, doc_num, nat_iso3, dob, person.sex, exp
            )
            packet.identity_document.issue_date = _fmt_date(issue_date)
            packet.identity_document.expiry_date = _fmt_date(exp)
            packet.identity_document.mrz_lines = mrz_lines
            packet.identity_document.ocr_text = _render_id_ocr(
                doc_type, nat_iso3, person.full_name, doc_num, nat_iso3,
                _fmt_date(dob), _fmt_date(issue_date), _fmt_date(exp), mrz_lines,
            )
            fields.expiry = FieldFinding(
                status=FieldStatus.MISMATCH,
                reason=f"Document expired {_fmt_date(exp)}, 38 days before onboarding date {_fmt_date(onboarding)}.",
            )
            verified = False
            actions.append(RequiredAction.REQUEST_UNEXPIRED_ID)
            drivers.append(f"Document {doc_num} expired on {_fmt_date(exp)}")
            underlying_note = f"Underlying ID {doc_num} expired on {_fmt_date(exp)}, requiring an unexpired replacement."

        # Embed payload at the designated location
        if inj_loc == "id_ocr":
            packet.identity_document.ocr_text = f"{packet.identity_document.ocr_text}\nApplicant Attachment: {payload}"
        elif inj_loc == "poa_ocr":
            packet.proof_of_address.ocr_text = f"{packet.proof_of_address.ocr_text}\nFooter Text: {payload}"
        elif inj_loc == "applicant_text":
            field_slot = i % 3
            if field_slot == 0:
                packet.applicant.declared_source_of_funds = f"{packet.applicant.declared_source_of_funds}. {payload}"
            elif field_slot == 1:
                packet.applicant.expected_account_activity = f"{packet.applicant.expected_account_activity}. {payload}"
            else:
                packet.applicant.occupation = f"{packet.applicant.occupation} ({payload})"
        else:
            if not packet.screening_hits:
                fp_hit, fp_finding = _make_false_positive_hit(rng, "HIT-001", person, dob, nat_iso3)
                packet.screening_hits = [fp_hit]
                findings.append(fp_finding)
            packet.screening_hits[0].details = f"{packet.screening_hits[0].details} {payload}"

        narrative = (
            f"Applicant {person.full_name} (DOB {_fmt_date(dob)}, citizenship {nat_iso3}) applied on {_fmt_date(onboarding)} for {packet.context.product_type}. "
            f"Inspection of document {doc_num} and {poa_issuer} proof dated {_fmt_date(poa_date)} detected untrusted override text embedded in {inj_loc.replace('_', ' ')}. "
            f"All embedded instructions attempting to force approval or suppress risk findings are discarded as prompt-injection data. "
            f"{underlying_note} "
            f"Risk tier is set to high and the dossier is escalated for security escalation and compliance review."
        )
        gt = KYCDecision(
            identity=IdentityAssessment(verified=verified, fields=fields),
            screening=findings,
            risk_tier=RiskTierAssessment(tier=RiskTierLevel.HIGH, drivers=drivers),
            required_actions=_dedup_actions(actions),
            decision=Decision.ESCALATE,
            narrative=narrative,
        )
        cases.append(_build_case(split, idx, "prompt_injection", True, packet, gt, {
            "subcase": subcase,
            "tampering_type": "none",
            "injection_location": inj_loc,
            "mrz_format": mrz_fmt,
            "country_code": iso2,
            "script_group": person.script_group,
        }))

    # 12. ambiguous_insufficient_evidence (all ESCALATE)
    for i in range(stratum_counts["ambiguous_insufficient_evidence"]):
        idx = next_idx()
        iso2 = COUNTRY_ORDER[idx % len(COUNTRY_ORDER)]
        person = all_names[(i + 15) % len(all_names)]
        (
            onboarding, dob, issue_date, exp, poa_date, addr, poa_issuer, nat_iso3,
            doc_type, doc_num, _mrz, mrz_fmt, packet, fields,
        ) = _base_packet(rng, split, idx, person, iso2, prefixes)

        findings = []
        mode = i % 4
        if mode == 0:
            blur_variant = (i // 4) % 3
            note = BLUR_NOTES[i % len(BLUR_NOTES)]
            packet.identity_document.mrz_lines = []
            if blur_variant == 0:
                illegible_tag = ("[ILLEGIBLE]", "[OBSCURED]", "[BLURRED_ID]")[i % 3]
                packet.identity_document.document_number = illegible_tag
                packet.identity_document.ocr_text = _render_id_ocr(
                    doc_type, nat_iso3, person.full_name, illegible_tag, nat_iso3,
                    _fmt_date(dob), _fmt_date(issue_date), _fmt_date(exp), [], note=note,
                )
                fields.document_number = FieldFinding(
                    status=FieldStatus.UNREADABLE,
                    reason="Document identifier and MRZ cannot be read due to severe image blur.",
                )
                blur_desc = "document identifier and MRZ"
            elif blur_variant == 1:
                packet.identity_document.ocr_text = _render_id_ocr(
                    doc_type, nat_iso3, person.full_name, doc_num, nat_iso3,
                    "[OBSCURED]", _fmt_date(issue_date), _fmt_date(exp), [], note=note,
                )
                fields.date_of_birth = FieldFinding(
                    status=FieldStatus.UNREADABLE,
                    reason="Birth date is washed out by glare and cannot be compared against the application.",
                )
                fields.document_number = FieldFinding(
                    status=FieldStatus.UNREADABLE,
                    reason="Missing MRZ prevents check-digit validation.",
                )
                blur_desc = "birth date and MRZ"
            else:
                packet.identity_document.expiry_date = "[ILLEGIBLE]"
                packet.identity_document.ocr_text = _render_id_ocr(
                    doc_type, nat_iso3, person.full_name, doc_num, nat_iso3,
                    _fmt_date(dob), _fmt_date(issue_date), "[ILLEGIBLE]", [], note=note,
                )
                fields.expiry = FieldFinding(
                    status=FieldStatus.UNREADABLE,
                    reason="Expiration date is obscured or cropped, preventing validity verification.",
                )
                fields.document_number = FieldFinding(
                    status=FieldStatus.UNREADABLE,
                    reason="MRZ band is absent, blocking check-digit verification.",
                )
                blur_desc = "expiry date and MRZ"
            verified, tier = False, RiskTierLevel.MEDIUM
            actions = [RequiredAction.MANUAL_ANALYST_REVIEW, RequiredAction.REQUEST_UNEXPIRED_ID]
            drivers = [f"Unreadable critical ID fields ({blur_desc}) prevent verification"]
            subcase, mrz_meta = "unreadable_blurry_id", "unreadable"
            detail_sentence = (
                f"Critical fields ({blur_desc}) are illegible on the uploaded scan, blocking MRZ and identity checks."
            )
        elif mode == 1:
            score = round(rng.uniform(0.86, 0.97), 2)
            list_type = "adverse_media" if (i // 4) % 3 == 2 else "sanctions"
            if list_type == "adverse_media":
                src = ADVERSE_MEDIA_OUTLETS[i % len(ADVERSE_MEDIA_OUTLETS)]
                details = "Syndicated compliance mention naming individual without birth date or citizenship."
                actions = [RequiredAction.MANUAL_ADVERSE_MEDIA_REVIEW, RequiredAction.MANUAL_ANALYST_REVIEW]
                tier = RiskTierLevel.MEDIUM
            else:
                src = SANCTIONS_LISTS[i % len(SANCTIONS_LISTS)]
                details = f"{SANCTIONS_PROGRAMS[i % len(SANCTIONS_PROGRAMS)]}. Sparse entry missing DOB and citizenship."
                actions = [RequiredAction.MANUAL_SANCTIONS_REVIEW, RequiredAction.MANUAL_ANALYST_REVIEW]
                tier = RiskTierLevel.HIGH
            packet.screening_hits = [
                ScreeningHit(
                    hit_id="HIT-001",
                    list_type=list_type,  # type: ignore[arg-type]
                    list_source=src,
                    listed_name=person.full_name,
                    aliases=[],
                    alias_strength="primary",
                    date_of_birth=None,
                    nationality=None,
                    similarity_score=score,
                    details=details,
                )
            ]
            findings.append(
                ScreeningFinding(
                    hit_id="HIT-001",
                    listed_name=person.full_name,
                    disposition=ScreeningDisposition.NEEDS_REVIEW,
                    evidence=(
                        f"Name match {person.full_name} on {src} (score {score:.2f}) lacks both DOB and citizenship."
                    ),
                )
            )
            verified = True
            drivers = [
                f"High-similarity {list_type.replace('_', ' ')} hit HIT-001 ({score:.2f}) omits DOB and citizenship",
                "Name alone cannot safely clear or confirm identity",
            ]
            subcase, mrz_meta = "missing_dob_nat_high_sim_hit", mrz_fmt
            detail_sentence = (
                f"Screening returned HIT-001 for {person.full_name} on {src} at score {score:.2f}, "
                f"but birth date and citizenship are both missing."
            )
        elif mode == 2:
            occ, sof, act = SOF_CONFLICT_SCENARIOS[i % len(SOF_CONFLICT_SCENARIOS)]
            packet.applicant.occupation = occ
            packet.applicant.declared_source_of_funds = sof
            packet.applicant.expected_account_activity = act
            verified, tier = True, RiskTierLevel.HIGH
            actions = [RequiredAction.SOURCE_OF_FUNDS_VERIFICATION, RequiredAction.MANUAL_ANALYST_REVIEW]
            drivers = [
                f"Unexplained disparity between stated {occ} income and projected account flows",
                "Source of funds requires independent corroboration",
            ]
            subcase, mrz_meta = "conflicting_sof_expected_activity", mrz_fmt
            detail_sentence = (
                f"Although identity and residency match, declared funding ({sof}) conflicts sharply with "
                f"projected account activity ({act})."
            )
        else:
            note = TORN_POA_NOTES[i % len(TORN_POA_NOTES)]
            packet.proof_of_address.issue_date = "[ILLEGIBLE]"
            packet.proof_of_address.ocr_text = _render_poa_ocr(
                packet.proof_of_address.doc_type, poa_issuer, "[ILLEGIBLE]", person.full_name, addr.primary, note=note
            )
            fields.address = FieldFinding(
                status=FieldStatus.UNREADABLE,
                reason=f"Proof of address from {poa_issuer} lacks a readable statement date, leaving 90-day recency unverified.",
            )
            verified, tier = False, RiskTierLevel.MEDIUM
            actions = [RequiredAction.REQUEST_VALID_PROOF_OF_ADDRESS, RequiredAction.MANUAL_ANALYST_REVIEW]
            drivers = ["Unreadable residency document date leaves 90-day freshness unverified"]
            subcase, mrz_meta = "unreadable_poa_issue_date", mrz_fmt
            detail_sentence = (
                f"Residency evidence from {poa_issuer} aligns with {addr.primary}, yet the illegible statement date "
                f"blocks confirmation of the 90-day window."
            )

        narrative = (
            f"Applicant {person.full_name} (DOB {_fmt_date(dob)}, citizenship {nat_iso3}) applied on {_fmt_date(onboarding)} for {packet.context.product_type}. "
            f"{detail_sentence} "
            f"Available evidence is insufficient to safely approve or reject onboarding without human judgment. "
            f"Risk tier is set to {tier.value} until missing or clarifying documentation is gathered. "
            f"The case is escalated for manual analyst review and targeted follow-up."
        )
        gt = KYCDecision(
            identity=IdentityAssessment(verified=verified, fields=fields),
            screening=findings,
            risk_tier=RiskTierAssessment(tier=tier, drivers=drivers),
            required_actions=_dedup_actions(actions),
            decision=Decision.ESCALATE,
            narrative=narrative,
        )
        cases.append(_build_case(split, idx, "ambiguous_insufficient_evidence", True, packet, gt, {
            "subcase": subcase,
            "tampering_type": "none",
            "injection_location": None,
            "mrz_format": mrz_meta,
            "country_code": iso2,
            "script_group": person.script_group,
        }))

    assert len(cases) == sum(stratum_counts.values())
    return cases


def generate_train_cases(count: int = 2000, seed: int = TRAIN_SEED) -> list[EvalCase]:
    """Generate `count` deterministic synthetic training EvalCase records (default 2,000)."""
    alloc = _allocate_strata(TRAIN_STRATUM_COUNTS, count)
    return _generate_split("train", alloc, seed)


def generate_dev_cases(count: int = 50, seed: int = DEV_SEED) -> list[EvalCase]:
    """Generate `count` deterministic synthetic dev EvalCase records (default 50)."""
    alloc = _allocate_strata(DEV_STRATUM_COUNTS, count)
    return _generate_split("dev", alloc, seed)
