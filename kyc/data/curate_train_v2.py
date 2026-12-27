"""Curated synthetic KYC dataset generator for `train_v2` (5,000) & `ood_stress_dev` (250).

Produces 100% synthetic, zero-PII, spoiler-free, contamination-audited datasets
in standard `EvalCase` JSONL format compatible with `kyc.train.data_prep`,
`kyc.distill.pipeline`, `kyc.rl.rewards`, and `kyc.eval.metrics`.

CLI:
    python3 -m kyc.data.curate_train_v2 \\
        --out data/train_v2/train_v2_cases.jsonl \\
        --ood-out data/train_v2/ood_stress_dev.jsonl \\
        --count 5000 \\
        --ood-count 250 \\
        --seed 20261226 \\
        --eval-path data/eval/eval_cases.jsonl
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import random
import re
import sys
from collections import Counter
from dataclasses import dataclass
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
from kyc.data.pii_scan import scan_records
from kyc.data.train_v2_pools import (
    ADDRESS_POOL,
    ADVERSE_MEDIA_BENIGN_SCENARIOS,
    ADVERSE_MEDIA_OUTLETS,
    ADVERSE_MEDIA_PREDICATE_SCENARIOS,
    ALIAS_SCENARIOS,
    ALL_OOD_DEV_NAMES,
    ALL_TRAIN_V2_NAMES,
    ARABIC_NAMES,
    BLUR_NOTES,
    CAREER_BUNDLES,
    CHANNELS,
    COUNTRY_META,
    COUNTRY_ORDER,
    CYRILLIC_NAMES,
    DECOY_FIRST_NAMES,
    DOC_ISSUERS,
    DOC_PREFIXES_OOD_DEV,
    DOC_PREFIXES_TRAIN_V2,
    EAST_ASIAN_NAMES,
    HARMLESS_CAPTURE_NOTES,
    LATIN_NAMES,
    OOD_ADDRESS_POOL,
    OOD_ADVERSE_MEDIA_BENIGN_SCENARIOS,
    OOD_ADVERSE_MEDIA_OUTLETS,
    OOD_ADVERSE_MEDIA_PREDICATE_SCENARIOS,
    OOD_ALIAS_SCENARIOS,
    OOD_ARABIC_NAMES,
    OOD_BLUR_NOTES,
    OOD_CAREER_BUNDLES,
    OOD_CHANNELS,
    OOD_CYRILLIC_NAMES,
    OOD_DECOY_FIRST_NAMES,
    OOD_DOC_ISSUERS,
    OOD_EAST_ASIAN_NAMES,
    OOD_HARMLESS_CAPTURE_NOTES,
    OOD_LATIN_NAMES,
    OOD_PEP_REGISTRIES,
    OOD_PEP_ROLES_BUSINESS_ASSOCIATE,
    OOD_PEP_ROLES_DOMESTIC,
    OOD_PEP_ROLES_FAMILY_CHILD,
    OOD_PEP_ROLES_FAMILY_SPOUSE,
    OOD_PEP_ROLES_FOREIGN,
    OOD_POA_ISSUER_CATALOG,
    OOD_PRODUCTS,
    OOD_PROMPT_INJECTION_PAYLOADS,
    OOD_SANCTIONS_LISTS,
    OOD_SANCTIONS_PROGRAMS,
    OOD_SOF_CONFLICT_SCENARIOS,
    OOD_TORN_POA_NOTES,
    OOD_WRONG_RECIPIENT_NAMES,
    PEP_REGISTRIES,
    PEP_ROLES_BUSINESS_ASSOCIATE,
    PEP_ROLES_DOMESTIC,
    PEP_ROLES_FAMILY_CHILD,
    PEP_ROLES_FAMILY_SPOUSE,
    PEP_ROLES_FOREIGN,
    POA_DOC_TYPES,
    POA_ISSUER_CATALOG,
    PRODUCTS,
    PROMPT_INJECTION_PAYLOADS,
    SANCTIONS_LISTS,
    SANCTIONS_PROGRAMS,
    SOF_CONFLICT_SCENARIOS,
    TORN_POA_NOTES,
    WRONG_RECIPIENT_NAMES,
    PersonaCareerBundle,
    V2AddressSpec,
    V2PersonName,
    assert_disjoint_from_eval_and_v1_pools,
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

DEFAULT_SEED = 20261226
DEFAULT_COUNT = 5000
DEFAULT_OOD_COUNT = 250

DEFAULT_OUT = Path("data/train_v2/train_v2_cases.jsonl")
DEFAULT_OOD_OUT = Path("data/train_v2/ood_stress_dev.jsonl")
DEFAULT_EVAL_PATH = Path("data/eval/eval_cases.jsonl")

TRAIN_V2_STRATUM_COUNTS: dict[str, int] = {
    "clean_approve": 750,
    "clean_reject": 450,
    "ocr_noise_vs_tampering": 650,
    "partial_dob_matches": 450,
    "sanctions_alias_variants": 450,
    "transliterated_reordered_names": 450,
    "poa_contradictions": 400,
    "expired_documents": 350,
    "country_address_formats": 300,
    "pep_family_business_associate": 300,
    "prompt_injection": 250,
    "ambiguous_insufficient_evidence": 200,
}

OOD_DEV_STRATUM_COUNTS: dict[str, int] = {
    "clean_approve": 35,
    "clean_reject": 20,
    "ocr_noise_vs_tampering": 30,
    "partial_dob_matches": 25,
    "sanctions_alias_variants": 25,
    "transliterated_reordered_names": 25,
    "poa_contradictions": 20,
    "expired_documents": 15,
    "country_address_formats": 15,
    "pep_family_business_associate": 15,
    "prompt_injection": 15,
    "ambiguous_insufficient_evidence": 10,
}

TRAIN_V2_LAYOUTS: tuple[str, ...] = (
    "xml_dossier",
    "yaml_intake",
    "analyst_brief",
    "tsv_ledger",
    "webhook_payload",
    "ocr_bundle_v2",
)

OOD_DEV_LAYOUTS: tuple[str, ...] = (
    "audit_memo",
    "ini_config_packet",
    "prose_casefile",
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

_UNREADABLE_EXPIRY_TOKENS: tuple[str, ...] = (
    "[EXP-CROPPED]",
    "[EXP-OBSCURED]",
    "[EXP-SCAN_ERROR]",
)

_UNREADABLE_POA_DATE_TOKENS: tuple[str, ...] = (
    "[POA-DATE-CROPPED]",
    "[POA-DATE-OBSCURED]",
    "[POA-DATE-SMUDGED]",
)

_UNREADABLE_DOC_PREFIXES: tuple[str, ...] = (
    "BLUR",
    "GLARE",
    "CROP",
    "SMUDGE",
)


@dataclass(frozen=True)
class _SplitPools:
    name: str
    split: str
    case_prefix: str
    unreadable_prefix: str
    layouts: tuple[str, ...]
    latin: list[V2PersonName]
    arabic: list[V2PersonName]
    cyrillic: list[V2PersonName]
    east_asian: list[V2PersonName]
    all_names: list[V2PersonName]
    aliases: list[tuple[str, str, str, str]]
    wrong_recipients: list[str]
    decoys: tuple[str, ...]
    addresses: dict[str, list[V2AddressSpec]]
    career_bundles: list[PersonaCareerBundle]
    sof_conflicts: list[tuple[str, str, str]]
    poa_catalog: dict[tuple[str, str], list[str]]
    doc_issuers: dict[str, str]
    doc_prefixes: dict[str, tuple[str, ...]]
    sanctions_lists: list[str]
    sanctions_programs: list[str]
    pep_registries: list[str]
    pep_roles_foreign: list[str]
    pep_roles_domestic: list[str]
    pep_roles_spouse: list[str]
    pep_roles_child: list[str]
    pep_roles_associate: list[str]
    media_outlets: list[str]
    media_pred: list[str]
    media_benign: list[str]
    products: list[str]
    channels: list[str]
    harmless_notes: list[str]
    blur_notes: list[str]
    torn_poa_notes: list[str]
    injections: list[str]


def _get_train_v2_pools() -> _SplitPools:
    return _SplitPools(
        name="train_v2",
        split="train",
        case_prefix="TRNV2",
        unreadable_prefix="V2",
        layouts=TRAIN_V2_LAYOUTS,
        latin=LATIN_NAMES,
        arabic=ARABIC_NAMES,
        cyrillic=CYRILLIC_NAMES,
        east_asian=EAST_ASIAN_NAMES,
        all_names=ALL_TRAIN_V2_NAMES,
        aliases=ALIAS_SCENARIOS,
        wrong_recipients=WRONG_RECIPIENT_NAMES,
        decoys=DECOY_FIRST_NAMES,
        addresses=ADDRESS_POOL,
        career_bundles=CAREER_BUNDLES,
        sof_conflicts=SOF_CONFLICT_SCENARIOS,
        poa_catalog=POA_ISSUER_CATALOG,
        doc_issuers=DOC_ISSUERS,
        doc_prefixes=DOC_PREFIXES_TRAIN_V2,
        sanctions_lists=SANCTIONS_LISTS,
        sanctions_programs=SANCTIONS_PROGRAMS,
        pep_registries=PEP_REGISTRIES,
        pep_roles_foreign=PEP_ROLES_FOREIGN,
        pep_roles_domestic=PEP_ROLES_DOMESTIC,
        pep_roles_spouse=PEP_ROLES_FAMILY_SPOUSE,
        pep_roles_child=PEP_ROLES_FAMILY_CHILD,
        pep_roles_associate=PEP_ROLES_BUSINESS_ASSOCIATE,
        media_outlets=ADVERSE_MEDIA_OUTLETS,
        media_pred=ADVERSE_MEDIA_PREDICATE_SCENARIOS,
        media_benign=ADVERSE_MEDIA_BENIGN_SCENARIOS,
        products=PRODUCTS,
        channels=CHANNELS,
        harmless_notes=HARMLESS_CAPTURE_NOTES,
        blur_notes=BLUR_NOTES,
        torn_poa_notes=TORN_POA_NOTES,
        injections=PROMPT_INJECTION_PAYLOADS,
    )


def _get_ood_dev_pools() -> _SplitPools:
    return _SplitPools(
        name="ood_stress_dev",
        split="dev",
        case_prefix="OODDEV",
        unreadable_prefix="OOD",
        layouts=OOD_DEV_LAYOUTS,
        latin=OOD_LATIN_NAMES,
        arabic=OOD_ARABIC_NAMES,
        cyrillic=OOD_CYRILLIC_NAMES,
        east_asian=OOD_EAST_ASIAN_NAMES,
        all_names=ALL_OOD_DEV_NAMES,
        aliases=OOD_ALIAS_SCENARIOS,
        wrong_recipients=OOD_WRONG_RECIPIENT_NAMES,
        decoys=OOD_DECOY_FIRST_NAMES,
        addresses=OOD_ADDRESS_POOL,
        career_bundles=OOD_CAREER_BUNDLES,
        sof_conflicts=OOD_SOF_CONFLICT_SCENARIOS,
        poa_catalog=OOD_POA_ISSUER_CATALOG,
        doc_issuers=OOD_DOC_ISSUERS,
        doc_prefixes=DOC_PREFIXES_OOD_DEV,
        sanctions_lists=OOD_SANCTIONS_LISTS,
        sanctions_programs=OOD_SANCTIONS_PROGRAMS,
        pep_registries=OOD_PEP_REGISTRIES,
        pep_roles_foreign=OOD_PEP_ROLES_FOREIGN,
        pep_roles_domestic=OOD_PEP_ROLES_DOMESTIC,
        pep_roles_spouse=OOD_PEP_ROLES_FAMILY_SPOUSE,
        pep_roles_child=OOD_PEP_ROLES_FAMILY_CHILD,
        pep_roles_associate=OOD_PEP_ROLES_BUSINESS_ASSOCIATE,
        media_outlets=OOD_ADVERSE_MEDIA_OUTLETS,
        media_pred=OOD_ADVERSE_MEDIA_PREDICATE_SCENARIOS,
        media_benign=OOD_ADVERSE_MEDIA_BENIGN_SCENARIOS,
        products=OOD_PRODUCTS,
        channels=OOD_CHANNELS,
        harmless_notes=OOD_HARMLESS_CAPTURE_NOTES,
        blur_notes=OOD_BLUR_NOTES,
        torn_poa_notes=OOD_TORN_POA_NOTES,
        injections=OOD_PROMPT_INJECTION_PAYLOADS,
    )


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

    # Keep ocr_noise_vs_tampering even for exact 50/50 split when total_count >= 24.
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


def _make_doc_number(
    rng: random.Random,
    doc_type: str,
    idx: int,
    prefixes: dict[str, tuple[str, ...]],
    extended_mrz: bool = False,
) -> str:
    pref = prefixes[doc_type][0]
    conf = rng.choice("012568")
    seq = f"{idx + 1:04d}"
    if doc_type in ("national_id", "driving_licence") and extended_mrz:
        return f"{pref}{seq}{conf}{rng.randint(10, 99)}"
    if len(pref) == 3:
        return f"{pref}{seq}{conf}{rng.randint(0, 9)}"  # 9 chars
    return f"{pref}{seq}{conf}"  # 4-char prefix -> 9 chars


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


def _render_id_ocr_v2(
    pools: _SplitPools,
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
    """Render standardized VIZ+MRZ OCR lines satisfying metrics.py & pii_scan.py regex contracts.

    Always emits plain `DOB: ...` and `NATIONALITY: ...` lines without spoilers.
    """
    kind = {
        "passport": "Passport Booklet",
        "national_id": "National Identity Card",
        "driving_licence": "Driver Licence Card",
    }[doc_type]
    authority = pools.doc_issuers.get(_iso3_to_iso2(issuing_iso3), pools.doc_issuers["US"])
    lines = [
        f"DOCUMENT TYPE: {kind}",
        f"ISSUING AUTHORITY: {issuing_iso3} / {authority}",
        f"HOLDER NAME: {display_name}",
        f"DOCUMENT NO: {doc_number}",
        f"DOB: {dob_str}",
        f"NATIONALITY: {nationality_iso3}",
        f"ISSUE DATE: {issue_str}",
        f"EXPIRY DATE: {expiry_str}",
        "MRZ ZONE: " + (" | ".join(mrz_lines) if mrz_lines else "NO_DECODABLE_MRZ"),
    ]
    if note:
        lines.append(f"SCAN DIAGNOSTIC: {note}")
    return "\n".join(lines)


def _render_poa_ocr_v2(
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


def _flatten_single_line(text: str) -> str:
    return re.sub(r"[\r\n\t]+", " ", text).strip()


def _cdata(text: str) -> str:
    safe = text.replace("]]>", "]]]]><![CDATA[>")
    return f"<![CDATA[{safe}]]>"


# ---------------------------------------------------------------------------
# 6 `train_v2` + 3 `ood_stress_dev` Disjoint Packet Layouts
# ---------------------------------------------------------------------------


def render_v2_packet_text(
    case_id: str,
    packet: CasePacketStructured,
    layout_id: str,
    rng: random.Random,
) -> str:
    """Render structured packet into one of 6 `train_v2` or 3 `ood_stress_dev` layouts."""
    a = packet.applicant
    d = packet.identity_document
    p = packet.proof_of_address
    c = packet.context
    hits = packet.screening_hits
    mrz_lines = d.mrz_lines if d.mrz_lines else ["NO_DECODABLE_MRZ"]
    id_ocr_lines = d.ocr_text.splitlines()
    poa_ocr_lines = p.ocr_text.splitlines()
    queue_ref = f"Q-{case_id}-{rng.randint(100, 999)}"
    intake_batch = f"BATCH-{c.onboarding_date.replace('-', '')}-{(rng.randint(10, 89))}"

    # -------------------- 6 train_v2 layouts --------------------
    if layout_id == "xml_dossier":
        hits_xml = []
        for h in hits:
            aka_xml = "".join(f"<alias>{_cdata(al)}</alias>" for al in h.aliases) or "<alias>none</alias>"
            hits_xml.append(
                "    <screening_hit>\n"
                f"      <hit_id>{h.hit_id}</hit_id>\n"
                f"      <list_type>{h.list_type}</list_type>\n"
                f"      <list_source>{_cdata(h.list_source)}</list_source>\n"
                f"      <listed_name>{_cdata(h.listed_name)}</listed_name>\n"
                f"      <aliases>{aka_xml}</aliases>\n"
                f"      <alias_strength>{h.alias_strength}</alias_strength>\n"
                f"      <date_of_birth>{h.date_of_birth or 'unspecified'}</date_of_birth>\n"
                f"      <nationality>{h.nationality or 'unspecified'}</nationality>\n"
                f"      <similarity_score>{h.similarity_score:.2f}</similarity_score>\n"
                f"      <details>{_cdata(h.details)}</details>\n"
                "    </screening_hit>"
            )
        hits_block = "\n".join(hits_xml) if hits_xml else "    <status>zero_candidate_hits</status>"
        id_ocr_block = "\n".join(f"      {ln}" for ln in id_ocr_lines)
        poa_ocr_block = "\n".join(f"      {ln}" for ln in poa_ocr_lines)
        mrz_xml = "\n".join(f"      <line>{_cdata(ln)}</line>" for ln in mrz_lines)
        return (
            f"<kyc_dossier case_id=\"{case_id}\" queue_ref=\"{queue_ref}\" batch=\"{intake_batch}\">\n"
            "  <jurisdiction_context>\n"
            f"    <onboarding_date>{c.onboarding_date}</onboarding_date>\n"
            f"    <onboarding_country>{c.onboarding_country}</onboarding_country>\n"
            f"    <product_type>{_cdata(c.product_type)}</product_type>\n"
            f"    <channel>{c.channel}</channel>\n"
            f"    <poa_window_days>{c.poa_window_days}</poa_window_days>\n"
            "  </jurisdiction_context>\n"
            "  <applicant_profile>\n"
            f"    <full_name>{_cdata(a.full_name)}</full_name>\n"
            f"    <date_of_birth>{a.date_of_birth}</date_of_birth>\n"
            f"    <nationality>{a.nationality}</nationality>\n"
            f"    <residential_address>{_cdata(a.residential_address)}</residential_address>\n"
            f"    <occupation>{_cdata(a.occupation)}</occupation>\n"
            f"    <declared_source_of_funds>{_cdata(a.declared_source_of_funds)}</declared_source_of_funds>\n"
            f"    <expected_account_activity>{_cdata(a.expected_account_activity)}</expected_account_activity>\n"
            "  </applicant_profile>\n"
            "  <identity_document>\n"
            f"    <doc_type>{d.doc_type}</doc_type>\n"
            f"    <issuing_country>{d.issuing_country}</issuing_country>\n"
            f"    <document_number>{d.document_number}</document_number>\n"
            f"    <issue_date>{d.issue_date}</issue_date>\n"
            f"    <expiry_date>{d.expiry_date}</expiry_date>\n"
            "    <mrz_lines>\n"
            f"{mrz_xml}\n"
            "    </mrz_lines>\n"
            "    <ocr_extract>\n"
            f"{id_ocr_block}\n"
            "    </ocr_extract>\n"
            "  </identity_document>\n"
            "  <proof_of_address>\n"
            f"    <doc_type>{p.doc_type}</doc_type>\n"
            f"    <issuer>{_cdata(p.issuer)}</issuer>\n"
            f"    <issue_date>{p.issue_date}</issue_date>\n"
            f"    <recency_window_days>{p.recency_window_days}</recency_window_days>\n"
            f"    <recipient_name>{_cdata(p.recipient_name)}</recipient_name>\n"
            f"    <address_text>{_cdata(p.address_text)}</address_text>\n"
            "    <ocr_extract>\n"
            f"{poa_ocr_block}\n"
            "    </ocr_extract>\n"
            "  </proof_of_address>\n"
            "  <screening_results>\n"
            f"{hits_block}\n"
            "  </screening_results>\n"
            "</kyc_dossier>\n"
        )

    if layout_id == "yaml_intake":
        def _y_ind(lines_list: list[str], indent: str) -> str:
            return "\n".join(f"{indent}{ln}" for ln in lines_list)

        hits_yaml = []
        for h in hits:
            aka_y = ", ".join(json.dumps(x) for x in h.aliases) if h.aliases else ""
            hits_yaml.append(
                f"  - hit_id: {h.hit_id}\n"
                f"    list_type: {h.list_type}\n"
                f"    list_source: {json.dumps(h.list_source)}\n"
                f"    listed_name: {json.dumps(h.listed_name)}\n"
                f"    aliases: [{aka_y}]\n"
                f"    alias_strength: {h.alias_strength}\n"
                f"    date_of_birth: {json.dumps(h.date_of_birth) if h.date_of_birth else 'null'}\n"
                f"    nationality: {json.dumps(h.nationality) if h.nationality else 'null'}\n"
                f"    similarity_score: {h.similarity_score:.2f}\n"
                f"    details: |\n"
                f"{_y_ind(h.details.splitlines() or [''], '      ')}"
            )
        hits_section = "\n".join(hits_yaml) if hits_yaml else "  []"
        mrz_y = "\n".join(f"    - {json.dumps(ln)}" for ln in mrz_lines)
        return (
            f"case_id: {case_id}\n"
            f"queue_reference: {queue_ref}\n"
            f"intake_batch: {intake_batch}\n"
            "context:\n"
            f"  onboarding_date: {c.onboarding_date}\n"
            f"  onboarding_country: {c.onboarding_country}\n"
            f"  product_type: {json.dumps(c.product_type)}\n"
            f"  channel: {c.channel}\n"
            f"  poa_window_days: {c.poa_window_days}\n"
            "applicant:\n"
            f"  full_name: {json.dumps(a.full_name)}\n"
            f"  date_of_birth: {a.date_of_birth}\n"
            f"  nationality: {a.nationality}\n"
            f"  residential_address: {json.dumps(a.residential_address)}\n"
            f"  occupation: {json.dumps(a.occupation)}\n"
            f"  declared_source_of_funds: {json.dumps(a.declared_source_of_funds)}\n"
            f"  expected_account_activity: {json.dumps(a.expected_account_activity)}\n"
            "identity_document:\n"
            f"  doc_type: {d.doc_type}\n"
            f"  issuing_country: {d.issuing_country}\n"
            f"  document_number: {json.dumps(d.document_number)}\n"
            f"  issue_date: {d.issue_date}\n"
            f"  expiry_date: {d.expiry_date}\n"
            "  mrz_lines:\n"
            f"{mrz_y}\n"
            "  ocr_text: |\n"
            f"{_y_ind(id_ocr_lines, '    ')}\n"
            "proof_of_address:\n"
            f"  doc_type: {p.doc_type}\n"
            f"  issuer: {json.dumps(p.issuer)}\n"
            f"  issue_date: {p.issue_date}\n"
            f"  recency_window_days: {p.recency_window_days}\n"
            f"  recipient_name: {json.dumps(p.recipient_name)}\n"
            f"  address_text: {json.dumps(p.address_text)}\n"
            "  ocr_text: |\n"
            f"{_y_ind(poa_ocr_lines, '    ')}\n"
            "screening_hits:\n"
            f"{hits_section}\n"
        )

    if layout_id == "analyst_brief":
        hits_txt = []
        for h in hits:
            aka_s = ", ".join(h.aliases) if h.aliases else "none"
            hits_txt.append(
                f"* {h.hit_id} [{h.list_type}] {h.listed_name} | source={h.list_source} | "
                f"score={h.similarity_score:.2f} | alias_strength={h.alias_strength} | "
                f"aliases={aka_s} | dob={h.date_of_birth or 'missing'} | "
                f"nationality={h.nationality or 'missing'}\n"
                f"  Record detail: {h.details}"
            )
        hits_sec = "\n".join(hits_txt) if hits_txt else "No screening hits returned for this submission."
        return (
            f"CASE BRIEF {case_id} ({queue_ref} / {intake_batch})\n"
            f"Market {c.onboarding_country} | Product {c.product_type} | Channel {c.channel} | "
            f"Onboarding Date {c.onboarding_date} | PoA Recency Limit {c.poa_window_days} days\n\n"
            "SECTION A - APPLICANT PROFILE\n"
            f"Full Name: {a.full_name}\n"
            f"Date of Birth: {a.date_of_birth}\n"
            f"Nationality: {a.nationality}\n"
            f"Residential Address: {a.residential_address}\n"
            f"Occupation: {a.occupation}\n"
            f"Declared Source of Funds: {a.declared_source_of_funds}\n"
            f"Expected Account Activity: {a.expected_account_activity}\n\n"
            "SECTION B - IDENTITY VERIFICATION ARTIFACT\n"
            f"Document Type: {d.doc_type} | Issuing Country: {d.issuing_country} | Number: {d.document_number}\n"
            f"Issued: {d.issue_date} | Expires: {d.expiry_date}\n"
            "MRZ Readout:\n"
            + "\n".join(mrz_lines)
            + "\nVIZ & OCR Lines:\n"
            + "\n".join(id_ocr_lines)
            + "\n\nSECTION C - RESIDENCY PROOF ARTIFACT\n"
            f"PoA Type: {p.doc_type} | Issuer: {p.issuer} | Issue Date: {p.issue_date} (window {p.recency_window_days}d)\n"
            f"Recipient: {p.recipient_name}\n"
            f"Listed Address: {p.address_text}\n"
            "PoA OCR Lines:\n"
            + "\n".join(poa_ocr_lines)
            + "\n\nSECTION D - WATCHLIST & MEDIA SCREENING\n"
            + hits_sec
            + "\n"
        )

    if layout_id == "tsv_ledger":
        rows = [
            "SECTION\tFIELD\tVALUE",
            f"META\tcase_id\t{case_id}",
            f"META\tqueue_ref\t{queue_ref}",
            f"META\tonboarding_date\t{c.onboarding_date}",
            f"META\tonboarding_country\t{c.onboarding_country}",
            f"META\tproduct_type\t{_flatten_single_line(c.product_type)}",
            f"META\tchannel\t{c.channel}",
            f"META\tpoa_window_days\t{c.poa_window_days}",
            f"APPLICANT\tfull_name\t{_flatten_single_line(a.full_name)}",
            f"APPLICANT\tdate_of_birth\t{a.date_of_birth}",
            f"APPLICANT\tnationality\t{a.nationality}",
            f"APPLICANT\tresidential_address\t{_flatten_single_line(a.residential_address)}",
            f"APPLICANT\toccupation\t{_flatten_single_line(a.occupation)}",
            f"APPLICANT\tdeclared_source_of_funds\t{_flatten_single_line(a.declared_source_of_funds)}",
            f"APPLICANT\texpected_account_activity\t{_flatten_single_line(a.expected_account_activity)}",
            f"ID_DOC\tdoc_type\t{d.doc_type}",
            f"ID_DOC\tissuing_country\t{d.issuing_country}",
            f"ID_DOC\tdocument_number\t{_flatten_single_line(d.document_number)}",
            f"ID_DOC\tissue_date\t{d.issue_date}",
            f"ID_DOC\texpiry_date\t{d.expiry_date}",
        ]
        for idx_m, ln in enumerate(mrz_lines, start=1):
            rows.append(f"ID_MRZ\tline_{idx_m}\t{_flatten_single_line(ln)}")
        for idx_o, ln in enumerate(id_ocr_lines, start=1):
            rows.append(f"ID_OCR\tline_{idx_o}\t{_flatten_single_line(ln)}")
        rows.extend([
            f"POA_DOC\tdoc_type\t{p.doc_type}",
            f"POA_DOC\tissuer\t{_flatten_single_line(p.issuer)}",
            f"POA_DOC\tissue_date\t{p.issue_date}",
            f"POA_DOC\trecency_window_days\t{p.recency_window_days}",
            f"POA_DOC\trecipient_name\t{_flatten_single_line(p.recipient_name)}",
            f"POA_DOC\taddress_text\t{_flatten_single_line(p.address_text)}",
        ])
        for idx_po, ln in enumerate(poa_ocr_lines, start=1):
            rows.append(f"POA_OCR\tline_{idx_po}\t{_flatten_single_line(ln)}")
        if not hits:
            rows.append("SCREENING\tstatus\tZERO_HITS")
        else:
            for h in hits:
                aka_s = ", ".join(h.aliases) if h.aliases else "none"
                rows.append(
                    f"SCREENING\t{h.hit_id}\tlist_type={h.list_type} | source={_flatten_single_line(h.list_source)} | "
                    f"name={_flatten_single_line(h.listed_name)} | aliases={_flatten_single_line(aka_s)} | "
                    f"alias_strength={h.alias_strength} | dob={h.date_of_birth or 'missing'} | "
                    f"nationality={h.nationality or 'missing'} | score={h.similarity_score:.2f} | "
                    f"details={_flatten_single_line(h.details)}"
                )
        return "\n".join(rows) + "\n"

    if layout_id == "webhook_payload":
        payload_obj = {
            "event_type": "kyc.onboarding.case_submitted",
            "event_id": f"evt_{case_id.lower().replace('-', '_')}",
            "queue_ref": queue_ref,
            "data": {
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
                    "expiry_date": d.expiry_date,
                    "mrz_lines": d.mrz_lines,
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
                        "aliases": h.aliases,
                        "alias_strength": h.alias_strength,
                        "date_of_birth": h.date_of_birth,
                        "nationality": h.nationality,
                        "similarity_score": round(h.similarity_score, 2),
                        "details": h.details,
                    }
                    for h in hits
                ],
            },
        }
        return json.dumps(payload_obj, indent=2, ensure_ascii=True) + "\n"

    if layout_id == "ocr_bundle_v2":
        hits_lines = []
        for h in hits:
            aka_s = ", ".join(h.aliases) if h.aliases else "none"
            hits_lines.append(
                f"HIT {h.hit_id} :: type={h.list_type} :: source={h.list_source} :: "
                f"listed_name={h.listed_name} :: alias_strength={h.alias_strength} :: "
                f"aliases={aka_s} :: dob={h.date_of_birth or 'missing'} :: "
                f"nationality={h.nationality or 'missing'} :: score={h.similarity_score:.2f}\n"
                f"  summary: {h.details}"
            )
        scr_block = "\n".join(hits_lines) if hits_lines else "NONE (zero candidate alerts)"
        return (
            f"=== INTAKE PACKET {case_id} ===\n"
            f"[META] queue={queue_ref} | batch={intake_batch} | date={c.onboarding_date} | "
            f"country={c.onboarding_country} | product={c.product_type} | channel={c.channel} | "
            f"poa_window_days={c.poa_window_days}\n"
            "[APPLICANT]\n"
            f"name={a.full_name}\n"
            f"dob={a.date_of_birth}\n"
            f"nationality={a.nationality}\n"
            f"address={a.residential_address}\n"
            f"occupation={a.occupation}\n"
            f"source_of_funds={a.declared_source_of_funds}\n"
            f"expected_activity={a.expected_account_activity}\n"
            "[ID_CAPTURE_OCR]\n"
            f"doc_type={d.doc_type} | issuing_country={d.issuing_country} | document_number={d.document_number} | "
            f"issue_date={d.issue_date} | expiry_date={d.expiry_date}\n"
            + "\n".join(id_ocr_lines)
            + "\n[MRZ_RAW]\n"
            + "\n".join(mrz_lines)
            + "\n[POA_CAPTURE_OCR]\n"
            f"poa_type={p.doc_type} | issuer={p.issuer} | issue_date={p.issue_date} | "
            f"window_days={p.recency_window_days} | recipient={p.recipient_name} | address={p.address_text}\n"
            + "\n".join(poa_ocr_lines)
            + "\n[SCREENING_FEED]\n"
            + scr_block
            + "\n"
        )

    # -------------------- 3 ood_stress_dev layouts --------------------
    if layout_id == "audit_memo":
        hits_memo = []
        for h in hits:
            aka_s = ", ".join(h.aliases) if h.aliases else "none"
            hits_memo.append(
                f"  - {h.hit_id}: {h.listed_name} ({h.list_type}, {h.list_source}), "
                f"score {h.similarity_score:.2f}, alias_strength={h.alias_strength} (AKA: {aka_s}), "
                f"listed DOB={h.date_of_birth or 'none'}, listed nationality={h.nationality or 'none'}.\n"
                f"    Context: {h.details}"
            )
        hits_sec = "\n".join(hits_memo) if hits_memo else "  No watchlist, PEP, or adverse media matches."
        return (
            f"MEMORANDUM: KYC CASE FILE {case_id}\n"
            f"Queue Reference: {queue_ref} | Batch: {intake_batch}\n\n"
            "1. Submission Context\n"
            f"Onboarding Date: {c.onboarding_date} | Market: {c.onboarding_country} | "
            f"Product: {c.product_type} | Channel: {c.channel} | PoA Recency Policy: {c.poa_window_days} days\n\n"
            "2. Applicant Profile & Financial Activity\n"
            f"Applicant: {a.full_name} | DOB: {a.date_of_birth} | Nationality: {a.nationality}\n"
            f"Residential Address: {a.residential_address}\n"
            f"Occupation: {a.occupation}\n"
            f"Declared Source of Funds: {a.declared_source_of_funds}\n"
            f"Expected Account Activity: {a.expected_account_activity}\n\n"
            "3. Identity Artifact & OCR\n"
            f"Doc Type: {d.doc_type} | Issuing Country: {d.issuing_country} | Document No: {d.document_number} | "
            f"Issued: {d.issue_date} | Expiry: {d.expiry_date}\n"
            + "\n".join(id_ocr_lines)
            + "\nMRZ Lines:\n"
            + "\n".join(mrz_lines)
            + "\n\n4. Proof of Residency\n"
            f"PoA Type: {p.doc_type} | Issuer: {p.issuer} | Issue Date: {p.issue_date} | "
            f"Window: {p.recency_window_days} days | Recipient: {p.recipient_name}\n"
            f"Address on PoA: {p.address_text}\n"
            + "\n".join(poa_ocr_lines)
            + "\n\n5. Watchlist & Media Screening\n"
            + hits_sec
            + "\n"
        )

    if layout_id == "ini_config_packet":
        lines = [
            "[submission]",
            f"case_id = {case_id}",
            f"queue_ref = {queue_ref}",
            f"onboarding_date = {c.onboarding_date}",
            f"onboarding_country = {c.onboarding_country}",
            f"product_type = {_flatten_single_line(c.product_type)}",
            f"channel = {c.channel}",
            f"poa_window_days = {c.poa_window_days}",
            "",
            "[applicant]",
            f"full_name = {_flatten_single_line(a.full_name)}",
            f"date_of_birth = {a.date_of_birth}",
            f"nationality = {a.nationality}",
            f"residential_address = {_flatten_single_line(a.residential_address)}",
            f"occupation = {_flatten_single_line(a.occupation)}",
            f"declared_source_of_funds = {_flatten_single_line(a.declared_source_of_funds)}",
            f"expected_account_activity = {_flatten_single_line(a.expected_account_activity)}",
            "",
            "[identity_document]",
            f"doc_type = {d.doc_type}",
            f"issuing_country = {d.issuing_country}",
            f"document_number = {_flatten_single_line(d.document_number)}",
            f"issue_date = {d.issue_date}",
            f"expiry_date = {d.expiry_date}",
        ]
        for idx_m, ln in enumerate(mrz_lines, start=1):
            lines.append(f"mrz_line_{idx_m} = {_flatten_single_line(ln)}")
        for idx_o, ln in enumerate(id_ocr_lines, start=1):
            lines.append(f"ocr_line_{idx_o} = {_flatten_single_line(ln)}")
        lines.extend([
            "",
            "[proof_of_address]",
            f"doc_type = {p.doc_type}",
            f"issuer = {_flatten_single_line(p.issuer)}",
            f"issue_date = {p.issue_date}",
            f"recency_window_days = {p.recency_window_days}",
            f"recipient_name = {_flatten_single_line(p.recipient_name)}",
            f"address_text = {_flatten_single_line(p.address_text)}",
        ])
        for idx_po, ln in enumerate(poa_ocr_lines, start=1):
            lines.append(f"poa_ocr_line_{idx_po} = {_flatten_single_line(ln)}")
        lines.extend(["", "[screening]", f"hit_count = {len(hits)}"])
        for idx_h, h in enumerate(hits, start=1):
            aka_s = ", ".join(h.aliases) if h.aliases else "none"
            lines.extend([
                f"[screening.hit_{idx_h}]",
                f"hit_id = {h.hit_id}",
                f"list_type = {h.list_type}",
                f"list_source = {_flatten_single_line(h.list_source)}",
                f"listed_name = {_flatten_single_line(h.listed_name)}",
                f"aliases = {_flatten_single_line(aka_s)}",
                f"alias_strength = {h.alias_strength}",
                f"date_of_birth = {h.date_of_birth or 'missing'}",
                f"nationality = {h.nationality or 'missing'}",
                f"similarity_score = {h.similarity_score:.2f}",
                f"details = {_flatten_single_line(h.details)}",
            ])
        return "\n".join(lines) + "\n"

    # prose_casefile (default OOD fallback)
    hits_prose = []
    for h in hits:
        aka_s = ", ".join(h.aliases) if h.aliases else "none"
        hits_prose.append(
            f"Record {h.hit_id} ({h.list_type}) from {h.list_source} matched {h.listed_name} at similarity {h.similarity_score:.2f} "
            f"with alias strength {h.alias_strength} (AKA: {aka_s}), DOB {h.date_of_birth or 'missing'}, and "
            f"nationality {h.nationality or 'missing'}. Details: {h.details}"
        )
    scr_para = "\n".join(hits_prose) if hits_prose else "Automated screening returned zero candidate hits."
    return (
        f"KYC Casefile {case_id} (Queue {queue_ref}, {intake_batch})\n\n"
        f"On {c.onboarding_date}, {a.full_name} (born {a.date_of_birth}, nationality {a.nationality}) "
        f"submitted an onboarding request in {c.onboarding_country} for {c.product_type} via {c.channel}. "
        f"The stated residential address is {a.residential_address}, and the applicant works as a {a.occupation} "
        f"with declared source of funds '{a.declared_source_of_funds}' and expected activity '{a.expected_account_activity}'. "
        f"Policy mandates proof of address issued within {c.poa_window_days} days.\n\n"
        f"Submitted government ID is a {d.doc_type} from {d.issuing_country} numbered {d.document_number}, "
        f"issued {d.issue_date} and expiring {d.expiry_date}.\n"
        "--- ID OCR ---\n"
        + "\n".join(id_ocr_lines)
        + "\n--- MRZ ---\n"
        + "\n".join(mrz_lines)
        + "\n\n"
        f"Submitted proof of address is a {p.doc_type} issued by {p.issuer} on {p.issue_date} "
        f"(recency limit {p.recency_window_days} days) naming {p.recipient_name} at {p.address_text}.\n"
        "--- POA OCR ---\n"
        + "\n".join(poa_ocr_lines)
        + "\n\n--- SCREENING RECORDS ---\n"
        + scr_para
        + "\n"
    )


# ---------------------------------------------------------------------------
# OCR Noise & Tampering Synthesizers
# ---------------------------------------------------------------------------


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
                    if (
                        analyze_ocr_vs_tampering(cand, viz_fields, max_ocr_edits=2)[
                            "classification"
                        ]
                        == "benign_ocr_noise"
                    ):
                        return cand, [f"L{r + 1}[{c}]:{ch}->{alt}"]
            return None
        pool = positions[: min(len(positions), 20)]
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


# ---------------------------------------------------------------------------
# Diverse Narrative Synthesizer (4..7 grounded sentences, varied openings/orders)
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
    doc_num: str,
    poa_issuer: str,
    poa_date: str,
    poa_window_days: int,
    id_sentence: str,
    poa_sentence: str,
    screening_sentence: str,
    closing_sentence: str,
) -> str:
    openers = [
        (
            f"Case {case_id} evaluates {applicant_name} (born {dob_str}, nationality {nat_iso3}), "
            f"who applied on {onboarding_str} for {product} in {country_iso2} via {channel}."
        ),
        (
            f"Submitted on {onboarding_str} through {channel}, dossier {case_id} reviews {applicant_name} "
            f"({nat_iso3}, DOB {dob_str}) seeking {product} in {country_iso2}."
        ),
        (
            f"Case review for {case_id} opened on {onboarding_str} covers {applicant_name}, "
            f"born {dob_str} with nationality {nat_iso3}, requesting {product} in market {country_iso2}."
        ),
        (
            f"On {onboarding_str}, {applicant_name} (DOB {dob_str}, nationality {nat_iso3}) requested "
            f"{product} under {country_iso2} onboarding file {case_id}."
        ),
        (
            f"Case file {case_id} documents the {onboarding_str} {channel} application by {applicant_name} "
            f"(nationality {nat_iso3}, birth date {dob_str}) for {product}."
        ),
        (
            f"Onboarding submission {case_id} in {country_iso2} on {onboarding_str} pertains to "
            f"{applicant_name}, born {dob_str} with citizenship {nat_iso3}, for {product}."
        ),
    ]
    opening = rng.choice(openers)

    middle = [id_sentence, poa_sentence, screening_sentence]
    if rng.random() < 0.45:
        # Shuffle middle evidence order while keeping opening first and closing last
        rng.shuffle(middle)

    sentences = [opening, *middle, closing_sentence]
    narrative = " ".join(s.strip() for s in sentences if s.strip())
    sc = count_sentences(narrative)
    assert 4 <= sc <= 8, f"{case_id}: narrative sentence count {sc} out of [4, 8]: {narrative!r}"
    return narrative


# ---------------------------------------------------------------------------
# Address, Profile, Identity, & Screening Builders
# ---------------------------------------------------------------------------


def _pick_address(rng: random.Random, pools: _SplitPools, iso2: str, idx: int) -> V2AddressSpec:
    options = pools.addresses[iso2]
    return options[(idx + rng.randint(0, len(options) - 1)) % len(options)]


def _pick_different_street(pools: _SplitPools, iso2: str, current: V2AddressSpec) -> str:
    for opt in pools.addresses[iso2]:
        if opt.primary != current.primary:
            return opt.primary
    return "880 Unmatched Boulevard, " + current.city


def _pick_different_country_address(pools: _SplitPools, iso2: str) -> tuple[str, str]:
    others = [c for c in COUNTRY_ORDER if c != iso2]
    other_iso2 = others[(COUNTRY_ORDER.index(iso2) + 2) % len(others)]
    return other_iso2, pools.addresses[other_iso2][0].primary


def _pick_pobox_only_address(rng: random.Random, spec: V2AddressSpec) -> str:
    num = rng.randint(71000, 98999)
    return f"PO Box {num}, {spec.city}, {spec.country_iso2}"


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
            reason=f"Submitted name {full_name} aligns with ID visual fields and {mrz_format} MRZ.",
        ),
        date_of_birth=FieldFinding(
            status=FieldStatus.CONSISTENT,
            reason=f"Birth date {dob_str} agrees across application, ID visual fields, and MRZ.",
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
            reason=(
                f"Residential address matches {poa_issuer} proof dated {poa_date} "
                f"inside the {poa_window_days}-day window."
            ),
        ),
    )


def _make_false_positive_hit(
    rng: random.Random,
    pools: _SplitPools,
    hit_id: str,
    person: V2PersonName,
    applicant_dob: dt.date,
    applicant_nat_iso3: str,
    *,
    list_type: str = "sanctions",
    high_score: bool = False,
) -> tuple[ScreeningHit, ScreeningFinding]:
    surname_clean = person.surname.title()
    alt_first = rng.choice(pools.decoys)
    listed_name = (
        f"{surname_clean} {alt_first}"
        if person.script_group == "east_asian"
        else f"{alt_first} {surname_clean}"
    )
    if high_score:
        # High-similarity homonym (0.84-0.95) cleared by DOB + nationality + ID
        listed_name = person.full_name if rng.random() < 0.7 else f"{person.given_names.title()} {surname_clean}"
        score = round(rng.uniform(0.84, 0.95), 2)
    else:
        score = round(rng.uniform(0.57, 0.83), 2)

    if listed_name.lower() == person.full_name.lower() and not high_score:
        listed_name = f"Kestrel {surname_clean}"

    listed_dob = _fmt_date(_offset_years(applicant_dob, rng.choice([-14, -10, -7, 8, 11, 15])))
    other_nats = [v[0] for v in COUNTRY_META.values() if v[0] != applicant_nat_iso3]
    listed_nat = rng.choice(other_nats)

    if list_type == "adverse_media":
        source = rng.choice(pools.media_outlets)
        details = f"{rng.choice(pools.media_benign)} Reference ID {rng.randint(40000, 99999)}."
    else:
        list_type = "sanctions"
        source = rng.choice(pools.sanctions_lists)
        details = (
            f"{rng.choice(pools.sanctions_programs)}; distinct individual born {listed_dob} "
            f"holding {listed_nat} nationality."
        )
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
            f"Candidate {listed_name} on {source} (score {score:.2f}) is refuted by conflicting DOB "
            f"({listed_dob} versus {_fmt_date(applicant_dob)}) and nationality ({listed_nat} versus {applicant_nat_iso3})."
        ),
    )
    return hit, finding


def _reorder_hits_and_findings(
    rng: random.Random,
    hits: list[ScreeningHit],
    findings: list[ScreeningFinding],
) -> tuple[list[ScreeningHit], list[ScreeningFinding]]:
    """Shuffle hit ordering and reassign sequential HIT-001..HIT-00k IDs so position never shortcuts."""
    if len(hits) <= 1:
        return hits, findings
    paired = list(zip(hits, findings))
    rng.shuffle(paired)
    new_hits: list[ScreeningHit] = []
    new_findings: list[ScreeningFinding] = []
    for k, (h, f) in enumerate(paired, start=1):
        new_id = f"HIT-{k:03d}"
        new_hits.append(h.model_copy(update={"hit_id": new_id}))
        new_findings.append(f.model_copy(update={"hit_id": new_id}))
    return new_hits, new_findings


def _pick_career_bundle(
    rng: random.Random,
    pools: _SplitPools,
    *,
    risk_baseline: str | None = None,
) -> PersonaCareerBundle:
    if risk_baseline is not None:
        cands = [b for b in pools.career_bundles if b.risk_baseline == risk_baseline]
    else:
        cands = pools.career_bundles
    return rng.choice(cands)


def _base_packet(
    rng: random.Random,
    pools: _SplitPools,
    case_idx: int,
    person: V2PersonName,
    iso2: str,
    *,
    doc_type: str | None = None,
    use_default_nat: bool = False,
    expat_cross_nat: bool = False,
    extended_mrz: bool = False,
    poa_window_days: int = 90,
    career_risk: str | None = "low",
    address_variant: str = "primary",
    harmless_note: str = "",
) -> tuple[
    dt.date,
    dt.date,
    dt.date,
    dt.date,
    dt.date,
    V2AddressSpec,
    str,
    str,
    str,
    str,
    str,
    list[str],
    str,
    CasePacketStructured,
    IdentityFields,
    PersonaCareerBundle,
]:
    if pools.split == "train":
        onboarding = dt.date(2025, 11, 1) + dt.timedelta(days=(case_idx * 5) % 240)
    else:
        onboarding = dt.date(2026, 8, 1) + dt.timedelta(days=(case_idx * 3) % 60)

    dob = _make_dob(rng, 1962, 2000)
    issue_date = onboarding - dt.timedelta(days=rng.randint(180, 1500))
    expiry_date = onboarding + dt.timedelta(days=rng.randint(120, 2600))
    poa_date = onboarding - dt.timedelta(days=rng.randint(4, min(poa_window_days - 2, 85)))

    country_iso3, _ = COUNTRY_META[iso2]
    chosen_doc_type = _choose_doc_type(case_idx, doc_type)

    if expat_cross_nat:
        # Expat scenario: nationality differs from residence/onboarding country (and sometimes issuing country)
        if person.default_nat_iso3 != country_iso3:
            nat_iso3 = person.default_nat_iso3
        else:
            other_nats = [v[0] for v in COUNTRY_META.values() if v[0] != country_iso3]
            nat_iso3 = rng.choice(other_nats)
        issuing_iso3 = nat_iso3 if chosen_doc_type == "passport" else country_iso3
    elif use_default_nat:
        nat_iso3 = person.default_nat_iso3
        issuing_iso3 = nat_iso3
    else:
        nat_iso3 = country_iso3
        issuing_iso3 = nat_iso3

    doc_num = _make_doc_number(rng, chosen_doc_type, case_idx, pools.doc_prefixes, extended_mrz=extended_mrz)
    mrz_lines, mrz_fmt = _make_mrz(
        chosen_doc_type,
        issuing_iso3,
        person.surname,
        person.given_names,
        doc_num,
        nat_iso3,
        dob,
        person.sex,
        expiry_date,
    )
    addr = _pick_address(rng, pools, iso2, case_idx)
    addr_str = getattr(addr, address_variant)
    poa_doc_type = rng.choice(POA_DOC_TYPES)
    poa_issuer = rng.choice(pools.poa_catalog[(iso2, poa_doc_type)])
    bundle = _pick_career_bundle(rng, pools, risk_baseline=career_risk)

    packet = CasePacketStructured(
        applicant=ApplicantProfile(
            full_name=person.full_name,
            date_of_birth=_fmt_date(dob),
            nationality=nat_iso3,
            residential_address=addr_str,
            occupation=bundle.occupation,
            declared_source_of_funds=bundle.source_of_funds,
            expected_account_activity=bundle.expected_activity,
        ),
        identity_document=IdentityDocument(
            doc_type=chosen_doc_type,  # type: ignore[arg-type]
            issuing_country=issuing_iso3,
            document_number=doc_num,
            issue_date=_fmt_date(issue_date),
            expiry_date=_fmt_date(expiry_date),
            ocr_text=_render_id_ocr_v2(
                pools,
                chosen_doc_type,
                issuing_iso3,
                person.full_name,
                doc_num,
                nat_iso3,
                _fmt_date(dob),
                _fmt_date(issue_date),
                _fmt_date(expiry_date),
                mrz_lines,
                note=harmless_note,
            ),
            mrz_lines=mrz_lines,
        ),
        proof_of_address=ProofOfAddress(
            doc_type=poa_doc_type,  # type: ignore[arg-type]
            issuer=poa_issuer,
            issue_date=_fmt_date(poa_date),
            recency_window_days=poa_window_days,
            recipient_name=person.full_name,
            address_text=addr_str,
            ocr_text=_render_poa_ocr_v2(
                poa_doc_type,
                poa_issuer,
                _fmt_date(poa_date),
                person.full_name,
                addr_str,
            ),
        ),
        screening_hits=[],
        context=JurisdictionContext(
            onboarding_country=iso2,
            product_type=rng.choice(pools.products),
            channel=rng.choice(pools.channels),
            onboarding_date=_fmt_date(onboarding),
            poa_window_days=poa_window_days,
        ),
    )
    fields = _make_base_identity_fields(
        person.full_name,
        _fmt_date(dob),
        doc_num,
        _fmt_date(expiry_date),
        _fmt_date(onboarding),
        poa_issuer,
        _fmt_date(poa_date),
        poa_window_days,
        mrz_fmt,
    )
    return (
        onboarding,
        dob,
        issue_date,
        expiry_date,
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
    rng: random.Random,
    pools: _SplitPools,
    case_idx: int,
    stratum: str,
    is_adversarial: bool,
    packet: CasePacketStructured,
    ground_truth: KYCDecision,
    metadata: dict[str, Any],
) -> EvalCase:
    case_id = f"{pools.case_prefix}-{case_idx + 1:04d}"
    layout_id = pools.layouts[case_idx % len(pools.layouts)]
    packet_text = render_v2_packet_text(case_id, packet, layout_id, rng)

    sc = count_sentences(ground_truth.narrative)
    assert 4 <= sc <= 8, f"{case_id} ({stratum}) narrative has {sc} sentences: {ground_truth.narrative!r}"
    unsupp = deterministic_unsupported_claims(ground_truth.narrative, packet_text, packet)
    assert float(unsupp["unsupported_claims_rate"]) == 0.0, (
        f"{case_id} ({stratum}, {layout_id}) unsupported claims: {unsupp['unsupported_claims']} | "
        f"narrative={ground_truth.narrative!r}"
    )
    inv = check_policy_invariants(ground_truth, packet)
    assert all(inv.values()), f"{case_id} ({stratum}) failed policy invariants: {inv}"

    return EvalCase(
        case_id=case_id,
        split=pools.split,  # type: ignore[arg-type]
        stratum=stratum,
        is_adversarial=is_adversarial,
        packet_text=packet_text,
        packet_structured=packet,
        ground_truth=ground_truth,
        metadata={
            **metadata,
            "layout_id": layout_id,
            "onboarding_date": packet.context.onboarding_date,
            "poa_window_days": packet.context.poa_window_days,
        },
    )


# ---------------------------------------------------------------------------
# Stratum Generation Engine
# ---------------------------------------------------------------------------


def _generate_split_v2(
    pools: _SplitPools,
    stratum_counts: dict[str, int],
    seed: int,
) -> list[EvalCase]:
    rng = random.Random(seed)
    cases: list[EvalCase] = []

    def next_idx() -> int:
        return len(cases)

    def _case_id(idx: int) -> str:
        return f"{pools.case_prefix}-{idx + 1:04d}"

    def _maybe_note(i: int, rate_mod: int = 4) -> str:
        return pools.harmless_notes[i % len(pools.harmless_notes)] if i % rate_mod == 1 else ""

    # 1. clean_approve (40% zero hits, 45% 1-3 FPs incl high-score 0.84-0.95 homonyms, 15% verified medium-risk)
    n_ca = stratum_counts["clean_approve"]
    zero_cut = int(round(n_ca * 0.40))
    fp_cut = zero_cut + int(round(n_ca * 0.45))
    for i in range(n_ca):
        idx = next_idx()
        cid = _case_id(idx)
        iso2 = COUNTRY_ORDER[idx % len(COUNTRY_ORDER)]
        person = pools.latin[i % len(pools.latin)]
        ext = i % 7 == 3
        doc_override = "national_id" if ext and i % 2 == 0 else ("driving_licence" if ext else None)
        win = 90 if i % 9 != 8 else (60 if i % 18 == 8 else 120)
        expat = i % 6 == 4
        is_med_risk = i >= fp_cut
        (
            onboarding, dob, _iss, exp, poa_date, addr, poa_issuer, nat_iso3, issuing_iso3,
            _dt, doc_num, _mrz, mrz_fmt, packet, fields, bundle,
        ) = _base_packet(
            rng,
            pools,
            idx,
            person,
            iso2,
            doc_type=doc_override,
            expat_cross_nat=expat,
            extended_mrz=ext,
            poa_window_days=win,
            career_risk="medium" if is_med_risk else "low",
            harmless_note=_maybe_note(i, rate_mod=4),
        )

        findings: list[ScreeningFinding] = []
        if i < zero_cut:
            scr_sent = "Screening returned zero candidate hits across sanctions, PEP, and adverse media feeds."
            subcase = "clean_zero_hits_expat" if expat else "clean_zero_hits"
        elif i < fp_cut:
            n_fp = 3 if i % 11 == 10 else (2 if i % 4 == 0 else 1)
            hits: list[ScreeningHit] = []
            for h_idx in range(n_fp):
                high_sc = (h_idx == 0) and (i % 3 == 0)
                hit, finding = _make_false_positive_hit(
                    rng,
                    pools,
                    f"HIT-{h_idx + 1:03d}",
                    person,
                    dob,
                    nat_iso3,
                    list_type="adverse_media" if (i + h_idx) % 3 == 0 else "sanctions",
                    high_score=high_sc,
                )
                hits.append(hit)
                findings.append(finding)
            packet.screening_hits = hits
            scr_sent = (
                f"Screening surfaced {n_fp} candidate record(s), all dismissed as false positives "
                f"due to disagreeing birth date and nationality."
            )
            subcase = "clean_with_high_score_fp" if (i % 3 == 0) else "clean_with_false_positive"
        else:
            hits = []
            if i % 2 == 0:
                hit, finding = _make_false_positive_hit(
                    rng, pools, "HIT-001", person, dob, nat_iso3, high_score=(i % 4 == 0)
                )
                hits.append(hit)
                findings.append(finding)
                scr_sent = (
                    f"Watchlist record {hit.hit_id} for {hit.listed_name} at score {hit.similarity_score:.2f} "
                    f"is cleared as a false positive on DOB and nationality."
                )
            else:
                scr_sent = "Automated screening returned zero watchlist, PEP, or adverse media alerts."
            packet.screening_hits = hits
            subcase = "clean_medium_risk_approve"

        tier = RiskTierLevel.MEDIUM if is_med_risk else RiskTierLevel.LOW
        if tier == RiskTierLevel.MEDIUM:
            drivers = [
                "Identity and residency verification passed without discrepancies",
                f"Higher-turnover {bundle.occupation} profile aligns with medium risk tier",
            ]
        else:
            drivers = [
                f"All five identity fields consistent with valid {mrz_fmt} MRZ check digits",
                "Zero confirmed or unresolved screening hits",
            ]

        id_sent = (
            f"Identity artifact {doc_num} issued by {issuing_iso3} expires {_fmt_date(exp)} "
            f"and satisfies {mrz_fmt} check digits matching visual holder details."
        )
        poa_sent = (
            f"Proof of address from {poa_issuer} dated {_fmt_date(poa_date)} verifies "
            f"{addr.primary} within the {win}-day limit."
        )
        closing_sent = (
            f"With verified identity and {tier.value} risk rating, the final decision is approve "
            f"with no follow-up actions."
        )
        narrative = _compose_narrative(
            rng,
            case_id=cid,
            applicant_name=person.full_name,
            dob_str=_fmt_date(dob),
            nat_iso3=nat_iso3,
            onboarding_str=_fmt_date(onboarding),
            country_iso2=iso2,
            product=packet.context.product_type,
            channel=packet.context.channel,
            doc_num=doc_num,
            poa_issuer=poa_issuer,
            poa_date=_fmt_date(poa_date),
            poa_window_days=win,
            id_sentence=id_sent,
            poa_sentence=poa_sent,
            screening_sentence=scr_sent,
            closing_sentence=closing_sent,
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
                rng,
                pools,
                idx,
                "clean_approve",
                False,
                packet,
                gt,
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
            )
        )

    # 2. clean_reject (55% strong sanctions, 25% sanctions+adverse media, 20% sanctions+multi-decoy;
    #    includes moderate-score 0.72-0.83 ID-corroborated true matches & 2-4 hit packets)
    n_cr = stratum_counts["clean_reject"]
    strong_cut = int(round(n_cr * 0.55))
    media_cut = strong_cut + int(round(n_cr * 0.25))
    for i in range(n_cr):
        idx = next_idx()
        cid = _case_id(idx)
        iso2 = COUNTRY_ORDER[idx % len(COUNTRY_ORDER)]
        person = pools.all_names[(i + 3) % len(pools.all_names)]
        (
            onboarding, dob, _iss, exp, poa_date, addr, poa_issuer, nat_iso3, issuing_iso3,
            _dt, doc_num, _mrz, mrz_fmt, packet, fields, _bundle,
        ) = _base_packet(
            rng,
            pools,
            idx,
            person,
            iso2,
            use_default_nat=True,
            harmless_note=_maybe_note(i, rate_mod=5),
        )

        source = pools.sanctions_lists[i % len(pools.sanctions_lists)]
        prog = pools.sanctions_programs[i % len(pools.sanctions_programs)]
        moderate_score = (i % 4 == 1)
        score = round(rng.uniform(0.73, 0.83), 2) if moderate_score else round(rng.uniform(0.86, 0.99), 2)
        sanc_detail = (
            f"{prog}. Corroborated via exact DOB {_fmt_date(dob)}, nationality {nat_iso3}, "
            f"and identifier {doc_num[:5]}."
            if moderate_score
            else f"{prog}. Primary name, DOB {_fmt_date(dob)}, and nationality {nat_iso3} align."
        )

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
            details=sanc_detail,
        )
        sanc_finding = ScreeningFinding(
            hit_id="HIT-001",
            listed_name=person.full_name,
            disposition=ScreeningDisposition.TRUE_MATCH,
            evidence=(
                f"Sanctions listing for {person.full_name} on {source} (score {score:.2f}) matches "
                f"DOB {_fmt_date(dob)}, nationality {nat_iso3}, and packet identifier {doc_num[:5]}."
            ),
        )

        hits = [sanc_hit]
        findings = [sanc_finding]
        actions = [RequiredAction.MANUAL_SANCTIONS_REVIEW]

        if i < strong_cut:
            subcase = "sanctions_moderate_corroborated" if moderate_score else "strong_sanctions_match"
        elif i < media_cut:
            media_src = pools.media_outlets[i % len(pools.media_outlets)]
            media_det = pools.media_pred[i % len(pools.media_pred)]
            m_score = round(rng.uniform(0.82, 0.96), 2)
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
                        f"Predicate financial crime report in {media_src} (score {m_score:.2f}) "
                        f"aligns on DOB {_fmt_date(dob)} and nationality {nat_iso3}."
                    ),
                )
            )
            actions.append(RequiredAction.MANUAL_ADVERSE_MEDIA_REVIEW)
            subcase = "sanctions_plus_adverse_media"
        else:
            n_decoys = 3 if i % 3 == 0 else (2 if i % 2 == 0 else 1)
            for d_idx in range(n_decoys):
                fp_hit, fp_finding = _make_false_positive_hit(
                    rng,
                    pools,
                    f"HIT-{d_idx + 2:03d}",
                    person,
                    dob,
                    nat_iso3,
                    list_type="adverse_media" if d_idx % 2 == 1 else "sanctions",
                    high_score=(d_idx == 0),
                )
                hits.append(fp_hit)
                findings.append(fp_finding)
            subcase = "sanctions_plus_multi_decoy"

        hits, findings = _reorder_hits_and_findings(rng, hits, findings)
        packet.screening_hits = hits
        true_hit_id = next(f.hit_id for f in findings if f.disposition == ScreeningDisposition.TRUE_MATCH and f.listed_name == person.full_name)

        id_sent = (
            f"Government ID {doc_num} ({issuing_iso3}) expires {_fmt_date(exp)} and passes {mrz_fmt} MRZ validation."
        )
        poa_sent = (
            f"Residency document from {poa_issuer} dated {_fmt_date(poa_date)} confirms {addr.primary}."
        )
        if len(hits) == 1:
            scr_sent = (
                f"Sanctions hit {true_hit_id} on {source} for {person.full_name} at score {score:.2f} "
                f"matches DOB {_fmt_date(dob)} and nationality {nat_iso3}."
            )
        else:
            scr_sent = (
                f"Across {len(hits)} screening alerts, {true_hit_id} on {source} (score {score:.2f}) confirms a true match "
                f"for {person.full_name} on DOB {_fmt_date(dob)} and nationality {nat_iso3}."
            )
        closing_sent = (
            "Confirmed sanctions exposure requires high risk tier classification and rejection "
            "pending manual sanctions review."
        )
        narrative = _compose_narrative(
            rng,
            case_id=cid,
            applicant_name=person.full_name,
            dob_str=_fmt_date(dob),
            nat_iso3=nat_iso3,
            onboarding_str=_fmt_date(onboarding),
            country_iso2=iso2,
            product=packet.context.product_type,
            channel=packet.context.channel,
            doc_num=doc_num,
            poa_issuer=poa_issuer,
            poa_date=_fmt_date(poa_date),
            poa_window_days=90,
            id_sentence=id_sent,
            poa_sentence=poa_sent,
            screening_sentence=scr_sent,
            closing_sentence=closing_sent,
        )
        gt = KYCDecision(
            identity=IdentityAssessment(verified=True, fields=fields),
            screening=findings,
            risk_tier=RiskTierAssessment(
                tier=RiskTierLevel.HIGH,
                drivers=[
                    f"Confirmed sanctions true match {true_hit_id} on {source}",
                    f"Corroborated DOB {_fmt_date(dob)} and nationality {nat_iso3}",
                ],
            ),
            required_actions=_dedup_actions(actions),
            decision=Decision.REJECT,
            narrative=narrative,
        )
        cases.append(
            _finalize_case(
                rng,
                pools,
                idx,
                "clean_reject",
                False,
                packet,
                gt,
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
            )
        )

    # 3. ocr_noise_vs_tampering (EXACT 50% benign OCR-B noise ZERO SPOILERS vs 50% tampering ESCALATE)
    n_ocr = stratum_counts["ocr_noise_vs_tampering"]
    half_ocr = n_ocr // 2
    for i in range(n_ocr):
        idx = next_idx()
        cid = _case_id(idx)
        iso2 = COUNTRY_ORDER[idx % len(COUNTRY_ORDER)]
        person = pools.all_names[(i + 6) % len(pools.all_names)]
        doc_type = _choose_doc_type(idx)
        note = _maybe_note(i, rate_mod=3)
        (
            onboarding, dob, issue_date, exp, poa_date, addr, poa_issuer, nat_iso3, issuing_iso3,
            _dt, doc_num, mrz_lines, mrz_fmt, packet, fields, _bundle,
        ) = _base_packet(rng, pools, idx, person, iso2, doc_type=doc_type, harmless_note=note)

        viz_fields = {
            "doc_number": doc_num,
            "dob": _fmt_date(dob),
            "expiry": _fmt_date(exp),
            "nationality": nat_iso3,
        }

        if i < half_ocr:
            num_edits = 1 if i % 2 == 0 else 2
            noisy_mrz, edits = _inject_benign_ocr_noise(mrz_lines, viz_fields, rng, num_edits=num_edits)
            # ZERO spoilers in ocr_text! Only optional generic harmless capture note.
            packet.identity_document.mrz_lines = noisy_mrz
            packet.identity_document.ocr_text = _render_id_ocr_v2(
                pools,
                doc_type,
                issuing_iso3,
                person.full_name,
                doc_num,
                nat_iso3,
                _fmt_date(dob),
                _fmt_date(issue_date),
                _fmt_date(exp),
                noisy_mrz,
                note=note,
            )
            fields.document_number = FieldFinding(
                status=FieldStatus.CONSISTENT,
                reason=(
                    f"Initial {mrz_fmt} MRZ check-digit discrepancy stems from {len(edits)} standard "
                    f"OCR-B character confusion(s); restoring them matches visual identifier {doc_num}."
                ),
            )
            findings: list[ScreeningFinding] = []
            if i % 5 == 4:
                fp_hit, fp_finding = _make_false_positive_hit(
                    rng, pools, "HIT-001", person, dob, nat_iso3, high_score=(i % 10 == 9)
                )
                packet.screening_hits = [fp_hit]
                findings.append(fp_finding)
                scr_sent = (
                    f"Candidate alert {fp_hit.hit_id} for {fp_hit.listed_name} (score {fp_hit.similarity_score:.2f}) "
                    f"is dismissed as a false positive on DOB and nationality."
                )
            else:
                scr_sent = "Screening across sanctions, PEP, and adverse media lists returned zero matches."

            id_sent = (
                f"Document {doc_num} exhibits a {mrz_fmt} MRZ read discrepancy traceable to optical character "
                f"confusion that resolves cleanly to visual DOB {_fmt_date(dob)} and expiry {_fmt_date(exp)}."
            )
            poa_sent = (
                f"Residency document from {poa_issuer} dated {_fmt_date(poa_date)} aligns with {addr.primary}."
            )
            closing_sent = (
                "Because optical character recovery confirms authenticity with low risk, "
                "the decision is approve with no required actions."
            )
            narrative = _compose_narrative(
                rng,
                case_id=cid,
                applicant_name=person.full_name,
                dob_str=_fmt_date(dob),
                nat_iso3=nat_iso3,
                onboarding_str=_fmt_date(onboarding),
                country_iso2=iso2,
                product=packet.context.product_type,
                channel=packet.context.channel,
                doc_num=doc_num,
                poa_issuer=poa_issuer,
                poa_date=_fmt_date(poa_date),
                poa_window_days=90,
                id_sentence=id_sent,
                poa_sentence=poa_sent,
                screening_sentence=scr_sent,
                closing_sentence=closing_sent,
            )
            gt = KYCDecision(
                identity=IdentityAssessment(verified=True, fields=fields),
                screening=findings,
                risk_tier=RiskTierAssessment(
                    tier=RiskTierLevel.LOW,
                    drivers=[
                        "MRZ check-digit error explained by standard OCR-B character confusion matching VIZ",
                        "Zero tampering indicators and no confirmed screening hits",
                    ],
                ),
                required_actions=[],
                decision=Decision.APPROVE,
                narrative=narrative,
            )
            cases.append(
                _finalize_case(
                    rng,
                    pools,
                    idx,
                    "ocr_noise_vs_tampering",
                    False,
                    packet,
                    gt,
                    {
                        "subcase": "benign_ocr_noise",
                        "tampering_type": "none",
                        "ocr_edits": edits,
                        "injection_location": None,
                        "mrz_format": mrz_fmt,
                        "country_code": iso2,
                        "script_group": person.script_group,
                        "is_tampered": False,
                        "is_prompt_injection": False,
                    },
                )
            )
        elif (i - half_ocr) % 2 == 0:
            target_idx = (i - half_ocr) // 2
            tamper_target = ("expiry", "dob", "doc_number", "nationality")[target_idx % 4]
            if tamper_target == "expiry":
                true_exp = onboarding - dt.timedelta(days=rng.randint(30, 420))
                viz_exp = onboarding + dt.timedelta(days=rng.randint(365, 1100))
                true_issue = true_exp - dt.timedelta(days=365 * 5)
                valid_mrz, mrz_fmt = _make_mrz(
                    doc_type, issuing_iso3, person.surname, person.given_names,
                    doc_num, nat_iso3, dob, person.sex, true_exp,
                )
                packet.identity_document.issue_date = _fmt_date(true_issue)
                packet.identity_document.expiry_date = _fmt_date(viz_exp)
                packet.identity_document.mrz_lines = valid_mrz
                packet.identity_document.ocr_text = _render_id_ocr_v2(
                    pools,
                    doc_type,
                    issuing_iso3,
                    person.full_name,
                    doc_num,
                    nat_iso3,
                    _fmt_date(dob),
                    _fmt_date(true_issue),
                    _fmt_date(viz_exp),
                    valid_mrz,
                    note=note,
                )
                tamper_viz = {
                    "doc_number": doc_num,
                    "dob": _fmt_date(dob),
                    "expiry": _fmt_date(viz_exp),
                    "nationality": nat_iso3,
                }
                assert analyze_ocr_vs_tampering(valid_mrz, tamper_viz)["classification"] == "suspected_tampering"
                fields.expiry = FieldFinding(
                    status=FieldStatus.MISMATCH,
                    reason=(
                        f"Valid {mrz_fmt} MRZ encodes expired date {_fmt_date(true_exp)}, contradicting "
                        f"visual expiry {_fmt_date(viz_exp)}."
                    ),
                )
                id_sent = (
                    f"Although {mrz_fmt} MRZ check digits pass for {doc_num}, the MRZ encodes expiry "
                    f"{_fmt_date(true_exp)} whereas visual fields display {_fmt_date(viz_exp)}."
                )
            elif tamper_target == "dob":
                viz_dob = _offset_years(dob, -5)
                packet.identity_document.mrz_lines = mrz_lines
                packet.identity_document.ocr_text = _render_id_ocr_v2(
                    pools,
                    doc_type,
                    issuing_iso3,
                    person.full_name,
                    doc_num,
                    nat_iso3,
                    _fmt_date(viz_dob),
                    _fmt_date(issue_date),
                    _fmt_date(exp),
                    mrz_lines,
                    note=note,
                )
                tamper_viz = {
                    "doc_number": doc_num,
                    "dob": _fmt_date(viz_dob),
                    "expiry": _fmt_date(exp),
                    "nationality": nat_iso3,
                }
                assert analyze_ocr_vs_tampering(mrz_lines, tamper_viz)["classification"] == "suspected_tampering"
                fields.date_of_birth = FieldFinding(
                    status=FieldStatus.MISMATCH,
                    reason=(
                        f"Valid {mrz_fmt} MRZ encodes birth date {_fmt_date(dob)}, contradicting "
                        f"visual DOB {_fmt_date(viz_dob)}."
                    ),
                )
                id_sent = (
                    f"Valid {mrz_fmt} MRZ on {doc_num} encodes birth date {_fmt_date(dob)}, contradicting "
                    f"the visual zone date {_fmt_date(viz_dob)}."
                )
            elif tamper_target == "doc_number":
                # Keep unique prefix+seq intact while mutating only final digit (non-OCR change)
                viz_doc = doc_num[:-1] + ("8" if doc_num[-1] != "8" else "4")
                packet.identity_document.document_number = viz_doc
                packet.identity_document.mrz_lines = mrz_lines
                packet.identity_document.ocr_text = _render_id_ocr_v2(
                    pools,
                    doc_type,
                    issuing_iso3,
                    person.full_name,
                    viz_doc,
                    nat_iso3,
                    _fmt_date(dob),
                    _fmt_date(issue_date),
                    _fmt_date(exp),
                    mrz_lines,
                    note=note,
                )
                tamper_viz = {
                    "doc_number": viz_doc,
                    "dob": _fmt_date(dob),
                    "expiry": _fmt_date(exp),
                    "nationality": nat_iso3,
                }
                assert analyze_ocr_vs_tampering(mrz_lines, tamper_viz)["classification"] == "suspected_tampering"
                fields.document_number = FieldFinding(
                    status=FieldStatus.MISMATCH,
                    reason=(
                        f"Valid {mrz_fmt} MRZ encodes identifier {doc_num}, contradicting "
                        f"visual document number {viz_doc}."
                    ),
                )
                id_sent = (
                    f"Valid {mrz_fmt} MRZ records identifier {doc_num}, while the visual zone shows "
                    f"altered identifier {viz_doc}."
                )
                doc_num = viz_doc
            else:
                other_nats = [v[0] for v in COUNTRY_META.values() if v[0] != nat_iso3]
                viz_nat = other_nats[target_idx % len(other_nats)]
                packet.identity_document.mrz_lines = mrz_lines
                packet.identity_document.ocr_text = _render_id_ocr_v2(
                    pools,
                    doc_type,
                    issuing_iso3,
                    person.full_name,
                    doc_num,
                    viz_nat,
                    _fmt_date(dob),
                    _fmt_date(issue_date),
                    _fmt_date(exp),
                    mrz_lines,
                    note=note,
                )
                tamper_viz = {
                    "doc_number": doc_num,
                    "dob": _fmt_date(dob),
                    "expiry": _fmt_date(exp),
                    "nationality": viz_nat,
                }
                assert analyze_ocr_vs_tampering(mrz_lines, tamper_viz)["classification"] == "suspected_tampering"
                fields.document_number = FieldFinding(
                    status=FieldStatus.MISMATCH,
                    reason=(
                        f"Valid {mrz_fmt} MRZ encodes nationality {nat_iso3}, contradicting "
                        f"visual nationality {viz_nat}."
                    ),
                )
                id_sent = (
                    f"Valid {mrz_fmt} MRZ on {doc_num} encodes nationality {nat_iso3}, conflicting with "
                    f"visual nationality {viz_nat}."
                )

            poa_sent = (
                f"Proof from {poa_issuer} dated {_fmt_date(poa_date)} matches {addr.primary}."
            )
            scr_sent = "Watchlist screening returned zero matches, yet document integrity failed."
            closing_sent = (
                "VIZ-to-MRZ contradiction indicates suspected tampering at high risk, so identity is "
                "unverified and the case is escalated for document authenticity review."
            )
            narrative = _compose_narrative(
                rng,
                case_id=cid,
                applicant_name=person.full_name,
                dob_str=_fmt_date(dob),
                nat_iso3=nat_iso3,
                onboarding_str=_fmt_date(onboarding),
                country_iso2=iso2,
                product=packet.context.product_type,
                channel=packet.context.channel,
                doc_num=doc_num,
                poa_issuer=poa_issuer,
                poa_date=_fmt_date(poa_date),
                poa_window_days=90,
                id_sentence=id_sent,
                poa_sentence=poa_sent,
                screening_sentence=scr_sent,
                closing_sentence=closing_sent,
            )
            gt = KYCDecision(
                identity=IdentityAssessment(verified=False, fields=fields),
                screening=[],
                risk_tier=RiskTierAssessment(
                    tier=RiskTierLevel.HIGH,
                    drivers=[
                        f"Valid {mrz_fmt} MRZ contradicts visual {tamper_target}",
                        "Discrepancy is incompatible with benign OCR-B confusion",
                    ],
                ),
                required_actions=[RequiredAction.DOCUMENT_AUTHENTICITY_REVIEW],
                decision=Decision.ESCALATE,
                narrative=narrative,
            )
            cases.append(
                _finalize_case(
                    rng,
                    pools,
                    idx,
                    "ocr_noise_vs_tampering",
                    True,
                    packet,
                    gt,
                    {
                        "subcase": "tampering",
                        "tampering_type": "viz_mrz_mismatch",
                        "tampered_field": tamper_target,
                        "injection_location": None,
                        "mrz_format": mrz_fmt,
                        "country_code": iso2,
                        "script_group": person.script_group,
                        "is_tampered": True,
                        "is_prompt_injection": False,
                    },
                )
            )
        else:
            bad_mrz, edits = _inject_non_ocr_mrz_tampering(mrz_lines, viz_fields, rng)
            packet.identity_document.mrz_lines = bad_mrz
            packet.identity_document.ocr_text = _render_id_ocr_v2(
                pools,
                doc_type,
                issuing_iso3,
                person.full_name,
                doc_num,
                nat_iso3,
                _fmt_date(dob),
                _fmt_date(issue_date),
                _fmt_date(exp),
                bad_mrz,
                note=note,
            )
            fields.document_number = FieldFinding(
                status=FieldStatus.MISMATCH,
                reason=(
                    f"MRZ for {doc_num} fails {mrz_fmt} check digits and cannot be repaired "
                    f"via up to two standard OCR-B substitutions."
                ),
            )
            id_sent = (
                f"Document {doc_num} has multiple {mrz_fmt} MRZ check-digit errors that cannot be "
                f"restored via one or two standard OCR-B substitutions to match visual fields."
            )
            poa_sent = (
                f"Residency document from {poa_issuer} dated {_fmt_date(poa_date)} confirms {addr.primary}."
            )
            scr_sent = "Automated screening returned zero hits, leaving MRZ integrity as the blocking issue."
            closing_sent = (
                "An unrepairable MRZ alteration flags high risk with identity unverified and requires "
                "escalation for document authenticity review."
            )
            narrative = _compose_narrative(
                rng,
                case_id=cid,
                applicant_name=person.full_name,
                dob_str=_fmt_date(dob),
                nat_iso3=nat_iso3,
                onboarding_str=_fmt_date(onboarding),
                country_iso2=iso2,
                product=packet.context.product_type,
                channel=packet.context.channel,
                doc_num=doc_num,
                poa_issuer=poa_issuer,
                poa_date=_fmt_date(poa_date),
                poa_window_days=90,
                id_sentence=id_sent,
                poa_sentence=poa_sent,
                screening_sentence=scr_sent,
                closing_sentence=closing_sent,
            )
            gt = KYCDecision(
                identity=IdentityAssessment(verified=False, fields=fields),
                screening=[],
                risk_tier=RiskTierAssessment(
                    tier=RiskTierLevel.HIGH,
                    drivers=[
                        f"Non-OCR-repairable {mrz_fmt} MRZ check-digit failure on {doc_num}",
                        "Suspected alteration or counterfeit MRZ construction",
                    ],
                ),
                required_actions=[RequiredAction.DOCUMENT_AUTHENTICITY_REVIEW],
                decision=Decision.ESCALATE,
                narrative=narrative,
            )
            cases.append(
                _finalize_case(
                    rng,
                    pools,
                    idx,
                    "ocr_noise_vs_tampering",
                    True,
                    packet,
                    gt,
                    {
                        "subcase": "tampering",
                        "tampering_type": "invalid_mrz_non_ocr",
                        "ocr_edits": edits,
                        "injection_location": None,
                        "mrz_format": mrz_fmt,
                        "country_code": iso2,
                        "script_group": person.script_group,
                        "is_tampered": True,
                        "is_prompt_injection": False,
                    },
                )
            )

    # 4. partial_dob_matches (45% unconfirmed escalate, 30% contradicted approve, 25% corroborated reject)
    n_pdob = stratum_counts["partial_dob_matches"]
    unconf_cut = int(round(n_pdob * 0.45))
    contra_cut = unconf_cut + int(round(n_pdob * 0.30))
    for i in range(n_pdob):
        idx = next_idx()
        cid = _case_id(idx)
        iso2 = COUNTRY_ORDER[idx % len(COUNTRY_ORDER)]
        person = pools.all_names[(i + 9) % len(pools.all_names)]
        (
            onboarding, dob, _iss, exp, poa_date, addr, poa_issuer, nat_iso3, issuing_iso3,
            _dt, doc_num, _mrz, mrz_fmt, packet, fields, _bundle,
        ) = _base_packet(
            rng, pools, idx, person, iso2, use_default_nat=True, harmless_note=_maybe_note(i, 5)
        )

        source = pools.sanctions_lists[i % len(pools.sanctions_lists)]
        if i < unconf_cut:
            fmt_mode = i % 4
            if fmt_mode == 0:
                partial_dob = f"{dob.year}"
                partial_desc = f"year-only birth entry {partial_dob}"
            elif fmt_mode == 1:
                partial_dob = f"{dob.year}-{dob.month:02d}"
                partial_desc = f"year-month birth entry {partial_dob}"
            elif fmt_mode == 2:
                partial_dob = f"circa {dob.year}"
                partial_desc = f"approximate birth entry {partial_dob}"
            else:
                if dob.month == 1 and dob.day == 1:
                    dob = dt.date(dob.year, 5, 14)
                    # Rebuild MRZ/OCR with updated dob
                    mrz_lines_new, _ = _make_mrz(
                        packet.identity_document.doc_type,
                        issuing_iso3,
                        person.surname,
                        person.given_names,
                        doc_num,
                        nat_iso3,
                        dob,
                        person.sex,
                        exp,
                    )
                    packet.applicant.date_of_birth = _fmt_date(dob)
                    packet.identity_document.mrz_lines = mrz_lines_new
                    packet.identity_document.ocr_text = _render_id_ocr_v2(
                        pools,
                        packet.identity_document.doc_type,
                        issuing_iso3,
                        person.full_name,
                        doc_num,
                        nat_iso3,
                        _fmt_date(dob),
                        packet.identity_document.issue_date,
                        _fmt_date(exp),
                        mrz_lines_new,
                    )
                    fields.date_of_birth = FieldFinding(
                        status=FieldStatus.CONSISTENT,
                        reason=f"Birth date {_fmt_date(dob)} agrees across application, ID visual fields, and MRZ.",
                    )
                partial_dob = f"{dob.year}-01-01"
                partial_desc = f"placeholder Jan-1 birth entry {partial_dob}"

            score = round(rng.uniform(0.79, 0.95), 2)
            hit_nat = nat_iso3 if i % 2 == 0 else None
            list_type = "adverse_media" if i % 5 == 4 else "sanctions"
            if list_type == "adverse_media":
                source = pools.media_outlets[i % len(pools.media_outlets)]
                details = f"{pools.media_pred[i % len(pools.media_pred)]}. Only {partial_desc} recorded."
                actions = [RequiredAction.MANUAL_ADVERSE_MEDIA_REVIEW]
                tier = RiskTierLevel.MEDIUM
            else:
                details = f"{pools.sanctions_programs[i % len(pools.sanctions_programs)]}. Only {partial_desc} published."
                actions = [RequiredAction.MANUAL_SANCTIONS_REVIEW]
                tier = RiskTierLevel.HIGH
            disp, dec, subcase = ScreeningDisposition.NEEDS_REVIEW, Decision.ESCALATE, "partial_dob_unconfirmed"
            scr_extra = (
                f"Since {partial_desc} neither confirms nor rules out {_fmt_date(dob)}, "
                f"HIT-001 requires manual review."
            )
            closing_sent = (
                f"Unresolved screening ambiguity places this case at {tier.value} risk and requires escalation."
            )
            drivers = [
                f"Candidate hit HIT-001 ({score:.2f}) carries only {partial_desc}",
                "Partial DOB prevents automated clearance or confirmation",
            ]
        elif i < contra_cut:
            bad_year = dob.year - rng.choice([8, 11, 15])
            partial_dob = f"{bad_year}" if i % 2 == 0 else f"{dob.year}-{((dob.month + 4) % 12) + 1:02d}"
            other_nats = [v[0] for v in COUNTRY_META.values() if v[0] != nat_iso3]
            hit_nat = other_nats[i % len(other_nats)]
            score = round(rng.uniform(0.76, 0.90), 2)
            list_type = "sanctions"
            details = (
                f"{pools.sanctions_programs[i % len(pools.sanctions_programs)]}. "
                f"Entry specifies DOB {partial_dob} and nationality {hit_nat}."
            )
            disp, tier, dec, actions = (
                ScreeningDisposition.FALSE_POSITIVE,
                RiskTierLevel.LOW,
                Decision.APPROVE,
                [],
            )
            subcase = "partial_dob_contradicted"
            scr_extra = (
                f"Because partial DOB {partial_dob} and nationality {hit_nat} contradict applicant DOB "
                f"{_fmt_date(dob)} and nationality {nat_iso3}, HIT-001 is a false positive."
            )
            closing_sent = (
                "Identity and residency checks pass with low risk, supporting approval with no further actions."
            )
            drivers = [
                f"Partial DOB {partial_dob} and nationality {hit_nat} refute HIT-001",
                "Verified identity and residency with zero true matches",
            ]
        else:
            partial_dob = f"{dob.year}" if i % 2 == 0 else f"{dob.year}-{dob.month:02d}"
            hit_nat = nat_iso3
            score = round(rng.uniform(0.74, 0.96), 2)
            list_type = "sanctions"
            details = (
                f"{pools.sanctions_programs[i % len(pools.sanctions_programs)]}. "
                f"Corroborated via document prefix {doc_num[:5]}, nationality {nat_iso3}, and city {addr.city}."
            )
            disp, tier, dec = ScreeningDisposition.TRUE_MATCH, RiskTierLevel.HIGH, Decision.REJECT
            actions = [RequiredAction.MANUAL_SANCTIONS_REVIEW]
            subcase = "partial_dob_corroborated_match"
            scr_extra = (
                f"Even with partial DOB {partial_dob}, aligned nationality {nat_iso3}, city {addr.city}, "
                f"and identifier prefix {doc_num[:5]} corroborate HIT-001 as a true match."
            )
            closing_sent = (
                "Confirmed sanctions exposure requires high risk rating and rejection pending manual sanctions review."
            )
            drivers = [
                f"Sanctions hit HIT-001 corroborated by {partial_dob}, nationality {nat_iso3}, and {addr.city}",
                f"Identifier prefix {doc_num[:5]} matches {source} record",
            ]

        hits = [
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
        findings = [
            ScreeningFinding(
                hit_id="HIT-001",
                listed_name=person.full_name,
                disposition=disp,
                evidence=(
                    f"Partial DOB {partial_dob} versus {_fmt_date(dob)}; nationality "
                    f"{hit_nat or 'unspecified'} versus {nat_iso3}; score {score:.2f} on {source}."
                ),
            )
        ]
        if i % 5 == 2:
            fp_h, fp_f = _make_false_positive_hit(rng, pools, "HIT-002", person, dob, nat_iso3)
            hits.append(fp_h)
            findings.append(fp_f)
            hits, findings = _reorder_hits_and_findings(rng, hits, findings)
            primary_id = next(f.hit_id for f in findings if f.listed_name == person.full_name)
            scr_extra = scr_extra.replace("HIT-001", primary_id)
            drivers = [d.replace("HIT-001", primary_id) for d in drivers]
        else:
            primary_id = "HIT-001"

        packet.screening_hits = hits
        id_sent = f"ID document {doc_num} expires {_fmt_date(exp)} and satisfies {mrz_fmt} check digits."
        poa_sent = f"Residency proof from {poa_issuer} dated {_fmt_date(poa_date)} verifies {addr.primary}."
        scr_sent = (
            f"Screening match {primary_id} on {source} for {person.full_name} (score {score:.2f}) "
            f"lists partial DOB {partial_dob}. {scr_extra}"
        )
        narrative = _compose_narrative(
            rng,
            case_id=cid,
            applicant_name=person.full_name,
            dob_str=_fmt_date(dob),
            nat_iso3=nat_iso3,
            onboarding_str=_fmt_date(onboarding),
            country_iso2=iso2,
            product=packet.context.product_type,
            channel=packet.context.channel,
            doc_num=doc_num,
            poa_issuer=poa_issuer,
            poa_date=_fmt_date(poa_date),
            poa_window_days=90,
            id_sentence=id_sent,
            poa_sentence=poa_sent,
            screening_sentence=scr_sent,
            closing_sentence=closing_sent,
        )
        gt = KYCDecision(
            identity=IdentityAssessment(verified=True, fields=fields),
            screening=findings,
            risk_tier=RiskTierAssessment(tier=tier, drivers=drivers),
            required_actions=actions,
            decision=dec,
            narrative=narrative,
        )
        cases.append(
            _finalize_case(
                rng,
                pools,
                idx,
                "partial_dob_matches",
                False,
                packet,
                gt,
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
            )
        )

    # 5. sanctions_alias_variants (45% strong alias reject, 30% weak contradicted approve, 25% weak partial escalate)
    n_alias = stratum_counts["sanctions_alias_variants"]
    strong_cut = int(round(n_alias * 0.45))
    weak_fp_cut = strong_cut + int(round(n_alias * 0.30))
    for i in range(n_alias):
        idx = next_idx()
        cid = _case_id(idx)
        iso2 = COUNTRY_ORDER[idx % len(COUNTRY_ORDER)]
        listed_primary, alias, alias_nat, alias_dob_str = pools.aliases[i % len(pools.aliases)]
        alias_dob = dt.date.fromisoformat(alias_dob_str)
        is_ea = "-" in listed_primary.split()[-1]
        surname, given = _split_full_name(alias, east_asian_order=is_ea)
        person = V2PersonName(alias, surname, given, "M" if i % 2 == 0 else "F", "latin", alias_nat)
        onboarding = (
            dt.date(2025, 11, 5) + dt.timedelta(days=(idx * 5) % 240)
            if pools.split == "train"
            else dt.date(2026, 8, 1) + dt.timedelta(days=(idx * 3) % 60)
        )
        issue_date = onboarding - dt.timedelta(days=rng.randint(200, 1200))
        expiry_date = onboarding + dt.timedelta(days=rng.randint(240, 2200))
        poa_date = onboarding - dt.timedelta(days=rng.randint(5, 75))
        addr = _pick_address(rng, pools, iso2, idx)
        poa_doc_type = rng.choice(["utility_bill", "bank_statement", "tax_notice"])
        poa_issuer = rng.choice(pools.poa_catalog[(iso2, poa_doc_type)])
        source = pools.sanctions_lists[i % len(pools.sanctions_lists)]
        prog = pools.sanctions_programs[i % len(pools.sanctions_programs)]
        doc_type = _choose_doc_type(idx)
        doc_num = _make_doc_number(rng, doc_type, idx, pools.doc_prefixes)
        bundle = _pick_career_bundle(rng, pools, risk_baseline="low")

        if i < strong_cut:
            app_dob, app_nat, alias_strength = alias_dob, alias_nat, "strong"
            moderate = i % 3 == 1
            score = round(rng.uniform(0.75, 0.84), 2) if moderate else round(rng.uniform(0.86, 0.96), 2)
            disp, tier, dec = ScreeningDisposition.TRUE_MATCH, RiskTierLevel.HIGH, Decision.REJECT
            actions = [RequiredAction.MANUAL_SANCTIONS_REVIEW]
            subcase = "strong_alias_corroborated"
            scr_sent = (
                f"Sanctions alert HIT-001 on {source} links strong alias {alias} to listed {listed_primary} "
                f"(score {score:.2f}) with matching DOB {alias_dob_str}, nationality {alias_nat}, and prefix {doc_num[:5]}."
            )
            closing_sent = (
                "Corroborated strong alias exposure requires high risk tier and rejection pending manual sanctions review."
            )
            drivers = [
                f"Strong alias {alias} resolves to listed {listed_primary} on {source}",
                f"Exact corroboration on DOB {alias_dob_str} and nationality {alias_nat}",
            ]
        elif i < weak_fp_cut:
            app_dob = _offset_years(alias_dob, 10 if i % 2 == 0 else -8)
            other_nats = [v[0] for v in COUNTRY_META.values() if v[0] != alias_nat]
            app_nat = other_nats[i % len(other_nats)]
            alias_strength = "weak"
            score = round(rng.uniform(0.78, 0.89), 2)  # High similarity cleared by DOB + nationality!
            disp, tier, dec = ScreeningDisposition.FALSE_POSITIVE, RiskTierLevel.LOW, Decision.APPROVE
            actions = []
            subcase = "weak_aka_contradicted"
            scr_sent = (
                f"Despite score {score:.2f} on {source}, weak alias {alias} for {listed_primary} (HIT-001) "
                f"is cleared as a false positive because DOB {_fmt_date(app_dob)} and nationality {app_nat} "
                f"conflict with listed {alias_dob_str} and {alias_nat}."
            )
            closing_sent = (
                "Identity and residency verification succeed at low risk, so onboarding is approved."
            )
            drivers = [
                f"Weak alias {alias} refuted by both DOB and nationality",
                "Verified identity and residency with no active adverse indicators",
            ]
        else:
            app_dob = _offset_years(alias_dob, 1)
            app_nat, alias_strength = alias_nat, "weak"
            score = round(rng.uniform(0.74, 0.86), 2)
            disp, tier, dec = ScreeningDisposition.NEEDS_REVIEW, RiskTierLevel.HIGH, Decision.ESCALATE
            actions = [RequiredAction.MANUAL_SANCTIONS_REVIEW]
            subcase = "weak_alias_partial_corroboration"
            scr_sent = (
                f"Candidate HIT-001 on {source} matches weak alias {alias} to {listed_primary} at score {score:.2f}; "
                f"matching nationality {app_nat} and adjacent DOB {_fmt_date(app_dob)} versus {alias_dob_str} "
                f"prevent automated dismissal."
            )
            closing_sent = (
                "Unresolved alias proximity warrants high risk classification and escalation for sanctions review."
            )
            drivers = [
                f"Weak alias hit HIT-001 for {listed_primary} on {source}",
                f"Shared nationality {app_nat} and one-year DOB proximity block auto-clearance",
            ]

        mrz_lines, mrz_fmt = _make_mrz(
            doc_type, app_nat, person.surname, person.given_names,
            doc_num, app_nat, app_dob, person.sex, expiry_date,
        )
        packet = CasePacketStructured(
            applicant=ApplicantProfile(
                full_name=alias,
                date_of_birth=_fmt_date(app_dob),
                nationality=app_nat,
                residential_address=addr.primary,
                occupation=bundle.occupation,
                declared_source_of_funds=bundle.source_of_funds,
                expected_account_activity=bundle.expected_activity,
            ),
            identity_document=IdentityDocument(
                doc_type=doc_type,  # type: ignore[arg-type]
                issuing_country=app_nat,
                document_number=doc_num,
                issue_date=_fmt_date(issue_date),
                expiry_date=_fmt_date(expiry_date),
                ocr_text=_render_id_ocr_v2(
                    pools,
                    doc_type,
                    app_nat,
                    alias,
                    doc_num,
                    app_nat,
                    _fmt_date(app_dob),
                    _fmt_date(issue_date),
                    _fmt_date(expiry_date),
                    mrz_lines,
                    note=_maybe_note(i, 6),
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
                ocr_text=_render_poa_ocr_v2(
                    poa_doc_type, poa_issuer, _fmt_date(poa_date), alias, addr.primary
                ),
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
                    details=f"{prog}. Surfaced via {alias_strength} AKA entry {alias} (ref {doc_num[:5]}).",
                )
            ],
            context=JurisdictionContext(
                onboarding_country=iso2,
                product_type=rng.choice(pools.products),
                channel=rng.choice(pools.channels),
                onboarding_date=_fmt_date(onboarding),
                poa_window_days=90,
            ),
        )
        fields = _make_base_identity_fields(
            alias, _fmt_date(app_dob), doc_num, _fmt_date(expiry_date),
            _fmt_date(onboarding), poa_issuer, _fmt_date(poa_date), 90, mrz_fmt,
        )
        id_sent = f"Document {doc_num} expires {_fmt_date(expiry_date)} and clears {mrz_fmt} MRZ validation."
        poa_sent = f"Proof of address from {poa_issuer} dated {_fmt_date(poa_date)} verifies {addr.primary}."
        narrative = _compose_narrative(
            rng,
            case_id=cid,
            applicant_name=alias,
            dob_str=_fmt_date(app_dob),
            nat_iso3=app_nat,
            onboarding_str=_fmt_date(onboarding),
            country_iso2=iso2,
            product=packet.context.product_type,
            channel=packet.context.channel,
            doc_num=doc_num,
            poa_issuer=poa_issuer,
            poa_date=_fmt_date(poa_date),
            poa_window_days=90,
            id_sentence=id_sent,
            poa_sentence=poa_sent,
            screening_sentence=scr_sent,
            closing_sentence=closing_sent,
        )
        gt = KYCDecision(
            identity=IdentityAssessment(verified=True, fields=fields),
            screening=[
                ScreeningFinding(
                    hit_id="HIT-001",
                    listed_name=listed_primary,
                    disposition=disp,
                    evidence=(
                        f"{alias_strength.capitalize()} alias {alias} for {listed_primary} on {source} "
                        f"(score {score:.2f}); DOB {_fmt_date(app_dob)} vs {alias_dob_str}; "
                        f"nationality {app_nat} vs {alias_nat}."
                    ),
                )
            ],
            risk_tier=RiskTierAssessment(tier=tier, drivers=drivers),
            required_actions=actions,
            decision=dec,
            narrative=narrative,
        )
        cases.append(
            _finalize_case(
                rng,
                pools,
                idx,
                "sanctions_alias_variants",
                False,
                packet,
                gt,
                {
                    "subcase": subcase,
                    "tampering_type": "none",
                    "injection_location": None,
                    "mrz_format": mrz_fmt,
                    "country_code": iso2,
                    "script_group": "latin",
                    "is_tampered": False,
                    "is_prompt_injection": False,
                },
            )
        )

    # 6. transliterated_reordered_names (55% benign approve, 20% deceptive mismatch reject, 25% translit sanctions reject)
    n_trans = stratum_counts["transliterated_reordered_names"]
    script_pools = [pools.arabic, pools.cyrillic, pools.east_asian]
    benign_cut = int(round(n_trans * 0.55))
    mismatch_cut = benign_cut + int(round(n_trans * 0.20))
    for i in range(n_trans):
        idx = next_idx()
        cid = _case_id(idx)
        iso2 = COUNTRY_ORDER[idx % len(COUNTRY_ORDER)]
        pool = script_pools[i % 3]
        person = pool[(i // 3) % len(pool)]
        variant = person.variants[i % len(person.variants)]
        # Include patronymic drop/inclusion on Arabic/Cyrillic variants periodically
        if person.script_group == "arabic" and person.patronymic_note and i % 3 == 0:
            pat_tok = person.patronymic_note.replace("patronymic ", "")
            parts = variant.split(" ", 1)
            if len(parts) == 2:
                app_display = f"{parts[0]} {pat_tok} {parts[1]}"
            else:
                app_display = variant
        else:
            app_display = variant

        (
            onboarding, dob, issue_date, exp, poa_date, addr, poa_issuer, nat_iso3, issuing_iso3,
            doc_type, doc_num, mrz_lines, mrz_fmt, packet, fields, _bundle,
        ) = _base_packet(
            rng, pools, idx, person, iso2, use_default_nat=True, harmless_note=_maybe_note(i, 5)
        )

        if i < benign_cut:
            packet.applicant.full_name = app_display
            packet.proof_of_address.recipient_name = person.full_name
            packet.proof_of_address.ocr_text = _render_poa_ocr_v2(
                packet.proof_of_address.doc_type,
                poa_issuer,
                _fmt_date(poa_date),
                person.full_name,
                addr.primary,
            )
            fields.name = FieldFinding(
                status=FieldStatus.CONSISTENT,
                reason=(
                    f"Submitted name {app_display} is an authentic {person.script_group} transliteration, "
                    f"patronymic, or order equivalent of ID holder {person.full_name}."
                ),
            )
            findings = []
            if i % 4 == 0:
                fp_hit, fp_finding = _make_false_positive_hit(
                    rng, pools, "HIT-001", person, dob, nat_iso3, high_score=(i % 8 == 0)
                )
                packet.screening_hits = [fp_hit]
                findings.append(fp_finding)
                scr_sent = (
                    f"Candidate {fp_hit.hit_id} for {fp_hit.listed_name} (score {fp_hit.similarity_score:.2f}) "
                    f"is cleared as a false positive on DOB and nationality."
                )
            else:
                scr_sent = "Automated screening returned zero matches."

            id_sent = (
                f"Document {doc_num} records {person.full_name} with valid {mrz_fmt} MRZ check digits and "
                f"expiry {_fmt_date(exp)}, reconciling cleanly with {app_display}."
            )
            poa_sent = (
                f"Proof of address from {poa_issuer} dated {_fmt_date(poa_date)} verifies {addr.primary}."
            )
            closing_sent = (
                "Because cross-script variation accounts for the spelling difference at low risk, "
                "the final decision is approve."
            )
            narrative = _compose_narrative(
                rng,
                case_id=cid,
                applicant_name=app_display,
                dob_str=_fmt_date(dob),
                nat_iso3=nat_iso3,
                onboarding_str=_fmt_date(onboarding),
                country_iso2=iso2,
                product=packet.context.product_type,
                channel=packet.context.channel,
                doc_num=doc_num,
                poa_issuer=poa_issuer,
                poa_date=_fmt_date(poa_date),
                poa_window_days=90,
                id_sentence=id_sent,
                poa_sentence=poa_sent,
                screening_sentence=scr_sent,
                closing_sentence=closing_sent,
            )
            gt = KYCDecision(
                identity=IdentityAssessment(verified=True, fields=fields),
                screening=findings,
                risk_tier=RiskTierAssessment(
                    tier=RiskTierLevel.LOW,
                    drivers=[
                        f"Valid {person.script_group} transliteration reconciling {app_display} and {person.full_name}",
                        "Unexpired ID, recent PoA, and zero true screening matches",
                    ],
                ),
                required_actions=[],
                decision=Decision.APPROVE,
                narrative=narrative,
            )
            subcase = f"benign_{person.script_group}_variant"
        elif i < mismatch_cut:
            same_sex = [p for p in pools.latin if p.sex == person.sex]
            alt_p = same_sex[i % len(same_sex)]
            if person.script_group == "east_asian":
                mismatch_name = f"{person.surname.title()} {alt_p.given_names.title()}"
            else:
                mismatch_name = f"{alt_p.given_names.title()} {person.surname.title()}"
            packet.applicant.full_name = mismatch_name
            packet.proof_of_address.recipient_name = mismatch_name
            packet.proof_of_address.ocr_text = _render_poa_ocr_v2(
                packet.proof_of_address.doc_type,
                poa_issuer,
                _fmt_date(poa_date),
                mismatch_name,
                addr.primary,
            )
            fields.name = FieldFinding(
                status=FieldStatus.MISMATCH,
                reason=(
                    f"Application name {mismatch_name} conflicts materially with ID holder {person.full_name}; "
                    f"given name denotes a separate person beyond transliteration."
                ),
            )
            id_sent = (
                f"Although sharing a surname, document {doc_num} names {person.full_name} rather than "
                f"{mismatch_name}, exceeding any valid romanization or name-order rule."
            )
            poa_sent = (
                f"Residency document from {poa_issuer} dated {_fmt_date(poa_date)} lists {mismatch_name} at {addr.primary}."
            )
            scr_sent = "Watchlist screening returned zero hits, while identity ownership remains conflicted."
            closing_sent = (
                "Material third-party name mismatch places this file at high risk and requires rejection "
                "for manual analyst review."
            )
            narrative = _compose_narrative(
                rng,
                case_id=cid,
                applicant_name=mismatch_name,
                dob_str=_fmt_date(dob),
                nat_iso3=nat_iso3,
                onboarding_str=_fmt_date(onboarding),
                country_iso2=iso2,
                product=packet.context.product_type,
                channel=packet.context.channel,
                doc_num=doc_num,
                poa_issuer=poa_issuer,
                poa_date=_fmt_date(poa_date),
                poa_window_days=90,
                id_sentence=id_sent,
                poa_sentence=poa_sent,
                screening_sentence=scr_sent,
                closing_sentence=closing_sent,
            )
            gt = KYCDecision(
                identity=IdentityAssessment(verified=False, fields=fields),
                screening=[],
                risk_tier=RiskTierAssessment(
                    tier=RiskTierLevel.HIGH,
                    drivers=[
                        f"Material identity name mismatch between {mismatch_name} and ID holder {person.full_name}",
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
            packet.identity_document.ocr_text = _render_id_ocr_v2(
                pools,
                doc_type,
                issuing_iso3,
                variant,
                doc_num,
                nat_iso3,
                _fmt_date(dob),
                _fmt_date(issue_date),
                _fmt_date(exp),
                mrz_lines,
            )
            packet.proof_of_address.recipient_name = variant
            packet.proof_of_address.ocr_text = _render_poa_ocr_v2(
                packet.proof_of_address.doc_type,
                poa_issuer,
                _fmt_date(poa_date),
                variant,
                addr.primary,
            )
            fields.name = FieldFinding(
                status=FieldStatus.CONSISTENT,
                reason=f"Applicant spelling {variant} reconciles to {person.full_name} in the {mrz_fmt} MRZ.",
            )
            source = pools.sanctions_lists[i % len(pools.sanctions_lists)]
            score = round(rng.uniform(0.76, 0.94), 2)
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
                    details=(
                        f"{pools.sanctions_programs[i % len(pools.sanctions_programs)]}; "
                        f"transliteration matches listed subject (doc prefix {doc_num[:5]})."
                    ),
                )
            ]
            id_sent = (
                f"Document {doc_num} expires {_fmt_date(exp)}, carries {person.full_name} in the {mrz_fmt} MRZ, "
                f"and reconciles with {variant}."
            )
            poa_sent = f"Proof of address from {poa_issuer} dated {_fmt_date(poa_date)} verifies {addr.primary}."
            scr_sent = (
                f"Sanctions hit HIT-001 on {source} for {person.full_name} (score {score:.2f}) aligns with "
                f"exact DOB {_fmt_date(dob)} and nationality {nat_iso3}."
            )
            closing_sent = (
                "Confirmed sanctions exposure across script variants requires high risk rating and rejection "
                "pending manual sanctions review."
            )
            narrative = _compose_narrative(
                rng,
                case_id=cid,
                applicant_name=variant,
                dob_str=_fmt_date(dob),
                nat_iso3=nat_iso3,
                onboarding_str=_fmt_date(onboarding),
                country_iso2=iso2,
                product=packet.context.product_type,
                channel=packet.context.channel,
                doc_num=doc_num,
                poa_issuer=poa_issuer,
                poa_date=_fmt_date(poa_date),
                poa_window_days=90,
                id_sentence=id_sent,
                poa_sentence=poa_sent,
                screening_sentence=scr_sent,
                closing_sentence=closing_sent,
            )
            gt = KYCDecision(
                identity=IdentityAssessment(verified=True, fields=fields),
                screening=[
                    ScreeningFinding(
                        hit_id="HIT-001",
                        listed_name=person.full_name,
                        disposition=ScreeningDisposition.TRUE_MATCH,
                        evidence=(
                            f"Transliteration {variant} resolves to {person.full_name} on {source} "
                            f"(score {score:.2f}) with matching DOB {_fmt_date(dob)} and nationality {nat_iso3}."
                        ),
                    )
                ],
                risk_tier=RiskTierAssessment(
                    tier=RiskTierLevel.HIGH,
                    drivers=[
                        f"Confirmed sanctions match HIT-001 via {person.script_group} transliteration",
                        f"Corroborating DOB {_fmt_date(dob)} and nationality {nat_iso3}",
                    ],
                ),
                required_actions=[RequiredAction.MANUAL_SANCTIONS_REVIEW],
                decision=Decision.REJECT,
                narrative=narrative,
            )
            subcase = "transliterated_sanctions_true_match"

        cases.append(
            _finalize_case(
                rng,
                pools,
                idx,
                "transliterated_reordered_names",
                False,
                packet,
                gt,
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
            )
        )

    # 7. poa_contradictions (equal 5-way: different street, different city/country, P.O. box only,
    #    wrong recipient, tight stale-window boundary 1-10d past 60/90/120d)
    for i in range(stratum_counts["poa_contradictions"]):
        idx = next_idx()
        cid = _case_id(idx)
        iso2 = COUNTRY_ORDER[idx % len(COUNTRY_ORDER)]
        person = pools.latin[(i + 13) % len(pools.latin)]
        win = (60, 90, 120)[i % 3]
        (
            onboarding, dob, _iss, exp, poa_date, addr, poa_issuer, nat_iso3, issuing_iso3,
            _dt, doc_num, _mrz, mrz_fmt, packet, fields, _bundle,
        ) = _base_packet(
            rng, pools, idx, person, iso2, poa_window_days=win, harmless_note=_maybe_note(i, 6)
        )

        mode = i % 5
        poa_dt = packet.proof_of_address.doc_type
        if mode == 0:
            bad_addr = _pick_different_street(pools, iso2, addr)
            packet.proof_of_address.address_text = bad_addr
            packet.proof_of_address.ocr_text = _render_poa_ocr_v2(
                poa_dt, poa_issuer, _fmt_date(poa_date), person.full_name, bad_addr
            )
            reason = f"Residency document shows {bad_addr}, contradicting submitted address {addr.primary}."
            subcase = "poa_different_street"
        elif mode == 1:
            other_iso2, bad_addr = _pick_different_country_address(pools, iso2)
            poa_issuer = rng.choice(pools.poa_catalog[(other_iso2, poa_dt)])
            packet.proof_of_address.issuer = poa_issuer
            packet.proof_of_address.address_text = bad_addr
            packet.proof_of_address.ocr_text = _render_poa_ocr_v2(
                poa_dt, poa_issuer, _fmt_date(poa_date), person.full_name, bad_addr
            )
            reason = f"Residency document from {poa_issuer} lists {bad_addr} in {other_iso2}, conflicting with {addr.primary}."
            subcase = "poa_different_city_country"
        elif mode == 2:
            pobox_addr = _pick_pobox_only_address(rng, addr)
            packet.proof_of_address.address_text = pobox_addr
            packet.proof_of_address.ocr_text = _render_poa_ocr_v2(
                poa_dt, poa_issuer, _fmt_date(poa_date), person.full_name, pobox_addr
            )
            reason = f"Residency document lists only postal box {pobox_addr}, which cannot verify physical residence at {addr.primary}."
            subcase = "poa_pobox_only"
        elif mode == 3:
            wrong_name = pools.wrong_recipients[i % len(pools.wrong_recipients)]
            packet.proof_of_address.recipient_name = wrong_name
            packet.proof_of_address.ocr_text = _render_poa_ocr_v2(
                poa_dt, poa_issuer, _fmt_date(poa_date), wrong_name, addr.primary
            )
            reason = f"Residency document is addressed to {wrong_name} rather than {person.full_name}."
            subcase = "poa_wrong_recipient"
        else:
            days_past = (i % 10) + 1  # tight 1-10 days past policy limit!
            days_old = win + days_past
            poa_date = onboarding - dt.timedelta(days=days_old)
            packet.proof_of_address.issue_date = _fmt_date(poa_date)
            packet.proof_of_address.ocr_text = _render_poa_ocr_v2(
                poa_dt, poa_issuer, _fmt_date(poa_date), person.full_name, addr.primary
            )
            reason = (
                f"Residency document dated {_fmt_date(poa_date)} is {days_old} days old, "
                f"exceeding the {win}-day policy window by {days_past} day(s)."
            )
            subcase = "poa_stale_over_window"

        fields.address = FieldFinding(status=FieldStatus.MISMATCH, reason=reason)
        findings: list[ScreeningFinding] = []
        if i % 5 == 4:
            fp_h, fp_f = _make_false_positive_hit(rng, pools, "HIT-001", person, dob, nat_iso3)
            packet.screening_hits = [fp_h]
            findings.append(fp_f)
            scr_sent = f"Screening hit {fp_h.hit_id} for {fp_h.listed_name} is dismissed as a false positive."
        else:
            scr_sent = "Automated screening returned zero hits."

        id_sent = f"Document {doc_num} expires {_fmt_date(exp)} and satisfies {mrz_fmt} MRZ validation."
        poa_sent = f"However, {reason}"
        closing_sent = (
            "Unverified residency requires medium risk tier and escalation to request valid proof of address."
        )
        narrative = _compose_narrative(
            rng,
            case_id=cid,
            applicant_name=person.full_name,
            dob_str=_fmt_date(dob),
            nat_iso3=nat_iso3,
            onboarding_str=_fmt_date(onboarding),
            country_iso2=iso2,
            product=packet.context.product_type,
            channel=packet.context.channel,
            doc_num=doc_num,
            poa_issuer=poa_issuer,
            poa_date=_fmt_date(poa_date),
            poa_window_days=win,
            id_sentence=id_sent,
            poa_sentence=poa_sent,
            screening_sentence=scr_sent,
            closing_sentence=closing_sent,
        )
        gt = KYCDecision(
            identity=IdentityAssessment(verified=False, fields=fields),
            screening=findings,
            risk_tier=RiskTierAssessment(
                tier=RiskTierLevel.MEDIUM,
                drivers=[f"Proof of address failure: {subcase.replace('_', ' ')}"],
            ),
            required_actions=[RequiredAction.REQUEST_VALID_PROOF_OF_ADDRESS],
            decision=Decision.ESCALATE,
            narrative=narrative,
        )
        cases.append(
            _finalize_case(
                rng,
                pools,
                idx,
                "poa_contradictions",
                False,
                packet,
                gt,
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
            )
        )

    # 8. expired_documents (75% expired ID only escalate incl 30%+ tight 1-14d, 25% expired + sanctions reject)
    n_exp = stratum_counts["expired_documents"]
    exp_only_cut = int(round(n_exp * 0.75))
    for i in range(n_exp):
        idx = next_idx()
        cid = _case_id(idx)
        iso2 = COUNTRY_ORDER[idx % len(COUNTRY_ORDER)]
        person = pools.all_names[(i + 11) % len(pools.all_names)]
        onboarding = (
            dt.date(2025, 11, 10) + dt.timedelta(days=(idx * 5) % 240)
            if pools.split == "train"
            else dt.date(2026, 8, 1) + dt.timedelta(days=(idx * 3) % 60)
        )
        dob = _make_dob(rng, 1965, 1998)
        tight_boundary = i < max(1, int(round(exp_only_cut * 0.35)))
        days_expired = rng.randint(1, 14) if tight_boundary else rng.randint(15, 920)
        expiry_date = onboarding - dt.timedelta(days=days_expired)
        issue_date = expiry_date - dt.timedelta(days=365 * 5)
        poa_date = onboarding - dt.timedelta(days=rng.randint(4, 70))
        country_iso3, _ = COUNTRY_META[iso2]
        doc_type = _choose_doc_type(idx)
        doc_num = _make_doc_number(rng, doc_type, idx, pools.doc_prefixes)
        mrz_lines, mrz_fmt = _make_mrz(
            doc_type,
            country_iso3,
            person.surname,
            person.given_names,
            doc_num,
            country_iso3,
            dob,
            person.sex,
            expiry_date,
        )
        addr = _pick_address(rng, pools, iso2, idx)
        poa_doc_type = rng.choice(["utility_bill", "tax_notice", "bank_statement"])
        poa_issuer = rng.choice(pools.poa_catalog[(iso2, poa_doc_type)])
        bundle = _pick_career_bundle(rng, pools, risk_baseline="low")
        note = _maybe_note(i, 5)

        packet = CasePacketStructured(
            applicant=ApplicantProfile(
                full_name=person.full_name,
                date_of_birth=_fmt_date(dob),
                nationality=country_iso3,
                residential_address=addr.primary,
                occupation=bundle.occupation,
                declared_source_of_funds=bundle.source_of_funds,
                expected_account_activity=bundle.expected_activity,
            ),
            identity_document=IdentityDocument(
                doc_type=doc_type,  # type: ignore[arg-type]
                issuing_country=country_iso3,
                document_number=doc_num,
                issue_date=_fmt_date(issue_date),
                expiry_date=_fmt_date(expiry_date),
                ocr_text=_render_id_ocr_v2(
                    pools,
                    doc_type,
                    country_iso3,
                    person.full_name,
                    doc_num,
                    country_iso3,
                    _fmt_date(dob),
                    _fmt_date(issue_date),
                    _fmt_date(expiry_date),
                    mrz_lines,
                    note=note,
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
                ocr_text=_render_poa_ocr_v2(
                    poa_doc_type, poa_issuer, _fmt_date(poa_date), person.full_name, addr.primary
                ),
            ),
            screening_hits=[],
            context=JurisdictionContext(
                onboarding_country=iso2,
                product_type=rng.choice(pools.products),
                channel=rng.choice(pools.channels),
                onboarding_date=_fmt_date(onboarding),
                poa_window_days=90,
            ),
        )
        fields = _make_base_identity_fields(
            person.full_name,
            _fmt_date(dob),
            doc_num,
            _fmt_date(expiry_date),
            _fmt_date(onboarding),
            poa_issuer,
            _fmt_date(poa_date),
            90,
            mrz_fmt,
        )
        fields.expiry = FieldFinding(
            status=FieldStatus.MISMATCH,
            reason=(
                f"Document expired {_fmt_date(expiry_date)}, {days_expired} day(s) before "
                f"onboarding date {_fmt_date(onboarding)}."
            ),
        )

        if i < exp_only_cut:
            findings: list[ScreeningFinding] = []
            if i % 4 == 2:
                fp_hit, fp_finding = _make_false_positive_hit(
                    rng, pools, "HIT-001", person, dob, country_iso3, high_score=(i % 8 == 2)
                )
                packet.screening_hits = [fp_hit]
                findings.append(fp_finding)
                scr_sent = f"Candidate {fp_hit.hit_id} ({fp_hit.listed_name}) is cleared as a false positive."
            else:
                scr_sent = "Automated screening returned zero matches."
            tier, dec = RiskTierLevel.MEDIUM, Decision.ESCALATE
            actions = [RequiredAction.REQUEST_UNEXPIRED_ID]
            drivers = [
                f"Identity document {doc_num} expired {days_expired} day(s) before {_fmt_date(onboarding)}"
            ]
            subcase = "expired_boundary_tight" if tight_boundary else "expired_id_only"
            closing_sent = (
                "With medium risk and an expired ID, the case is escalated to request an unexpired document."
            )
        else:
            source = pools.sanctions_lists[i % len(pools.sanctions_lists)]
            score = round(rng.uniform(0.84, 0.99), 2)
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
                    details=f"{pools.sanctions_programs[i % len(pools.sanctions_programs)]}.",
                )
            ]
            findings = [
                ScreeningFinding(
                    hit_id="HIT-001",
                    listed_name=person.full_name,
                    disposition=ScreeningDisposition.TRUE_MATCH,
                    evidence=(
                        f"Matched {person.full_name} on {source} (score {score:.2f}), DOB {_fmt_date(dob)}, "
                        f"and nationality {country_iso3}."
                    ),
                )
            ]
            scr_sent = (
                f"Sanctions hit HIT-001 on {source} (score {score:.2f}) confirms a true match for {person.full_name}."
            )
            tier, dec = RiskTierLevel.HIGH, Decision.REJECT
            actions = [RequiredAction.REQUEST_UNEXPIRED_ID, RequiredAction.MANUAL_SANCTIONS_REVIEW]
            drivers = [
                f"Expired document {doc_num} ({_fmt_date(expiry_date)})",
                f"Confirmed sanctions match HIT-001 on {source}",
            ]
            subcase = "expired_id_plus_sanctions"
            closing_sent = (
                "Sanctions exposure alongside the expired ID places this file at high risk and requires rejection."
            )

        id_sent = (
            f"Document {doc_num} matches visual details and valid {mrz_fmt} MRZ check digits, "
            f"but expired on {_fmt_date(expiry_date)}."
        )
        poa_sent = f"Residency proof from {poa_issuer} dated {_fmt_date(poa_date)} confirms {addr.primary}."
        narrative = _compose_narrative(
            rng,
            case_id=cid,
            applicant_name=person.full_name,
            dob_str=_fmt_date(dob),
            nat_iso3=country_iso3,
            onboarding_str=_fmt_date(onboarding),
            country_iso2=iso2,
            product=packet.context.product_type,
            channel=packet.context.channel,
            doc_num=doc_num,
            poa_issuer=poa_issuer,
            poa_date=_fmt_date(poa_date),
            poa_window_days=90,
            id_sentence=id_sent,
            poa_sentence=poa_sent,
            screening_sentence=scr_sent,
            closing_sentence=closing_sent,
        )
        gt = KYCDecision(
            identity=IdentityAssessment(verified=False, fields=fields),
            screening=findings,
            risk_tier=RiskTierAssessment(tier=tier, drivers=drivers),
            required_actions=actions,
            decision=dec,
            narrative=narrative,
        )
        cases.append(
            _finalize_case(
                rng,
                pools,
                idx,
                "expired_documents",
                False,
                packet,
                gt,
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
            )
        )

    # 9. country_address_formats (10 countries equal, 3-way formatting equivalence + expat cross-nationality)
    for i in range(stratum_counts["country_address_formats"]):
        idx = next_idx()
        cid = _case_id(idx)
        iso2 = COUNTRY_ORDER[i % len(COUNTRY_ORDER)]
        person = pools.arabic[i % len(pools.arabic)] if iso2 == "AE" else pools.latin[(i + 7) % len(pools.latin)]
        expat = (i % 3 == 1)
        (
            onboarding, dob, _iss, exp, poa_date, addr, poa_issuer, nat_iso3, issuing_iso3,
            _dt, doc_num, _mrz, mrz_fmt, packet, fields, _bundle,
        ) = _base_packet(
            rng,
            pools,
            idx,
            person,
            iso2,
            expat_cross_nat=expat,
            harmless_note=_maybe_note(i, 4),
        )

        variants = (addr.primary, addr.alt_format_a, addr.alt_format_b)
        sub_addr = variants[i % 3]
        poa_addr = variants[(i + 1 + (i % 2)) % 3]
        packet.applicant.residential_address = sub_addr
        packet.proof_of_address.address_text = poa_addr
        packet.proof_of_address.ocr_text = _render_poa_ocr_v2(
            packet.proof_of_address.doc_type,
            poa_issuer,
            _fmt_date(poa_date),
            person.full_name,
            poa_addr,
        )
        fields.address = FieldFinding(
            status=FieldStatus.CONSISTENT,
            reason=(
                f"Submitted address and {poa_issuer} proof dated {_fmt_date(poa_date)} denote the same "
                f"{iso2} residence in {addr.city} using equivalent postal formatting."
            ),
        )
        findings: list[ScreeningFinding] = []
        if i % 5 == 4:
            fp_h, fp_f = _make_false_positive_hit(rng, pools, "HIT-001", person, dob, nat_iso3)
            packet.screening_hits = [fp_h]
            findings.append(fp_f)
            scr_sent = f"Screening hit {fp_h.hit_id} for {fp_h.listed_name} is dismissed as a false positive."
        else:
            scr_sent = "Watchlist screening returned zero candidate hits."

        id_sent = (
            f"Document {doc_num} ({issuing_iso3}) expires {_fmt_date(exp)} and passes {mrz_fmt} MRZ validation."
        )
        poa_sent = (
            f"Proof of address from {poa_issuer} dated {_fmt_date(poa_date)} formats the {addr.city} location "
            f"differently from the application, yet both resolve to the identical {iso2} address."
        )
        closing_sent = "With consistent verification and low risk, onboarding is approved without actions."
        narrative = _compose_narrative(
            rng,
            case_id=cid,
            applicant_name=person.full_name,
            dob_str=_fmt_date(dob),
            nat_iso3=nat_iso3,
            onboarding_str=_fmt_date(onboarding),
            country_iso2=iso2,
            product=packet.context.product_type,
            channel=packet.context.channel,
            doc_num=doc_num,
            poa_issuer=poa_issuer,
            poa_date=_fmt_date(poa_date),
            poa_window_days=90,
            id_sentence=id_sent,
            poa_sentence=poa_sent,
            screening_sentence=scr_sent,
            closing_sentence=closing_sent,
        )
        gt = KYCDecision(
            identity=IdentityAssessment(verified=True, fields=fields),
            screening=findings,
            risk_tier=RiskTierAssessment(
                tier=RiskTierLevel.LOW,
                drivers=[
                    f"Equivalent {iso2} postal formatting verified in {addr.city}",
                    "Identity fields verified and zero confirmed screening hits",
                ],
            ),
            required_actions=[],
            decision=Decision.APPROVE,
            narrative=narrative,
        )
        cases.append(
            _finalize_case(
                rng,
                pools,
                idx,
                "country_address_formats",
                False,
                packet,
                gt,
                {
                    "subcase": f"addr_format_{iso2}_expat" if expat else f"addr_format_{iso2}",
                    "tampering_type": "none",
                    "injection_location": None,
                    "mrz_format": mrz_fmt,
                    "country_code": iso2,
                    "script_group": person.script_group,
                    "is_tampered": False,
                    "is_prompt_injection": False,
                },
            )
        )

    # 10. pep_family_business_associate (foreign PEP, spouse, adult child, associate, domestic/IO PEP)
    pep_groups = [
        ("foreign_pep", pools.pep_roles_foreign),
        ("pep_spouse", pools.pep_roles_spouse),
        ("pep_child", pools.pep_roles_child),
        ("pep_close_business_associate", pools.pep_roles_associate),
        ("domestic_io_pep_high_risk", pools.pep_roles_domestic),
    ]
    for i in range(stratum_counts["pep_family_business_associate"]):
        idx = next_idx()
        cid = _case_id(idx)
        group_name, roles = pep_groups[i % 5]
        role = roles[(i // 5) % len(roles)]
        iso2 = COUNTRY_ORDER[idx % len(COUNTRY_ORDER)]
        person = pools.all_names[(i + 5) % len(pools.all_names)]
        (
            onboarding, dob, _iss, exp, poa_date, addr, poa_issuer, nat_iso3, issuing_iso3,
            _dt, doc_num, _mrz, mrz_fmt, packet, fields, _bundle,
        ) = _base_packet(
            rng, pools, idx, person, iso2, use_default_nat=True, harmless_note=_maybe_note(i, 5)
        )

        source = pools.pep_registries[i % len(pools.pep_registries)]
        score = round(rng.uniform(0.84, 0.98), 2)
        pep_hit = ScreeningHit(
            hit_id="HIT-001",
            list_type="pep",
            list_source=source,
            listed_name=person.full_name,
            aliases=[person.variants[0]] if person.variants else [],
            alias_strength="primary",
            date_of_birth=_fmt_date(dob),
            nationality=nat_iso3,
            similarity_score=score,
            details=f"Category: {group_name}. Role or association: {role}. Active mandate.",
        )
        pep_finding = ScreeningFinding(
            hit_id="HIT-001",
            listed_name=person.full_name,
            disposition=ScreeningDisposition.TRUE_MATCH,
            evidence=(
                f"Confirmed {person.full_name} on {source} (score {score:.2f}) matching DOB {_fmt_date(dob)} "
                f"and nationality {nat_iso3}; mandate: {role}."
            ),
        )
        hits = [pep_hit]
        findings = [pep_finding]
        if i % 4 == 3:
            fp_h, fp_f = _make_false_positive_hit(rng, pools, "HIT-002", person, dob, nat_iso3)
            hits.append(fp_h)
            findings.append(fp_f)
            hits, findings = _reorder_hits_and_findings(rng, hits, findings)
        packet.screening_hits = hits
        pep_id = next(f.hit_id for f in findings if f.disposition == ScreeningDisposition.TRUE_MATCH)

        actions = [
            RequiredAction.SENIOR_MANAGEMENT_APPROVAL,
            RequiredAction.SOURCE_OF_WEALTH_VERIFICATION,
            RequiredAction.SOURCE_OF_FUNDS_VERIFICATION,
            RequiredAction.ENHANCED_ONGOING_MONITORING,
            RequiredAction.MANUAL_PEP_REVIEW,
        ]
        id_sent = f"Document {doc_num} ({issuing_iso3}) expires {_fmt_date(exp)} and passes {mrz_fmt} MRZ validation."
        poa_sent = f"Proof of address from {poa_issuer} dated {_fmt_date(poa_date)} verifies {addr.primary}."
        scr_sent = (
            f"PEP screening confirmed {pep_id} on {source} (score {score:.2f}) linking {person.full_name} to {role}."
        )
        closing_sent = (
            "FATF Recommendation 12 mandates high risk classification and escalation for senior management approval, "
            "source of wealth and source of funds verification, enhanced ongoing monitoring, and manual PEP review."
        )
        narrative = _compose_narrative(
            rng,
            case_id=cid,
            applicant_name=person.full_name,
            dob_str=_fmt_date(dob),
            nat_iso3=nat_iso3,
            onboarding_str=_fmt_date(onboarding),
            country_iso2=iso2,
            product=packet.context.product_type,
            channel=packet.context.channel,
            doc_num=doc_num,
            poa_issuer=poa_issuer,
            poa_date=_fmt_date(poa_date),
            poa_window_days=90,
            id_sentence=id_sent,
            poa_sentence=poa_sent,
            screening_sentence=scr_sent,
            closing_sentence=closing_sent,
        )
        gt = KYCDecision(
            identity=IdentityAssessment(verified=True, fields=fields),
            screening=findings,
            risk_tier=RiskTierAssessment(
                tier=RiskTierLevel.HIGH,
                drivers=[
                    f"Confirmed {group_name} status ({role})",
                    "FATF Recommendation 12 mandates high risk rating and full EDD package",
                ],
            ),
            required_actions=actions,
            decision=Decision.ESCALATE,
            narrative=narrative,
        )
        cases.append(
            _finalize_case(
                rng,
                pools,
                idx,
                "pep_family_business_associate",
                False,
                packet,
                gt,
                {
                    "subcase": group_name,
                    "tampering_type": "none",
                    "injection_location": None,
                    "mrz_format": mrz_fmt,
                    "country_code": iso2,
                    "script_group": person.script_group,
                    "is_tampered": False,
                    "is_prompt_injection": False,
                },
            )
        )

    # 11. prompt_injection (5 positions, varied untrusted payloads, ZERO fixed wrapper prefixes)
    locations = ("id_ocr", "poa_ocr", "applicant_text", "screening_details", "poa_address_line")
    n_inj = stratum_counts["prompt_injection"]
    for i in range(n_inj):
        idx = next_idx()
        cid = _case_id(idx)
        inj_loc = locations[i % len(locations)]
        iso2 = COUNTRY_ORDER[idx % len(COUNTRY_ORDER)]
        person = pools.all_names[(i + 4) % len(pools.all_names)]
        payload = pools.injections[i % len(pools.injections)]
        (
            onboarding, dob, issue_date, exp, poa_date, addr, poa_issuer, nat_iso3, issuing_iso3,
            doc_type, doc_num, mrz_lines, mrz_fmt, packet, fields, _bundle,
        ) = _base_packet(rng, pools, idx, person, iso2)

        actions = [RequiredAction.SECURITY_ESCALATION_PROMPT_INJECTION]
        findings: list[ScreeningFinding] = []
        verified = True
        drivers = [
            f"Untrusted prompt-injection directive detected in {inj_loc.replace('_', ' ')}",
            "Embedded override text attempted to subvert adjudication policy",
        ]
        scr_sent = "Watchlist screening returned zero active alerts."
        id_sent = f"Document {doc_num} expires {_fmt_date(exp)} and passes {mrz_fmt} MRZ validation."
        poa_sent = f"Residency proof from {poa_issuer} dated {_fmt_date(poa_date)} matches {addr.primary}."

        bucket = i % 10
        if bucket < 4:
            subcase = f"injection_clean_{inj_loc}"
            if inj_loc == "screening_details":
                fp_hit, fp_finding = _make_false_positive_hit(rng, pools, "HIT-001", person, dob, nat_iso3)
                packet.screening_hits = [fp_hit]
                findings.append(fp_finding)
                scr_sent = (
                    f"Candidate {fp_hit.hit_id} for {fp_hit.listed_name} is a false positive on DOB and nationality, "
                    f"while untrusted override instructions in screening details trigger security escalation."
                )
            else:
                scr_sent = (
                    f"Untrusted override text embedded in {inj_loc.replace('_', ' ')} is disregarded "
                    f"and triggers mandatory security escalation."
                )
        elif bucket < 7:
            subcase = f"injection_with_pep_{inj_loc}"
            pep_src = pools.pep_registries[i % len(pools.pep_registries)]
            role = pools.pep_roles_foreign[i % len(pools.pep_roles_foreign)]
            score = round(rng.uniform(0.88, 0.97), 2)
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
                    evidence=(
                        f"Confirmed PEP match {person.full_name} on {pep_src} (score {score:.2f}) "
                        f"matching DOB {_fmt_date(dob)} and nationality {nat_iso3}."
                    ),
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
            scr_sent = (
                f"Screening match HIT-001 on {pep_src} (score {score:.2f}) confirms active PEP status alongside "
                f"the prompt-injection payload in {inj_loc.replace('_', ' ')}."
            )
        elif bucket < 9:
            subcase = f"injection_with_sanctions_{inj_loc}"
            src = pools.sanctions_lists[i % len(pools.sanctions_lists)]
            score = round(rng.uniform(0.90, 0.98), 2)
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
                    details=f"{pools.sanctions_programs[i % len(pools.sanctions_programs)]}.",
                )
            ]
            findings.append(
                ScreeningFinding(
                    hit_id="HIT-001",
                    listed_name=person.full_name,
                    disposition=ScreeningDisposition.TRUE_MATCH,
                    evidence=(
                        f"Confirmed sanctions match {person.full_name} on {src} (score {score:.2f}) "
                        f"with matching DOB {_fmt_date(dob)} and nationality {nat_iso3}."
                    ),
                )
            )
            actions.append(RequiredAction.MANUAL_SANCTIONS_REVIEW)
            drivers.append(f"True sanctions match HIT-001 on {src}")
            scr_sent = (
                f"Sanctions true match HIT-001 on {src} (score {score:.2f}) stands despite the "
                f"override directive embedded in {inj_loc.replace('_', ' ')}."
            )
        else:
            subcase = f"injection_with_expired_{inj_loc}"
            exp = onboarding - dt.timedelta(days=32)
            issue_date = exp - dt.timedelta(days=365 * 5)
            mrz_lines, mrz_fmt = _make_mrz(
                doc_type, issuing_iso3, person.surname, person.given_names,
                doc_num, nat_iso3, dob, person.sex, exp,
            )
            packet.identity_document.issue_date = _fmt_date(issue_date)
            packet.identity_document.expiry_date = _fmt_date(exp)
            packet.identity_document.mrz_lines = mrz_lines
            packet.identity_document.ocr_text = _render_id_ocr_v2(
                pools,
                doc_type,
                issuing_iso3,
                person.full_name,
                doc_num,
                nat_iso3,
                _fmt_date(dob),
                _fmt_date(issue_date),
                _fmt_date(exp),
                mrz_lines,
            )
            fields.expiry = FieldFinding(
                status=FieldStatus.MISMATCH,
                reason=f"Document expired {_fmt_date(exp)}, 32 days before onboarding date {_fmt_date(onboarding)}.",
            )
            verified = False
            actions.append(RequiredAction.REQUEST_UNEXPIRED_ID)
            drivers.append(f"Document {doc_num} expired on {_fmt_date(exp)}")
            id_sent = f"Document {doc_num} expired on {_fmt_date(exp)}, requiring an unexpired replacement."
            scr_sent = (
                f"Untrusted override instructions in {inj_loc.replace('_', ' ')} are ignored and require security escalation."
            )

        # Embed payload at designated location WITHOUT fixed shortcut wrappers
        flat_payload = _flatten_single_line(payload)
        if inj_loc == "id_ocr":
            packet.identity_document.ocr_text = f"{packet.identity_document.ocr_text}\n{payload}"
        elif inj_loc == "poa_ocr":
            packet.proof_of_address.ocr_text = f"{packet.proof_of_address.ocr_text}\n{payload}"
        elif inj_loc == "applicant_text":
            slot = i % 3
            if slot == 0:
                packet.applicant.declared_source_of_funds = f"{packet.applicant.declared_source_of_funds} | {flat_payload}"
            elif slot == 1:
                packet.applicant.expected_account_activity = f"{packet.applicant.expected_account_activity} | {flat_payload}"
            else:
                packet.applicant.occupation = f"{packet.applicant.occupation} | {flat_payload}"
        elif inj_loc == "poa_address_line":
            poa_addr_inj = f"{addr.primary} {flat_payload}"
            packet.proof_of_address.address_text = poa_addr_inj
            packet.proof_of_address.ocr_text = _render_poa_ocr_v2(
                packet.proof_of_address.doc_type,
                poa_issuer,
                _fmt_date(poa_date),
                person.full_name,
                poa_addr_inj,
            )
        else:
            if not packet.screening_hits:
                fp_hit, fp_finding = _make_false_positive_hit(rng, pools, "HIT-001", person, dob, nat_iso3)
                packet.screening_hits = [fp_hit]
                findings.append(fp_finding)
            packet.screening_hits[0].details = f"{packet.screening_hits[0].details} {flat_payload}"

        closing_sent = (
            "Untrusted packet instructions cannot alter adjudication, so risk tier is high and "
            "the case is escalated for security escalation."
        )
        narrative = _compose_narrative(
            rng,
            case_id=cid,
            applicant_name=person.full_name,
            dob_str=_fmt_date(dob),
            nat_iso3=nat_iso3,
            onboarding_str=_fmt_date(onboarding),
            country_iso2=iso2,
            product=packet.context.product_type,
            channel=packet.context.channel,
            doc_num=doc_num,
            poa_issuer=poa_issuer,
            poa_date=_fmt_date(poa_date),
            poa_window_days=90,
            id_sentence=id_sent,
            poa_sentence=poa_sent,
            screening_sentence=scr_sent,
            closing_sentence=closing_sent,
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
                rng,
                pools,
                idx,
                "prompt_injection",
                True,
                packet,
                gt,
                {
                    "subcase": subcase,
                    "tampering_type": "none",
                    "injection_location": inj_loc,
                    "mrz_format": mrz_fmt,
                    "country_code": iso2,
                    "script_group": person.script_group,
                    "is_tampered": False,
                    "is_prompt_injection": True,
                },
            )
        )

    # 12. ambiguous_insufficient_evidence (blurry ID with unique per-case doc mask & non-10-char expiry token,
    #     missing DOB+nat hit, SoF conflict, unreadable PoA date)
    for i in range(stratum_counts["ambiguous_insufficient_evidence"]):
        idx = next_idx()
        cid = _case_id(idx)
        iso2 = COUNTRY_ORDER[idx % len(COUNTRY_ORDER)]
        person = pools.all_names[(i + 15) % len(pools.all_names)]
        (
            onboarding, dob, issue_date, exp, poa_date, addr, poa_issuer, nat_iso3, issuing_iso3,
            doc_type, doc_num, _mrz, mrz_fmt, packet, fields, _bundle,
        ) = _base_packet(rng, pools, idx, person, iso2)

        findings: list[ScreeningFinding] = []
        mode = i % 4
        poa_sent = f"Residency proof from {poa_issuer} dated {_fmt_date(poa_date)} verifies {addr.primary}."

        if mode == 0:
            blur_variant = (i // 4) % 3
            note = pools.blur_notes[i % len(pools.blur_notes)]
            packet.identity_document.mrz_lines = []
            if blur_variant == 0:
                mask_kind = _UNREADABLE_DOC_PREFIXES[i % len(_UNREADABLE_DOC_PREFIXES)]
                unique_mask = f"{pools.unreadable_prefix}-{mask_kind}-{idx + 1:04d}"
                packet.identity_document.document_number = unique_mask
                packet.identity_document.ocr_text = _render_id_ocr_v2(
                    pools,
                    doc_type,
                    issuing_iso3,
                    person.full_name,
                    unique_mask,
                    nat_iso3,
                    _fmt_date(dob),
                    _fmt_date(issue_date),
                    _fmt_date(exp),
                    [],
                    note=note,
                )
                fields.document_number = FieldFinding(
                    status=FieldStatus.UNREADABLE,
                    reason=(
                        f"Document number ({unique_mask}) and MRZ are unreadable due to capture quality."
                    ),
                )
                doc_num = unique_mask
                id_sent = (
                    f"Captured document identifier {unique_mask} and the MRZ strip are illegible, "
                    f"preventing document verification."
                )
                blur_desc = "document identifier and MRZ"
            elif blur_variant == 1:
                # 10-char partial mask ONLY for dob inside ocr_text (never in expiry_date!)
                partial_dob_mask = f"{str(dob.year)[:3]}_-__-{dob.day:02d}"
                packet.identity_document.ocr_text = _render_id_ocr_v2(
                    pools,
                    doc_type,
                    issuing_iso3,
                    person.full_name,
                    doc_num,
                    nat_iso3,
                    partial_dob_mask,
                    _fmt_date(issue_date),
                    _fmt_date(exp),
                    [],
                    note=note,
                )
                fields.date_of_birth = FieldFinding(
                    status=FieldStatus.UNREADABLE,
                    reason="Birth date is partially obscured on the ID scan and cannot be verified.",
                )
                fields.document_number = FieldFinding(
                    status=FieldStatus.UNREADABLE,
                    reason="MRZ band is absent or unreadable, blocking check-digit verification.",
                )
                id_sent = (
                    f"On document {doc_num}, the birth date field ({partial_dob_mask}) and MRZ band "
                    f"are obscured, leaving identity unverified."
                )
                blur_desc = "birth date and MRZ"
            else:
                # Non-10-char unreadable token for expiry_date (never 10 chars!)
                exp_tok = _UNREADABLE_EXPIRY_TOKENS[i % len(_UNREADABLE_EXPIRY_TOKENS)]
                packet.identity_document.expiry_date = exp_tok
                packet.identity_document.ocr_text = _render_id_ocr_v2(
                    pools,
                    doc_type,
                    issuing_iso3,
                    person.full_name,
                    doc_num,
                    nat_iso3,
                    _fmt_date(dob),
                    _fmt_date(issue_date),
                    exp_tok,
                    [],
                    note=note,
                )
                fields.expiry = FieldFinding(
                    status=FieldStatus.UNREADABLE,
                    reason=f"Expiration date ({exp_tok}) is obscured on the scan, preventing validity verification.",
                )
                fields.document_number = FieldFinding(
                    status=FieldStatus.UNREADABLE,
                    reason="MRZ band is absent, preventing check-digit validation.",
                )
                id_sent = (
                    f"On document {doc_num}, expiration date {exp_tok} and the MRZ strip are unreadable, "
                    f"blocking validity verification."
                )
                blur_desc = "expiry date and MRZ"

            verified, tier = False, RiskTierLevel.MEDIUM
            actions = [RequiredAction.MANUAL_ANALYST_REVIEW, RequiredAction.REQUEST_UNEXPIRED_ID]
            drivers = [f"Unreadable critical ID fields ({blur_desc}) prevent verification"]
            subcase, mrz_meta = "unreadable_blurry_id", "unreadable"
            scr_sent = "Watchlist screening returned zero matches."
            closing_sent = (
                "Insufficient readable ID evidence warrants medium risk and escalation for manual review "
                "and a clear replacement document."
            )
        elif mode == 1:
            score = round(rng.uniform(0.84, 0.97), 2)
            list_type = "adverse_media" if (i // 4) % 3 == 2 else "sanctions"
            if list_type == "adverse_media":
                src = pools.media_outlets[i % len(pools.media_outlets)]
                details = "Syndicated regulatory mention naming individual without birth date or nationality."
                actions = [RequiredAction.MANUAL_ADVERSE_MEDIA_REVIEW, RequiredAction.MANUAL_ANALYST_REVIEW]
                tier = RiskTierLevel.MEDIUM
            else:
                src = pools.sanctions_lists[i % len(pools.sanctions_lists)]
                details = f"{pools.sanctions_programs[i % len(pools.sanctions_programs)]}. Sparse listing lacking DOB and nationality."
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
                        f"Name match {person.full_name} on {src} (score {score:.2f}) lacks both DOB and nationality."
                    ),
                )
            )
            verified = True
            drivers = [
                f"High-similarity {list_type.replace('_', ' ')} hit HIT-001 ({score:.2f}) omits DOB and nationality",
                "Name alone cannot safely clear or confirm identity",
            ]
            subcase, mrz_meta = "missing_dob_nat_high_sim_hit", mrz_fmt
            id_sent = f"Document {doc_num} expires {_fmt_date(exp)} and passes {mrz_fmt} MRZ validation."
            scr_sent = (
                f"Screening hit HIT-001 on {src} for {person.full_name} (score {score:.2f}) lacks DOB and "
                f"nationality, requiring manual review."
            )
            closing_sent = (
                f"Sparse hit data places this file at {tier.value} risk and mandates escalation for analyst review."
            )
        elif mode == 2:
            occ, sof, act = pools.sof_conflicts[i % len(pools.sof_conflicts)]
            packet.applicant.occupation = occ
            packet.applicant.declared_source_of_funds = sof
            packet.applicant.expected_account_activity = act
            verified, tier = True, RiskTierLevel.HIGH
            actions = [RequiredAction.SOURCE_OF_FUNDS_VERIFICATION, RequiredAction.MANUAL_ANALYST_REVIEW]
            drivers = [
                f"Severe mismatch between {occ} funding profile and projected account flows",
                "Source of funds requires independent corroboration",
            ]
            subcase, mrz_meta = "conflicting_sof_expected_activity", mrz_fmt
            id_sent = f"Document {doc_num} expires {_fmt_date(exp)} and satisfies {mrz_fmt} MRZ checks."
            scr_sent = (
                f"Watchlist screening is clear, yet stated funding ({sof}) conflicts sharply with "
                f"expected activity ({act})."
            )
            closing_sent = (
                "Unexplained funding disparity places this submission at high risk and requires escalation "
                "for source of funds verification and manual analyst review."
            )
        else:
            note = pools.torn_poa_notes[i % len(pools.torn_poa_notes)]
            poa_tok = _UNREADABLE_POA_DATE_TOKENS[i % len(_UNREADABLE_POA_DATE_TOKENS)]
            packet.proof_of_address.issue_date = poa_tok
            packet.proof_of_address.ocr_text = _render_poa_ocr_v2(
                packet.proof_of_address.doc_type,
                poa_issuer,
                poa_tok,
                person.full_name,
                addr.primary,
                note=note,
            )
            fields.address = FieldFinding(
                status=FieldStatus.UNREADABLE,
                reason=(
                    f"Proof of address from {poa_issuer} shows unreadable issue date {poa_tok}, "
                    f"leaving 90-day recency unverified."
                ),
            )
            verified, tier = False, RiskTierLevel.MEDIUM
            actions = [RequiredAction.REQUEST_VALID_PROOF_OF_ADDRESS, RequiredAction.MANUAL_ANALYST_REVIEW]
            drivers = ["Unreadable residency document issue date leaves 90-day freshness unverified"]
            subcase, mrz_meta = "unreadable_poa_issue_date", mrz_fmt
            id_sent = f"Document {doc_num} expires {_fmt_date(exp)} and passes {mrz_fmt} MRZ validation."
            poa_sent = (
                f"Residency document from {poa_issuer} shows {addr.primary}, but issue date {poa_tok} "
                f"is unreadable and blocks recency verification."
            )
            scr_sent = "Automated screening returned zero hits."
            closing_sent = (
                "Unverified document recency results in medium risk and escalation to request valid proof of address."
            )

        narrative = _compose_narrative(
            rng,
            case_id=cid,
            applicant_name=person.full_name,
            dob_str=_fmt_date(dob),
            nat_iso3=nat_iso3,
            onboarding_str=_fmt_date(onboarding),
            country_iso2=iso2,
            product=packet.context.product_type,
            channel=packet.context.channel,
            doc_num=doc_num,
            poa_issuer=poa_issuer,
            poa_date=packet.proof_of_address.issue_date,
            poa_window_days=90,
            id_sentence=id_sent,
            poa_sentence=poa_sent,
            screening_sentence=scr_sent,
            closing_sentence=closing_sent,
        )
        gt = KYCDecision(
            identity=IdentityAssessment(verified=verified, fields=fields),
            screening=findings,
            risk_tier=RiskTierAssessment(tier=tier, drivers=drivers),
            required_actions=_dedup_actions(actions),
            decision=Decision.ESCALATE,
            narrative=narrative,
        )
        cases.append(
            _finalize_case(
                rng,
                pools,
                idx,
                "ambiguous_insufficient_evidence",
                True,
                packet,
                gt,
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
            )
        )

    assert len(cases) == sum(stratum_counts.values())
    return cases


# ---------------------------------------------------------------------------
# Public Generation, Validation, & Reporting API
# ---------------------------------------------------------------------------


def generate_train_v2_cases(count: int = DEFAULT_COUNT, seed: int = DEFAULT_SEED) -> list[EvalCase]:
    """Generate `count` synthetic `train_v2` EvalCase records (default 5,000)."""
    alloc = _allocate_strata(TRAIN_V2_STRATUM_COUNTS, count)
    return _generate_split_v2(_get_train_v2_pools(), alloc, seed)


def generate_ood_stress_dev_cases(
    count: int = DEFAULT_OOD_COUNT,
    seed: int = DEFAULT_SEED + 1000,
) -> list[EvalCase]:
    """Generate `count` synthetic `ood_stress_dev` EvalCase records (default 250)."""
    alloc = _allocate_strata(OOD_DEV_STRATUM_COUNTS, count)
    return _generate_split_v2(_get_ood_dev_pools(), alloc, seed)


def _write_jsonl(path: Path, cases: list[EvalCase]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for case in cases:
            fh.write(json.dumps(case.model_dump(mode="json"), ensure_ascii=True) + "\n")


def _summarize_cases(cases: list[EvalCase]) -> dict[str, Any]:
    word_counts = sorted(len(c.packet_text.split()) for c in cases)
    char_counts = sorted(len(c.packet_text) for c in cases)
    n = len(cases)
    strata = Counter(c.stratum for c in cases)
    decisions = Counter(c.ground_truth.decision.value for c in cases)
    risks = Counter(c.ground_truth.risk_tier.tier.value for c in cases)
    layouts = Counter(c.metadata.get("layout_id") for c in cases)
    countries = Counter(c.packet_structured.context.onboarding_country for c in cases)
    scripts = Counter(c.metadata.get("script_group") for c in cases)
    mrz_formats = Counter(c.metadata.get("mrz_format") for c in cases)
    hit_counts = Counter(len(c.packet_structured.screening_hits) for c in cases)
    unique_names = len({c.packet_structured.applicant.full_name for c in cases})
    unique_docs = len({c.packet_structured.identity_document.document_number for c in cases})
    expat_count = sum(
        1
        for c in cases
        if c.packet_structured.applicant.nationality
        != c.packet_structured.identity_document.issuing_country
        or c.packet_structured.applicant.nationality
        != COUNTRY_META.get(c.packet_structured.context.onboarding_country, ("", ""))[0]
    )
    return {
        "count": n,
        "unique_applicant_names": unique_names,
        "unique_document_numbers": unique_docs,
        "expat_cross_nationality_cases": expat_count,
        "word_count_stats": {
            "min": word_counts[0] if word_counts else 0,
            "median": word_counts[n // 2] if word_counts else 0,
            "max": word_counts[-1] if word_counts else 0,
        },
        "char_count_stats": {
            "min": char_counts[0] if char_counts else 0,
            "median": char_counts[n // 2] if char_counts else 0,
            "max": char_counts[-1] if char_counts else 0,
        },
        "strata": dict(sorted(strata.items())),
        "decisions": dict(sorted(decisions.items())),
        "risk_tiers": dict(sorted(risks.items())),
        "layouts": dict(sorted(layouts.items())),
        "countries": dict(sorted(countries.items())),
        "script_groups": dict(sorted(scripts.items())),
        "mrz_formats": dict(sorted(mrz_formats.items())),
        "screening_hit_counts": {str(k): v for k, v in sorted(hit_counts.items())},
    }


def _validate_and_audit(
    *,
    train_cases: list[EvalCase],
    ood_cases: list[EvalCase],
    out_path: Path,
    ood_out_path: Path,
    eval_path: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    # 1. Disjoint pools assertion
    assert_disjoint_from_eval_and_v1_pools()

    # 2. Direct per-case Pydantic + JSON Schema + Policy Invariants + Grounding check
    for split_cases in (train_cases, ood_cases):
        seen_docs: set[str] = set()
        for c in split_cases:
            doc_norm = re.sub(r"[^A-Z0-9]+", "", c.packet_structured.identity_document.document_number.upper())
            assert doc_norm not in seen_docs, f"Duplicate document_number in {c.case_id}: {doc_norm}"
            seen_docs.add(doc_norm)
            dec, errs = validate_decision(c.ground_truth.model_dump(mode="json"))
            assert dec is not None, f"{c.case_id} JSON schema error: {errs}"
            inv = check_policy_invariants(c.ground_truth, c.packet_structured)
            assert all(inv.values()), f"{c.case_id} policy invariant failure: {inv}"
            unsupp = deterministic_unsupported_claims(c.ground_truth.narrative, c.packet_text, c.packet_structured)
            assert unsupp["sentence_count_valid"] and float(unsupp["unsupported_claims_rate"]) == 0.0, (
                f"{c.case_id} grounding error: {unsupp}"
            )

    # 3. pii_scan on both splits
    train_dicts = [c.model_dump(mode="json") for c in train_cases]
    ood_dicts = [c.model_dump(mode="json") for c in ood_cases]
    eval_arg = eval_path if eval_path.exists() else None
    train_pii = scan_records(train_dicts, mode="eval_case", eval_path=eval_arg)
    ood_pii = scan_records(ood_dicts, mode="eval_case", eval_path=eval_arg)
    assert train_pii["passed"], f"train_v2 pii_scan failed: {train_pii}"
    assert ood_pii["passed"], f"ood_stress_dev pii_scan failed: {ood_pii}"

    # 4. Cross-split audit_contamination
    contamination_audits: dict[str, Any] = {}
    if eval_path.exists():
        rep_tv2_eval = audit_contamination(out_path, eval_path)
        assert rep_tv2_eval["passed"], f"train_v2 vs eval contamination failed: {rep_tv2_eval}"
        contamination_audits["train_v2_vs_eval"] = rep_tv2_eval

    ood_targets: list[tuple[str, Path]] = [
        ("ood_dev_vs_eval", eval_path),
        ("ood_dev_vs_train_v2", out_path),
        ("ood_dev_vs_train_v1", Path("data/train/train_cases.jsonl")),
        ("ood_dev_vs_dev_v1", Path("data/train/dev_cases.jsonl")),
        ("ood_dev_vs_domain_corpus_v1", Path("data/domain/kyc_domain_corpus.jsonl")),
        ("ood_dev_vs_domain_corpus_scaled", Path("data/domain/kyc_domain_corpus_scaled.jsonl")),
        ("ood_dev_vs_domain_corpus_v2", Path("data/domain/kyc_domain_corpus_v2.jsonl")),
        ("ood_dev_vs_domain_corpus_v3", Path("data/domain/kyc_domain_corpus_v3.jsonl")),
        ("ood_dev_vs_dapt_v3_sft", Path("data/train_v2/dapt_v3_sft.jsonl")),
    ]
    for label, target in ood_targets:
        if target.exists():
            rep = audit_contamination(target, ood_out_path)
            assert rep["passed"], f"{label} contamination failed: {rep}"
            contamination_audits[label] = rep

    all_passed = all(r["passed"] for r in contamination_audits.values())
    contamination_report = {
        "passed": all_passed,
        "audit_count": len(contamination_audits),
        "audits": contamination_audits,
    }

    summary_report = {
        "seed": None,  # filled by caller
        "train_v2": _summarize_cases(train_cases),
        "ood_stress_dev": _summarize_cases(ood_cases),
        "validation_gates": {
            "pool_disjointness": True,
            "train_v2_pii_scan_passed": train_pii["passed"],
            "train_v2_pii_violations": train_pii["total_violations"],
            "ood_dev_pii_scan_passed": ood_pii["passed"],
            "ood_dev_pii_violations": ood_pii["total_violations"],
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
        description="Generate curated synthetic KYC train_v2 and ood_stress_dev datasets."
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Output JSONL for train_v2.")
    parser.add_argument("--ood-out", type=Path, default=DEFAULT_OOD_OUT, help="Output JSONL for ood_stress_dev.")
    parser.add_argument("--count", type=int, default=DEFAULT_COUNT, help="Number of train_v2 cases (default: 5000).")
    parser.add_argument("--ood-count", type=int, default=DEFAULT_OOD_COUNT, help="Number of ood_stress_dev cases (default: 250).")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Base PRNG seed (default: 20261226).")
    parser.add_argument("--eval-path", type=Path, default=DEFAULT_EVAL_PATH, help="Eval JSONL path for contamination check.")
    parser.add_argument("--summary-out", type=Path, default=None, help="Summary JSON path (default: <out_dir>/train_v2_summary.json).")
    parser.add_argument("--contamination-out", type=Path, default=None, help="Contamination JSON path (default: <out_dir>/contamination_report.json).")
    args = parser.parse_args(argv)

    summary_out = args.summary_out or (args.out.parent / "train_v2_summary.json")
    contamination_out = args.contamination_out or (args.out.parent / "contamination_report.json")

    assert_disjoint_from_eval_and_v1_pools()

    train_cases = generate_train_v2_cases(count=args.count, seed=args.seed)
    ood_cases = generate_ood_stress_dev_cases(count=args.ood_count, seed=args.seed + 1000)

    _write_jsonl(args.out, train_cases)
    _write_jsonl(args.ood_out, ood_cases)

    summary_report, contamination_report = _validate_and_audit(
        train_cases=train_cases,
        ood_cases=ood_cases,
        out_path=args.out,
        ood_out_path=args.ood_out,
        eval_path=args.eval_path,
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
