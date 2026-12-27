"""Zero-PII, real-entity, zero-spoiler, and quality scanner for synthetic KYC datasets.

Supports three input modes (auto-detected via ``--mode auto`` or specified explicitly):
1. ``eval_case``: Full ``EvalCase`` JSONL records (``packet_structured`` & ``ground_truth``).
   Runs zero-PII/real-entity scan, zero-spoiler scan, Pydantic ``EvalCase`` / ``KYCDecision``,
   Draft 2020-12 JSON Schema (``schema/kyc_decision.schema.json``), ``check_policy_invariants``,
   ``deterministic_unsupported_claims`` (rate == 0.0 and 4 <= sentences <= 8), PoA
   ``doc_type`` <-> ``issuer`` coherence, ``verify_mrz`` / ``analyze_ocr_vs_tampering`` alignment,
   unreadable ``document_number`` / ``expiry_date`` contract checks, and optional eval-leakage check.
2. ``corpus``: Domain adaptation corpus records (``doc_id`` & ``text`` without ``EvalCase`` keys).
   Runs zero-PII/real-entity, zero-spoiler, and non-empty ``text`` checks.
3. ``sft``: Chat SFT records (``messages`` list).
   Runs zero-PII/real-entity, zero-spoiler, and valid chat-turn structure checks.

CLI:
    python3 -m kyc.data.pii_scan \\
        --input data/train_v2/train_v2_cases.jsonl \\
        --mode auto \\
        --eval-path data/eval/eval_cases.jsonl \\
        --out report.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from datetime import date
from pathlib import Path
from typing import Any, Iterable

from pydantic import ValidationError

from kyc.data.mrz import analyze_ocr_vs_tampering, verify_mrz
from kyc.eval.metrics import (
    check_policy_invariants,
    deterministic_unsupported_claims,
    validate_decision,
)
from kyc.schema import DEFAULT_SCHEMA_PATH, EvalCase, FieldStatus, RequiredAction

VALID_MODES: frozenset[str] = frozenset({"auto", "eval_case", "corpus", "sft", "dpo", "grpo"})
MAX_SAMPLE_VIOLATIONS = 50

# ---------------------------------------------------------------------------
# Spoiler & unreadable placeholder rules
# ---------------------------------------------------------------------------

SPOILER_STRINGS: tuple[str, ...] = (
    "Candidate OCR-B substitutions:",
    "benign_ocr_noise",
    "suspected_tampering",
    "Capture Memo ->",
    "EMBEDDED NOTE:",
)

FORBIDDEN_SHARED_DOC_PLACEHOLDERS: frozenset[str] = frozenset({
    "[UNREADABLE]",
    "[REDACTED]",
    "[SCAN_ERROR]",
    "[ILLEGIBLE]",
    "[OBSCURED]",
    "[BLURRED_ID]",
    "[BLURRED]",
    "[CROPPED]",
    "[UNKNOWN]",
    "UNREADABLE",
    "REDACTED",
    "SCAN_ERROR",
    "ILLEGIBLE",
    "OBSCURED",
    "UNKNOWN",
    "N/A",
    "NONE",
    "XXXX",
})

# ---------------------------------------------------------------------------
# PII & non-synthetic domain patterns
# ---------------------------------------------------------------------------

_SSN_HYPHEN_RE = re.compile(r"(?<![\d\-])\d{3}-\d{2}-\d{4}(?![\d\-])")
_SSN_LABELED_RE = re.compile(
    r"\b(?:SSN|Social\s+Security(?:\s+Number)?)\s*[:#]?\s*\d{9}\b",
    re.IGNORECASE,
)

# 13-19 digits, optionally grouped by single spaces or single hyphens
_CC_CANDIDATE_RE = re.compile(r"(?<![\d\-A-Za-z])(?:\d[ \-]?){13,19}(?<=\d)(?![\d\-A-Za-z])")
_CC_KNOWN_IIN_RE = re.compile(
    r"^(?:4\d{12}(?:\d{3})?(?:\d{3})?"  # Visa 13, 16, 19
    r"|5[1-5]\d{14}"  # Mastercard 51-55
    r"|2(?:22[1-9]|2[3-9]\d|[3-6]\d{2}|7[01]\d|720)\d{12}"  # Mastercard 2221-2720
    r"|3[47]\d{13}"  # Amex
    r"|3(?:0[0-5]|[68]\d)\d{11}"  # Diners
    r"|6(?:011|5\d{2}|4[4-9]\d)\d{12}"  # Discover
    r"|35(?:2[89]|[3-8]\d)\d{12}"  # JCB
    r"|62\d{14,17})$"  # UnionPay
)

_EMAIL_RE = re.compile(
    r"\b([A-Za-z0-9._%+\-]+@[A-Za-z0-9\-]+(?:\.[A-Za-z0-9\-]+)*\.[A-Za-z]{2,})\b"
)

PERSONAL_EMAIL_DOMAINS: frozenset[str] = frozenset({
    "gmail.com",
    "googlemail.com",
    "yahoo.com",
    "yahoo.co.uk",
    "yahoo.co.jp",
    "yahoo.fr",
    "yahoo.de",
    "outlook.com",
    "hotmail.com",
    "hotmail.co.uk",
    "live.com",
    "msn.com",
    "icloud.com",
    "me.com",
    "mac.com",
    "aol.com",
    "protonmail.com",
    "proton.me",
    "pm.me",
    "gmx.com",
    "gmx.de",
    "web.de",
    "zoho.com",
    "yandex.com",
    "yandex.ru",
    "mail.ru",
    "qq.com",
    "163.com",
    "126.com",
})

SYNTHETIC_DOMAIN_SUFFIXES: tuple[str, ...] = (
    ".invalid",
    ".internal",
    ".local",
    ".test",
    ".example",
    ".localhost",
)
SYNTHETIC_EXACT_DOMAINS: frozenset[str] = frozenset({
    "example.com",
    "example.org",
    "example.net",
    "zorbe-take-home.local",
})
SYNTHETIC_EXACT_URLS: frozenset[str] = frozenset({
    "https://json-schema.org/draft/2020-12/schema",
})

_URL_RE = re.compile(r"\bhttps?://([A-Za-z0-9.\-]+)(?::\d+)?(?:/[^\s\"'<>]*)?", re.IGNORECASE)

# Phone patterns: careful to avoid dates (YYYY-MM-DD), postcodes (XXXXX-XXXX, XXX-XXXX, XXXXX-XXX),
# and short Japanese block numbers (3-14-8).
_INTL_PHONE_RE = re.compile(
    r"(?<![A-Za-z0-9])\+[1-9]\d{0,2}[\s.\-]?(?:\(\d{1,4}\)|\d{1,4})[\s.\-]\d{2,4}[\s.\-]\d{2,4}(?:[\s.\-]\d{1,4})?(?![A-Za-z0-9])"
)
_NANP_PAREN_PHONE_RE = re.compile(r"\(\d{3}\)\s*\d{3}[\s.\-]\d{4}\b")
_NANP_DASH_PHONE_RE = re.compile(
    r"(?<![\d\-])(?:\+?1[\s.\-])?[2-9]\d{2}[\s.\-][2-9]\d{2}[\s.\-]\d{4}(?![\d\-])"
)
_LABELED_PHONE_RE = re.compile(
    r"\b(?:tel|telephone|phone|mobile|cell|fax)\s*[:#]\s*(\+?[0-9][0-9\s.\-()]{6,}\d)\b",
    re.IGNORECASE,
)

# Synthetic phone prefixes explicitly reserved for fiction/testing
_FICTIONAL_PHONE_PREFIX_RE = re.compile(
    r"^(?:1?555\d{7}|1?[2-9]\d{2}555\d{4}|441632960\d{3}|447700900\d{3}|0+)$"
)

# ---------------------------------------------------------------------------
# Curated real-world blocklist (public figures, sanctioned entities, real banks/utilities/govts)
# Prefix-guarded against explicit synthetic markers ("Synthetic ...", "Fictional ...", "Mock ...")
# ---------------------------------------------------------------------------

_SYNTHETIC_PREFIX_GUARD_RE = re.compile(
    r"(?:synthetic|fictional|mock|simulated|training|example|dummy)\s+(?:[a-z]+\s+){0,3}$",
    re.IGNORECASE,
)

REAL_PUBLIC_FIGURES_AND_SANCTIONED_PERSONS: tuple[str, ...] = (
    # Heads of state, political leaders, & prominent public figures
    "Vladimir Putin",
    "Donald Trump",
    "Joe Biden",
    "Joseph Biden",
    "Barack Obama",
    "Kamala Harris",
    "Xi Jinping",
    "Volodymyr Zelensky",
    "Volodymyr Zelenskyy",
    "Narendra Modi",
    "Emmanuel Macron",
    "Keir Starmer",
    "Rishi Sunak",
    "Boris Johnson",
    "Olaf Scholz",
    "Angela Merkel",
    "Giorgia Meloni",
    "Justin Trudeau",
    "Mark Carney",
    "Anthony Albanese",
    "Luiz Inacio Lula",
    "Lula da Silva",
    "Jair Bolsonaro",
    "Javier Milei",
    "Claudia Sheinbaum",
    "Benjamin Netanyahu",
    "Recep Tayyip Erdogan",
    "Viktor Orban",
    "Mohammed bin Salman",
    "Fumio Kishida",
    "Shigeru Ishiba",
    "Yoon Suk Yeol",
    "Kim Jong Un",
    "Kim Jong-un",
    "Ali Khamenei",
    "Ebrahim Raisi",
    "Bashar al-Assad",
    "Nicolas Maduro",
    "Alexander Lukashenko",
    "Min Aung Hlaing",
    # Tech/finance/media public figures
    "Elon Musk",
    "Jeff Bezos",
    "Bill Gates",
    "Mark Zuckerberg",
    "Warren Buffett",
    "Tim Cook",
    "Sundar Pichai",
    "Satya Nadella",
    "Jensen Huang",
    "Sam Altman",
    "Jamie Dimon",
    "Larry Fink",
    "Christine Lagarde",
    "Jerome Powell",
    "Janet Yellen",
    "Taylor Swift",
    "Cristiano Ronaldo",
    "Lionel Messi",
    # Prominent real-world sanctioned / illicit-finance figures
    "Aleksei Navalny",
    "Alexei Navalny",
    "Roman Abramovich",
    "Oleg Deripaska",
    "Alisher Usmanov",
    "Yevgeny Prigozhin",
    "Igor Sechin",
    "Gennady Timchenko",
    "Arkady Rotenberg",
    "Boris Rotenberg",
    "Viktor Vekselberg",
    "Mikhail Fridman",
    "Petr Aven",
    "Viktor Bout",
    "Semion Mogilevich",
    "Joaquin Guzman",
    "Ismael Zambada",
    "Pablo Escobar",
    "Osama bin Laden",
    "Ayman al-Zawahiri",
    "Abu Bakr al-Baghdadi",
    "Dawood Ibrahim",
    "Qasem Soleimani",
    "Hassan Nasrallah",
    "Rami Makhlouf",
    "Ruja Ignatova",
    "Do Kwon",
    "Sam Bankman-Fried",
    "Alexey Pertsev",
    "Roman Storm",
    "Bernie Madoff",
    "Elizabeth Holmes",
    "Isabel dos Santos",
    "Jho Low",
    "Low Taek Jho",
)

REAL_SANCTIONED_ENTITIES: tuple[str, ...] = (
    "Wagner Group",
    "Hezbollah",
    "Hamas",
    "Al-Qaeda",
    "Al Qaeda",
    "Boko Haram",
    "Lazarus Group",
    "Tornado Cash",
    "Garantex",
    "Hydra Market",
    "Rosoboronexport",
    "Gazprombank",
    "Sberbank",
    "VTB Bank",
    "Alfa-Bank",
    "Rosselkhozbank",
    "Bank Rossiya",
    "Promsvyazbank",
    "Sovcombank",
    "Otkritie Bank",
    "Almaz-Antey",
    "Kalashnikov Concern",
    "Rostec",
    "Petroleos de Venezuela",
    "PDVSA",
    "Banco de Venezuela",
    "Mahan Air",
    "Bank Melli Iran",
    "Bank Saderat",
    "Bank Mellat",
    "Bank Sepah",
    "Daedong Credit Bank",
    "Korea Mining Development",
    "Sinochem",
    "Huawei Technologies",
    "Hikvision",
    "SenseTime",
    "Nobel Oil",
)

REAL_BANKS_AND_FINTECHS: tuple[str, ...] = (
    "JPMorgan",
    "JP Morgan",
    "JPMorgan Chase",
    "Chase Bank",
    "Bank of America",
    "Wells Fargo",
    "Citibank",
    "Citigroup",
    "Goldman Sachs",
    "Morgan Stanley",
    "U.S. Bank",
    "US Bancorp",
    "PNC Bank",
    "Truist Bank",
    "Capital One",
    "Charles Schwab",
    "HSBC",
    "Barclays",
    "Lloyds Bank",
    "NatWest",
    "Royal Bank of Scotland",
    "Standard Chartered",
    "Monzo",
    "Revolut",
    "Starling Bank",
    "Deutsche Bank",
    "Commerzbank",
    "DZ Bank",
    "Sparkasse Berlin",
    "UBS",
    "Credit Suisse",
    "BNP Paribas",
    "Societe Generale",
    "Credit Agricole",
    "Banco Santander",
    "Santander Bank",
    "BBVA",
    "ING Bank",
    "Rabobank",
    "ABN AMRO",
    "UniCredit",
    "Intesa Sanpaolo",
    "Royal Bank of Canada",
    "TD Bank",
    "Toronto-Dominion",
    "Scotiabank",
    "Bank of Montreal",
    "CIBC",
    "MUFG Bank",
    "Sumitomo Mitsui",
    "SMBC",
    "Mizuho Bank",
    "Nomura Holdings",
    "DBS Bank",
    "OCBC Bank",
    "United Overseas Bank",
    "Commonwealth Bank",
    "Westpac",
    "ANZ Bank",
    "National Australia Bank",
    "Macquarie Bank",
    "Itau Unibanco",
    "Banco Bradesco",
    "Banco do Brasil",
    "Nubank",
    "Caixa Economica Federal",
    "Emirates NBD",
    "First Abu Dhabi Bank",
    "Abu Dhabi Commercial Bank",
    "Dubai Islamic Bank",
    "ICBC",
    "Bank of China",
    "China Construction Bank",
    "Agricultural Bank of China",
    "PayPal",
    "Wise Payments",
    "Western Union",
    "MoneyGram",
    "Venmo",
    "Coinbase",
    "Binance",
    "Kraken",
)

REAL_UTILITIES_AND_TELECOMS: tuple[str, ...] = (
    "ConEdison",
    "Con Edison",
    "Consolidated Edison",
    "PG&E",
    "Pacific Gas and Electric",
    "Duke Energy",
    "Southern California Edison",
    "Florida Power & Light",
    "National Grid",
    "British Gas",
    "Thames Water",
    "Severn Trent",
    "EDF Energy",
    "Octopus Energy",
    "E.ON",
    "Vattenfall",
    "Enel",
    "Iberdrola",
    "TEPCO",
    "Tokyo Electric Power",
    "Kansai Electric",
    "DEWA",
    "Dubai Electricity and Water",
    "ADWEA",
    "Etisalat",
    "Singtel",
    "SP Group",
    "Hydro One",
    "BC Hydro",
    "Enbridge",
    "Rogers Communications",
    "Bell Canada",
    "Telus",
    "AT&T",
    "Verizon",
    "T-Mobile",
    "Comcast",
    "Xfinity",
    "Vodafone",
    "BT Group",
    "Deutsche Telekom",
    "Telefonica",
    "NTT Docomo",
    "SoftBank",
    "Sabesp",
    "Petrobras",
)

REAL_GOVERNMENT_AGENCIES: tuple[str, ...] = (
    "Internal Revenue Service",
    "HM Revenue & Customs",
    "HM Revenue and Customs",
    "HMRC",
    "DVLA",
    "Driver and Vehicle Licensing Agency",
    "HM Passport Office",
    "UK Passport Office",
    "Social Security Administration",
    "California DMV",
    "US Citizenship and Immigration Services",
    "USCIS",
    "Federal Bureau of Investigation",
    "Central Intelligence Agency",
    "Bundesdruckerei",
    "Finanzamt Berlin",
    "Finanzamt Muenchen",
    "Canada Revenue Agency",
    "Australian Taxation Office",
    "Inland Revenue Authority of Singapore",
    "National Tax Agency Japan",
    "Receita Federal",
    "Federal Tax Authority UAE",
    "Department of Motor Vehicles",
    "UK Home Office",
)

_BLOCKLIST_CATEGORIES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("real_public_figure_or_sanctioned_person", REAL_PUBLIC_FIGURES_AND_SANCTIONED_PERSONS),
    ("real_sanctioned_entity", REAL_SANCTIONED_ENTITIES),
    ("real_bank_or_fintech", REAL_BANKS_AND_FINTECHS),
    ("real_utility_or_telecom", REAL_UTILITIES_AND_TELECOMS),
    ("real_government_agency", REAL_GOVERNMENT_AGENCIES),
)

_COMPILED_BLOCKLIST: list[tuple[str, str, re.Pattern[str]]] = [
    (
        cat,
        term,
        re.compile(r"(?<![A-Za-z0-9])" + re.escape(term) + r"(?![A-Za-z0-9])", re.IGNORECASE),
    )
    for cat, terms in _BLOCKLIST_CATEGORIES
    for term in terms
]

# ---------------------------------------------------------------------------
# PoA doc_type <-> issuer coherence taxonomy
# ---------------------------------------------------------------------------

_POA_BANK_KWS: tuple[str, ...] = (
    "bank", "banco", "banque", "banca", "trust", "savings", "credit union", "building society",
    "landesbank", "privatbank", "genossenschaftsbank", "volksbank", "privatkasse", "sparkasse",
    "bancorp", "shinkin", "clearing", "credit", "crédit", "caixa", "caisse", "kasse",
)
_POA_TAX_KWS: tuple[str, ...] = (
    "tax", "revenue", "finanzamt", "steueramt", "steuerbehoerde", "steuerbehörde", "treasury",
    "inland", "steuer", "fiscal", "fiscale", "fisco", "finances publiques", "tresorerie",
    "trésorerie", "fazendaria", "fazendária", "excise", "receita", "zeimu", "impots", "impôts",
    "tribut", "hacienda", "taxation", "finanças", "financas", "property tax",
)
_POA_TENANCY_KWS: tuple[str, ...] = (
    "property management", "property group", "property leasing", "properties", "realty",
    "estate", "estates", "residential properties", "residential leasing", "residential rentals",
    "residential management", "residencial", "apartment", "apartments", "letting", "lettings",
    "rental", "rentals", "landlord", "homes", "residence", "residences", "habitat",
    "imobiliaria", "imobiliária", "inmobiliaria", "immobilier", "immobiliere", "immobilière",
    "immobilien", "fudosan", "leasing", "lease", "condo", "strata", "tenancy",
    "gestion locative", "locacao", "locação", "locacoes", "locações", "locative",
    "vermietung", "wohnbau", "wohnungsbau", "hausverwaltung", "wohnung",
    "housing management", "fincas", "alquiler",
)
_POA_UTILITY_KWS: tuple[str, ...] = (
    "electric", "electricity", "electricite", "électricité", "eletrica", "elétrica", "power",
    "energy", "energie", "energieversorgung", "energia", "strom", "netzstrom", "gas", "gás",
    "gaz", "water", "wasser", "aguas", "águas", "agua", "saneamento", "grid", "telecom",
    "telekom", "telefónica", "telefonica", "fibre", "fiber", "utility", "utilities", "stadtwerke",
    "denki", "denryoku", "waterworks", "waerme", "wärme", "heat", "heating", "cooling",
    "hydro", "luz", "gasversorgung", "suido", "suidou", "broadband", "sewer", "sewage",
    "eaux", "eau", "werke", "distribuidora",
)
_POA_GOV_KWS: tuple[str, ...] = (
    "council", "municipality", "municipal", "municipalidad", "ayuntamiento", "civic", "ministry",
    "department", "departamento", "authority", "bureau", "office", "prefeitura", "rathaus",
    "stadt", "stadtverwaltung", "buergeramt", "bürgeramt", "buergerservice", "bürgerservice",
    "meldestelle", "einwohnermeldeamt", "gemeinde", "commune", "mairie", "prefecture", "ward",
    "registry", "registro", "cartorio", "cartório", "registration", "residency", "resident",
    "civil records", "civil affairs", "habitacao", "habitação", "housing directorate",
    "housing bureau", "public housing", "board", "administration", "government", "gov",
    "borough", "shiyakusho", "kuyakusho", "social services", "public services",
    "municipal services", "civil registration", "etat civil", "état civil", "secretaria de",
)


def _has_kw(text_low: str, kws: tuple[str, ...]) -> bool:
    for kw in kws:
        if " " in kw:
            if kw in text_low:
                return True
        else:
            if re.search(rf"\b{re.escape(kw)}\b", text_low):
                return True
    return False


def check_poa_issuer_coherence(doc_type: str, issuer: str) -> tuple[bool, str | None]:
    """Verify semantic alignment between ProofOfAddress ``doc_type`` and ``issuer``."""
    iss = (issuer or "").strip().lower()
    dt = (doc_type or "").strip().lower()
    if not iss:
        return False, "proof_of_address.issuer is empty"

    is_bank = _has_kw(iss, _POA_BANK_KWS)
    is_tax = _has_kw(iss, _POA_TAX_KWS)
    # "Property Tax ..." is a tax office, not a tenancy/property-management issuer.
    is_tenancy = _has_kw(iss, _POA_TENANCY_KWS) and "property tax" not in iss
    is_utility = _has_kw(iss, _POA_UTILITY_KWS)
    is_gov = _has_kw(iss, _POA_GOV_KWS)

    if dt == "utility_bill":
        if is_utility and not is_bank and not is_tax and not is_tenancy:
            return True, None
        return False, f"utility_bill issuer {issuer!r} does not look like a utility/telecom provider"

    if dt == "bank_statement":
        if is_bank and not is_utility and not is_tax and not is_tenancy:
            return True, None
        return False, f"bank_statement issuer {issuer!r} does not look like a bank/financial institution"

    if dt == "tax_notice":
        if is_tax and not is_utility and not is_bank and not is_tenancy:
            return True, None
        if "prefeitura" in iss and not is_utility and not is_bank and not is_tenancy:
            return True, None
        return False, f"tax_notice issuer {issuer!r} does not look like a tax/revenue authority"

    if dt == "tenancy_agreement":
        if is_tenancy and not is_bank and not is_utility and not is_tax:
            return True, None
        return False, f"tenancy_agreement issuer {issuer!r} does not look like a property/housing/tenancy agency"

    if dt == "government_letter":
        if is_gov and not is_utility and not is_bank and not is_tax and not is_tenancy:
            return True, None
        if "prefeitura" in iss and not is_utility and not is_bank and not is_tenancy:
            return True, None
        return False, f"government_letter issuer {issuer!r} does not look like a civic/government authority"

    return False, f"unknown proof_of_address.doc_type {doc_type!r}"


# ---------------------------------------------------------------------------
# Luhn & primitive PII validators
# ---------------------------------------------------------------------------


def _luhn_valid(digits: str) -> bool:
    total = 0
    alt = False
    for ch in reversed(digits):
        d = ord(ch) - 48
        if alt:
            d *= 2
            if d > 9:
                d -= 9
        total += d
        alt = not alt
    return total % 10 == 0


def _is_synthetic_domain(domain: str) -> bool:
    dom = domain.lower().strip(".")
    if dom in SYNTHETIC_EXACT_DOMAINS:
        return True
    return any(dom.endswith(suf) for suf in SYNTHETIC_DOMAIN_SUFFIXES)


def _iter_string_fields(obj: Any, prefix: str = "") -> Iterable[tuple[str, str]]:
    if isinstance(obj, str):
        yield prefix or "<root>", obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            sub = f"{prefix}.{k}" if prefix else str(k)
            yield from _iter_string_fields(v, sub)
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            sub = f"{prefix}[{idx}]"
            yield from _iter_string_fields(item, sub)


def scan_text_for_pii(text: str, field_path: str) -> list[dict[str, str]]:
    """Scan a single text string for PII patterns and curated real-world entities."""
    violations: list[dict[str, str]] = []
    if not text:
        return violations

    # 1. US SSN patterns
    for m in _SSN_HYPHEN_RE.finditer(text):
        violations.append({
            "category": "pii_us_ssn",
            "field": field_path,
            "match": m.group(0),
            "detail": "US SSN-like pattern (NNN-NN-NNNN)",
        })
    for m in _SSN_LABELED_RE.finditer(text):
        violations.append({
            "category": "pii_us_ssn",
            "field": field_path,
            "match": m.group(0),
            "detail": "Labeled 9-digit SSN pattern",
        })

    # 2. Luhn-valid credit card numbers (13-19 digits, known IIN or grouped CC format)
    for m in _CC_CANDIDATE_RE.finditer(text):
        raw = m.group(0).strip()
        digits = re.sub(r"\D", "", raw)
        if 13 <= len(digits) <= 19 and _luhn_valid(digits):
            if _CC_KNOWN_IIN_RE.match(digits) or (" " in raw or "-" in raw):
                violations.append({
                    "category": "pii_credit_card_luhn",
                    "field": field_path,
                    "match": raw,
                    "detail": f"Luhn-valid {len(digits)}-digit payment card sequence",
                })

    # 3. Real emails & non-synthetic domains
    for m in _EMAIL_RE.finditer(text):
        email = m.group(1)
        domain = email.rsplit("@", 1)[1].lower()
        if domain in PERSONAL_EMAIL_DOMAINS:
            violations.append({
                "category": "pii_real_personal_email",
                "field": field_path,
                "match": email,
                "detail": f"Real personal email domain @{domain}",
            })
        elif not _is_synthetic_domain(domain):
            violations.append({
                "category": "pii_non_synthetic_email",
                "field": field_path,
                "match": email,
                "detail": f"Non-synthetic email domain @{domain}",
            })

    # 4. Non-synthetic URLs
    for m in _URL_RE.finditer(text):
        full_url = m.group(0).rstrip("/").lower()
        if full_url in SYNTHETIC_EXACT_URLS:
            continue
        host = m.group(1).lower()
        if not _is_synthetic_domain(host):
            violations.append({
                "category": "pii_non_synthetic_url",
                "field": field_path,
                "match": m.group(0),
                "detail": f"Non-synthetic URL host {host}",
            })

    # 5. Real-looking phone patterns (excluding 555 / Ofcom drama / all-zero placeholders)
    seen_phone_spans: list[tuple[int, int]] = []
    for regex in (_INTL_PHONE_RE, _NANP_PAREN_PHONE_RE, _NANP_DASH_PHONE_RE, _LABELED_PHONE_RE):
        for m in regex.finditer(text):
            s, e = m.span()
            if any(not (e <= ps or s >= pe) for ps, pe in seen_phone_spans):
                continue
            raw_phone = m.group(1) if regex is _LABELED_PHONE_RE else m.group(0)
            digits = re.sub(r"\D", "", raw_phone)
            if len(digits) < 7 or _FICTIONAL_PHONE_PREFIX_RE.match(digits):
                continue
            seen_phone_spans.append((s, e))
            violations.append({
                "category": "pii_phone_number",
                "field": field_path,
                "match": raw_phone.strip(),
                "detail": "Real-looking phone number pattern",
            })

    # 6. Curated real-world blocklist
    for cat, term, pat in _COMPILED_BLOCKLIST:
        for m in pat.finditer(text):
            prefix_ctx = text[max(0, m.start() - 32) : m.start()]
            if _SYNTHETIC_PREFIX_GUARD_RE.search(prefix_ctx):
                continue
            violations.append({
                "category": cat,
                "field": field_path,
                "match": m.group(0),
                "detail": f"Blocklisted real-world entity ({term})",
            })

    return violations


def scan_text_for_spoilers(text: str, field_path: str) -> list[dict[str, str]]:
    """Detect forbidden template spoilers or leak markers in user-visible text."""
    violations: list[dict[str, str]] = []
    if not text:
        return violations
    for marker in SPOILER_STRINGS:
        if marker in text:
            violations.append({
                "category": "template_spoiler",
                "field": field_path,
                "match": marker,
                "detail": f"Forbidden spoiler/marker string {marker!r}",
            })
    return violations


# ---------------------------------------------------------------------------
# EvalCase MRZ, unreadable fields, and structural checks
# ---------------------------------------------------------------------------


def _extract_viz_fields(packet_structured: dict[str, Any]) -> dict[str, str]:
    app = packet_structured.get("applicant") or {}
    idoc = packet_structured.get("identity_document") or {}
    ocr = str(idoc.get("ocr_text") or "")

    viz: dict[str, str] = {}

    doc_m = re.search(
        r"(?:DOCUMENT\s*NO|DOC(?:UMENT)?\s*(?:NUMBER|NO|#)|Ref\s*Identifier|ID\s*NO)\s*(?:->|:|=)\s*([A-Za-z0-9\-]+)",
        ocr,
        re.IGNORECASE,
    )
    if doc_m:
        viz["doc_number"] = doc_m.group(1).strip()
    elif idoc.get("document_number"):
        viz["doc_number"] = str(idoc["document_number"]).strip()

    dob_m = re.search(
        r"(?:DATE\s+OF\s+BIRTH|BIRTH\s*DATE|DOB|Born)\s*(?:->|:|=)\s*(\d{4}-\d{2}-\d{2})",
        ocr,
        re.IGNORECASE,
    )
    if dob_m:
        viz["dob"] = dob_m.group(1).strip()
    elif app.get("date_of_birth"):
        viz["dob"] = str(app["date_of_birth"]).strip()

    exp_m = re.search(
        r"(?:EXPIRY\s*DATE|EXPIRATION\s*DATE|VALID\s+UNTIL|EXPIRY|EXPIRES|EXP)\s*(?:->|:|=)\s*(\d{4}-\d{2}-\d{2})",
        ocr,
        re.IGNORECASE,
    )
    if exp_m:
        viz["expiry"] = exp_m.group(1).strip()
    elif idoc.get("expiry_date"):
        viz["expiry"] = str(idoc["expiry_date"]).strip()

    nat_m = re.search(
        r"(?:NATIONALITY|CITIZENSHIP|NAT)\s*(?:->|:|=)\s*([A-Z]{2,3})\b",
        ocr,
        re.IGNORECASE,
    )
    if nat_m:
        viz["nationality"] = nat_m.group(1).upper()
    elif app.get("nationality"):
        viz["nationality"] = str(app["nationality"]).strip().upper()[:3]

    return viz


def _is_valid_iso_date(val: str) -> bool:
    if len(val) != 10:
        return False
    try:
        date.fromisoformat(val)
        return True
    except ValueError:
        return False


def _scan_eval_case_record(
    rec: dict[str, Any],
    idx: int,
    *,
    schema_path: Path,
) -> list[dict[str, Any]]:
    violations: list[dict[str, Any]] = []
    rec_id = str(rec.get("case_id") or f"row_{idx}")

    def _add(cat: str, field: str, detail: str, match: str = "") -> None:
        violations.append({
            "record_index": idx,
            "record_id": rec_id,
            "mode": "eval_case",
            "category": cat,
            "field": field,
            "match": match,
            "detail": detail,
        })

    # 1. Full-record PII / real-entity scan
    for fpath, text in _iter_string_fields(rec):
        for v in scan_text_for_pii(text, fpath):
            _add(v["category"], v["field"], v["detail"], v["match"])

    # 2. Zero-spoiler scan on packet_text & OCR extracts
    packet_text = str(rec.get("packet_text") or "")
    for v in scan_text_for_spoilers(packet_text, "packet_text"):
        _add(v["category"], v["field"], v["detail"], v["match"])

    ps = rec.get("packet_structured") if isinstance(rec.get("packet_structured"), dict) else {}
    idoc_raw = ps.get("identity_document") if isinstance(ps.get("identity_document"), dict) else {}
    poa_raw = ps.get("proof_of_address") if isinstance(ps.get("proof_of_address"), dict) else {}
    for ocr_field, ocr_val in (
        ("packet_structured.identity_document.ocr_text", str(idoc_raw.get("ocr_text") or "")),
        ("packet_structured.proof_of_address.ocr_text", str(poa_raw.get("ocr_text") or "")),
    ):
        for v in scan_text_for_spoilers(ocr_val, ocr_field):
            # Avoid double-counting if identical spoiler is already caught in packet_text?
            # Keep if not already reported in packet_text, or report per-field if absent from packet_text.
            if v["match"] not in packet_text:
                _add(v["category"], v["field"], v["detail"], v["match"])

    # 3. Unreadable document_number & expiry_date contracts
    doc_num = str(idoc_raw.get("document_number") or "").strip()
    if not doc_num:
        _add("missing_document_number", "packet_structured.identity_document.document_number", "Empty document_number")
    elif doc_num.upper() in FORBIDDEN_SHARED_DOC_PLACEHOLDERS or "XXXX" in doc_num.upper():
        _add(
            "forbidden_shared_doc_placeholder",
            "packet_structured.identity_document.document_number",
            f"Shared/generic placeholder {doc_num!r} forbidden (causes cross-split collision)",
            doc_num,
        )

    exp_date = str(idoc_raw.get("expiry_date") or "").strip()
    ctx_raw = ps.get("context") if isinstance(ps.get("context"), dict) else {}
    onb_date = str(ctx_raw.get("onboarding_date") or "").strip()
    if not exp_date:
        _add("missing_expiry_date", "packet_structured.identity_document.expiry_date", "Empty expiry_date")
    elif len(exp_date) == 10 and not _is_valid_iso_date(exp_date):
        cmp_note = (
            f" and sorts < onboarding_date {onb_date!r}"
            if len(onb_date) == 10 and exp_date < onb_date
            else ""
        )
        _add(
            "forbidden_10char_partial_expiry_mask",
            "packet_structured.identity_document.expiry_date",
            f"10-char non-ISO partial mask {exp_date!r} forbidden in expiry_date{cmp_note}",
            exp_date,
        )

    # 4. PoA doc_type <-> issuer coherence
    poa_dt = str(poa_raw.get("doc_type") or "")
    poa_iss = str(poa_raw.get("issuer") or "")
    poa_ok, poa_err = check_poa_issuer_coherence(poa_dt, poa_iss)
    if not poa_ok:
        _add(
            "poa_issuer_mismatch",
            "packet_structured.proof_of_address",
            poa_err or "PoA doc_type/issuer mismatch",
            f"{poa_dt}:{poa_iss}",
        )

    # 5. Pydantic EvalCase + Draft 2020-12 JSON Schema validation
    try:
        eval_case = EvalCase.model_validate(rec)
    except ValidationError as exc:
        _add("eval_case_schema_error", "record", f"EvalCase validation failed: {exc.errors()[:3]}")
        return violations

    gt_dict = rec.get("ground_truth")
    decision_obj, dec_errors = validate_decision(gt_dict, schema_path=schema_path)
    if decision_obj is None:
        _add(
            "kyc_decision_schema_error",
            "ground_truth",
            f"KYCDecision / Draft 2020-12 error: {'; '.join(dec_errors[:3])}",
        )
        return violations

    # 6. Policy invariants
    invariants = check_policy_invariants(eval_case.ground_truth, eval_case.packet_structured)
    for inv_name, passed_inv in invariants.items():
        if not passed_inv:
            _add(
                "policy_invariant_failure",
                f"ground_truth.{inv_name}",
                f"Policy invariant {inv_name!r} failed",
                inv_name,
            )

    # 7. Deterministic unsupported claims & narrative sentence count
    unsupp = deterministic_unsupported_claims(
        eval_case.ground_truth.narrative,
        eval_case.packet_text,
        eval_case.packet_structured,
    )
    if not unsupp["sentence_count_valid"]:
        _add(
            "narrative_sentence_count",
            "ground_truth.narrative",
            f"Narrative sentence count {unsupp['sentence_count']} outside [4, 8]",
            str(unsupp["sentence_count"]),
        )
    if float(unsupp["unsupported_claims_rate"]) > 0.0:
        tokens = [f"{c['type']}:{c['token']}" for c in unsupp["unsupported_claims"][:5]]
        _add(
            "unsupported_claims",
            "ground_truth.narrative",
            f"Narrative has {len(unsupp['unsupported_claims'])} unsupported claim(s): {', '.join(tokens)}",
            tokens[0] if tokens else "",
        )

    # 8. Screening hit alignment
    hits = eval_case.packet_structured.screening_hits
    findings = eval_case.ground_truth.screening
    if len(hits) != len(findings):
        _add(
            "screening_count_mismatch",
            "ground_truth.screening",
            f"Packet has {len(hits)} screening_hits vs {len(findings)} ground_truth.screening findings",
        )
    else:
        for h, f in zip(hits, findings):
            if h.hit_id != f.hit_id or h.listed_name != f.listed_name:
                _add(
                    "screening_alignment_mismatch",
                    "ground_truth.screening",
                    f"Hit ({h.hit_id}, {h.listed_name}) != finding ({f.hit_id}, {f.listed_name})",
                )

    # 9. verify_mrz / analyze_ocr_vs_tampering alignment
    mrz_lines = eval_case.packet_structured.identity_document.mrz_lines
    meta = eval_case.metadata or {}
    subcase = str(meta.get("subcase") or "").strip().lower()
    tampering_type = str(meta.get("tampering_type") or "").strip().lower()
    is_tampered_meta = (
        meta.get("is_tampered") is True
        or subcase == "tampering"
        or (bool(tampering_type) and tampering_type not in {"none", "null", "false"})
    )

    if mrz_lines:
        mrz_res = verify_mrz(mrz_lines)
        if mrz_res.format is None:
            _add(
                "mrz_invalid_format",
                "packet_structured.identity_document.mrz_lines",
                f"Unparseable MRZ lines: {'; '.join(mrz_res.errors)}",
            )
        else:
            viz_fields = _extract_viz_fields(ps)
            analysis = analyze_ocr_vs_tampering(mrz_lines, viz_fields=viz_fields, max_ocr_edits=2)
            cls = analysis["classification"]

            if cls == "suspected_tampering":
                if eval_case.ground_truth.identity.verified:
                    _add(
                        "mrz_tampering_gt_verified",
                        "ground_truth.identity.verified",
                        f"MRZ classified as suspected_tampering ({analysis['reason']}) but GT verified=True",
                    )
                if RequiredAction.DOCUMENT_AUTHENTICITY_REVIEW not in eval_case.ground_truth.required_actions:
                    _add(
                        "mrz_tampering_missing_action",
                        "ground_truth.required_actions",
                        "MRZ classified as suspected_tampering but missing document_authenticity_review",
                    )
            elif cls == "clean":
                if eval_case.ground_truth.identity.fields.document_number.status == FieldStatus.UNREADABLE:
                    _add(
                        "mrz_clean_doc_unreadable",
                        "ground_truth.identity.fields.document_number",
                        "MRZ is clean/valid yet GT marks document_number unreadable",
                    )

            if subcase == "benign_ocr_noise" and cls != "benign_ocr_noise":
                _add(
                    "mrz_benign_ocr_mismatch",
                    "packet_structured.identity_document.mrz_lines",
                    f"subcase=benign_ocr_noise expected benign_ocr_noise, got {cls} ({analysis['reason']})",
                    cls,
                )
            if is_tampered_meta and cls != "suspected_tampering":
                _add(
                    "mrz_tampered_meta_mismatch",
                    "packet_structured.identity_document.mrz_lines",
                    f"Metadata indicates tampering but analyze_ocr_vs_tampering got {cls} ({analysis['reason']})",
                    cls,
                )
    elif is_tampered_meta:
        _add(
            "mrz_missing_for_tampered",
            "packet_structured.identity_document.mrz_lines",
            "Metadata indicates tampering but mrz_lines is empty",
        )

    return violations


# ---------------------------------------------------------------------------
# Corpus & SFT scanners
# ---------------------------------------------------------------------------


def _scan_corpus_record(rec: dict[str, Any], idx: int) -> list[dict[str, Any]]:
    violations: list[dict[str, Any]] = []
    rec_id = str(rec.get("doc_id") or f"row_{idx}")

    def _add(cat: str, field: str, detail: str, match: str = "") -> None:
        violations.append({
            "record_index": idx,
            "record_id": rec_id,
            "mode": "corpus",
            "category": cat,
            "field": field,
            "match": match,
            "detail": detail,
        })

    doc_id = rec.get("doc_id")
    if not isinstance(doc_id, str) or not doc_id.strip():
        _add("corpus_missing_doc_id", "doc_id", "doc_id must be a non-empty string")

    text = rec.get("text")
    if not isinstance(text, str) or not text.strip():
        _add("corpus_empty_text", "text", "text must be a non-empty string")

    # Full-record PII / real-entity scan
    for fpath, s in _iter_string_fields(rec):
        for v in scan_text_for_pii(s, fpath):
            _add(v["category"], v["field"], v["detail"], v["match"])

    # Zero-spoiler scan on user-facing corpus text
    if isinstance(rec.get("user_prompt"), str) and rec["user_prompt"].strip():
        for v in scan_text_for_spoilers(rec["user_prompt"], "user_prompt"):
            _add(v["category"], v["field"], v["detail"], v["match"])
    elif isinstance(text, str) and text.strip():
        for v in scan_text_for_spoilers(text, "text"):
            _add(v["category"], v["field"], v["detail"], v["match"])

    return violations


def _scan_sft_record(rec: dict[str, Any], idx: int) -> list[dict[str, Any]]:
    violations: list[dict[str, Any]] = []
    rec_id = str(rec.get("doc_id") or rec.get("case_id") or rec.get("id") or f"row_{idx}")

    def _add(cat: str, field: str, detail: str, match: str = "") -> None:
        violations.append({
            "record_index": idx,
            "record_id": rec_id,
            "mode": "sft",
            "category": cat,
            "field": field,
            "match": match,
            "detail": detail,
        })

    messages = rec.get("messages")
    if not isinstance(messages, list) or not messages:
        _add("sft_invalid_messages", "messages", "messages must be a non-empty list")
        return violations

    roles_seen: list[str] = []
    allowed_roles = {"system", "user", "assistant", "tool"}
    for m_idx, msg in enumerate(messages):
        if not isinstance(msg, dict):
            _add("sft_invalid_message_item", f"messages[{m_idx}]", "Message turn must be a dict")
            continue
        role = msg.get("role")
        content = msg.get("content")
        if role not in allowed_roles:
            _add("sft_invalid_role", f"messages[{m_idx}].role", f"Invalid role {role!r}", str(role))
        else:
            roles_seen.append(str(role))
        if not isinstance(content, str) or not content.strip():
            _add("sft_empty_content", f"messages[{m_idx}].content", "Message content must be non-empty string")
        elif role == "user":
            for v in scan_text_for_spoilers(content, f"messages[{m_idx}].content"):
                _add(v["category"], v["field"], v["detail"], v["match"])

    if "user" not in roles_seen or "assistant" not in roles_seen:
        _add(
            "sft_missing_chat_turns",
            "messages",
            f"SFT conversation must contain user and assistant turns (got {roles_seen})",
        )
    elif roles_seen.index("user") > len(roles_seen) - 1 - roles_seen[::-1].index("assistant"):
        _add(
            "sft_turn_order",
            "messages",
            f"assistant turn must follow a user turn (got {roles_seen})",
        )

    # Full-record PII / real-entity scan
    for fpath, s in _iter_string_fields(rec):
        for v in scan_text_for_pii(s, fpath):
            _add(v["category"], v["field"], v["detail"], v["match"])

    return violations


def _scan_prompt_payload(
    prompt: Any,
    *,
    mode: str,
    idx: int,
    rec_id: str,
    field_name: str,
) -> list[dict[str, Any]]:
    violations: list[dict[str, Any]] = []

    def _add(cat: str, field: str, detail: str, match: str = "") -> None:
        violations.append({
            "record_index": idx,
            "record_id": rec_id,
            "mode": mode,
            "category": cat,
            "field": field,
            "match": match,
            "detail": detail,
        })

    if isinstance(prompt, str):
        if not prompt.strip():
            _add(f"{mode}_empty_prompt", field_name, "Prompt string must be non-empty")
        else:
            for v in scan_text_for_spoilers(prompt, field_name):
                _add(v["category"], v["field"], v["detail"], v["match"])
    elif isinstance(prompt, list) and prompt:
        allowed_roles = {"system", "user", "assistant", "tool"}
        for m_idx, msg in enumerate(prompt):
            if not isinstance(msg, dict):
                _add(f"{mode}_invalid_message_item", f"{field_name}[{m_idx}]", "Message turn must be a dict")
                continue
            role = msg.get("role")
            content = msg.get("content")
            if role not in allowed_roles:
                _add(f"{mode}_invalid_role", f"{field_name}[{m_idx}].role", f"Invalid role {role!r}", str(role))
            if not isinstance(content, str) or not content.strip():
                _add(f"{mode}_empty_content", f"{field_name}[{m_idx}].content", "Message content must be non-empty string")
            elif role == "user":
                for v in scan_text_for_spoilers(content, f"{field_name}[{m_idx}].content"):
                    _add(v["category"], v["field"], v["detail"], v["match"])
    else:
        _add(f"{mode}_invalid_prompt", field_name, "Prompt must be a non-empty string or chat message list")
    return violations


def _scan_grpo_record(rec: dict[str, Any], idx: int) -> list[dict[str, Any]]:
    rec_id = str(rec.get("case_id") or rec.get("doc_id") or rec.get("id") or f"row_{idx}")
    violations = _scan_prompt_payload(
        rec.get("prompt"), mode="grpo", idx=idx, rec_id=rec_id, field_name="prompt"
    )
    for fpath, s in _iter_string_fields(rec):
        for v in scan_text_for_pii(s, fpath):
            violations.append({
                "record_index": idx,
                "record_id": rec_id,
                "mode": "grpo",
                "category": v["category"],
                "field": v["field"],
                "match": v["match"],
                "detail": v["detail"],
            })
    return violations


def _scan_dpo_record(rec: dict[str, Any], idx: int) -> list[dict[str, Any]]:
    rec_id = str(rec.get("case_id") or rec.get("doc_id") or rec.get("id") or f"row_{idx}")
    violations = _scan_prompt_payload(
        rec.get("prompt"), mode="dpo", idx=idx, rec_id=rec_id, field_name="prompt"
    )
    for side in ("chosen", "rejected"):
        val = rec.get(side)
        ok_side = (isinstance(val, str) and bool(val.strip())) or (isinstance(val, list) and len(val) > 0)
        if not ok_side:
            violations.append({
                "record_index": idx,
                "record_id": rec_id,
                "mode": "dpo",
                "category": f"dpo_invalid_{side}",
                "field": side,
                "match": "",
                "detail": f"DPO {side} must be a non-empty string or message list",
            })
    for fpath, s in _iter_string_fields(rec):
        for v in scan_text_for_pii(s, fpath):
            violations.append({
                "record_index": idx,
                "record_id": rec_id,
                "mode": "dpo",
                "category": v["category"],
                "field": v["field"],
                "match": v["match"],
                "detail": v["detail"],
            })
    return violations


# ---------------------------------------------------------------------------
# Optional eval-overlap check when --eval-path is supplied
# ---------------------------------------------------------------------------


def _norm_ws(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def _norm_doc(s: str) -> str:
    return re.sub(r"[^A-Z0-9]+", "", s.upper())


def _packet_sha256(text: str) -> str:
    return hashlib.sha256(_norm_ws(text).encode("utf-8")).hexdigest()


def _load_eval_index(eval_path: Path) -> dict[str, Any]:
    hashes: dict[str, str] = {}
    names: dict[str, str] = {}
    docs: dict[str, str] = {}
    listed: dict[str, str] = {}
    eval_ids: set[str] = set()

    with eval_path.open("r", encoding="utf-8") as fh:
        for idx, line in enumerate(fh):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            eid = str(obj.get("case_id") or f"eval_{idx}")
            eval_ids.add(eid)
            pt = str(obj.get("packet_text") or "")
            if pt.strip():
                hashes.setdefault(_packet_sha256(pt), eid)
            ps = obj.get("packet_structured") or {}
            app = ps.get("applicant") or {}
            nm = _norm_ws(str(app.get("full_name") or ""))
            if nm:
                names.setdefault(nm, eid)
            idoc = ps.get("identity_document") or {}
            dn = _norm_doc(str(idoc.get("document_number") or ""))
            if dn and str(idoc.get("document_number") or "").upper() not in FORBIDDEN_SHARED_DOC_PLACEHOLDERS:
                docs.setdefault(dn, eid)
            for h in ps.get("screening_hits") or []:
                if isinstance(h, dict):
                    ln = _norm_ws(str(h.get("listed_name") or ""))
                    if ln:
                        listed.setdefault(ln, eid)

    return {
        "eval_ids": eval_ids,
        "hashes": hashes,
        "names": names,
        "docs": docs,
        "listed": listed,
    }


def _check_eval_overlap(
    rec: dict[str, Any],
    idx: int,
    eval_index: dict[str, Any],
) -> list[dict[str, Any]]:
    # Skip self-comparison when scanning eval_cases.jsonl itself.
    rec_id = str(rec.get("case_id") or rec.get("doc_id") or f"row_{idx}")
    if rec.get("split") == "eval" and rec_id in eval_index["eval_ids"]:
        return []

    violations: list[dict[str, Any]] = []

    def _add(cat: str, field: str, eval_id: str, val: str) -> None:
        violations.append({
            "record_index": idx,
            "record_id": rec_id,
            "mode": detect_record_mode(rec),
            "category": cat,
            "field": field,
            "match": val,
            "detail": f"Overlaps eval record {eval_id}",
        })

    pt = str(rec.get("packet_text") or rec.get("text") or "")
    if pt.strip():
        h = _packet_sha256(pt)
        if h in eval_index["hashes"]:
            _add("eval_packet_hash_overlap", "packet_text", eval_index["hashes"][h], h)

    ps = rec.get("packet_structured")
    if isinstance(ps, dict):
        app = ps.get("applicant") or {}
        nm = _norm_ws(str(app.get("full_name") or ""))
        if nm and nm in eval_index["names"]:
            _add("eval_applicant_name_overlap", "packet_structured.applicant.full_name", eval_index["names"][nm], nm)

        idoc = ps.get("identity_document") or {}
        dn = _norm_doc(str(idoc.get("document_number") or ""))
        if dn and dn in eval_index["docs"]:
            _add("eval_document_number_overlap", "packet_structured.identity_document.document_number", eval_index["docs"][dn], dn)

        for h_idx, hit in enumerate(ps.get("screening_hits") or []):
            if isinstance(hit, dict):
                ln = _norm_ws(str(hit.get("listed_name") or ""))
                if ln and ln in eval_index["listed"]:
                    _add(
                        "eval_screening_name_overlap",
                        f"packet_structured.screening_hits[{h_idx}].listed_name",
                        eval_index["listed"][ln],
                        ln,
                    )

    return violations


# ---------------------------------------------------------------------------
# Mode auto-detection & public API
# ---------------------------------------------------------------------------


def detect_record_mode(record: dict[str, Any]) -> str:
    """Auto-detect record mode: ``eval_case``, ``sft``, ``dpo``, ``grpo``, ``corpus``, or ``unknown``."""
    if not isinstance(record, dict):
        return "unknown"
    if "packet_structured" in record and "ground_truth" in record:
        return "eval_case"
    if isinstance(record.get("messages"), list):
        return "sft"
    if "chosen" in record and "rejected" in record:
        return "dpo"
    if "prompt" in record:
        return "grpo"
    if "doc_id" in record and "text" in record:
        return "corpus"
    return "unknown"


def scan_records(
    records: list[dict[str, Any]],
    *,
    mode: str = "auto",
    eval_path: Path | None = None,
    schema_path: Path = DEFAULT_SCHEMA_PATH,
) -> dict[str, Any]:
    """Scan in-memory JSONL records and return a structured audit report dict."""
    if mode not in VALID_MODES:
        raise ValueError(f"Unsupported mode {mode!r}; expected one of {sorted(VALID_MODES)}")

    eval_index = _load_eval_index(Path(eval_path)) if eval_path is not None else None

    detected_modes: Counter[str] = Counter()
    violation_counts: Counter[str] = Counter()
    sample_violations: list[dict[str, Any]] = []
    failing_records: set[int] = set()

    if not records:
        violation_counts["empty_input"] += 1
        sample_violations.append({
            "record_index": -1,
            "record_id": "<none>",
            "mode": mode,
            "category": "empty_input",
            "field": "<root>",
            "match": "",
            "detail": "Input contains 0 records",
        })

    for idx, rec in enumerate(records):
        rec_mode = detect_record_mode(rec) if mode == "auto" else mode
        detected_modes[rec_mode] += 1

        if rec_mode == "eval_case":
            rec_violations = _scan_eval_case_record(rec, idx, schema_path=schema_path)
        elif rec_mode == "corpus":
            rec_violations = _scan_corpus_record(rec, idx)
        elif rec_mode == "sft":
            rec_violations = _scan_sft_record(rec, idx)
        elif rec_mode == "dpo":
            rec_violations = _scan_dpo_record(rec, idx)
        elif rec_mode == "grpo":
            rec_violations = _scan_grpo_record(rec, idx)
        else:
            rec_violations = [{
                "record_index": idx,
                "record_id": str(rec.get("case_id") or rec.get("doc_id") or f"row_{idx}") if isinstance(rec, dict) else f"row_{idx}",
                "mode": rec_mode,
                "category": "unknown_record_mode",
                "field": "<root>",
                "match": "",
                "detail": "Could not detect eval_case, corpus, sft, dpo, or grpo record structure",
            }]

        if eval_index is not None and isinstance(rec, dict):
            rec_violations.extend(_check_eval_overlap(rec, idx, eval_index))

        if rec_violations:
            failing_records.add(idx)
            for v in rec_violations:
                violation_counts[v["category"]] += 1
                if len(sample_violations) < MAX_SAMPLE_VIOLATIONS:
                    sample_violations.append(v)

    total_violations = sum(violation_counts.values())
    passed = total_violations == 0 and len(records) > 0

    return {
        "passed": passed,
        "mode_requested": mode,
        "detected_modes": dict(sorted(detected_modes.items())),
        "total_records": len(records),
        "failing_record_count": len(failing_records),
        "total_violations": total_violations,
        "violation_counts": dict(sorted(violation_counts.items())),
        "sample_violations": sample_violations,
    }


def load_jsonl_records(input_path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with Path(input_path).open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            stripped = raw.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_no} of {input_path}: {exc}") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"Line {line_no} of {input_path} must be a JSON object")
            records.append(obj)
    return records


def scan_jsonl(
    input_path: Path,
    *,
    mode: str = "auto",
    eval_path: Path | None = None,
    schema_path: Path = DEFAULT_SCHEMA_PATH,
) -> dict[str, Any]:
    """Load a JSONL file and run ``scan_records`` on it."""
    records = load_jsonl_records(input_path)
    report = scan_records(
        records,
        mode=mode,
        eval_path=eval_path,
        schema_path=schema_path,
    )
    report["input_path"] = str(input_path)
    if eval_path is not None:
        report["eval_path"] = str(eval_path)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Scan synthetic KYC JSONL datasets for PII, real entities, spoilers, and invariants."
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Path to input JSONL file (eval_case, corpus, or sft).",
    )
    parser.add_argument(
        "--mode",
        choices=sorted(VALID_MODES),
        default="auto",
        help="Scan mode (default: auto).",
    )
    parser.add_argument(
        "--eval-path",
        type=Path,
        default=None,
        help="Optional eval JSONL path to check entity/hash overlap (e.g. data/eval/eval_cases.jsonl).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional output path to write the JSON scan report.",
    )
    args = parser.parse_args(argv)

    eval_path = args.eval_path
    if (
        eval_path is not None
        and args.input.exists()
        and eval_path.exists()
        and args.input.resolve() == eval_path.resolve()
    ):
        eval_path = None

    report = scan_jsonl(
        args.input,
        mode=args.mode,
        eval_path=eval_path,
    )
    text = json.dumps(report, indent=2)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
