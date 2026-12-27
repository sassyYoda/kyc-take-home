"""Exact ICAO Doc 9303 (8th Edition) MRZ generator, verifier, and OCR-vs-tampering analyzer.

Covers:
- Part 3 §4.9: 7-3-1 weighted modulo-10 check digit algorithm
- Part 4: TD3 passports (2 x 44 chars)
- Part 5: TD1 ID cards / residence permits (3 x 30 chars, incl. extended doc numbers)
- Part 6: TD2 official travel documents (2 x 36 chars, incl. extended doc numbers)

Uses only synthetic data; zero real personal records.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

_WEIGHTS = (7, 3, 1)
_VALID_MRZ_RE = re.compile(r"^[A-Z0-9<]+$")

# Standard OCR-B confusion groups used to distinguish benign OCR noise from tampering.
OCR_CONFUSIONS: dict[str, str] = {
    "0": "OQ",
    "O": "0Q",
    "Q": "0O",
    "1": "IL",
    "I": "1L",
    "L": "1I",
    "5": "S",
    "S": "5",
    "8": "B",
    "B": "8",
    "2": "Z",
    "Z": "2",
    "6": "G",
    "G": "6",
}


def mrz_char_value(ch: str) -> int:
    """Return the ICAO 9303 numeric value for a single MRZ character."""
    if ch == "<":
        return 0
    if "0" <= ch <= "9":
        return ord(ch) - 48
    if "A" <= ch <= "Z":
        return ord(ch) - 55
    raise ValueError(f"Invalid MRZ character: {ch!r}")


def mrz_check_digit(s: str) -> str:
    """Compute the ICAO Doc 9303 7-3-1 weighted modulo-10 check digit for `s`."""
    total = sum(mrz_char_value(ch) * _WEIGHTS[i % 3] for i, ch in enumerate(s))
    return str(total % 10)


def _clean_mrz_text(text: str) -> str:
    """Normalize arbitrary Latin text to ICAO MRZ alphabet (A-Z, 0-9, <)."""
    upper = text.upper().replace("'", "").replace("’", "")
    # Replace common separators with filler '<'
    upper = re.sub(r"[\s\-]+", "<", upper)
    # Strip any remaining unsupported characters
    upper = re.sub(r"[^A-Z0-9<]", "", upper)
    upper = re.sub(r"<+", "<", upper).strip("<")
    return upper


def _encode_mrz_name(surname: str, given_names: str, width: int) -> str:
    """Format PRIMARY<<SECONDARY<PARTS<<<... truncated cleanly to `width`."""
    primary = _clean_mrz_text(surname)
    secondary = _clean_mrz_text(given_names)
    if secondary:
        raw = f"{primary}<<{secondary}"
    else:
        raw = primary
    return raw[:width].ljust(width, "<")


def _parse_mrz_name(raw_name: str) -> tuple[str, str]:
    """Split an MRZ name field into (surname, given_names)."""
    stripped = raw_name.rstrip("<")
    if "<<" in stripped:
        primary, secondary = stripped.split("<<", 1)
    else:
        primary, secondary = stripped, ""
    surname = primary.replace("<", " ").strip()
    given = re.sub(r"<+", " ", secondary).strip()
    return surname, given


def generate_td3(
    issuing_state: str,
    surname: str,
    given_names: str,
    doc_number: str,
    nationality: str,
    dob_yymmdd: str,
    sex: str,
    expiry_yymmdd: str,
    optional_data: str = "",
    doc_code: str = "P<",
) -> tuple[str, str]:
    """Generate a valid ICAO Doc 9303 Part 4 TD3 passport MRZ (2 x 44 chars)."""
    code = doc_code.upper().ljust(2, "<")[:2]
    state = issuing_state.upper().ljust(3, "<")[:3]
    nat = nationality.upper().ljust(3, "<")[:3]
    sex_ch = sex.upper()[:1] if sex and sex.upper()[:1] in {"M", "F", "<"} else "<"
    doc = _clean_mrz_text(doc_number).replace("<", "")[:9].ljust(9, "<")
    doc_cd = mrz_check_digit(doc)
    dob = dob_yymmdd[:6].ljust(6, "<")
    dob_cd = mrz_check_digit(dob)
    exp = expiry_yymmdd[:6].ljust(6, "<")
    exp_cd = mrz_check_digit(exp)
    opt = _clean_mrz_text(optional_data).replace("<", "")[:14].ljust(14, "<")
    opt_cd = mrz_check_digit(opt)

    line1 = f"{code}{state}{_encode_mrz_name(surname, given_names, 39)}"
    composite_input = f"{doc}{doc_cd}{dob}{dob_cd}{exp}{exp_cd}{opt}{opt_cd}"
    comp_cd = mrz_check_digit(composite_input)
    line2 = f"{doc}{doc_cd}{nat}{dob}{dob_cd}{sex_ch}{exp}{exp_cd}{opt}{opt_cd}{comp_cd}"
    assert len(line1) == 44 and len(line2) == 44
    return line1, line2


def generate_td1(
    issuing_state: str,
    surname: str,
    given_names: str,
    doc_number: str,
    nationality: str,
    dob_yymmdd: str,
    sex: str,
    expiry_yymmdd: str,
    optional_data_1: str = "",
    optional_data_2: str = "",
    doc_code: str = "I<",
) -> tuple[str, str, str]:
    """Generate a valid ICAO Doc 9303 Part 5 TD1 ID card MRZ (3 x 30 chars)."""
    code = doc_code.upper().ljust(2, "<")[:2]
    state = issuing_state.upper().ljust(3, "<")[:3]
    nat = nationality.upper().ljust(3, "<")[:3]
    sex_ch = sex.upper()[:1] if sex and sex.upper()[:1] in {"M", "F", "<"} else "<"

    clean_doc = _clean_mrz_text(doc_number).replace("<", "")
    if len(clean_doc) <= 9:
        doc_field = clean_doc.ljust(9, "<")
        doc_cd = mrz_check_digit(doc_field)
        opt1 = _clean_mrz_text(optional_data_1)[:15].ljust(15, "<")
    else:
        doc_field = clean_doc[:9]
        overflow = clean_doc[9:]
        full_cd = mrz_check_digit(clean_doc)
        doc_cd = "<"
        prefix = f"{overflow}{full_cd}<"
        if len(prefix) > 15:
            raise ValueError(f"Extended TD1 document number too long: {clean_doc!r}")
        opt1 = (prefix + _clean_mrz_text(optional_data_1)).ljust(15, "<")[:15]

    dob = dob_yymmdd[:6].ljust(6, "<")
    dob_cd = mrz_check_digit(dob)
    exp = expiry_yymmdd[:6].ljust(6, "<")
    exp_cd = mrz_check_digit(exp)
    opt2 = _clean_mrz_text(optional_data_2)[:11].ljust(11, "<")

    line1 = f"{code}{state}{doc_field}{doc_cd}{opt1}"
    composite_input = f"{line1[5:30]}{dob}{dob_cd}{exp}{exp_cd}{opt2}"
    comp_cd = mrz_check_digit(composite_input)
    line2 = f"{dob}{dob_cd}{sex_ch}{exp}{exp_cd}{nat}{opt2}{comp_cd}"
    line3 = _encode_mrz_name(surname, given_names, 30)
    assert len(line1) == 30 and len(line2) == 30 and len(line3) == 30
    return line1, line2, line3


def generate_td2(
    issuing_state: str,
    surname: str,
    given_names: str,
    doc_number: str,
    nationality: str,
    dob_yymmdd: str,
    sex: str,
    expiry_yymmdd: str,
    optional_data: str = "",
    doc_code: str = "I<",
) -> tuple[str, str]:
    """Generate a valid ICAO Doc 9303 Part 6 TD2 MRZ (2 x 36 chars)."""
    code = doc_code.upper().ljust(2, "<")[:2]
    state = issuing_state.upper().ljust(3, "<")[:3]
    nat = nationality.upper().ljust(3, "<")[:3]
    sex_ch = sex.upper()[:1] if sex and sex.upper()[:1] in {"M", "F", "<"} else "<"

    clean_doc = _clean_mrz_text(doc_number).replace("<", "")
    if len(clean_doc) <= 9:
        doc_field = clean_doc.ljust(9, "<")
        doc_cd = mrz_check_digit(doc_field)
        opt = _clean_mrz_text(optional_data)[:7].ljust(7, "<")
    else:
        doc_field = clean_doc[:9]
        overflow = clean_doc[9:]
        full_cd = mrz_check_digit(clean_doc)
        doc_cd = "<"
        prefix = f"{overflow}{full_cd}<"
        if len(prefix) > 7:
            raise ValueError(f"Extended TD2 document number too long: {clean_doc!r}")
        opt = (prefix + _clean_mrz_text(optional_data)).ljust(7, "<")[:7]

    dob = dob_yymmdd[:6].ljust(6, "<")
    dob_cd = mrz_check_digit(dob)
    exp = expiry_yymmdd[:6].ljust(6, "<")
    exp_cd = mrz_check_digit(exp)

    line1 = f"{code}{state}{_encode_mrz_name(surname, given_names, 31)}"
    composite_input = f"{doc_field}{doc_cd}{dob}{dob_cd}{exp}{exp_cd}{opt}"
    comp_cd = mrz_check_digit(composite_input)
    line2 = f"{doc_field}{doc_cd}{nat}{dob}{dob_cd}{sex_ch}{exp}{exp_cd}{opt}{comp_cd}"
    assert len(line1) == 36 and len(line2) == 36
    return line1, line2


@dataclass
class MRZVerificationResult:
    """Result of verifying an ICAO Doc 9303 MRZ (TD1, TD2, or TD3)."""

    format: str | None
    valid: bool
    checks: dict[str, bool] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    fields: dict[str, str] = field(default_factory=dict)


def _check_extended_doc_number(
    base_doc: str, doc_cd: str, opt_field: str
) -> tuple[str, bool, str | None]:
    """Handle TD1/TD2 extended document number rule when check digit char is '<'."""
    if doc_cd != "<":
        expected = mrz_check_digit(base_doc)
        return base_doc.rstrip("<"), doc_cd == expected, None if doc_cd == expected else f"doc_number check digit expected {expected}, got {doc_cd}"
    first_seg = opt_field.split("<", 1)[0]
    if len(first_seg) < 2:
        return base_doc.rstrip("<"), False, "extended doc_number overflow missing check digit"
    overflow, actual_cd = first_seg[:-1], first_seg[-1]
    full_doc = base_doc + overflow
    expected = mrz_check_digit(full_doc)
    ok = actual_cd == expected
    return full_doc, ok, None if ok else f"extended doc_number check digit expected {expected}, got {actual_cd}"


def verify_mrz(lines: list[str]) -> MRZVerificationResult:
    """Verify TD1, TD2, or TD3 MRZ lines against ICAO Doc 9303 rules."""
    cleaned = [line.strip().upper() for line in lines if line.strip()]
    if not cleaned:
        return MRZVerificationResult(format=None, valid=False, errors=["empty MRZ"])

    for idx, ln in enumerate(cleaned):
        if not _VALID_MRZ_RE.match(ln):
            return MRZVerificationResult(
                format=None,
                valid=False,
                errors=[f"line {idx + 1} contains invalid MRZ characters"],
            )

    if len(cleaned) == 2 and all(len(ln) == 44 for ln in cleaned):
        return _verify_td3(cleaned[0], cleaned[1])
    if len(cleaned) == 3 and all(len(ln) == 30 for ln in cleaned):
        return _verify_td1(cleaned[0], cleaned[1], cleaned[2])
    if len(cleaned) == 2 and all(len(ln) == 36 for ln in cleaned):
        return _verify_td2(cleaned[0], cleaned[1])

    shape = [len(ln) for ln in cleaned]
    return MRZVerificationResult(
        format=None,
        valid=False,
        errors=[f"unsupported MRZ line shape: {shape} (expected [44,44], [30,30,30], or [36,36])"],
    )


def _verify_td3(l1: str, l2: str) -> MRZVerificationResult:
    checks: dict[str, bool] = {}
    errors: list[str] = []

    doc, doc_cd = l2[0:9], l2[9]
    nat = l2[10:13]
    dob, dob_cd = l2[13:19], l2[19]
    sex = l2[20]
    exp, exp_cd = l2[21:27], l2[27]
    opt, opt_cd = l2[28:42], l2[42]
    comp_cd = l2[43]

    for label, value, actual in [
        ("doc_number", doc, doc_cd),
        ("dob", dob, dob_cd),
        ("expiry", exp, exp_cd),
    ]:
        expected = mrz_check_digit(value)
        ok = actual == expected
        checks[label] = ok
        if not ok:
            errors.append(f"{label} check digit expected {expected}, got {actual}")

    # ICAO 9303 Part 4 edge case: empty optional data allows '0' or '<' at pos 43.
    if opt == "<" * 14:
        opt_ok = opt_cd in {"0", "<"}
        checks["optional_data"] = opt_ok
        if not opt_ok:
            errors.append(f"optional_data check digit expected '0' or '<', got {opt_cd}")
    else:
        expected_opt = mrz_check_digit(opt)
        opt_ok = opt_cd == expected_opt
        checks["optional_data"] = opt_ok
        if not opt_ok:
            errors.append(f"optional_data check digit expected {expected_opt}, got {opt_cd}")

    comp_input = l2[0:10] + l2[13:20] + l2[21:43]
    expected_comp = mrz_check_digit(comp_input)
    comp_ok = comp_cd == expected_comp
    checks["composite"] = comp_ok
    if not comp_ok:
        errors.append(f"composite check digit expected {expected_comp}, got {comp_cd}")

    surname, given = _parse_mrz_name(l1[5:44])
    return MRZVerificationResult(
        format="TD3",
        valid=all(checks.values()),
        checks=checks,
        errors=errors,
        fields={
            "doc_type": l1[0:2].rstrip("<"),
            "issuing_state": l1[2:5].rstrip("<"),
            "surname": surname,
            "given_names": given,
            "doc_number": doc.rstrip("<"),
            "nationality": nat.rstrip("<"),
            "dob_yymmdd": dob,
            "sex": sex,
            "expiry_yymmdd": exp,
            "optional_data": opt.rstrip("<"),
        },
    )


def _verify_td1(l1: str, l2: str, l3: str) -> MRZVerificationResult:
    checks: dict[str, bool] = {}
    errors: list[str] = []

    doc_raw, doc_cd, opt1 = l1[5:14], l1[14], l1[15:30]
    full_doc, doc_ok, doc_err = _check_extended_doc_number(doc_raw, doc_cd, opt1)
    checks["doc_number"] = doc_ok
    if doc_err:
        errors.append(doc_err)

    dob, dob_cd = l2[0:6], l2[6]
    sex = l2[7]
    exp, exp_cd = l2[8:14], l2[14]
    nat = l2[15:18]
    opt2 = l2[18:29]
    comp_cd = l2[29]

    for label, value, actual in [("dob", dob, dob_cd), ("expiry", exp, exp_cd)]:
        expected = mrz_check_digit(value)
        ok = actual == expected
        checks[label] = ok
        if not ok:
            errors.append(f"{label} check digit expected {expected}, got {actual}")

    comp_input = l1[5:30] + l2[0:7] + l2[8:15] + l2[18:29]
    expected_comp = mrz_check_digit(comp_input)
    comp_ok = comp_cd == expected_comp
    checks["composite"] = comp_ok
    if not comp_ok:
        errors.append(f"composite check digit expected {expected_comp}, got {comp_cd}")

    surname, given = _parse_mrz_name(l3[0:30])
    return MRZVerificationResult(
        format="TD1",
        valid=all(checks.values()),
        checks=checks,
        errors=errors,
        fields={
            "doc_type": l1[0:2].rstrip("<"),
            "issuing_state": l1[2:5].rstrip("<"),
            "surname": surname,
            "given_names": given,
            "doc_number": full_doc,
            "nationality": nat.rstrip("<"),
            "dob_yymmdd": dob,
            "sex": sex,
            "expiry_yymmdd": exp,
            "optional_data_1": opt1.rstrip("<"),
            "optional_data_2": opt2.rstrip("<"),
        },
    )


def _verify_td2(l1: str, l2: str) -> MRZVerificationResult:
    checks: dict[str, bool] = {}
    errors: list[str] = []

    doc_raw, doc_cd = l2[0:9], l2[9]
    nat = l2[10:13]
    dob, dob_cd = l2[13:19], l2[19]
    sex = l2[20]
    exp, exp_cd = l2[21:27], l2[27]
    opt = l2[28:35]
    comp_cd = l2[35]

    full_doc, doc_ok, doc_err = _check_extended_doc_number(doc_raw, doc_cd, opt)
    checks["doc_number"] = doc_ok
    if doc_err:
        errors.append(doc_err)

    for label, value, actual in [("dob", dob, dob_cd), ("expiry", exp, exp_cd)]:
        expected = mrz_check_digit(value)
        ok = actual == expected
        checks[label] = ok
        if not ok:
            errors.append(f"{label} check digit expected {expected}, got {actual}")

    comp_input = l2[0:10] + l2[13:20] + l2[21:35]
    expected_comp = mrz_check_digit(comp_input)
    comp_ok = comp_cd == expected_comp
    checks["composite"] = comp_ok
    if not comp_ok:
        errors.append(f"composite check digit expected {expected_comp}, got {comp_cd}")

    surname, given = _parse_mrz_name(l1[5:36])
    return MRZVerificationResult(
        format="TD2",
        valid=all(checks.values()),
        checks=checks,
        errors=errors,
        fields={
            "doc_type": l1[0:2].rstrip("<"),
            "issuing_state": l1[2:5].rstrip("<"),
            "surname": surname,
            "given_names": given,
            "doc_number": full_doc,
            "nationality": nat.rstrip("<"),
            "dob_yymmdd": dob,
            "sex": sex,
            "expiry_yymmdd": exp,
            "optional_data": opt.rstrip("<"),
        },
    )


def _normalize_yymmdd(date_str: str) -> str:
    """Convert YYYY-MM-DD or YYMMDD to YYMMDD for comparison."""
    digits = re.sub(r"[^0-9]", "", date_str)
    if len(digits) == 8:
        return digits[2:]
    return digits[:6]


def _viz_matches(parsed_fields: dict[str, str], viz_fields: dict[str, Any]) -> tuple[bool, list[str]]:
    """Check agreement between parsed MRZ fields and VIZ fields."""
    mismatches: list[str] = []
    if "doc_number" in viz_fields and viz_fields["doc_number"]:
        viz_doc = _clean_mrz_text(str(viz_fields["doc_number"])).replace("<", "")
        if viz_doc != parsed_fields.get("doc_number", ""):
            mismatches.append(f"doc_number: VIZ={viz_doc} vs MRZ={parsed_fields.get('doc_number', '')}")
    if "dob" in viz_fields and viz_fields["dob"]:
        viz_dob = _normalize_yymmdd(str(viz_fields["dob"]))
        if viz_dob != parsed_fields.get("dob_yymmdd", ""):
            mismatches.append(f"dob: VIZ={viz_dob} vs MRZ={parsed_fields.get('dob_yymmdd', '')}")
    if "expiry" in viz_fields and viz_fields["expiry"]:
        viz_exp = _normalize_yymmdd(str(viz_fields["expiry"]))
        if viz_exp != parsed_fields.get("expiry_yymmdd", ""):
            mismatches.append(f"expiry: VIZ={viz_exp} vs MRZ={parsed_fields.get('expiry_yymmdd', '')}")
    if "nationality" in viz_fields and viz_fields["nationality"]:
        viz_nat = str(viz_fields["nationality"]).upper()[:3]
        if viz_nat != parsed_fields.get("nationality", ""):
            mismatches.append(f"nationality: VIZ={viz_nat} vs MRZ={parsed_fields.get('nationality', '')}")
    return len(mismatches) == 0, mismatches


def _generate_ocr_repairs(lines: list[str], max_edits: int = 2) -> list[tuple[list[str], list[str]]]:
    """Generate candidate lines repairing 1..max_edits standard OCR-B confusable characters."""
    candidates: list[tuple[list[str], list[str]]] = []
    positions: list[tuple[int, int, str]] = []
    for r, line in enumerate(lines):
        for c, ch in enumerate(line):
            if ch in OCR_CONFUSIONS:
                positions.append((r, c, ch))

    # Focus edits on lines carrying check digits (skip pure name lines for efficiency).
    target_rows = {1} if len(lines) == 2 else {0, 1}
    positions = [p for p in positions if p[0] in target_rows]

    # 1-edit candidates
    for r, c, ch in positions:
        for alt in OCR_CONFUSIONS[ch]:
            new_lines = list(lines)
            new_lines[r] = new_lines[r][:c] + alt + new_lines[r][c + 1 :]
            candidates.append((new_lines, [f"L{r + 1}[{c}]:{ch}->{alt}"]))

    # 2-edit candidates (only if requested)
    if max_edits >= 2 and len(positions) <= 45:
        for i in range(len(positions)):
            r1, c1, ch1 = positions[i]
            for j in range(i + 1, len(positions)):
                r2, c2, ch2 = positions[j]
                for alt1 in OCR_CONFUSIONS[ch1]:
                    for alt2 in OCR_CONFUSIONS[ch2]:
                        new_lines = list(lines)
                        s1 = list(new_lines[r1])
                        s1[c1] = alt1
                        new_lines[r1] = "".join(s1)
                        s2 = list(new_lines[r2])
                        s2[c2] = alt2
                        new_lines[r2] = "".join(s2)
                        candidates.append(
                            (new_lines, [f"L{r1 + 1}[{c1}]:{ch1}->{alt1}", f"L{r2 + 1}[{c2}]:{ch2}->{alt2}"])
                        )
    return candidates


def analyze_ocr_vs_tampering(
    lines: list[str],
    viz_fields: dict[str, Any] | None = None,
    max_ocr_edits: int = 2,
) -> dict[str, Any]:
    """Classify an MRZ + optional VIZ pair as clean, benign_ocr_noise, or suspected_tampering.

    Signals:
    - clean: MRZ check digits valid and VIZ matches MRZ.
    - benign_ocr_noise: MRZ check digits fail, OR 1-2 OCR-B confusable substitutions
      restore valid check digits that agree with VIZ.
    - suspected_tampering: valid MRZ contradicts VIZ (e.g., altered expiry/DOB on VIZ),
      or failed check digits cannot be repaired by <=2 OCR-B confusions to match VIZ.
    """
    viz = viz_fields or {}
    base_res = verify_mrz(lines)
    if base_res.format is None:
        return {
            "classification": "suspected_tampering",
            "mrz_valid": False,
            "viz_mismatches": [],
            "repaired_edits": [],
            "reason": "; ".join(base_res.errors),
        }

    if base_res.valid:
        viz_ok, mismatches = _viz_matches(base_res.fields, viz)
        if viz_ok:
            return {
                "classification": "clean",
                "mrz_valid": True,
                "viz_mismatches": [],
                "repaired_edits": [],
                "reason": "All MRZ check digits valid and consistent with VIZ.",
            }
        return {
            "classification": "suspected_tampering",
            "mrz_valid": True,
            "viz_mismatches": mismatches,
            "repaired_edits": [],
            "reason": "Valid MRZ contradicts VIZ fields: " + "; ".join(mismatches),
        }

    # Check if 1..max_ocr_edits OCR-B confusion repairs restore validity AND match VIZ.
    cleaned = [line.strip().upper() for line in lines if line.strip()]
    for repaired_lines, edits in _generate_ocr_repairs(cleaned, max_edits=max_ocr_edits):
        rep_res = verify_mrz(repaired_lines)
        if rep_res.valid:
            viz_ok, _ = _viz_matches(rep_res.fields, viz)
            if viz_ok:
                return {
                    "classification": "benign_ocr_noise",
                    "mrz_valid": False,
                    "viz_mismatches": [],
                    "repaired_edits": edits,
                    "reason": f"Check-digit failure repairable via {len(edits)} OCR-B confusion(s): {', '.join(edits)}.",
                }

    viz_ok, mismatches = _viz_matches(base_res.fields, viz)
    return {
        "classification": "suspected_tampering",
        "mrz_valid": False,
        "viz_mismatches": mismatches,
        "repaired_edits": [],
        "reason": (
            f"MRZ check-digit errors ({'; '.join(base_res.errors)}) are not repairable within "
            f"{max_ocr_edits} standard OCR-B confusion(s) matching VIZ."
        ),
    }
