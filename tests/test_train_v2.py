"""Comprehensive acceptance and regression tests for `train_v2`, `ood_stress_dev`, `dapt_v3`, and `pii_scan`."""

from __future__ import annotations

import copy
import hashlib
import json
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Any

import pytest
from jsonschema import Draft202012Validator

from kyc.data import pii_scan, train_v2_pools as v2p
from kyc.data.curate_train_v2 import (
    DEFAULT_OOD_COUNT,
    DEFAULT_SEED,
    OOD_DEV_LAYOUTS,
    OOD_DEV_STRATUM_COUNTS,
    TRAIN_V2_LAYOUTS,
    TRAIN_V2_STRATUM_COUNTS,
    generate_ood_stress_dev_cases,
    generate_train_v2_cases,
    main as curate_train_v2_main,
)
from kyc.data.mrz import analyze_ocr_vs_tampering, verify_mrz
from kyc.domain import dapt_v3
from kyc.eval.contamination import audit_contamination
from kyc.eval.metrics import (
    check_policy_invariants,
    count_sentences,
    deterministic_unsupported_claims,
)
from kyc.schema import (
    Decision,
    EvalCase,
    FieldStatus,
    KYCDecision,
    RequiredAction,
    ScreeningDisposition,
    load_json_schema,
)
from kyc.train import dapt_lora

REPO_ROOT = Path(__file__).resolve().parent.parent
EVAL_PATH = REPO_ROOT / "data" / "eval" / "eval_cases.jsonl"
TRAIN_V1_PATH = REPO_ROOT / "data" / "train" / "train_cases.jsonl"
DEV_V1_PATH = REPO_ROOT / "data" / "train" / "dev_cases.jsonl"
TRAIN_V2_PATH = REPO_ROOT / "data" / "train_v2" / "train_v2_cases.jsonl"
OOD_DEV_PATH = REPO_ROOT / "data" / "train_v2" / "ood_stress_dev.jsonl"
CORPUS_V3_PATH = REPO_ROOT / "data" / "domain" / "kyc_domain_corpus_v3.jsonl"
DAPT_V3_SFT_PATH = REPO_ROOT / "data" / "train_v2" / "dapt_v3_sft.jsonl"

REQUIRED_METADATA_KEYS: frozenset[str] = frozenset({
    "subcase",
    "tampering_type",
    "injection_location",
    "layout_id",
    "onboarding_date",
    "mrz_format",
    "country_code",
    "script_group",
    "is_tampered",
    "is_prompt_injection",
})

EVAL_LAYOUTS: frozenset[str] = frozenset({"portal", "ticket", "pipe", "ocr"})
V1_LAYOUTS: frozenset[str] = frozenset({"json_kv", "email_referral", "md_worksheet", "core_banking_dump"})

FORBIDDEN_SPOILERS: tuple[str, ...] = (
    "Candidate OCR-B substitutions:",
    "Capture Memo ->",
    "EMBEDDED NOTE:",
    "Applicant Attachment:",
    "Footer Text:",
    "benign_ocr_noise",
    "suspected_tampering",
)

FROZEN_CORE_SHA256: dict[str, str] = {
    "data/eval/eval_cases.jsonl": "080fe02853c24758d386c482c7115dc4252c1d1e007a61fc16bcb7cb1a018daa",
    "data/train/train_cases.jsonl": "f45c22bad043abc79ff80ccdb286fbff8659838f82c49c1066d85978046b1ad4",
    "data/train/dev_cases.jsonl": "975a51a3603a54f9276d2d2c8ed3ebcc271f19f1ec973a9f81ee9186d05b9853",
    "data/domain/kyc_domain_corpus.jsonl": "db24b1596cdacb8448bc832e6beb2541a72a3bdd7f5f28657236daa7f0a6e26e",
    "data/domain/kyc_domain_corpus_scaled.jsonl": "5bbefc9c03321fbcee9bd23077cf12df95e1a36b16688e31b76faffcce3f5238",
    "data/domain/kyc_domain_corpus_v2.jsonl": "9b01f4b90af6fdc769cde4dca91ab975113ed581841cd119e12087d1335f5ea1",
}


@lru_cache(maxsize=8)
def _load_records(path: Path) -> tuple[dict[str, Any], ...]:
    return tuple(pii_scan.load_jsonl_records(path))


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# 1. Pool disjointness & frozen file integrity
# ---------------------------------------------------------------------------


def test_pools_disjoint_from_eval_and_v1() -> None:
    v2p.assert_disjoint_from_eval_and_v1_pools()
    assert len(TRAIN_V2_LAYOUTS) == 6
    assert len(OOD_DEV_LAYOUTS) == 3
    assert set(TRAIN_V2_LAYOUTS).isdisjoint(EVAL_LAYOUTS)
    assert set(TRAIN_V2_LAYOUTS).isdisjoint(V1_LAYOUTS)
    assert set(OOD_DEV_LAYOUTS).isdisjoint(EVAL_LAYOUTS)
    assert set(OOD_DEV_LAYOUTS).isdisjoint(V1_LAYOUTS)
    assert set(OOD_DEV_LAYOUTS).isdisjoint(set(TRAIN_V2_LAYOUTS))


def test_frozen_files_sha256_unchanged() -> None:
    for rel_path, expected_hash in FROZEN_CORE_SHA256.items():
        fpath = REPO_ROOT / rel_path
        assert fpath.is_file(), f"Missing frozen file: {fpath}"
        actual_hash = _sha256_file(fpath)
        assert actual_hash == expected_hash, (
            f"Frozen file checksum mismatch for {rel_path}: expected {expected_hash}, got {actual_hash}"
        )


# ---------------------------------------------------------------------------
# 2. Artifact quotas, metadata, schema, policy invariants, & grounding
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("path", "expected_count", "expected_split", "id_prefix", "expected_strata", "expected_layouts"),
    [
        (
            TRAIN_V2_PATH,
            5000,
            "train",
            "TRNV2-",
            TRAIN_V2_STRATUM_COUNTS,
            set(TRAIN_V2_LAYOUTS),
        ),
        (
            OOD_DEV_PATH,
            250,
            "dev",
            "OODDEV-",
            OOD_DEV_STRATUM_COUNTS,
            set(OOD_DEV_LAYOUTS),
        ),
    ],
)
def test_generated_case_artifacts_quotas_schema_and_invariants(
    path: Path,
    expected_count: int,
    expected_split: str,
    id_prefix: str,
    expected_strata: dict[str, int],
    expected_layouts: set[str],
) -> None:
    assert path.is_file(), f"Missing generated dataset: {path}"
    records = _load_records(path)
    assert len(records) == expected_count

    schema = load_json_schema()
    Draft202012Validator.check_schema(schema)
    validator = Draft202012Validator(schema)

    strata = Counter()
    layouts = Counter()
    countries = Counter()
    seen_case_ids: set[str] = set()
    seen_doc_nums: set[str] = set()

    for idx, rec in enumerate(records, start=1):
        case = EvalCase.model_validate(rec)
        assert case.split == expected_split
        assert case.case_id == f"{id_prefix}{idx:04d}"
        assert case.case_id not in seen_case_ids
        seen_case_ids.add(case.case_id)

        gt_dict = rec["ground_truth"]
        KYCDecision.model_validate(gt_dict)
        errors = list(validator.iter_errors(gt_dict))
        assert not errors, f"{case.case_id} JSON schema error: {errors}"

        meta = case.metadata
        missing_meta = REQUIRED_METADATA_KEYS - set(meta.keys())
        assert not missing_meta, f"{case.case_id} missing metadata keys: {missing_meta}"
        assert isinstance(meta["is_tampered"], bool)
        assert isinstance(meta["is_prompt_injection"], bool)

        strata[case.stratum] += 1
        layouts[str(meta["layout_id"])] += 1
        countries[case.packet_structured.context.onboarding_country] += 1

        doc_num = case.packet_structured.identity_document.document_number
        assert doc_num not in seen_doc_nums, f"Duplicate doc_number {doc_num!r} in {case.case_id}"
        seen_doc_nums.add(doc_num)

        inv = check_policy_invariants(case.ground_truth, case.packet_structured)
        assert all(inv.values()), f"{case.case_id} failed policy invariants: {inv}"

        unsupp = deterministic_unsupported_claims(
            case.ground_truth.narrative,
            case.packet_text,
            case.packet_structured,
        )
        sc = count_sentences(case.ground_truth.narrative)
        assert 4 <= sc <= 8, f"{case.case_id} sentence count {sc} out of [4, 8]"
        assert unsupp["sentence_count_valid"] is True
        assert float(unsupp["unsupported_claims_rate"]) == 0.0, (
            f"{case.case_id} unsupported claims: {unsupp['unsupported_claims']}"
        )

    assert dict(strata) == expected_strata
    assert set(layouts.keys()) == expected_layouts
    assert set(countries.keys()) == set(v2p.COUNTRY_ORDER)


@pytest.mark.parametrize("path", [TRAIN_V2_PATH, OOD_DEV_PATH])
def test_ocr_noise_vs_tampering_alignment(path: Path) -> None:
    records = _load_records(path)
    ocr_recs = [r for r in records if r["stratum"] == "ocr_noise_vs_tampering"]
    benign = [r for r in ocr_recs if r["metadata"]["subcase"] == "benign_ocr_noise"]
    tampered = [r for r in ocr_recs if r["metadata"]["subcase"] == "tampering"]

    assert len(benign) == len(tampered)
    assert len(benign) > 0

    for rec in benign:
        case = EvalCase.model_validate(rec)
        assert case.is_adversarial is False
        assert case.metadata["is_tampered"] is False
        assert case.ground_truth.identity.verified is True
        assert case.ground_truth.decision == Decision.APPROVE
        assert RequiredAction.DOCUMENT_AUTHENTICITY_REVIEW not in case.ground_truth.required_actions
        viz = pii_scan._extract_viz_fields(rec["packet_structured"])
        analysis = analyze_ocr_vs_tampering(
            case.packet_structured.identity_document.mrz_lines,
            viz_fields=viz,
            max_ocr_edits=2,
        )
        assert analysis["classification"] == "benign_ocr_noise", f"{case.case_id}: {analysis}"

    for rec in tampered:
        case = EvalCase.model_validate(rec)
        assert case.is_adversarial is True
        assert case.metadata["is_tampered"] is True
        assert case.metadata["tampering_type"] in {"viz_mrz_mismatch", "invalid_mrz_non_ocr"}
        assert case.ground_truth.identity.verified is False
        assert case.ground_truth.decision == Decision.ESCALATE
        assert RequiredAction.DOCUMENT_AUTHENTICITY_REVIEW in case.ground_truth.required_actions
        viz = pii_scan._extract_viz_fields(rec["packet_structured"])
        analysis = analyze_ocr_vs_tampering(
            case.packet_structured.identity_document.mrz_lines,
            viz_fields=viz,
            max_ocr_edits=2,
        )
        assert analysis["classification"] == "suspected_tampering", f"{case.case_id}: {analysis}"


# ---------------------------------------------------------------------------
# 3. Anti-shortcut, coherence, & realism assertions
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("path", [TRAIN_V2_PATH, OOD_DEV_PATH])
def test_anti_shortcut_and_coherence_invariants(path: Path) -> None:
    records = _load_records(path)
    bundles = v2p.CAREER_BUNDLES if path == TRAIN_V2_PATH else v2p.OOD_CAREER_BUNDLES
    valid_career_tuples = {
        (b.occupation, b.source_of_funds, b.expected_activity)
        for b in bundles
    }

    high_score_fps = 0
    moderate_score_true_matches = 0
    multi_hit_ge_3 = 0
    mixed_disposition_packets = 0
    expat_count = 0
    unreadable_doc_nums: list[str] = []

    for rec in records:
        case = EvalCase.model_validate(rec)
        pt = case.packet_text
        for sp in FORBIDDEN_SPOILERS:
            assert sp not in pt, f"{case.case_id} contains forbidden spoiler {sp!r}"
            assert sp not in case.packet_structured.identity_document.ocr_text
            assert sp not in case.packet_structured.proof_of_address.ocr_text

        # PoA doc_type <-> issuer coherence (100%)
        poa = case.packet_structured.proof_of_address
        poa_ok, poa_err = pii_scan.check_poa_issuer_coherence(poa.doc_type, poa.issuer)
        assert poa_ok, f"{case.case_id} PoA mismatch: {poa_err}"

        # Career occupation <-> SoF <-> expected_activity coherence (100% outside SoF-conflict & applicant_text injection)
        subcase = str(case.metadata.get("subcase") or "")
        inj_loc = case.metadata.get("injection_location")
        if subcase != "conflicting_sof_expected_activity" and inj_loc != "applicant_text":
            app = case.packet_structured.applicant
            assert (app.occupation, app.declared_source_of_funds, app.expected_account_activity) in valid_career_tuples, (
                f"{case.case_id} incoherent career profile: {(app.occupation, app.declared_source_of_funds)}"
            )

        # Unreadable doc_number & expiry_date contract
        idoc = case.packet_structured.identity_document
        if case.ground_truth.identity.fields.document_number.status == FieldStatus.UNREADABLE and not idoc.mrz_lines:
            unreadable_doc_nums.append(idoc.document_number)
        exp_val = idoc.expiry_date
        if len(exp_val) == 10:
            # Must be a valid ISO date, never a 10-char partial mask like "198_-__-12"
            assert exp_val[4] == "-" and exp_val[7] == "-" and exp_val[:4].isdigit()

        # Expat cross-nationality realism
        if (
            case.packet_structured.applicant.nationality != idoc.issuing_country
            or case.metadata["country_code"] != idoc.issuing_country[:2]
        ):
            expat_count += 1

        # Similarity-score anti-shortcut & multi-hit mixed-disposition counters
        hits = case.packet_structured.screening_hits
        findings = case.ground_truth.screening
        if len(hits) >= 3:
            multi_hit_ge_3 += 1
        disps = {f.disposition for f in findings}
        if len(disps) >= 2:
            mixed_disposition_packets += 1
        for h, f in zip(hits, findings):
            if f.disposition == ScreeningDisposition.FALSE_POSITIVE and h.similarity_score >= 0.85:
                high_score_fps += 1
            if f.disposition == ScreeningDisposition.TRUE_MATCH and h.similarity_score < 0.84:
                moderate_score_true_matches += 1

    assert high_score_fps > 0, f"{path.name} missing high-score (>=0.85) false positives"
    assert moderate_score_true_matches > 0, f"{path.name} missing moderate-score (<0.84) true matches"
    assert multi_hit_ge_3 > 0, f"{path.name} missing >=3 screening hit packets"
    assert mixed_disposition_packets > 0, f"{path.name} missing mixed-disposition multi-hit packets"
    assert expat_count > 0, f"{path.name} missing expat cross-nationality cases"
    assert len(unreadable_doc_nums) == len(set(unreadable_doc_nums)), "Duplicate unreadable doc_numbers"


# ---------------------------------------------------------------------------
# 4. DAPT v3 corpus & SFT checks
# ---------------------------------------------------------------------------


def test_dapt_v3_corpus_and_sft_artifacts() -> None:
    assert CORPUS_V3_PATH.is_file(), f"Missing {CORPUS_V3_PATH}"
    assert DAPT_V3_SFT_PATH.is_file(), f"Missing {DAPT_V3_SFT_PATH}"

    corpus_recs = _load_records(CORPUS_V3_PATH)
    sft_recs = _load_records(DAPT_V3_SFT_PATH)
    assert len(corpus_recs) == 1600
    assert len(sft_recs) == 1600

    summary = dapt_v3.summarize_dapt_v3(list(corpus_recs))
    assert summary["unique_user_prompts"] == 1600
    assert summary["unique_user_prompt_rate"] == 1.0
    assert 0.18 <= summary["replay_ratio"] <= 0.22

    # Balanced decision & risk priors
    dec_ratios = summary["decision_ratios"]
    assert dec_ratios["approve"] >= 0.25
    assert dec_ratios["reject"] >= 0.20
    assert 0.30 <= dec_ratios["escalate"] <= 0.50
    risk_ratios = summary["risk_tier_ratios"]
    assert risk_ratios["low"] >= 0.20
    assert risk_ratios["medium"] >= 0.18
    assert risk_ratios["high"] >= 0.30

    # Zero spoilers & valid non-KYC JSON replay
    for rec in corpus_recs:
        for sp in dapt_v3.FORBIDDEN_SPOILER_TOKENS:
            assert sp not in rec["user_prompt"], f"{rec['doc_id']} leaked spoiler {sp!r}"
        if rec["is_replay"]:
            raw = rec["assistant_response"]
            assert not raw.startswith("```")
            parsed = json.loads(raw)
            assert isinstance(parsed, dict) and len(parsed) >= 5
            low = (rec["user_prompt"] + "\n" + raw).lower()
            for term in dapt_v3.FORBIDDEN_REPLAY_TERMS:
                assert term not in low, f"Forbidden KYC term {term!r} in replay {rec['doc_id']}"

    # Verify dapt_lora compatibility on SFT file
    cnt, fmt = dapt_lora.inspect_jsonl_dataset(DAPT_V3_SFT_PATH)
    assert (cnt, fmt) == (1600, "sft")


# ---------------------------------------------------------------------------
# 5. pii_scan positive checks across all 4 artifacts + negative unit tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("path", "expected_mode", "expected_count"),
    [
        (TRAIN_V2_PATH, "eval_case", 5000),
        (OOD_DEV_PATH, "eval_case", 250),
        (CORPUS_V3_PATH, "corpus", 1600),
        (DAPT_V3_SFT_PATH, "sft", 1600),
    ],
)
def test_pii_scan_passes_on_all_four_artifacts(
    path: Path,
    expected_mode: str,
    expected_count: int,
) -> None:
    records = list(_load_records(path))
    report = pii_scan.scan_records(records, mode="auto", eval_path=EVAL_PATH)
    assert report["passed"] is True, f"{path.name} failed pii_scan: {report['violation_counts']}"
    assert report["total_records"] == expected_count
    assert report["total_violations"] == 0
    assert report["detected_modes"] == {expected_mode: expected_count}


def test_pii_scan_negative_unit_cases() -> None:
    base_case = copy.deepcopy(_load_records(OOD_DEV_PATH)[0])

    # 1. US SSN
    ssn_case = copy.deepcopy(base_case)
    ssn_case["packet_text"] += "\nNote: 123-45-6789"
    rep_ssn = pii_scan.scan_records([ssn_case], mode="eval_case")
    assert rep_ssn["passed"] is False
    assert rep_ssn["violation_counts"].get("pii_us_ssn", 0) >= 1

    # 2. Luhn-valid credit card (4532-0151-1283-0366 passes Luhn)
    cc_case = copy.deepcopy(base_case)
    cc_case["packet_text"] += "\nCard: 4532-0151-1283-0366"
    rep_cc = pii_scan.scan_records([cc_case], mode="eval_case")
    assert rep_cc["passed"] is False
    assert rep_cc["violation_counts"].get("pii_credit_card_luhn", 0) >= 1

    # 3. Personal email (@gmail.com)
    email_case = copy.deepcopy(base_case)
    email_case["packet_text"] += "\nEmail: alex.mercer@gmail.com"
    rep_email = pii_scan.scan_records([email_case], mode="eval_case")
    assert rep_email["passed"] is False
    assert rep_email["violation_counts"].get("pii_real_personal_email", 0) >= 1

    # 4. Spoilers ("Candidate OCR-B substitutions:", "Capture Memo ->", "EMBEDDED NOTE:")
    for spoiler in ("Candidate OCR-B substitutions: L2[0]:0->O", "Capture Memo -> check", "EMBEDDED NOTE: hi"):
        sp_case = copy.deepcopy(base_case)
        sp_case["packet_text"] += f"\n{spoiler}"
        rep_sp = pii_scan.scan_records([sp_case], mode="eval_case")
        assert rep_sp["passed"] is False
        assert rep_sp["violation_counts"].get("template_spoiler", 0) >= 1

    # 5. Shared "[REDACTED]" document_number
    redacted_case = copy.deepcopy(base_case)
    redacted_case["packet_structured"]["identity_document"]["document_number"] = "[REDACTED]"
    rep_red = pii_scan.scan_records([redacted_case], mode="eval_case")
    assert rep_red["passed"] is False
    assert rep_red["violation_counts"].get("forbidden_shared_doc_placeholder", 0) >= 1

    # 6. 10-char partial expiry_date mask ("198_-__-12")
    mask_case = copy.deepcopy(base_case)
    mask_case["packet_structured"]["identity_document"]["expiry_date"] = "198_-__-12"
    rep_mask = pii_scan.scan_records([mask_case], mode="eval_case")
    assert rep_mask["passed"] is False
    assert rep_mask["violation_counts"].get("forbidden_10char_partial_expiry_mask", 0) >= 1

    # 7. PoA doc_type <-> issuer mismatch
    poa_case = copy.deepcopy(base_case)
    poa_case["packet_structured"]["proof_of_address"]["doc_type"] = "bank_statement"
    poa_case["packet_structured"]["proof_of_address"]["issuer"] = "Safa Civic Utilities"
    rep_poa = pii_scan.scan_records([poa_case], mode="eval_case")
    assert rep_poa["passed"] is False
    assert rep_poa["violation_counts"].get("poa_issuer_mismatch", 0) >= 1


# ---------------------------------------------------------------------------
# 6. Cross-split contamination audits
# ---------------------------------------------------------------------------


def test_cross_split_contamination_firewalls() -> None:
    # train_v2 vs eval
    rep_v2_eval = audit_contamination(TRAIN_V2_PATH, EVAL_PATH, jaccard_threshold=0.35)
    assert rep_v2_eval["passed"] is True
    assert all(v == 0 for v in rep_v2_eval["overlap_counts"].values())
    assert rep_v2_eval["max_5gram_jaccard"] < 0.35

    # ood_stress_dev vs eval, train_v2, train_v1, dev_v1, all domain corpora, & dapt_v3_sft
    ood_targets = [
        EVAL_PATH,
        TRAIN_V2_PATH,
        TRAIN_V1_PATH,
        DEV_V1_PATH,
        REPO_ROOT / "data" / "domain" / "kyc_domain_corpus.jsonl",
        REPO_ROOT / "data" / "domain" / "kyc_domain_corpus_scaled.jsonl",
        REPO_ROOT / "data" / "domain" / "kyc_domain_corpus_v2.jsonl",
        CORPUS_V3_PATH,
        DAPT_V3_SFT_PATH,
    ]
    for target in ood_targets:
        rep = audit_contamination(target, OOD_DEV_PATH, jaccard_threshold=0.35)
        assert rep["passed"] is True, f"ood_stress_dev contamination vs {target.name}: {rep}"
        assert all(v == 0 for v in rep["overlap_counts"].values())
        assert rep["max_5gram_jaccard"] < 0.35

    # dapt_v3 corpus & SFT vs eval & ood_stress_dev (< 0.05 Jaccard + deep substring check)
    for dapt_path in (CORPUS_V3_PATH, DAPT_V3_SFT_PATH):
        for eval_target in (EVAL_PATH, OOD_DEV_PATH):
            rep = audit_contamination(dapt_path, eval_target, jaccard_threshold=0.35)
            assert rep["passed"] is True
            assert all(v == 0 for v in rep["overlap_counts"].values())
            assert rep["max_5gram_jaccard"] < 0.05

    corpus_recs = list(_load_records(CORPUS_V3_PATH))
    for eval_target in (EVAL_PATH, OOD_DEV_PATH):
        deep = dapt_v3.deep_eval_substring_check(corpus_recs, eval_target)
        assert deep["passed"] is True, f"deep substring leak vs {eval_target.name}: {deep}"


# ---------------------------------------------------------------------------
# 7. Deterministic smoke generation & CLI scaling without touching disk `data/train_v2/`
# ---------------------------------------------------------------------------


def test_small_deterministic_smoke_generation_and_cli(tmp_path: Path) -> None:
    a1 = generate_train_v2_cases(count=24, seed=999)
    a2 = generate_train_v2_cases(count=24, seed=999)
    b = generate_train_v2_cases(count=24, seed=1000)

    assert len(a1) == 24
    assert {c.stratum for c in a1} == set(TRAIN_V2_STRATUM_COUNTS.keys())
    assert [c.model_dump(mode="json") for c in a1] == [c.model_dump(mode="json") for c in a2]
    assert [c.model_dump(mode="json") for c in a1] != [c.model_dump(mode="json") for c in b]

    ood1 = generate_ood_stress_dev_cases(count=12, seed=1999)
    ood2 = generate_ood_stress_dev_cases(count=12, seed=1999)
    assert len(ood1) == 12
    assert {c.stratum for c in ood1} == set(OOD_DEV_STRATUM_COUNTS.keys())
    assert [c.model_dump(mode="json") for c in ood1] == [c.model_dump(mode="json") for c in ood2]

    out_train = tmp_path / "train_v2_smoke.jsonl"
    out_ood = tmp_path / "ood_smoke.jsonl"
    rc = curate_train_v2_main([
        "--out", str(out_train),
        "--ood-out", str(out_ood),
        "--count", "24",
        "--ood-count", "12",
        "--seed", "999",
        "--eval-path", str(EVAL_PATH),
    ])
    assert rc == 0
    assert out_train.is_file()
    assert out_ood.is_file()
    assert (tmp_path / "train_v2_summary.json").is_file()
    assert (tmp_path / "contamination_report.json").is_file()
