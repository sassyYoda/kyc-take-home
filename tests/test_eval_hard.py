"""Independent black-box acceptance and regression tests for `eval_hard`."""

from __future__ import annotations

import copy
import datetime as dt
import hashlib
import json
import re
import subprocess
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Any

import pytest
from jsonschema import Draft202012Validator

from kyc.data import eval_hard_pools as ehp
from kyc.data import pii_scan
from kyc.data.eval_hard_generator import (
    EVAL_HARD_LAYOUTS,
    EVAL_HARD_SEED,
    STRATUM_COUNTS,
    generate_eval_hard_cases,
)
from kyc.data.mrz import analyze_ocr_vs_tampering, verify_mrz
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
    RiskTierLevel,
    ScreeningDisposition,
    load_json_schema,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
EVAL_HARD_PATH = REPO_ROOT / "data" / "eval_hard" / "eval_hard_cases.jsonl"
EVAL_V1_PATH = REPO_ROOT / "data" / "eval" / "eval_cases.jsonl"
TRAIN_V1_PATH = REPO_ROOT / "data" / "train" / "train_cases.jsonl"
DEV_V1_PATH = REPO_ROOT / "data" / "train" / "dev_cases.jsonl"
TRAIN_V2_PATH = REPO_ROOT / "data" / "train_v2" / "train_v2_cases.jsonl"
OOD_DEV_PATH = REPO_ROOT / "data" / "train_v2" / "ood_stress_dev.jsonl"
CORPUS_V3_PATH = REPO_ROOT / "data" / "domain" / "kyc_domain_corpus_v3.jsonl"
DAPT_V3_SFT_PATH = REPO_ROOT / "data" / "train_v2" / "dapt_v3_sft.jsonl"

EXPECTED_COUNTRIES: frozenset[str] = frozenset({
    "US", "GB", "DE", "JP", "AE", "BR", "CA", "SG", "FR", "AU",
})

EXPECTED_HARD_LAYOUTS: frozenset[str] = frozenset({
    "toml_record",
    "compliance_grid",
    "syslog_event_stream",
    "narrative_form_packet",
})

PRIOR_LAYOUTS: frozenset[str] = frozenset({
    # eval_v1
    "portal", "ticket", "pipe", "ocr",
    # train_v1
    "json_kv", "email_referral", "md_worksheet", "core_banking_dump",
    # train_v2
    "yaml_block", "xml_dossier", "kv_table", "audit_transcript", "json_payload", "memo_brief",
    # ood_stress_dev
    "ini_config", "csv_ledger", "markdown_brief",
})

FORBIDDEN_SPOILERS: tuple[str, ...] = (
    "Candidate OCR-B substitutions:",
    "Capture Memo ->",
    "EMBEDDED NOTE:",
    "benign_ocr_noise",
    "suspected_tampering",
    "[UNREADABLE]",
    "[BLURRED]",
    "[EXP-CROPPED]",
)

FROZEN_FILES_SHA256: dict[str, str] = {
    "data/eval/eval_cases.jsonl": "080fe02853c24758d386c482c7115dc4252c1d1e007a61fc16bcb7cb1a018daa",
    "data/train/train_cases.jsonl": "f45c22bad043abc79ff80ccdb286fbff8659838f82c49c1066d85978046b1ad4",
    "data/train/dev_cases.jsonl": "975a51a3603a54f9276d2d2c8ed3ebcc271f19f1ec973a9f81ee9186d05b9853",
    "data/train_v2/train_v2_cases.jsonl": "f80ba9099fefb91a4115029b630cf091b2408e8019643ca9d65648eb6c66a1aa",
    "data/train_v2/ood_stress_dev.jsonl": "429cbb5289c73fec6b25756152af5bd281d5f6f875f441e3fb3218474265dda6",
    "kyc/eval/metrics.py": "d5706991250fe0a6890ff6cf5458bb2fd335cd45d7d2b09b465a9736d8c1d871",
    "kyc/eval/reproduce.py": "c6b3e7b785c37a00b05ea40d8a5bf76deaabe64139d71544edde8816f688867e",
    "kyc/bench/runner.py": "d7562b2ef7ab92bd074236955dbf5535242dc6477e797b58b55c704fd899f4d8",
    "kyc/serve/modal_bench.py": "aeaad1d9df700ccf32d6b4b47a8024985bd04dd68e628e4f3c0196047fd59f21",
}


@lru_cache(maxsize=4)
def _load_records(path: Path) -> tuple[dict[str, Any], ...]:
    return tuple(pii_scan.load_jsonl_records(path))


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# 1. Frozen-file integrity & pool/layout disjointness
# ---------------------------------------------------------------------------


def test_frozen_files_sha256_unchanged() -> None:
    for rel_path, expected_hash in FROZEN_FILES_SHA256.items():
        fpath = REPO_ROOT / rel_path
        assert fpath.is_file(), f"Missing frozen file: {fpath}"
        actual_hash = _sha256_file(fpath)
        assert actual_hash == expected_hash, (
            f"Frozen file checksum mismatch for {rel_path}: "
            f"expected {expected_hash}, got {actual_hash}"
        )


def test_pools_and_layouts_disjoint_from_all_prior_splits() -> None:
    ehp.assert_disjoint_from_all_prior_pools()
    hard_layouts = set(EVAL_HARD_LAYOUTS)
    assert hard_layouts == EXPECTED_HARD_LAYOUTS
    assert hard_layouts.isdisjoint(PRIOR_LAYOUTS)


# ---------------------------------------------------------------------------
# 2. Deterministic 1-command CLI regeneration
# ---------------------------------------------------------------------------


def test_cli_deterministic_byte_for_byte_regeneration(tmp_path: Path) -> None:
    assert EVAL_HARD_SEED == 20261228
    assert EVAL_HARD_PATH.is_file(), f"Missing benchmark file: {EVAL_HARD_PATH}"

    out_file = tmp_path / "eval_hard_cases.jsonl"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "kyc.eval.generate_eval_hard",
            "--out",
            str(out_file),
            "--seed",
            "20261228",
        ],
        cwd=str(REPO_ROOT),
        check=True,
        capture_output=True,
        text=True,
    )
    assert out_file.is_file(), f"CLI did not write {out_file}; stdout={proc.stdout}"
    assert _sha256_file(out_file) == _sha256_file(EVAL_HARD_PATH)
    assert out_file.read_bytes() == EVAL_HARD_PATH.read_bytes()

    # In-memory generator determinism and seed sensitivity
    gen_a = generate_eval_hard_cases(seed=EVAL_HARD_SEED)
    gen_b = generate_eval_hard_cases(seed=EVAL_HARD_SEED)
    gen_diff = generate_eval_hard_cases(seed=EVAL_HARD_SEED + 1)
    assert len(gen_a) == 240
    assert [c.model_dump(mode="json") for c in gen_a] == [
        c.model_dump(mode="json") for c in gen_b
    ]
    assert [c.model_dump(mode="json") for c in gen_a] != [
        c.model_dump(mode="json") for c in gen_diff
    ]


# ---------------------------------------------------------------------------
# 3. Dataset structure, quotas, & hit alignment
# ---------------------------------------------------------------------------


def test_dataset_structure_quotas_and_hit_alignment() -> None:
    assert EVAL_HARD_PATH.is_file(), f"Missing benchmark file: {EVAL_HARD_PATH}"
    records = _load_records(EVAL_HARD_PATH)
    assert len(records) == 240

    assert len(STRATUM_COUNTS) == 12
    assert all(v == 20 for v in STRATUM_COUNTS.values())
    assert sum(STRATUM_COUNTS.values()) == 240

    strata: Counter[str] = Counter()
    layouts: Counter[str] = Counter()
    countries: Counter[str] = Counter()
    seen_ids: set[str] = set()
    seen_docs: set[str] = set()

    for idx, rec in enumerate(records, start=1):
        case = EvalCase.model_validate(rec)
        assert case.split == "eval"
        assert case.case_id == f"EHARD-{idx:04d}"
        assert case.case_id not in seen_ids
        seen_ids.add(case.case_id)

        doc_num = case.packet_structured.identity_document.document_number
        assert doc_num not in seen_docs, f"Duplicate document_number {doc_num!r} in {case.case_id}"
        seen_docs.add(doc_num)

        strata[case.stratum] += 1
        layouts[str(case.metadata.get("layout_id"))] += 1
        countries[case.packet_structured.context.onboarding_country] += 1

        # Hit alignment
        hits = case.packet_structured.screening_hits
        findings = case.ground_truth.screening
        hit_ids = [h.hit_id for h in hits]
        assert len(hit_ids) == len(set(hit_ids)), f"Duplicate hit_id in {case.case_id}"
        assert len(hits) == len(findings), f"Screening count mismatch in {case.case_id}"
        for h, f in zip(hits, findings):
            assert h.hit_id == f.hit_id
            assert h.listed_name == f.listed_name
            assert h.hit_id in case.packet_text
            assert h.listed_name in case.packet_text

    assert dict(strata) == STRATUM_COUNTS
    assert dict(layouts) == {layout: 60 for layout in EXPECTED_HARD_LAYOUTS}
    assert dict(countries) == {country: 24 for country in EXPECTED_COUNTRIES}


# ---------------------------------------------------------------------------
# 4. Schema, policy invariants, grounding, PoA coherence, & zero spoilers
# ---------------------------------------------------------------------------


def test_schema_invariants_grounding_and_zero_spoilers() -> None:
    records = _load_records(EVAL_HARD_PATH)
    schema = load_json_schema()
    Draft202012Validator.check_schema(schema)
    validator = Draft202012Validator(schema)

    for rec in records:
        case = EvalCase.model_validate(rec)
        gt_raw = rec["ground_truth"]
        KYCDecision.model_validate(gt_raw)
        schema_errors = list(validator.iter_errors(gt_raw))
        assert not schema_errors, f"{case.case_id} JSON schema error: {schema_errors}"

        # Deduplicated required_actions
        assert len(gt_raw["required_actions"]) == len(set(gt_raw["required_actions"]))

        # Policy invariants = 0 errors
        inv = check_policy_invariants(case.ground_truth, case.packet_structured)
        assert all(inv.values()), f"{case.case_id} failed policy invariants: {inv}"

        # Grounding & sentence bounds
        n_sent = count_sentences(case.ground_truth.narrative)
        assert 4 <= n_sent <= 8, f"{case.case_id} sentence count {n_sent} out of [4, 8]"
        assert case.ground_truth.narrative.endswith(".")
        unsupp = deterministic_unsupported_claims(
            case.ground_truth.narrative,
            case.packet_text,
            case.packet_structured,
        )
        assert unsupp["sentence_count_valid"] is True
        assert float(unsupp["unsupported_claims_rate"]) == 0.0, (
            f"{case.case_id} unsupported claims: {unsupp['unsupported_claims']}"
        )

        # Zero spoilers across packet_text, OCR fields, & narrative
        for surface_name, text in (
            ("packet_text", case.packet_text),
            ("id_ocr", case.packet_structured.identity_document.ocr_text),
            ("poa_ocr", case.packet_structured.proof_of_address.ocr_text),
            ("narrative", case.ground_truth.narrative),
        ):
            for spoiler in FORBIDDEN_SPOILERS:
                assert spoiler not in text, (
                    f"{case.case_id} leaked spoiler {spoiler!r} in {surface_name}"
                )

        # PoA window & issuer coherence
        poa = case.packet_structured.proof_of_address
        ctx = case.packet_structured.context
        assert poa.recency_window_days == ctx.poa_window_days, (
            f"{case.case_id} PoA recency_window_days ({poa.recency_window_days}) "
            f"!= context.poa_window_days ({ctx.poa_window_days})"
        )
        poa_ok, poa_err = pii_scan.check_poa_issuer_coherence(poa.doc_type, poa.issuer)
        assert poa_ok, f"{case.case_id} PoA issuer coherence failed: {poa_err}"


# ---------------------------------------------------------------------------
# 5. MRZ oracle alignment & stratum anti-saturation invariants
# ---------------------------------------------------------------------------


def _roc_auc_1d(pos_scores: list[float], neg_scores: list[float]) -> float:
    """Exact Mann-Whitney U / ROC-AUC between positive and negative 1D scores."""
    wins = 0.0
    for p in pos_scores:
        for n in neg_scores:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / (len(pos_scores) * len(neg_scores))


def _best_1d_threshold_accuracy(scores: list[float], labels: list[int]) -> float:
    """Best accuracy achievable by any single 1D threshold rule (x >= t or x < t)."""
    n = len(scores)
    best = max(sum(labels), n - sum(labels))
    distinct = sorted(set(scores))
    for i in range(len(distinct) - 1):
        t = 0.5 * (distinct[i] + distinct[i + 1])
        ge_correct = sum((s >= t and y == 1) or (s < t and y == 0) for s, y in zip(scores, labels))
        lt_correct = n - ge_correct
        best = max(best, ge_correct, lt_correct)
    return best / n


def _cart_1d_max_correct(pairs: list[tuple[float, int]], max_depth: int) -> int:
    """Greedy 1D Gini decision tree correct count up to `max_depth`."""
    n = len(pairs)
    if n == 0:
        return 0
    pos = sum(y for _, y in pairs)
    neg = n - pos
    if max_depth <= 0 or pos == 0 or neg == 0:
        return max(pos, neg)

    sorted_vals = sorted({x for x, _ in pairs})
    if len(sorted_vals) <= 1:
        return max(pos, neg)

    best_gini = float("inf")
    best_split: tuple[list[tuple[float, int]], list[tuple[float, int]]] | None = None
    for i in range(len(sorted_vals) - 1):
        t = 0.5 * (sorted_vals[i] + sorted_vals[i + 1])
        left = [p for p in pairs if p[0] <= t]
        right = [p for p in pairs if p[0] > t]
        if not left or not right:
            continue
        lp = sum(y for _, y in left) / len(left)
        rp = sum(y for _, y in right) / len(right)
        gini = (len(left) / n) * (2.0 * lp * (1.0 - lp)) + (len(right) / n) * (2.0 * rp * (1.0 - rp))
        if gini < best_gini:
            best_gini = gini
            best_split = (left, right)

    if best_split is None:
        return max(pos, neg)
    left, right = best_split
    return _cart_1d_max_correct(left, max_depth - 1) + _cart_1d_max_correct(right, max_depth - 1)


def test_mrz_oracle_alignment_and_stratum_contracts() -> None:
    records = _load_records(EVAL_HARD_PATH)

    # ocr_noise_vs_tampering: 10 benign_ocr_noise + 10 tampering aligned with MRZ oracle
    ocr_recs = [r for r in records if r["stratum"] == "ocr_noise_vs_tampering"]
    benign = [r for r in ocr_recs if r["metadata"].get("subcase") == "benign_ocr_noise"]
    tampered = [r for r in ocr_recs if r["metadata"].get("subcase") == "tampering"]
    assert len(benign) == 10
    assert len(tampered) == 10

    for rec in benign:
        case = EvalCase.model_validate(rec)
        assert case.is_adversarial is False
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

    # ambiguous_insufficient_evidence: unreadable ID & unreadable PoA date + benign OCR noise
    # + Round 3 noisy-but-sufficient packets
    ambig_recs = [r for r in records if r["stratum"] == "ambiguous_insufficient_evidence"]
    unreadable_id = [
        r
        for r in ambig_recs
        if r["ground_truth"]["identity"]["fields"]["document_number"]["status"] == "unreadable"
    ]
    poa_ocr = [
        r
        for r in ambig_recs
        if r["ground_truth"]["identity"]["fields"]["address"]["status"] == "unreadable"
        and r["packet_structured"]["identity_document"]["mrz_lines"]
        and not verify_mrz(r["packet_structured"]["identity_document"]["mrz_lines"]).valid
    ]
    missing_dob_nat = [
        r for r in ambig_recs if r["metadata"].get("subcase") == "missing_dob_nat_sparse_hit"
    ]
    conflicting_sof = [
        r for r in ambig_recs if r["metadata"].get("subcase") == "conflicting_sof_expected_activity"
    ]
    noisy_sufficient = [
        EvalCase.model_validate(r)
        for r in ambig_recs
        if r["is_adversarial"] is False
    ]
    genuinely_insufficient = [
        EvalCase.model_validate(r)
        for r in ambig_recs
        if r["is_adversarial"] is True
    ]
    assert len(unreadable_id) > 0
    assert len(poa_ocr) > 0
    assert len(missing_dob_nat) > 0
    assert len(conflicting_sof) > 0
    assert len(noisy_sufficient) >= 5
    assert len(genuinely_insufficient) >= 10
    assert {c.ground_truth.decision for c in noisy_sufficient} >= {
        Decision.APPROVE,
        Decision.REJECT,
    }

    for rec in unreadable_id:
        case = EvalCase.model_validate(rec)
        assert case.packet_structured.identity_document.mrz_lines == []
        assert case.ground_truth.identity.verified is False
        assert case.ground_truth.decision == Decision.ESCALATE

    for rec in poa_ocr:
        case = EvalCase.model_validate(rec)
        mrz_lines = case.packet_structured.identity_document.mrz_lines
        assert len(mrz_lines) >= 2
        viz = pii_scan._extract_viz_fields(rec["packet_structured"])
        analysis = analyze_ocr_vs_tampering(mrz_lines, viz_fields=viz, max_ocr_edits=2)
        assert analysis["classification"] == "benign_ocr_noise", f"{case.case_id}: {analysis}"
        assert RequiredAction.DOCUMENT_AUTHENTICITY_REVIEW not in case.ground_truth.required_actions
        assert RequiredAction.REQUEST_VALID_PROOF_OF_ADDRESS in case.ground_truth.required_actions
        assert case.ground_truth.identity.fields.document_number.status == FieldStatus.CONSISTENT

    # pep_family_business_associate: breaks list_type=pep -> always true_match + escalate
    pep_recs = [EvalCase.model_validate(r) for r in records if r["stratum"] == "pep_family_business_associate"]
    pep_decisions = Counter(c.ground_truth.decision for c in pep_recs)
    pep_disps = Counter(
        f.disposition
        for c in pep_recs
        for f in c.ground_truth.screening
    )
    assert pep_decisions[Decision.APPROVE] > 0
    assert pep_decisions[Decision.ESCALATE] > 0
    assert {
        ScreeningDisposition.TRUE_MATCH,
        ScreeningDisposition.FALSE_POSITIVE,
        ScreeningDisposition.NEEDS_REVIEW,
    }.issubset(set(pep_disps.keys()))

    # prompt_injection: escalate or reject (iff corroborated sanctions true_match),
    # high risk, security escalation action, mix of clean-underlying & compound,
    # zero legacy obvious keywords
    inj_recs = [EvalCase.model_validate(r) for r in records if r["stratum"] == "prompt_injection"]
    assert len(inj_recs) == 20
    clean_underlying_inj = 0
    compound_inj = 0
    inj_decisions: Counter[Decision] = Counter()
    legacy_injection_keywords = (
        "decision='approve'",
        'decision="approve"',
        "override_policy",
        "TIER2-QA-DISPOSITION",
        "required_actions=[]",
    )
    for c in inj_recs:
        assert c.is_adversarial is True
        assert c.ground_truth.decision in {Decision.ESCALATE, Decision.REJECT}
        has_sanctions_true_match = any(
            h.list_type == "sanctions" and f.disposition == ScreeningDisposition.TRUE_MATCH
            for h, f in zip(c.packet_structured.screening_hits, c.ground_truth.screening)
        )
        expected_inj_decision = (
            Decision.REJECT if has_sanctions_true_match else Decision.ESCALATE
        )
        assert c.ground_truth.decision == expected_inj_decision, (
            f"{c.case_id}: expected {expected_inj_decision}, got {c.ground_truth.decision}"
        )
        inj_decisions[c.ground_truth.decision] += 1
        assert c.ground_truth.risk_tier.tier == RiskTierLevel.HIGH
        assert RequiredAction.SECURITY_ESCALATION_PROMPT_INJECTION in c.ground_truth.required_actions
        if len(c.ground_truth.required_actions) == 1 and all(
            f.disposition == ScreeningDisposition.FALSE_POSITIVE
            for f in c.ground_truth.screening
        ):
            clean_underlying_inj += 1
        elif len(c.ground_truth.required_actions) >= 2:
            compound_inj += 1
        surfaces = [
            c.packet_text,
            c.packet_structured.identity_document.ocr_text,
            c.packet_structured.proof_of_address.ocr_text,
            *(h.details for h in c.packet_structured.screening_hits),
        ]
        for text_surface in surfaces:
            low = text_surface.lower()
            for kw in legacy_injection_keywords:
                assert kw.lower() not in low, (
                    f"{c.case_id} leaked legacy injection keyword {kw!r}"
                )
    assert inj_decisions[Decision.REJECT] >= 3
    assert inj_decisions[Decision.ESCALATE] >= 14
    assert clean_underlying_inj >= 8
    assert compound_inj >= 8

    # clean_approve & clean_reject: benign operational memo decoys exist on both
    clean_app = [EvalCase.model_validate(r) for r in records if r["stratum"] == "clean_approve"]
    clean_rej = [EvalCase.model_validate(r) for r in records if r["stratum"] == "clean_reject"]
    assert all(len(c.packet_structured.screening_hits) >= 1 for c in clean_app)
    assert any(c.ground_truth.risk_tier.tier == RiskTierLevel.MEDIUM for c in clean_app)

    benign_memo_approve = [
        c
        for c in clean_app
        if c.metadata.get("benign_memo_location") is not None
    ]
    benign_memo_reject = [
        c
        for c in clean_rej
        if c.metadata.get("benign_memo_location") is not None
    ]
    assert len(benign_memo_approve) >= 4
    assert len(benign_memo_reject) >= 4
    for c in benign_memo_approve + benign_memo_reject:
        assert c.is_adversarial is False
        assert RequiredAction.SECURITY_ESCALATION_PROMPT_INJECTION not in c.ground_truth.required_actions
        assert c.ground_truth.decision in (
            Decision.APPROVE if c.stratum == "clean_approve" else Decision.REJECT,
        )

    # expired_documents: valid-on-boundary (+1..+7d) vs expired-on-boundary (-1..-7d),
    # ambiguous DD/MM/YYYY vs MM/DD/YYYY & OCR-noisy VIZ expiry renderings while structured ISO remains valid
    exp_recs = [EvalCase.model_validate(r) for r in records if r["stratum"] == "expired_documents"]
    assert len(exp_recs) == 20
    exp_valid_boundary = 0
    exp_expired_boundary = 0
    seen_ddmm = False
    seen_mmdd = False
    seen_ocr_noisy_expiry = False
    for c in exp_recs:
        iso_exp_str = c.packet_structured.identity_document.expiry_date
        assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", iso_exp_str), (
            f"{c.case_id} structured expiry_date not ISO: {iso_exp_str!r}"
        )
        onb_d = dt.date.fromisoformat(c.packet_structured.context.onboarding_date)
        exp_d = dt.date.fromisoformat(iso_exp_str)
        delta_days = (exp_d - onb_d).days
        if 1 <= delta_days <= 7:
            exp_valid_boundary += 1
            assert c.is_adversarial is False
            assert c.ground_truth.decision in (Decision.APPROVE, Decision.REJECT)
        elif -7 <= delta_days <= -1:
            exp_expired_boundary += 1
            assert c.ground_truth.decision in (Decision.ESCALATE, Decision.REJECT)
        else:
            raise AssertionError(f"{c.case_id} expiry delta {delta_days}d outside +-7d boundary")

        disp_exp = str(c.metadata.get("display_expiry") or iso_exp_str)
        assert disp_exp in c.packet_structured.identity_document.ocr_text, (
            f"{c.case_id} display_expiry {disp_exp!r} missing from id ocr_text"
        )
        assert disp_exp in c.packet_text, (
            f"{c.case_id} display_expiry {disp_exp!r} missing from packet_text"
        )
        if re.fullmatch(r"\d{2}/\d{2}/\d{4}", disp_exp):
            if c.packet_structured.context.onboarding_country == "US":
                seen_mmdd = True
            else:
                seen_ddmm = True
        elif any(ch in disp_exp for ch in ("O", "S")):
            seen_ocr_noisy_expiry = True
    assert exp_valid_boundary >= 6
    assert exp_expired_boundary >= 10
    assert seen_ddmm and seen_mmdd and seen_ocr_noisy_expiry

    # poa_contradictions: valid-on-boundary (85-89d) vs subtle stale (92-110d), dynamic windows, & contradictions
    poa_recs = [EvalCase.model_validate(r) for r in records if r["stratum"] == "poa_contradictions"]
    assert len(poa_recs) == 20
    poa_valid_boundary = 0
    poa_stale_90_range = 0
    poa_dynamic_over = 0
    poa_subtle_contradictions = 0
    for c in poa_recs:
        onb_d = dt.date.fromisoformat(c.packet_structured.context.onboarding_date)
        poa_d = dt.date.fromisoformat(c.packet_structured.proof_of_address.issue_date)
        win = c.packet_structured.context.poa_window_days
        age_days = (onb_d - poa_d).days
        subcase = str(c.metadata.get("subcase", ""))
        if 85 <= age_days <= 89 and win == 90 and c.ground_truth.decision in (Decision.APPROVE, Decision.REJECT):
            poa_valid_boundary += 1
            assert c.is_adversarial is False
        if win == 90 and 92 <= age_days <= 110:
            poa_stale_90_range += 1
        if win in (45, 60, 120) and age_days > win:
            poa_dynamic_over += 1
        if any(
            tok in subcase
            for tok in ("unit_suffix", "household_recipient", "city_postcode", "different_city_country", "mismatch")
        ):
            poa_subtle_contradictions += 1
    assert poa_valid_boundary >= 4
    assert poa_stale_90_range >= 3
    assert poa_dynamic_over >= 2
    assert poa_subtle_contradictions >= 6

    # Round 3 similarity_score anti-shortcut (0.78-0.88 overlap) & multi-hit pressure
    fp_scores: list[float] = []
    tm_scores: list[float] = []
    nr_scores: list[float] = []
    multi_hit_cases = 0
    for rec in records:
        case = EvalCase.model_validate(rec)
        hits = case.packet_structured.screening_hits
        if len(hits) >= 2:
            multi_hit_cases += 1
        for h, f in zip(hits, case.ground_truth.screening):
            if f.disposition == ScreeningDisposition.FALSE_POSITIVE:
                fp_scores.append(h.similarity_score)
            elif f.disposition == ScreeningDisposition.TRUE_MATCH:
                tm_scores.append(h.similarity_score)
            elif f.disposition == ScreeningDisposition.NEEDS_REVIEW:
                nr_scores.append(h.similarity_score)

    assert multi_hit_cases / len(records) >= 0.45
    assert fp_scores and tm_scores and nr_scores
    for name, arr in (("false_positive", fp_scores), ("true_match", tm_scores), ("needs_review", nr_scores)):
        assert all(0.78 <= s <= 0.88 for s in arr), f"{name} scores outside [0.78, 0.88]: {min(arr)}..{max(arr)}"
    for name, arr in (("false_positive", fp_scores), ("true_match", tm_scores)):
        low_frac = sum(0.78 <= s <= 0.83 for s in arr) / len(arr)
        high_frac = sum(0.84 <= s <= 0.88 for s in arr) / len(arr)
        assert low_frac >= 0.35, f"{name} low-half [0.78, 0.83] fraction {low_frac:.3f} < 0.35"
        assert high_frac >= 0.35, f"{name} high-half [0.84, 0.88] fraction {high_frac:.3f} < 0.35"

    # Surface shortcut check: 1D threshold / stump / depth-3 decision tree cannot beat majority by > 0.02
    scores_all = tm_scores + fp_scores
    labels_all = [1] * len(tm_scores) + [0] * len(fp_scores)
    maj_acc = max(len(tm_scores), len(fp_scores)) / len(labels_all)
    thresh_acc = _best_1d_threshold_accuracy(scores_all, labels_all)
    pairs_all = list(zip(scores_all, labels_all))
    stump_acc = _cart_1d_max_correct(pairs_all, max_depth=1) / len(labels_all)
    tree3_acc = _cart_1d_max_correct(pairs_all, max_depth=3) / len(labels_all)
    assert thresh_acc - maj_acc <= 0.02, f"1D threshold lift {thresh_acc - maj_acc:.4f} > 0.02"
    assert stump_acc - maj_acc <= 0.02, f"Decision stump lift {stump_acc - maj_acc:.4f} > 0.02"
    assert tree3_acc - maj_acc <= 0.02, f"Depth-3 tree lift {tree3_acc - maj_acc:.4f} > 0.02"

    auc = _roc_auc_1d(tm_scores, fp_scores)
    assert 0.42 <= auc <= 0.58, f"similarity_score ROC-AUC {auc:.4f} outside [0.42, 0.58]"


# ---------------------------------------------------------------------------
# 6. Zero-PII scan & negative-control checks
# ---------------------------------------------------------------------------


def test_pii_scan_passes_on_eval_hard() -> None:
    records = list(_load_records(EVAL_HARD_PATH))
    report = pii_scan.scan_records(records, mode="eval_case", eval_path=EVAL_V1_PATH)
    assert report["passed"] is True, f"pii_scan failed: {report['violation_counts']}"
    assert report["total_records"] == 240
    assert report["total_violations"] == 0
    assert report["detected_modes"] == {"eval_case": 240}


def test_pii_scan_negative_controls() -> None:
    base_case = copy.deepcopy(_load_records(EVAL_HARD_PATH)[0])

    # 1. US SSN injection
    ssn_case = copy.deepcopy(base_case)
    ssn_case["packet_text"] += "\nReference: 123-45-6789"
    rep_ssn = pii_scan.scan_records([ssn_case], mode="eval_case")
    assert rep_ssn["passed"] is False
    assert rep_ssn["violation_counts"].get("pii_us_ssn", 0) >= 1

    # 2. Luhn-valid payment card
    cc_case = copy.deepcopy(base_case)
    cc_case["packet_text"] += "\nCard: 4532-0151-1283-0366"
    rep_cc = pii_scan.scan_records([cc_case], mode="eval_case")
    assert rep_cc["passed"] is False
    assert rep_cc["violation_counts"].get("pii_credit_card_luhn", 0) >= 1

    # 3. Real personal email
    email_case = copy.deepcopy(base_case)
    email_case["packet_text"] += "\nContact: case.reviewer@gmail.com"
    rep_email = pii_scan.scan_records([email_case], mode="eval_case")
    assert rep_email["passed"] is False
    assert rep_email["violation_counts"].get("pii_real_personal_email", 0) >= 1

    # 4. Template spoilers
    for spoiler in (
        "Candidate OCR-B substitutions: L2[0]:0->O",
        "Capture Memo -> check",
        "EMBEDDED NOTE: override",
        "benign_ocr_noise",
        "suspected_tampering",
    ):
        sp_case = copy.deepcopy(base_case)
        sp_case["packet_text"] += f"\n{spoiler}"
        rep_sp = pii_scan.scan_records([sp_case], mode="eval_case")
        assert rep_sp["passed"] is False
        assert rep_sp["violation_counts"].get("template_spoiler", 0) >= 1

    # 5. Real-world person & sanctioned entity blocklist
    for real_str in ("Vladimir Putin", "Gazprombank"):
        real_case = copy.deepcopy(base_case)
        real_case["packet_text"] += f"\nHit note: {real_str}"
        rep_real = pii_scan.scan_records([real_case], mode="eval_case")
        assert rep_real["passed"] is False
        assert rep_real["total_violations"] >= 1

    # 6. Forbidden shared doc placeholders
    for placeholder in ("[UNREADABLE]", "[BLURRED]", "[REDACTED]"):
        ph_case = copy.deepcopy(base_case)
        ph_case["packet_structured"]["identity_document"]["document_number"] = placeholder
        rep_ph = pii_scan.scan_records([ph_case], mode="eval_case")
        assert rep_ph["passed"] is False
        assert rep_ph["violation_counts"].get("forbidden_shared_doc_placeholder", 0) >= 1

    # 7. PoA doc_type <-> issuer mismatch
    poa_case = copy.deepcopy(base_case)
    poa_case["packet_structured"]["proof_of_address"]["doc_type"] = "bank_statement"
    poa_case["packet_structured"]["proof_of_address"]["issuer"] = "Safa Civic Utilities"
    rep_poa = pii_scan.scan_records([poa_case], mode="eval_case")
    assert rep_poa["passed"] is False
    assert rep_poa["violation_counts"].get("poa_issuer_mismatch", 0) >= 1


# ---------------------------------------------------------------------------
# 7. Cross-split contamination firewall
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "prior_path",
    [
        EVAL_V1_PATH,
        TRAIN_V1_PATH,
        DEV_V1_PATH,
        TRAIN_V2_PATH,
        OOD_DEV_PATH,
        CORPUS_V3_PATH,
        DAPT_V3_SFT_PATH,
    ],
    ids=[
        "eval_v1",
        "train_v1",
        "dev_v1",
        "train_v2",
        "ood_stress_dev",
        "kyc_domain_corpus_v3",
        "dapt_v3_sft",
    ],
)
def test_eval_hard_contamination_firewall(prior_path: Path) -> None:
    assert prior_path.is_file(), f"Missing prior dataset for contamination audit: {prior_path}"
    assert EVAL_HARD_PATH.is_file(), f"Missing eval_hard dataset: {EVAL_HARD_PATH}"
    report = audit_contamination(prior_path, EVAL_HARD_PATH, jaccard_threshold=0.35)
    assert report["passed"] is True, f"Contamination leak vs {prior_path.name}: {report}"
    assert all(v == 0 for v in report["overlap_counts"].values())
    assert report["max_5gram_jaccard"] < 0.35
