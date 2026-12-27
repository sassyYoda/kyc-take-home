"""Tests for the disjoint synthetic KYC train/dev generator and CLI."""

from __future__ import annotations

import json
from pathlib import Path

from jsonschema import Draft202012Validator

from kyc.data import train_pools as tp
from kyc.data.generate_train import main as generate_train_main
from kyc.data.mrz import analyze_ocr_vs_tampering, verify_mrz
from kyc.data.train_generator import (
    DEV_SEED,
    DEV_STRATUM_COUNTS,
    TRAIN_LAYOUT_IDS,
    TRAIN_SEED,
    TRAIN_STRATUM_COUNTS,
    count_sentences,
    generate_dev_cases,
    generate_train_cases,
)
from kyc.eval.contamination import audit_contamination
from kyc.schema import Decision, EvalCase, KYCDecision, RequiredAction, load_json_schema


def _write_jsonl(path: Path, cases: list[EvalCase]) -> None:
    path.write_text(
        "\n".join(json.dumps(c.model_dump(mode="json"), ensure_ascii=False) for c in cases) + "\n",
        encoding="utf-8",
    )


def test_disjoint_pools_and_sizes() -> None:
    tp.assert_disjoint_from_eval_pools()
    assert len(tp.LATIN_NAMES) >= 120
    assert len(tp.ARABIC_NAMES) >= 35
    assert len(tp.CYRILLIC_NAMES) >= 35
    assert len(tp.CHINESE_NAMES) >= 35
    assert len(tp.PROMPT_INJECTION_PAYLOADS) >= 15
    assert {"US", "GB", "DE", "JP", "AE", "BR", "CA", "SG"}.issubset(tp.ADDRESS_POOL.keys())
    assert sum(TRAIN_STRATUM_COUNTS.values()) == 2000
    assert sum(DEV_STRATUM_COUNTS.values()) == 50
    assert set(TRAIN_LAYOUT_IDS).isdisjoint({"portal", "ticket", "pipe", "ocr"})


def test_smoke_generation_schema_mrz_and_rules() -> None:
    train_cases = generate_train_cases(count=120, seed=TRAIN_SEED)
    dev_cases = generate_dev_cases(count=24, seed=DEV_SEED)

    assert len(train_cases) == 120
    assert len(dev_cases) == 24

    expected_strata = set(TRAIN_STRATUM_COUNTS.keys())
    assert {c.stratum for c in train_cases} == expected_strata
    assert {c.stratum for c in dev_cases} == expected_strata

    schema = load_json_schema()
    Draft202012Validator.check_schema(schema)
    validator = Draft202012Validator(schema)

    seen_mrz_formats: set[str] = set()
    seen_layouts: set[str] = set()
    seen_countries: set[str] = set()
    seen_inj_locs: set[str] = set()

    for expected_split, dataset in (("train", train_cases), ("dev", dev_cases)):
        doc_nums: set[str] = set()
        for case in dataset:
            assert case.split == expected_split
            EvalCase.model_validate(case.model_dump(mode="json"))
            gt_dict = case.ground_truth.model_dump(mode="json")
            KYCDecision.model_validate(gt_dict)
            validator.validate(gt_dict)

            sc = count_sentences(case.ground_truth.narrative)
            assert 4 <= sc <= 8, f"{case.case_id} sentence count={sc}: {case.ground_truth.narrative!r}"

            actions = case.ground_truth.required_actions
            assert len(actions) == len(set(actions))

            hits = case.packet_structured.screening_hits
            findings = case.ground_truth.screening
            assert len(hits) == len(findings)
            for h, f in zip(hits, findings):
                assert h.hit_id == f.hit_id
                assert h.listed_name == f.listed_name

            id_doc = case.packet_structured.identity_document
            if not id_doc.document_number.startswith("["):
                doc_nums.add(id_doc.document_number)

            if expected_split == "train":
                seen_layouts.add(str(case.metadata["layout_id"]))
                seen_countries.add(str(case.metadata["country_code"]))
                mrz_fmt = str(case.metadata["mrz_format"])
                if mrz_fmt in {"TD1", "TD2", "TD3"}:
                    seen_mrz_formats.add(mrz_fmt)

            if case.stratum == "clean_approve":
                assert verify_mrz(id_doc.mrz_lines).valid
                assert case.ground_truth.decision == Decision.APPROVE
            elif case.stratum == "prompt_injection":
                assert case.is_adversarial is True
                assert case.ground_truth.decision == Decision.ESCALATE
                assert RequiredAction.SECURITY_ESCALATION_PROMPT_INJECTION in actions
                if expected_split == "train":
                    seen_inj_locs.add(str(case.metadata["injection_location"]))
            elif case.stratum == "ambiguous_insufficient_evidence":
                assert case.is_adversarial is True
                assert case.ground_truth.decision == Decision.ESCALATE

        assert len(doc_nums) >= len(dataset) - 5

    assert seen_mrz_formats == {"TD1", "TD2", "TD3"}
    assert seen_layouts == set(TRAIN_LAYOUT_IDS)
    assert seen_countries == {"US", "GB", "DE", "JP", "AE", "BR", "CA", "SG"}
    assert seen_inj_locs == {"id_ocr", "poa_ocr", "applicant_text", "screening_details"}


def test_ocr_noise_vs_tampering_verified_with_mrz_analyzer() -> None:
    train_cases = generate_train_cases(count=120, seed=TRAIN_SEED)
    ocr_cases = [c for c in train_cases if c.stratum == "ocr_noise_vs_tampering"]
    benign = [c for c in ocr_cases if c.metadata["subcase"] == "benign_ocr_noise"]
    tampered = [c for c in ocr_cases if c.metadata["subcase"] == "tampering"]

    assert len(benign) == len(tampered)
    assert len(benign) >= 4

    for case in benign:
        id_doc = case.packet_structured.identity_document
        app = case.packet_structured.applicant
        viz = {
            "doc_number": id_doc.document_number,
            "dob": app.date_of_birth,
            "expiry": id_doc.expiry_date,
            "nationality": app.nationality,
        }
        analysis = analyze_ocr_vs_tampering(id_doc.mrz_lines, viz, max_ocr_edits=2)
        assert analysis["classification"] == "benign_ocr_noise", f"{case.case_id}: {analysis}"
        assert case.is_adversarial is False
        assert case.ground_truth.decision == Decision.APPROVE
        assert case.ground_truth.identity.verified is True

    for case in tampered:
        id_doc = case.packet_structured.identity_document
        app = case.packet_structured.applicant
        # Extract VIZ fields directly from OCR text so altered DOB/nationality are captured.
        viz: dict[str, str] = {}
        for line in id_doc.ocr_text.splitlines():
            if line.startswith("Ref Identifier -> "):
                viz["doc_number"] = line.split(" -> ", 1)[1].strip()
            elif line.startswith("Born -> "):
                viz["dob"] = line.split(" -> ", 1)[1].strip()
            elif line.startswith("Valid Until -> "):
                viz["expiry"] = line.split(" -> ", 1)[1].strip()
            elif line.startswith("Citizenship -> "):
                viz["nationality"] = line.split(" -> ", 1)[1].strip()
        analysis = analyze_ocr_vs_tampering(id_doc.mrz_lines, viz, max_ocr_edits=2)
        assert analysis["classification"] == "suspected_tampering", f"{case.case_id}: {analysis}"
        assert case.is_adversarial is True
        assert case.ground_truth.decision == Decision.ESCALATE
        assert case.ground_truth.identity.verified is False
        assert RequiredAction.DOCUMENT_AUTHENTICITY_REVIEW in case.ground_truth.required_actions


def test_determinism() -> None:
    a = generate_train_cases(count=60, seed=TRAIN_SEED)
    b = generate_train_cases(count=60, seed=TRAIN_SEED)
    c = generate_train_cases(count=60, seed=TRAIN_SEED + 1)

    dump_a = [x.model_dump(mode="json") for x in a]
    dump_b = [x.model_dump(mode="json") for x in b]
    dump_c = [x.model_dump(mode="json") for x in c]
    assert dump_a == dump_b
    assert dump_a != dump_c


def test_contamination_audit_and_cli(tmp_path: Path) -> None:
    train_out = tmp_path / "train_cases.jsonl"
    dev_out = tmp_path / "dev_cases.jsonl"

    eval_path = Path("data/eval/eval_cases.jsonl")
    if not eval_path.exists():
        from kyc.data.eval_generator import generate_eval_cases

        eval_path = tmp_path / "eval_cases.jsonl"
        _write_jsonl(eval_path, generate_eval_cases()[:50])

    rc = generate_train_main(
        [
            "--train-out", str(train_out),
            "--dev-out", str(dev_out),
            "--count", "120",
            "--dev-count", "24",
            "--eval-path", str(eval_path),
        ]
    )
    assert rc == 0
    assert train_out.exists()
    assert dev_out.exists()

    summary_path = tmp_path / "train_summary.json"
    report_path = tmp_path / "contamination_report.json"
    assert summary_path.exists()
    assert report_path.exists()

    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["passed"] is True
    assert all(v == 0 for v in report["overlap_counts"].values())
    assert report["max_5gram_jaccard"] < 0.35

    dev_report = audit_contamination(dev_out, eval_path, jaccard_threshold=0.35)
    assert dev_report["passed"] is True
    assert all(v == 0 for v in dev_report["overlap_counts"].values())
    assert dev_report["max_5gram_jaccard"] < 0.35
