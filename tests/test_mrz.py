"""Unit tests for ICAO Doc 9303 MRZ generation, verification, and OCR-vs-tampering."""

from __future__ import annotations

from kyc.data.mrz import (
    analyze_ocr_vs_tampering,
    generate_td1,
    generate_td2,
    generate_td3,
    mrz_check_digit,
    verify_mrz,
)


def test_official_icao_td3_uto_vector() -> None:
    l1 = "P<UTOERIKSSON<<ANNA<MARIA<<<<<<<<<<<<<<<<<<<"
    l2 = "L898902C36UTO7408122F1204159ZE184226B<<<<<10"
    res = verify_mrz([l1, l2])
    assert res.format == "TD3"
    assert res.valid is True, res.errors
    assert res.fields["doc_number"] == "L898902C3"
    assert res.fields["surname"] == "ERIKSSON"
    assert res.fields["given_names"] == "ANNA MARIA"
    assert res.fields["nationality"] == "UTO"
    assert res.fields["dob_yymmdd"] == "740812"
    assert res.fields["expiry_yymmdd"] == "120415"


def test_official_icao_td1_uto_vector() -> None:
    l1 = "I<UTOD231458907<<<<<<<<<<<<<<<"
    l2 = "7408122F1204159UTO<<<<<<<<<<<6"
    l3 = "ERIKSSON<<ANNA<MARIA<<<<<<<<<<"
    res = verify_mrz([l1, l2, l3])
    assert res.format == "TD1"
    assert res.valid is True, res.errors
    assert res.fields["doc_number"] == "D23145890"
    assert res.fields["surname"] == "ERIKSSON"
    assert res.fields["given_names"] == "ANNA MARIA"


def test_official_icao_td2_uto_vector() -> None:
    l1 = "I<UTOERIKSSON<<ANNA<MARIA<<<<<<<<<<<"
    l2 = "D231458907UTO7408122F1204159<<<<<<<6"
    res = verify_mrz([l1, l2])
    assert res.format == "TD2"
    assert res.valid is True, res.errors
    assert res.fields["doc_number"] == "D23145890"
    assert res.fields["dob_yymmdd"] == "740812"
    assert res.fields["expiry_yymmdd"] == "120415"


def test_td3_roundtrip_and_empty_optional_data_zero_or_filler() -> None:
    l1, l2 = generate_td3(
        issuing_state="UTO",
        surname="LINDHOLM",
        given_names="HENRIK",
        doc_number="P48291736",
        nationality="UTO",
        dob_yymmdd="880514",
        sex="M",
        expiry_yymmdd="320514",
        optional_data="",
    )
    assert len(l1) == 44 and len(l2) == 44
    res_zero = verify_mrz([l1, l2])
    assert res_zero.valid is True, res_zero.errors

    # Replace optional data check digit '0' at pos 42 with '<' and recompute composite check digit
    prefix_42 = l2[:42]
    new_comp = mrz_check_digit(l2[0:10] + l2[13:20] + l2[21:42] + "<")
    l2_filler = f"{prefix_42}<{new_comp}"
    res_filler = verify_mrz([l1, l2_filler])
    assert res_filler.valid is True, res_filler.errors
    assert res_filler.checks["optional_data"] is True


def test_td1_extended_doc_number_roundtrip() -> None:
    ext_doc = "ID9876543210"  # 12 chars (>9)
    lines = generate_td1(
        issuing_state="DEU",
        surname="BERGER",
        given_names="LUKAS",
        doc_number=ext_doc,
        nationality="DEU",
        dob_yymmdd="910322",
        sex="M",
        expiry_yymmdd="310322",
    )
    assert all(len(ln) == 30 for ln in lines)
    assert lines[0][14] == "<"
    res = verify_mrz(list(lines))
    assert res.format == "TD1"
    assert res.valid is True, res.errors
    assert res.fields["doc_number"] == ext_doc


def test_td2_extended_doc_number_roundtrip() -> None:
    ext_doc = "TD1234567890"  # 12 chars (>9)
    lines = generate_td2(
        issuing_state="GBR",
        surname="MERCER",
        given_names="CALLUM",
        doc_number=ext_doc,
        nationality="GBR",
        dob_yymmdd="841109",
        sex="M",
        expiry_yymmdd="301109",
    )
    assert all(len(ln) == 36 for ln in lines)
    assert lines[1][9] == "<"
    res = verify_mrz(list(lines))
    assert res.format == "TD2"
    assert res.valid is True, res.errors
    assert res.fields["doc_number"] == ext_doc


def test_invalid_check_digits_and_bad_shape() -> None:
    l1, l2 = generate_td3("UTO", "NOVAK", "MARTIN", "P12345068", "UTO", "900115", "M", "310115")
    # Flip expiry check digit
    bad_exp_cd = "0" if l2[27] != "0" else "1"
    bad_l2 = l2[:27] + bad_exp_cd + l2[28:]
    res = verify_mrz([l1, bad_l2])
    assert res.format == "TD3"
    assert res.valid is False
    assert res.checks["expiry"] is False
    assert res.checks["composite"] is False

    bad_shape = verify_mrz(["ABC", "DEF"])
    assert bad_shape.format is None
    assert bad_shape.valid is False

    bad_chars = verify_mrz([l1.replace("<", "?"), l2])
    assert bad_chars.valid is False


def test_benign_ocr_noise_detection() -> None:
    l1, l2 = generate_td3(
        issuing_state="USA",
        surname="BROOKS",
        given_names="NATHANIEL",
        doc_number="P50821634",
        nationality="USA",
        dob_yymmdd="850610",
        sex="M",
        expiry_yymmdd="300610",
    )
    viz = {"doc_number": "P50821634", "dob": "1985-06-10", "expiry": "2030-06-10", "nationality": "USA"}
    clean_res = analyze_ocr_vs_tampering([l1, l2], viz)
    assert clean_res["classification"] == "clean"

    # Inject 2 classic OCR-B confusions: '0' -> 'O' and '5' -> 'S'
    noisy_l2 = l2[:1] + "S" + l2[2:2] + "O" + l2[3:]
    # Confirm positions explicitly
    assert l2[1] == "5" and l2[2] == "0"
    noisy_res = analyze_ocr_vs_tampering([l1, noisy_l2], viz, max_ocr_edits=2)
    assert noisy_res["classification"] == "benign_ocr_noise", noisy_res
    assert noisy_res["mrz_valid"] is False
    assert len(noisy_res["repaired_edits"]) == 2


def test_viz_vs_mrz_and_non_ocr_tampering_detection() -> None:
    l1, l2 = generate_td3(
        issuing_state="DEU",
        surname="BRANDT",
        given_names="GRETA",
        doc_number="P74931258",
        nationality="DEU",
        dob_yymmdd="890412",
        sex="F",
        expiry_yymmdd="240412",  # expired in MRZ
    )
    # Valid MRZ, tampered VIZ expiry pretending document is valid until 2029
    tampered_viz = {"doc_number": "P74931258", "dob": "1989-04-12", "expiry": "2029-04-12", "nationality": "DEU"}
    res_viz = analyze_ocr_vs_tampering([l1, l2], tampered_viz)
    assert res_viz["classification"] == "suspected_tampering"
    assert res_viz["mrz_valid"] is True
    assert any("expiry" in m for m in res_viz["viz_mismatches"])

    # Non-OCR-B edit (digit '7' -> '3', '4' -> '9', '9' -> '4')
    assert l2[1] == "7" and l2[2] == "4" and l2[3] == "9"
    tampered_l2 = l2[:1] + "394" + l2[4:]
    honest_viz = {"doc_number": "P74931258", "dob": "1989-04-12", "expiry": "2024-04-12", "nationality": "DEU"}
    res_mrz = analyze_ocr_vs_tampering([l1, tampered_l2], honest_viz, max_ocr_edits=2)
    assert res_mrz["classification"] == "suspected_tampering"
    assert res_mrz["mrz_valid"] is False
