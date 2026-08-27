from chest.barcode import extract_gtin_and_raw_kiz
from chest.parser import _parse_text_regex
from chest.report import apply_gtin_consensus


def test_extracts_gtin_and_1c_kiz_from_gs1_payload():
    payload = b"(01)04650155778420(21)DEMO-SERIAL(91)0000(92)DEMO"

    gtin, raw, kiz_1c = extract_gtin_and_raw_kiz(payload)

    assert gtin == "04650155778420"
    assert raw.startswith("(01)04650155778420")
    assert kiz_1c == "010465015577842021DEMO-SERIAL"


def test_parses_label_fields_from_synthetic_text():
    result = _parse_text_regex(
        "БОТИНКИ МУЖСКИЕ\nАртикул DEMO-204-01\nРазмер 42\nЦвет черный"
    )

    assert result["article"] == "DEMO-204-01"
    assert result["size"] == "42"
    assert result["color"] == "черный"


def test_gtin_consensus_repairs_outlier_article():
    rows = [
        {"gtin": "04650155778420", "article": "DEMO-204-01", "name": "Ботинки"},
        {"gtin": "04650155778420", "article": "DEMO-204-01", "name": "Ботинки"},
        {"gtin": "04650155778420", "article": "XDEMO-204-01", "name": "Ботинки"},
    ]

    apply_gtin_consensus(rows)

    assert {row["article"] for row in rows} == {"DEMO-204-01"}
