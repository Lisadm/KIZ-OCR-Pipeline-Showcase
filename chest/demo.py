"""Run the public OCR post-processing demo with synthetic data and no network."""

import argparse
from pathlib import Path

from openpyxl import Workbook

from chest.barcode import extract_gtin_and_raw_kiz
from chest.parser import _parse_text_regex
from chest.report import add_statistics_sheet, apply_gtin_consensus


def build_demo_workbook(output: Path) -> None:
    rows = []
    # Simulated OCR text and barcode-decoder output. Not photographs or real marks.
    for index, article in enumerate(("DEMO-204-01", "DEMO-204-01", "XDEMO-204-01"), start=1):
        fields = _parse_text_regex(
            f"БОТИНКИ МУЖСКИЕ\nАртикул {article}\nРазмер 42\nЦвет черный"
        )
        payload = f"(01)00000000000000(21)DEMO-SERIAL-{index}(91)0000(92)DEMO"
        gtin, _, formatted = extract_gtin_and_raw_kiz(payload.encode("ascii"))
        rows.append({
            **fields, "gtin": gtin, "kiz_1c": formatted, "ocr_article": fields["article"]
        })

    apply_gtin_consensus(rows)

    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Synthetic labels"
    sheet.append(("OCR article", "Reviewed article", "Size", "Color", "GTIN", "Synthetic KIZ (1C)"))
    for row in rows:
        sheet.append(tuple(row[field] for field in (
            "ocr_article", "article", "size", "color", "gtin", "kiz_1c"
        )))
    sheet.freeze_panes = "A2"
    add_statistics_sheet(workbook, rows)
    with output.open("xb") as stream:
        workbook.save(stream)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Path to a new .xlsx file")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".xlsx":
        parser.error("output must have the .xlsx extension")
    try:
        build_demo_workbook(args.output)
    except OSError as error:
        parser.error(str(error))
    print(f"Synthetic workbook saved: {args.output}")


if __name__ == "__main__":
    main()
