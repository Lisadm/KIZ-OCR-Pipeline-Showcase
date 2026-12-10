import subprocess
import sys
from pathlib import Path

import pytest
from openpyxl import load_workbook


@pytest.mark.parametrize("scan_barcodes", [False, True])
def test_offline_demo_exports_auditable_gtin_correction(tmp_path, scan_barcodes):
    output = tmp_path / "sample.xlsx"
    repo = Path(__file__).resolve().parents[1]
    run = [sys.executable, "-m", "chest.demo", str(output)]
    if scan_barcodes:
        pytest.importorskip("cv2")
        pytest.importorskip("zxingcpp")
        run.append("--scan-barcodes")
    subprocess.run(run, cwd=repo, check=True)

    workbook = load_workbook(output, read_only=True)
    try:
        assert workbook.sheetnames == ["Synthetic labels", "Статистика"]
        rows = list(workbook["Synthetic labels"].values)[1:]
        assert [row[0] for row in rows] == ["DEMO-204-01", "DEMO-204-01", "XDEMO-204-01"]
        assert {row[1] for row in rows} == {"DEMO-204-01"}
        assert {row[4] for row in rows} == {"00000000000000"}
        assert rows[-1][5] == "010000000000000021DEMO-SERIAL-3"
    finally:
        workbook.close()

    original = output.read_bytes()
    rerun = subprocess.run(run, cwd=repo, capture_output=True, text=True)
    assert rerun.returncode != 0
    assert output.read_bytes() == original
