import subprocess
import sys
from pathlib import Path

from openpyxl import load_workbook


def test_offline_demo_exports_auditable_gtin_correction(tmp_path):
    output = tmp_path / "sample.xlsx"
    run = [sys.executable, "-m", "chest.demo", str(output)]
    subprocess.run(run, cwd=Path(__file__).resolve().parents[1], check=True)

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
    rerun = subprocess.run(run, capture_output=True, text=True)
    assert rerun.returncode != 0
    assert output.read_bytes() == original
